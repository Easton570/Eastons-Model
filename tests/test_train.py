"""Test data splits, single target shifting, independent evaluation RNG, and checkpoints."""

from types import SimpleNamespace

import pytest
import torch

import train
from gpt2.model import GPT, GPTConfig
from gpt2.runtime import checkpoint_dict, load_runtime, tokenizer_fingerprint


def training_model():
    return GPT(GPTConfig(vocab_size=71, d_model=16, n_heads=4, n_layers=2,
                         max_seq_len=16, embd_dropout=0.0, attn_dropout=0.0,
                         resid_dropout=0.0))


def test_train_and_validation_are_disjoint_contiguous_sections():
    training, validation = train.split_tokens(list(range(200)), block_size=4,
                                               val_fraction=.2)
    assert training.tolist() == list(range(160))
    assert validation.tolist() == list(range(160, 200))
    rng = torch.Generator().manual_seed(42)
    x, y = train.get_batch(training, 4, 100, rng, 'cpu')
    assert torch.equal(y, x + 1)
    assert int(y.max()) < int(validation.min())


def test_batch_sampling_is_reproducible_and_supports_last_valid_window():
    data = torch.arange(5)
    x, y = train.get_batch(data, 4, 3, torch.Generator().manual_seed(7), 'cpu')
    assert x.tolist() == [[0, 1, 2, 3]] * 3
    assert y.tolist() == [[1, 2, 3, 4]] * 3
    a = train.get_batch(torch.arange(100), 4, 8, torch.Generator().manual_seed(42), 'cpu')
    b = train.get_batch(torch.arange(100), 4, 8, torch.Generator().manual_seed(42), 'cpu')
    assert all(torch.equal(left, right) for left, right in zip(a, b))


@pytest.mark.parametrize('tokens,block_size,fraction', [
    ([1] * 10, 8, .2), ([1] * 100, 4, 0), ([1] * 100, 4, 1),
    ([1] * 100, 0, .1),
])
def test_invalid_training_split_fails_clearly(tokens, block_size, fraction):
    with pytest.raises(ValueError):
        train.split_tokens(tokens, block_size, fraction)


def test_loss_consumes_already_shifted_labels_exactly_once():
    model = training_model()
    x, y = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])
    expected = torch.nn.functional.cross_entropy(model(x).reshape(-1, 71), y.flatten())
    torch.testing.assert_close(train.next_token_loss(model, x, y), expected)


def test_validation_restores_mode_and_does_not_advance_training_rng():
    model = training_model().train()
    args = SimpleNamespace(seed=42, block_size=4, batch_size=2, eval_batches=3)
    state_before = torch.get_rng_state().clone()
    first = train.evaluate(model, torch.arange(50), args, 'cpu')
    assert model.training
    assert torch.equal(torch.get_rng_state(), state_before)
    second = train.evaluate(model, torch.arange(50), args, 'cpu')
    assert first == second
    model.eval()
    train.evaluate(model, torch.arange(50), args, 'cpu')
    assert not model.training


def test_validation_failure_still_restores_training_mode(monkeypatch):
    model = training_model().train()
    args = SimpleNamespace(seed=42, block_size=4, batch_size=2, eval_batches=1)
    def fail(*args):
        raise RuntimeError('intentional evaluation failure')
    monkeypatch.setattr(train, 'next_token_loss', fail)
    with pytest.raises(RuntimeError, match='intentional evaluation failure'):
        train.evaluate(model, torch.arange(50), args, 'cpu')
    assert model.training


def test_warmup_and_cosine_schedule_boundaries():
    peak = 1e-3
    assert train.learning_rate(0, 10, 4, peak) == pytest.approx(peak / 4)
    assert train.learning_rate(3, 10, 4, peak) == pytest.approx(peak)
    assert train.learning_rate(4, 10, 4, peak) == pytest.approx(peak)
    assert train.learning_rate(9, 10, 4, peak) == pytest.approx(peak * .1)
    assert train.learning_rate(0, 10, 0, peak) == pytest.approx(peak)
    assert train.learning_rate(9, 10, 10, peak) == pytest.approx(peak)


def test_checkpoint_roundtrip_preserves_logits_weights_optimizer_and_rng(tmp_path):
    model = training_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])
    train.next_token_loss(model, x, y).backward()
    optimizer.step()
    rng = torch.Generator().manual_seed(27)
    args = SimpleNamespace(steps=10, warmup_steps=2, learning_rate=1e-3,
                           block_size=4, batch_size=2, val_fraction=.1,
                           weight_decay=.1, grad_clip=1., model='official-gpt2',
                           tokenizer_fingerprint='test-tokenizer-sha256')
    path = tmp_path / 'checkpoints' / 'last.pt'
    train.save_checkpoint(path, model, optimizer, 1, rng, args, 'test-sha256')
    assert path.exists() and not path.with_suffix('.pt.tmp').exists()
    state = torch.load(path, map_location='cpu', weights_only=True)
    restored = GPT(GPTConfig(**state['config']))
    restored.load_state_dict(state['model'], strict=True)
    assert state['step'] == 1
    assert state['training']['data_sha256'] == 'test-sha256'
    assert state['tokenizer_fingerprint'] == 'test-tokenizer-sha256'
    assert state['optimizer']['state']
    assert torch.equal(state['batch_rng_state'], rng.get_state())
    assert restored.head.weight is restored.token_emb.weight
    torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)


def test_runtime_can_load_saved_handwritten_checkpoint_without_official_weights(tmp_path, monkeypatch):
    import gpt2.runtime as runtime
    model = training_model().eval()
    path = tmp_path / 'model.pt'
    tokenizer = SimpleNamespace(vocab_size=71, encoder={str(i): i for i in range(71)},
                                bpe_ranks={('a', 'b'): 0})
    torch.save(checkpoint_dict(model, tokenizer_fingerprint=tokenizer_fingerprint(tokenizer)), path)
    monkeypatch.setattr(runtime.GPT2Tokenizer, 'from_pretrained', lambda *a, **k: tokenizer)
    def unexpected_download(*args, **kwargs):
        raise AssertionError('checkpoint inference must not load official model weights')
    monkeypatch.setattr(runtime, 'from_pretrained', unexpected_download)
    args = SimpleNamespace(seed=42, device='cpu', model='tokenizer-only-path',
                           cache_dir=None, offline=True, checkpoint=path)
    restored, loaded_tokenizer, device = load_runtime(args)
    assert loaded_tokenizer is tokenizer and str(device) == 'cpu'
    assert not restored.training
    x = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)


def test_runtime_rejects_different_tokenizer_even_with_same_vocab_size(tmp_path, monkeypatch):
    import gpt2.runtime as runtime
    model = training_model()
    path = tmp_path / 'model.pt'
    first = SimpleNamespace(vocab_size=71, encoder={str(i): i for i in range(71)}, bpe_ranks={})
    second = SimpleNamespace(vocab_size=71, encoder={str(i): 70 - i for i in range(71)}, bpe_ranks={})
    torch.save(checkpoint_dict(model, tokenizer_fingerprint=tokenizer_fingerprint(first)), path)
    monkeypatch.setattr(runtime.GPT2Tokenizer, 'from_pretrained', lambda *a, **k: second)
    args = SimpleNamespace(seed=42, device='cpu', model='tokenizer-only-path',
                           cache_dir=None, offline=True, checkpoint=path)
    with pytest.raises(ValueError, match='tokenizer'):
        load_runtime(args)


def test_tokenizer_fingerprint_detects_merge_order():
    first = SimpleNamespace(encoder={'a': 0, 'b': 1, 'c': 2},
                            bpe_ranks={('a', 'b'): 0, ('b', 'c'): 1})
    second = SimpleNamespace(encoder={'c': 2, 'b': 1, 'a': 0},
                             bpe_ranks={('b', 'c'): 0, ('a', 'b'): 1})
    same = SimpleNamespace(encoder={'c': 2, 'b': 1, 'a': 0},
                           bpe_ranks={('a', 'b'): 0, ('b', 'c'): 1})
    assert tokenizer_fingerprint(first) == tokenizer_fingerprint(same)
    assert tokenizer_fingerprint(first) != tokenizer_fingerprint(second)
