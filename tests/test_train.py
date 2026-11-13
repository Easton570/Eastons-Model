"""Test data splits, single target shifting, independent evaluation RNG, and checkpoints."""

import shutil
import sys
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


def test_requested_100_step_warmup_and_2000_step_schedule():
    peak = 5e-5
    rates = [train.learning_rate(step, 2000, 100, peak) for step in range(2000)]
    assert rates[0] == pytest.approx(peak / 100)
    assert rates[99] == rates[100] == pytest.approx(peak)
    assert rates[-1] == pytest.approx(peak * .1)
    assert all(left <= right for left, right in zip(rates[:99], rates[1:100]))
    assert all(left >= right for left, right in zip(rates[100:-1], rates[101:]))


def test_checkpoint_roundtrip_preserves_logits_weights_optimizer_and_rng(tmp_path):
    model = training_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.1)
    x, y = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])
    train.next_token_loss(model, x, y).backward()
    optimizer.step()
    rng = torch.Generator().manual_seed(27)
    args = SimpleNamespace(steps=10, warmup_steps=2, learning_rate=5e-5,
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
    assert state['optimizer_name'] == 'AdamW'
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


@pytest.fixture
def cli_training(tmp_path, monkeypatch):
    """Exercise the real CLI and optimizer with a small offline GPT and vocabulary."""
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('A small offline corpus for next token training.\n' * 20)
    tokenizer = SimpleNamespace(
        vocab_size=71, encoder={str(i): i for i in range(71)}, bpe_ranks={},
        encode=lambda text, **kwargs: [ord(character) % 71 for character in text],
    )
    initial_states = []

    def load_small_model(*args, **kwargs):
        model = GPT(GPTConfig(vocab_size=71, d_model=16, n_heads=4, n_layers=2,
                              max_seq_len=16, embd_dropout=.1, attn_dropout=.1,
                              resid_dropout=.1))
        initial_states.append({name: value.clone() for name, value in model.state_dict().items()})
        return model

    monkeypatch.setattr(train.GPT2Tokenizer, 'from_pretrained', lambda *a, **k: tokenizer)
    monkeypatch.setattr(train, 'from_pretrained', load_small_model)

    def run(output_name, *options):
        output = tmp_path / output_name
        monkeypatch.setattr(sys, 'argv', [
            'train.py', '--data', str(corpus), '--model', 'offline-test-model',
            '--offline', '--device', 'cpu', '--steps', '4', '--warmup-steps', '1',
            '--block-size', '4', '--batch-size', '2', '--eval-every', '2',
            '--eval-batches', '1', '--save-every', '2', '--output', str(output),
            *map(str, options),
        ])
        train.main()
        return torch.load(output, map_location='cpu', weights_only=True)

    return SimpleNamespace(run=run, initial_states=initial_states)


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    else:
        assert left == right


def test_cli_adamw_defaults_update_weights_and_accumulate_moments(cli_training):
    state = cli_training.run('adamw.pt')
    assert state['optimizer_name'] == 'AdamW'
    assert state['training']['learning_rate'] == 5e-5
    assert state['training']['weight_decay'] == .1
    groups = state['optimizer']['param_groups']
    assert len(groups) == 2
    assert [group['weight_decay'] for group in groups] == [.1, 0.]
    for group in groups:
        assert group['betas'] == (.9, .999)
        assert group['eps'] == 1e-8
        assert group['lr'] == pytest.approx(5e-6)  # Cosine ends at 10% of peak.
    model = GPT(GPTConfig(**state['config']))
    assert len(groups[0]['params']) == sum(p.dim() >= 2 for p in model.parameters())
    assert len(groups[1]['params']) == sum(p.dim() < 2 for p in model.parameters())
    parameter_ids = [identifier for group in groups for identifier in group['params']]
    assert len(parameter_ids) == len(list(model.parameters()))
    assert len(set(parameter_ids)) == len(parameter_ids)
    assert not torch.equal(state['model']['token_emb.weight'],
                           cli_training.initial_states[0]['token_emb.weight'])
    assert torch.equal(state['model']['token_emb.weight'], state['model']['head.weight'])
    moments = state['optimizer']['state']
    assert moments
    assert all(values['step'].item() == 4 for values in moments.values())
    assert all(torch.isfinite(values['exp_avg']).all() and
               torch.isfinite(values['exp_avg_sq']).all() for values in moments.values())
    assert any(torch.count_nonzero(values['exp_avg_sq']) for values in moments.values())


def test_cli_adamw_respects_learning_rate_and_matrix_only_decay(cli_training):
    state = cli_training.run('configured.pt', '--learning-rate', '.0002', '--weight-decay', '.01')
    assert state['training']['learning_rate'] == 2e-4
    assert state['optimizer']['param_groups'][0]['lr'] == pytest.approx(2e-5)
    assert state['optimizer']['param_groups'][0]['weight_decay'] == .01
    assert state['optimizer']['param_groups'][1]['lr'] == pytest.approx(2e-5)
    assert state['optimizer']['param_groups'][1]['weight_decay'] == 0


@pytest.mark.parametrize('legacy_without_optimizer_name', [False, True])
def test_cli_adamw_resume_matches_uninterrupted_weights_moments_and_rng(
        cli_training, tmp_path, monkeypatch, legacy_without_optimizer_name):
    middle = tmp_path / 'step-two.pt'
    original_save = train.save_checkpoint

    def keep_intermediate_checkpoint(path, model, optimizer, step, *args):
        original_save(path, model, optimizer, step, *args)
        if step == 2:
            shutil.copyfile(path, middle)

    monkeypatch.setattr(train, 'save_checkpoint', keep_intermediate_checkpoint)
    baseline = cli_training.run('baseline.pt')
    monkeypatch.setattr(train, 'save_checkpoint', original_save)
    if legacy_without_optimizer_name:
        legacy = torch.load(middle, map_location='cpu', weights_only=True)
        del legacy['optimizer_name']
        torch.save(legacy, middle)
    restored = cli_training.run('resumed.pt', '--resume', middle)
    for name in ('model', 'optimizer', 'optimizer_name', 'step', 'training',
                 'batch_rng_state', 'torch_rng_state', 'tokenizer_fingerprint'):
        assert_nested_equal(baseline[name], restored[name])


def test_cli_rejects_adam_resume_but_restarts_from_weights(cli_training, tmp_path, capsys):
    state = cli_training.run('source.pt')
    model = GPT(GPTConfig(**state['config']))
    model.load_state_dict(state['model'])
    old_optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.)
    train.next_token_loss(model, torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])).backward()
    old_optimizer.step()
    state['model'] = model.state_dict()
    state['optimizer'] = old_optimizer.state_dict()
    state['training']['learning_rate'] = 1e-3
    state['training']['weight_decay'] = 0.
    state['optimizer_name'] = 'Adam'
    adam_path = tmp_path / 'adam.pt'
    torch.save(state, adam_path)

    with pytest.raises(SystemExit) as exc:
        cli_training.run('rejected.pt', '--resume', adam_path)
    assert exc.value.code == 2
    assert '--checkpoint' in capsys.readouterr().err
    assert not (tmp_path / 'rejected.pt').exists()

    restarted = cli_training.run('restarted.pt', '--checkpoint', adam_path, '--steps', '1')
    assert restarted['optimizer_name'] == 'AdamW'
    assert restarted['step'] == 1
    assert restarted['training']['learning_rate'] == 5e-5
    assert restarted['training']['weight_decay'] == .1
    groups = restarted['optimizer']['param_groups']
    assert len(groups) == 2
    assert [group['weight_decay'] for group in groups] == [.1, 0.]
    assert all(values['step'].item() == 1 for values in restarted['optimizer']['state'].values())
    assert not torch.equal(restarted['model']['token_emb.weight'], state['model']['token_emb.weight'])
