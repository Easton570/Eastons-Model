"""Check grouped query attention against an independent per-query-head reference."""

import copy
import io
import math

import pytest
import torch

from gpt2.generation import generate
from gpt2.model import GPT, GPTConfig, MultiHeadAttention, repeat_kv


def config(**overrides):
    values = dict(vocab_size=71, d_model=24, n_heads=4, n_kv_heads=2, n_layers=2,
                  max_seq_len=16, embd_dropout=0.0, attn_dropout=0.0, resid_dropout=0.0)
    values.update(overrides)
    return GPTConfig(**values)


def per_head_reference(attention, x):
    """Select each query's KV head directly without expanding or repeating KV tensors."""
    batch_size, seq_len, _ = x.shape
    q, k, v = attention.qkv_proj(x).split((24, attention.kv_dim, attention.kv_dim), dim=-1)
    q = q.reshape(batch_size, seq_len, 4, 6).transpose(1, 2)
    k = k.reshape(batch_size, seq_len, attention.n_kv_heads, 6).transpose(1, 2)
    v = v.reshape(batch_size, seq_len, attention.n_kv_heads, 6).transpose(1, 2)
    q, k = attention.rope(q), attention.rope(k)
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    outputs, weights = [], []
    for query_head in range(4):
        kv_head = query_head // (4 // attention.n_kv_heads)
        scores = q[:, query_head] @ k[:, kv_head].transpose(-2, -1) / math.sqrt(6)
        probability = scores.masked_fill(mask, torch.finfo(scores.dtype).min).softmax(dim=-1)
        outputs.append(probability @ v[:, kv_head])
        weights.append(probability)
    output = torch.stack(outputs, dim=2).reshape(batch_size, seq_len, 24)
    return attention.out_proj(output), torch.stack(weights, dim=1)


def test_repeat_kv_uses_contiguous_groups_and_accumulates_gradients():
    x = torch.tensor([0.0, 1.0]).view(1, 2, 1, 1).expand(2, 2, 3, 4).requires_grad_()
    assert not x.is_contiguous()
    repeated = repeat_kv(x, 3)
    assert repeated.shape == (2, 6, 3, 4)
    torch.testing.assert_close(repeated[0, :, 0, 0], torch.tensor([0., 0., 0., 1., 1., 1.]))
    weights = torch.arange(1, 7).reshape(1, 6, 1, 1)
    (repeated * weights).sum().backward()
    expected = torch.tensor([6., 15.]).reshape(1, 2, 1, 1).expand_as(x)
    torch.testing.assert_close(x.grad, expected)
    assert repeat_kv(x, 1) is x


@pytest.mark.parametrize('n_kv_heads', [1, 2, 4])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_gqa_mqa_and_mha_match_per_head_reference_outputs_and_gradients(n_kv_heads, dtype):
    torch.manual_seed(43)
    attention = MultiHeadAttention(config(n_kv_heads=n_kv_heads)).to(dtype)
    reference = copy.deepcopy(attention)
    x = torch.randn(2, 5, 24, dtype=dtype, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    actual, actual_weights = attention(x)
    expected, expected_weights = per_head_reference(reference, ref_x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_weights, expected_weights)
    assert torch.count_nonzero(actual_weights.triu(diagonal=1)) == 0
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, *attention.parameters()), upstream)
    expected_grads = torch.autograd.grad(expected, (ref_x, *reference.parameters()), upstream)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_default_gqa_projects_compact_kv_and_retains_shared_rope():
    with torch.device('meta'):
        model = GPT()
    rope = model.blocks[0].attn.rope
    for block in model.blocks:
        attention = block.attn
        assert (attention.num_heads, attention.n_kv_heads, attention.d_k, attention.n_rep) == (12, 4, 64, 3)
        assert attention.kv_dim == 256
        assert attention.qkv_proj.weight.shape == (1280, 768)
        assert attention.qkv_proj.bias.shape == (1280,)
        assert attention.out_proj.weight.shape == (768, 768)
        assert attention.rope is rope
    assert model.num_parameters() == 114138624


def test_rope_runs_on_compact_keys_before_repetition():
    attention = MultiHeadAttention(config())
    shapes = []
    handle = attention.rope.register_forward_pre_hook(lambda module, args: shapes.append(args[0].shape))
    try:
        attention(torch.randn(2, 5, 24))
    finally:
        handle.remove()
    assert shapes == [torch.Size([2, 4, 5, 6]), torch.Size([2, 2, 5, 6])]


def test_gqa_training_checkpoint_and_autoregressive_generation():
    torch.manual_seed(44)
    model = GPT(config())
    ids = torch.tensor([[2, 3, 5, 7], [11, 13, 17, 19]])
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.parameters() if p.ndim >= 2], 'weight_decay': 0.1},
        {'params': [p for p in model.parameters() if p.ndim < 2], 'weight_decay': 0.0},
    ], lr=5e-5)
    old_projection = model.blocks[0].attn.qkv_proj.weight.detach().clone()
    loss = torch.nn.functional.cross_entropy(model(ids[:, :-1]).reshape(-1, 71), ids[:, 1:].reshape(-1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(model.blocks[0].attn.qkv_proj.weight, old_projection)
    checkpoint = io.BytesIO()
    torch.save({'model': model.state_dict(), 'config': model.config.to_dict()}, checkpoint)
    checkpoint.seek(0)
    state = torch.load(checkpoint, weights_only=True)
    assert state['config']['n_kv_heads'] == 2
    restored = GPT(GPTConfig(**state['config']))
    restored.load_state_dict(state['model'], strict=True)
    torch.testing.assert_close(restored(ids), model(ids), rtol=0, atol=0)
    for do_sample in (False, True):
        generated = generate(restored, ids, max_new_tokens=4, do_sample=do_sample,
                             eos_token_id=None, top_k=10, generator=torch.Generator().manual_seed(44))
        assert generated.shape == (2, 8)
        assert torch.equal(generated[:, :4], ids)


@pytest.mark.parametrize('n_kv_heads', [0, -1, True, 1.5, 3, 8])
def test_invalid_kv_head_counts_are_rejected(n_kv_heads):
    with pytest.raises(ValueError, match='n_kv_heads'):
        config(n_kv_heads=n_kv_heads)


@pytest.mark.parametrize('n_rep', [0, -1, True, 1.5])
def test_invalid_repeat_counts_are_rejected(n_rep):
    with pytest.raises(ValueError, match='n_rep'):
        repeat_kv(torch.zeros(1, 2, 3, 4), n_rep)
