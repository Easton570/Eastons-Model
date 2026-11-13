"""Verify RoPE frequencies, half-split rotation, cache reuse, and attention integration."""

import math

import pytest
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

import gpt2.model as model_module
from gpt2.generation import generate
from gpt2.model import GPT, GPTConfig, MultiHeadAttention, apply_rope_half, precompute_rope


def config(**overrides):
    values = dict(vocab_size=71, d_model=24, n_heads=4, n_kv_heads=2, n_layers=2,
                  max_seq_len=16, embd_dropout=0.0, attn_dropout=0.0, resid_dropout=0.0)
    values.update(overrides)
    return GPTConfig(**values)


def test_precomputed_frequencies_match_scalar_reference():
    cos, sin = precompute_rope(8, 1024)
    assert cos.shape == sin.shape == (1024, 4)
    assert cos.dtype == sin.dtype == torch.float32
    torch.testing.assert_close(cos[0], torch.ones(4), rtol=0, atol=0)
    torch.testing.assert_close(sin[0], torch.zeros(4), rtol=0, atol=0)
    for position in (1, 19, 1023):
        angles = [position * 10000.0 ** (-2 * i / 8) for i in range(4)]
        torch.testing.assert_close(cos[position], torch.tensor([math.cos(a) for a in angles]),
                                   atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sin[position], torch.tensor([math.sin(a) for a in angles]),
                                   atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_half_split_matches_huggingface_llama_outputs_and_gradients(dtype):
    torch.manual_seed(12)
    q = torch.randn(2, 3, 5, 8, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    ref_q = q.detach().clone().requires_grad_()
    ref_k = k.detach().clone().requires_grad_()
    cos, sin = precompute_rope(8, 16)
    hf_cos = torch.cat((cos[:5], cos[:5]), dim=-1).to(dtype).unsqueeze(0)
    hf_sin = torch.cat((sin[:5], sin[:5]), dim=-1).to(dtype).unsqueeze(0)
    expected_q, expected_k = apply_rotary_pos_emb(ref_q, ref_k, hf_cos, hf_sin)
    actual_q, actual_k = apply_rope_half(q, cos, sin), apply_rope_half(k, cos, sin)
    assert actual_q.dtype == actual_k.dtype == dtype
    torch.testing.assert_close(actual_q, expected_q)
    torch.testing.assert_close(actual_k, expected_k)
    upstream_q, upstream_k = torch.randn_like(q), torch.randn_like(k)
    actual_grads = torch.autograd.grad((actual_q, actual_k), (q, k), (upstream_q, upstream_k))
    expected_grads = torch.autograd.grad((expected_q, expected_k), (ref_q, ref_k), (upstream_q, upstream_k))
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected)


def test_rope_preserves_norms_and_relative_position_dot_products():
    q, k = torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8)
    cos, sin = precompute_rope(8, 32)

    def rotate(x, position):
        return apply_rope_half(x, cos[position:], sin[position:])

    torch.testing.assert_close(rotate(q, 7).norm(dim=-1), q.norm(dim=-1))
    original = (rotate(q, 3) * rotate(k, 7)).sum(dim=-1)
    shifted = (rotate(q, 14) * rotate(k, 18)).sum(dim=-1)
    torch.testing.assert_close(original, shifted, atol=2e-6, rtol=2e-6)


def test_one_cache_is_shared_across_layers_and_forward_calls(monkeypatch):
    calls = []
    original = model_module.precompute_rope

    def counted(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(model_module, 'precompute_rope', counted)
    model = GPT(config(rope_base=256.0))
    rope = model.blocks[0].attn.rope
    assert all(block.attn.rope is rope for block in model.blocks)
    assert not any('rope' in name or 'pos_emb' in name for name in model.state_dict())
    assert not list(rope.parameters())
    assert rope.cos.device == model.token_emb.weight.device
    expected_cos, _ = original(6, 16, 256.0)
    torch.testing.assert_close(rope.cos, expected_cos)
    model(torch.tensor([[2, 3, 5]]))
    model(torch.tensor([[2, 3]]))
    model.double()
    assert rope.cos.dtype == rope.sin.dtype == torch.float64
    assert all(block.attn.rope is rope for block in model.blocks)
    model(torch.tensor([[2, 3, 5, 7]]))
    assert len(calls) == 1
    assert model.config.to_dict()['rope_base'] == 256.0


def test_attention_rotates_queries_and_keys_but_not_values():
    attention = MultiHeadAttention(config()).eval()
    x = torch.randn(2, 5, 24)
    actual, actual_probabilities = attention(x)
    q, k, v = attention.qkv_proj(x).split((24, 12, 12), dim=-1)
    q = q.reshape(2, 5, 4, 6).transpose(1, 2)
    k = k.reshape(2, 5, 2, 6).transpose(1, 2)
    v = v.reshape(2, 5, 2, 6).transpose(1, 2)
    cos, sin = precompute_rope(6, 5)
    q, k = apply_rotary_pos_emb(q, k, torch.cat((cos, cos), dim=-1).unsqueeze(0),
                               torch.cat((sin, sin), dim=-1).unsqueeze(0))
    k = k.repeat_interleave(2, dim=1)
    v = v.repeat_interleave(2, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(6)
    mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    probabilities = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(dim=-1)
    expected = attention.out_proj((probabilities @ v).transpose(1, 2).reshape(2, 5, 24))
    torch.testing.assert_close(actual_probabilities, probabilities)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('do_sample', [False, True])
def test_rope_model_generates_across_existing_context_window(do_sample):
    model = GPT(config())
    prompt = torch.tensor([[2, 3, 5]])
    result = generate(model, prompt, max_new_tokens=18, eos_token_id=None,
                      do_sample=do_sample, top_k=10, generator=torch.Generator().manual_seed(12))
    assert result.shape == (1, 21)
    assert torch.equal(result[:, :3], prompt)
    assert model.training


@pytest.mark.parametrize('overrides', [
    {'d_model': 12}, {'rope_base': 0}, {'rope_base': -1},
    {'rope_base': float('nan')}, {'rope_base': float('inf')},
])
def test_invalid_rope_configuration_is_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_rope_rejects_inputs_longer_than_the_precomputed_table():
    cos, sin = precompute_rope(8, 4)
    with pytest.raises(ValueError, match='cover the input sequence'):
        apply_rope_half(torch.zeros(1, 2, 5, 8), cos, sin)
