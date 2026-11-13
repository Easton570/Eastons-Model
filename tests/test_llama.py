"""Offline LLaMA parity tests against an independent Hugging Face implementation."""

import pytest
import torch
from torch.nn import functional as F
from transformers import LlamaConfig as HFConfig, LlamaForCausalLM as HFLlama

from gpt2.generation import generate
from llama import model as llama_model
from llama.model import (
    LlamaConfig, LlamaForCausalLM, apply_rope, precompute_rope, repeat_kv, rotate_half,
)


def tiny_config(**overrides):
    values = dict(vocab_size=53, hidden_size=32, intermediate_size=48,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=16, rms_norm_eps=2e-5, rope_theta=1000.0,
                  attention_dropout=0.0, initializer_range=0.02)
    values.update(overrides)
    return LlamaConfig(**values)


@pytest.mark.parametrize('kv_heads', [1, 2, 4])
def test_logits_and_all_gradients_match_huggingface_eager(kv_heads):
    torch.manual_seed(43)
    config = tiny_config(num_key_value_heads=kv_heads)
    hf_config = HFConfig(**config.to_dict(), tie_word_embeddings=False,
                         attention_bias=False, mlp_bias=False, hidden_act='silu')
    hf_config._attn_implementation = 'eager'
    reference = HFLlama(hf_config).eval()
    model = LlamaForCausalLM(config).eval()
    assert set(model.state_dict()) == set(reference.state_dict())
    result = model.load_state_dict(reference.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys

    embedding_outputs = {}

    def capture(name):
        def hook(module, inputs, output):
            output.retain_grad()
            embedding_outputs[name] = output
        return hook

    handles = [model.model.embed_tokens.register_forward_hook(capture('actual')),
               reference.model.embed_tokens.register_forward_hook(capture('expected'))]
    tokens = torch.tensor([[2, 3, 5, 7, 11, 13, 17], [19, 23, 29, 31, 37, 41, 43]])
    try:
        actual = model(tokens)
        expected = reference(tokens, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=3e-7, rtol=2e-5)
        actual_loss = F.cross_entropy(actual[:, :-1].reshape(-1, 53), tokens[:, 1:].reshape(-1))
        expected_loss = F.cross_entropy(expected[:, :-1].reshape(-1, 53), tokens[:, 1:].reshape(-1))
        actual_loss.backward()
        expected_loss.backward()
    finally:
        for handle in handles:
            handle.remove()

    torch.testing.assert_close(embedding_outputs['actual'].grad,
                               embedding_outputs['expected'].grad, atol=2e-6, rtol=2e-4)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        torch.testing.assert_close(parameter.grad, reference_parameters[name].grad,
                                   atol=2e-6, rtol=2e-4, msg=lambda message: f'{name}: {message}')


def test_parameter_names_are_hf_compatible_and_lm_head_is_independent():
    config = tiny_config()
    model = LlamaForCausalLM(config)
    expected = {'model.embed_tokens.weight', 'model.norm.weight', 'lm_head.weight'}
    for index in range(config.num_hidden_layers):
        prefix = f'model.layers.{index}.'
        expected.update(prefix + f'self_attn.{name}_proj.weight' for name in ('q', 'k', 'v', 'o'))
        expected.update(prefix + f'mlp.{name}_proj.weight' for name in ('gate', 'up', 'down'))
        expected.update(prefix + name + '.weight' for name in
                        ('input_layernorm', 'post_attention_layernorm'))
    assert set(model.state_dict()) == expected
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert not torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)
    original_embedding = model.model.embed_tokens.weight.detach().clone()
    with torch.no_grad():
        model.lm_head.weight.add_(1)
    torch.testing.assert_close(model.model.embed_tokens.weight, original_embedding, atol=0, rtol=0)
    assert all(module.bias is None for module in model.modules()
               if isinstance(module, torch.nn.Linear))


def test_future_tokens_cannot_change_prefix_logits():
    model = LlamaForCausalLM(tiny_config()).eval()
    first = torch.tensor([[2, 3, 5, 7, 11, 13]])
    second = torch.tensor([[2, 3, 5, 17, 19, 23]])
    with torch.no_grad():
        torch.testing.assert_close(model(first)[:, :3], model(second)[:, :3], atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(model(first)[:, :3], model(first[:, :3]), atol=1e-7, rtol=1e-6)


def test_rope_uses_half_split_pairs_and_preserves_vector_norms():
    x = torch.tensor([[[[1., 2., 3., 4.], [2., 4., 6., 8.], [3., 5., 7., 9.]]]])
    torch.testing.assert_close(rotate_half(x)[0, 0, 0], torch.tensor([-3., -4., 1., 2.]))
    cos, sin = precompute_rope(head_dim=4, max_len=8, base=10000.)
    assert cos.shape == sin.shape == (8, 4)
    angles = torch.tensor([[0., 0., 0., 0.], [1., 0.01, 1., 0.01], [2., 0.02, 2., 0.02]])
    torch.testing.assert_close(cos[:3], angles.cos())
    torch.testing.assert_close(sin[:3], angles.sin())
    rotated = apply_rope(x, cos, sin)
    torch.testing.assert_close(rotated[..., 0, :], x[..., 0, :], atol=0, rtol=0)
    torch.testing.assert_close(rotated.square().sum(-1), x.square().sum(-1))


def test_repeat_kv_groups_heads_and_accumulates_gradients():
    x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4).requires_grad_()
    assert repeat_kv(x, 1) is x
    repeated = repeat_kv(x, 3)
    torch.testing.assert_close(repeated, torch.repeat_interleave(x, 3, dim=1))
    repeated.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 3))


def test_rope_tables_are_shared_precomputed_once_and_not_checkpoint_parameters(monkeypatch):
    calls = []
    original = llama_model.precompute_rope

    def count_precomputations(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(llama_model, 'precompute_rope', count_precomputations)
    model = LlamaForCausalLM(tiny_config()).eval()
    cache = model.model.rotary_emb
    original_tables = cache.cos, cache.sin
    tokens = torch.tensor([[2, 3, 5, 7]])
    with torch.no_grad():
        model(tokens)
        model(tokens[:, :2])
        generate(model, tokens, max_new_tokens=3, do_sample=False, eos_token_id=None)
    assert len(calls) == 1
    assert cache.cos is original_tables[0] and cache.sin is original_tables[1]
    assert cache.cos.shape == cache.sin.shape == (16, 8)
    assert 'model.rotary_emb.cos' in dict(model.named_buffers())
    assert not any('rotary_emb' in name for name in model.state_dict())


def test_training_new_checkpoint_and_existing_generation_work(tmp_path):
    torch.manual_seed(17)
    config = tiny_config(max_position_embeddings=6)
    model = LlamaForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    tokens = torch.tensor([[2, 3, 5, 7, 11], [13, 17, 19, 23, 29]])
    before = model.model.layers[0].mlp.gate_proj.weight.detach().clone()
    logits = model(tokens)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 53), tokens[:, 1:].reshape(-1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(before, model.model.layers[0].mlp.gate_proj.weight)
    checkpoint = tmp_path / 'llama.pt'
    torch.save({'config': config.to_dict(), 'model': model.state_dict()}, checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    restored = LlamaForCausalLM(LlamaConfig(**saved['config']))
    restored.load_state_dict(saved['model'], strict=True)
    torch.testing.assert_close(restored(tokens), model(tokens), atol=0, rtol=0)
    # Exceed the context limit to exercise the existing sampler's sliding window.
    generated = generate(restored, tokens, max_new_tokens=4, do_sample=False, eos_token_id=None)
    assert generated.shape == (2, 9)
    torch.testing.assert_close(generated[:, :5], tokens, atol=0, rtol=0)
    assert restored.training
    assert torch.all((generated >= 0) & (generated < config.vocab_size))


def test_full_default_shapes_and_parameter_budget_without_allocating_weights():
    config = LlamaConfig()
    with torch.device('meta'):
        model = LlamaForCausalLM(config)
    d = config.hidden_size
    kv_width = config.num_key_value_heads * config.head_dim
    expected = 2 * config.vocab_size * d + d + config.num_hidden_layers * (
        2 * d * d + 2 * d * kv_width + 3 * d * config.intermediate_size + 2 * d)
    assert model.num_parameters() == expected
    assert len(model.model.layers) == config.num_hidden_layers
    for layer in model.model.layers:
        assert layer.self_attn.q_proj.weight.shape == (d, d)
        assert layer.self_attn.k_proj.weight.shape == (kv_width, d)
        assert layer.self_attn.v_proj.weight.shape == (kv_width, d)
        assert layer.mlp.gate_proj.weight.shape == (config.intermediate_size, d)
        assert layer.mlp.down_proj.weight.shape == (d, config.intermediate_size)


@pytest.mark.parametrize('overrides', [
    {'hidden_size': 31}, {'num_key_value_heads': 3}, {'num_key_value_heads': 8},
    {'hidden_size': 28}, {'intermediate_size': 0}, {'max_position_embeddings': 0},
    {'rms_norm_eps': 0}, {'rope_theta': 0}, {'attention_dropout': 1.0},
])
def test_invalid_config_fails_clearly(overrides):
    with pytest.raises(ValueError):
        tiny_config(**overrides)


@pytest.mark.parametrize('tokens', [
    torch.tensor([1, 2]), torch.empty((1, 0), dtype=torch.long),
    torch.ones((1, 17), dtype=torch.long), torch.tensor([[53]]),
    torch.tensor([[-1]]), torch.tensor([[1.0]]),
])
def test_invalid_input_fails_clearly(tokens):
    with pytest.raises((ValueError, TypeError)):
        LlamaForCausalLM(tiny_config())(tokens)
