"""Offline tests for causality, tied parameters, and trainability."""

import pytest
import torch

from gpt2.model import GPT, GPTConfig, LayerNorm, NewGELU, RMSNorm, SwiGLUFFN


def tiny_config(**overrides):
    values = dict(vocab_size=71, d_model=24, n_heads=4, n_kv_heads=2, n_layers=2,
                  max_seq_len=16, embd_dropout=0.0, attn_dropout=0.0,
                  resid_dropout=0.0)
    values.update(overrides)
    return GPTConfig(**values)


def test_future_tokens_cannot_change_prefix_logits():
    torch.manual_seed(12)
    model = GPT(tiny_config()).eval()
    first = torch.tensor([[2, 3, 5, 7, 11, 13]])
    second = torch.tensor([[2, 3, 5, 17, 19, 23]])
    with torch.no_grad():
        torch.testing.assert_close(model(first)[:, :3], model(second)[:, :3],
                                   atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(model(first)[:, :3], model(first[:, :3]),
                                   atol=1e-6, rtol=1e-6)


def test_all_blocks_execute_and_backpropagate():
    model = GPT(tiny_config())
    calls = []
    hooks = [block.register_forward_hook(lambda module, args, result: calls.append(module))
             for block in model.blocks]
    tokens = torch.tensor([[2, 3, 5, 7], [11, 13, 17, 19]])
    logits = model(tokens)
    assert logits.shape == (2, 4, 71)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 71), tokens[:, 1:].reshape(-1))
    loss.backward()
    assert calls == list(model.blocks)
    for block in model.blocks:
        assert block.attn.qkv_proj.weight.grad is not None
        assert torch.isfinite(block.attn.qkv_proj.weight.grad).all()
        for projection in (block.ffn.w_gate, block.ffn.w_up, block.ffn.w_down):
            assert projection.weight.grad is not None
            assert torch.isfinite(projection.weight.grad).all()
            assert torch.count_nonzero(projection.weight.grad) > 0
    for hook in hooks:
        hook.remove()


def test_embedding_and_output_head_are_one_parameter():
    model = GPT(tiny_config())
    assert model.head.weight is model.token_emb.weight
    assert model.head.bias is None
    parameters = list(model.parameters())
    assert len({id(parameter) for parameter in parameters}) == len(parameters)


def test_real_gpt2_small_dimensions_are_defaults():
    config = GPTConfig()
    assert (config.vocab_size, config.d_model, config.n_heads, config.n_layers,
            config.max_seq_len) == (50257, 768, 12, 12, 1024)
    assert config.n_kv_heads == 4


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_swiglu_matches_independent_formula_and_gradients(dtype):
    torch.manual_seed(41)
    ffn = SwiGLUFFN(d_model=12, hidden_dim=32).to(dtype)
    x = torch.randn(2, 3, 12, dtype=dtype, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    ref_weights = [p.detach().clone().requires_grad_() for p in ffn.parameters()]
    gate_logits = ref_x @ ref_weights[0].T
    up = ref_x @ ref_weights[1].T
    expected = ((gate_logits * torch.sigmoid(gate_logits)) * up) @ ref_weights[2].T
    actual = ffn(x)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, *ffn.parameters()), upstream)
    expected_grads = torch.autograd.grad(expected, (ref_x, *ref_weights), upstream)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_full_model_uses_swiglu_and_preserves_rmsnorm():
    # The meta device checks the complete 12-layer structure without allocating weights.
    with torch.device('meta'):
        model = GPT()
    assert sum(isinstance(module, SwiGLUFFN) for module in model.modules()) == 12
    assert sum(isinstance(module, RMSNorm) for module in model.modules()) == 25
    assert not any(isinstance(module, (LayerNorm, NewGELU)) for module in model.modules())
    for block in model.blocks:
        assert block.ffn.w_gate.weight.shape == (2048, 768)
        assert block.ffn.w_up.weight.shape == (2048, 768)
        assert block.ffn.w_down.weight.shape == (768, 2048)
        assert all(projection.bias is None for projection in
                   (block.ffn.w_gate, block.ffn.w_up, block.ffn.w_down))
        assert block.ffn.dropout.p == model.config.resid_dropout
    assert not hasattr(model, 'pos_emb')
    assert model.num_parameters() == 114138624
    assert model.num_parameters(non_embedding=True) == 114138624


def test_swiglu_preserves_output_dropout():
    ffn = SwiGLUFFN(d_model=12, hidden_dim=32, dropout=0.4)
    x = torch.randn(2, 3, 12)
    ffn.eval()
    without_dropout = ffn(x)
    torch.manual_seed(42)
    expected = torch.nn.functional.dropout(without_dropout, p=0.4, training=True)
    ffn.train()
    torch.manual_seed(42)
    torch.testing.assert_close(ffn(x), expected)
    ffn.eval()
    torch.testing.assert_close(ffn(x), without_dropout)


def test_swiglu_down_projection_keeps_residual_initialization(monkeypatch):
    normal_init = torch.nn.init.normal_
    initialization_std = {}

    def record_normal(tensor, mean=0.0, std=1.0, generator=None):
        initialization_std[id(tensor)] = std
        return normal_init(tensor, mean=mean, std=std, generator=generator)

    monkeypatch.setattr(torch.nn.init, 'normal_', record_normal)
    model = GPT(tiny_config())
    expected_std = 0.02 / (2 * model.config.n_layers) ** 0.5
    for block in model.blocks:
        assert initialization_std[id(block.ffn.w_gate.weight)] == 0.02
        assert initialization_std[id(block.ffn.w_up.weight)] == 0.02
        assert initialization_std[id(block.ffn.w_down.weight)] == pytest.approx(expected_std)


@pytest.mark.parametrize('overrides', [
    {'d_model': 25}, {'n_heads': 0}, {'n_layers': 0},
    {'max_seq_len': 0}, {'vocab_size': 0}, {'embd_dropout': -0.1},
])
def test_invalid_config_fails_clearly(overrides):
    with pytest.raises(ValueError):
        GPT(tiny_config(**overrides))


@pytest.mark.parametrize('tokens', [
    torch.tensor([1, 2]), torch.empty((1, 0), dtype=torch.long),
    torch.ones((1, 17), dtype=torch.long), torch.tensor([[71]]),
    torch.tensor([[-1]]), torch.tensor([[1.0]]),
])
def test_invalid_model_input_fails_clearly(tokens):
    with pytest.raises((ValueError, TypeError)):
        GPT(tiny_config())(tokens)
