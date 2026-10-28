"""Offline tests for causality, tied parameters, and trainability."""

import pytest
import torch

from gpt2.model import GPT, GPTConfig


def tiny_config(**overrides):
    values = dict(vocab_size=71, d_model=24, n_heads=4, n_layers=2,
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
        assert block.ffn.fc1.weight.grad is not None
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
