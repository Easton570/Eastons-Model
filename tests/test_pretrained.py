"""Verify the complete mapping against independent HF models without downloading weights."""

import pytest
import torch
from transformers import GPT2Config as HFConfig, GPT2LMHeadModel

from legacy.gpt2_model import GPT, GPTConfig
from gpt2.pretrained import load_gpt2_weights


@pytest.fixture(scope='module')
def reference():
    torch.manual_seed(2026)
    config = HFConfig(vocab_size=71, n_positions=16, n_ctx=16, n_embd=24,
                      n_head=4, n_layer=2, resid_pdrop=0.0, embd_pdrop=0.0,
                      attn_pdrop=0.0, activation_function='gelu_new',
                      layer_norm_epsilon=1e-5)
    config._attn_implementation = 'eager'
    return GPT2LMHeadModel(config).eval()


def new_model():
    return GPT(GPTConfig(vocab_size=71, d_model=24, n_heads=4, n_layers=2,
                         max_seq_len=16, embd_dropout=0.0, attn_dropout=0.0,
                         resid_dropout=0.0))


def test_every_logit_matches_independent_huggingface_model(reference):
    model = new_model().eval()
    assert load_gpt2_weights(model, reference.state_dict()) is model
    tokens = torch.tensor([[2, 3, 5, 7, 11, 13], [17, 19, 23, 29, 31, 37]])
    with torch.no_grad():
        expected = reference(tokens).logits
        actual = model(tokens)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_all_four_conv1d_matrices_are_transposed(reference):
    model = load_gpt2_weights(new_model(), reference.state_dict())
    source = reference.state_dict()
    for index, block in enumerate(model.blocks):
        prefix = f'transformer.h.{index}.'
        for destination, key in [
            (block.attn.qkv_proj.weight, 'attn.c_attn.weight'),
            (block.attn.out_proj.weight, 'attn.c_proj.weight'),
            (block.ffn.fc1.weight, 'mlp.c_fc.weight'),
            (block.ffn.fc2.weight, 'mlp.c_proj.weight'),
        ]:
            torch.testing.assert_close(destination, source[prefix + key].T,
                                       atol=0, rtol=0)
    assert model.head.weight is model.token_emb.weight


@pytest.mark.parametrize('damage', ['missing', 'shape', 'unknown', 'untied'])
def test_invalid_checkpoint_does_not_partially_modify_model(reference, damage):
    model = new_model()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    state = {key: value.clone() for key, value in reference.state_dict().items()}
    if damage == 'missing':
        del state['transformer.ln_f.bias']
    elif damage == 'shape':
        state['transformer.h.1.mlp.c_proj.bias'] = torch.zeros(25)
    elif damage == 'unknown':
        state['transformer.h.99.mlp.c_proj.bias'] = torch.zeros(24)
    else:
        state['lm_head.weight'][0, 0] += 1
    with pytest.raises((ValueError, KeyError, RuntimeError)):
        load_gpt2_weights(model, state)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)


def test_safetensors_style_checkpoint_can_omit_duplicate_lm_head(reference):
    state = dict(reference.state_dict())
    del state['lm_head.weight']
    model = load_gpt2_weights(new_model(), state)
    assert model.head.weight is model.token_emb.weight
    torch.testing.assert_close(model.head.weight, state['transformer.wte.weight'],
                               atol=0, rtol=0)


def test_official_raw_safetensors_names_and_historical_buffers_match_reference(reference):
    # Official files use GPT2Model wte/h/ln_f keys instead of LMHeadModel transformer.* keys.
    state = dict(reference.transformer.state_dict())
    for index in range(2):
        state[f'h.{index}.attn.bias'] = torch.tril(
            torch.ones((1, 1, 16, 16), dtype=torch.bool))
        state[f'h.{index}.attn.masked_bias'] = torch.tensor(-1e4)
    model = load_gpt2_weights(new_model(), state).eval()
    ids = torch.tensor([[2, 3, 5, 7], [11, 13, 17, 19]])
    with torch.no_grad():
        torch.testing.assert_close(model(ids), reference(ids).logits,
                                   atol=2e-5, rtol=2e-5)
    assert model.head.weight is model.token_emb.weight


def test_mixed_raw_and_transformer_prefixes_reject_before_mutation(reference):
    model = new_model()
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    state = dict(reference.transformer.state_dict())
    state['transformer.ln_f.bias'] = state['ln_f.bias']
    with pytest.raises(ValueError):
        load_gpt2_weights(model, state)
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, before[key], atol=0, rtol=0)


def test_raw_official_name_shape_mismatch_rejects_before_mutation(reference):
    model = new_model()
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    state = dict(reference.transformer.state_dict())
    state['h.1.mlp.c_proj.bias'] = torch.zeros(25)
    with pytest.raises(ValueError):
        load_gpt2_weights(model, state)
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, before[key], atol=0, rtol=0)


@pytest.mark.parametrize("raw_names", [False, True])
def test_experimental_architecture_rejects_gpt2_weights_without_mutation(reference, raw_names):
    from gpt2.model import GPT as ExperimentalGPT, GPTConfig as ExperimentalConfig

    model = ExperimentalGPT(ExperimentalConfig(
        vocab_size=71, d_model=24, n_heads=4, n_layers=2, max_seq_len=16,
        embd_dropout=0.0, attn_dropout=0.0, resid_dropout=0.0,
    ))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    state = reference.transformer.state_dict() if raw_names else reference.state_dict()
    with pytest.raises(ValueError, match="Model parameter structure mismatch"):
        load_gpt2_weights(model, state)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
