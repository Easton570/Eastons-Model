"""Offline loading and exact-mapping checks against independently constructed HF LLaMA."""

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig as HFConfig, LlamaForCausalLM as HFModel

from llama.model import LlamaForCausalLM
from llama.pretrained import config_from_huggingface, from_pretrained, load_llama_weights


@pytest.fixture(scope="module")
def reference():
    torch.manual_seed(1701)
    config = HFConfig(vocab_size=71, hidden_size=24, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=16, rms_norm_eps=1e-5, rope_theta=10000.0,
                      attention_dropout=0.0, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    return HFModel(config).eval()


def new_model(reference):
    return LlamaForCausalLM(config_from_huggingface(reference.config.to_dict())).eval()


def tokens():
    return torch.tensor([[2, 3, 5, 7, 11], [13, 17, 19, 23, 29]])


def assert_logits_match(model, reference):
    with torch.no_grad():
        torch.testing.assert_close(model(tokens()), reference(tokens()).logits, atol=2e-5, rtol=2e-5)


def test_all_logits_match_huggingface_with_direct_weight_mapping(reference):
    model = new_model(reference)
    parameter_ids = {name: id(parameter) for name, parameter in model.named_parameters()}
    assert load_llama_weights(model, reference.state_dict()) is model
    assert {name: id(parameter) for name, parameter in model.named_parameters()} == parameter_ids
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, reference.state_dict()[name], atol=0, rtol=0)
    assert_logits_match(model, reference)


@pytest.mark.parametrize("damage", ["missing_head", "shape", "unknown", "integer", "meta"])
def test_invalid_checkpoint_is_rejected_before_any_copy(reference, damage):
    model = new_model(reference)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    state = {name: value.clone() for name, value in reference.state_dict().items()}
    if damage == "missing_head":
        del state["lm_head.weight"]
    elif damage == "shape":
        state["model.layers.1.self_attn.k_proj.weight"] = torch.zeros(24, 24)
    elif damage == "unknown":
        state["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(24)
    elif damage == "integer":
        state["model.norm.weight"] = torch.ones(24, dtype=torch.long)
    else:
        state["model.norm.weight"] = torch.ones(24, device="meta")
    with pytest.raises(ValueError):
        load_llama_weights(model, state)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)


def test_tied_destination_is_rejected(reference):
    model = new_model(reference)
    model.lm_head.weight = model.model.embed_tokens.weight
    with pytest.raises(ValueError, match="independent"):
        load_llama_weights(model, reference.state_dict())


@pytest.mark.parametrize("sharded", [False, True])
def test_local_single_and_sharded_safetensors(reference, tmp_path, sharded):
    reference.save_pretrained(tmp_path, safe_serialization=True,
                              max_shard_size="10KB" if sharded else "1GB")
    assert (tmp_path / "model.safetensors.index.json").exists() == sharded
    model = from_pretrained(tmp_path, local_files_only=True)
    assert not model.training
    assert model.config.hidden_size == 24
    assert model.config.intermediate_size == 64
    assert model.config.num_key_value_heads == 2
    assert model.pretrained["source"] == str(tmp_path)
    assert_logits_match(model, reference)


def test_local_loading_supports_explicit_dtype(reference, tmp_path):
    reference.save_pretrained(tmp_path, safe_serialization=True)
    model = from_pretrained(tmp_path, local_files_only=True, dtype=torch.float64)
    assert all(parameter.dtype == torch.float64 for parameter in model.parameters())
    assert torch.isfinite(model(tokens())).all()


@pytest.mark.parametrize("dtype", [None, torch.float16, torch.bfloat16, torch.float64])
def test_meta_loading_materializes_once_and_rebuilds_rope(reference, tmp_path, monkeypatch, dtype):
    reference.save_pretrained(tmp_path, safe_serialization=True)
    target_dtype = torch.float32 if dtype is None else dtype
    expected = new_model(reference).to(dtype=target_dtype)
    load_llama_weights(expected, reference.state_dict())
    with torch.no_grad():
        expected_logits = expected(tokens())

    initialized_on = []
    materialized_dtypes = []
    original_init = LlamaForCausalLM.__init__
    original_to_empty = torch.nn.Module.to_empty

    def record_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        initialized_on.append({parameter.device.type for parameter in self.parameters()})

    def poison_empty_buffers(self, *args, **kwargs):
        assert all(parameter.is_meta for parameter in self.parameters())
        materialized_dtypes.append({parameter.dtype for parameter in self.parameters()})
        result = original_to_empty(self, *args, **kwargs)
        self.model.rotary_emb.cos.fill_(float("nan"))
        self.model.rotary_emb.sin.fill_(float("nan"))
        return result

    monkeypatch.setattr(LlamaForCausalLM, "__init__", record_init)
    monkeypatch.setattr(torch.nn.Module, "to_empty", poison_empty_buffers)
    model = from_pretrained(tmp_path, local_files_only=True, dtype=dtype, device="cpu")
    assert initialized_on == [{"meta"}]
    assert materialized_dtypes == [{target_dtype}]
    assert all(parameter.device.type == "cpu" and parameter.dtype == target_dtype
               for parameter in model.parameters())
    for name in ("cos", "sin"):
        actual_table = getattr(model.model.rotary_emb, name)
        expected_table = getattr(expected.model.rotary_emb, name)
        assert actual_table.device.type == "cpu" and torch.isfinite(actual_table).all()
        torch.testing.assert_close(actual_table, expected_table, atol=0, rtol=0)
    assert model.lm_head.weight.untyped_storage().data_ptr() != model.model.embed_tokens.weight.untyped_storage().data_ptr()
    with torch.no_grad():
        torch.testing.assert_close(model(tokens()), expected_logits, atol=0, rtol=0)


@pytest.mark.parametrize("updates", [
    {"model_type": "mistral"}, {"hidden_act": "gelu"}, {"attention_bias": True},
    {"mlp_bias": True}, {"tie_word_embeddings": True}, {"head_dim": 8},
    {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}},
    {"rope_scaling": {"type": "linear", "factor": 2.0}},
    {"rope_parameters": {"rope_type": "dynamic", "factor": 2.0}},
    # Build the conflict explicitly: newer Transformers stores theta only in rope_parameters.
    {"rope_theta": 10000.0, "rope_parameters": {"rope_type": "default", "rope_theta": 5000.0}},
    {"partial_rotary_factor": 0.5}, {"sliding_window": 16},
    {"quantization_config": {"load_in_4bit": True}}, {"pretraining_tp": 2},
    {"num_key_value_heads": 0},
])
def test_unsupported_configuration_is_rejected(reference, updates):
    raw = reference.config.to_dict()
    raw.update(updates)
    with pytest.raises(ValueError):
        config_from_huggingface(raw)


def test_default_rope_parameters_and_missing_kv_heads(reference):
    raw = reference.config.to_dict()
    raw.pop("rope_theta", None)
    del raw["num_key_value_heads"]
    raw["rope_parameters"] = {"rope_type": "default", "rope_theta": 256.0}
    config = config_from_huggingface(raw)
    assert config.rope_theta == 256.0
    assert config.num_key_value_heads == config.num_attention_heads == 4


@pytest.mark.parametrize("damage", ["missing_shard", "wrong_shard", "traversal"])
def test_malformed_shard_index_is_rejected(reference, tmp_path, damage):
    (tmp_path / "config.json").write_text(reference.config.to_json_string())
    state = reference.state_dict()
    weight_map = {name: "model-00001-of-00001.safetensors" for name in state}
    if damage == "traversal":
        weight_map["lm_head.weight"] = "../outside.safetensors"
    elif damage == "wrong_shard":
        save_file({"lm_head.weight": state["lm_head.weight"]},
                  str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    with pytest.raises((ValueError, FileNotFoundError)):
        from_pretrained(tmp_path, local_files_only=True)


def test_unsupported_config_fails_before_weights_are_needed(reference, tmp_path):
    raw = reference.config.to_dict()
    raw["rope_scaling"] = {"rope_type": "linear", "factor": 2.0}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="unscaled"):
        from_pretrained(tmp_path, local_files_only=True)


def test_hub_options_and_revision_are_forwarded_without_network(reference, tmp_path, monkeypatch):
    from huggingface_hub.errors import EntryNotFoundError

    snapshot = tmp_path / ("a" * 40)
    reference.save_pretrained(snapshot, safe_serialization=True)
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        if kwargs["filename"] == "model.safetensors.index.json":
            raise EntryNotFoundError("This test checkpoint has a single file")
        return str(snapshot / kwargs["filename"])

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    model = from_pretrained("example/fixture", cache_dir=tmp_path / "cache",
                            local_files_only=True, revision="test-branch")
    assert [call["filename"] for call in calls] == [
        "config.json", "model.safetensors.index.json", "model.safetensors",
    ]
    assert calls[0]["revision"] == "test-branch"
    assert all(call["revision"] == "a" * 40 for call in calls[1:])
    assert all(call["local_files_only"] and call["repo_id"] == "example/fixture" for call in calls)
    assert all(call["cache_dir"] == str(tmp_path / "cache") for call in calls)
    assert model.pretrained["revision"] == "a" * 40
    assert_logits_match(model, reference)
