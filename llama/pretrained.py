"""Load standard, unscaled Hugging Face LLaMA weights into the handwritten model."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .model import LlamaConfig, LlamaForCausalLM


def config_from_huggingface(raw: Mapping) -> LlamaConfig:
    """Accept only configurations whose forward computation is supported exactly."""
    from .model import LlamaConfig

    if raw.get("model_type") != "llama":
        raise ValueError("Only model_type='llama' is supported")
    if raw.get("hidden_act", "silu") != "silu":
        raise ValueError("LLaMA loading requires hidden_act='silu'")
    for name in ("attention_bias", "mlp_bias", "tie_word_embeddings", "is_encoder_decoder", "add_cross_attention"):
        if raw.get(name, False):
            raise ValueError(f"Unsupported LLaMA configuration: {name}=True")
    for name in ("quantization_config", "sliding_window"):
        if raw.get(name) is not None:
            raise ValueError(f"Unsupported LLaMA configuration: {name}")
    if raw.get("pretraining_tp", 1) != 1:
        raise ValueError("Only pretraining_tp=1 is supported")
    if raw.get("partial_rotary_factor", 1.0) != 1.0:
        raise ValueError("Only full-head rotary embeddings are supported")

    required = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "max_position_embeddings")
    missing = [name for name in required if name not in raw]
    if missing:
        raise ValueError(f"Missing LLaMA configuration fields: {missing}")

    rope_theta = raw.get("rope_theta", 10000.0)
    for name in ("rope_scaling", "rope_parameters"):
        parameters = raw.get(name)
        if parameters is None:
            continue
        if not isinstance(parameters, Mapping):
            raise ValueError(f"{name} must be an object describing default RoPE")
        if any(parameters.get(key, "default") != "default" for key in ("type", "rope_type")):
            raise ValueError("Only default, unscaled RoPE is supported; scaled LLaMA variants are not supported")
        if set(parameters) - {"type", "rope_type", "rope_theta"}:
            raise ValueError(f"Unsupported {name} fields; only default, unscaled RoPE is supported")
        if "rope_theta" in parameters:
            if "rope_theta" in raw and parameters["rope_theta"] != raw["rope_theta"]:
                raise ValueError("Conflicting rope_theta values in the configuration")
            rope_theta = parameters["rope_theta"]

    num_key_value_heads = raw.get("num_key_value_heads")
    config = LlamaConfig(
        **{name: raw[name] for name in required},
        num_key_value_heads=raw["num_attention_heads"] if num_key_value_heads is None else num_key_value_heads,
        rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
        rope_theta=rope_theta,
        attention_dropout=raw.get("attention_dropout", 0.0),
        initializer_range=raw.get("initializer_range", 0.02),
    )
    if raw.get("head_dim") not in (None, config.hidden_size // config.num_attention_heads):
        raise ValueError("Explicit head_dim must equal hidden_size / num_attention_heads")
    return config


def load_llama_weights(
    model: LlamaForCausalLM,
    state_dict: Mapping[str, torch.Tensor],
) -> LlamaForCausalLM:
    """Validate the entire state before copying; HF Linear weights need no transpose.

    Both embedding and output weights must be present. Their destination Parameters
    remain independent, even if a checkpoint happens to contain equal values.
    """
    target_state = model.state_dict()
    missing = set(target_state) - set(state_dict)
    unexpected = set(state_dict) - set(target_state)
    if missing or unexpected:
        raise ValueError(f"Weight key mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    if model.lm_head.weight is model.model.embed_tokens.weight:
        raise ValueError("LLaMA requires independent embedding and lm_head Parameters")
    if (model.lm_head.weight.untyped_storage().data_ptr()
            == model.model.embed_tokens.weight.untyped_storage().data_ptr()):
        raise ValueError("LLaMA embedding and lm_head must not share storage")

    copies = []
    for name, target in target_state.items():
        source = state_dict[name]
        if (not isinstance(source, torch.Tensor) or not source.is_floating_point()
                or source.layout != torch.strided or source.is_meta):
            raise ValueError(f"{name} must be a dense, materialized floating-point tensor")
        if source.shape != target.shape:
            raise ValueError(f"{name} shape mismatch: source {tuple(source.shape)}, target {tuple(target.shape)}")
        if target.is_meta:
            raise ValueError("Materialize the destination model before loading weights")
        copies.append((target, source))

    with torch.no_grad():
        for target, source in copies:
            target.copy_(source)
    return model


def _read_index(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index must contain a nonempty weight_map")
    for key, filename in weight_map.items():
        if not isinstance(key, str) or not isinstance(filename, str):
            raise ValueError("Safetensors weight_map entries must be strings")
        if Path(filename).name != filename or not filename.endswith(".safetensors") or "\\" in filename:
            raise ValueError("Safetensors shard names must be plain .safetensors filenames")
    return weight_map


def _load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Read a single file or validate every shard against the HF index."""
    from safetensors.torch import load_file

    single = path / "model.safetensors"
    if single.is_file():
        return load_file(str(single), device="cpu")
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json in {path}")
    weight_map = _read_index(index)
    state = {}
    for filename in sorted(set(weight_map.values())):
        shard = path / filename
        if not shard.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard}")
        tensors = load_file(str(shard), device="cpu")
        expected = {name for name, mapped_filename in weight_map.items() if mapped_filename == filename}
        if set(tensors) != expected:
            raise ValueError(f"Safetensors shard {filename} does not match its weight_map entries")
        state.update(tensors)
    return state


def from_pretrained(
    model_id: str | Path,
    *,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
    dtype: torch.dtype | None = None,
    device: str | torch.device = "cpu",
) -> LlamaForCausalLM:
    """Load standard HF safetensors, including sharded checkpoints, without HF model code.

    Parameters are created on meta and materialized directly in the requested
    dtype, avoiding a temporary full float32 model. Source safetensors tensors and
    destination parameters still coexist; this is not quantized or offloaded loading.
    A model ID is explicit so calling this function never selects a large download
    by default. Hub authentication, if needed, uses the user's existing HF login.
    """
    from .model import LlamaForCausalLM, LlamaRotaryEmbedding

    if dtype is not None and dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("dtype must be float16, bfloat16, float32, float64, or None")
    target_device = torch.device(device)
    target_dtype = dtype if dtype is not None else torch.float32
    if target_device.type == "meta":
        raise ValueError("Pretrained weights require a materialized device, not meta")
    local_path = Path(model_id).expanduser()
    is_local = local_path.is_dir()
    selected_revision = revision
    if is_local:
        path = local_path.resolve()
        config_file = path / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        def download(filename: str) -> Path:
            return Path(hf_hub_download(
                repo_id=str(model_id), filename=filename, revision=selected_revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                local_files_only=local_files_only,
            ))

        config_file = download("config.json")
        path = config_file.parent
        # Hub cache snapshots are commit-addressed; keep config and weights on one revision.
        if len(path.name) == 40 and all(character in "0123456789abcdef" for character in path.name):
            selected_revision = path.name

    with config_file.open(encoding="utf-8") as stream:
        config = config_from_huggingface(json.load(stream))
    # Validate architecture semantics before requesting any remote model weights.
    if not is_local:
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        try:
            index = download("model.safetensors.index.json")
        except (EntryNotFoundError, LocalEntryNotFoundError):
            download("model.safetensors")
        else:
            for filename in sorted(set(_read_index(index).values())):
                download(filename)

    state = _load_safetensors(path)
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    model.to(dtype=target_dtype)
    model.to_empty(device=target_device)
    # to_empty allocates uninitialized nonpersistent buffers as well as weights.
    # Recompute RoPE on the actual device before any forward pass can use it.
    with torch.device(target_device):
        model.model.rotary_emb = LlamaRotaryEmbedding(config).to(dtype=target_dtype)
    load_llama_weights(model, state)
    model.pretrained = {"model_id": str(model_id), "revision": selected_revision, "source": str(path)}
    return model.eval()
