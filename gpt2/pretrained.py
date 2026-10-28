"""Map real Hugging Face GPT-2 parameters into the handwritten GPT class."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .model import GPT, GPTConfig

DEFAULT_MODEL_ID = "openai-community/gpt2"
DEFAULT_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def resolve_pretrained_path(
    model_id: str | Path = DEFAULT_MODEL_ID,
    *,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
    filenames: Sequence[str] = ("config.json", "model.safetensors", "vocab.json", "merges.txt"),
) -> Path:
    """Resolve a local directory or Hub ID; pin the official default to a specific commit."""
    path = Path(model_id).expanduser()
    if path.is_dir():
        missing = [name for name in filenames if not (path / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Pretrained directory {path} is missing files: {', '.join(missing)}")
        return path.resolve()

    from huggingface_hub import snapshot_download

    selected_revision = revision or (DEFAULT_REVISION if str(model_id) == DEFAULT_MODEL_ID else None)
    resolved = Path(
        snapshot_download(
            repo_id=str(model_id),
            revision=selected_revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_files_only=local_files_only,
            allow_patterns=list(filenames),
        )
    )
    missing = [name for name in filenames if not (resolved / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Model {model_id} is missing files: {', '.join(missing)}")
    return resolved


def config_from_huggingface(raw: Mapping) -> GPTConfig:
    """Accept only GPT-2 decoder configurations this implementation can reproduce exactly."""
    from .model import GPTConfig

    if raw.get("model_type", "gpt2") != "gpt2":
        raise ValueError("Only GPT-2 architecture weights are supported")
    if raw.get("activation_function", "gelu_new") != "gelu_new":
        raise ValueError("This implementation requires the GPT-2 gelu_new activation")
    for name in ("add_cross_attention", "scale_attn_by_inverse_layer_idx", "reorder_and_upcast_attn"):
        if raw.get(name, False):
            raise ValueError(f"Unsupported nonstandard GPT-2 configuration: {name}=True")
    if not raw.get("scale_attn_weights", True):
        raise ValueError("This implementation requires scale_attn_weights=True")
    d_model = int(raw["n_embd"])
    if raw.get("n_inner") not in (None, 4 * d_model):
        raise ValueError("This implementation requires an FFN hidden dimension of 4*d_model")
    return GPTConfig(
        vocab_size=int(raw.get("vocab_size", 50257)),
        d_model=d_model,
        n_heads=int(raw["n_head"]),
        n_layers=int(raw["n_layer"]),
        max_seq_len=int(raw["n_positions"]),
        embd_dropout=float(raw.get("embd_pdrop", 0.1)),
        attn_dropout=float(raw.get("attn_pdrop", 0.1)),
        resid_dropout=float(raw.get("resid_pdrop", 0.1)),
        layer_norm_epsilon=float(raw.get("layer_norm_epsilon", 1e-5)),
    )


def load_gpt2_weights(
    my_model: GPT,
    hf_state_dict: Mapping[str, torch.Tensor],
    n_layer: int | None = None,
) -> GPT:
    """Validate all parameters before copy_; transpose HF Conv1D weights into nn.Linear layout.

    ``copy_`` preserves Parameter identity, device, and embedding/head weight tying.
    Shape checks alone are insufficient: square c_proj matrices also require transposition.
    """
    if n_layer is not None and n_layer != len(my_model.blocks):
        raise ValueError(f"n_layer={n_layer} does not match the model layer count: {len(my_model.blocks)}")

    # Official safetensors stores GPT2Model keys: wte/h/ln_f.
    # GPT2LMHeadModel.state_dict() adds the transformer. prefix.
    if "wte.weight" in hf_state_dict:
        if any(key.startswith("transformer.") for key in hf_state_dict):
            raise ValueError("Weights mix GPT2Model and GPT2LMHeadModel key conventions")
        hf_state_dict = {
            key if key == "lm_head.weight" else "transformer." + key: value
            for key, value in hf_state_dict.items()
        }

    # (handwritten parameter name, HF parameter name, transpose)
    mapping = [
        ("token_emb.weight", "transformer.wte.weight", False),
        ("pos_emb.weight", "transformer.wpe.weight", False),
        ("ln_f.weight", "transformer.ln_f.weight", False),
        ("ln_f.bias", "transformer.ln_f.bias", False),
    ]
    for i in range(len(my_model.blocks)):
        own, hf = f"blocks.{i}.", f"transformer.h.{i}."
        for target, source in (("ln1", "ln_1"), ("ln2", "ln_2")):
            for suffix in ("weight", "bias"):
                mapping.append((own + target + "." + suffix, hf + source + "." + suffix, False))
        for target, source in (
            ("attn.qkv_proj", "attn.c_attn"),
            ("attn.out_proj", "attn.c_proj"),
            ("ffn.fc1", "mlp.c_fc"),
            ("ffn.fc2", "mlp.c_proj"),
        ):
            mapping.append((own + target + ".weight", hf + source + ".weight", True))
            mapping.append((own + target + ".bias", hf + source + ".bias", False))

    target_state = my_model.state_dict()
    expected_targets = {target for target, _, _ in mapping} | {"head.weight"}
    if set(target_state) != expected_targets:
        raise ValueError("Model parameter structure mismatch; refusing a partial weight load")
    required = {source for _, source, _ in mapping}
    missing = required - set(hf_state_dict)
    # Older Transformers versions may store these two nontrainable causal mask buffers.
    allowed_buffers = {
        f"transformer.h.{i}.attn.{name}"
        for i in range(len(my_model.blocks))
        for name in ("bias", "masked_bias")
    }
    unexpected = set(hf_state_dict) - required - allowed_buffers - {"lm_head.weight"}
    if missing or unexpected:
        raise ValueError(f"Weight key mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")

    copies = []
    for target_name, source_name, transpose in mapping:
        source = hf_state_dict[source_name]
        if not isinstance(source, torch.Tensor) or not source.is_floating_point():
            raise ValueError(f"{source_name} must be a floating-point Tensor")
        if transpose:
            if source.ndim != 2:
                raise ValueError(f"{source_name} must be a two-dimensional matrix")
            source = source.t()
        target = target_state[target_name]
        if source.shape != target.shape:
            raise ValueError(
                f"{source_name} mapped to {target_name} has a shape mismatch: "
                f"source {tuple(source.shape)}, target {tuple(target.shape)}"
            )
        copies.append((target, source))

    if "lm_head.weight" in hf_state_dict:
        head = hf_state_dict["lm_head.weight"]
        embedding = hf_state_dict["transformer.wte.weight"]
        if not isinstance(head, torch.Tensor) or head.shape != embedding.shape or not torch.equal(head, embedding):
            raise ValueError("GPT-2 lm_head.weight must exactly match the token embedding")
    if my_model.head.weight is not my_model.token_emb.weight:
        raise ValueError("Tie token_emb.weight and head.weight before loading GPT-2 weights")

    with torch.no_grad():
        for target, source in copies:
            target.copy_(source)
    return my_model


def from_pretrained(
    model_id: str | Path = DEFAULT_MODEL_ID,
    *,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
) -> GPT:
    """Load real safetensors; the handwritten model performs all forward passes and generation."""
    from safetensors.torch import load_file

    from .model import GPT

    path = resolve_pretrained_path(
        model_id,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        revision=revision,
        filenames=("config.json", "model.safetensors"),
    )
    with (path / "config.json").open(encoding="utf-8") as stream:
        config = config_from_huggingface(json.load(stream))
    model = GPT(config)
    load_gpt2_weights(model, load_file(str(path / "model.safetensors"), device="cpu"))
    model.pretrained = {
        "model_id": str(model_id),
        "revision": revision or (DEFAULT_REVISION if str(model_id) == DEFAULT_MODEL_ID else None),
        "source": str(path),
    }
    return model.eval()
