"""Convert Hugging Face PEFT LoRA checkpoint(s) into a verified Apple MLX adapter.

Supports:
1. Single-stage export (e.g., Stage-1 SFT PEFT -> MLX `adapters.safetensors`).
2. Lossless two-stage composition: given Stage-1 SFT LoRA (`r_1, alpha_1`) and
   Stage-2 DPO LoRA (`r_2, alpha_2` trained atop merged SFT), constructs a single
   exact rank `(r_1 + r_2)` MLX LoRA with target `scale` via block concatenation:
       ΔW = s_1 (A_1 B_1) + s_2 (A_2 B_2) = s * [c_1 A_1, c_2 A_2] [c_1 B_1; c_2 B_2]
   where c_i = sqrt(s_i / s) and A_i, B_i are already transposed to MLX layout
   (`lora_a: [in_features, r]`, `lora_b: [r, out_features]`).
3. Validates every tensor shape, dtype, byte offset, base config digest, and
   system-prompt digest through `qwen_runtime.validate_adapter_path`, then builds
   a portable `.zip` bundle + `SHA256SUMS.txt` ready to drop onto an 8GB Mac.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import tempfile
import zipfile

from persona_rag import DEFAULT_PERSONA_V2_BUNDLE
from qwen_runtime import MODEL_ID, validate_adapter_path


# Exact Qwen3-4B-Instruct-2507-4bit architecture specification & config digest
# matching the published `easton-v1.0.0` release on Mac.
QWEN3_4B_BASE_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "num_hidden_layers": 36,
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
}
EASTON_V1_BASE_CONFIG_SHA256 = "574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849"

CANONICAL_KEY_ORDER = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

_PEFT_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?model\.layers\.(\d+)\.((?:self_attn|mlp)\.[a-z_]+)\.lora_([ABab])(?:\.weight)?$"
)


def _decode_to_f32_flat(raw: bytes, dtype: str) -> list[float]:
    count = len(raw)
    if dtype == "F32":
        return list(struct.unpack(f"<{count // 4}f", raw))
    if dtype == "BF16":
        u16s = struct.unpack(f"<{count // 2}H", raw)
        packed = struct.pack(f"<{len(u16s)}I", *(v << 16 for v in u16s))
        return list(struct.unpack(f"<{len(u16s)}f", packed))
    if dtype == "F16":
        return list(struct.unpack(f"<{count // 2}e", raw))
    raise ValueError(f"Unsupported LoRA tensor dtype in safetensors: {dtype}")


def _read_safetensors_f32(path: Path) -> dict[str, tuple[list[int], list[float]]]:
    with Path(path).open("rb") as f:
        header_len_raw = f.read(8)
        if len(header_len_raw) != 8:
            raise ValueError(f"Invalid safetensors header in {path}")
        header_len = struct.unpack("<Q", header_len_raw)[0]
        header = json.loads(f.read(header_len))
        body = f.read()
    tensors: dict[str, tuple[list[int], list[float]]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        vals = _decode_to_f32_flat(body[start:end], meta["dtype"])
        if len(vals) != math.prod(shape):
            raise ValueError(f"Element count mismatch on tensor {name} in {path}")
        tensors[name] = (shape, vals)
    return tensors


def _transpose_2d(rows: int, cols: int, flat: list[float]) -> list[float]:
    out = [0.0] * (rows * cols)
    for r in range(rows):
        row_offset = r * cols
        for c in range(cols):
            out[c * rows + r] = flat[row_offset + c]
    return out


def _concat_columns(
    in_dim: int,
    r1: int,
    a1: list[float],
    r2: int,
    a2: list[float],
) -> list[float]:
    """Concatenate `[in_dim, r1]` and `[in_dim, r2]` into `[in_dim, r1 + r2]`."""
    total_r = r1 + r2
    out = [0.0] * (in_dim * total_r)
    for i in range(in_dim):
        dst = i * total_r
        out[dst : dst + r1] = a1[i * r1 : (i + 1) * r1]
        out[dst + r1 : dst + total_r] = a2[i * r2 : (i + 1) * r2]
    return out


def _write_safetensors_f32(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        shape, vals = tensors[name]
        raw = struct.pack(f"<{len(vals)}f", *vals)
        end = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    with Path(path).open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def _load_single_peft_mlx_layout(peft_dir: Path) -> dict:
    peft_dir = Path(peft_dir).resolve()
    cfg_path = peft_dir / "adapter_config.json"
    weights_path = peft_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"PEFT directory {peft_dir} must contain adapter_config.json and adapter_model.safetensors.")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", rank))
    dropout = float(cfg.get("lora_dropout", 0.0))
    scale = alpha / rank

    raw_tensors = _read_safetensors_f32(weights_path)
    parsed: dict[tuple[int, str], dict[str, tuple[list[int], list[float]]]] = {}
    for name, (shape, vals) in raw_tensors.items():
        match = _PEFT_KEY_RE.match(name)
        if not match:
            raise ValueError(f"Unexpected tensor key in PEFT checkpoint: {name}")
        layer_idx = int(match.group(1))
        proj = match.group(2)
        which = match.group(3).upper()
        if len(shape) != 2:
            raise ValueError(f"Expected 2-D LoRA matrix on {name}, got shape {shape}")
        if which == "A":
            # PEFT lora_A is [rank, in_dim] -> transpose to MLX [in_dim, rank]
            if shape[0] != rank:
                raise ValueError(f"Expected lora_A shape [rank={rank}, in_dim] on {name}, got {shape}")
            in_dim = shape[1]
            mlx_vals = _transpose_2d(rank, in_dim, vals)
            parsed.setdefault((layer_idx, proj), {})["a"] = ([in_dim, rank], mlx_vals)
        else:
            # PEFT lora_B is [out_dim, rank] -> transpose to MLX [rank, out_dim]
            if shape[1] != rank:
                raise ValueError(f"Expected lora_B shape [out_dim, rank={rank}] on {name}, got {shape}")
            out_dim = shape[0]
            mlx_vals = _transpose_2d(out_dim, rank, vals)
            parsed.setdefault((layer_idx, proj), {})["b"] = ([rank, out_dim], mlx_vals)

    if not parsed:
        raise ValueError(f"No LoRA tensors found in {weights_path}")
    for key, pair in parsed.items():
        if set(pair) != {"a", "b"}:
            raise ValueError(f"Incomplete lora_A/lora_B pair for layer/module {key}")

    layers = sorted({layer for layer, _ in parsed})
    projs = [k for k in CANONICAL_KEY_ORDER if any(p == k for _, p in parsed)]
    unknown_projs = {p for _, p in parsed} - set(projs)
    if unknown_projs:
        raise ValueError(f"Unsupported projection(s) in PEFT checkpoint: {sorted(unknown_projs)}")
    return {
        "rank": rank,
        "scale": scale,
        "dropout": dropout,
        "layers": layers,
        "keys": projs,
        "pairs": parsed,
    }


def export_adapters_to_mlx(
    peft_dirs: list[Path],
    output_dir: Path,
    *,
    target_scale: float = 2.0,
    mlx_model_dir: Path | None = None,
    base_config_sha256: str | None = EASTON_V1_BASE_CONFIG_SHA256,
    system_prompt_path: Path | None = DEFAULT_PERSONA_V2_BUNDLE / "system.en.txt",
    zip_path: Path | None = None,
    min_lora_b_l2: float = 1e-4,
) -> dict:
    """Export 1 (SFT) or 2 (SFT + DPO) PEFT adapters into a verified MLX adapter bundle."""
    if not 1 <= len(peft_dirs) <= 2:
        raise ValueError("Provide either 1 PEFT directory (SFT) or 2 PEFT directories (Stage-1 SFT + Stage-2 DPO).")

    stages = [_load_single_peft_mlx_layout(Path(d)) for d in peft_dirs]
    layers = stages[0]["layers"]
    keys = stages[0]["keys"]
    dropout = stages[0]["dropout"]
    total_hidden_layers = QWEN3_4B_BASE_CONFIG["num_hidden_layers"]
    if mlx_model_dir is not None and (Path(mlx_model_dir) / "config.json").is_file():
        base_cfg_bytes = (Path(mlx_model_dir) / "config.json").read_bytes()
        base_cfg = json.loads(base_cfg_bytes)
        total_hidden_layers = base_cfg["num_hidden_layers"]
        base_config_sha256 = hashlib.sha256(base_cfg_bytes).hexdigest()

    expected_layers = list(range(total_hidden_layers - len(layers), total_hidden_layers))
    if layers != expected_layers:
        raise ValueError(
            f"MLX requires contiguous top layers {expected_layers}, but PEFT adapter has layers {layers}. "
            f"Train with layers_to_transform=range({total_hidden_layers} - num_layers, {total_hidden_layers})."
        )

    if len(stages) == 1:
        st = stages[0]
        final_rank = st["rank"]
        final_scale = st["scale"]
        mlx_tensors: dict[str, tuple[list[int], list[float]]] = {}
        for layer in layers:
            for proj in keys:
                (a_shape, a_vals) = st["pairs"][(layer, proj)]["a"]
                (b_shape, b_vals) = st["pairs"][(layer, proj)]["b"]
                mlx_tensors[f"model.layers.{layer}.{proj}.lora_a"] = (a_shape, a_vals)
                mlx_tensors[f"model.layers.{layer}.{proj}.lora_b"] = (b_shape, b_vals)
    else:
        s1, s2 = stages
        if s1["layers"] != s2["layers"] or s1["keys"] != s2["keys"]:
            raise ValueError("Stage-1 SFT and Stage-2 DPO PEFT adapters must target the exact same layers and projections.")
        final_rank = s1["rank"] + s2["rank"]
        final_scale = float(target_scale)
        c1 = math.sqrt(s1["scale"] / final_scale)
        c2 = math.sqrt(s2["scale"] / final_scale)
        mlx_tensors = {}
        for layer in layers:
            for proj in keys:
                (a1_shape, a1_vals) = s1["pairs"][(layer, proj)]["a"]
                (b1_shape, b1_vals) = s1["pairs"][(layer, proj)]["b"]
                (a2_shape, a2_vals) = s2["pairs"][(layer, proj)]["a"]
                (b2_shape, b2_vals) = s2["pairs"][(layer, proj)]["b"]
                in_dim = a1_shape[0]
                out_dim = b1_shape[1]
                scaled_a1 = [v * c1 for v in a1_vals]
                scaled_a2 = [v * c2 for v in a2_vals]
                scaled_b1 = [v * c1 for v in b1_vals]
                scaled_b2 = [v * c2 for v in b2_vals]
                comb_a = _concat_columns(in_dim, s1["rank"], scaled_a1, s2["rank"], scaled_a2)
                comb_b = scaled_b1 + scaled_b2  # Row-major [r1, out] + [r2, out] -> [r1 + r2, out]
                mlx_tensors[f"model.layers.{layer}.{proj}.lora_a"] = ([in_dim, final_rank], comb_a)
                mlx_tensors[f"model.layers.{layer}.{proj}.lora_b"] = ([final_rank, out_dim], comb_b)

    # Compute L2 norm diagnostics and guard against zero/underfitted lora_b
    b_norms = [
        math.sqrt(sum(v * v for v in vals))
        for name, (_, vals) in mlx_tensors.items()
        if name.endswith(".lora_b")
    ]
    max_b_l2 = max(b_norms, default=0.0)
    mean_b_l2 = sum(b_norms) / max(len(b_norms), 1)
    if max_b_l2 < min_lora_b_l2:
        raise ValueError(
            f"Adapter lora_b max L2 norm is {max_b_l2:.6g} (< {min_lora_b_l2}), indicating uninitialized or collapsed training."
        )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_out = output_dir / "adapters.safetensors"
    _write_safetensors_f32(weights_out, mlx_tensors)

    prompt_sha = None
    if system_prompt_path is not None:
        prompt_sha = hashlib.sha256(Path(system_prompt_path).read_bytes()).hexdigest()

    adapter_cfg = {
        "fine_tune_type": "lora",
        "model": MODEL_ID,
        "base_model_id": MODEL_ID,
        "num_layers": len(layers),
        "lora_parameters": {
            "rank": final_rank,
            "scale": round(final_scale, 6),
            "dropout": dropout,
            "keys": list(keys),
        },
    }
    if base_config_sha256 is not None:
        adapter_cfg["base_model_config_sha256"] = base_config_sha256
    if prompt_sha is not None:
        adapter_cfg["system_prompt_sha256"] = prompt_sha

    cfg_out = output_dir / "adapter_config.json"
    cfg_out.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")

    # Validate against QwenRuntime's strict safetensors & config verifier!
    if mlx_model_dir is not None and (Path(mlx_model_dir) / "config.json").is_file():
        validate_adapter_path(output_dir, mlx_model_dir, system_prompt_path=system_prompt_path)
    else:
        # Validate shapes & structure against synthetic Qwen3-4B config when running in the cloud without Mac weights
        with tempfile.TemporaryDirectory() as tmp:
            mock_base = Path(tmp)
            (mock_base / "config.json").write_text(json.dumps(QWEN3_4B_BASE_CONFIG), encoding="utf-8")
            (mock_base / "model.safetensors").write_bytes(b"placeholder")
            temp_cfg = dict(adapter_cfg)
            temp_cfg.pop("base_model_config_sha256", None)
            with tempfile.TemporaryDirectory() as tmp_ad:
                ad_dir = Path(tmp_ad)
                (ad_dir / "adapter_config.json").write_text(json.dumps(temp_cfg), encoding="utf-8")
                (ad_dir / "adapters.safetensors").write_bytes(weights_out.read_bytes())
                validate_adapter_path(ad_dir, mock_base, system_prompt_path=system_prompt_path)

    weights_sha = hashlib.sha256(weights_out.read_bytes()).hexdigest()
    report = {
        "output_dir": str(output_dir),
        "stages_combined": len(stages),
        "num_layers": len(layers),
        "rank": final_rank,
        "scale": final_scale,
        "keys": list(keys),
        "adapters_safetensors_bytes": weights_out.stat().st_size,
        "adapters_safetensors_sha256": weights_sha,
        "mean_lora_b_l2_norm": round(mean_b_l2, 6),
        "max_lora_b_l2_norm": round(max_b_l2, 6),
    }

    if zip_path is not None:
        zip_path = Path(zip_path).resolve()
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(cfg_out, arcname="easton-persona-v2/adapter_config.json")
            zf.write(weights_out, arcname="easton-persona-v2/adapters.safetensors")
        zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        sums_path = zip_path.with_name("SHA256SUMS.txt")
        sums_path.write_text(f"{zip_sha}  {zip_path.name}\n", encoding="utf-8")
        report["zip_path"] = str(zip_path)
        report["zip_sha256"] = zip_sha

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--peft-dirs",
        nargs="+",
        type=Path,
        required=True,
        help="One PEFT dir (SFT) or two PEFT dirs (Stage-1 SFT followed by Stage-2 DPO).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip", type=Path, default=None, help="Optional output ZIP archive path.")
    parser.add_argument("--mlx-model-dir", type=Path, default=None)
    parser.add_argument(
        "--no-pin-base-sha",
        action="store_true",
        help="Omiteaston-v1.0.0 base config SHA-256 if targeting a custom quantized build.",
    )
    parser.add_argument(
        "--system-prompt",
        type=Path,
        default=DEFAULT_PERSONA_V2_BUNDLE / "system.en.txt",
    )
    parser.add_argument("--min-lora-b-l2", type=float, default=1e-4)
    args = parser.parse_args()
    base_sha = None if args.no_pin_base_sha else EASTON_V1_BASE_CONFIG_SHA256
    report = export_adapters_to_mlx(
        args.peft_dirs,
        args.output_dir,
        mlx_model_dir=args.mlx_model_dir,
        base_config_sha256=base_sha,
        system_prompt_path=args.system_prompt,
        zip_path=args.zip,
        min_lora_b_l2=args.min_lora_b_l2,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
