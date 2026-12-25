"""Two-stage Cloud GPU (Colab / Linux CUDA) post-training for Easton Persona v2.

Pipeline overview:
1. Verifies dataset integrity and runs `training.privacy_guard` before GPU allocation.
2. Stage 1 — Full-Linear RAFT SFT (`q/k/v/o + gate/up/down` on the top `num_layers`
   layers of `Qwen/Qwen3-4B-Instruct-2507`):
   - Uses exact prefix-verified completion masking so ONLY assistant response tokens
     (and their EOS markers) contribute to cross-entropy loss.
   - Internalizes Easton's first-person voice, narrative fluency, selective memory
     synthesis (ignoring RAFT distractors), and topic-exclusion obedience.
3. Stage 2 — Anti-Hallucination & Role-Binding DPO:
   - On >=20 GiB GPUs (L4 / A100): merges Stage-1 SFT into BF16 weights so the frozen
     base acts as exact π_SFT (`ref_model=None`), trains a Stage-2 Rank-8 DPO LoRA,
     and losslessly composes Stage-1 + Stage-2 into a single Rank-24 MLX adapter.
   - On 15 GiB GPUs (Colab T4 / `--qlora`): runs 4-bit NF4 QLoRA in native FP16,
     loads Stage-1 SFT as both trainable `"default"` and frozen `"reference"` adapters
     for exact π_SFT reference log-probabilities (`precompute_ref_log_probs=True`),
     and exports the DPO-aligned adapter to MLX.
4. Exports `adapters.safetensors` + `adapter_config.json` + `easton-persona-v2-mlx.zip`
   + `SHA256SUMS.txt` verified against `qwen_runtime.validate_adapter_path`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import inspect
import json
import math
from pathlib import Path
from typing import Any

from persona_rag import DEFAULT_PERSONA_V2_BUNDLE
from qwen_runtime import BASE_MODEL_ID
from training.build_dataset import DEFAULT_DATA_DIR, write_dataset_bundle
from training.export_peft_to_mlx import export_adapters_to_mlx
from training.privacy_guard import assert_clean_records


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "training" / "outputs" / "easton-persona-v2"

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _unwrap_token_ids(result: Any) -> list[int]:
    """Extract a flat `list[int]` across Transformers v4 (`list[int]`) and v5 (`BatchEncoding`)."""
    if isinstance(result, Mapping):
        if "input_ids" not in result:
            raise ValueError(f"Expected 'input_ids' in chat template output, got keys {list(result.keys())}")
        result = result["input_ids"]
    if hasattr(result, "tolist"):
        result = result.tolist()
    ids = list(result)
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError(f"Expected single sequence from apply_chat_template, got batch of {len(ids)}")
        ids = ids[0]
    if not ids or not all(isinstance(tok, int) for tok in ids):
        raise TypeError(f"Chat template did not produce integer token IDs (got sample: {ids[:3]!r}).")
    return ids


def _apply_template_ids(tokenizer: Any, messages: list[dict], *, add_generation_prompt: bool) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
        "return_dict": False,
    }
    try:
        raw = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        raw = tokenizer.apply_chat_template(messages, **kwargs)
    return _unwrap_token_ids(raw)


def _apply_template_text(tokenizer: Any, messages: list[dict], *, add_generation_prompt: bool) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        out = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(out, str):
        raise TypeError(f"Expected string from apply_chat_template(tokenize=False), got {type(out).__name__}")
    return out


def detect_native_bf16(cuda_module: Any) -> bool:
    """Return True only on GPUs with native BF16 tensor cores (Ampere CC >= 8.0, e.g., L4/A100).

    PyTorch's bare `is_bf16_supported()` returns True via software emulation on Tesla T4
    (Turing CC 7.5), which causes slowdowns or bitsandbytes/AMP failures; T4 should use FP16.
    """
    major, _minor = cuda_module.get_device_capability(0)
    if major < 8:
        return False
    try:
        return bool(cuda_module.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(cuda_module.is_bf16_supported())


def compute_warmup_steps(num_examples: int, batch_size: int, grad_accum: int, epochs: float, ratio: float) -> int:
    """Compute integer warmup_steps compatible with both Transformers v4 and v5.15+ (where warmup_ratio was removed)."""
    updates_per_epoch = max(1, math.ceil(num_examples / max(1, batch_size * grad_accum)))
    total_updates = max(1, math.ceil(updates_per_epoch * epochs))
    return max(1, round(total_updates * ratio))


def _filter_supported_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    allowed = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in allowed}


def encode_assistant_only_sft(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_seq_length: int = 2560,
    example_id: str = "<example>",
) -> dict[str, list[int]]:
    """Tokenize a dialogue and mask all non-assistant tokens with `-100`.

    Verifies at every assistant turn that the prompt token sequence is an exact prefix
    of the conversation up to that assistant turn, preventing silent mask misalignment.
    """
    full_ids = _apply_template_ids(tokenizer, messages, add_generation_prompt=False)
    labels = [-100] * len(full_ids)

    supervised_count = 0
    last_prompt_len = 0
    for idx, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prompt_ids = _apply_template_ids(tokenizer, messages[:idx], add_generation_prompt=True)
        upto_ids = _apply_template_ids(tokenizer, messages[: idx + 1], add_generation_prompt=False)
        last_prompt_len = len(prompt_ids)
        if upto_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"Chat template prefix mismatch on {example_id} at message index {idx}; "
                "refusing to train on misaligned mask."
            )
        for pos in range(len(prompt_ids), min(len(upto_ids), len(full_ids))):
            labels[pos] = full_ids[pos]
            supervised_count += 1

    if len(full_ids) > max_seq_length:
        full_ids = full_ids[:max_seq_length]
        labels = labels[:max_seq_length]
        supervised_count = sum(1 for x in labels if x != -100)

    if supervised_count == 0:
        raise ValueError(
            f"Example {example_id!r} has zero supervised assistant tokens within "
            f"max_seq_length={max_seq_length} (prompt_tokens={last_prompt_len}, "
            f"full_tokens={len(full_ids)}). Rebuild compact datasets or increase --max-seq-length."
        )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def make_sft_collator(pad_token_id: int):
    import torch

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids = []
        attention_mask = []
        labels = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def format_dpo_records(tokenizer: Any, rows: list[dict]) -> list[dict[str, str]]:
    """Render conversational DPO rows into exact chat-templated prompt/chosen/rejected strings."""
    formatted = []
    for row in rows:
        prompt_str = _apply_template_text(tokenizer, row["prompt"], add_generation_prompt=True)
        full_chosen = _apply_template_text(tokenizer, row["prompt"] + row["chosen"], add_generation_prompt=False)
        full_rejected = _apply_template_text(tokenizer, row["prompt"] + row["rejected"], add_generation_prompt=False)
        if not full_chosen.startswith(prompt_str) or not full_rejected.startswith(prompt_str):
            raise ValueError(f"DPO template prefix mismatch on {row.get('id')}")
        formatted.append({
            "prompt": prompt_str,
            "chosen": full_chosen[len(prompt_str) :],
            "rejected": full_rejected[len(prompt_str) :],
        })
    return formatted


def run_training(args: argparse.Namespace) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )
    from trl import DPOConfig, DPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Run this script on Google Colab (T4 / L4 / A100) or a CUDA Linux host."
        )

    # 1. Ensure datasets exist & pass privacy verification before touching GPU memory
    data_dir = Path(args.data_dir).resolve()
    if not (data_dir / "sft_train.jsonl").is_file() or args.rebuild_data:
        write_dataset_bundle(data_dir, bundle_path=args.bundle)
    sft_train_raw = _load_jsonl(data_dir / "sft_train.jsonl")
    sft_dev_raw = _load_jsonl(data_dir / "sft_dev.jsonl")
    dpo_train_raw = _load_jsonl(data_dir / "dpo_train.jsonl")
    dpo_dev_raw = _load_jsonl(data_dir / "dpo_dev.jsonl")

    assert_clean_records(sft_train_raw, source="sft_train")
    assert_clean_records(sft_dev_raw, source="sft_dev")
    assert_clean_records(dpo_train_raw, source="dpo_train")
    assert_clean_records(dpo_dev_raw, source="dpo_dev")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_qlora = args.qlora or vram_gb < 19.5
    use_bf16 = detect_native_bf16(torch.cuda)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    print(
        f"[Easton Train] GPU={torch.cuda.get_device_name(0)} (CC {cc_major}.{cc_minor}, {vram_gb:.1f} GiB) | "
        f"mode={'4-bit QLoRA' if use_qlora else 'Full BF16/FP16 LoRA'} | dtype={compute_dtype}"
    )

    base_cfg = AutoConfig.from_pretrained(args.base_model, trust_remote_code=False)
    total_layers = int(base_cfg.num_hidden_layers)
    if not 1 <= args.num_layers <= total_layers:
        raise ValueError(f"--num-layers must be between 1 and {total_layers}")
    target_layers = list(range(total_layers - args.num_layers, total_layers))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    sft_train_encoded = [
        encode_assistant_only_sft(
            tokenizer,
            row["messages"],
            max_seq_length=args.max_seq_length,
            example_id=row.get("id", "<sft_train>"),
        )
        for row in sft_train_raw
    ]
    sft_dev_encoded = [
        encode_assistant_only_sft(
            tokenizer,
            row["messages"],
            max_seq_length=args.max_seq_length,
            example_id=row.get("id", "<sft_dev>"),
        )
        for row in sft_dev_raw
    ]
    max_obs_len = max(len(x["input_ids"]) for x in sft_train_encoded + sft_dev_encoded)
    print(f"[Easton Train] Encoded {len(sft_train_encoded)} SFT train / {len(sft_dev_encoded)} dev examples (max_tokens={max_obs_len}).")

    sft_train_ds = Dataset.from_list(sft_train_encoded)
    sft_dev_ds = Dataset.from_list(sft_dev_encoded)

    def load_base():
        if use_qlora:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            m = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                quantization_config=bnb,
                device_map="auto",
                trust_remote_code=False,
            )
            return prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
        try:
            m = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                dtype=compute_dtype,
                device_map="auto",
                trust_remote_code=False,
            )
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                torch_dtype=compute_dtype,
                device_map="auto",
                trust_remote_code=False,
            )
        m.gradient_checkpointing_enable()
        return m

    out_root = Path(args.output_dir).resolve()
    sft_adapter_dir = out_root / "peft-stage1-sft"
    dpo_adapter_dir = out_root / "peft-stage2-dpo"
    mlx_adapter_dir = out_root / "easton-persona-v2"
    zip_out = out_root / "easton-persona-v2-mlx.zip"

    # ==================== STAGE 1: FULL-LINEAR RAFT SFT ====================
    print(f"[Stage 1/2] Starting RAFT SFT on top {args.num_layers} layers ({len(sft_train_ds)} train examples)...")
    base_model = load_base()
    sft_lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.sft_rank,
        lora_alpha=args.sft_rank * 2,  # scale = 2.0 in MLX
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
        layers_to_transform=target_layers,
        bias="none",
    )
    sft_model = get_peft_model(base_model, sft_lora_cfg)
    sft_model.config.use_cache = False
    sft_model.print_trainable_parameters()

    sft_warmup = compute_warmup_steps(len(sft_train_ds), args.batch_size, args.grad_accum, args.sft_epochs, 0.08)
    sft_args = TrainingArguments(
        **_filter_supported_kwargs(
            TrainingArguments,
            {
                "output_dir": str(out_root / "checkpoints-sft"),
                "num_train_epochs": args.sft_epochs,
                "per_device_train_batch_size": args.batch_size,
                "per_device_eval_batch_size": 1,
                "gradient_accumulation_steps": args.grad_accum,
                "learning_rate": args.sft_lr,
                "lr_scheduler_type": "cosine",
                "warmup_steps": sft_warmup,
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
                "bf16": use_bf16,
                "fp16": not use_bf16,
                "gradient_checkpointing": True,
                "eval_strategy": "epoch",
                "save_strategy": "no",
                "logging_steps": 10,
                "seed": args.seed,
                "report_to": "none",
                "remove_unused_columns": False,
            },
        )
    )
    sft_trainer = Trainer(
        model=sft_model,
        args=sft_args,
        train_dataset=sft_train_ds,
        eval_dataset=sft_dev_ds,
        data_collator=make_sft_collator(tokenizer.pad_token_id),
    )
    sft_result = sft_trainer.train()
    sft_eval = sft_trainer.evaluate()
    sft_model.save_pretrained(str(sft_adapter_dir))
    print(f"[Stage 1/2] SFT finished. Eval loss={sft_eval.get('eval_loss'):.4f}")

    peft_export_list = [sft_adapter_dir]

    # ==================== STAGE 2: ANTI-HALLUCINATION DPO ====================
    if not args.skip_dpo:
        print(f"[Stage 2/2] Starting DPO preference alignment ({len(dpo_train_raw)} pairs)...")
        dpo_train_ds = Dataset.from_list(format_dpo_records(tokenizer, dpo_train_raw))
        dpo_dev_ds = Dataset.from_list(format_dpo_records(tokenizer, dpo_dev_raw))
        dpo_adapter_kwargs: dict[str, Any] = {}

        if use_qlora:
            # Load Stage-1 SFT twice on one 4-bit base: trainable "default" + frozen "reference"
            # so DPO uses exact π_SFT reference log-probabilities with minimal extra VRAM!
            del sft_trainer, sft_model, base_model
            torch.cuda.empty_cache()
            q_base = load_base()
            dpo_model = PeftModel.from_pretrained(
                q_base,
                str(sft_adapter_dir),
                adapter_name="default",
                is_trainable=True,
            )
            dpo_model.load_adapter(str(sft_adapter_dir), adapter_name="reference")
            dpo_model.set_adapter("default")
            dpo_model.config.use_cache = False
            dpo_adapter_kwargs = {
                "model_adapter_name": "default",
                "ref_adapter_name": "reference",
            }
            precompute_ref = True
            save_target = dpo_adapter_dir
            peft_export_list = [dpo_adapter_dir]
        else:
            # Merge Stage-1 SFT cleanly in BF16/FP16 so frozen weights ARE exact π_SFT (`ref_model=None`)
            merged_sft = sft_model.merge_and_unload()
            del sft_trainer, sft_model
            torch.cuda.empty_cache()
            merged_sft.gradient_checkpointing_enable()
            merged_sft.config.use_cache = False
            dpo_lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.dpo_rank,
                lora_alpha=args.dpo_rank * 2,  # scale = 2.0
                lora_dropout=0.05,
                target_modules=TARGET_MODULES,
                layers_to_transform=target_layers,
                bias="none",
            )
            dpo_model = get_peft_model(merged_sft, dpo_lora_cfg)
            precompute_ref = False
            save_target = dpo_adapter_dir
            peft_export_list = [sft_adapter_dir, dpo_adapter_dir]

        dpo_warmup = compute_warmup_steps(len(dpo_train_ds), 1, args.grad_accum, args.dpo_epochs, 0.1)
        dpo_cfg = DPOConfig(
            **_filter_supported_kwargs(
                DPOConfig,
                {
                    "output_dir": str(out_root / "checkpoints-dpo"),
                    "beta": args.dpo_beta,
                    "num_train_epochs": args.dpo_epochs,
                    "per_device_train_batch_size": 1,
                    "per_device_eval_batch_size": 1,
                    "gradient_accumulation_steps": args.grad_accum,
                    "learning_rate": args.dpo_lr,
                    "lr_scheduler_type": "cosine",
                    "warmup_steps": dpo_warmup,
                    "max_length": args.max_seq_length,
                    "max_prompt_length": max(1024, args.max_seq_length - 512),
                    "bf16": use_bf16,
                    "fp16": not use_bf16,
                    "gradient_checkpointing": True,
                    "precompute_ref_log_probs": precompute_ref,
                    "eval_strategy": "epoch",
                    "save_strategy": "no",
                    "logging_steps": 5,
                    "seed": args.seed,
                    "report_to": "none",
                    **dpo_adapter_kwargs,
                },
            )
        )
        dpo_trainer = DPOTrainer(
            model=dpo_model,
            ref_model=None,
            args=dpo_cfg,
            train_dataset=dpo_train_ds,
            eval_dataset=dpo_dev_ds,
            processing_class=tokenizer,
        )
        dpo_trainer.train()
        dpo_eval = dpo_trainer.evaluate()
        if use_qlora:
            dpo_model.save_pretrained(str(save_target), selected_adapters=["default"])
        else:
            dpo_model.save_pretrained(str(save_target))
        print(f"[Stage 2/2] DPO finished. Eval metrics={dpo_eval}")
    else:
        dpo_eval = None

    # ==================== EXPORT TO APPLE MLX ====================
    print("[Export] Converting PEFT checkpoint(s) to verified Apple Silicon MLX format...")
    export_report = export_adapters_to_mlx(
        peft_export_list,
        mlx_adapter_dir,
        system_prompt_path=Path(args.bundle) / "system.en.txt",
        zip_path=zip_out,
    )
    summary = {
        "base_model": args.base_model,
        "mode": "qlora_4bit" if use_qlora else "bf16_two_stage_composed",
        "num_layers": args.num_layers,
        "max_sft_tokens": max_obs_len,
        "sft_train_loss": sft_result.training_loss,
        "sft_eval_loss": sft_eval.get("eval_loss"),
        "dpo_eval": dpo_eval,
        "mlx_export": export_report,
    }
    (out_root / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Done] Ready for Mac deployment! Download: {zip_out}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_PERSONA_V2_BUNDLE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--num-layers", type=int, default=24, help="Top transformer layers to adapt (1..36).")
    parser.add_argument("--sft-rank", type=int, default=16)
    parser.add_argument("--dpo-rank", type=int, default=8)
    parser.add_argument("--sft-epochs", type=float, default=3.0)
    parser.add_argument("--dpo-epochs", type=float, default=2.0)
    parser.add_argument("--sft-lr", type=float, default=1e-4)
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--dpo-beta", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=3072)
    parser.add_argument("--qlora", action="store_true", help="Force 4-bit NF4 QLoRA (auto-enabled on <20GB GPUs).")
    parser.add_argument("--skip-dpo", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
