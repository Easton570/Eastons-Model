"""Paired, offline Adam/AdamW comparison using the existing GPT-2 training loop.

This is a short fine-tuning experiment, not a language-model benchmark. The
repository's repeated example corpus cannot measure generalization to new text.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpt2.model import GPT, GPTConfig
from gpt2.pretrained import from_pretrained
from gpt2.runtime import tokenizer_fingerprint
from gpt2.tokenizer import GPT2Tokenizer
from train import evaluate, get_batch, learning_rate, next_token_loss, split_tokens


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def model_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(bytes.fromhex(tensor_hash(parameter)))
    return digest.hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_optimizer(model, name, peak_lr, decay):
    # Keep parameter order and grouping identical between arms. The AdamW
    # treatment reproduces the original matrix-only weight-decay policy.
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    cls = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[name]
    return cls(groups, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, foreach=False)


def measure(model, train_data, val_data, args, step):
    # evaluate() uses eval mode and its own seeded batch generator. Neither this
    # extra train-set measurement nor validation may advance dropout's RNG.
    before = torch.get_rng_state().clone()
    train_loss = evaluate(model, train_data, args, torch.device("cpu"))
    val_loss = evaluate(model, val_data, args, torch.device("cpu"))
    assert torch.equal(before, torch.get_rng_state()), "Evaluation changed the training RNG"
    assert model.training, "Evaluation failed to restore training mode"
    assert math.isfinite(train_loss) and math.isfinite(val_loss)
    return {
        "step": step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        # All evaluation batches have equal token counts. Exponentiate their
        # mean natural-log cross entropy, never average batch perplexities.
        "train_perplexity": math.exp(train_loss),
        "val_perplexity": math.exp(val_loss),
    }


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_arm(name, decay, factory, train_data, val_data, args, output=None):
    torch.manual_seed(args.seed)
    model = factory().to(device="cpu", dtype=torch.float32).train()
    optimizer = make_optimizer(model, name, args.learning_rate, decay)
    rng = torch.Generator().manual_seed(args.seed)
    result = {
        "optimizer": name,
        "status": "running",
        "settings": {
            "peak_learning_rate": args.learning_rate,
            "matrix_weight_decay": decay,
            "bias_and_layernorm_weight_decay": 0.0,
            "betas": [0.9, 0.999], "eps": 1e-8,
            "steps": args.steps, "batch_size": args.batch_size,
            "block_size": args.block_size, "warmup_steps": args.warmup_steps,
            "schedule": "existing warmup + cosine, ending at 0.1 * peak learning rate",
            "grad_clip": args.grad_clip, "seed": args.seed,
            "eval_batches": args.eval_batches, "eval_every": args.eval_every,
            "eval_seed": args.seed + 1, "val_fraction": args.val_fraction,
            "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "foreach": False,
        },
        "model_config": model.config.to_dict(),
        "parameter_count": model.num_parameters(),
        "initial_model_sha256": model_hash(model),
        "initial_torch_rng_sha256": tensor_hash(torch.get_rng_state()),
        "optimizer_parameter_groups": [
            {"tensors": len(g["params"]), "elements": sum(p.numel() for p in g["params"]),
             "weight_decay": g["weight_decay"]} for g in optimizer.param_groups
        ],
        "evaluations": [], "training": [],
    }
    optimizer_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(optimizer_ids) == len(set(optimizer_ids)) == len(list(model.parameters()))
    result["evaluations"].append(measure(model, train_data, val_data, args, 0))
    started = time.monotonic()
    print(f"{name} | initial {result['evaluations'][0]}", flush=True)
    if output:
        write_json(output, result)
    for step in range(args.steps):
        step_started = time.monotonic()
        lr = learning_rate(step, args.steps, args.warmup_steps, args.learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, args.block_size, args.batch_size, rng, torch.device("cpu"))
        optimizer.zero_grad(set_to_none=True)
        rng_before = tensor_hash(torch.get_rng_state())
        loss = next_token_loss(model, x, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss: {name}, step {step + 1}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        result["training"].append({
            "step": step + 1, "learning_rate": lr,
            "batch_train_loss": loss.item(), "grad_norm": grad_norm.item(),
            "batch_sha256": tensor_hash(torch.stack((x, y))),
            "torch_rng_before_forward_sha256": rng_before,
            "torch_rng_after_step_sha256": tensor_hash(torch.get_rng_state()),
            "seconds": time.monotonic() - step_started,
        })
        if step == 0 or (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            measured = measure(model, train_data, val_data, args, step + 1)
            result["evaluations"].append(measured)
            print(
                f"{name} | step {step + 1}/{args.steps} | "
                f"batch {loss.item():.6f} | train {measured['train_loss']:.6f} | "
                f"val {measured['val_loss']:.6f} | ppl {measured['val_perplexity']:.6f} | "
                f"lr {lr:.8g} | elapsed {time.monotonic() - started:.1f}s", flush=True,
            )
        if output:
            write_json(output, result)
    result["elapsed_seconds"] = time.monotonic() - started
    finite_params = all(torch.isfinite(p).all().item() for p in model.parameters())
    finite_state = all(
        torch.isfinite(value).all().item()
        for state in optimizer.state.values() for value in state.values() if torch.is_tensor(value)
    )
    assert finite_params and finite_state
    result["final_audit"] = {
        "all_parameters_finite": finite_params, "all_optimizer_state_finite": finite_state,
        "final_model_sha256": model_hash(model),
        "final_batch_rng_sha256": tensor_hash(rng.get_state()),
        "final_torch_rng_sha256": tensor_hash(torch.get_rng_state()),
        "parameter_l2_norm": math.sqrt(sum(p.detach().double().square().sum().item() for p in model.parameters())),
        "tied_embedding_updated_once": model.head.weight is model.token_emb.weight,
    }
    result["status"] = "complete"
    if output:
        write_json(output, result)
    del optimizer, model, loss, x, y
    gc.collect()
    return result


def audit_pair(adam, adamw):
    for key in ("initial_model_sha256", "initial_torch_rng_sha256", "model_config", "parameter_count"):
        assert adam[key] == adamw[key], f"Mismatched {key}"
    assert adam["evaluations"][0] == adamw["evaluations"][0], "Unequal initial metrics"
    for key, value in adam["settings"].items():
        if key != "matrix_weight_decay":
            assert value == adamw["settings"][key], f"Mismatched setting: {key}"
    assert len(adam["training"]) == len(adamw["training"])
    for left, right in zip(adam["training"], adamw["training"]):
        for key in ("step", "learning_rate", "batch_sha256", "torch_rng_before_forward_sha256", "torch_rng_after_step_sha256"):
            assert left[key] == right[key], f"Pair control failed: step {left['step']} / {key}"
    return {
        "identical_initial_model": True, "identical_initial_metrics": True,
        "identical_training_batches_at_every_step": True,
        "identical_dropout_rng_at_every_step": True,
        "identical_learning_rate_schedule": True,
        "evaluation_preserves_training_rng": True,
        "all_other_settings_identical": True,
    }


def zero_decay_control():
    # This end-to-end negative control must agree exactly when decay is absent.
    args = argparse.Namespace(seed=42, learning_rate=5e-5, steps=3, batch_size=2,
        block_size=8, warmup_steps=1, grad_clip=1.0, eval_batches=2,
        eval_every=1, val_fraction=0.1)
    factory = lambda: GPT(GPTConfig(vocab_size=31, d_model=16, n_heads=2, n_layers=2, max_seq_len=16))
    data = torch.arange(160) % 31
    a = run_arm("Adam", 0.0, factory, data[:120], data[120:], args)
    b = run_arm("AdamW", 0.0, factory, data[:120], data[120:], args)
    audit_pair(a, b)
    assert a["evaluations"] == b["evaluations"]
    assert a["final_audit"] == b["final_audit"]
    assert [r["batch_train_loss"] for r in a["training"]] == [r["batch_train_loss"] for r in b["training"]]
    return {"status": "PASS", "steps": 3, "identical_losses_and_final_parameters": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "examples/tiny_corpus.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.block_size, args.eval_every, args.eval_batches, args.threads) < 1:
        parser.error("Step, batch, block, evaluation and thread counts must be positive")
    if not 0 <= args.warmup_steps <= args.steps or args.learning_rate <= 0 or args.grad_clip <= 0:
        parser.error("Invalid warmup, learning rate or gradient clipping")
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / f"{name}.json").exists() for name in ("adam", "adamw")):
        parser.error("Output already contains results; use a new directory to preserve previous runs")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    control = zero_decay_control()
    tokenizer = GPT2Tokenizer.from_pretrained(str(args.model), local_files_only=True)
    tokens = tokenizer.encode(args.data.read_text(), allow_special=True)
    train_data, val_data = split_tokens(tokens, args.block_size, args.val_fraction)
    # Audit exact held-out windows against training windows. The split is
    # position-disjoint, but repeated text may still occur on both sides.
    train_list, val_list = train_data.tolist(), val_data.tolist()
    n = args.block_size + 1
    train_windows = {tuple(train_list[i:i+n]) for i in range(len(train_list) - n + 1)}
    val_windows = [tuple(val_list[i:i+n]) for i in range(len(val_list) - n + 1)]
    overlap = sum(window in train_windows for window in val_windows)
    manifest = {
        "experiment": "Adam zero decay vs AdamW matrix decay 0.1",
        "initialization": "official pretrained GPT-2 small, reloaded identically for each arm",
        "model_path": str(args.model.resolve()), "data_path": str(args.data.resolve()),
        "weights_sha256": file_hash(args.model / "model.safetensors"),
        "data_sha256": file_hash(args.data), "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "source_sha256": {name: file_hash(ROOT / name) for name in (
            "train.py", "gpt2/model.py", "gpt2/pretrained.py", "gpt2/tokenizer.py",
            "experiments/compare_optimizers.py")},
        "torch_version": torch.__version__, "python_version": platform.python_version(),
        "platform": platform.platform(), "command": sys.argv,
        "train_tokens": len(train_data), "validation_tokens": len(val_data),
        "training_token_presentations_per_arm": args.steps * args.batch_size * args.block_size,
        "evaluation_tokens_per_split_per_measurement": args.eval_batches * args.batch_size * args.block_size,
        "held_out_windows_also_present_in_training": overlap,
        "held_out_windows_total": len(val_windows),
        "zero_decay_negative_control": control,
        "limitations": [
            "Repeated synthetic example corpus; not an independent generalization benchmark.",
            "One paired seed and 100 steps by default; no confidence interval or optimizer ranking.",
            "Pretrained-model fine-tuning, not training GPT-2 from random initialization.",
            "Learning rate means peak LR; original warmup/cosine schedule is retained.",
            "No final model checkpoints saved; metrics, source hashes and reproducible commands are retained.",
        ],
    }
    write_json(args.output / "manifest.json", manifest)
    factory = lambda: from_pretrained(str(args.model), local_files_only=True)
    adam = run_arm("Adam", 0.0, factory, train_data, val_data, args, args.output / "adam.json")
    adamw = run_arm("AdamW", 0.1, factory, train_data, val_data, args, args.output / "adamw.json")
    audit = audit_pair(adam, adamw)
    rows = []
    for left, right in zip(adam["evaluations"], adamw["evaluations"]):
        assert left["step"] == right["step"]
        row = {"step": left["step"]}
        for metric in ("train_loss", "val_loss", "train_perplexity", "val_perplexity"):
            row[f"adam_{metric}"] = left[metric]
            row[f"adamw_{metric}"] = right[metric]
            row[f"delta_adamw_minus_adam_{metric}"] = right[metric] - left[metric]
        rows.append(row)
    summary = {"status": "PASS", "paired_control_audit": audit, "measurements": rows}
    write_json(args.output / "comparison.json", summary)
    import csv
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("PASS: paired controls verified. " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
