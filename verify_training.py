"""Verify CPU training, safe Ctrl+C checkpointing, exact resume, and checkpoint inference.

Run: .venv/bin/python verify_training.py
This verifies training and exact recovery; eight tiny-model steps do not produce a useful language model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent


def assert_equal(left, right, name="state"):
    """Recursively compare model, AdamW, sampling RNG, and dropout RNG states bit for bit."""
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or not torch.equal(left, right):
            raise AssertionError(f"{name}: Tensor values are not bitwise equal")
    elif isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise AssertionError(f"{name}: Dictionary keys differ")
        for key in left:
            assert_equal(left[key], right[key], f"{name}.{key}")
    elif isinstance(left, (list, tuple)):
        if not isinstance(right, type(left)) or len(left) != len(right):
            raise AssertionError(f"{name}: Sequence structures differ")
        for i, (a, b) in enumerate(zip(left, right)):
            assert_equal(a, b, f"{name}[{i}]")
    elif left != right:
        raise AssertionError(f"{name}: {left!r} != {right!r}")


def model_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_training(options, env, *, interrupt_after=None):
    command = [sys.executable, "-u", "train.py", *options]
    process = subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    lines, interrupted = [], False
    try:
        for line in process.stdout:
            lines.append(line)
            if interrupt_after is not None and not interrupted and line.startswith(f"step {interrupt_after}/"):
                # train.py defers SIGINT handling until the optimizer update completes.
                process.send_signal(signal.SIGINT)
                interrupted = True
        returncode = process.wait(timeout=120)
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        process.stdout.close()
    output = "".join(lines)
    if returncode:
        raise RuntimeError(f"Training process exit code {returncode}:\n{output}")
    if interrupt_after is not None and not interrupted:
        raise AssertionError("Training output did not trigger the expected SIGINT")
    return {
        "command": command,
        "output": output,
        "losses": [
            {"step": int(step), "train_loss": float(train), "validation_loss": float(val)}
            for step, train, val in re.findall(r"step (\d+)/\d+ \| train ([0-9.]+) \| val ([0-9.]+)", output)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "assets" / "gpt2")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "training_verification.json")
    args = parser.parse_args()
    output_dir = ROOT / "checkpoints" / "training_verification"
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = output_dir / "baseline.pt"
    interrupted_path = output_dir / "interrupted.pt"
    resumed_path = output_dir / "resumed.pt"
    common = [
        "--model", str(args.model.resolve()), "--offline", "--device", "cpu",
        "--data", str(ROOT / "examples" / "tiny_corpus.txt"),
        "--steps", "8", "--block-size", "16", "--batch-size", "1",
        "--warmup-steps", "0", "--eval-every", "1", "--eval-batches", "1",
        "--save-every", "2", "--seed", "42",
    ]
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print("Check 1/4: train a tiny CPU model for eight uninterrupted steps.", flush=True)
    baseline = run_training([*common, "--tiny", "--output", str(baseline_path)], env)
    print("Check 2/4: send SIGINT after step two and verify a complete-update checkpoint.", flush=True)
    interrupted = run_training(
        [*common, "--tiny", "--output", str(interrupted_path)], env, interrupt_after=2,
    )
    partial_state = torch.load(interrupted_path, map_location="cpu", weights_only=True)
    if not 2 <= partial_state["step"] < 8:
        raise AssertionError(f"Unexpected interruption step: {partial_state['step']}")
    print(f"Check 3/4: resume from step {partial_state['step']} to step eight.", flush=True)
    resumed = run_training(
        [*common, "--resume", str(interrupted_path), "--output", str(resumed_path)], env,
    )
    left = torch.load(baseline_path, map_location="cpu", weights_only=True)
    right = torch.load(resumed_path, map_location="cpu", weights_only=True)
    compared = ["model", "optimizer", "optimizer_name", "step", "batch_rng_state", "torch_rng_state", "training", "tokenizer_fingerprint"]
    assert left["optimizer_name"] == right["optimizer_name"] == "AdamW"
    for key in compared:
        assert_equal(left[key], right[key], key)
    print("Check 4/4: load the resumed checkpoint and generate four tokens greedily.", flush=True)
    generation_command = [
        sys.executable, "generate.py", "--model", str(args.model.resolve()), "--offline",
        "--device", "cpu", "--checkpoint", str(resumed_path),
        "--prompt", "Hello", "--max-new-tokens", "4", "--greedy",
    ]
    generation = subprocess.run(
        generation_command, cwd=ROOT, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=120,
    )
    report = {
        "passed": True,
        "purpose": "Integration verification of training, safe interruption, exact resume, and inference; not language quality",
        "python_version": sys.version,
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "architecture": {"n_layers": 2, "d_model": 64, "n_heads": 4, "vocab_size": 50257},
        "total_steps": 8,
        "interrupted_at_completed_step": partial_state["step"],
        "exact_comparisons": {key: True for key in compared},
        "baseline_model_sha256": model_hash(left["model"]),
        "resumed_model_sha256": model_hash(right["model"]),
        "baseline": baseline,
        "interrupted": interrupted,
        "resumed": resumed,
        "checkpoint_generation": {"command": generation_command, "output": generation.stdout},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: model, AdamW, training sampling, and dropout RNG states are bitwise identical. Report: {args.report}")


if __name__ == "__main__":
    main()
