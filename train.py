"""Runnable next-token training and fine-tuning; does not reproduce full WebText pretraining."""

import argparse
import hashlib
import math
import os
import signal
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt2.model import GPT, GPTConfig
from gpt2.pretrained import from_pretrained
from gpt2.runtime import ROOT, add_model_arguments, checkpoint_dict, choose_device, tokenizer_fingerprint
from gpt2.tokenizer import GPT2Tokenizer


def split_tokens(tokens, block_size: int, val_fraction: float = .1):
    """Split contiguous token regions so training windows never cross into validation data."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    data = torch.tensor(tokens, dtype=torch.long)
    boundary = int(len(data) * (1 - val_fraction))
    train, val = data[:boundary], data[boundary:]
    if min(len(train), len(val)) < block_size + 1:
        raise ValueError(
            f"Corpus too short: training and validation each require at least {block_size + 1} tokens；"
            f"Current lengths are {len(train)} / {len(val)}. Add data or reduce --block-size."
        )
    return train, val


def get_batch(data, block_size, batch_size, generator, device):
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in starts.tolist()]).to(device)
    # Targets are already shifted by one token; do not shift again in cross_entropy.
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts.tolist()]).to(device)
    return x, y


def next_token_loss(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


def learning_rate(step, total_steps, warmup_steps, peak):
    """LR for a zero-based update: linear warmup, then cosine to 10% of peak.

    This is computed from the saved step and training settings, so exact resume
    does not require a separate stateful scheduler or Transformers dependency.
    """
    if warmup_steps and step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * min(1., max(0., progress)))))


@torch.no_grad()
def evaluate(model, data, args, device):
    was_training = model.training
    model.eval()
    # Use a fixed independent RNG to preserve training sampling and reuse evaluation windows.
    rng = torch.Generator().manual_seed(args.seed + 1)
    try:
        return sum(
            next_token_loss(model, *get_batch(data, args.block_size, args.batch_size, rng, device)).item()
            for _ in range(args.eval_batches)
        ) / args.eval_batches
    finally:
        model.train(was_training)


def save_checkpoint(path, model, optimizer, step, rng, args, data_hash):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint_dict(
        model, optimizer=optimizer.state_dict(), optimizer_name=type(optimizer).__name__, step=step,
        batch_rng_state=rng.get_state(), torch_rng_state=torch.get_rng_state(),
        cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        mps_rng_state=torch.mps.get_rng_state() if next(model.parameters()).device.type == "mps" else None,
        training={"total_steps": args.steps, "warmup_steps": args.warmup_steps,
                  "learning_rate": args.learning_rate, "block_size": args.block_size,
                  "batch_size": args.batch_size, "val_fraction": args.val_fraction,
                  "weight_decay": args.weight_decay, "grad_clip": args.grad_clip,
                  "data_sha256": data_hash},
        tokenizer_source=str(args.model),
        tokenizer_fingerprint=args.tokenizer_fingerprint,
    ), temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description="Handwritten GPT-2 training, fine-tuning, and checkpoint recovery")
    add_model_arguments(parser)
    parser.add_argument("--data", type=Path, required=True, help="UTF-8 plain-text training corpus")
    parser.add_argument("--from-scratch", action="store_true", help="Randomly initialize GPT-2 small")
    parser.add_argument("--tiny", action="store_true", help="Randomly initialize a two-layer, 64-dimensional practice model")
    parser.add_argument("--resume", type=Path, help="Resume training state; --steps is the total step count")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints" / "last.pt")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5,
                        help="Peak AdamW learning rate for the warmup/cosine schedule (default: 5e-5)")
    parser.add_argument("--weight-decay", type=float, default=.1,
                        help="Decoupled AdamW decay on matrix weights; no bias/LayerNorm decay (default: 0.1)")
    parser.add_argument("--warmup-steps", type=int, default=10,
                        help="Linear warmup updates before cosine decay to 10%% of peak (default: 10)")
    parser.add_argument("--grad-clip", type=float, default=1.)
    parser.add_argument("--val-fraction", type=float, default=.1)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()
    if min(args.steps, args.block_size, args.batch_size, args.eval_every, args.eval_batches, args.save_every) < 1:
        parser.error("Steps, sequence length, batch size, and evaluation/save intervals must be positive")
    if not 0 <= args.warmup_steps <= args.steps:
        parser.error("Warmup steps must be between zero and the total training steps")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        parser.error("Learning rate and gradient clipping must be positive; weight decay must be nonnegative")
    if args.resume and (args.checkpoint or args.from_scratch or args.tiny):
        parser.error("--resume cannot be combined with --checkpoint, --from-scratch, or --tiny")
    if args.checkpoint and (args.from_scratch or args.tiny):
        parser.error("--checkpoint cannot be combined with random initialization options")
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    tokenizer = GPT2Tokenizer.from_pretrained(args.model, cache_dir=args.cache_dir, local_files_only=args.offline)
    raw = args.data.read_bytes()
    data_hash = hashlib.sha256(raw).hexdigest()
    args.tokenizer_fingerprint = tokenizer_fingerprint(tokenizer)
    train_data, val_data = split_tokens(tokenizer.encode(raw.decode("utf-8"), allow_special=True), args.block_size, args.val_fraction)
    state = None
    if args.resume or args.checkpoint:
        state = torch.load(args.resume or args.checkpoint, map_location="cpu", weights_only=True)
        if state.get("tokenizer_fingerprint") != args.tokenizer_fingerprint:
            parser.error("Checkpoint vocabulary or merge order does not match the tokenizer")
        model = GPT(GPTConfig(**state["config"]))
        model.load_state_dict(state["model"], strict=True)
    elif args.tiny:
        model = GPT(GPTConfig(d_model=64, n_heads=4, n_layers=2, max_seq_len=max(128, args.block_size)))
    elif args.from_scratch:
        model = GPT(GPTConfig())
    else:
        model = from_pretrained(args.model, cache_dir=args.cache_dir, local_files_only=args.offline)
    if args.block_size > model.config.max_seq_len:
        parser.error("Block size exceeds the model context window")
    if model.config.vocab_size != tokenizer.vocab_size:
        parser.error("Model vocabulary does not match the tokenizer")
    model.to(device).train()
    # parameters() deduplicates tied weights; decay matrices but not LayerNorm or bias.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": args.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.},
    ], lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8)
    rng = torch.Generator().manual_seed(args.seed)
    start = 0
    if args.resume:
        # Original checkpoints predate optimizer_name and used this same AdamW layout.
        if state.get("optimizer_name") not in (None, "AdamW"):
            parser.error("Resume requires an AdamW checkpoint. Use --checkpoint to load weights "
                         "from an Adam checkpoint with a fresh AdamW optimizer and schedule.")
        saved = state["training"]
        expected = {"total_steps": args.steps, "warmup_steps": args.warmup_steps,
                    "learning_rate": args.learning_rate, "block_size": args.block_size,
                    "batch_size": args.batch_size, "val_fraction": args.val_fraction,
                    "weight_decay": args.weight_decay, "grad_clip": args.grad_clip,
                    "data_sha256": data_hash}
        if saved != expected:
            parser.error("Resume requires identical data, total steps, and training settings; use --checkpoint for a new optimizer schedule")
        optimizer.load_state_dict(state["optimizer"])
        # Move optimizer state tensors to the target device as well.
        for parameter, values in optimizer.state.items():
            for key, value in values.items():
                if torch.is_tensor(value) and key != "step":
                    values[key] = value.to(parameter.device)
        rng.set_state(state["batch_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and state.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        if device.type == "mps" and state.get("mps_rng_state") is not None:
            torch.mps.set_rng_state(state["mps_rng_state"])
        start = state["step"]
    if start >= args.steps:
        print(f"Checkpoint has completed {start} / {args.steps} steps.")
        return
    print(f"{model.num_parameters():,} parameters | {device} | train={len(train_data)} val={len(val_data)} tokens")
    completed = start
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        # Defer stopping until the optimizer update completes to avoid partial checkpoints.
        stop_requested = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        for step in range(start, args.steps):
            lr = learning_rate(step, args.steps, args.warmup_steps, args.learning_rate)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = get_batch(train_data, args.block_size, args.batch_size, rng, device)
            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model, x, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss is not finite; updates stopped")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            completed = step + 1
            if completed == 1 or completed % args.eval_every == 0 or completed == args.steps:
                val_loss = evaluate(model, val_data, args, device)
                print(f"step {completed}/{args.steps} | train {loss.item():.4f} | val {val_loss:.4f} | lr {lr:.2g}", flush=True)
            if completed % args.save_every == 0:
                save_checkpoint(args.output, model, optimizer, completed, rng, args, data_hash)
            if stop_requested:
                print("\nStop requested; the current optimizer update has completed.")
                break
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    # Save after completion or a safe stop; retain the last periodic checkpoint on exceptions.
    if completed > start:
        save_checkpoint(args.output, model, optimizer, completed, rng, args, data_hash)
        print(f"checkpoint: {args.output}")


if __name__ == "__main__":
    main()
