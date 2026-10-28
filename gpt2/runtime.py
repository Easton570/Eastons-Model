"""Shared model, device, and checkpoint loading for command-line entry points."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .pretrained import from_pretrained
from .tokenizer import GPT2Tokenizer


ROOT = Path(__file__).resolve().parent.parent


def default_model() -> str:
    local = ROOT / "assets" / "gpt2"
    return str(local) if (local / "model.safetensors").is_file() else "openai-community/gpt2"


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=default_model(), help="Official repository ID or local pretrained weight directory")
    parser.add_argument("--checkpoint", type=Path, help="Handwritten model checkpoint saved by train.py")
    parser.add_argument("--cache-dir", default=str(ROOT / ".cache" / "huggingface"))
    parser.add_argument("--offline", action="store_true", help="Use downloaded files only")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--seed", type=int, default=42)


def add_sampling_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 selects greedy decoding")
    parser.add_argument("--top-k", type=int, default=50, help="0 keeps the full vocabulary")
    parser.add_argument("--greedy", action="store_true")


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available in this environment")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available in this environment")
    return torch.device(requested)


def load_runtime(args):
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    tokenizer = GPT2Tokenizer.from_pretrained(
        args.model, cache_dir=args.cache_dir, local_files_only=args.offline
    )
    if args.checkpoint:
        # Restrict checkpoints to tensors and basic types, excluding arbitrary pickle objects.
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("tokenizer_fingerprint") != tokenizer_fingerprint(tokenizer):
            raise ValueError("Checkpoint vocabulary or merge order does not match the tokenizer")
        model = GPT(GPTConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["model"], strict=True)
    else:
        model = from_pretrained(
            args.model, cache_dir=args.cache_dir, local_files_only=args.offline
        )
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint vocabulary size does not match the tokenizer")
    return model.to(device).eval(), tokenizer, device


def checkpoint_dict(model, **extra):
    return {"format_version": 1, "config": asdict(model.config), "model": model.state_dict(), **extra}


def tokenizer_fingerprint(tokenizer):
    serialized = json.dumps(
        {"vocab": tokenizer.encoder, "merges": list(tokenizer.bpe_ranks)},
        ensure_ascii=True, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()
