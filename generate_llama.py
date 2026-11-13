"""Generate with handwritten LLaMA, HF-format weights, and the matching HF tokenizer."""

from __future__ import annotations

import argparse

import torch

from gpt2.generation import generate
from gpt2.runtime import choose_device
from llama import from_pretrained


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF repository ID or local safetensors directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--revision", help="Optional HF commit hash or revision")
    parser.add_argument("--cache-dir")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    model = from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        local_files_only=args.offline, dtype=getattr(torch, args.dtype), device=device,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=model.pretrained["revision"], cache_dir=args.cache_dir,
        local_files_only=args.offline, trust_remote_code=False,
    )
    input_ids = tokenizer(args.prompt, return_tensors="pt")["input_ids"].to(device)
    output = generate(
        model, input_ids, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_k=args.top_k, do_sample=not args.greedy,
        eos_token_id=tokenizer.eos_token_id,
    )
    print(tokenizer.decode(output[0, input_ids.shape[1]:].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
