"""Weight-loading example; strict parameter mapping lives in gpt2/pretrained.py."""

import argparse

import torch

from gpt2.pretrained import from_pretrained, load_gpt2_weights
from gpt2.runtime import add_model_arguments, load_runtime


def main():
    parser = argparse.ArgumentParser(description="Load official pretrained weights into the handwritten GPT class")
    add_model_arguments(parser)
    args = parser.parse_args()
    model, tokenizer, device = load_runtime(args)
    ids = torch.tensor([tokenizer.encode("The capital of France is")], device=device)
    with torch.no_grad():
        next_id = model(ids)[0, -1].argmax().item()
    print(f"parameters={model.num_parameters():,}; head tied={model.head.weight is model.token_emb.weight}")
    print(f"next_token_id={next_id}; text={tokenizer.decode([next_id])!r}")


if __name__ == "__main__":
    main()
