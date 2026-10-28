"""Text continuation: python generate.py --prompt 'The meaning of life is'"""

import argparse

import torch

from gpt2.generation import generate
from gpt2.runtime import add_model_arguments, add_sampling_arguments, load_runtime


def main():
    parser = argparse.ArgumentParser(description="Continue text with handwritten GPT-2 and real pretrained weights")
    add_model_arguments(parser)
    add_sampling_arguments(parser)
    parser.add_argument("--prompt", default="Hello, I'm a language model,")
    args = parser.parse_args()
    model, tokenizer, device = load_runtime(args)
    tokens = tokenizer.encode(args.prompt) or [tokenizer.eos_token_id]
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    result = generate(
        model, input_ids, args.max_new_tokens, args.temperature, args.top_k,
        tokenizer.eos_token_id, do_sample=not args.greedy,
    )
    print(tokenizer.decode(result[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
