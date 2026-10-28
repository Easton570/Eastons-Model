"""Multi-turn chat by text continuation; original GPT-2 has no chat template or role tokens."""

import argparse

import torch

from gpt2.generation import generate
from gpt2.runtime import add_model_arguments, add_sampling_arguments, load_runtime


DEFAULT_PREFIX = (
    "The following is a conversation between a human and an AI assistant.\n"
    "Human: Hello!\nAssistant: Hello! How can I help you?\n"
)
STOP_STRINGS = ("\nHuman:", "\nUser:", "\nAssistant:")


def build_prompt(history: list[tuple[str, str]], message: str, prefix: str = DEFAULT_PREFIX) -> str:
    return prefix + "".join(f"Human: {user}\nAssistant: {reply}\n" for user, reply in history) + (
        f"Human: {message}\nAssistant:"
    )


def reply(model, tokenizer, history, message, *, max_new_tokens=64, temperature=.8, top_k=50, do_sample=True):
    """Keep recent complete turns; crop overlong messages from the left by token."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive for chat")
    device = next(model.parameters()).device
    kept = list(history)
    # Reserve generation space by dropping old complete turns before cropping role text.
    budget = max(1, model.config.max_seq_len - min(max_new_tokens, model.config.max_seq_len - 1))
    tokens = tokenizer.encode(build_prompt(kept, message))
    while kept and len(tokens) > budget:
        kept.pop(0)
        tokens = tokenizer.encode(build_prompt(kept, message))
    if len(tokens) > budget:
        tokens = tokens[-budget:]
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    result = generate(
        model, input_ids, max_new_tokens, temperature, top_k, tokenizer.eos_token_id,
        do_sample=do_sample, tokenizer=tokenizer, stop_strings=STOP_STRINGS,
    )
    answer = tokenizer.decode(result[0, len(tokens):].tolist(), skip_special_tokens=True)
    positions = [answer.find(marker) for marker in STOP_STRINGS if marker in answer]
    if positions:
        answer = answer[:min(positions)]
    answer = answer.strip()
    return answer, kept + [(message, answer)]


def main():
    parser = argparse.ArgumentParser(description="Multi-turn chat with handwritten GPT-2 (English recommended)")
    add_model_arguments(parser)
    add_sampling_arguments(parser)
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    model, tokenizer, device = load_runtime(args)
    print(f"GPT-2 small | {model.num_parameters():,} parameters | {device}")
    print("Original GPT-2 is an English text continuation model. /reset clears history; /exit quits.")
    history = []
    while True:
        try:
            message = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in {"/exit", "/quit"}:
            break
        if message == "/reset":
            history.clear()
            print("History cleared.")
            continue
        if not message:
            continue
        answer, history = reply(
            model, tokenizer, history, message,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_k=args.top_k, do_sample=not args.greedy,
        )
        print(f"GPT-2> {answer if answer else '[The model generated an end marker or an empty reply]'}")


if __name__ == "__main__":
    main()
