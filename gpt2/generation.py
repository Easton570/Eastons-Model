"""Autoregressive sampling returns prompt plus new tokens; batches require equal lengths without padding."""

import math
from collections.abc import Sequence

import torch
from torch.nn import functional as F


def top_k_filter(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    """Keep the top k scores per row; 0 / None disables filtering. Preserve the input tensor."""
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise ValueError("top_k must be a nonnegative integer or None")
    if top_k is None or top_k == 0:
        return logits.clone()
    k = min(top_k, logits.size(-1))
    values, indices = torch.topk(logits, k, dim=-1)
    return torch.full_like(logits, float("-inf")).scatter(-1, indices, values)


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int | None = 50,
    eos_token_id: int | None = 50256,
    do_sample: bool = True,
    generator: torch.Generator | None = None,
    tokenizer=None,
    stop_strings: Sequence[str] = (),
) -> torch.Tensor:
    """Predict the next token from the last position and append it to the input.

    temperature=0 or do_sample=False uses argmax. EOS is appended to the result.
    Completed rows are padded with EOS until all rows finish. stop_strings supports one conversation.
    The caller removes retained stop markers. Crop overflowing context and recompute positions.
    """
    if input_ids.ndim != 2 or input_ids.size(0) == 0 or input_ids.size(1) == 0:
        raise ValueError("input_ids must be a nonempty [batch, sequence] tensor")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must use torch.long")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise ValueError("top_k must be a nonnegative integer or None")
    if eos_token_id is not None and (
        isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int)
        or not 0 <= eos_token_id < model.config.vocab_size
    ):
        raise ValueError("eos_token_id is outside the vocabulary")
    if stop_strings and (tokenizer is None or input_ids.size(0) != 1):
        raise ValueError("stop_strings requires a tokenizer and batch=1")
    if any(not isinstance(s, str) or not s for s in stop_strings):
        raise ValueError("Stop markers must be nonempty strings")

    was_training = model.training
    model.eval()
    ids = input_ids.clone()
    prompt_length = ids.size(1)
    finished = torch.zeros(ids.size(0), dtype=torch.bool, device=ids.device)
    try:
        for _ in range(max_new_tokens):
            context = ids[:, -model.config.max_seq_len:]
            logits = model(context)[:, -1, :]
            if not do_sample or temperature == 0:
                next_ids = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = top_k_filter(logits / temperature, top_k)
                probabilities = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probabilities, 1, generator=generator)
            if eos_token_id is not None:
                next_ids = torch.where(finished[:, None], eos_token_id, next_ids)
                finished |= next_ids[:, 0].eq(eos_token_id)
            ids = torch.cat((ids, next_ids), dim=1)
            if bool(finished.all()):
                break
            if stop_strings:
                text = tokenizer.decode(ids[0, prompt_length:].tolist(), skip_special_tokens=True)
                if any(marker in text for marker in stop_strings):
                    break
    finally:
        model.train(was_training)
    return ids
