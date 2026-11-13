"""Easton local chat runtime, powered by Qwen and independent of research models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import os
from threading import Event


MODEL_NAME = "Easton"
BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / "models" / "qwen3-4b-instruct-2507-4bit"
SYSTEM_PROMPT = (
    "You are Easton, a helpful assistant based on Qwen3-4B-Instruct-2507. "
    "Reply in the user's language unless asked otherwise. "
    "If asked about your origin, explain that Easton is this application's name "
    "and Qwen is the underlying pretrained model."
)


class PromptTooLong(ValueError):
    """The current message exceeds the available prompt budget."""


@dataclass
class PreparedPrompt:
    tokens: list[int]
    history: list[tuple[str, str]]
    message: str


def prepare_prompt(tokenizer, history, message, max_new_tokens, context_length):
    """Keep complete recent turns and reserve room for the generated answer."""
    budget = context_length - max_new_tokens
    kept = list(history)
    while True:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for user, assistant in kept:
            messages.extend([
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ])
        messages.append({"role": "user", "content": message})
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        if len(tokens) <= budget:
            return PreparedPrompt(list(tokens), kept, message)
        if not kept:
            raise PromptTooLong("This message is too long for the model's context. Shorten it and try again.")
        kept.pop(0)


def add_generation_eos(tokenizer, model_path):
    """Honor all stop tokens from the checkpoint's generation configuration."""
    config_path = Path(model_path) / "generation_config.json"
    if config_path.is_file():
        eos_ids = json.loads(config_path.read_text(encoding="utf-8")).get("eos_token_id", [])
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        tokenizer.eos_token_ids = set(tokenizer.eos_token_ids) | set(eos_ids or [])


class QwenRuntime:
    """One resident quantized model; call from a single dedicated worker thread."""

    def __init__(self, model_path=None, context_length=2048):
        path = Path(model_path or DEFAULT_MODEL_PATH).expanduser().resolve()
        if not (path / "config.json").is_file() or not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Easton model weights are missing at {path}. Run download_easton.py first.")
        if not 1024 <= context_length <= 4096:
            raise ValueError("QWEN_CONTEXT_LENGTH must be between 1024 and 4096 on this local setup.")
        # Imports stay here so research tests and GPT startup do not require MLX.
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        if not mx.metal.is_available():
            raise RuntimeError("The Easton runtime requires Apple Silicon with Metal available.")
        mx.set_cache_limit(128 * 1024 * 1024)
        # Keep the quantized working set resident between turns on an 8GB Mac.
        # MLX LM temporarily raises this during generation, then restores it.
        resident_budget = 0 if os.environ.get("QWEN_KEEP_RESIDENT") == "0" else min(
            3 * 1024**3, mx.device_info()["max_recommended_working_set_size"],
        )
        mx.set_wired_limit(resident_budget)
        self.mx = mx
        self.model, self.tokenizer = load(str(path), tokenizer_config={"trust_remote_code": False})
        add_generation_eos(self.tokenizer, path)
        self.stream_generate = stream_generate
        self.make_sampler = make_sampler
        self.context_length = context_length
        self.info = {
            "status": "ready",
            "model": MODEL_NAME,
            "base_model": BASE_MODEL_ID,
            "backend": "mlx",
            "device": "Apple Silicon GPU (MLX)",
            "quantization": "4-bit",
            "streaming": True,
            "context_length": context_length,
            "resident_memory_budget_gib": round(resident_budget / 1024**3, 2),
            "defaults": {"temperature": 0.7, "top_k": 20, "max_new_tokens": 256, "do_sample": True},
        }

    def prepare(self, payload):
        return prepare_prompt(
            self.tokenizer, [(turn.user, turn.assistant) for turn in payload.history],
            payload.message, payload.max_new_tokens, self.context_length,
        )

    def stream(self, prepared, payload, stop: Event):
        sampler = self.make_sampler(
            temp=payload.temperature if payload.do_sample else 0.0,
            top_p=0.8, top_k=payload.top_k,
        )
        pieces = []
        last = None
        generation = self.stream_generate(
            self.model, self.tokenizer, prompt=prepared.tokens,
            max_tokens=payload.max_new_tokens, sampler=sampler, prefill_step_size=256,
        )
        try:
            for result in generation:
                if stop.is_set():
                    return
                last = result
                if result.text:
                    pieces.append(result.text)
                    yield {"type": "delta", "text": result.text}
            if stop.is_set():
                return
            answer = "".join(pieces)
            history = prepared.history + [(prepared.message, answer)]
            yield {
                "type": "done", "reply": answer,
                "history": [{"user": u, "assistant": a} for u, a in history[-32:]],
                "prompt_tokens": len(prepared.tokens),
                "generation_tokens": getattr(last, "generation_tokens", 0),
                "generation_tps": round(getattr(last, "generation_tps", 0.0), 2),
                "peak_memory_gb": round(getattr(last, "peak_memory", 0.0), 3),
            }
        finally:
            generation.close()
            self.mx.clear_cache()


def load_qwen_runtime():
    # Startup is local-only. Network access belongs to the explicit download script.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return QwenRuntime(
        model_path=os.environ.get("QWEN_MODEL_PATH"),
        context_length=int(os.environ.get("QWEN_CONTEXT_LENGTH", "2048")),
    )
