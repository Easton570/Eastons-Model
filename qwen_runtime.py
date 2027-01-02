"""Easton local chat runtime powered by Apple Silicon MLX and Persona v2 memory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import struct
from threading import Event, Lock

from exact_arithmetic import calculate_exact

MODEL_NAME = "Easton"
BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
ROOT = Path(__file__).resolve().parent
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_MODEL_PATH = ROOT / "models" / "qwen3-4b-instruct-2507-4bit"
DEFAULT_PERSONA_V2_PATH = ROOT / "persona" / "persona-v2"
DEFAULT_SYSTEM_PROMPT_PATH = DEFAULT_PERSONA_V2_PATH / "system.en.txt"


def load_system_prompt(path=DEFAULT_SYSTEM_PROMPT_PATH):
    """Read the server-owned persona once at startup; never silently fall back."""
    prompt = Path(path).read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("The Easton system prompt must not be empty.")
    return prompt


class PromptTooLong(ValueError):
    """The current message exceeds the available prompt budget."""


class AnswerBudgetTooSmall(ValueError):
    """A complete factual or calculated reply cannot fit the output budget."""


@dataclass(frozen=True)
class ApprovedReply:
    reply: str
    history: list[tuple[str, str]]
    message: str
    mode: str
    fact_ids: tuple[str, ...] = ()


def render_runtime_status(language: str, adapter_path=None) -> str:
    """Describe this running process honestly without inventing unverified claims."""
    if language == "zh":
        serving = (
            "当前对话已加载微调 LoRA 适配器。"
            if adapter_path is not None
            else "当前对话运行在基础量化模型上，未加载微调适配器。"
        )
        return serving + "本地运行状态与回答内容相互独立。"
    serving = (
        "This chat has a fine-tuned LoRA adapter loaded. "
        if adapter_path is not None
        else "This chat uses the quantized base model with no fine-tuned adapter loaded. "
    )
    return serving + "Runtime adapter status is reported directly from the active server process."


@dataclass
class PreparedPrompt:
    tokens: list[int]
    history: list[tuple[str, str]]
    message: str
    temperature_cap: float | None = None
    memory_ids: tuple[str, ...] = ()


def prepare_prompt(
    tokenizer,
    history,
    message,
    max_new_tokens,
    context_length,
    *,
    system_prompt,
    temperature_cap=None,
    memory_ids=(),
):
    """Keep complete recent turns and reserve room for the generated answer."""
    budget = context_length - max_new_tokens
    kept = list(history)
    while True:
        messages = [{"role": "system", "content": system_prompt}]
        for user, assistant in kept:
            messages.extend([
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ])
        messages.append({"role": "user", "content": message})
        tokens = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if len(tokens) <= budget:
            return PreparedPrompt(
                list(tokens),
                kept,
                message,
                temperature_cap=temperature_cap,
                memory_ids=tuple(memory_ids),
            )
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


def qwen3_lora_projection_shapes(base_config: dict) -> dict[str, tuple[int, int]]:
    """Return `(in_features, out_features)` for all supported Qwen3 LoRA projections."""
    hidden = base_config["hidden_size"]
    q_dim = base_config["num_attention_heads"] * base_config["head_dim"]
    kv_dim = base_config["num_key_value_heads"] * base_config["head_dim"]
    shapes = {
        "self_attn.q_proj": (hidden, q_dim),
        "self_attn.k_proj": (hidden, kv_dim),
        "self_attn.v_proj": (hidden, kv_dim),
        "self_attn.o_proj": (q_dim, hidden),
    }
    inter = base_config.get("intermediate_size")
    if type(inter) is int and inter > 0:
        shapes.update({
            "mlp.gate_proj": (hidden, inter),
            "mlp.up_proj": (hidden, inter),
            "mlp.down_proj": (inter, hidden),
        })
    return shapes


def _is_compatible_persona_v2_prompt(
    prompt_path: Path,
    expected_prompt_hash: str,
    actual_prompt_hash: str,
) -> bool:
    """Accept reviewed historical `persona-v2` prompt hashes only when `manifest.json` verifies the current file."""
    if prompt_path.name != "system.en.txt":
        return False
    manifest_path = prompt_path.parent / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 2
        or manifest.get("bundle_version") != "persona-v2"
        or manifest.get("profile") != "hybrid-rag-v2"
    ):
        return False
    files = manifest.get("files")
    compat = manifest.get("compatible_system_prompt_sha256")
    return (
        isinstance(files, dict)
        and files.get("system.en.txt") == actual_prompt_hash
        and isinstance(compat, list)
        and expected_prompt_hash in compat
    )


def validate_adapter_path(adapter_path, model_path, *, system_prompt_path=None):
    """Validate an optional local Qwen LoRA before importing MLX or allocating memory."""
    if adapter_path is None:
        return None
    if not str(adapter_path).strip():
        raise ValueError("QWEN_ADAPTER_PATH must name an adapter directory or be unset.")
    path = Path(adapter_path).expanduser().resolve()
    config_path = path / "adapter_config.json"
    weights_path = path / "adapters.safetensors"
    for required in (config_path, weights_path):
        if not required.is_file():
            raise FileNotFoundError(f"The selected adapter is incomplete: {required}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The adapter configuration must be a JSON object.")
    model_path = Path(model_path).expanduser().resolve()
    model_ref = config.get("model")
    if not isinstance(model_ref, str) or not model_ref.strip():
        raise ValueError("The adapter configuration must identify its base model.")
    if model_ref != MODEL_ID and Path(model_ref).expanduser().resolve() != model_path:
        raise ValueError("The adapter was trained for a different base model.")
    base_bytes = (model_path / "config.json").read_bytes()
    expected_hash = config.get("base_model_config_sha256")
    if expected_hash is not None and expected_hash != hashlib.sha256(base_bytes).hexdigest():
        raise ValueError("The adapter base model configuration does not match these weights.")
    expected_prompt_hash = config.get("system_prompt_sha256")
    if expected_prompt_hash is not None:
        prompt_path = Path(
            DEFAULT_SYSTEM_PROMPT_PATH if system_prompt_path is None else system_prompt_path
        ).expanduser().resolve()
        actual_prompt_hash = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
        if expected_prompt_hash != actual_prompt_hash and not _is_compatible_persona_v2_prompt(
            prompt_path, expected_prompt_hash, actual_prompt_hash
        ):
            raise ValueError("The adapter requires its matching reviewed system prompt.")
    base = json.loads(base_bytes)
    layers = config.get("num_layers")
    params = config.get("lora_parameters")
    if config.get("fine_tune_type", "lora") != "lora" or not isinstance(params, dict):
        raise ValueError("This runtime supports a configured LoRA adapter only.")
    if type(layers) is not int or not 1 <= layers <= base["num_hidden_layers"]:
        raise ValueError("The adapter layer count is incompatible with the base model.")
    rank, scale, dropout = (params.get(key) for key in ("rank", "scale", "dropout"))
    if type(rank) is not int or rank < 1:
        raise ValueError("The adapter rank must be a positive integer.")
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("The adapter scale must be finite and positive.")
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("The adapter dropout must be between zero and one.")
    keys = params.get("keys")
    proj_shapes = qwen3_lora_projection_shapes(base)
    if not isinstance(keys, list) or not keys or any(not isinstance(key, str) for key in keys):
        raise ValueError("The adapter must explicitly select its target projections.")
    if len(set(keys)) != len(keys) or not set(keys).issubset(proj_shapes):
        raise ValueError(
            "The adapter must target q_proj, k_proj, v_proj, o_proj, or configured MLP projections without duplicate keys."
        )

    with weights_path.open("rb") as stream:
        raw_length = stream.read(8)
        if len(raw_length) != 8:
            raise ValueError("The adapter weights have an invalid safetensors header.")
        header_length = struct.unpack("<Q", raw_length)[0]
        if not 2 <= header_length <= 16 * 1024 * 1024:
            raise ValueError("The adapter safetensors header length is invalid.")
        header = json.loads(stream.read(header_length))
    if not isinstance(header, dict):
        raise ValueError("The adapter safetensors header must be an object.")
    expected = {}
    for layer in range(base["num_hidden_layers"] - layers, base["num_hidden_layers"]):
        for key in keys:
            in_dim, out_dim = proj_shapes[key]
            prefix = f"model.layers.{layer}.{key}"
            expected[f"{prefix}.lora_a"] = [in_dim, rank]
            expected[f"{prefix}.lora_b"] = [rank, out_dim]
    if set(header) - {"__metadata__"} != set(expected):
        raise ValueError("The adapter contains missing or unexpected LoRA tensors.")
    data_size = weights_path.stat().st_size - 8 - header_length
    dtype_sizes = {"F32": 4, "F16": 2, "BF16": 2}
    for name, shape in expected.items():
        item = header[name]
        if not isinstance(item, dict) or item.get("shape") != shape:
            raise ValueError(f"The adapter tensor shape is incompatible: {name}")
        offsets, size = item.get("data_offsets"), dtype_sizes.get(item.get("dtype"))
        if (
            size is None or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(value) is not int for value in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= data_size
            or offsets[1] - offsets[0] != math.prod(shape) * size
        ):
            raise ValueError(f"The adapter tensor data is incomplete or invalid: {name}")
    return path


class QwenRuntime:
    """One resident quantized model; call from a single dedicated worker thread."""

    def __init__(
        self,
        model_path=None,
        context_length=DEFAULT_CONTEXT_LENGTH,
        *,
        adapter_path=None,
        system_prompt_path=None,
        fact_mode="off",
        facts_path=None,
    ):
        if fact_mode not in {"off", "persona_rag"}:
            raise ValueError("EASTON_FACT_MODE must be 'off' or 'persona_rag'.")
        self._persona_lock = Lock()
        self.persona_engine = None
        if fact_mode == "persona_rag":
            from persona_rag import PersonaMemoryEngine

            bundle = Path(facts_path or DEFAULT_PERSONA_V2_PATH).resolve()
            self.persona_engine = PersonaMemoryEngine(bundle)
            if system_prompt_path is None:
                system_prompt_path = bundle / "system.en.txt"
        selected_prompt = Path(
            DEFAULT_SYSTEM_PROMPT_PATH if system_prompt_path is None else system_prompt_path
        ).expanduser().resolve()
        self.system_prompt = load_system_prompt() if system_prompt_path is None else load_system_prompt(selected_prompt)
        path = Path(model_path or DEFAULT_MODEL_PATH).expanduser().resolve()
        if not (path / "config.json").is_file() or not (path / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"Easton model weights are missing at {path}. Run python3 scripts/download_weights.py first."
            )
        if not 1024 <= context_length <= 4096:
            raise ValueError("QWEN_CONTEXT_LENGTH must be between 1024 and 4096 on this local setup.")
        self._model_path = path
        self.adapter_path = validate_adapter_path(adapter_path, path, system_prompt_path=selected_prompt)

        import mlx.core as mx
        from mlx_lm import load, stream_generate
        import mlx_lm.sample_utils as sample_utils

        if not mx.metal.is_available():
            raise RuntimeError("The Easton runtime requires Apple Silicon with Metal available.")
        mx.set_cache_limit(128 * 1024 * 1024)
        resident_budget = 0 if os.environ.get("QWEN_KEEP_RESIDENT") == "0" else min(
            3 * 1024**3, mx.device_info()["max_recommended_working_set_size"],
        )
        mx.set_wired_limit(resident_budget)
        self.mx = mx
        load_options = {"tokenizer_config": {"trust_remote_code": False}}
        if self.adapter_path is not None:
            load_options["adapter_path"] = str(self.adapter_path)
        self.model, self.tokenizer = load(str(path), **load_options)
        add_generation_eos(self.tokenizer, path)
        self.stream_generate = stream_generate
        self.make_sampler = sample_utils.make_sampler
        self.make_logits_processors = getattr(sample_utils, "make_logits_processors", None)
        self.context_length = context_length
        fact_bundle = "persona-v2" if self.persona_engine else None
        defaults = (
            {"temperature": 0.45, "top_k": 20, "max_new_tokens": 384, "do_sample": True}
            if fact_mode == "persona_rag"
            else {"temperature": 0.7, "top_k": 20, "max_new_tokens": 256, "do_sample": True}
        )
        self.info = {
            "status": "ready",
            "model": MODEL_NAME,
            "base_model": BASE_MODEL_ID,
            "backend": "mlx",
            "device": "Apple Silicon GPU (MLX)",
            "quantization": "4-bit",
            "streaming": True,
            "context_length": context_length,
            "fact_mode": fact_mode,
            "fact_bundle": fact_bundle,
            "memory_count": len(self.persona_engine.memories) if self.persona_engine else 0,
            "fact_bundle_sha256": self.persona_engine.bundle_sha256 if self.persona_engine else None,
            "adapter_active": self.adapter_path is not None,
            "resident_memory_budget_gib": round(resident_budget / 1024**3, 2),
            "defaults": defaults,
        }

    def refresh_persona_engine(self):
        """Hot-reload verified `persona-v2` memories on disk changes without reloading 4B weights."""
        if getattr(self, "persona_engine", None) is None:
            return None
        lock = getattr(self, "_persona_lock", None)
        if lock is None:
            lock_cm = None
        else:
            lock_cm = lock
        if lock_cm is not None:
            lock_cm.acquire()
        try:
            current = self.persona_engine
            updated = current.reload_if_changed()
            if updated is not current:
                if getattr(self, "adapter_path", None) is not None and getattr(self, "_model_path", None) is not None:
                    validate_adapter_path(
                        self.adapter_path,
                        self._model_path,
                        system_prompt_path=updated.bundle_path / "system.en.txt",
                    )
                self.persona_engine = updated
                self.system_prompt = updated.base_system_prompt
                if isinstance(getattr(self, "info", None), dict):
                    self.info["memory_count"] = len(updated.memories)
                    self.info["fact_bundle_sha256"] = updated.bundle_sha256
            return self.persona_engine
        finally:
            if lock_cm is not None:
                lock_cm.release()

    def prepare(self, payload):
        history = [(turn.user, turn.assistant) for turn in payload.history]
        calculation = calculate_exact(payload.message)
        if calculation is not None:
            if len(self.tokenizer.encode(calculation, add_special_tokens=False)) > payload.max_new_tokens:
                raise AnswerBudgetTooSmall("Increase max_new_tokens to fit the complete calculation result.")
            return ApprovedReply(calculation, history[-31:], payload.message, "arithmetic")
        refresh = getattr(self, "refresh_persona_engine", None)
        persona_engine = refresh() if callable(refresh) else getattr(self, "persona_engine", None)
        if persona_engine is not None:
            turn = persona_engine.prepare_turn(payload.message, history)
            if turn.mode == "status":
                answer = render_runtime_status(turn.language, self.adapter_path)
                if len(self.tokenizer.encode(answer, add_special_tokens=False)) > payload.max_new_tokens:
                    raise AnswerBudgetTooSmall("Increase max_new_tokens to fit a complete status reply.")
                return ApprovedReply(answer, history[-31:], payload.message, "status")
            return prepare_prompt(
                self.tokenizer,
                history,
                payload.message,
                payload.max_new_tokens,
                self.context_length,
                system_prompt=turn.system_prompt,
                temperature_cap=turn.recommended_temperature_cap,
                memory_ids=turn.memory_ids,
            )
        return prepare_prompt(
            self.tokenizer,
            history,
            payload.message,
            payload.max_new_tokens,
            self.context_length,
            system_prompt=self.system_prompt,
        )

    def stream(self, prepared, payload, stop: Event):
        if isinstance(prepared, ApprovedReply):
            if stop.is_set():
                return
            yield {"type": "delta", "text": prepared.reply}
            if stop.is_set():
                return
            yield {
                "type": "done",
                "reply": prepared.reply,
                "history": [
                    {"user": u, "assistant": a}
                    for u, a in prepared.history + [(prepared.message, prepared.reply)]
                ],
                "prompt_tokens": 0,
                "generation_tokens": 0,
                "generation_tps": 0.0,
                "peak_memory_gb": 0.0,
            }
            return
        temp = payload.temperature if payload.do_sample else 0.0
        temp_cap = getattr(prepared, "temperature_cap", None)
        if payload.do_sample and temp_cap is not None:
            temp = min(temp, temp_cap)
        sampler = self.make_sampler(temp=temp, top_p=0.8, top_k=payload.top_k)
        generate_kwargs = {
            "prompt": prepared.tokens,
            "max_tokens": payload.max_new_tokens,
            "sampler": sampler,
            "prefill_step_size": 256,
        }
        make_processors = getattr(self, "make_logits_processors", None)
        if callable(make_processors):
            processors = make_processors(repetition_penalty=1.05, repetition_context_size=32)
            if processors:
                generate_kwargs["logits_processors"] = processors
        from persona_rag import StreamingProseSanitizer

        sanitizer = StreamingProseSanitizer()
        pieces = []
        last = None
        generation = self.stream_generate(
            self.model,
            self.tokenizer,
            **generate_kwargs,
        )
        try:
            for result in generation:
                if stop.is_set():
                    return
                last = result
                if result.text:
                    cleaned = sanitizer.feed(result.text)
                    if cleaned:
                        pieces.append(cleaned)
                        yield {"type": "delta", "text": cleaned}
            if stop.is_set():
                return
            tail = sanitizer.flush()
            if tail:
                pieces.append(tail)
                yield {"type": "delta", "text": tail}
            answer = "".join(pieces)
            history = prepared.history + [(prepared.message, answer)]
            yield {
                "type": "done",
                "reply": answer,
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
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    fact_mode = os.environ.get("EASTON_FACT_MODE", "persona_rag")
    return QwenRuntime(
        model_path=os.environ.get("QWEN_MODEL_PATH"),
        context_length=int(os.environ.get("QWEN_CONTEXT_LENGTH", DEFAULT_CONTEXT_LENGTH)),
        adapter_path=os.environ.get("QWEN_ADAPTER_PATH"),
        system_prompt_path=os.environ.get("QWEN_SYSTEM_PROMPT_PATH"),
        fact_mode=fact_mode,
        facts_path=os.environ.get("EASTON_FACTS_PATH") or DEFAULT_PERSONA_V2_PATH,
    )
