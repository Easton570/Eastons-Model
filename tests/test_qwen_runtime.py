"""Check context budgeting without loading weights or importing MLX."""

from types import SimpleNamespace
from threading import Event

import pytest

from qwen_runtime import PromptTooLong, QwenRuntime, prepare_prompt


class Tokenizer:
    def __init__(self):
        self.messages = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert tokenize and add_generation_prompt and return_dict is False
        self.messages = messages
        # Every message consumes a role marker plus its content length.
        return list(range(sum(len(item["content"]) + 1 for item in messages)))


def test_prompt_keeps_roles_and_reserves_the_answer_budget():
    tokenizer = Tokenizer()
    prepared = prepare_prompt(tokenizer, [("hello", "hi")], "again", 256, 2048)
    assert [item["role"] for item in tokenizer.messages] == ["system", "user", "assistant", "user"]
    assert prepared.history == [("hello", "hi")]
    assert "You are Easton" in tokenizer.messages[0]["content"]
    assert "Qwen3-4B-Instruct-2507" in tokenizer.messages[0]["content"]
    assert len(prepared.tokens) + 256 <= 2048


def test_prompt_drops_old_complete_turns_without_mutating_input():
    tokenizer = Tokenizer()
    history = [("old" * 200, "answer" * 200), ("recent", "yes")]
    prepared = prepare_prompt(tokenizer, history, "next", 256, 1024)
    assert prepared.history == [("recent", "yes")]
    assert history[0][0].startswith("old")
    assert [item["role"] for item in tokenizer.messages] == ["system", "user", "assistant", "user"]


def test_oversized_current_message_is_rejected_instead_of_corrupting_template():
    with pytest.raises(PromptTooLong):
        prepare_prompt(Tokenizer(), [], "x" * 1000, 256, 1024)


def test_mlx_stream_uses_template_tokens_and_retains_only_trimmed_history():
    runtime = object.__new__(QwenRuntime)
    runtime.model, runtime.tokenizer = object(), Tokenizer()
    runtime.context_length = 1024
    calls, cleanup = [], []
    runtime.mx = SimpleNamespace(clear_cache=lambda: cleanup.append(True))
    runtime.make_sampler = lambda **kwargs: kwargs

    def generate(model, tokenizer, **kwargs):
        calls.append(kwargs)
        yield SimpleNamespace(text="Hello", generation_tokens=1, generation_tps=12.0, peak_memory=2.8)
        yield SimpleNamespace(text="!", generation_tokens=2, generation_tps=12.0, peak_memory=2.8)

    runtime.stream_generate = generate
    payload = SimpleNamespace(message="Hi", history=[], temperature=.7, top_k=20, max_new_tokens=256, do_sample=False)
    prepared = runtime.prepare(payload)
    events = list(runtime.stream(prepared, payload, Event()))
    assert events[-1]["reply"] == "Hello!"
    assert events[-1]["history"] == [{"user": "Hi", "assistant": "Hello!"}]
    assert calls[0]["sampler"]["temp"] == 0
    assert calls[0]["prompt"] == prepared.tokens
    assert cleanup == [True]


def test_cancelled_generation_closes_generator_and_releases_mlx_cache():
    runtime = object.__new__(QwenRuntime)
    runtime.model, runtime.tokenizer = object(), object()
    cleanup = []
    runtime.mx = SimpleNamespace(clear_cache=lambda: cleanup.append("cache"))
    runtime.make_sampler = lambda **kwargs: None
    stop = Event()

    def generate(*args, **kwargs):
        try:
            stop.set()
            yield SimpleNamespace(text="ignored")
        finally:
            cleanup.append("generator")

    runtime.stream_generate = generate
    payload = SimpleNamespace(temperature=.7, top_k=20, max_new_tokens=256, do_sample=True)
    prepared = SimpleNamespace(tokens=[1], history=[], message="Hi")
    assert list(runtime.stream(prepared, payload, stop)) == []
    assert cleanup == ["generator", "cache"]


def test_checkpoint_generation_config_adds_both_eos_tokens(tmp_path):
    from qwen_runtime import add_generation_eos
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [151645, 151643]}')
    tokenizer = SimpleNamespace(eos_token_ids={151645})
    add_generation_eos(tokenizer, tmp_path)
    assert tokenizer.eos_token_ids == {151645, 151643}
