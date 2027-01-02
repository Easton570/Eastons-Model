"""Check context budgeting without loading weights or importing MLX."""

from types import ModuleType, SimpleNamespace
from threading import Event
import hashlib
import json
import struct
import sys

import pytest

from qwen_runtime import PromptTooLong, QwenRuntime, load_system_prompt, prepare_prompt, validate_adapter_path


class Tokenizer:
    def __init__(self):
        self.messages = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert tokenize and add_generation_prompt and return_dict is False
        self.messages = messages
        # Every message consumes a role marker plus its content length.
        return list(range(sum(len(item["content"]) + 1 for item in messages)))


@pytest.fixture
def persona():
    return load_system_prompt()


def prompt_size(persona, history, message):
    """Count this test tokenizer's units, not the real model's tokens."""
    return len(persona) + 1 + sum(len(user) + len(assistant) + 2 for user, assistant in history) + len(message) + 1


@pytest.mark.parametrize("answer_budget", [64, 256, 512])
def test_prompt_keeps_roles_and_reserves_the_exact_answer_budget(persona, answer_budget):
    tokenizer = Tokenizer()
    history = [("hello", "hi")]
    context_length = prompt_size(persona, history, "again") + answer_budget
    prepared = prepare_prompt(tokenizer, history, "again", answer_budget, context_length, system_prompt=persona)
    assert [item["role"] for item in tokenizer.messages] == ["system", "user", "assistant", "user"]
    assert prepared.history == history
    assert tokenizer.messages[0] == {"role": "system", "content": persona}
    assert len(prepared.tokens) + answer_budget == context_length


def test_prompt_drops_old_complete_turns_without_mutating_input_or_persona(persona):
    tokenizer = Tokenizer()
    history = [("old" * 200, "answer" * 200), ("recent", "yes")]
    original = list(history)
    context_length = prompt_size(persona, history[1:], "next") + 256
    prepared = prepare_prompt(tokenizer, history, "next", 256, context_length, system_prompt=persona)
    assert prepared.history == [("recent", "yes")]
    assert history == original
    assert tokenizer.messages[0] == {"role": "system", "content": persona}
    assert [item["role"] for item in tokenizer.messages] == ["system", "user", "assistant", "user"]
    assert len(prepared.tokens) + 256 == context_length


def test_one_unit_over_budget_rejects_instead_of_truncating_system_or_current_message(persona):
    tokenizer = Tokenizer()
    message = "Explain your background."
    context_length = prompt_size(persona, [], message) + 256 - 1
    with pytest.raises(PromptTooLong):
        prepare_prompt(tokenizer, [("old", "reply")], message, 256, context_length, system_prompt=persona)
    assert tokenizer.messages == [
        {"role": "system", "content": persona},
        {"role": "user", "content": message},
    ]


def test_system_prompt_itself_cannot_be_silently_removed_to_fit(persona):
    with pytest.raises(PromptTooLong):
        prepare_prompt(Tokenizer(), [], "Hi", 256, len(persona) + 256, system_prompt=persona)


def test_prompt_loader_reads_utf8_and_strips_only_outer_whitespace(tmp_path):
    path = tmp_path / "persona.txt"
    path.write_text("\n  Easton \u2014 AI counterpart.\nKeep this second line.  \n", encoding="utf-8")
    assert load_system_prompt(path) == "Easton \u2014 AI counterpart.\nKeep this second line."


@pytest.mark.parametrize("contents", ["", " \n\t "])
def test_empty_persona_is_rejected_instead_of_using_the_generic_assistant(tmp_path, contents):
    path = tmp_path / "persona.txt"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_system_prompt(path)


def test_missing_persona_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_system_prompt(tmp_path / "missing.txt")


def test_prepare_reuses_the_runtime_persona_without_reading_files(persona, monkeypatch):
    import qwen_runtime

    runtime = object.__new__(QwenRuntime)
    runtime.tokenizer = Tokenizer()
    runtime.system_prompt = persona
    runtime.context_length = len(persona) + 512

    def unexpected_reload():
        raise AssertionError("A request must use the persona loaded at startup.")

    monkeypatch.setattr(qwen_runtime, "load_system_prompt", unexpected_reload)
    for message in ["What is your background?", "\u4f60\u662f\u771f\u4eba\u5417\uff1f"]:
        prepared = runtime.prepare(SimpleNamespace(message=message, history=[], max_new_tokens=256))
        assert prepared.message == message
        assert runtime.tokenizer.messages[0] == {"role": "system", "content": persona}


def test_mlx_stream_uses_template_tokens_and_retains_only_trimmed_history(persona):
    runtime = object.__new__(QwenRuntime)
    runtime.model, runtime.tokenizer = object(), Tokenizer()
    runtime.system_prompt = persona
    runtime.context_length = prompt_size(persona, [("recent", "yes")], "Hi") + 256
    calls, cleanup, processor_calls = [], [], []
    runtime.mx = SimpleNamespace(clear_cache=lambda: cleanup.append(True))
    runtime.make_sampler = lambda **kwargs: kwargs
    runtime.make_logits_processors = lambda **kwargs: (processor_calls.append(kwargs) or ["rep-proc"])

    def generate(model, tokenizer, **kwargs):
        calls.append(kwargs)
        yield SimpleNamespace(text="Hello", generation_tokens=1, generation_tps=12.0, peak_memory=2.8)
        yield SimpleNamespace(text="!", generation_tokens=2, generation_tps=12.0, peak_memory=2.8)

    runtime.stream_generate = generate
    payload = SimpleNamespace(
        message="Hi", history=[SimpleNamespace(user="old" * 200, assistant="reply" * 200), SimpleNamespace(user="recent", assistant="yes")],
        temperature=.7, top_k=20, max_new_tokens=256, do_sample=False,
    )
    prepared = runtime.prepare(payload)
    events = list(runtime.stream(prepared, payload, Event()))
    assert events[-1]["reply"] == "Hello!"
    assert events[-1]["history"] == [{"user": "recent", "assistant": "yes"}, {"user": "Hi", "assistant": "Hello!"}]
    assert calls[0]["sampler"]["temp"] == 0
    assert calls[0]["logits_processors"] == ["rep-proc"]
    assert processor_calls == [{"repetition_penalty": 1.05, "repetition_context_size": 32}]
    assert calls[0]["prompt"] == prepared.tokens
    assert cleanup == [True]


def test_mlx_stream_strips_markdown_emphasis_while_preserving_code(persona):
    runtime = object.__new__(QwenRuntime)
    runtime.model, runtime.tokenizer = object(), Tokenizer()
    runtime.system_prompt = persona
    runtime.context_length = prompt_size(persona, [], "Hi") + 256
    runtime.mx = SimpleNamespace(clear_cache=lambda: None)
    runtime.make_sampler = lambda **kwargs: kwargs

    chunks = [
        "我坚持", "**", "权责一致", "**", "，也写了 ", "*", "Plato's Blind Spot", "*", "。\n",
        "```python\n", "def f(*args, **kwargs):\n", "    return 2 * 3\n", "```",
    ]

    def generate(model, tokenizer, **kwargs):
        for idx, text in enumerate(chunks, 1):
            yield SimpleNamespace(text=text, generation_tokens=idx, generation_tps=20.0, peak_memory=2.5)

    runtime.stream_generate = generate
    payload = SimpleNamespace(
        message="Hi", history=[], temperature=0.4, top_k=20, max_new_tokens=256, do_sample=False,
    )
    prepared = runtime.prepare(payload)
    events = list(runtime.stream(prepared, payload, Event()))
    deltas = "".join(e["text"] for e in events if e["type"] == "delta")
    final_reply = events[-1]["reply"]
    assert deltas == final_reply
    expected = "我坚持权责一致，也写了 Plato's Blind Spot。\n```python\ndef f(*args, **kwargs):\n    return 2 * 3\n```"
    assert final_reply == expected
    assert events[-1]["history"][-1]["assistant"] == expected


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


@pytest.fixture
def adapter_fixture(tmp_path):
    """Use a tiny synthetic checkpoint; never read real model tensors."""
    model_path = tmp_path / "base"
    model_path.mkdir()
    base = {"num_hidden_layers": 3, "hidden_size": 8, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 4}
    base_bytes = json.dumps(base).encode("utf-8")
    (model_path / "config.json").write_bytes(base_bytes)
    (model_path / "model.safetensors").write_bytes(b"unused by the mock loader")
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    config = {"model": str(model_path), "fine_tune_type": "lora", "num_layers": 1,
              "base_model_config_sha256": hashlib.sha256(base_bytes).hexdigest(),
              "lora_parameters": {"rank": 2, "scale": 2, "dropout": 0.05,
                                  "keys": ["self_attn.q_proj", "self_attn.v_proj"]}}
    header, offset = {}, 0
    for key, width in [("q_proj", 8), ("v_proj", 4)]:
        for leaf, shape in [("lora_a", [8, 2]), ("lora_b", [2, width])]:
            length = shape[0] * shape[1] * 4
            header[f"model.layers.2.self_attn.{key}.{leaf}"] = {
                "dtype": "F32", "shape": shape, "data_offsets": [offset, offset + length],
            }
            offset += length

    def save():
        (adapter_path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
        encoded_header = json.dumps(header).encode("utf-8")
        encoded_header += b" " * (-len(encoded_header) % 8)
        (adapter_path / "adapters.safetensors").write_bytes(
            struct.pack("<Q", len(encoded_header)) + encoded_header + bytes(offset)
        )

    save()
    return SimpleNamespace(model=model_path, adapter=adapter_path, config=config, header=header, save=save)


def test_optional_adapter_requires_no_files_when_unset(tmp_path):
    assert validate_adapter_path(None, tmp_path / "missing-base") is None


def test_adapter_accepts_complete_matching_local_checkpoint(adapter_fixture):
    fixture = adapter_fixture
    assert validate_adapter_path(fixture.adapter, fixture.model) == fixture.adapter.resolve()


@pytest.mark.parametrize("bad_path", ["", " "])
def test_blank_adapter_does_not_silently_disable_it(tmp_path, bad_path):
    with pytest.raises(ValueError, match="must name"):
        validate_adapter_path(bad_path, tmp_path)


def test_selected_missing_adapter_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="incomplete"):
        validate_adapter_path(tmp_path / "missing", tmp_path)


@pytest.mark.parametrize("mutation,match", [
    (lambda f: f.config.update(model="another-org/another-model"), "different base model"),
    (lambda f: f.config.pop("model"), "identify its base"),
    (lambda f: f.config.update(base_model_config_sha256="wrong"), "configuration does not match"),
    (lambda f: f.config.update(num_layers=4), "layer count"),
    (lambda f: f.config["lora_parameters"].update(keys=["mlp.up_proj"]), "target q_proj"),
    (lambda f: f.header.pop(next(iter(f.header))), "missing or unexpected"),
    (lambda f: f.header[next(iter(f.header))].update(shape=[16, 2]), "shape is incompatible"),
    (lambda f: f.header[next(iter(f.header))].update(data_offsets=[0, 100000]), "incomplete or invalid"),
])
def test_adapter_rejects_mismatch_or_partial_weights(adapter_fixture, mutation, match):
    fixture = adapter_fixture
    mutation(fixture)
    fixture.save()
    with pytest.raises(ValueError, match=match):
        validate_adapter_path(fixture.adapter, fixture.model)


def test_adapter_with_prompt_digest_requires_the_matching_reviewed_prompt(adapter_fixture, tmp_path):
    fixture = adapter_fixture
    prompt = tmp_path / "reviewed-prompt.txt"
    prompt.write_text("The revised, reviewed facts.\n", encoding="utf-8")
    fixture.config["system_prompt_sha256"] = hashlib.sha256(prompt.read_bytes()).hexdigest()
    fixture.save()
    assert validate_adapter_path(fixture.adapter, fixture.model, system_prompt_path=prompt) == fixture.adapter
    with pytest.raises(ValueError, match="matching reviewed system prompt"):
        validate_adapter_path(fixture.adapter, fixture.model)
    prompt.write_text("Outdated facts.", encoding="utf-8")
    with pytest.raises(ValueError, match="matching reviewed system prompt"):
        validate_adapter_path(fixture.adapter, fixture.model, system_prompt_path=prompt)


def test_adapter_accepts_dec6_compatible_persona_v2_prompt_and_rejects_tampering(adapter_fixture, tmp_path):
    import shutil
    from persona_rag import COMPATIBLE_PERSONA_V2_PROMPT_SHA256, DEFAULT_PERSONA_V2_BUNDLE

    fixture = adapter_fixture
    fixture.config["system_prompt_sha256"] = COMPATIBLE_PERSONA_V2_PROMPT_SHA256[0]
    fixture.save()
    assert validate_adapter_path(fixture.adapter, fixture.model) == fixture.adapter

    copied_bundle = tmp_path / "tampered-persona-v2"
    shutil.copytree(DEFAULT_PERSONA_V2_BUNDLE, copied_bundle)
    (copied_bundle / "system.en.txt").write_text("Tampered unreviewed prompt.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="matching reviewed system prompt"):
        validate_adapter_path(
            fixture.adapter,
            fixture.model,
            system_prompt_path=copied_bundle / "system.en.txt",
        )

    fixture.config["system_prompt_sha256"] = "f" * 64
    fixture.save()
    with pytest.raises(ValueError, match="matching reviewed system prompt"):
        validate_adapter_path(fixture.adapter, fixture.model)


@pytest.mark.parametrize("enabled", [False, True])
def test_runtime_loads_only_explicit_adapter_and_keeps_defaults(adapter_fixture, monkeypatch, enabled):
    import qwen_runtime

    calls = []
    mx = ModuleType("mlx.core")
    mx.metal = SimpleNamespace(is_available=lambda: True)
    mx.set_cache_limit = lambda value: None
    mx.set_wired_limit = lambda value: None
    mx.device_info = lambda: {"max_recommended_working_set_size": 4 * 1024**3}
    mlx = ModuleType("mlx")
    mlx.core = mx
    mlx_lm = ModuleType("mlx_lm")
    def load(path, **kwargs):
        calls.append((path, kwargs))
        return object(), SimpleNamespace(eos_token_ids=set())
    mlx_lm.load = load
    mlx_lm.stream_generate = lambda *args, **kwargs: iter(())
    sampling = ModuleType("mlx_lm.sample_utils")
    sampling.make_sampler = lambda **kwargs: kwargs
    for name, module in [("mlx", mlx), ("mlx.core", mx), ("mlx_lm", mlx_lm),
                         ("mlx_lm.sample_utils", sampling)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(qwen_runtime, "load_system_prompt", lambda path=None: "The existing serving persona")
    fixture = adapter_fixture
    runtime = QwenRuntime(model_path=fixture.model, adapter_path=fixture.adapter if enabled else None)
    expected = {"tokenizer_config": {"trust_remote_code": False}}
    if enabled:
        expected["adapter_path"] = str(fixture.adapter)
    assert calls == [(str(fixture.model), expected)]
    assert runtime.system_prompt == "The existing serving persona"
    assert runtime.context_length == 4096
    assert runtime.info["defaults"] == {"temperature": 0.7, "top_k": 20, "max_new_tokens": 256, "do_sample": True}


def test_runtime_passes_explicit_prompt_to_pairing_check_before_loading_mlx(adapter_fixture, tmp_path, monkeypatch):
    import qwen_runtime

    prompt = tmp_path / "candidate.txt"
    prompt.write_text("Candidate persona.", encoding="utf-8")
    calls = []
    def stop_before_mlx(adapter_path, model_path, *, system_prompt_path):
        calls.append((adapter_path, model_path, system_prompt_path))
        raise RuntimeError("Reached adapter pairing validation")
    monkeypatch.setattr(qwen_runtime, "validate_adapter_path", stop_before_mlx)
    with pytest.raises(RuntimeError, match="pairing validation"):
        QwenRuntime(model_path=adapter_fixture.model, adapter_path=adapter_fixture.adapter,
                    system_prompt_path=prompt)
    assert calls == [(adapter_fixture.adapter, adapter_fixture.model, prompt)]


def test_runtime_rejects_mismatched_prompt_before_importing_mlx(adapter_fixture, tmp_path):
    fixture = adapter_fixture
    prompt = tmp_path / "candidate.txt"
    prompt.write_text("The wrong persona.", encoding="utf-8")
    fixture.config["system_prompt_sha256"] = "0" * 64
    fixture.save()
    with pytest.raises(ValueError, match="matching reviewed system prompt"):
        QwenRuntime(model_path=fixture.model, adapter_path=fixture.adapter, system_prompt_path=prompt)


@pytest.mark.parametrize("configured", [None, "/local/reviewed-adapter"])
def test_runtime_factory_forwards_server_side_adapter_setting(monkeypatch, configured):
    import qwen_runtime

    calls = []
    monkeypatch.setattr(qwen_runtime, "QwenRuntime", lambda **kwargs: calls.append(kwargs))
    monkeypatch.delenv("QWEN_ADAPTER_PATH", raising=False)
    monkeypatch.delenv("QWEN_SYSTEM_PROMPT_PATH", raising=False)
    monkeypatch.delenv("QWEN_CONTEXT_LENGTH", raising=False)
    if configured is not None:
        monkeypatch.setenv("QWEN_ADAPTER_PATH", configured)
    qwen_runtime.load_qwen_runtime()
    assert calls[0]["adapter_path"] == configured
    assert calls[0]["context_length"] == 4096
    assert calls[0]["system_prompt_path"] is None


def test_runtime_factory_uses_server_side_prompt_override(monkeypatch):
    import qwen_runtime

    calls = []
    monkeypatch.setattr(qwen_runtime, "QwenRuntime", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setenv("QWEN_SYSTEM_PROMPT_PATH", "/local/reviewed-persona.txt")
    qwen_runtime.load_qwen_runtime()
    assert calls[0]["system_prompt_path"] == "/local/reviewed-persona.txt"


@pytest.mark.parametrize("mode", [None, "off"])
def test_factory_defaults_to_persona_v2_with_explicit_off_mode(monkeypatch, mode):
    import qwen_runtime

    calls = []
    monkeypatch.setattr(qwen_runtime, "QwenRuntime", lambda **kwargs: calls.append(kwargs))
    monkeypatch.delenv("EASTON_FACT_MODE", raising=False)
    monkeypatch.delenv("EASTON_FACTS_PATH", raising=False)
    if mode is not None:
        monkeypatch.setenv("EASTON_FACT_MODE", mode)
    qwen_runtime.load_qwen_runtime()
    assert calls[0]["fact_mode"] == (mode or "persona_rag")
    assert calls[0]["facts_path"] == qwen_runtime.DEFAULT_PERSONA_V2_PATH


def _synthetic_release_manifest(weights_bytes: bytes = b"abcdefghij"):
    from scripts.download_weights import REQUIRED_FILES

    part1, part2 = weights_bytes[:5], weights_bytes[5:]
    files = []
    file_payloads = {}
    for name in sorted(REQUIRED_FILES):
        data = b"{}\n" if name.endswith(".json") else b"License text\n"
        file_payloads[name] = data
        files.append({"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {
        "format_version": 1,
        "weights": {
            "name": "model.safetensors",
            "size": len(weights_bytes),
            "sha256": hashlib.sha256(weights_bytes).hexdigest(),
            "parts": [
                {"name": "model.safetensors.part01", "size": len(part1), "sha256": hashlib.sha256(part1).hexdigest()},
                {"name": "model.safetensors.part02", "size": len(part2), "sha256": hashlib.sha256(part2).hexdigest()},
            ],
        },
        "files": files,
    }
    file_payloads["model.safetensors.part01"] = part1
    file_payloads["model.safetensors.part02"] = part2
    return manifest, file_payloads


@pytest.mark.parametrize("bad_name", ["../outside", "/tmp/outside", "sub/file", "..", "evil.py"])
def test_weight_downloader_rejects_path_traversal_and_unlisted_files(bad_name):
    from scripts.download_weights import validate_manifest

    manifest, _ = _synthetic_release_manifest()
    manifest["files"][0]["name"] = bad_name
    with pytest.raises(ValueError):
        validate_manifest(manifest)


def test_weight_downloader_enforces_https_symlinks_and_checksums(tmp_path):
    import io
    from scripts.download_weights import download_release, open_asset

    for bad_url in ["http://example.com/a", "file:///etc/passwd", ""]:
        with pytest.raises(ValueError, match="HTTPS"):
            open_asset(bad_url)

    manifest, payloads = _synthetic_release_manifest(b"0123456789")
    target = tmp_path / "installed"
    target.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep intact", encoding="utf-8")
    (target / "model.safetensors").symlink_to(outside)

    def opener(url):
        return io.BytesIO(payloads[url.rsplit("/", 1)[-1]])

    with pytest.raises(ValueError, match="symbolic link"):
        download_release(target, manifest, opener=opener, reserve_bytes=0)
    assert outside.read_text(encoding="utf-8") == "keep intact"

    (target / "model.safetensors").unlink()
    download_release(target, manifest, opener=opener, reserve_bytes=0)
    assert (target / "model.safetensors").read_bytes() == b"0123456789"

    corrupted_payloads = dict(payloads, **{"model.safetensors.part01": b"XXXXX"})
    clean_target = tmp_path / "corrupt_install"
    with pytest.raises(ValueError, match="Checksum"):
        download_release(
            clean_target,
            manifest,
            opener=lambda url: io.BytesIO(corrupted_payloads[url.rsplit("/", 1)[-1]]),
            reserve_bytes=0,
        )
    assert not (clean_target / "model.safetensors").exists()

