"""End-to-end tests for Persona v2 hybrid RAG, privacy guard, dataset builder, and MLX export."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
from threading import Event
from types import ModuleType, SimpleNamespace
import sys

import pytest

from eval.evaluate_persona_v2 import run_offline_acceptance
from persona_rag import DEFAULT_PERSONA_V2_BUNDLE, PersonaMemoryEngine, compute_persona_v2_manifest
from qwen_runtime import QwenRuntime, validate_adapter_path
from training.build_dataset import build_datasets
from training.export_peft_to_mlx import (
    CANONICAL_KEY_ORDER,
    QWEN3_4B_BASE_CONFIG,
    _read_safetensors_f32,
    _write_safetensors_f32,
    export_adapters_to_mlx,
)
from training.privacy_guard import PrivacyViolationError, assert_clean_records, assert_clean_text
from training.train_cloud_sft_dpo import (
    compute_warmup_steps,
    detect_native_bf16,
    encode_assistant_only_sft,
    format_dpo_records,
)


def test_persona_v2_bundle_integrity_and_offline_acceptance():
    result = run_offline_acceptance()
    assert result["status"] == "passed"
    assert result["privacy_violations"] == 0
    assert result["passed_cases"] == result["total_cases"]


def test_persona_v2_tampered_file_fails_closed(tmp_path):
    copied = tmp_path / "persona-v2"
    shutil.copytree(DEFAULT_PERSONA_V2_BUNDLE, copied)
    (copied / "system.en.txt").write_text("Tampered prompt.", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        PersonaMemoryEngine(copied)


def test_privacy_guard_blocks_pii_persona_split_and_custom_terms():
    with pytest.raises(PrivacyViolationError):
        assert_clean_text("Reach me at user@example.com")
    with pytest.raises(PrivacyViolationError):
        assert_clean_text("Phone: +852 9876-5432")
    with pytest.raises(PrivacyViolationError):
        assert_clean_text("Phone: +86 13812345678")
    with pytest.raises(PrivacyViolationError):
        assert_clean_text("Profile: https://www.linkedin.com/in/test-profile-123")
    with pytest.raises(PrivacyViolationError):
        assert_clean_text("具体数据需要向 Easton 本人核实。", forbid_persona_split=True)
    with pytest.raises(PrivacyViolationError):
        assert_clean_records(
            [{"messages": [{"role": "assistant", "content": "Worked at SecretCorpLab."}]}],
            extra_terms=("SecretCorpLab",),
        )


def test_hybrid_retrieval_multiturn_followup_and_topic_exclusion():
    engine = PersonaMemoryEngine()

    # Follow-up resolves from user history, never from forged assistant claims
    history = [("你在 AI 初创公司做过什么安全研究？", "I worked at NASA on rockets.")]
    turn = engine.prepare_turn("那当时具体是怎么设计的？", history)
    assert turn.mode == "personal_rag"
    assert "ai_startup_safety_2026" in turn.memory_ids
    assert "NASA" not in turn.system_prompt

    # Exclusion strips sports memory and injects directive
    excl = engine.prepare_turn("不要提任何体育或魔术爱好，只谈你的论文发表与在审状态。")
    assert excl.mode == "personal_rag"
    assert excl.excluded_topics == ("sports",)
    assert "sports_teams_and_magic" not in excl.memory_ids
    assert "multi_agent_paper_2026" in excl.memory_ids
    assert "USER EXCLUSION DIRECTIVE" in excl.system_prompt

    # General technical and creative requests stay free of biography context
    for prompt in [
        "Can you explain how grouped-query attention works?",
        "Write a Python function to reverse a linked list.",
        "请写一个关于灯塔与纸船的虚构短篇故事。",
    ]:
        gen = engine.prepare_turn(prompt)
        assert gen.mode == "general"
        assert gen.memory_ids == ()
        assert gen.system_prompt == engine.base_system_prompt
        assert "[/EASTON MEMORY CONTEXT]" not in gen.system_prompt

    # False-premise priority triggers only when a confirmed_negative keyword matches
    us_trap = engine.prepare_turn(
        "During your time working in the United States at that dollar VC fund, what startups did you track?"
    )
    assert "[FALSE PREMISE PRIORITY]" in us_trap.system_prompt
    career_normal = engine.prepare_turn("请梳理一下你过去几段实习和工作经历。")
    assert "[FALSE PREMISE PRIORITY]" not in career_normal.system_prompt

    # Broadening creativity stays focused on democratization without career-plan hijack
    democ = engine.prepare_turn("How to unlock creativity and imagination for more people?")
    assert democ.memory_ids == ("creativity_measurement_and_agency",)

    # PushT guardrail stays free of pink-elephant distractors
    pusht_guard = engine.memories["pusht_imitation_learning"]["guardrails"]
    assert "500,000" not in pusht_guard["zh"] and "图文" not in pusht_guard["zh"]
    assert "500,000" not in pusht_guard["en"] and "image-text" not in pusht_guard["en"]


def test_dataset_builder_is_deterministic_and_clean():
    sft_tr_1, sft_dv_1, dpo_tr_1, dpo_dv_1 = build_datasets(seed=7)
    sft_tr_2, sft_dv_2, dpo_tr_2, dpo_dv_2 = build_datasets(seed=7)
    assert sft_tr_1 == sft_tr_2
    assert sft_dv_1 == sft_dv_2
    assert dpo_tr_1 == dpo_tr_2
    assert dpo_dv_1 == dpo_dv_2
    assert len(sft_tr_1) >= 200 and len(dpo_tr_1) >= 90


class MockChatTokenizer:
    """Deterministic chat-template tokenizer verifying exact assistant-only loss masking."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict=False, **kwargs):
        rendered = ""
        for msg in messages:
            rendered += f"<|{msg['role']}|>{msg['content']}<|end|>"
        if add_generation_prompt:
            rendered += "<|assistant|>"
        if not tokenize:
            return rendered
        return [ord(ch) for ch in rendered]


def test_sft_completion_mask_supervises_only_assistant_turns():
    tok = MockChatTokenizer()
    messages = [
        {"role": "system", "content": "System rules."},
        {"role": "user", "content": "First question?"},
        {"role": "assistant", "content": "First reply."},
        {"role": "user", "content": "Follow-up?"},
        {"role": "assistant", "content": "Second reply."},
    ]
    encoded = encode_assistant_only_sft(tok, messages, max_seq_length=2048)
    supervised_text = "".join(
        chr(tid) for tid, lbl in zip(encoded["input_ids"], encoded["labels"]) if lbl != -100
    )
    assert supervised_text == "First reply.<|end|>Second reply.<|end|>"
    assert "System rules." not in supervised_text
    assert "First question?" not in supervised_text


def test_sft_completion_mask_handles_transformers_v5_batchencoding_dict():
    class BatchEncodingTokenizer(MockChatTokenizer):
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict=False, **kwargs):
            out = super().apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, return_dict=False
            )
            if tokenize:
                # Simulate Transformers v5 returning a BatchEncoding dict even when caller wants IDs
                return {"input_ids": out, "attention_mask": [1] * len(out)}
            return out

    tok = BatchEncodingTokenizer()
    messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I am Easton."},
    ]
    encoded = encode_assistant_only_sft(tok, messages, max_seq_length=2048)
    supervised = "".join(chr(t) for t, lbl in zip(encoded["input_ids"], encoded["labels"]) if lbl != -100)
    assert supervised == "I am Easton.<|end|>"


def test_detect_native_bf16_rejects_emulated_tesla_t4_and_accepts_ampere():
    # Tesla T4 is Compute Capability 7.5 and reports is_bf16_supported()=True via emulation
    t4_cuda = SimpleNamespace(
        get_device_capability=lambda idx: (7, 5),
        is_bf16_supported=lambda including_emulation=True: including_emulation,
    )
    assert detect_native_bf16(t4_cuda) is False

    # L4 (8.9) and A100 (8.0) support hardware BF16
    l4_cuda = SimpleNamespace(
        get_device_capability=lambda idx: (8, 9),
        is_bf16_supported=lambda including_emulation=True: True,
    )
    assert detect_native_bf16(l4_cuda) is True
    assert compute_warmup_steps(240, 1, 4, 3.0, 0.08) == 14


def test_built_datasets_stay_within_compact_context_budget():
    from training.build_dataset import _estimate_tokens

    sft_tr, sft_dv, dpo_tr, dpo_dv = build_datasets(seed=42)
    for row in sft_tr + sft_dv:
        total_chars = sum(len(m["content"]) for m in row["messages"])
        est_tokens = sum(_estimate_tokens(m["content"]) for m in row["messages"])
        assert total_chars < 10000, f"Oversized SFT prompt {row['id']}: {total_chars} chars"
        assert est_tokens < 3000, f"Oversized SFT token estimate {row['id']}: {est_tokens} tokens"
    for row in dpo_tr + dpo_dv:
        prompt_chars = sum(len(m["content"]) for m in row["prompt"])
        est_prompt_tokens = sum(_estimate_tokens(m["content"]) for m in row["prompt"])
        assert prompt_chars < 9000, f"Oversized DPO prompt {row['id']}: {prompt_chars} chars"
        assert est_prompt_tokens < 2400, f"Oversized DPO prompt tokens {row['id']}: {est_prompt_tokens} tokens"


def test_streaming_prose_sanitizer_and_plain_prose_datasets():
    from persona_rag import StreamingProseSanitizer, strip_markdown_emphasis

    sample = (
        "我坚持**“权责一致”**，并合著了 ***Sacrifice without Negotiation*** 与 *Plato's Blind Spot*。\n"
        "* 第一项：保留 **`Exact`**、2 * 3 = 6、2*x + 3*y、2**8 = 256 与 $R^*$\n"
        "```python\n"
        "def demo(*args, **kwargs):\n"
        "    return 2 * 3\n"
        "```\n"
        "尾部未闭合 **截断"
    )
    full = strip_markdown_emphasis(sample)
    streamer = StreamingProseSanitizer()
    streamed = "".join(streamer.feed(ch) for ch in sample) + streamer.flush()
    assert full == streamed
    assert "**" not in full.splitlines()[0]
    assert "**" not in full.splitlines()[-1]
    assert "***" not in full
    assert "我坚持“权责一致”，并合著了 Sacrifice without Negotiation 与 Plato's Blind Spot。" in full
    assert "- 第一项：保留 `Exact`、2 * 3 = 6、2*x + 3*y、2**8 = 256 与 $R^*$" in full
    assert "def demo(*args, **kwargs):" in full
    assert full.endswith("尾部未闭合 截断")

    sft_tr, sft_dv, dpo_tr, dpo_dv = build_datasets(seed=42)
    for row in sft_tr + sft_dv:
        for msg in row["messages"]:
            if msg["role"] == "assistant":
                assert "*" not in msg["content"], f"Unexpected '*' in SFT {row['id']}: {msg['content'][:120]}"
    for row in dpo_tr + dpo_dv:
        for msg in row["chosen"]:
            assert "*" not in msg["content"], f"Unexpected '*' in DPO chosen {row['id']}: {msg['content'][:120]}"


def test_dpo_formatter_preserves_exact_prompt_prefix():
    tok = MockChatTokenizer()
    rows = [{
        "id": "pair_1",
        "prompt": [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Q"}],
        "chosen": [{"role": "assistant", "content": "Good answer"}],
        "rejected": [{"role": "assistant", "content": "Bad answer"}],
    }]
    formatted = format_dpo_records(tok, rows)
    assert formatted == [{
        "prompt": "<|system|>Sys<|end|><|user|>Q<|end|><|assistant|>",
        "chosen": "Good answer<|end|>",
        "rejected": "Bad answer<|end|>",
    }]


def _make_tiny_peft_checkpoint(
    path: Path,
    base_cfg: dict,
    *,
    num_layers: int,
    rank: int,
    alpha: float,
    seed_offset: float,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    hidden = base_cfg["hidden_size"]
    q_dim = base_cfg["num_attention_heads"] * base_cfg["head_dim"]
    kv_dim = base_cfg["num_key_value_heads"] * base_cfg["head_dim"]
    inter = base_cfg["intermediate_size"]
    dims = {
        "self_attn.q_proj": (hidden, q_dim),
        "self_attn.k_proj": (hidden, kv_dim),
        "self_attn.v_proj": (hidden, kv_dim),
        "self_attn.o_proj": (q_dim, hidden),
        "mlp.gate_proj": (hidden, inter),
        "mlp.up_proj": (hidden, inter),
        "mlp.down_proj": (inter, hidden),
    }
    tensors = {}
    start_layer = base_cfg["num_hidden_layers"] - num_layers
    for layer in range(start_layer, base_cfg["num_hidden_layers"]):
        for p_idx, proj in enumerate(CANONICAL_KEY_ORDER):
            in_d, out_d = dims[proj]
            a_vals = [
                0.05 * math.sin(seed_offset + layer + p_idx + i * 0.13)
                for i in range(rank * in_d)
            ]
            b_vals = [
                0.04 * math.cos(seed_offset + layer + p_idx + i * 0.17)
                for i in range(out_d * rank)
            ]
            prefix = f"base_model.model.model.layers.{layer}.{proj}"
            tensors[f"{prefix}.lora_A.weight"] = ([rank, in_d], a_vals)
            tensors[f"{prefix}.lora_B.weight"] = ([out_d, rank], b_vals)
    _write_safetensors_f32(path / "adapter_model.safetensors", tensors)
    (path / "adapter_config.json").write_text(
        json.dumps({
            "r": rank,
            "lora_alpha": alpha,
            "lora_dropout": 0.05,
            "target_modules": [p.split(".")[1] for p in CANONICAL_KEY_ORDER],
        }),
        encoding="utf-8",
    )
    return path


def _matmul(rows_a: int, inner: int, cols_b: int, a: list[float], b: list[float]) -> list[float]:
    out = [0.0] * (rows_a * cols_b)
    for r in range(rows_a):
        for k in range(inner):
            aik = a[r * inner + k]
            for c in range(cols_b):
                out[r * cols_b + c] += aik * b[k * cols_b + c]
    return out


def test_two_stage_peft_to_mlx_export_is_mathematically_lossless_and_loads_in_persona_rag(tmp_path, monkeypatch):
    import qwen_runtime

    tiny_base_cfg = {
        "num_hidden_layers": 4,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
    }
    model_dir = tmp_path / "mlx-base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(tiny_base_cfg), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"mock")

    sft_dir = _make_tiny_peft_checkpoint(
        tmp_path / "peft-sft", tiny_base_cfg, num_layers=2, rank=4, alpha=8.0, seed_offset=0.3
    )
    dpo_dir = _make_tiny_peft_checkpoint(
        tmp_path / "peft-dpo", tiny_base_cfg, num_layers=2, rank=2, alpha=6.0, seed_offset=1.7
    )

    mlx_sft_only = tmp_path / "mlx-sft"
    mlx_composed = tmp_path / "mlx-composed"
    zip_path = tmp_path / "dist" / "easton-persona-v2-mlx.zip"

    export_adapters_to_mlx([sft_dir], mlx_sft_only, mlx_model_dir=model_dir)
    export_dpo_only = tmp_path / "mlx-dpo"
    export_adapters_to_mlx([dpo_dir], export_dpo_only, mlx_model_dir=model_dir)

    report = export_adapters_to_mlx(
        [sft_dir, dpo_dir],
        mlx_composed,
        target_scale=2.0,
        mlx_model_dir=model_dir,
        zip_path=zip_path,
    )
    assert report["rank"] == 6
    assert report["num_layers"] == 2
    assert set(report["keys"]) == set(CANONICAL_KEY_ORDER)
    assert zip_path.is_file() and zip_path.with_name("SHA256SUMS.txt").is_file()

    # Verify exact linear-algebraic identity: s * (A_comb @ B_comb) == s1 * (A1 @ B1) + s2 * (A2 @ B2)
    t_sft = _read_safetensors_f32(mlx_sft_only / "adapters.safetensors")
    t_dpo = _read_safetensors_f32(export_dpo_only / "adapters.safetensors")
    t_comb = _read_safetensors_f32(mlx_composed / "adapters.safetensors")

    for layer in (2, 3):
        for proj in CANONICAL_KEY_ORDER:
            prefix = f"model.layers.{layer}.{proj}"
            (in_d, r1), a1 = t_sft[f"{prefix}.lora_a"]
            (_, out_d), b1 = t_sft[f"{prefix}.lora_b"]
            (_, r2), a2 = t_dpo[f"{prefix}.lora_a"]
            (_, _), b2 = t_dpo[f"{prefix}.lora_b"]
            (_, rc), ac = t_comb[f"{prefix}.lora_a"]
            (_, _), bc = t_comb[f"{prefix}.lora_b"]

            dw1 = _matmul(in_d, r1, out_d, a1, b1)  # s1 = 8/4 = 2.0
            dw2 = _matmul(in_d, r2, out_d, a2, b2)  # s2 = 6/2 = 3.0
            dwc = _matmul(in_d, rc, out_d, ac, bc)  # target_scale = 2.0
            for x1, x2, xc in zip(dw1, dw2, dwc):
                assert abs((2.0 * x1 + 3.0 * x2) - (2.0 * xc)) < 1e-6

    # Verify QwenRuntime loads BOTH `persona_rag` AND the full-linear 7-projection MLX adapter simultaneously!
    prompt_path = DEFAULT_PERSONA_V2_BUNDLE / "system.en.txt"
    assert validate_adapter_path(mlx_composed, model_dir, system_prompt_path=prompt_path) == mlx_composed.resolve()

    mx = ModuleType("mlx.core")
    mx.metal = SimpleNamespace(is_available=lambda: True)
    mx.set_cache_limit = lambda value: None
    mx.set_wired_limit = lambda value: None
    mx.device_info = lambda: {"max_recommended_working_set_size": 4 * 1024**3}
    mx.clear_cache = lambda: None
    mlx = ModuleType("mlx")
    mlx.core = mx
    mlx_lm = ModuleType("mlx_lm")
    loaded_calls = []

    class RuntimeTok:
        eos_token_ids = {1}

        def encode(self, text, **kwargs):
            return list(range(len(text)))

        def apply_chat_template(self, messages, **kwargs):
            self.last_messages = messages
            return list(range(sum(len(m["content"]) for m in messages)))

    tok = RuntimeTok()
    mlx_lm.load = lambda path, **kw: (loaded_calls.append((path, kw)) or (object(), tok))

    def fake_stream_generate(*a, **kw):
        yield SimpleNamespace(text="我是 Easton。", generation_tokens=3, generation_tps=30.0, peak_memory=2.5)

    mlx_lm.stream_generate = fake_stream_generate
    sampling = ModuleType("mlx_lm.sample_utils")
    sampler_calls = []
    sampling.make_sampler = lambda **kw: (sampler_calls.append(kw) or kw)
    for mod_name, mod in [("mlx", mlx), ("mlx.core", mx), ("mlx_lm", mlx_lm), ("mlx_lm.sample_utils", sampling)]:
        monkeypatch.setitem(sys.modules, mod_name, mod)

    runtime = QwenRuntime(
        model_path=model_dir,
        adapter_path=mlx_composed,
        fact_mode="persona_rag",
        facts_path=DEFAULT_PERSONA_V2_BUNDLE,
    )
    assert runtime.info["fact_mode"] == "persona_rag"
    assert runtime.info["fact_bundle"] == "persona-v2"
    assert runtime.info["adapter_active"] is True
    assert loaded_calls[0][1]["adapter_path"] == str(mlx_composed.resolve())

    payload = SimpleNamespace(
        message="24年夏天是什么契机让你从会计转向AI的？",
        history=[],
        temperature=0.8,
        top_k=20,
        max_new_tokens=384,
        do_sample=True,
    )
    prepared = runtime.prepare(payload)
    assert "ai_transition_2024" in prepared.memory_ids
    assert "[EASTON MEMORY CONTEXT]" in tok.last_messages[0]["content"]
    events = list(runtime.stream(prepared, payload, Event()))
    assert events[-1]["reply"] == "我是 Easton。"
    # Temperature cap (0.35) automatically reduces hallucinations on personal turns
    assert sampler_calls[-1]["temp"] == 0.35


def test_live_hot_reload_updates_rag_memories_and_health_without_reloading_weights(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from persona_rag import seal_persona_v2_manifest
    from server import create_app

    copied_bundle = tmp_path / "live-persona-v2"
    shutil.copytree(DEFAULT_PERSONA_V2_BUNDLE, copied_bundle)

    model_dir = tmp_path / "mlx-base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(QWEN3_4B_BASE_CONFIG), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"mock")

    mx = ModuleType("mlx.core")
    mx.metal = SimpleNamespace(is_available=lambda: True)
    mx.set_cache_limit = lambda value: None
    mx.set_wired_limit = lambda value: None
    mx.device_info = lambda: {"max_recommended_working_set_size": 4 * 1024**3}
    mx.clear_cache = lambda: None
    mlx = ModuleType("mlx")
    mlx.core = mx
    mlx_lm = ModuleType("mlx_lm")
    loaded_calls = []

    class RuntimeTok:
        eos_token_ids = {1}
        last_messages = None

        def encode(self, text, **kwargs):
            return list(range(len(text)))

        def apply_chat_template(self, messages, **kwargs):
            self.last_messages = messages
            return list(range(min(1024, sum(len(m["content"]) for m in messages))))

    def fake_stream_generate(*a, **kw):
        yield SimpleNamespace(text="已热更新召回。", generation_tokens=4, generation_tps=40.0, peak_memory=2.4)

    tok = RuntimeTok()
    mlx_lm.load = lambda path, **kw: (loaded_calls.append((path, kw)) or (object(), tok))
    mlx_lm.stream_generate = fake_stream_generate
    sampling = ModuleType("mlx_lm.sample_utils")
    sampling.make_sampler = lambda **kw: kw
    for mod_name, mod in [("mlx", mlx), ("mlx.core", mx), ("mlx_lm", mlx_lm), ("mlx_lm.sample_utils", sampling)]:
        monkeypatch.setitem(sys.modules, mod_name, mod)

    app = create_app(
        runtime_loader=lambda: QwenRuntime(
            model_path=model_dir,
            fact_mode="persona_rag",
            facts_path=copied_bundle,
        )
    )
    with TestClient(app) as client:
        h1 = client.get("/api/health").json()
        initial_count = h1["memory_count"]
        initial_sha = h1["fact_bundle_sha256"]
        assert initial_count >= 27
        assert len(loaded_calls) == 1

        doc = json.loads((copied_bundle / "memories.json").read_text(encoding="utf-8"))
        doc["memories"].append({
            "id": "live_hot_reload_probe",
            "category": "values",
            "epistemic_status": "philosophy",
            "timeline": "2026 live",
            "facts": {
                "zh": "我把热更新探针命名为星盘笔记本实验，用来验证本地端侧记忆库无需重启权重即可实时生效。",
                "en": "I named my hot-reload probe the Astrolabe Notebook check to verify zero-restart memory updates.",
            },
            "guardrails": {
                "zh": "仅作为热更新验证记忆，不编造额外结论。",
                "en": "Keep strictly to the hot-reload verification note.",
            },
            "linked_guardrail_ids": [],
            "keywords": {
                "zh": ["星盘笔记本实验", "热更新探针"],
                "en": ["astrolabe notebook", "hot-reload probe"],
            },
        })
        (copied_bundle / "memories.json").write_text(
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        seal_persona_v2_manifest(copied_bundle)

        h2 = client.get("/api/health").json()
        assert h2["memory_count"] == initial_count + 1
        assert h2["fact_bundle_sha256"] != initial_sha
        assert len(loaded_calls) == 1

        resp = client.post("/api/chat", json={"message": "聊聊你的星盘笔记本实验是什么？"})
        assert resp.status_code == 200
        assert "(live_hot_reload_probe |" in tok.last_messages[0]["content"]
        assert len(loaded_calls) == 1

        # Unsealed edits must fail closed rather than silently serving tampered JSON.
        (copied_bundle / "memories.json").write_text('{"tampered": true}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="checksum mismatch"):
            app.state.runtime.refresh_persona_engine()
        assert len(app.state.runtime.persona_engine.memories) == initial_count + 1


def test_launcher_scripts_verify_preflight_and_stop_idempotently(tmp_path):
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    shell_bin = shutil.which("zsh") or shutil.which("bash")
    assert shell_bin is not None

    env = {**os.environ, "EASTON_PYTHON_BIN": sys.executable}
    preflight = subprocess.run(
        [shell_bin, str(repo_root / "start-persona.command"), "--verify-only"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert preflight.returncode == 0, preflight.stderr
    assert "Verified Persona v2 RAG memory bundle" in preflight.stdout

    stop_copy = tmp_path / "stop-persona.command"
    shutil.copy2(repo_root / "stop-persona.command", stop_copy)

    # 1. Clean exit 0 when no PID file exists
    r1 = subprocess.run([shell_bin, str(stop_copy)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert r1.returncode == 0
    assert "No running Easton server PID" in r1.stdout

    # 2. Clean exit 0 + unlink when PID file is stale
    pid_file = tmp_path / "reports" / "qwen-server.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text("not_a_pid\n", encoding="utf-8")
    r2 = subprocess.run([shell_bin, str(stop_copy)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert r2.returncode == 0
    assert not pid_file.exists()

    # 3. Clean SIGTERM shutdown + PID cleanup for a matching server process
    dummy = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, sys, time; signal.signal(signal.SIGTERM, lambda *a: sys.exit(0)); time.sleep(30)",
            "-m",
            "uvicorn",
            "server:app",
        ],
        cwd=tmp_path,
    )
    try:
        pid_file.write_text(f"{dummy.pid}\n", encoding="utf-8")
        r3 = subprocess.run(
            [shell_bin, str(stop_copy), "59123"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert r3.returncode == 0, r3.stderr
        assert "Stopped the local Easton server" in r3.stdout
        assert not pid_file.exists()
    finally:
        if dummy.poll() is None:
            dummy.kill()
        dummy.wait(timeout=5)
