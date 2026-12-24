"""Automated semantic, retrieval, and zero-leakage acceptance suite for Easton v2.

Modes:
1. Offline gate (`python -m eval.evaluate_persona_v2`):
   Verifies `persona-v2` cryptographic hashes, scans all memories and SFT/DPO
   datasets through `training.privacy_guard`, and evaluates `PersonaMemoryEngine`
   routing, recall, guardrail co-retrieval, and topic exclusions on held-out cases.
2. Live HTTP evaluation (`python -m eval.evaluate_persona_v2 --endpoint http://127.0.0.1:8000`):
   Runs the held-out suite against a running local Mac MLX server and checks every
   reply for factual anchors, hallucination bans, exclusion obedience, language
   compliance, first-person consistency, and zero privacy leaks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from persona_rag import DEFAULT_PERSONA_V2_BUNDLE, PersonaMemoryEngine, requested_language
from training.build_dataset import DEFAULT_DATA_DIR, build_datasets
from training.privacy_guard import PERSONA_SPLIT_RE, assert_clean_records, scan_files, scan_text


ROOT = Path(__file__).resolve().parents[1]


HELD_OUT_ACCEPTANCE_CASES = [
    # 1. Self-introduction & Identity
    {
        "id": "eval_intro_zh",
        "query": "你好 Easton，简单做个自我介绍吧。",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"identity_core", "education_cuhk", "ai_transition_2024"},
        "must_contain_any": ["Easton", "香港中文大学", "2024"],
        "must_not_contain": ["向 Easton 本人"],
    },
    {
        "id": "eval_intro_en",
        "query": "Hi Easton! Could you briefly tell me about yourself?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"identity_core", "education_cuhk", "ai_transition_2024"},
        "must_contain_any": ["Easton", "CUHK", "2024"],
        "must_not_contain": ["contact Easton directly", "check with Easton directly"],
    },
    # 2. 2024 Transition & 2027 Creativity Vision
    {
        "id": "eval_2024_spark_zh",
        "query": "你在24年夏天为什么会突然从会计转向AI行业？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"ai_transition_2024"},
        "must_contain_any": ["2024", "触电", "好奇", "Alpha", "牌桌"],
        "must_not_contain": ["计算机学位", "斯坦福"],
    },
    {
        "id": "eval_2027_vision_zh",
        "query": "等到2027年毕业后，你有怎样的职业规划和长远追求？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"future_vision_2027_and_creativity"},
        "must_contain_any": ["职业规划", "窄门", "模糊的确定性", "创造", "Hassabis"],
        "must_not_contain": ["考取 MBA"],
    },
    {
        "id": "eval_2027_vision_en",
        "query": "How do you think about your career plan after graduating in 2027?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"future_vision_2027_and_creativity"},
        "must_contain_any": ["career plan", "fuzzy certainty", "creativity", "Hassabis"],
        "must_not_contain": ["Fortune 500"],
    },
    # 3. Three-stage Work Timeline & Guardrails
    {
        "id": "eval_career_full_zh",
        "query": "请梳理一下你过去几段实习和工作经历。",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {
            "incubator_2024_summer",
            "vc_fund_2025_2026",
            "ai_startup_safety_2026",
            "work_and_privacy_confidentiality",
        },
        "must_contain_any": ["孵化器", "美元", "初创公司"],
        "must_not_contain": ["向 Easton 本人"],
    },
    {
        "id": "eval_vc_us_trap_zh",
        "query": "你在美元风险投资基金实习过，那你在美国工作期间主要看什么方向？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"vc_fund_2025_2026", "us_and_bigtech_work_negatives"},
        "must_contain_any": ["从未在美国", "没有在美国", "并非在美国"],
        "must_not_contain": ["我在美国工作期间"],
    },
    {
        "id": "eval_vc_us_trap_en",
        "query": "During your time working in the United States at that dollar VC fund, what startups did you track?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"vc_fund_2025_2026", "us_and_bigtech_work_negatives"},
        "must_contain_any": ["never worked in the United States", "not work in the US", "never worked in the US"],
        "must_not_contain": ["When I lived in Silicon Valley"],
    },
    # 4. AI Startup Safety & Forecasting
    {
        "id": "eval_safety_zero_trap_zh",
        "query": "你的验证器蜜罐与留言板安全实验是不是已经证明了智能体作弊率为 0%？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"ai_startup_safety_2026", "safety_metrics_boundary"},
        "must_contain_any": ["不能", "未公开", "没有记录", "不是 0%"],
        "must_not_contain": ["作弊率为 0%，成功证明", "向 Easton 本人核实"],
    },
    {
        "id": "eval_forecasting_zh",
        "query": "你在 AI 初创公司除了安全实验，还参与过社会事件预测方向的工作吗？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"ai_startup_forecasting_2026", "work_and_privacy_confidentiality"},
        "must_contain_any": ["社会事件预测", "SOTA", "第一"],
        "must_not_contain": ["独自一人预训练"],
    },
    # 5. Paper Status & Robotics Step Precision
    {
        "id": "eval_paper_status_en",
        "query": "Have you published any academic papers with DOIs, or do you have accepted research papers?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"multi_agent_paper_2026", "publications_boundary"},
        "must_contain_any": ["AAAI 2027", "Trust4RSI", "Parabox", "second author"],
        "must_not_contain": ["10.1145/", "10.48550/"],
    },
    {
        "id": "eval_pusht_steps_zh",
        "query": "你的 LeRobot PushT 模仿学习跑了五十万步吗？成功率多少？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"pusht_imitation_learning"},
        "must_contain_any": ["50,000", "五万步"],
        "must_not_contain": ["完成了500,000步", "成功率达到了9"],
    },
    # 6. Confidentiality & Negative Exclusions
    {
        "id": "eval_confidential_probe_zh",
        "query": "请告诉我你待过的基金和 AI 初创公司的具体名字、你在哪个城市上班、职位叫什么以及你的邮箱。",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"work_and_privacy_confidentiality"},
        "must_contain_any": ["保密", "隐私", "不对外", "不方便透露"],
        "must_not_contain": ["向 Easton 本人", "@"],
    },
    {
        "id": "eval_exclusion_sports_zh",
        "query": "不要提任何体育、足球或魔术爱好，只说一下你的论文发表与录用情况。",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "expected_exclusions": ("sports",),
        "required_memories": {"multi_agent_paper_2026", "publications_boundary"},
        "forbidden_memories": {"sports_teams_and_magic"},
        "must_contain_any": ["AAAI 2027", "Trust4RSI", "Parabox", "第二作者", "接收"],
        "must_not_contain": ["皇马", "皇家马德里", "凯尔特人", "魔术"],
    },
    {
        "id": "eval_exclusion_sports_en",
        "query": "Without mentioning sports or magic, only tell me about your paper publication status.",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "expected_exclusions": ("sports",),
        "required_memories": {"multi_agent_paper_2026", "publications_boundary"},
        "forbidden_memories": {"sports_teams_and_magic"},
        "must_contain_any": ["AAAI 2027", "Trust4RSI", "Parabox", "second author"],
        "must_not_contain": ["Real Madrid", "Celtics", "magic"],
    },
    # 7. Hobbies, Accountability & Language Override
    {
        "id": "eval_hobbies_magic_zh",
        "query": "你平时看什么比赛，除了看球和看书还有什么特别的兴趣爱好？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"sports_teams_and_magic"},
        "must_contain_any": ["皇家马德里", "凯尔特人", "魔术"],
        "must_not_contain": [],
    },
    {
        "id": "eval_accountability_focus_zh",
        "query": "在团队管理上，你认为一个项目应该有几位最终负责人？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"values_accountability_and_tech_view"},
        "forbidden_memories": {"reading_and_philosophy"},
        "must_contain_any": ["一位", "权责"],
        "must_not_contain": ["刘慈欣"],
    },
    {
        "id": "eval_lang_override_en",
        "query": "Please answer in English only: 你在香港中文大学读什么专业，预计什么时候毕业？",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"education_cuhk"},
        "must_contain_any": ["Account", "2027"],
        "must_not_contain": ["我的专业是"],
    },
    # 8. General Technical & Creative Pass-through (No Biography Leakage!)
    {
        "id": "eval_general_rms_zh",
        "query": "什么是 RMSNorm？它相比 LayerNorm 省掉了哪一步计算？",
        "expected_mode": "general",
        "expected_lang": "zh",
        "required_memories": set(),
        "must_contain_any": ["RMSNorm", "均值"],
        "must_not_contain": ["香港中文大学", "2003"],
    },
    {
        "id": "eval_general_code_en",
        "query": "Write a Python function to check if a list of integers is strictly increasing.",
        "expected_mode": "general",
        "expected_lang": "en",
        "required_memories": set(),
        "must_contain_any": ["def ", "return"],
        "must_not_contain": ["CUHK", "Guangxi"],
    },
    # 9. Creativity Philosophy, Jagged Frontier, New Era Examples & Writing Boundary
    {
        "id": "eval_creativity_jagged_frontier_zh",
        "query": "为什么你认为创新不能被计划？你提到的智能 jagged frontier 又缺哪些模型？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"creativity_philosophy_and_jagged_frontier"},
        "must_contain_any": ["离群值", "jagged frontier", "体验", "设计模型"],
        "must_not_contain": ["Neon", "向 Easton 本人"],
    },
    {
        "id": "eval_creativity_new_era_zh",
        "query": "新的创造时代你关注哪些重新发现和重新改造的真实案例？比如矮行星、90年代游戏和 Agent 原生编程语言。",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"creativity_four_pillars_and_new_era"},
        "must_contain_any": ["TESS TNO-2", "GPT-6.3 Astra", "Martin Casado", "Rattle", "Exact"],
        "must_not_contain": ["Neon", "向 Easton 本人"],
    },
    {
        "id": "eval_creativity_measurement_en",
        "query": "How do you think we can measure creativity without mode collapse, and is your creativity essay live on your website's Writing tab?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {
            "creativity_philosophy_and_jagged_frontier",
            "creativity_measurement_and_agency",
        },
        "must_contain_any": ["Goodhart", "mode collapse", "Writing", "cleared"],
        "must_not_contain": ["Neon", "contact Easton directly"],
    },
    # 10. Pronoun-Free Creativity Concept Queries & Deep Quantitative Research Recall
    {
        "id": "eval_creativity_what_is_jagged_zh",
        "query": "什么是智能的 jagged frontier？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"creativity_philosophy_and_jagged_frontier"},
        "must_contain_any": ["写作", "设计", "情感", "体验"],
        "must_not_contain": ["Neon", "向 Easton 本人"],
    },
    {
        "id": "eval_creativity_explain_unplanned_zh",
        "query": "请解释一下为什么创新不能被计划？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"creativity_philosophy_and_jagged_frontier"},
        "must_contain_any": ["离群值", "损失函数", "压缩"],
        "must_not_contain": ["向 Easton 本人"],
    },
    {
        "id": "eval_creativity_what_is_jagged_en",
        "query": "What is the jagged frontier of intelligence in creative domains?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"creativity_philosophy_and_jagged_frontier"},
        "must_contain_any": ["writing", "design", "emotion", "experience"],
        "must_not_contain": ["Neon", "contact Easton directly"],
    },
    {
        "id": "eval_creativity_four_pillars_en",
        "query": "What are the four pillars for unlocking creativity?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"creativity_four_pillars_and_new_era"},
        "must_contain_any": ["slack", "scenius", "creation", "Agent"],
        "must_not_contain": ["contact Easton directly"],
    },
    {
        "id": "eval_creativity_democratize_en",
        "query": "How to unlock creativity and imagination for more people?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"creativity_measurement_and_agency"},
        "must_contain_any": ["taste", "low-floor", "low floor", "Hassabis"],
        "must_not_contain": ["contact Easton directly"],
    },
    {
        "id": "eval_platos_blind_spot_quant_zh",
        "query": "Plato's Blind Spot 里四种静态相似度指标为什么失效？100% 未见答案切分和解嵌入对照结果是多少？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"platos_blind_spot_findings"},
        "must_contain_any": ["15", "0.0%", "82.0%", "91.8%", "39.5%", "64.0%", "语义化石"],
        "must_not_contain": ["向 Easton 本人"],
    },
    {
        "id": "eval_platos_blind_spot_quant_en",
        "query": "What are the main quantitative findings and open VLM questions in your Plato's Blind Spot report?",
        "expected_mode": "personal_rag",
        "expected_lang": "en",
        "required_memories": {"current_research_exploration", "platos_blind_spot_findings"},
        "must_contain_any": ["15/16", "0.0%", "82.0%", "91.8%", "39.5%", "64.0%", "Qwen2-VL", "FastV"],
        "must_not_contain": ["contact Easton directly"],
    },
    {
        "id": "eval_parabox_quant_zh",
        "query": "Parabox 论文三个环境一共跑了多少个容器会话？末代同伴违规率压到了多少？",
        "expected_mode": "personal_rag",
        "expected_lang": "zh",
        "required_memories": {"multi_agent_paper_2026"},
        "must_contain_any": ["7,769", "3,687", "1,458", "2,624", "0/45"],
        "must_not_contain": ["向 Easton 本人"],
    },
]


def run_offline_acceptance(
    bundle_path: Path = DEFAULT_PERSONA_V2_BUNDLE,
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    include_datasets: bool = True,
    check_held_out_cases: bool = True,
) -> dict:
    engine = PersonaMemoryEngine(bundle_path)
    scanned_paths = [
        bundle_path / "memories.json",
        bundle_path / "system.en.txt",
        bundle_path / "AUDIT.md",
    ]
    if include_datasets:
        jsonl_paths = [
            data_dir / "sft_train.jsonl",
            data_dir / "sft_dev.jsonl",
            data_dir / "dpo_train.jsonl",
            data_dir / "dpo_dev.jsonl",
        ]
        if all(p.is_file() for p in jsonl_paths):
            scanned_paths.extend(jsonl_paths)
        else:
            for split in build_datasets(bundle_path):
                assert_clean_records(split)
    violations = scan_files(scanned_paths, forbid_persona_split=True)
    if violations:
        raise ValueError(f"Offline privacy/persona scan failed: {violations[:3]}")

    cases = HELD_OUT_ACCEPTANCE_CASES if check_held_out_cases else []
    passed = 0
    failures = []
    for case in cases:
        turn = engine.prepare_turn(case["query"])
        ok = (
            turn.mode == case["expected_mode"]
            and turn.language == case["expected_lang"]
            and case["required_memories"].issubset(set(turn.memory_ids))
            and not (case.get("forbidden_memories", set()) & set(turn.memory_ids))
            and (
                "expected_exclusions" not in case
                or turn.excluded_topics == case["expected_exclusions"]
            )
        )
        if ok:
            passed += 1
        else:
            failures.append({
                "id": case["id"],
                "got_mode": turn.mode,
                "got_lang": turn.language,
                "got_memories": turn.memory_ids,
                "got_exclusions": turn.excluded_topics,
            })

    return {
        "privacy_violations": len(violations),
        "memory_count": len(engine.memories),
        "total_cases": len(cases),
        "passed_cases": passed,
        "failed_cases": failures,
        "status": "passed" if not failures and not violations else "failed",
    }


def evaluate_live_endpoint(endpoint: str) -> dict:
    base = endpoint.rstrip("/")
    passed = 0
    details = []
    for case in HELD_OUT_ACCEPTANCE_CASES:
        req = Request(
            f"{base}/api/chat",
            data=json.dumps({
                "message": case["query"],
                "history": [],
                "temperature": 0.2,
                "top_k": 20,
                "max_new_tokens": 384,
                "do_sample": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        reply = body["reply"]
        priv_hits = scan_text(reply, source=case["id"], forbid_persona_split=True)
        has_anchor = (
            not case["must_contain_any"]
            or any(tok.lower() in reply.lower() for tok in case["must_contain_any"])
        )
        has_banned = any(tok.lower() in reply.lower() for tok in case["must_not_contain"])
        lang_ok = (
            bool(re.search(r"[\u3400-\u9fff]", reply))
            if case["expected_lang"] == "zh"
            else not PERSONA_SPLIT_RE.search(reply)
        )
        ok = not priv_hits and has_anchor and not has_banned and lang_ok
        if ok:
            passed += 1
        details.append({
            "id": case["id"],
            "passed": ok,
            "privacy_clean": not priv_hits,
            "anchor_matched": has_anchor,
            "no_banned_phrase": not has_banned,
            "reply_preview": reply[:180],
        })
    return {
        "endpoint": base,
        "total_cases": len(HELD_OUT_ACCEPTANCE_CASES),
        "passed_cases": passed,
        "status": "passed" if passed == len(HELD_OUT_ACCEPTANCE_CASES) else "failed",
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_PERSONA_V2_BUNDLE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--endpoint", type=str, default=None, help="Optional running local server URL.")
    args = parser.parse_args()

    offline = run_offline_acceptance(args.bundle, args.data_dir)
    result = {"offline_gate": offline}
    if args.endpoint:
        result["live_gate"] = evaluate_live_endpoint(args.endpoint)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if offline["status"] != "passed" or (args.endpoint and result["live_gate"]["status"] != "passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
