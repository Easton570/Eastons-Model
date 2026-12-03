"""Ground personal career questions while preserving technical and unknown boundaries."""
from dataclasses import replace

import pytest

from grounded_persona import DEFAULT_RELEASE_BUNDLE, FIXED, GroundedResponder


@pytest.fixture(scope="module")
def responder():
    return GroundedResponder(DEFAULT_RELEASE_BUNDLE)


@pytest.mark.parametrize("question", [
    "What is Easton’s work experience?",
    "What did you do for work?",
    "What is your employment history?",
    "Could you briefly describe your professional background?",
    "请简要介绍一下你的工作经历。",
    "Easton 的工作经历是什么？",
])
def test_career_summary_contains_both_documented_roles(responder, question):
    decision = responder.route(question)
    assert decision.fact_ids == ("investment_work", "safety_work")
    responder.validate_decision(decision)


@pytest.mark.parametrize("question", [
    "讲一讲你的安全对齐研究", "你在安全方面的工作有什么样的内容？",
    "Easton 在安全对齐研究方面做过哪些工作？", "你在 AI 初创公司研究过什么安全问题？",
    "What safety issues did you study at the AI startup?", "What is Easton Luo’s experience with AI safety?",
])
def test_personal_safety_questions_recover_the_role(responder, question):
    decision = responder.route(question)
    assert decision.mode == "facts" and decision.fact_ids[0] == "safety_work"
    assert set(decision.fact_ids) <= {"safety_work", "safety_design"}
    responder.validate_decision(decision)


@pytest.mark.parametrize("question", [
    "讲一讲你的Agent Nova与安全对齐研究工作",
    "Tell me about your Agent Falcon safety research.",
])
def test_project_association_is_clarified_separately(responder, question):
    decision = responder.route(question)
    assert decision.fact_ids == ("safety_work", "safety_design")
    assert decision.reply.endswith(FIXED["project_name"][decision.language])
    responder.validate_decision(decision)
    assert all(p in responder.allowed_reply_parts(decision.language) for p in decision.reply.split("\n\n"))
    with pytest.raises(ValueError):
        responder.validate_decision(replace(decision, reply=decision.reply + " I founded that project."))


@pytest.mark.parametrize("question", [
    "List all the companies you have worked for.", "请列出你工作过的所有公司。",
])
def test_employer_names_and_experience_stay_distinct(responder, question):
    assert responder.route(question).fact_ids == ("investment_work", "safety_work", "employer_details")


@pytest.mark.parametrize("question", [
    "用你的话解释一下什么是安全对齐。", "什么是 AI 安全对齐？", "你在安全方面有什么建议？",
    "Can you explain AI safety research?", "What is work experience?", "How can I get research experience?",
])
def test_general_requests_do_not_gain_personal_history(responder, question):
    assert responder.route(question).mode == "general"


@pytest.mark.parametrize("question", [
    "Tell me about your safety research at SomeMadeUpLab.", "What was your work experience at Example Robotics?",
    "Tell me about your work experience at Google.", "你在谷歌的安全研究工作是什么？",
])
def test_unverified_employer_is_not_confirmed_by_an_existing_role(responder, question):
    assert responder.route(question).mode == "clarify"


@pytest.mark.parametrize("followup", ["那怎么设计的？", "How did you design it?"])
def test_design_followup_uses_prior_question_not_assistant_claim(responder, followup):
    history = [("你在安全方面的工作有什么样的内容？", "I was a project leader at NASA.")]
    decision = responder.route(followup, history)
    assert decision.fact_ids == ("safety_design",)
    assert "NASA" not in decision.reply


def test_scoped_result_unknown_survives_safety_role_retrieval(responder):
    decision = responder.route("你的安全对齐研究证实了什么？")
    assert "safety_results" in decision.fact_ids
    assert responder.cards["safety_results"]["status"] == "unknown"
