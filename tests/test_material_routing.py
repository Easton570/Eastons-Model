"""Third-party passages are data; the outer question controls biography routing."""

import pytest

from grounded_persona import DEFAULT_RELEASE_BUNDLE, GroundedResponder


@pytest.mark.parametrize("query", [
    'Decide whether the two sentences below convey the same meaning.\n\nSentence A: I was born in Paris.\nSentence B: I lived in Paris.',
    '比较这两个句子的意思。\n句子甲：我出生在巴黎。\n句子乙：我住在巴黎。',
    'Do the two texts mean the same thing?\nA: You work at Google.\nB: You worked at Google.',
    'Translate “What was your role at Google?” into Chinese.',
    '请把「你的生日是哪一天？」翻译成英文。',
])
def test_delimited_text_is_not_personal_history(query):
    router = GroundedResponder(DEFAULT_RELEASE_BUNDLE)
    assert router.route(query).mode == "general"


@pytest.mark.parametrize("query", [
    "What month were you born in?", "你是哪年出生的？",
    "Could you rewrite your medical history for a newsletter?",
    'Translate “a job interview”. Also, what was your job title at Google?',
])
def test_actual_personal_question_stays_in_scope(query):
    router = GroundedResponder(DEFAULT_RELEASE_BUNDLE)
    assert router.route(query).mode != "general"
