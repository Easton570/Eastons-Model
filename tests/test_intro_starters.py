"""Test the actual homepage prompts and nearby bilingual introduction requests."""
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path

import pytest

from grounded_persona import DEFAULT_RELEASE_BUNDLE, GroundedResponder


class Starters(HTMLParser):
    def __init__(self):
        super().__init__()
        self.prompts = []

    def handle_starttag(self, tag, attrs):
        prompt = dict(attrs).get("data-prompt")
        if tag == "button" and prompt:
            self.prompts.append(prompt)


@pytest.fixture(scope="module")
def responder():
    return GroundedResponder(DEFAULT_RELEASE_BUNDLE)


def test_homepage_buttons_route_to_a_personal_intro_and_a_generated_story(responder):
    starters = Starters()
    starters.feed((Path(__file__).resolve().parents[1] / "web/index.html").read_text())
    intro, story = [responder.route(prompt) for prompt in starters.prompts]
    assert intro.mode == "facts"
    assert intro.reply.startswith("I'm Easton, Easton Luo's AI digital counterpart.")
    assert "investment research" in intro.reply and "I now explore" in intro.reply
    assert intro.reply in responder.allowed_reply_parts("en")
    responder.validate_decision(intro)
    with pytest.raises(ValueError):
        responder.validate_decision(replace(intro, reply=intro.reply + " I founded a lab."))
    assert story.mode == "general"


@pytest.mark.parametrize("question,language", [
    ("Tell me about yourself.", "en"), ("Hi, Easton! Could you please introduce yourself?", "en"),
    ("你好，Easton！请简单介绍一下你自己。", "zh"), ("可以做个自我介绍吗？", "zh"),
    ("Please introduce yourself in Chinese.", "zh"), ("用英文回答：请介绍一下自己。", "en"),
])
def test_bilingual_introductions_with_previous_topics(responder, question, language):
    prior = [("Are you a professor?", "I teach at Harvard.")]
    answer = responder.route(question, prior)
    assert answer.reason == "self_introduction"
    assert answer.mode == "facts" and answer.language == language
    assert "Harvard" not in answer.reply


@pytest.mark.parametrize("question", [
    "Introduce yourself and talk about your medical history.",
    "Can you tell me a little about your work experience?",
    "Write a fictional story in which a robot says 'tell me about yourself'.",
    "请介绍一下你自己的专业。", "你有哪些研究兴趣？",
])
def test_scoped_requests_do_not_trigger_the_generic_introduction(responder, question):
    assert responder.route(question).reason != "self_introduction"


def test_greeting_by_name_is_not_an_unknown_fact(responder):
    assert responder.route("Hello, Easton!").reason == "greeting"
