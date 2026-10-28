"""Test chat history formatting, context budgeting, and role marker trimming."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import chat


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text):
        return [ord(character) for character in text]

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(token) for token in ids
                       if not (skip_special_tokens and token == 0))


class ChatModel(nn.Module):
    def __init__(self, max_seq_len=2048):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(max_seq_len=max_seq_len)


def fake_generation(monkeypatch, completion):
    captured = {}

    def fake_generate(model, inputs, *args, **kwargs):
        captured['prompt'] = CharacterTokenizer().decode(inputs[0].tolist())
        captured['kwargs'] = kwargs
        suffix = torch.tensor([CharacterTokenizer().encode(completion)], dtype=torch.long)
        return torch.cat((inputs, suffix), dim=1)

    monkeypatch.setattr(chat, 'generate', fake_generate)
    return captured


def test_prompt_preserves_roles_and_turn_order():
    assert chat.build_prompt([('first', 'one'), ('second', 'two')], 'third', prefix='') == (
        'Human: first\nAssistant: one\nHuman: second\nAssistant: two\nHuman: third\nAssistant:')


def test_reply_truncates_at_first_generated_role_and_keeps_history(monkeypatch):
    captured = fake_generation(monkeypatch, '  Hello there.\nUser: a new turn\nAssistant: fabricated')
    history = [('old question', 'old answer')]
    answer, updated = chat.reply(ChatModel(), CharacterTokenizer(), history, 'new question')
    assert answer == 'Hello there.'
    assert updated == history + [('new question', 'Hello there.')]
    assert history == [('old question', 'old answer')]
    assert captured['prompt'] == chat.build_prompt(history, 'new question')
    assert captured['kwargs']['stop_strings'] == chat.STOP_STRINGS


def test_old_complete_turns_are_removed_before_truncating_new_turn(monkeypatch):
    captured = fake_generation(monkeypatch, ' answer')
    history = [('a' * 600, 'old response'), ('recent question', 'recent response')]
    answer, updated = chat.reply(ChatModel(max_seq_len=300), CharacterTokenizer(),
                                 history, 'new question', max_new_tokens=30)
    assert updated == history[-1:] + [('new question', 'answer')]
    assert captured['prompt'] == chat.build_prompt(history[-1:], 'new question')
    assert len(captured['prompt']) <= 270
    assert len(history) == 2


def test_single_long_message_is_cropped_to_token_budget(monkeypatch):
    captured = fake_generation(monkeypatch, 'answer')
    answer, updated = chat.reply(ChatModel(max_seq_len=64), CharacterTokenizer(),
                                 [], 'x' * 500, max_new_tokens=16)
    assert len(captured['prompt']) == 48
    assert captured['prompt'].endswith('\nAssistant:')
    assert updated == [('x' * 500, 'answer')]


def test_eos_only_completion_does_not_enter_history_as_special_text(monkeypatch):
    fake_generation(monkeypatch, '\x00')
    answer, updated = chat.reply(ChatModel(), CharacterTokenizer(), [], 'Hello')
    assert answer == '' and updated == [('Hello', '')]


def test_chat_rejects_zero_generation_budget():
    with pytest.raises(ValueError):
        chat.reply(ChatModel(), CharacterTokenizer(), [], 'Hello', max_new_tokens=0)
