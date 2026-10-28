"""Offline byte-level BPE fixtures covering Unicode and special tokens."""

import json

import pytest

from gpt2.tokenizer import GPT2Tokenizer, bytes_to_unicode


@pytest.fixture
def tokenizer(tmp_path):
    mapping = bytes_to_unicode()
    vocab = {character: number for number, character in enumerate(mapping.values())}
    vocab['ab'] = 256
    vocab['<|endoftext|>'] = 50256
    vocab_file = tmp_path / 'vocab.json'
    merges_file = tmp_path / 'merges.txt'
    vocab_file.write_text(json.dumps(vocab), encoding='utf-8')
    merges_file.write_text('#version: 0.2\na b\n', encoding='utf-8')
    return GPT2Tokenizer(vocab_file, merges_file)


@pytest.mark.parametrize('text', [
    '', 'hello world', ' leading  spaces\tand\nnewlines\n',
    "I'm we're isn't 123 你好！", '🧠 café naïve Ελληνικά',
    'a\x00b\r\n\t', '<|endoftext|>', 'x<|endoftext|>y',
])
def test_unicode_whitespace_and_literal_special_roundtrip(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_merge_ranks_are_applied(tokenizer):
    assert tokenizer.encode('ab') == [256]
    assert tokenizer.decode([256]) == 'ab'


def test_eos_is_opt_in_and_can_be_removed_on_decode(tokenizer):
    special = '<|endoftext|>'
    assert tokenizer.eos_token_id == 50256
    assert tokenizer.encode(special, allow_special=True) == [50256]
    assert 50256 not in tokenizer.encode(special)
    assert tokenizer.decode([50256]) == special
    assert tokenizer.decode([50256], skip_special_tokens=True) == ''


def test_byte_mapping_is_bijective():
    mapping = bytes_to_unicode()
    assert set(mapping) == set(range(256))
    assert len(set(mapping.values())) == 256
