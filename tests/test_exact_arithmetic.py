"""Check the exact calculator and its boundary with personal or general chat."""

from random import Random

import pytest

from exact_arithmetic import calculate_exact


@pytest.mark.parametrize(("message", "expected"), [
    ("计算17乘以23，只输出结果。", "391"),
    ("17×23", "391"),
    ("17 * 23", "391"),
    ("17 x 23 = ?", "391"),
    ("What’s 17 times 23? Just the answer.", "391"),
    ("Multiply 17 by 23.", "391"),
    ("计算：－１７乘以２３， 只返回答案。", "-391"),
    ("20 plus -30", "-10"),
    ("9 加上 -2", "7"),
    ("计算 3 减去 10 是多少？", "-7"),
    ("14 − -1", "15"),
    ("Calculate 2026-11", "2015"),
    ("6÷3", "2"),
    ("divide -6 by 4", "-3/2"),
    ("0 divided by 15", "0"),
    ("计算 5 除以 0", "除数不能为零。"),
    ("5/0", "Cannot divide by zero."),
])
def test_entire_arithmetic_requests(message, expected):
    assert calculate_exact(message) == expected


@pytest.mark.parametrize("message", [
    "你在安全研究中做了 17 × 23 次实验吗？",
    "我的训练步数是 17×23 吗？",
    "What is Easton’s work experience?",
    "What is 17 × 23 as a percentage of your salary?",
    "Calculate 17*23, then describe your career.",
    "Explain how to calculate 17 × 23.",
    "What does 17 × 23 mean?",
    "Please remember 17×23 for later.",
    "Your birthday is 2026-11-23",
    "2026-11",
    "2026/11",
    "What is 2026-11?",
    "2026-11-23",
    "17²×23",
    "17*23.1",
    "17**23",
    "0x10",
    "(17+3)*23",
    "17+23*3",
    "17×23=401",
    "17×23 + name",
    "1" * 33 + "*2",
    "1" * 257,
    "",
])
def test_declines_mixed_ambiguous_and_out_of_scope_input(message):
    assert calculate_exact(message) is None


def test_varied_signed_integer_products_are_exact_in_both_languages():
    generator = Random(20261123)
    for _ in range(120):
        a = generator.randint(-10**15, 10**15)
        b = generator.randint(-10**15, 10**15)
        expected = str(a * b)
        assert calculate_exact(f"计算{a}乘以{b}，只输出结果。") == expected
        assert calculate_exact(f"What is {a} times {b}?") == expected
