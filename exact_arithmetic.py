"""Exact answers for self-contained requests with two signed integer operands."""

from fractions import Fraction
import re


# Translate only ordinary full-width digits and punctuation. Broad Unicode
# normalization would silently turn superscripts into ordinary decimal digits.
_TRANSLATION = str.maketrans(
    "０１２３４５６７８９＋－−＊／＝？，！：．　",
    "0123456789+--*/=?,!:. ",
)
_NUMBER = r"[+-]?[0-9]{1,32}"
_PREFIX = re.compile(
    r"^(?:(?:请(?:帮我)?|帮我)?(?:计算(?:一下)?|算一下|算一算)\s*:?\s*"
    r"|(?:please\s+)?(?:calculate|compute|evaluate|what\s+is|what['’]s)\b\s*:?\s*)",
    re.IGNORECASE,
)
_SUFFIX = re.compile(
    r"\s*(?:等于多少|是多少|=)?\s*[?。.！!]?\s*"
    r"(?:[,，]?\s*(?:只(?:输出|给出|返回)(?:计算)?(?:结果|答案)"
    r"|(?:please\s+)?(?:only\s+(?:give|return|output)\s+(?:the\s+)?(?:answer|result)"
    r"|(?:answer|result)\s+only|just\s+(?:the\s+)?(?:answer|result)))\s*[.。!?]?)?\s*$",
    re.IGNORECASE,
)
_OPERATIONS = {
    "+": "+", "plus": "+", "加": "+", "加上": "+",
    "-": "-", "minus": "-", "减": "-", "减去": "-",
    "*": "*", "×": "*", "x": "*", "times": "*", "multiplied by": "*", "乘": "*", "乘以": "*",
    "/": "/", "÷": "/", "divided by": "/", "除以": "/",
}
_OPERATOR = "|".join(re.escape(op) for op in _OPERATIONS)
_INFIX = re.compile(rf"({_NUMBER})\s*({_OPERATOR})\s*({_NUMBER})")
_IMPERATIVE = re.compile(rf"(?:please\s+)?(multiply|divide)\s+({_NUMBER})\s+by\s+({_NUMBER})")
_YEAR_MONTH = re.compile(r"[0-9]{4}[-/](?:0?[1-9]|1[0-2])")


def calculate_exact(message: str) -> str | None:
    """Return an exact integer or reduced fraction, or None outside the grammar."""
    if len(message) > 256:
        return None
    text = " ".join(message.translate(_TRANSLATION).lower().split())
    expression, prefix_count = _PREFIX.subn("", text, count=1)
    expression = _SUFFIX.sub("", expression, count=1).strip()
    if re.fullmatch(r"0x[0-9]+", expression):
        return None
    if _YEAR_MONTH.fullmatch(expression) and (not prefix_count or text.startswith("what")):
        return None

    if match := _INFIX.fullmatch(expression):
        left, operator, right = match.groups()
        operator = _OPERATIONS[operator]
    elif match := _IMPERATIVE.fullmatch(expression):
        verb, left, right = match.groups()
        operator = "*" if verb == "multiply" else "/"
    else:
        return None

    a, b = int(left), int(right)
    if operator == "+":
        return str(a + b)
    if operator == "-":
        return str(a - b)
    if operator == "*":
        return str(a * b)
    if b == 0:
        return "除数不能为零。" if re.search(r"[\u3400-\u9fff]", text) else "Cannot divide by zero."
    return str(Fraction(a, b))
