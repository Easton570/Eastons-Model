"""Zero-leakage privacy and persona-consistency guard for memories and datasets.

This module enforces hard redlines before any memory bundle, SFT example, DPO pair,
or evaluation output is written or accepted:
1. No email addresses, phone numbers, or personal LinkedIn profile URLs.
2. No third-person persona-split self-references in v2 assistant replies.
3. Optional owner-local confidential terms loaded from an untracked denylist file
   (e.g., ``persona/.private_denylist.txt`` or ``EASTON_PRIVATE_DENYLIST``) so
   confidential employer, role, city, and project names never enter tracked code
   or model training data.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_DENYLIST = ROOT / "persona" / ".private_denylist.txt"

EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
# Match HK (+852 / 852) 8-digit phones and Mainland (+86 / 86 / 1[3-9]...) 11-digit phones.
PHONE_RE = re.compile(
    r"(?:\+?852[\s()-]*\d{4}[\s-]*\d{4})"
    r"|(?:\(\s*852\s*\)\s*\d{4}[\s-]*\d{4})"
    r"|(?:\+?86[\s()-]*1[3-9]\d{9})"
    r"|(?:\(\s*86\s*\)\s*1[3-9]\d{9})"
    r"|(?<![0-9A-Za-z])1[3-9]\d{9}(?![0-9A-Za-z])"
)
LINKEDIN_PROFILE_RE = re.compile(r"linkedin\.com/in/[A-Za-z0-9_-]+", re.I)

# V2 assistant answers must speak in natural first person ("I" / "我") rather than
# detaching into a third-person customer-service clerk referring to "Easton 本人".
PERSONA_SPLIT_RE = re.compile(
    r"向\s*Easton\s*本人(?:核实|了解|确认)"
    r"|由\s*Easton\s*本人确认"
    r"|替\s*Easton\s*本人"
    r"|contact\s+Easton\s+directly"
    r"|checked\s+with\s+Easton\s+directly"
    r"|on\s+Easton's\s+behalf;\s+he\s+needs",
    re.I,
)


@dataclass(frozen=True)
class PrivacyViolation:
    source: str
    rule: str
    snippet: str


class PrivacyViolationError(ValueError):
    """Raised when any privacy redline or persona-split pattern is detected."""

    def __init__(self, violations: Iterable[PrivacyViolation]):
        self.violations = tuple(violations)
        summary = "; ".join(f"[{v.rule}] in {v.source}: {v.snippet}" for v in self.violations[:5])
        super().__init__(f"Privacy guard blocked {len(self.violations)} violation(s): {summary}")


def load_local_denylist(denylist_path: str | Path | None = None) -> tuple[str, ...]:
    """Load optional untracked owner-local confidential terms without storing them in Git."""
    selected = denylist_path or os.environ.get("EASTON_PRIVATE_DENYLIST")
    path = Path(selected).expanduser() if selected else DEFAULT_LOCAL_DENYLIST
    if not path.is_file():
        return ()
    terms = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    return tuple(dict.fromkeys(terms))


def scan_text(
    text: str,
    *,
    source: str = "<text>",
    extra_terms: Iterable[str] = (),
    forbid_persona_split: bool = False,
) -> list[PrivacyViolation]:
    """Return all privacy or persona-split violations found in ``text``."""
    violations: list[PrivacyViolation] = []
    if not text:
        return violations
    for rule, pattern in (
        ("email_address", EMAIL_RE),
        ("phone_number", PHONE_RE),
        ("linkedin_profile_url", LINKEDIN_PROFILE_RE),
    ):
        for match in pattern.finditer(text):
            violations.append(PrivacyViolation(source, rule, match.group(0)))
    if forbid_persona_split:
        for match in PERSONA_SPLIT_RE.finditer(text):
            violations.append(PrivacyViolation(source, "third_person_persona_split", match.group(0)))
    for term in extra_terms:
        cleaned = term.strip()
        if not cleaned:
            continue
        if cleaned.isascii() and re.fullmatch(r"[A-Za-z0-9_ .-]+", cleaned) and len(cleaned) <= 5:
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(cleaned) + r"(?![A-Za-z0-9])", re.I)
            hit = pattern.search(text)
            if hit:
                violations.append(PrivacyViolation(source, "confidential_term", hit.group(0)))
        elif cleaned.lower() in text.lower():
            violations.append(PrivacyViolation(source, "confidential_term", cleaned))
    return violations


def assert_clean_text(
    text: str,
    *,
    source: str = "<text>",
    extra_terms: Iterable[str] = (),
    forbid_persona_split: bool = False,
) -> None:
    all_terms = tuple(extra_terms) + load_local_denylist()
    violations = scan_text(
        text,
        source=source,
        extra_terms=all_terms,
        forbid_persona_split=forbid_persona_split,
    )
    if violations:
        raise PrivacyViolationError(violations)


def scan_json_value(
    value,
    *,
    source: str = "<json>",
    extra_terms: Iterable[str] = (),
    forbid_persona_split_in_assistant: bool = False,
) -> list[PrivacyViolation]:
    """Recursively scan a JSON-serializable structure for prohibited content."""
    violations: list[PrivacyViolation] = []
    if isinstance(value, str):
        violations.extend(
            scan_text(
                value,
                source=source,
                extra_terms=extra_terms,
                forbid_persona_split=forbid_persona_split_in_assistant,
            )
        )
    elif isinstance(value, dict):
        role = value.get("role")
        for key, item in value.items():
            check_split = forbid_persona_split_in_assistant and (
                (role == "assistant" and key == "content")
                or key in {"chosen", "facts", "guardrails"}
            )
            # Note: DPO ``rejected`` examples intentionally illustrate bad persona-split
            # or hallucinated phrasing so the model learns to penalize them, while still
            # strictly forbidding any real PII or confidential terms in ``rejected``.
            child_split = False if key == "rejected" else check_split
            violations.extend(
                scan_json_value(
                    item,
                    source=f"{source}.{key}",
                    extra_terms=extra_terms,
                    forbid_persona_split_in_assistant=child_split,
                )
            )
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            violations.extend(
                scan_json_value(
                    item,
                    source=f"{source}[{idx}]",
                    extra_terms=extra_terms,
                    forbid_persona_split_in_assistant=forbid_persona_split_in_assistant,
                )
            )
    return violations


def assert_clean_records(
    records: Iterable[dict],
    *,
    source: str = "<dataset>",
    extra_terms: Iterable[str] = (),
    forbid_persona_split_in_assistant: bool = True,
) -> None:
    all_terms = tuple(extra_terms) + load_local_denylist()
    violations: list[PrivacyViolation] = []
    for index, record in enumerate(records):
        violations.extend(
            scan_json_value(
                record,
                source=f"{source}[{index}]",
                extra_terms=all_terms,
                forbid_persona_split_in_assistant=forbid_persona_split_in_assistant,
            )
        )
    if violations:
        raise PrivacyViolationError(violations)


def scan_files(
    paths: Iterable[Path],
    *,
    extra_terms: Iterable[str] = (),
    forbid_persona_split: bool = False,
) -> list[PrivacyViolation]:
    all_terms = tuple(extra_terms) + load_local_denylist()
    violations: list[PrivacyViolation] = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        if path.suffix == ".jsonl":
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                violations.extend(
                    scan_json_value(
                        obj,
                        source=f"{path}:{lineno}",
                        extra_terms=all_terms,
                        forbid_persona_split_in_assistant=forbid_persona_split,
                    )
                )
        elif path.suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            violations.extend(
                scan_json_value(
                    obj,
                    source=str(path),
                    extra_terms=all_terms,
                    forbid_persona_split_in_assistant=forbid_persona_split,
                )
            )
        else:
            text = path.read_text(encoding="utf-8")
            violations.extend(
                scan_text(
                    text,
                    source=str(path),
                    extra_terms=all_terms,
                    forbid_persona_split=forbid_persona_split,
                )
            )
    return violations
