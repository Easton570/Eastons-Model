"""Test the academic homepage layout, writing compiler, and zero-leakage writing invariants."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re

import pytest

from scripts.build_writing import (
    DEFAULT_OUTPUT_FILE,
    DEFAULT_WRITING_DIR,
    build_writing_entries,
    parse_frontmatter,
    render_markdown_to_html,
    write_writing_bundle,
)
from training.privacy_guard import PrivacyViolationError, assert_clean_text, load_local_denylist


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


class NavInspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.h1_count = 0
        self.nav_items = []
        self._in_nav = False
        self._current_item = None

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "h1":
            self.h1_count += 1
        if tag == "nav":
            self._in_nav = True
        elif self._in_nav and tag in ("button", "a"):
            self._current_item = {
                "tag": tag,
                "id": attr_map.get("id"),
                "href": attr_map.get("href"),
                "tab": attr_map.get("data-tab"),
                "text": "",
            }

    def handle_data(self, data):
        if self._current_item is not None:
            self._current_item["text"] += data

    def handle_endtag(self, tag):
        if tag == "nav":
            self._in_nav = False
        elif self._current_item is not None and tag == self._current_item["tag"]:
            self._current_item["text"] = self._current_item["text"].strip()
            self.nav_items.append(self._current_item)
            self._current_item = None


def test_academic_header_has_single_h1_and_exact_chat_writing_github_nav():
    inspector = NavInspector()
    inspector.feed((WEB / "index.html").read_text(encoding="utf-8"))
    assert inspector.h1_count == 1
    assert [(item["id"], item["tab"], item["href"]) for item in inspector.nav_items] == [
        ("nav-chat", "chat", None),
        ("nav-writing", "writing", None),
        ("nav-github", None, "https://github.com/Easton570"),
    ]
    assert [item["text"].replace("↗", "").strip() for item in inspector.nav_items] == [
        "Chat",
        "Writing",
        "GitHub",
    ]
    assert (WEB / "avatar.jpg").is_file()


def test_writing_bundle_is_english_privacy_clean_and_in_sync(tmp_path):
    extra_terms = load_local_denylist()
    generated_file = tmp_path / "writing-data.js"
    entries = write_writing_bundle(DEFAULT_WRITING_DIR, generated_file, denylist_terms=extra_terms)
    assert len(entries) >= 2
    tracked_content = DEFAULT_OUTPUT_FILE.read_text(encoding="utf-8")
    assert generated_file.read_text(encoding="utf-8") == tracked_content, (
        "web/writing-data.js is out of sync with writing/*.md; run scripts/build_writing.py"
    )
    assert not CJK.search(tracked_content)
    assert_clean_text(
        tracked_content,
        source="web/writing-data.js",
        extra_terms=extra_terms,
        forbid_persona_split=True,
    )
    assert_clean_text(
        (WEB / "index.html").read_text(encoding="utf-8"),
        source="web/index.html",
        extra_terms=extra_terms,
        forbid_persona_split=True,
    )


def test_markdown_compiler_escapes_html_and_blocks_privacy_redlines(tmp_path):
    meta, body = parse_frontmatter(
        "---\ntitle: 'Test Note'\ndate: 2026.12\ncategory: Essay\n---\n\n"
        "Hello <script>alert(1)</script> with `code`, **bold**, and [GitHub](https://github.com/Easton570).\n"
        "Bad link: [xss](javascript:alert(1)).\n"
    )
    assert meta["title"] == "Test Note"
    rendered = render_markdown_to_html(body)
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<code>code</code>" in rendered
    assert "<strong>bold</strong>" in rendered
    assert 'href="https://github.com/Easton570"' in rendered
    assert "javascript:alert(1)" in rendered and 'href="javascript:' not in rendered

    leaked_dir = tmp_path / "leaked_writing"
    leaked_dir.mkdir()
    (leaked_dir / "leak.md").write_text(
        "---\ntitle: Leak\ndate: 2026.12\n---\nContact me at secret@example.edu or ConfidentialOrg.\n",
        encoding="utf-8",
    )
    with pytest.raises(PrivacyViolationError):
        build_writing_entries(leaked_dir, denylist_terms=("ConfidentialOrg",))


def test_writing_discussion_prompts_retrieve_matching_primary_memories():
    from persona_rag import PersonaMemoryEngine

    engine = PersonaMemoryEngine()
    entries = {entry["slug"]: entry for entry in build_writing_entries(DEFAULT_WRITING_DIR)}

    fuzzy_turn = engine.prepare_turn(str(entries["fuzzy-certainty-and-creative-agency"]["prompt"]))
    assert fuzzy_turn.mode == "personal_rag"
    assert fuzzy_turn.memory_ids[0] == "future_vision_2027_and_creativity"

    model_turn = engine.prepare_turn(str(entries["on-device-personal-counterpart"]["prompt"]))
    assert model_turn.mode == "personal_rag"
    assert "eastons_model_and_engineering" in model_turn.memory_ids[:2]

