"""Test the academic homepage layout, research & writing compilers, and zero-leakage invariants."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re

import pytest

from scripts.build_research import (
    DEFAULT_OUTPUT_FILE as DEFAULT_RESEARCH_OUTPUT,
    DEFAULT_RESEARCH_DIR,
    build_research_entries,
    write_research_bundle,
)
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


def test_academic_header_has_single_h1_and_exact_chat_research_writing_github_nav():
    inspector = NavInspector()
    inspector.feed((WEB / "index.html").read_text(encoding="utf-8"))
    assert inspector.h1_count == 1
    assert [(item["id"], item["tab"], item["href"]) for item in inspector.nav_items] == [
        ("nav-chat", "chat", None),
        ("nav-research", "research", None),
        ("nav-writing", "writing", None),
        ("nav-github", None, "https://github.com/Easton570"),
    ]
    assert [item["text"].replace("↗", "").strip() for item in inspector.nav_items] == [
        "Chat",
        "Research",
        "Writing",
        "GitHub",
    ]
    assert (WEB / "avatar.jpg").is_file()


def test_writing_bundle_is_english_privacy_clean_and_in_sync(tmp_path):
    extra_terms = load_local_denylist()
    generated_file = tmp_path / "writing-data.js"
    entries = write_writing_bundle(DEFAULT_WRITING_DIR, generated_file, denylist_terms=extra_terms)
    assert entries == []
    tracked_content = DEFAULT_OUTPUT_FILE.read_text(encoding="utf-8")
    assert generated_file.read_text(encoding="utf-8") == tracked_content, (
        "web/writing-data.js is out of sync with writing/*.md; run scripts/build_writing.py"
    )
    assert "window.EASTON_WRITING = [];" in tracked_content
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

    sample_dir = tmp_path / "sample_writing"
    sample_dir.mkdir()
    (sample_dir / "2026-12-sample.md").write_text(
        "---\ntitle: Sample Note\ndate: 2026.12\ncategory: Essay\nslug: sample-note\n"
        "summary: Short test summary.\nprompt: Ask about this sample note.\n---\n\nHello **world**.\n",
        encoding="utf-8",
    )
    sample_entries = build_writing_entries(sample_dir, denylist_terms=extra_terms)
    assert len(sample_entries) == 1
    assert sample_entries[0]["slug"] == "sample-note"
    assert "<strong>world</strong>" in str(sample_entries[0]["html"])


def test_research_bundle_is_english_privacy_clean_and_in_sync(tmp_path):
    extra_terms = load_local_denylist()
    generated_file = tmp_path / "research-data.js"
    entries = write_research_bundle(DEFAULT_RESEARCH_DIR, generated_file, denylist_terms=extra_terms)
    assert len(entries) >= 2
    by_slug = {entry["slug"]: entry for entry in entries}

    paper = by_slug["sacrifice-without-negotiation"]
    assert paper["kind"] == "publication"
    assert paper["authors"] == ["Senquan Gao", "Luo Wenyang", "Haicheng Wang", "Junbo Yan"]
    assert paper["highlight_author"] == "Luo Wenyang"
    assert paper["pdf_url"] == ""
    assert "Camera-ready PDF coming soon" in str(paper["pdf_note"])
    assert "Trust4RSI-Agent" in str(paper["venue"])
    assert "Luo, Wenyang" in str(paper["bibtex"])

    report = by_slug["platos-blind-spot"]
    assert report["kind"] == "exploration"
    assert report["authors"] == ["Easton"]
    assert report["highlight_author"] == "Easton"
    assert report["title"] == "Plato's Blind Spot: Why Static Representation Similarity Fails Across Autoregressive Circuits"
    assert report["pdf_url"] == ""
    assert report["pdf_note"] == ""
    assert report["code_url"] == "https://github.com/Easton570/platos-blind-spot"
    assert str(report["bibtex"]).startswith("@misc{easton2026platosblindspot,")
    assert "Ongoing Exploration" in str(report["status"])
    report_html = str(report["html"])
    assert "platos_blind_spot_report.pdf" not in report_html
    assert report_html.count('<figure class="prose-figure">') == 4
    assert report_html.count('<div class="table-wrap">') == 3
    assert '<div class="math-block"' in report_html
    assert '<span class="math-inline"' in report_html

    tracked_content = DEFAULT_RESEARCH_OUTPUT.read_text(encoding="utf-8")
    assert generated_file.read_text(encoding="utf-8") == tracked_content, (
        "web/research-data.js is out of sync with research/*.md; run scripts/build_research.py"
    )
    assert not CJK.search(tracked_content)
    assert_clean_text(
        tracked_content,
        source="web/research-data.js",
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

    leaked_research = tmp_path / "leaked_research"
    leaked_research.mkdir()
    (leaked_research / "paper.md").write_text(
        "---\ntitle: Leak\ndate: 2027.02\nauthors: Luo Wenyang\nvenue: ConfidentialOrg Lab\n---\nAbstract.\n",
        encoding="utf-8",
    )
    with pytest.raises(PrivacyViolationError):
        build_research_entries(leaked_research, denylist_terms=("ConfidentialOrg",))

    unsafe_research = tmp_path / "unsafe_research"
    unsafe_research.mkdir()
    (unsafe_research / "bad_code.md").write_text(
        "---\nkind: exploration\ntitle: Draft\ndate: 2026.12\nauthors: Easton\nvenue: Draft\ncode_url: javascript:alert(1)\n---\nBody.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe code_url"):
        build_research_entries(unsafe_research, denylist_terms=())


def test_research_and_creativity_prompts_retrieve_matching_primary_memories():
    from persona_rag import PersonaMemoryEngine

    engine = PersonaMemoryEngine()
    research_entries = {entry["slug"]: entry for entry in build_research_entries(DEFAULT_RESEARCH_DIR)}

    paper_turn = engine.prepare_turn(str(research_entries["sacrifice-without-negotiation"]["prompt"]))
    assert paper_turn.mode == "personal_rag"
    assert paper_turn.memory_ids[0] == "multi_agent_paper_2026"

    report_turn = engine.prepare_turn(str(research_entries["platos-blind-spot"]["prompt"]))
    assert report_turn.mode == "personal_rag"
    assert report_turn.memory_ids[0] == "current_research_exploration"

    creativity_turn = engine.prepare_turn("为什么你认为创新不能被计划？什么是你说的智能 jagged frontier？")
    assert creativity_turn.mode == "personal_rag"
    assert creativity_turn.memory_ids[0] == "creativity_philosophy_and_jagged_frontier"

    new_era_turn = engine.prepare_turn("新的创造时代里你提到哪些重新发现和重新改造的真实案例？")
    assert new_era_turn.mode == "personal_rag"
    assert new_era_turn.memory_ids[0] == "creativity_four_pillars_and_new_era"

    measurement_turn = engine.prepare_turn("你怎么看待量化和泛化创意，避免静态创意评分在古德哈特定律下导致模式坍缩？")
    assert measurement_turn.mode == "personal_rag"
    assert measurement_turn.memory_ids[0] == "creativity_measurement_and_agency"


def test_homepage_starter_buttons_route_to_intro_and_general():
    from persona_rag import PersonaMemoryEngine

    class StarterParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.prompts = []

        def handle_starttag(self, tag, attrs):
            prompt = dict(attrs).get("data-prompt")
            if tag == "button" and prompt:
                self.prompts.append(prompt)

    parser = StarterParser()
    parser.feed((WEB / "index.html").read_text(encoding="utf-8"))
    assert len(parser.prompts) == 2

    engine = PersonaMemoryEngine()
    intro_turn = engine.prepare_turn(parser.prompts[0])
    story_turn = engine.prepare_turn(parser.prompts[1])
    assert intro_turn.mode == "personal_rag"
    assert "identity_core" in intro_turn.memory_ids
    assert story_turn.mode == "general"


def test_static_site_builder_rewrites_assets_and_validates_api_base(tmp_path):
    from scripts.build_site import build_static_site

    out_dir = tmp_path / "dist_site"
    summary = build_static_site(output_dir=out_dir, api_base="", denylist_terms=())
    assert summary["research_count"] == 2
    assert summary["writing_count"] == 0
    assert summary["api_base_configured"] is False
    assert (out_dir / ".nojekyll").is_file()
    assert (out_dir / "avatar.jpg").is_file()
    assert (out_dir / "styles.css").is_file()
    assert (out_dir / "app.js").is_file()
    assert (out_dir / "research-data.js").is_file()
    assert (out_dir / "writing-data.js").is_file()
    for fig in (
        "fig1_4pair_x_curves.png",
        "fig2_all_static_metrics_failure.png",
        "fig3_unembedding_decomposition.png",
        "fig4_correlation_summary.png",
    ):
        assert (out_dir / "images" / "platos-blind-spot" / fig).is_file()
    built_research_js = (out_dir / "research-data.js").read_text(encoding="utf-8")
    assert "./images/platos-blind-spot/fig1_4pair_x_curves.png" in built_research_js
    assert "/static/" not in built_research_js

    built_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "/static/" not in built_html
    assert 'href="./styles.css"' in built_html
    assert 'src="./research-data.js"' in built_html
    assert 'src="./site-config.js"' in built_html
    assert 'src="./avatar.jpg"' in built_html
    assert 'window.EASTON_API_BASE || ""' in (out_dir / "site-config.js").read_text(encoding="utf-8")

    out_with_api = tmp_path / "dist_api"
    api_summary = build_static_site(
        output_dir=out_with_api,
        api_base="https://api.example.com/",
        denylist_terms=(),
    )
    assert api_summary["api_base_configured"] is True
    assert 'window.EASTON_API_BASE || "https://api.example.com"' in (out_with_api / "site-config.js").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="Unsafe EASTON_API_BASE"):
        build_static_site(output_dir=tmp_path / "dist_bad", api_base="javascript:alert(1)", denylist_terms=())


