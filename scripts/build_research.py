"""Compile Markdown research entries in research/ into web/research-data.js with privacy checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_writing import parse_frontmatter, render_markdown_to_html
from training.privacy_guard import assert_clean_text, load_local_denylist


DEFAULT_RESEARCH_DIR = ROOT / "research"
DEFAULT_OUTPUT_FILE = ROOT / "web" / "research-data.js"
VALID_KINDS = {"publication", "exploration"}
VALID_BIBTEX_TYPES = {"inproceedings", "misc"}


def _format_bibtex_author(full_name: str) -> str:
    parts = [p for p in full_name.strip().split() if p]
    if len(parts) <= 1:
        return full_name.strip()
    # Note: Chinese surname-first pinyin 'Luo Wenyang' vs given-first 'Senquan Gao'
    if full_name.strip() == "Luo Wenyang":
        return "Luo, Wenyang"
    return f"{parts[-1]}, {' '.join(parts[:-1])}"


def build_bibtex(meta: dict[str, str], authors_list: list[str]) -> str:
    key = meta.get("bibtex_key", "").strip() or "luo2027paper"
    bib_type = meta.get("bibtex_type", "inproceedings").strip().lower() or "inproceedings"
    if bib_type not in VALID_BIBTEX_TYPES:
        raise ValueError(f"Unsupported bibtex_type {bib_type!r}; expected one of {sorted(VALID_BIBTEX_TYPES)}.")
    year_match = re.search(r"\b(20\d{2})\b", meta.get("date", "") + " " + meta.get("venue", ""))
    year = year_match.group(1) if year_match else "2027"
    bib_authors = " and ".join(_format_bibtex_author(a) for a in authors_list)
    title = meta.get("title", "").strip()
    venue = meta.get("venue", "").strip()

    if bib_type == "misc":
        howpublished = meta.get("bibtex_howpublished", "").strip() or venue
        code_url = meta.get("code_url", "").strip()
        lines = [
            f"@misc{{{key},",
            f"  title = {{{title}}},",
            f"  author = {{{bib_authors}}},",
            f"  year = {{{year}}},",
            f"  howpublished = {{{howpublished}}}" + ("," if code_url else ""),
        ]
        if code_url:
            lines.append(f"  url = {{{code_url}}}")
        lines.append("}")
        return "\n".join(lines)

    return (
        f"@inproceedings{{{key},\n"
        f"  title = {{{title}}},\n"
        f"  author = {{{bib_authors}}},\n"
        f"  booktitle = {{{venue}}},\n"
        f"  year = {{{year}}}\n"
        f"}}"
    )


def build_research_entries(
    research_dir: Path = DEFAULT_RESEARCH_DIR,
    *,
    denylist_terms: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    extra_terms = load_local_denylist() if denylist_terms is None else denylist_terms
    entries: list[dict[str, object]] = []
    seen_slugs: set[str] = set()

    for md_path in sorted(research_dir.glob("*.md"), reverse=True):
        if md_path.name.lower() == "readme.md":
            continue
        raw = md_path.read_text(encoding="utf-8")
        assert_clean_text(
            raw,
            source=str(md_path.relative_to(ROOT) if md_path.is_relative_to(ROOT) else md_path),
            extra_terms=extra_terms,
            forbid_persona_split=True,
        )
        meta, body = parse_frontmatter(raw, source=md_path.name)
        title = meta.get("title", "").strip()
        date = meta.get("date", "").strip()
        authors_raw = meta.get("authors", "").strip()
        venue = meta.get("venue", "").strip()
        if not title or not date or not authors_raw or not venue:
            raise ValueError(
                f"{md_path.name} must define non-empty 'title', 'date', 'authors', and 'venue' frontmatter."
            )
        kind = meta.get("kind", "publication").strip().lower() or "publication"
        if kind not in VALID_KINDS:
            raise ValueError(f"Unsupported research kind {kind!r} in {md_path.name}; use 'publication' or 'exploration'.")

        slug = meta.get("slug", "").strip() or re.sub(r"[^a-z0-9]+", "-", md_path.stem.lower()).strip("-")
        if slug in seen_slugs:
            raise ValueError(f"Duplicate research slug {slug!r} in {md_path.name}.")
        seen_slugs.add(slug)

        authors_list = [a.strip() for a in authors_raw.split(",") if a.strip()]
        pdf_url = meta.get("pdf_url", "").strip()
        if pdf_url and not pdf_url.startswith(("https://", "http://", "/")):
            raise ValueError(f"Unsafe pdf_url in {md_path.name}: {pdf_url!r}")
        code_url = meta.get("code_url", "").strip()
        if code_url and not code_url.startswith(("https://", "http://")):
            raise ValueError(f"Unsafe code_url in {md_path.name}: {code_url!r}")
        workshop_url = meta.get("workshop_url", "").strip()
        if workshop_url and not workshop_url.startswith(("https://", "http://")):
            raise ValueError(f"Unsafe workshop_url in {md_path.name}: {workshop_url!r}")

        bibtex = build_bibtex(meta, authors_list)
        assert_clean_text(bibtex, source=f"{md_path.name}#bibtex", extra_terms=extra_terms)

        entries.append(
            {
                "slug": slug,
                "kind": kind,
                "title": title,
                "authors": authors_list,
                "highlight_author": meta.get("highlight_author", "Luo Wenyang").strip(),
                "venue": venue,
                "venue_short": meta.get("venue_short", venue).strip() or venue,
                "date": date,
                "status": meta.get("status", "").strip(),
                "pdf_url": pdf_url,
                "pdf_note": meta.get("pdf_note", "").strip(),
                "code_url": code_url,
                "workshop_url": workshop_url,
                "tldr": meta.get("tldr", "").strip(),
                "prompt": meta.get("prompt", "").strip(),
                "bibtex": bibtex,
                "html": render_markdown_to_html(body),
            }
        )

    entries.sort(key=lambda item: (str(item["date"]), str(item["slug"])), reverse=True)
    return entries


def write_research_bundle(
    research_dir: Path = DEFAULT_RESEARCH_DIR,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    *,
    denylist_terms: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    entries = build_research_entries(research_dir, denylist_terms=denylist_terms)
    payload = json.dumps(entries, ensure_ascii=False, indent=2)
    content = (
        "// Generated by scripts/build_research.py from research/*.md. Do not edit by hand.\n"
        f"window.EASTON_RESEARCH = {payload};\n"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(content, encoding="utf-8")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-dir", type=Path, default=DEFAULT_RESEARCH_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()
    entries = write_research_bundle(args.research_dir, args.output)
    print(f"Built {len(entries)} research entries -> {args.output}")


if __name__ == "__main__":
    main()
