"""Compile Markdown essays in writing/ into web/writing-data.js with privacy checks."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.privacy_guard import assert_clean_text, load_local_denylist


DEFAULT_WRITING_DIR = ROOT / "writing"
DEFAULT_OUTPUT_FILE = ROOT / "web" / "writing-data.js"

INLINE_TOKEN_RE = re.compile(
    r"(`[^`\n]+`)"
    r"|(\[[^\]\n]+\]\([^\)\s]+\))"
    r"|(\*\*[^*\n]+\*\*)"
    r"|(\*[^*\n]+\*)"
)


def parse_frontmatter(raw: str, *, source: str = "<markdown>") -> tuple[dict[str, str], str]:
    """Parse YAML-style scalar frontmatter delimited by ``---`` lines."""
    lines = raw.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{source} must begin with '---' frontmatter.")
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"{source} is missing closing '---' frontmatter delimiter.")

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise ValueError(f"Invalid frontmatter line in {source}: {line!r}")
        key, value = stripped.split(":", 1)
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1]
        meta[key.strip()] = cleaned

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _render_inline(text: str) -> str:
    parts: list[str] = []
    cursor = 0
    for match in INLINE_TOKEN_RE.finditer(text):
        if match.start() > cursor:
            parts.append(html.escape(text[cursor : match.start()]))
        token = match.group(0)
        if token.startswith("`") and token.endswith("`"):
            parts.append(f"<code>{html.escape(token[1:-1])}</code>")
        elif token.startswith("["):
            bracket_end = token.index("](")
            label = token[1:bracket_end]
            href = token[bracket_end + 2 : -1].strip()
            if href.startswith(("https://", "http://", "#", "/")):
                safe_href = html.escape(href, quote=True)
                attrs = ' target="_blank" rel="noopener noreferrer"' if href.startswith(("https://", "http://")) else ""
                parts.append(f'<a href="{safe_href}"{attrs}>{_render_inline(label)}</a>')
            else:
                parts.append(html.escape(token))
        elif token.startswith("**") and token.endswith("**"):
            parts.append(f"<strong>{_render_inline(token[2:-2])}</strong>")
        elif token.startswith("*") and token.endswith("*"):
            parts.append(f"<em>{_render_inline(token[1:-1])}</em>")
        cursor = match.end()
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return "".join(parts)


def render_markdown_to_html(markdown_text: str) -> str:
    """Render clean academic Markdown subsets to safe semantic HTML."""
    lines = markdown_text.replace("\r\n", "\n").split("\n")
    blocks: list[str] = []
    idx = 0
    total = len(lines)

    while idx < total:
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            idx += 1
            while idx < total and not lines[idx].strip().startswith("```"):
                code_lines.append(lines[idx])
                idx += 1
            if idx < total:
                idx += 1
            class_attr = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
            blocks.append(f"<pre><code{class_attr}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        if stripped.startswith("### "):
            blocks.append(f"<h4>{_render_inline(stripped[4:].strip())}</h4>")
            idx += 1
            continue

        if stripped.startswith("## "):
            blocks.append(f"<h3>{_render_inline(stripped[3:].strip())}</h3>")
            idx += 1
            continue

        if stripped.startswith("# "):
            blocks.append(f"<h3>{_render_inline(stripped[2:].strip())}</h3>")
            idx += 1
            continue

        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while idx < total and lines[idx].strip().startswith(">"):
                quote_lines.append(lines[idx].strip()[1:].strip())
                idx += 1
            quote_text = " ".join(part for part in quote_lines if part)
            blocks.append(f"<blockquote><p>{_render_inline(quote_text)}</p></blockquote>")
            continue

        if re.match(r"^[-*]\s+", stripped):
            items: list[str] = []
            while idx < total and re.match(r"^[-*]\s+", lines[idx].strip()):
                item_text = re.sub(r"^[-*]\s+", "", lines[idx].strip())
                items.append(f"<li>{_render_inline(item_text)}</li>")
                idx += 1
            blocks.append(f"<ul>{''.join(items)}</ul>")
            continue

        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while idx < total and re.match(r"^\d+\.\s+", lines[idx].strip()):
                item_text = re.sub(r"^\d+\.\s+", "", lines[idx].strip())
                items.append(f"<li>{_render_inline(item_text)}</li>")
                idx += 1
            blocks.append(f"<ol>{''.join(items)}</ol>")
            continue

        paragraph_lines: list[str] = []
        while idx < total:
            candidate = lines[idx].strip()
            if (
                not candidate
                or candidate.startswith(("```", "#", ">"))
                or re.match(r"^[-*]\s+", candidate)
                or re.match(r"^\d+\.\s+", candidate)
            ):
                break
            paragraph_lines.append(candidate)
            idx += 1
        blocks.append(f"<p>{_render_inline(' '.join(paragraph_lines))}</p>")

    return "\n".join(blocks)


def estimate_reading_minutes(markdown_text: str) -> int:
    words = len(re.findall(r"[A-Za-z0-9_'-]+", markdown_text))
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", markdown_text))
    effective_words = words + (cjk_chars / 2.0)
    return max(1, int(math.ceil(effective_words / 210.0)))


def build_writing_entries(
    writing_dir: Path = DEFAULT_WRITING_DIR,
    *,
    denylist_terms: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    extra_terms = load_local_denylist() if denylist_terms is None else denylist_terms
    entries: list[dict[str, object]] = []
    seen_slugs: set[str] = set()

    for md_path in sorted(writing_dir.glob("*.md"), reverse=True):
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
        if not title or not date:
            raise ValueError(f"{md_path.name} must define non-empty 'title' and 'date' frontmatter.")
        slug = meta.get("slug", "").strip() or re.sub(r"[^a-z0-9]+", "-", md_path.stem.lower()).strip("-")
        if slug in seen_slugs:
            raise ValueError(f"Duplicate writing slug {slug!r} in {md_path.name}.")
        seen_slugs.add(slug)
        entries.append(
            {
                "slug": slug,
                "title": title,
                "date": date,
                "category": meta.get("category", "Note").strip() or "Note",
                "summary": meta.get("summary", "").strip(),
                "prompt": meta.get("prompt", "").strip(),
                "reading_minutes": estimate_reading_minutes(body),
                "html": render_markdown_to_html(body),
            }
        )

    entries.sort(key=lambda item: (str(item["date"]), str(item["slug"])), reverse=True)
    return entries


def write_writing_bundle(
    writing_dir: Path = DEFAULT_WRITING_DIR,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    *,
    denylist_terms: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    entries = build_writing_entries(writing_dir, denylist_terms=denylist_terms)
    payload = json.dumps(entries, ensure_ascii=False, indent=2)
    content = (
        "// Generated by scripts/build_writing.py from writing/*.md. Do not edit by hand.\n"
        f"window.EASTON_WRITING = {payload};\n"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(content, encoding="utf-8")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writing-dir", type=Path, default=DEFAULT_WRITING_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()
    entries = write_writing_bundle(args.writing_dir, args.output)
    print(f"Built {len(entries)} writing entries -> {args.output}")


if __name__ == "__main__":
    main()
