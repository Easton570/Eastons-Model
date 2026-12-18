# Research Archive

Place accepted papers (`kind: publication`) and ongoing exploratory working reports (`kind: exploration`) in this directory as Markdown files with frontmatter:

```markdown
---
kind: publication # or 'exploration' for living working reports
title: Paper or Working Report Title
authors: First Author, Luo Wenyang
highlight_author: Luo Wenyang
venue: Full Venue Name or Interim Technical Report Label
venue_short: Short Badge Label
date: 2027.02
status: Accepted
pdf_url: https://example.org/report.pdf
pdf_note:
code_url: https://github.com/Easton570/repo-name
workshop_url:
slug: entry-slug
bibtex_key: easton2026slug
bibtex_type: inproceedings # or 'misc'
bibtex_howpublished:
tldr: One-sentence TL;DR shown on the Research index.
prompt: Starter question handed off to the Chat tab.
---

Write the overview (Abstract, Methodology, Key Findings, or Open Questions) in standard Markdown.
```

Compile `web/research-data.js` (with automatic `training.privacy_guard` scanning):

```bash
python3 scripts/build_research.py
```
