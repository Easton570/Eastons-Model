# Research Archive

Place accepted papers and technical preprints in this directory as Markdown files with frontmatter:

```markdown
---
title: Paper Title
authors: First Author, Luo Wenyang, Third Author
highlight_author: Luo Wenyang
venue: Full Conference or Workshop Name
venue_short: Short Venue Badge
date: 2027.02
status: Accepted
pdf_url:
pdf_note: Camera-ready PDF coming soon
workshop_url: https://example.org/
slug: paper-slug
bibtex_key: author2027slug
tldr: One-sentence TL;DR shown on the Research index.
prompt: Starter question handed off to the Chat tab.
---

Write the paper overview (Abstract, Methodology, Key Findings) in standard Markdown.
```

Compile `web/research-data.js` (with automatic `training.privacy_guard` scanning):

```bash
python3 scripts/build_research.py
```
