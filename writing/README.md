# Writing Archive

Place Markdown essays and working notes in this directory (for example, exported from Notion) using simple frontmatter at the top of each `.md` file:

```markdown
---
title: Your Essay Title
date: 2026.12
category: Essay
slug: your-essay-slug
summary: One-sentence overview shown in the Writing index.
prompt: A thoughtful starter question visitors can ask Easton's model after reading.
---

Write your essay body in standard Markdown (`##` headings, paragraphs, `>` quotes, lists, and fenced code blocks).
```

After adding or editing any `.md` file, rebuild `web/writing-data.js` (which also runs `training.privacy_guard` automatically):

```bash
python3 scripts/build_writing.py
```
