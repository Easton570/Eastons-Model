---
kind: exploration
title: "Static Similarity Is Circuit-Blind: Spatial-Depth Double Dissociation and Unembedding Decomposition of Cross-Model Latent Alignment"
authors: Easton
highlight_author: Easton
venue: "Interim Technical Report · Ongoing Research Exploration (Living Draft)"
venue_short: Working Report · Representation Alignment
date: 2026.12
status: Ongoing Exploration (Living Draft)
pdf_url: https://github.com/Easton570/platos-blind-spot/releases/latest/download/platos_blind_spot_report.pdf
pdf_note:
code_url: https://github.com/Easton570/platos-blind-spot
workshop_url:
slug: platos-blind-spot
bibtex_key: easton2026circuitblind
bibtex_type: misc
bibtex_howpublished: "Technical Report (Working Draft), GitHub: Easton570/platos-blind-spot"
tldr: "An ongoing exploratory study testing whether static geometric similarity (mKNN, Linear CKA, Debiased CKA, RSA) reflects causal cross-model latent compatibility across Qwen2.5 and SmolLM2—shared as an interim technical report and open codebase under active iteration."
prompt: "Tell me about your ongoing platos-blind-spot exploration—why do static similarity metrics miss causal cross-model alignment, and what open questions are you still iterating on?"
---

## Working Status & Intent

This repository and its accompanying technical report are shared as an **interim working snapshot** of my ongoing exploration in representation convergence and cross-model latent alignment—not a finalized or peer-reviewed stage result. Both the codebase and manuscript remain under active iteration as experimental scope, ablations, and interpretations continue to evolve.

## Working Abstract

The Platonic Representation Hypothesis posits that independently trained neural models converge toward a shared relational geometry, commonly evaluated via static similarity metrics such as Mutual *k*-Nearest Neighbors (`mKNN`), Linear CKA, Debiased CKA, and Representational Similarity Analysis (`RSA`). Yet causal activation-transplantation studies (*Plato's Key*) reveal a paradox: closed-form orthogonal Procrustes rotation transfers factual keys across frozen language models at mid-layers, but collapses at `mKNN`-optimal late layers.

Across four cross-family directed pairs spanning `Qwen2.5` and `SmolLM2` in both directions and a `6x` parameter jump (`360M–0.5B` to `1.7B–3B`), this working draft documents three empirical observations:

- **Universal spatial-depth double dissociation (X-curve)**: Sweeping both the *subject token* and the *final prompt token* uncovers a conserved X-shaped handoff crossing tightly at `75.0–81.2%` depth. Mid-layer subject transfer scales up to `47.5%` before dropping to `0.0%` past ~`83%` depth alongside within-model `Self-swap`, whereas final-token transfer remains at `0.0%` through mid-layers before surging to `82.0–91.8%`.
- **Symmetric blind spot across all four static geometric metrics**: `mKNN`, Linear CKA, Debiased CKA, and `RSA` all fail symmetrically across autoregressive circuits. At the final prompt token, `15/16` pair–metric peaks yield `0.0%` causal transfer (even while Linear CKA, Debiased CKA, and `RSA` reach `0.97–0.99` on shared prompt template syntax such as *"is"*, *"by"*, or *"in"*). At the subject token, all four metrics peak too late (`71–92%` depth) on *retired semantic fossils* after downstream attention heads have already finished reading the subject—whereas within-model `Self-swap` tracks cross-model transfer closely (`rho = +0.83` to `+0.999`, `p < 1e-6`).
- **Quantitative unembedding decomposition**: Using strictly `100%` answer-disjoint splits (target answers never seen during Procrustes fitting) and a zero-hidden-state pure static unembedding rotation (`R_WU`), the draft separates pre-unembedding mid-layer entity alignment (`26.3–29.0%` on unseen answers at `3B <-> 1.7B`, while pure `R_WU` sits at the `0.0–1.6%` control floor) from late-layer final-token alignment, where hidden-state rotation generalizes to `39.5–64.0%` of strictly unseen target answers (`0.0%` controls) and exceeds pure `R_WU` by `+16.4` to `+59.7` percentage points.

## Scope, Caveats & Ongoing Iteration

The current draft is intentionally bounded to single-hop factual recall on CounterFact, base checkpoints up to `3B` parameters (`Qwen2.5-0.5B/3B` and `SmolLM2-360M/1.7B`), and closed-form orthogonal Procrustes maps along matched relative-depth diagonals—all reproducible on a free Colab T4 GPU without model training.

Active directions under continued exploration include:

1. **Scale and post-training**: Testing whether the spatial-depth double dissociation and unembedding gap persist across larger models (`7B–70B`) and post-trained (`SFT`/`RLHF`) checkpoints.
2. **Beyond single-hop recall**: Extending causal transplantation audits from single-hop factual lookup to multi-hop reasoning circuits.
3. **Cross-modal convergence**: Investigating whether similar circuit-timing blind spots appear between vision encoders and language backbones in Vision-Language Models.
