---
title: Notes on Building an On-Device Personal Counterpart
date: 2026.11
category: Technical Note
slug: on-device-personal-counterpart
summary: Lessons from pairing structured personal memory with RAFT SFT and anti-hallucination DPO for a 4-bit Qwen3-4B runtime on 8GB Apple Silicon.
prompt: How does Easton's Model combine structured memory retrieval with SFT and DPO so a 4B model avoids hallucinating personal facts?
---

Most personal websites are static archives: a short biography, a list of links, and occasional essays frozen at the moment they were published. While building `Easton's Model`, I wanted to explore whether a small open-weight language model could serve as an honest, first-person counterpart—one that carries my voice, technical context, and boundaries while running comfortably on an 8GB M2 Mac.

Getting a 4-billion-parameter model to speak naturally in the first person without inventing biographical details turned out to be a much sharper systems problem than simply running LoRA on a few dozen Q&A pairs.

## From Scratch Primitives to 8GB Unified Memory

The repository began from first principles: implementing a 12-layer GPT-2 architecture and modern Transformer building blocks—`RMSNorm`, `SwiGLU`, `RoPE`, `GQA`, and LLaMA-style blocks—from scratch with checkpointing and exact training resumption. Writing every tensor path by hand makes a useful distinction unmistakable: reproducing Transformer architectures and post-training adapters is fundamentally different from pretraining a modern multilingual foundation checkpoint from scratch.

For the interactive runtime on Apple Silicon, the system runs 4-bit quantized `Qwen3-4B-Instruct-2507` on MLX behind a single-worker FastAPI streaming server. Within an 8GB unified-memory envelope, prompt management has to be deterministic: conversation history is trimmed strictly against a `4,096`-token context budget so generation always retains dedicated headroom.

## Why Naive Closed-Book Fine-Tuning Fails

An early closed-book LoRA experiment exposed three classic failure modes of small personalized models:

1. **Severe underfitting of voice**: updating only a handful of top attention projections for a few dozen steps barely shifts how a pretrained assistant frames identity.
2. **First- and third-person drift**: without consistent framing, an assistant slips awkwardly between speaking *as* me ("I studied...") and speaking *about* me ("Please verify with Easton directly").
3. **Confident fabrication under false premises**: when asked leading questions—about unrecorded quantitative metrics, degrees I do not hold, or private workplace identifiers—a standard helpfulness-tuned model tends to guess or comply rather than hold an epistemic boundary.

## Fast Memory Meets Slow Weights

The v2 architecture separates **what I know** from **how I think and speak**:

> Facts change at the speed of a markdown file; voice, epistemic discipline, and refusal posture belong in the weights.

- **Structured Memory Retrieval (Fast Layer)**: A lightweight hybrid lexical and n-gram retrieval engine selects atomic personal memories—paired automatically with linked negative boundaries and confidentiality guardrails—whenever a turn touches my biography, while routing general coding or creative prompts cleanly out of personal memory.
- **RAFT SFT + Anti-Hallucination DPO (Slow Layer)**: Cloud post-training applies full-projection LoRA across attention and MLP layers using Retrieval-Augmented Fine-Tuning (teaching the model to synthesize relevant memories while ignoring distractors), followed by Direct Preference Optimization contrasting honest first-person boundaries against fabricated metrics, false-premise compliance, and third-person disclaimers.

The trained PEFT adapter is then transposed and rescaled directly into Apple MLX tensor format, bringing cloud post-training back onto local silicon with zero runtime dependency on PyTorch.
