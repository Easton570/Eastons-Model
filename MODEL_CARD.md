# Easton Model Card

Easton is the personal AI counterpart and academic homepage runtime maintained in **Easton's Model**. It pairs the 4-bit MLX quantization of **Qwen3-4B-Instruct-2507** with **Easton Persona v2**—a hybrid structured bilingual memory engine (`persona/persona-v2`) and an optional full-projection `RAFT SFT + DPO` LoRA adapter exported from PEFT to Apple Silicon MLX.

## Source and License

- Base model: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Quantized checkpoint: https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit
- Pinned source revision: `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`
- Weight license: Apache License 2.0 (`LICENSE-QWEN`)

## Intended Use

Interactive bilingual (English and Chinese) dialogue on Apple Silicon through the FastAPI + Vanilla JS interface (`server.py`, `qwen_runtime.py`, `web/`). The default configuration targets an 8 GB M2 Mac with a deterministic `4,096`-token context budget and single-worker streaming generation.

## Personalization and Epistemic Guardrails

- **Structured Memory Retrieval (`EASTON_FACT_MODE=persona_rag`)**: `persona_rag.py` validates SHA-256 checksums in `persona/persona-v2/manifest.json` at startup and retrieves relevant first-person atomic memories alongside linked negative boundaries and privacy guardrails, while routing general technical or creative prompts cleanly without biographical distractors.
- **Post-Training (`training/`)**: Two-stage cloud post-training (`RAFT SFT` across all 7 attention/MLP projections + anti-hallucination `DPO`) aligns first-person voice, distractor filtering, and honest refusal of unrecorded or private details.
- **Disclosure**: The web interface states explicitly that replies are automated model outputs rather than live messages from the creator.

## Distribution

[Easton v1.0.0](https://github.com/Easton570/Eastons-Model/releases/tag/easton-v1.0.0) distributes the quantized base checkpoint in verified `< 2 GiB` parts reconstructed via `scripts/download_weights.py` with SHA-256 verification.

## Limitations

4-bit quantization and a 4B parameter budget can still produce reasoning errors, omissions, or imperfect phrasing on open-ended prompts. Outputs should not be treated as live commitments or independently verified advice in consequential decisions.
