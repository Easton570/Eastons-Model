# Easton's Model

[![Tests](https://github.com/Easton570/Eastons-Model/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Easton570/Eastons-Model/actions/workflows/tests.yml?query=branch%3Amain)

Minimalist academic personal website (`Chat` · `Research` · `Writing`) and on-device bilingual AI counterpart running on Apple Silicon via MLX (`Qwen3-4B-Instruct-2507` 4-bit + **Easton Persona v2** hybrid memory retrieval + full-projection `RAFT SFT + DPO` LoRA).

## Branches

| Branch | Purpose |
| --- | --- |
| [`main`](https://github.com/Easton570/Eastons-Model/tree/main) | Academic personal homepage (`web/`, `research/`, `writing/`), FastAPI + MLX streaming runtime, and Cloud `RAFT SFT + DPO` → MLX post-training pipeline. |
| [`codex/gpt2-from-scratch`](https://github.com/Easton570/Eastons-Model/tree/codex/gpt2-from-scratch) | Handwritten 12-layer GPT-2 small implementation, weight loading, text generation, and checkpointed training loop. |
| [`codex/transformer-lab`](https://github.com/Easton570/Eastons-Model/tree/codex/transformer-lab) | From-scratch `RMSNorm`, `SwiGLU`, `RoPE`, `GQA`, LLaMA architecture blocks, and optimizer experiments. |

## Repository Structure

```text
├── server.py                 # Single-worker FastAPI NDJSON streaming server
├── qwen_runtime.py           # 4,096-token MLX runtime & LoRA tensor validator
├── persona_rag.py            # Hybrid BM25 + TF-IDF n-gram memory & guardrail engine
├── persona/persona-v2/       # SHA-256-verified bilingual personal memories & system prompt
├── web/                      # Pure-English minimalist academic frontend (Chat · Research · Writing)
├── research/                 # Markdown paper entries compiled to web/research-data.js
├── writing/                  # Markdown essays & working notes compiled to web/writing-data.js
├── scripts/                  # Content compilers & verified GitHub Release weight downloader
├── training/                 # Cloud GPU RAFT SFT + DPO pipeline, privacy guard & PEFT→MLX exporter
└── eval/                     # Held-out retrieval, factual grounding & zero-leakage acceptance suite
```

## Quick Start (Apple Silicon Mac, 8 GB+ Unified Memory)

```zsh
git clone --branch main https://github.com/Easton570/Eastons-Model.git
cd Eastons-Model
python3 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install -r requirements-qwen.txt
.venv-qwen/bin/python scripts/download_weights.py
./start-persona.command
```

Open `http://127.0.0.1:8000/` in your browser. To pull the latest `main` memories/code and cleanly restart in one step, run `./start-persona.command --sync` (or `./start-persona.command --restart` to restart locally, `./stop-persona.command` to free unified memory). While the server is running, verified updates to `persona/persona-v2/` (via `git pull` or `python3 persona_rag.py --seal`) hot-reload automatically on the next request without reloading the 4-bit MLX weights.

## Post-Training & Content Iteration

- **Live Website (Auto-Deployed)**: [`https://easton570.github.io/Eastons-Model/`](https://easton570.github.io/Eastons-Model/) — automatically rebuilt and published by [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main`.
- **Update Research or Writing Anytime**: Edit or add Markdown files in [`research/`](research/README.md) or [`writing/`](writing/README.md) (or edit `web/index.html` for bio/copy), then run one command locally (with automatic `training.privacy_guard` verification) and push to `main`:

```zsh
python3 scripts/build_site.py --sync-web
```

- **Connect a Live Cloud/Tunneled Model Later (Zero Code Edits)**: Set the GitHub Actions repository variable `EASTON_API_BASE` (Settings → Secrets and variables → Actions → Variables) to your API origin (e.g. `https://api.yourdomain.com`) and re-run the **Deploy Personal Site** workflow; on the backend server set `EASTON_CORS_ORIGINS=https://easton570.github.io`.
- **Cloud SFT + DPO → Mac MLX Adapter**: Train on a Colab GPU using [`training/colab_train_easton_v2.ipynb`](training/colab_train_easton_v2.ipynb) (see [`docs/PERSONA_V2_TRAINING.md`](docs/PERSONA_V2_TRAINING.md)), unpack `easton-persona-v2-mlx.zip` into `adapters/`, and run `./start-persona.command`.

[Live Site](https://easton570.github.io/Eastons-Model/) · [Model Card](MODEL_CARD.md) · [Training Guide](docs/PERSONA_V2_TRAINING.md) · [Source License](LICENSE) · [Weight License](LICENSE-QWEN) · [Attribution](NOTICE.md)
