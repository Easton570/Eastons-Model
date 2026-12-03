# Easton's Model

[![Tests](https://github.com/Easton570/Eastons-Model/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Easton570/Eastons-Model/actions/workflows/tests.yml?query=branch%3Amain)

Easton is a bilingual personal chatbot with an English FastAPI interface. It runs locally on Apple Silicon using the 4-bit Qwen3-4B-Instruct-2507 checkpoint. The default chat answers personal questions from 39 reviewed bilingual fact cards. Preview C lets you ask the fine-tuned model the same questions directly.

## Choose a branch

| Branch | What to use it for |
| --- | --- |
| [main](https://github.com/Easton570/Eastons-Model/tree/main) | Run the Easton web app, chat with the grounded assistant, or test Preview C. |
| [codex/gpt2-from-scratch](https://github.com/Easton570/Eastons-Model/tree/codex/gpt2-from-scratch) | Reproduce the original 12-block GPT-2 small, load official weights and run the handwritten text generation and training examples. |
| [codex/transformer-lab](https://github.com/Easton570/Eastons-Model/tree/codex/transformer-lab) | Explore RMSNorm, SwiGLU, RoPE and GQA, the HF-compatible LLaMA implementation, and the optimizer experiments. |

## Run the chat

Use an Apple Silicon Mac with macOS 15 or newer, Python 3.11 or newer, and at least 5 GiB of free disk space. The tested M2 configuration has 8 GB of unified memory and a 4,096-token context.

```bash
git clone --branch main https://github.com/Easton570/Eastons-Model.git
cd Eastons-Model
python3 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install -r requirements-qwen-lock.txt
.venv-qwen/bin/python download_easton.py
./start-easton.command
```

Open the [grounded chat on port 8000](http://127.0.0.1:8000/). To stop it and release its memory, run `./stop-easton.command` from another terminal. The download script verifies and reconstructs the model automatically. [Setup and runtime controls](docs/DEPLOYMENT.md) · [Web API](docs/WEB.md) · [Grounded answer evaluation](docs/GROUNDED_PERSONA.md)

## Run Persona v2 (Hybrid Memory RAG + Fine-Tuned Easton LoRA)

Persona v2 combines structured first-person memory retrieval (`persona/persona-v2`) with a cloud-trained full-linear Qwen3 LoRA (`RAFT SFT + DPO`) exported back to MLX:

```bash
# Train SFT + DPO on Colab GPU using training/colab_train_easton_v2.ipynb, then unpack on Mac:
mkdir -p adapters && unzip -o easton-persona-v2-mlx.zip -d adapters/
./start-persona.command
```

[Cloud SFT+DPO & Mac deployment guide](docs/PERSONA_V2_TRAINING.md) · [Colab training notebook](training/colab_train_easton_v2.ipynb)

## Try the legacy closed-book C preview

After installing the base model, stop any active service and run `./start-preview-c.command`. Open [Easton · Preview C on port 8011](http://127.0.0.1:8011/). The launcher uses the included C adapter and a closed-book prompt. Press Control-C in its terminal to stop it. On the paired PAWS-X development sample, C scored 79/100 and the base scored 80/100. Both scored 0/8 on the personal questions. [Full development results](docs/SEMANTIC_TRANSFER_PREVIEW.md)

## Download model assets

| Release | Contents |
| --- | --- |
| [Easton v1.0.0](https://github.com/Easton570/Eastons-Model/releases/tag/easton-v1.0.0) | Base model in three parts, tokenizer and verified download manifest. Use `download_easton.py` for setup. |
| [Preview C v1](https://github.com/Easton570/Eastons-Model/releases/tag/preview-c-v1) | Standalone ZIP with the trained LoRA adapter, its MLX configuration and setup instructions. The release includes a SHA-256 checksum. |

The FastAPI entry point is [server.py](server.py), the MLX backend is [qwen_runtime.py](qwen_runtime.py), and the browser interface is in [web/](web/). The optional handwritten backend and its compatibility tests share this checkout. For the original weights workflow and architecture experiments, use the research branches above.

[Model card](MODEL_CARD.md) · [MLX runtime guide](docs/QWEN_CHAT.md) · [Source license](LICENSE) · [Weight license](LICENSE-QWEN) · [Attribution](NOTICE.md)
