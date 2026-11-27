# GPT-2 From Scratch

[![GPT-2 tests](https://github.com/Easton570/Eastons-Model/actions/workflows/tests.yml/badge.svg?branch=codex%2Fgpt2-from-scratch)](https://github.com/Easton570/Eastons-Model/actions/workflows/tests.yml?query=branch%3Acodex%2Fgpt2-from-scratch)

This branch preserves the original GPT-2 small reproduction and its FastAPI demo. The [Easton chat application](https://github.com/Easton570/Eastons-Model/tree/main) and [modern transformer experiments](https://github.com/Easton570/Eastons-Model/tree/codex/transformer-lab) have separate branches.

A handwritten PyTorch implementation of GPT-2 small, connected to a minimal English chat interface through FastAPI. The model runs with real official pretrained weights: **12 Transformer blocks and 124,439,808 unique parameters**.

The tokenizer, model forward pass, weight mapping, and autoregressive generation are implemented here. Hugging Face supplies the checkpoint files; Transformers is used only for independent verification.

## Quick start

Use Python 3.10 or newer. Python 3.11 is used by CI and the Docker image.

```bash
git clone --single-branch --branch codex/gpt2-from-scratch https://github.com/Easton570/Eastons-Model.git gpt2-from-scratch
cd gpt2-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-web.txt
python download_model.py
python serve.py --offline --open
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

Open **http://127.0.0.1:8000**. API documentation is available at **http://127.0.0.1:8000/docs**. Stop the server with Ctrl+C. After setup, macOS users can also double-click `start-web.command`.

The initial download includes approximately 548 MB of model weights. The download script pins the upstream revision and validates the weight file's SHA-256. No API key is required for the public checkpoint. Later runs with `--offline` use local files.

The repository is the public source distribution. It does not require a paid hosting service. A local server or a separately provisioned Python host is needed for inference; GitHub Pages cannot execute this FastAPI/PyTorch backend.

## What is implemented

- Byte-level BPE tokenizer with the official vocabulary and merge order.
- Token and position embeddings; 12 pre-normalized Transformer blocks; causal multi-head attention; residual connections; layer normalization; feed-forward layers; GPT-2 GELU; tied input/output weights.
- Strict mapping from official safetensors or Hugging Face state dictionaries, including all Conv1D-to-Linear transposes.
- Autoregressive sampling, temperature, top-k filtering, greedy decoding, EOS handling, and sliding context.
- Multi-turn text prompts and conversation history trimming.
- Next-token training, AdamW, learning-rate scheduling, validation, gradient clipping, checkpoints, safe interruption, and exact resume.
- FastAPI request validation, model lifecycle management, serialized inference, and an English chat page.

## Model architecture

| Component | GPT-2 small |
| --- | --- |
| Transformer blocks | 12 |
| Hidden dimension | 768 |
| Attention heads | 12 |
| Feed-forward dimension | 3,072 |
| Context window | 1,024 tokens |
| Vocabulary | 50,257 tokens |
| Unique parameters | 124,439,808 |
| EOS token ID | 50,256 |

`GPT.forward(input_ids)` returns logits with shape `[batch, sequence, vocabulary]`. The output projection shares the token embedding parameter. The implementation recomputes the active context on each generation step; it does not implement a KV cache.

## Command-line use

```bash
python chat.py --offline
python generate.py --offline --prompt "The capital of France is" --greedy --max-new-tokens 32
python generate.py --offline --prompt "Once upon a time" --temperature 0.8 --top-k 50
```

In chat, `/reset` clears history and `/exit` quits. `--device auto` selects CUDA, then MPS, then CPU. Use `--device cpu` to force CPU execution.

`--temperature 0` or `--greedy` uses argmax. `--top-k 0` leaves the full vocabulary available. EOS stops generation. Context overflow drops older tokens and recomputes absolute positions.

## Training and verification

Install the additional reference and test dependencies:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python verify.py --offline
python verify_training.py
```

The unit suite checks causality, tied weights, complete weight mapping against independently constructed Hugging Face models, Unicode tokenization, sampling, EOS, training state, API validation, history isolation, concurrency, and English interface text. It needs no pretrained checkpoint or network access.

`verify.py` uses the real checkpoint to compare full logits, all-position argmax predictions, tokenizer outputs, and greedy generation with Transformers. `verify_training.py` checks bitwise equality between uninterrupted training and interrupted/resumed training, including optimizer and RNG state. Both write local reports under `reports/`.

For a small training exercise:

```bash
python train.py --offline --tiny --data examples/tiny_corpus.txt \
  --steps 20 --warmup-steps 0 --block-size 32 --batch-size 1 \
  --eval-every 5 --eval-batches 2 --save-every 5 \
  --output checkpoints/tiny.pt
```

Omit `--tiny` to fine-tune the pretrained model. `--from-scratch` randomly initializes full GPT-2 small. Resume with `--resume checkpoints/tiny.pt` using the original data, total step count, and training settings; use `--checkpoint` for a new optimizer schedule. This project provides a working training loop, not a reproduction of full WebText pretraining.

## Run with Docker

```bash
docker build -t gpt2-from-scratch .
docker run --rm -p 127.0.0.1:7860:7860 gpt2-from-scratch
```

Open **http://127.0.0.1:7860**. The build downloads and verifies the fixed checkpoint; the container runs offline as a non-root user. It uses CPU inference and one server worker. Allow several GB of disk space and at least 2 GB of RAM; 4 GB provides more comfortable headroom. See [deployment notes](docs/DEPLOYMENT.md).

## Project map

| Path | Responsibility |
| --- | --- |
| `gpt2/model.py` | Handwritten architecture and 12-block stack |
| `gpt2/pretrained.py` | Configuration, downloads, strict parameter mapping |
| `gpt2/tokenizer.py` | Byte-level BPE |
| `gpt2/generation.py` | Autoregressive decoding |
| `gpt2/runtime.py` | Shared device and checkpoint loading |
| `chat.py`, `generate.py` | Chat and completion entry points |
| `train.py` | Training and checkpoint recovery |
| `server.py`, `serve.py` | FastAPI application and server launcher |
| `web/` | English HTML, CSS, and JavaScript chat interface |
| `download_model.py` | Pinned checkpoint download and checksum verification |
| `tests/`, `verify*.py` | Unit, reference, training, and HTTP checks |

The four standalone learning scripts (`Transformer Block + Stack.py`, `Multi-Head Attention.py`, `Loading pretrained weights.py`, and `Text Generation.py`) remain runnable entry points into the shared implementation.

## What to expect from the chat

Original GPT-2 is a base text-completion model trained mainly on English. It has not been instruction-tuned for modern assistant behavior. Replies may repeat, drift off topic, invent facts, or end immediately. The chat page verifies that the handwritten model is connected to the backend; it does not upgrade the pretrained model's conversational ability.

The server keeps one model instance but does not store chat sessions. Each request includes its own history, and refreshing the page starts a new conversation. A second request during inference receives HTTP 429 and can be retried. The UI renders a completed response after generation; it does not simulate token streaming.

## License and references

Source code: [MIT](LICENSE). Model files and dependencies retain their upstream licenses; see [NOTICE.md](NOTICE.md).

- [Original OpenAI GPT-2 implementation](https://github.com/openai/gpt-2)
- [Official pretrained checkpoint](https://huggingface.co/openai-community/gpt2)
- [FastAPI integration and API examples](docs/WEB.md)
