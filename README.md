# Easton's Model

[![Tests](https://github.com/Easton570/Eastons-Model/actions/workflows/tests.yml/badge.svg)](https://github.com/Easton570/Eastons-Model/actions/workflows/tests.yml)

**Easton** is an AI digital counterpart grounded in its creator's personal profile, with an English FastAPI chat interface, streaming replies, and support for English and Chinese. It speaks in first person about the documented background while identifying itself as an AI representation. The default backend runs on Apple Silicon using MLX.

Easton uses **Qwen3-4B-Instruct-2507, quantized to 4 bits** by MLX Community. The pretrained tensors are unchanged: Easton is the application and assistant identity, not a claim of newly trained foundation-model weights. See the [model card](MODEL_CARD.md) and [attribution](NOTICE.md).

## Try the latest adapter in your browser

**Preview C** runs the grouped-counterfactual LoRA on the local Mac. After installing the dependencies and base weights below, run `./start-preview-c.command` and open [the preview chat](http://127.0.0.1:8011/). Stop any existing Easton server first on an 8 GB Mac. The page identifies itself as **Preview C**; personal questions go directly to the adapted model. Press Control-C in the preview terminal to release its memory. See the [development results](docs/SEMANTIC_TRANSFER_PREVIEW.md) and [portable adapter files](previews/semantic-transfer-c).

## Download and run

Requirements: an Apple Silicon Mac, macOS 15 or newer, Python 3.11 or newer, and sufficient local storage. The tested configuration is M2 with 8GB unified memory. Start with at least 5GiB of free storage; 10GiB or more is more comfortable.

```bash
git clone https://github.com/Easton570/Eastons-Model.git
cd Eastons-Model
python3 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install -r requirements-qwen-lock.txt
.venv-qwen/bin/python download_easton.py
./start-easton.command
```

Open **http://127.0.0.1:8000/**. On subsequent runs, double-click `start-easton.command`. Use `stop-easton.command` to stop the recorded server and release model memory. Existing `start-qwen.command` and `stop-qwen.command` remain compatible aliases/implementation entries.

The [Easton v1.0.0 release](https://github.com/Easton570/Eastons-Model/releases/tag/easton-v1.0.0) contains the actual quantized weights, tokenizer, configuration, manifest, and license. Because the weight file exceeds GitHub's individual asset limit, the file is split into smaller release assets. The downloader automatically reconstructs and verifies it; no manual concatenation or paid LFS storage is required. The source tree contains the downloader and model card, while large weights are published as release assets.

For the pinned upstream download instead, run `.venv-qwen/bin/python download_qwen.py`. Both downloaders target the same local directory and the same model tensors. Already installed weights can be reused. Server startup is offline and never silently downloads or substitutes a model.

## What runs locally

- One resident 4-bit model, one inference worker, and a 4,096-token total context budget.
- Grounded personal answers from 39 bilingual cards; general chat uses the unchanged base model. No fine-tuning adapter is active by default.
- Temperature 0.7, top-k 20, top-p 0.8, and at most 256 new tokens by default.
- The model's chat template and both official EOS IDs.
- Complete old turns are removed when necessary to reserve room for the answer.
- A 3GiB MLX residency budget reduces delays between turns; set `QWEN_KEEP_RESIDENT=0` to disable it.
- `/api/health`, JSON `/api/chat`, streaming `/api/chat/stream`, and `/docs`.
- Conversation history lives in the browser and is supplied with each request; no server-side conversation archive is written.

Earlier prompt-only measurements on the project M2/8GB machine with short prompts: roughly 0.3–0.6 seconds to first visible text and 29–31 generated tokens/second after residency tuning. Longer histories and other applications can affect performance. These are local measurements, not a general benchmark guarantee.

This MLX backend requires macOS and Apple Silicon. The archived GPT-2 Dockerfile is historical; it is not an Easton deployment image. Publishing this repository and its release does not create an always-on public inference server.

## Personal answers and release status

The default `grounded` mode selects complete Chinese or English clauses from
[39 reviewed-source cards](persona/grounded-release-v1/cards.json). It separates
confirmed facts, confirmed negatives, unknown details, withheld information, and
opinions. The language model does not rewrite personal answers. General chat uses
a separate operating prompt and the unchanged quantized model. Browser messages
cannot replace the system prompt or add approved personal facts.

The default grounded service is experimental. Its
160-answer development review found supported personal claims in all 135 personal
replies, but 22 of those replies had relevance, scope, format, or completeness
defects. Of 25 general replies, 10 failed the ability/completion review; two had
identified technical factual errors. Categories overlap. The overall semantic
acceptance gate remains unmet. That review used the base model. See [release evidence and limitations](docs/GROUNDED_PERSONA.md).

The portable bundle verifies its file hashes at startup and works without private
training files. The optional C preview includes its own adapter and an aggregate
development report. Owner documents, private QA datasets, and raw evaluation logs stay local. The contact and social-profile
cards withhold the personal email address in the public bundle. Hash checks establish
bundle integrity, not answer correctness. Conversation history is not persistent
memory, and generated opinions are not automatically the creator's confirmed views.

To disable the fact layer, stop the server and run
`EASTON_FACT_MODE=off ./start-easton.command`. This serves general chat with the
same public general-discussion prompt. The older owner-local persona file is
preserved but is not distributed or selected by this release. The default
grounded mode rejects adapter or custom-prompt overrides.

## Research code retained

The project began as a handwritten GPT-2 reproduction. Its educational work remains available:

| Path | Purpose |
| --- | --- |
| `legacy/gpt2_model.py` | Original GPT-2 architecture, retained for reference parity tests |
| `gpt2/` | Experimental handwritten RMSNorm, SwiGLU, RoPE, and GQA model |
| `llama/` | Handwritten HF-compatible LLaMA assembly and loader |
| `train.py`, `experiments/` | Training, AdamW scheduling, and optimizer comparisons |
| `qwen_runtime.py` | Current Easton MLX backend; upstream identity kept explicit |
| `server.py`, `web/` | Default Easton FastAPI application and English chat page |

The experimental GPT architecture cannot accept the original GPT-2 checkpoint. Its tests verify that rejection; original GPT-2 mapping tests use the preserved baseline. The original walkthrough is in [historical documentation](docs/GPT2_LEGACY.md); LLaMA details are in [the LLaMA guide](docs/LLAMA.md).

## Verification

```bash
.venv-qwen/bin/python -m pytest tests/test_server.py tests/test_qwen_server.py tests/test_qwen_runtime.py tests/test_grounded_release.py tests/test_grounded_runtime.py tests/test_frontend.py tests/test_release_weights.py -q
node --test tests/test_chat_stream.cjs
.venv-qwen/bin/python verify_qwen.py
```

The last command checks a running server with real weights. For all research tests, use a separate environment with `requirements-dev.txt`; the MLX environment intentionally omits PyTorch. CI runs the CPU research/API tests and JavaScript streaming tests without downloading pretrained weights.

Project source: MIT. Qwen-derived weights and tokenizer assets: Apache 2.0. See [LICENSE](LICENSE), [LICENSE-QWEN](LICENSE-QWEN), and [NOTICE.md](NOTICE.md).
