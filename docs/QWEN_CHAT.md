# Easton Chat on Apple Silicon

The default backend runs `mlx-community/Qwen3-4B-Instruct-2507-4bit` through MLX and the existing FastAPI page. It leaves the handwritten `gpt2/` and `llama/` model implementations, loaders, and training scripts unchanged. MLX weights cannot be loaded into those handwritten PyTorch classes directly.

## Local setup

Use an Apple Silicon Mac with a compatible macOS version and Python 3.11 or newer. The initial target is M2 with 8GB unified memory. The default setup uses 4,096 tokens of total context, one resident model, and one request at a time. Free at least 10GB of local disk space if possible; the download script enforces a 5GiB minimum before a new download. iCloud capacity does not add inference memory or replace local model storage.

From the repository directory:

```bash
python3 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install -r requirements-qwen-lock.txt
.venv-qwen/bin/python download_qwen.py
./start-qwen.command
```

Open http://127.0.0.1:8000. Double-clicking `start-qwen.command` starts the same server in Terminal. Stop a Terminal-launched server with Ctrl+C, or double-click `stop-qwen.command` to stop the recorded server and release model memory. The stop script checks both the process command and its working directory before sending a signal. The launcher binds only to the local machine and uses one worker. The launcher checks for an occupied port before loading another model. Do not use multiple Uvicorn workers or reload mode on an 8GB Mac because they can load extra model copies.

The explicitly downloaded snapshot is pinned to `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`. Files go into `models/qwen3-4b-instruct-2507-4bit`, which is ignored by Git. Downloads use the destination directory directly, avoiding a second full Hub cache copy. The downloader records the source revision in `download_manifest.json`. Startup uses local files and offline mode; it never silently downloads weights or substitutes a different model.

The lock file records the exact package versions tested for this deployment. `requirements-qwen.txt` contains the shorter direct dependency list.

The Qwen runtime uses its own environment so the research environment's PyTorch and Transformers versions remain unchanged. The runtime keeps up to 3GiB of MLX allocations resident between turns, capped by the device recommendation, to reduce idle-time paging. This is a per-process budget, not a change to macOS settings. Set `QWEN_KEEP_RESIDENT=0` to disable it. All production model loading and generation happen on one dedicated worker thread. PyTorch is not imported on the MLX path.

## Chat behavior

Personal questions use the portable reviewed-source fact layer by default. General
chat continues through MLX. See [grounded release behavior and limitations](GROUNDED_PERSONA.md).

- The web page displays the actual loaded model reported by `/api/health`.
- Qwen defaults: temperature 0.7, top-k 20, top-p 0.8, maximum 256 new tokens.
- `/api/chat` returns the existing JSON response format. `/api/chat/stream` returns newline-delimited JSON events: `delta`, then `done`, or `error`.
- `done` includes the final answer, canonical trimmed history, elapsed time, and model generation statistics. The UI streams generated text without interpreting it as HTML.
- Both EOS IDs in the checkpoint generation configuration are registered as stop tokens.
- The model's own chat template provides the role markers and assistant generation prefix. System instructions ask the model to answer in the user's language.
- The token budget includes the system prompt, chat template, history, current message, and reserved answer. Oldest complete turns are removed first. A current message that still cannot fit is rejected with HTTP 413.
- A busy model returns HTTP 429. Health checks stay responsive during inference. A disconnected stream stops at the next generation yield, and the worker releases its lock on exit.
- History is supplied per request and is not stored in a server session or on disk. A new chat clears the browser's in-memory history. Generation uses a fresh per-request KV cache, so different chats cannot share previous prompts.

The explicit `CHAT_BACKEND=gpt2` research route remains available and continues to use the original handwritten adapter. Its existing architecture/checkpoint compatibility restrictions still apply. The Easton launcher explicitly sets `CHAT_BACKEND=mlx`.

## Optional settings

```bash
QWEN_CONTEXT_LENGTH=2048 ./start-qwen.command
PORT=8001 ./start-qwen.command
QWEN_MODEL_PATH=/absolute/path/to/the/downloaded/model ./start-qwen.command
```

Only increase context after checking memory pressure. An external SSD can hold the model, but does not increase unified memory. Keep an actively used model downloaded locally rather than as an iCloud placeholder.

## Verification

The API and prompt-budget tests do not need the actual checkpoint:

```bash
.venv-qwen/bin/python -m pytest tests/test_server.py tests/test_qwen_server.py tests/test_qwen_runtime.py tests/test_frontend.py -q
node --test tests/test_chat_stream.cjs
```

Use the original research environment for the full PyTorch test suite. Original GPT-2 parity tests now use the preserved baseline in `legacy/gpt2_model.py`. A separate test verifies that the experimental RMSNorm/SwiGLU/RoPE/GQA model rejects incompatible GPT-2 weights.

Unit tests and code review are not a substitute for loading the real weights. Validate at least one English reply, one Chinese reply, and a follow-up referencing earlier context before considering local deployment complete.
