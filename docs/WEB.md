# Chat interface and FastAPI

The browser sends messages to `POST /api/chat`. FastAPI validates the request and calls `chat.reply`, which formats the conversation, invokes the handwritten tokenizer, and runs autoregressive generation through the handwritten GPT model.

The frontend and API share the same server origin. No frontend build step, external inference API, or database is required.

## Start

```bash
python download_model.py
python serve.py --offline --open
```

Visit http://127.0.0.1:8000. Press Enter to send or Shift+Enter for a new line. New chat clears the page's history. Model readiness, errors, retry controls, accessible labels, and all default interface copy are English. User input and model output are rendered unchanged.

## Health check

```bash
curl http://127.0.0.1:8000/api/health
```

A ready GPT-2 small instance returns:

```json
{"status":"ready","model":"GPT-2 small","device":"cpu","parameters":124439808}
```

The device varies with the selected runtime.

## Chat request

```bash
curl http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Hello!","history":[],"temperature":0.8,"top_k":50,"max_new_tokens":64,"do_sample":true}'
```

The response contains `reply`, `history`, and `elapsed_ms`. For the next turn, send the returned `history` unchanged alongside the new message. History entries have the form `{"user":"...","assistant":"..."}`.

Validation limits: 4,000 characters per user message, 32 history turns, 8,000 characters per historical assistant reply, 128 generated tokens, temperature between 0 and 2, and top-k between 0 and 50,257. Unknown fields, invalid types, blank messages, and non-finite numbers produce HTTP 422.

The model loads once during application startup. PyTorch work runs in a thread to keep the event loop responsive. A lock permits one inference at a time; busy requests receive HTTP 429. Model files are not served by the static file mount.

## Verification

With the server running:

```bash
python verify_web.py --url http://127.0.0.1:8000
```

This checks static files, health, two real inference turns, input validation, and model-file isolation. The report is saved locally under `reports/`. The interactive API documentation at `/docs` loads Swagger assets from a public CDN.

## Configuration

```bash
python serve.py --offline --device cpu --port 8001
python serve.py --model /path/to/model --offline
```

Model directories require `config.json`, `model.safetensors`, `vocab.json`, and `merges.txt`. Use one worker to avoid loading duplicate model instances. The app does not log chat request bodies or persist conversations; hosting infrastructure may have its own access logging.

References: [FastAPI lifecycle](https://fastapi.tiangolo.com/advanced/events/), [static files](https://fastapi.tiangolo.com/tutorial/static-files/).
