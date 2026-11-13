# Easton Web Interface

Start `start-easton.command` and open http://127.0.0.1:8000. The interface is English by default; model replies follow the requested language. `New chat` clears the in-memory browser conversation.

The page obtains the current model identity and defaults from `GET /api/health`. It sends the canonical conversation history returned by the preceding response, using `POST /api/chat/stream` for MLX and `POST /api/chat` for an explicitly selected legacy adapter.

Streaming uses newline-delimited JSON. Text deltas are rendered with `textContent`; a final `done` event commits the returned history. Errors and interrupted streams preserve a retryable user message rather than committing incomplete conversation state.

The server trims the oldest complete turns when the token budget is exceeded. It reserves output space and rejects an oversized current message with HTTP 413. Invalid inputs return HTTP 422; simultaneous generation returns HTTP 429. Health checks remain responsive.

Model parameters and tokenizer files are not exposed through the web static-file route. The local service binds to `127.0.0.1` by default. It does not include public-server authentication, persistent chat storage, RAG, or model fine-tuning.

See [deployment instructions](DEPLOYMENT.md) and [the root README](../README.md) for setup and controls.
