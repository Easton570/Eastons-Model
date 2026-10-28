# Deployment

The application is distributed as public source code. No paid hosting account is required to clone it, run it locally, or build its Docker image.

## Local Docker

```bash
docker build -t gpt2-from-scratch .
docker run --rm -p 127.0.0.1:7860:7860 gpt2-from-scratch
```

The image installs CPU PyTorch, downloads the official pinned checkpoint, validates its SHA-256, and runs the FastAPI application offline on container port 7860 as an unprivileged user. Startup loads the model once. The health check calls `/api/health`.

The image needs network access while building, but not for inference after startup. Allow several GB of build storage and at least 2 GB of runtime RAM; 4 GB provides headroom. Exact memory and latency depend on request length and platform.

## An existing server

Copy or clone the repository onto a Linux host that supports Docker, build the image, and run:

```bash
docker run -d --name gpt2-chat --restart unless-stopped \
  -p 127.0.0.1:7860:7860 gpt2-from-scratch
```

Point the host's HTTPS reverse proxy to `127.0.0.1:7860`. Set a response timeout long enough for CPU generation. If the platform routes directly to containers, configure its public service port as 7860 and use `/api/health` as the readiness path.

For a public installation, use host-level request size limits and rate limits appropriate to its capacity. The app rejects overlapping generation requests with HTTP 429, but does not provide user accounts or a durable job queue. It is intended as an educational demo.

## Why GitHub Pages cannot run the chat

GitHub Pages hosts static files. This project requires a running Python process and enough RAM for PyTorch plus the model. Uploading only `web/` to Pages would leave `/api/chat` without a backend.

The repository includes the complete backend and container configuration for a host of your choice. No live cloud inference deployment or paid subscription is implied by publishing this source.
