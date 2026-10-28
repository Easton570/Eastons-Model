"""Serve the chat page and FastAPI backend with one model load per process."""

import argparse
import threading
import time
import urllib.error
import urllib.request
import webbrowser

import uvicorn

from gpt2.runtime import add_model_arguments, load_runtime
from server import create_app


def open_when_ready(url: str):
    """Open the browser only after the real health check succeeds."""
    for _ in range(120):
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(.5)


def main():
    parser = argparse.ArgumentParser(description="Start the handwritten GPT-2 chat page and FastAPI service")
    add_model_arguments(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the browser when the model is ready")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    application = create_app(runtime_loader=lambda: load_runtime(args))
    local_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    if ":" in local_host:
        local_host = f"[{local_host}]"
    url = f"http://{local_host}:{args.port}"
    print(f"Chat page: {url}\nAPI documentation: {url}/docs\nPress Ctrl+C to stop the server.", flush=True)
    if args.open:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    # Use one worker without reload to avoid duplicate model allocations.
    uvicorn.run(application, host=args.host, port=args.port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
