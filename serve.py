"""Start the Easton FastAPI service with the configured local model."""

import argparse
import threading
import time
import urllib.error
import urllib.request
import webbrowser

import uvicorn
from server import create_app


def open_when_ready(url):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the chat page when ready")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    local_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    if ":" in local_host:
        local_host = f"[{local_host}]"
    url = f"http://{local_host}:{args.port}"
    print(f"Easton chat: {url}\nAPI documentation: {url}/docs\nPress Ctrl+C to stop.", flush=True)
    if args.open:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run(create_app(), host=args.host, port=args.port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
