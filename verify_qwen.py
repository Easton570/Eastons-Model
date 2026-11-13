"""Measure a running local Qwen server using actual streamed replies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import httpx


def chat(client, message, history):
    started = time.perf_counter()
    first_token_ms = None
    pieces = []
    final = None
    with client.stream("POST", "/api/chat/stream", json={
        "message": message, "history": history, "max_new_tokens": 128,
        "temperature": 0.0, "do_sample": False,
    }) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event["type"] == "error":
                raise RuntimeError(event["detail"])
            if event["type"] == "delta":
                if first_token_ms is None and event["text"]:
                    first_token_ms = round((time.perf_counter() - started) * 1000, 2)
                pieces.append(event["text"])
            elif event["type"] == "done":
                final = event
    if final is None or not final["reply"].strip():
        raise RuntimeError("The real model did not return a complete visible reply.")
    if "".join(pieces) != final["reply"]:
        raise RuntimeError("Streamed text does not match the final reply.")
    return {"message": message, "time_to_first_text_ms": first_token_ms, **final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("reports/qwen-live-verification.json"))
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=180, trust_env=False) as client:
        health = client.get("/api/health")
        health.raise_for_status()
        if health.json().get("backend") != "mlx":
            raise RuntimeError("The server is not running the MLX backend.")
        english = chat(client, "My preferred name is Rowan. Greet me in one short sentence.", [])
        followup = chat(client, "What is my preferred name? Reply with the name only.", english["history"])
        chinese = chat(client, "Reply in Chinese, in one brief sentence: What can you help me with?", [])
        checks = {
            "remembers_name": "rowan" in followup["reply"].lower(),
            "chinese_reply": any("\u4e00" <= char <= "\u9fff" for char in chinese["reply"]),
        }
        report = {"health": health.json(), "checks": checks, "runs": [english, followup, chinese]}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not all(checks.values()):
            raise SystemExit("A live conversational check failed; inspect the report.")


if __name__ == "__main__":
    main()
