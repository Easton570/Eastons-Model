"""Verify the running FastAPI service over real HTTP; start serve.py first."""

import argparse
import json
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "web_verification.json")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url.rstrip("/"), timeout=120, trust_env=False) as client:
        health = client.get("/api/health")
        health.raise_for_status()
        assert health.json()["status"] == "ready"
        static_files = {}
        for path in ("/", "/static/styles.css", "/static/app.js", "/openapi.json"):
            response = client.get(path)
            response.raise_for_status()
            static_files[path] = response.status_code
        history = []
        turns = []
        for message in ("Hello! Tell me a little about yourself.", "What can you help me with?"):
            response = client.post("/api/chat", json={
                "message": message, "history": history, "max_new_tokens": 16,
                "temperature": 0, "top_k": 50, "do_sample": False,
            })
            response.raise_for_status()
            result = response.json()
            assert isinstance(result["reply"], str)
            assert result["history"][-1] == {"user": message, "assistant": result["reply"]}
            assert result["elapsed_ms"] >= 0
            history = result["history"]
            turns.append({"message": message, "status": response.status_code, **result})
        invalid = client.post("/api/chat", json={"message": "   "})
        assert invalid.status_code == 422
        assert client.get("/assets/gpt2/model.safetensors").status_code == 404
    report = {
        "status": "PASS", "url": args.url, "health": health.json(),
        "static_files": static_files, "real_model_http_turns": turns,
        "empty_message_status": invalid.status_code, "model_assets_not_served": True,
        "note": "HTTP 200 verifies model, API, and frontend integration; it does not measure GPT-2 reply quality.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {health.json()['parameters']:,} parameters, static files and two actual HTTP chat turns.")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
