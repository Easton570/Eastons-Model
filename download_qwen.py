"""Explicitly download one pinned MLX checkpoint without a duplicate Hub cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from qwen_runtime import DEFAULT_MODEL_PATH, MODEL_ID

REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    target = args.model_dir.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    # Leave room for the model, its runtime, and macOS swap; do not fill the disk.
    if not (target / "model.safetensors").exists() and shutil.disk_usage(target).free < 5 * 1024**3:
        raise SystemExit("At least 5 GiB of free local disk space is required before downloading.")
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=MODEL_ID, revision=REVISION, local_dir=target, max_workers=2,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "README.md"],
    )
    (target / "download_manifest.json").write_text(json.dumps({
        "repo_id": MODEL_ID, "revision": REVISION,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Downloaded {MODEL_ID} at {REVISION} to {target}")


if __name__ == "__main__":
    main()
