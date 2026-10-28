"""Download the pinned public checkpoint and verify its official SHA-256."""

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

from gpt2.pretrained import DEFAULT_MODEL_ID, DEFAULT_REVISION

EXPECTED_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"


def verify_weights(path: Path) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_SHA256:
        raise ValueError("Official GPT-2 checkpoint SHA-256 mismatch; refusing to use these weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "assets" / "gpt2")
    args = parser.parse_args()
    path = Path(snapshot_download(
        repo_id=DEFAULT_MODEL_ID,
        revision=DEFAULT_REVISION,
        local_dir=args.output,
        allow_patterns=["config.json", "model.safetensors", "vocab.json", "merges.txt",
                        "tokenizer.json", "tokenizer_config.json"],
    ))
    verify_weights(path / "model.safetensors")
    print(f"Verified official GPT-2 weights: {path}")


if __name__ == "__main__":
    main()
