"""Download and verify Easton's public GitHub Release weights without extra copies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import sys
from pathlib import Path
import re
import shutil
from urllib.request import Request, urlopen

REPOSITORY = "Easton570/Eastons-Model"
RELEASE_TAG = "easton-v1.0.0"
RELEASE_URL = f"https://github.com/{REPOSITORY}/releases/download/{RELEASE_TAG}"
MANIFEST_NAME = "easton-manifest.json"
# Pin the immutable release manifest to this source revision.
MANIFEST_SHA256 = "bdc585c7094da868bfebe9e46aecd77eb427da3d0b22bd1f1fc8f06d6908160b"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "qwen3-4b-instruct-2507-4bit"
BLOCK_SIZE = 8 * 1024**2
ALLOWED_FILES = {
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "merges.txt", "vocab.json", "chat_template.jinja",
    "UPSTREAM_README.md", "MODEL_CARD.md", "LICENSE-QWEN", "easton_metadata.json",
}
REQUIRED_FILES = {"config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE-QWEN"}


def sha256_path(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_manifest(manifest):
    """Reject unsafe paths, ambiguous assets, and inconsistent size metadata."""
    if not isinstance(manifest, dict) or manifest.get("format_version") != 1:
        raise ValueError("Unsupported Easton release manifest format.")
    weights = manifest.get("weights", {})
    if weights.get("name") != "model.safetensors":
        raise ValueError("The manifest must reconstruct model.safetensors.")
    files, parts = manifest.get("files"), weights.get("parts")
    if not isinstance(files, list) or not isinstance(parts, list) or not 1 <= len(parts) <= 16:
        raise ValueError("Invalid release asset lists.")
    if len(files) > len(ALLOWED_FILES):
        raise ValueError("Too many release files.")
    entries = [weights] + files + parts
    names = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid release asset metadata.")
        name = entry.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ValueError("Unsafe release asset name.")
        if type(entry.get("size")) is not int or entry["size"] <= 0:
            raise ValueError("Release asset sizes must be positive integers.")
        if not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]):
            raise ValueError("Invalid release asset checksum.")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate release asset names.")
    if not REQUIRED_FILES.issubset({entry["name"] for entry in files}):
        raise ValueError("Required model files are missing from the release.")
    if any(entry["name"] not in ALLOWED_FILES or entry["size"] > 64 * 1024**2 for entry in files):
        raise ValueError("Unsupported model metadata file.")
    for index, part in enumerate(parts, 1):
        if part["name"] != f"model.safetensors.part{index:02d}" or part["size"] >= 2 * 1024**3:
            raise ValueError("Invalid weight part name or size.")
    if sum(part["size"] for part in parts) != weights["size"] or weights["size"] > 8 * 1024**3:
        raise ValueError("Inconsistent or excessive reconstructed weight size.")
    return manifest


def destination_path(target, name):
    path = target / name
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite a symbolic link: {path}")
    return path


def matches(path, entry):
    return path.is_file() and path.stat().st_size == entry["size"] and sha256_path(path) == entry["sha256"]


def open_asset(url):
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError("Release asset downloads require an HTTPS URL.")
    request = Request(url, headers={"User-Agent": "Easton-Model-Downloader/1.0"})
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile and sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        cafile = "/etc/ssl/cert.pem"
    return urlopen(request, timeout=90, context=ssl.create_default_context(cafile=cafile))


def copy_checked(response, output, entry, whole_digest=None):
    """Stream exactly one asset and reject truncation, excess bytes, or corruption."""
    digest = hashlib.sha256()
    remaining = entry["size"]
    while remaining:
        block = response.read(min(BLOCK_SIZE, remaining))
        if not block:
            raise ValueError(f"Truncated release asset: {entry['name']}")
        output.write(block)
        digest.update(block)
        if whole_digest is not None:
            whole_digest.update(block)
        remaining -= len(block)
    if response.read(1) or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Checksum or size mismatch: {entry['name']}")


def resume_offset(partial, parts):
    """Reuse only complete parts whose existing bytes match the manifest."""
    offset = 0
    if not partial.exists():
        return 0, 0
    with partial.open("rb") as source:
        for index, part in enumerate(parts):
            digest = hashlib.sha256()
            remaining = part["size"]
            while remaining:
                block = source.read(min(BLOCK_SIZE, remaining))
                if not block:
                    return index, offset
                digest.update(block)
                remaining -= len(block)
            if digest.hexdigest() != part["sha256"]:
                return index, offset
            offset += part["size"]
    return len(parts), offset


def download_release(target, manifest, base_url=RELEASE_URL, opener=open_asset, reserve_bytes=512 * 1024**2):
    """Install checked assets atomically; interrupted weights resume at part boundaries."""
    validate_manifest(manifest)
    target = Path(target).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    weights = manifest["weights"]
    final = destination_path(target, weights["name"])
    partial = destination_path(target, "model.safetensors.partial")
    weight_ready = matches(final, weights)
    missing_files = [entry for entry in manifest["files"] if not matches(destination_path(target, entry["name"]), entry)]
    part_index, offset = (len(weights["parts"]), 0) if weight_ready else resume_offset(partial, weights["parts"])
    required = (0 if weight_ready else weights["size"] - offset) + sum(entry["size"] for entry in missing_files)
    if required and shutil.disk_usage(target).free < required + reserve_bytes:
        raise RuntimeError("Not enough free local disk space for the release and its safety reserve.")
    if not weight_ready:
        with partial.open("r+b" if partial.exists() else "wb") as output:
            output.truncate(offset)
            output.seek(offset)
            for entry in weights["parts"][part_index:]:
                print(f"Downloading {entry['name']} ({entry['size'] / 1024**2:.1f} MiB)...", flush=True)
                with opener(f"{base_url}/{entry['name']}") as response:
                    copy_checked(response, output, entry)
                output.flush()
        if not matches(partial, weights):
            raise ValueError("Reconstructed model checksum does not match the release manifest.")
    for entry in missing_files:
        path = destination_path(target, entry["name"])
        temporary = destination_path(target, entry["name"] + ".partial")
        with opener(f"{base_url}/{entry['name']}") as response, temporary.open("wb") as output:
            copy_checked(response, output, entry)
        temporary.replace(path)
    if not weight_ready:
        partial.replace(final)
    destination_path(target, MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    with open_asset(f"{RELEASE_URL}/{MANIFEST_NAME}") as response:
        raw = response.read(1024**2 + 1)
    if len(raw) > 1024**2:
        raise SystemExit("The release manifest is unexpectedly large.")
    if MANIFEST_SHA256 is not None and hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise SystemExit("The release manifest checksum does not match this source revision.")
    manifest = validate_manifest(json.loads(raw))
    target = download_release(args.model_dir, manifest)
    print(f"Easton weights verified and ready at {target}")


if __name__ == "__main__":
    main()
