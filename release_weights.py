"""Package unchanged MLX weights as GitHub Release assets under 2GiB each."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from download_easton import BLOCK_SIZE, DEFAULT_MODEL_PATH, MANIFEST_NAME, RELEASE_TAG, sha256_path, validate_manifest

ROOT = Path(__file__).resolve().parent
SOURCE_REPOSITORY = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
SOURCE_REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
MODEL_FILES = (
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "merges.txt", "vocab.json", "chat_template.jinja",
)


def describe(path):
    return {"name": path.name, "size": path.stat().st_size, "sha256": sha256_path(path)}


def package_release(model_dir, output_dir, license_path, model_card=None, part_size=1024**3):
    model_dir, output_dir = Path(model_dir).resolve(), Path(output_dir).resolve()
    if not 0 < part_size < 2 * 1024**3:
        raise ValueError("Every release part must be smaller than 2GiB.")
    if output_dir == model_dir or model_dir in output_dir.parents:
        raise ValueError("Release assets must be written outside the model directory.")
    weight_path = model_dir / "model.safetensors"
    if not weight_path.is_file() or not Path(license_path).is_file():
        raise FileNotFoundError("Model weights and the upstream license must exist before packaging.")
    for name in MODEL_FILES:
        if not (model_dir / name).is_file():
            raise FileNotFoundError(f"Required model file is missing: {name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_NAME
    if any(output_dir.iterdir()):
        raise FileExistsError("Release staging must use an empty output directory to preserve existing files.")
    if shutil.disk_usage(output_dir).free < weight_path.stat().st_size + 128 * 1024**2:
        raise RuntimeError("Not enough disk space to stage the split weight assets.")
    whole_hash, parts = hashlib.sha256(), []
    with weight_path.open("rb") as source:
        remaining_total = weight_path.stat().st_size
        index = 1
        while remaining_total:
            name = f"model.safetensors.part{index:02d}"
            output_path = output_dir / name
            if output_path.exists():
                raise FileExistsError(f"Refusing to overwrite an existing release part: {output_path}")
            temporary = output_path.with_suffix(output_path.suffix + ".partial")
            amount = min(part_size, remaining_total)
            remaining, digest = amount, hashlib.sha256()
            with temporary.open("xb") as output:
                while remaining:
                    block = source.read(min(BLOCK_SIZE, remaining))
                    if not block:
                        raise ValueError("The source weight file changed during packaging.")
                    output.write(block)
                    digest.update(block)
                    whole_hash.update(block)
                    remaining -= len(block)
            temporary.replace(output_path)
            parts.append({"name": name, "size": amount, "sha256": digest.hexdigest()})
            remaining_total -= amount
            index += 1
            print(f"Packaged {name}", flush=True)
    for name in MODEL_FILES:
        shutil.copyfile(model_dir / name, output_dir / name)
    shutil.copyfile(license_path, output_dir / "LICENSE-QWEN")
    if (model_dir / "README.md").is_file():
        shutil.copyfile(model_dir / "README.md", output_dir / "UPSTREAM_README.md")
    if model_card:
        shutil.copyfile(model_card, output_dir / "MODEL_CARD.md")
    metadata = {
        "name": "Easton",
        "release": RELEASE_TAG,
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "quantized_source": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "quantization": {"bits": 4, "format": "MLX"},
        "license": "Apache-2.0",
        "weight_modifications": "None. This release redistributes the existing quantized checkpoint unchanged.",
        "branding": "Easton is the application and model deployment name, not a claim of new pretraining or fine-tuning.",
    }
    (output_dir / "easton_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    files = [describe(path) for path in sorted(output_dir.iterdir()) if path.is_file() and not path.name.startswith("model.safetensors.part")]
    manifest = {
        "format_version": 1, "model_name": "Easton", "release": RELEASE_TAG,
        "source_repository": SOURCE_REPOSITORY, "source_revision": SOURCE_REVISION,
        "weights": {"name": "model.safetensors", "size": weight_path.stat().st_size,
                    "sha256": whole_hash.hexdigest(), "parts": parts},
        "files": files,
    }
    validate_manifest(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest: {manifest_path}")
    print(f"Manifest SHA-256: {sha256_path(manifest_path)}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / RELEASE_TAG)
    parser.add_argument("--license", type=Path, default=ROOT / "LICENSE-QWEN")
    parser.add_argument("--model-card", type=Path, default=ROOT / "MODEL_CARD.md")
    args = parser.parse_args()
    package_release(args.model_dir, args.output_dir, args.license, args.model_card)


if __name__ == "__main__":
    main()
