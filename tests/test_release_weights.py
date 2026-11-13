"""Verify release reconstruction, resumability, and untrusted-manifest boundaries."""

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path

import pytest

from download_easton import download_release, validate_manifest
from release_weights import MODEL_FILES, package_release


@pytest.fixture
def release(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    weights = bytes(range(251)) * 3
    (source / "model.safetensors").write_bytes(weights)
    for name in MODEL_FILES:
        (source / name).write_text("{}" if name.endswith("json") else "model metadata\n")
    license_path = tmp_path / "LICENSE-QWEN"
    license_path.write_text("Test license fixture\n")
    assets = tmp_path / "assets"
    manifest = package_release(source, assets, license_path, part_size=200)
    calls = []

    def opener(url):
        name = url.rsplit("/", 1)[-1]
        calls.append(name)
        return io.BytesIO((assets / name).read_bytes())

    return source, assets, manifest, opener, calls


def test_packaging_and_download_preserve_exact_weights_and_support_existing_files(tmp_path, release):
    source, assets, manifest, opener, calls = release
    target = tmp_path / "installed"
    download_release(target, manifest, opener=opener, reserve_bytes=0)
    assert (target / "model.safetensors").read_bytes() == (source / "model.safetensors").read_bytes()
    assert len(manifest["weights"]["parts"]) == 4
    assert manifest["weights"]["sha256"] == hashlib.sha256((source / "model.safetensors").read_bytes()).hexdigest()
    assert (target / "LICENSE-QWEN").is_file()
    assert (target / "easton_metadata.json").is_file()
    calls.clear()
    download_release(target, manifest, opener=opener, reserve_bytes=0)
    assert calls == []


def test_interrupted_download_reuses_verified_prefix_only(tmp_path, release):
    source, assets, manifest, opener, calls = release
    target = tmp_path / "installed"
    target.mkdir()
    parts = manifest["weights"]["parts"]
    first = (assets / parts[0]["name"]).read_bytes()
    (target / "model.safetensors.partial").write_bytes(first + b"unverified partial tail")
    download_release(target, manifest, opener=opener, reserve_bytes=0)
    assert parts[0]["name"] not in calls
    assert (target / "model.safetensors").read_bytes() == (source / "model.safetensors").read_bytes()


def test_corrupted_asset_never_replaces_existing_weights(tmp_path, release):
    _, assets, manifest, opener, calls = release
    target = tmp_path / "installed"
    target.mkdir()
    (target / "model.safetensors").write_bytes(b"previous weights")
    first = manifest["weights"]["parts"][0]["name"]
    (assets / first).write_bytes(b"x" * manifest["weights"]["parts"][0]["size"])
    with pytest.raises(ValueError, match="Checksum"):
        download_release(target, manifest, opener=opener, reserve_bytes=0)
    assert (target / "model.safetensors").read_bytes() == b"previous weights"


def test_incorrect_whole_checksum_is_rejected(tmp_path, release):
    _, _, manifest, opener, _ = release
    manifest = deepcopy(manifest)
    manifest["weights"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Reconstructed"):
        download_release(tmp_path / "installed", manifest, opener=opener, reserve_bytes=0)
    assert not (tmp_path / "installed/model.safetensors").exists()


@pytest.mark.parametrize("bad_name", ["../outside", "/tmp/outside", "folder/file", "..", "evil.py"])
def test_unsafe_or_unexpected_file_names_are_rejected(release, bad_name):
    manifest = deepcopy(release[2])
    manifest["files"][0]["name"] = bad_name
    with pytest.raises(ValueError):
        validate_manifest(manifest)


def test_duplicate_parts_and_size_mismatches_are_rejected(release):
    manifest = deepcopy(release[2])
    manifest["weights"]["parts"][1]["name"] = manifest["weights"]["parts"][0]["name"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_manifest(manifest)
    manifest = deepcopy(release[2])
    manifest["weights"]["size"] += 1
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_manifest(manifest)


def test_destination_symlinks_are_rejected(tmp_path, release):
    target = tmp_path / "installed"
    target.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("preserve me")
    (target / "model.safetensors").symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic link"):
        download_release(target, release[2], opener=release[3], reserve_bytes=0)
    assert outside.read_text() == "preserve me"


def test_packager_refuses_nonempty_staging_to_preserve_existing_files(tmp_path, release):
    source, assets, _, _, _ = release
    original = (assets / "config.json").read_bytes()
    with pytest.raises(FileExistsError, match="empty output directory"):
        package_release(source, assets, tmp_path / "LICENSE-QWEN", part_size=200)
    assert (assets / "config.json").read_bytes() == original
