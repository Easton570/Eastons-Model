"""Verify portable releases without distributing their private training sources."""

import hashlib
import json
import shutil

import pytest

from export_grounded_release import export_bundle
from grounded_persona import (
    DEFAULT_RELEASE_BUNDLE, EMAIL_ADDRESS, GroundedResponder, MANAGED_FILES,
    PUBLIC_REDACTIONS, PUBLIC_REPLIES,
)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def release(tmp_path):
    output = tmp_path / "checkout" / "persona" / "grounded-release-v1"
    shutil.copytree(DEFAULT_RELEASE_BUNDLE, output)
    return output


@pytest.fixture
def strict_source(tmp_path, release):
    """Exercise source verification with synthetic inputs, never private fixtures."""
    root = tmp_path / "private-source-root"
    bundle = root / "persona" / "grounded-v1"
    bundle.mkdir(parents=True)
    public = json.loads((release / "manifest.json").read_text())
    sources = {}
    for name in public["provenance"]["source_hashes"]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Synthetic provenance fixture.\n", encoding="utf-8")
        sources[name] = digest(path.read_bytes())
    for name in MANAGED_FILES:
        shutil.copyfile(release / name, bundle / name)
    document = json.loads((bundle / "cards.json").read_text())
    for card in document["cards"]:
        if card["id"] in PUBLIC_REPLIES:
            card["reply"] = {language: "Synthetic contact: test-contact@example.invalid." for language in ("en", "zh")}
        if card["id"] == "contact":
            card["status"] = "confirmed"
    write_json(bundle / "cards.json", document)
    manifest = {
        "schema_version": 1,
        "bundle_version": "grounded-v1",
        "source_hashes": sources,
        "files": {name: digest((bundle / name).read_bytes()) for name in MANAGED_FILES},
        "wording_status": public["wording_status"],
        "card_count": public["card_count"],
    }
    write_json(bundle / "manifest.json", manifest)
    return bundle, root


def test_clean_checkout_loads_release_without_original_sources(release, tmp_path):
    missing_root = tmp_path / "does-not-exist"
    responder = GroundedResponder(release, source_root=missing_root)
    assert not missing_root.exists()
    assert responder.manifest["bundle_version"] == "grounded-release-v1"
    assert len(responder.cards) == 39
    assert responder.route("What is your major?").reply == "My major is Accounting, not Finance."
    assert "never worked" in responder.route("Have you worked in the United States?").reply
    assert responder.cards["birth_day"]["status"] == "unknown"
    assert responder.cards["safety_results"]["status"] == "unknown"
    assert responder.cards["contact"]["status"] == "withheld"
    assert responder.cards["social_handles"]["status"] == "unknown"
    assert responder.cards["contact"]["reply"] == PUBLIC_REPLIES["contact"]
    assert all(not EMAIL_ADDRESS.search(p.read_text()) for p in release.iterdir())


@pytest.mark.parametrize("name", sorted(MANAGED_FILES))
def test_changed_release_files_fail_closed(release, name):
    path = release / name
    path.write_bytes(path.read_bytes() + b"\nUnreviewed change.\n")
    with pytest.raises(ValueError, match="changed"):
        GroundedResponder(release)


@pytest.mark.parametrize("field,value", [
    ("profile", "unknown"), ("profile", None),
    ("bundle_version", "grounded-v1"), ("bundle_version", "grounded-release-v2"),
    ("schema_version", 2), ("card_count", 40),
    ("quality_status", "production_verified"),
    ("public_redactions", []),
])
def test_release_profile_version_and_card_count_are_explicit(release, field, value):
    manifest = json.loads((release / "manifest.json").read_text())
    manifest[field] = value
    write_json(release / "manifest.json", manifest)
    with pytest.raises(ValueError):
        GroundedResponder(release)


@pytest.mark.parametrize("name", ["../outside.json", "/absolute.json", "extra.json"])
def test_release_managed_files_are_an_exact_whitelist(release, name):
    manifest = json.loads((release / "manifest.json").read_text())
    manifest["files"][name] = "0" * 64
    write_json(release / "manifest.json", manifest)
    with pytest.raises(ValueError, match="exactly"):
        GroundedResponder(release)


@pytest.mark.parametrize("name,sha", [
    ("../private.json", "0" * 64), ("/private.json", "0" * 64),
    ("private.json", "not-a-sha256"),
])
def test_release_provenance_is_validated_without_reading_sources(release, name, sha):
    manifest = json.loads((release / "manifest.json").read_text())
    manifest["provenance"]["source_hashes"][name] = sha
    write_json(release / "manifest.json", manifest)
    with pytest.raises(ValueError):
        GroundedResponder(release)


def test_private_mode_still_requires_original_sources(strict_source, tmp_path):
    source, root = strict_source
    assert len(GroundedResponder(source, source_root=root).cards) == 39
    with pytest.raises(FileNotFoundError):
        GroundedResponder(source, source_root=tmp_path / "missing")
    private_file = next(iter(json.loads((source / "manifest.json").read_text())["source_hashes"]))
    (root / private_file).write_text("Changed source.", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        GroundedResponder(source, source_root=root)


def test_export_is_reproducible_and_contains_only_runtime_files(strict_source, tmp_path):
    source, root = strict_source
    output = tmp_path / "release"
    manifest = export_bundle(output, source, source_root=root)
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    assert set(before) == MANAGED_FILES | {"manifest.json"}
    assert export_bundle(output, source, source_root=root) == manifest
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}
    assert before["general-system.en.txt"] == (source / "general-system.en.txt").read_bytes()
    original_cards = json.loads((source / "cards.json").read_bytes())["cards"]
    public_cards = json.loads(before["cards.json"])["cards"]
    assert [a["id"] for a, b in zip(original_cards, public_cards) if a != b] == ["contact", "social_handles"]
    for original, public in zip(original_cards, public_cards):
        if original["id"] in PUBLIC_REPLIES:
            assert public["reply"] == PUBLIC_REPLIES[original["id"]]
            assert public["aliases"] == original["aliases"]
            assert public["source_refs"] == original["source_refs"]
    assert manifest["public_redactions"] == PUBLIC_REDACTIONS
    assert not any(EMAIL_ADDRESS.search(value.decode("utf-8")) for value in before.values())
    assert str(root).encode() not in b"\n".join(before.values())
    assert b"Synthetic provenance fixture" not in b"\n".join(before.values())
    shutil.rmtree(root)
    assert len(GroundedResponder(output, source_root=root).cards) == 39


def test_export_refuses_modified_original_sources(strict_source, tmp_path):
    source, root = strict_source
    manifest = json.loads((source / "manifest.json").read_text())
    name = next(iter(manifest["source_hashes"]))
    (root / name).write_text("Changed source.", encoding="utf-8")
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="changed"):
        export_bundle(output, source, source_root=root)
    assert not output.exists()


@pytest.mark.parametrize("name", ["cards.json", "manifest.json", "unexpected.txt"])
def test_export_never_overwrites_edits_or_unmanaged_files(strict_source, tmp_path, name):
    source, root = strict_source
    output = tmp_path / "release"
    export_bundle(output, source, source_root=root)
    path = output / name
    path.write_bytes(b"User edit.\n")
    with pytest.raises(ValueError, match="changed|unmanaged"):
        export_bundle(output, source, source_root=root)
    assert path.read_bytes() == b"User edit.\n"


def test_export_does_not_reexport_a_public_release(release, tmp_path):
    with pytest.raises(ValueError, match="source-verified"):
        export_bundle(tmp_path / "new-release", release)


def test_card_schema_and_provenance_remain_enforced(release):
    document = json.loads((release / "cards.json").read_text())
    document["cards"][0]["source_refs"] = ["unrecorded.json#fact"]
    write_json(release / "cards.json", document)
    manifest = json.loads((release / "manifest.json").read_text())
    manifest["files"]["cards.json"] = digest((release / "cards.json").read_bytes())
    write_json(release / "manifest.json", manifest)
    with pytest.raises(ValueError, match="unknown provenance"):
        GroundedResponder(release)


def test_public_runtime_rejects_reintroduced_contact_address(release):
    document = json.loads((release / "cards.json").read_text())
    document["cards"][0]["reply"]["en"] += " Contact: test-contact@example.invalid."
    write_json(release / "cards.json", document)
    manifest = json.loads((release / "manifest.json").read_text())
    manifest["files"]["cards.json"] = digest((release / "cards.json").read_bytes())
    write_json(release / "manifest.json", manifest)
    with pytest.raises(ValueError, match="contact addresses"):
        GroundedResponder(release)


def test_export_rejects_contact_addresses_outside_redacted_replies(strict_source, tmp_path):
    source, root = strict_source
    document = json.loads((source / "cards.json").read_text())
    document["cards"][0]["aliases"]["en"].append("test-contact@example.invalid")
    write_json(source / "cards.json", document)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["files"]["cards.json"] = digest((source / "cards.json").read_bytes())
    write_json(source / "manifest.json", manifest)
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="still contains a contact address"):
        export_bundle(output, source, source_root=root)
    assert not output.exists()
