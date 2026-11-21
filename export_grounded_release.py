"""Export a portable runtime bundle after validating private reviewed inputs.

Only answer cards, the general prompt, an audit, and a manifest are exported.
Original training questions, review documents, and evaluation outputs stay local.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from grounded_persona import (
    DEFAULT_BUNDLE, DEFAULT_RELEASE_BUNDLE, EMAIL_ADDRESS, MANAGED_FILES,
    PUBLIC_REDACTIONS, PUBLIC_REPLIES, RELEASE_PROFILE, RELEASE_VERSION, ROOT,
    GroundedResponder,
)


AUDIT = """# Easton grounded runtime release

This portable preview contains 39 bilingual runtime answer cards and the general-chat
prompt. It is derived from the owner-reviewed personal corpus. The original 80-question
and 20-correction documents, training datasets, and evaluation transcripts are not
included. Source filenames and SHA-256 fingerprints record provenance without copying
those documents or exposing machine-specific paths.

The exporter verifies the original bundle and all declared original source hashes
before creating this release. The general-chat prompt is copied byte for byte. The
contact card and the email fallback in the social-handles card omit the personal
contact address. The public contact card says that contact details are not published
in this demo; it does not claim the address is unknown or nonexistent. Social handles
remain unknown. The other 37 cards are unchanged. The manifest records both redactions.
The release loader verifies its explicit profile, file hashes, schema, card count,
required cards, and provenance references. It does not require private source documents.
Hashes detect accidental changes; they do not establish factual truth or authenticity
against an attacker who can replace both data and manifest.

The card wording consists of editorial condensations of owner-approved facts; it has
not received separate owner approval. Apart from the two documented contact redactions,
this release changes packaging, not routing, generation settings, weights, or wording.
No fine-tuned adapter is activated by this bundle.

## Known quality limitations

The latest 160-case live review found supported personal claims in all 135 deterministic
personal replies and the requested language in all 160 replies. It also found 22
personal instruction or relevance defects. Among 25 general replies, 2 contained
technical errors, 10 failed general-task acceptance, and 19 reached the output cap.
These categories can overlap. The overall semantic acceptance gate did not pass.
These review metrics describe the pre-redaction runtime; they do not constitute a new
full model evaluation of the public packaging and contact redactions.

This is an explicitly published preview with known limitations, not a claim of complete
factual reliability or production acceptance. Finite routing rules can miss user intent;
generative general replies can be wrong or incomplete. Unknown and withheld personal
details remain distinct from confirmed facts and opinions.
"""


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def export_bundle(output=DEFAULT_RELEASE_BUNDLE, source=DEFAULT_BUNDLE, *, source_root=ROOT):
    """Validate the strict local bundle, then export exactly four public files."""
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Release output must be separate from the original bundle.")
    manifest_bytes = (source / "manifest.json").read_bytes()
    original = json.loads(manifest_bytes)
    if not isinstance(original, dict) or original.get("bundle_version") != "grounded-v1" or "profile" in original:
        raise ValueError("Export requires the original source-verified grounded bundle.")
    responder = GroundedResponder(source, source_root=source_root)
    if _digest(manifest_bytes) != responder.bundle_sha256:
        raise ValueError("Original grounded manifest changed during export.")
    payload = {
        "cards.json": (source / "cards.json").read_bytes(),
        "general-system.en.txt": (source / "general-system.en.txt").read_bytes(),
        "AUDIT.md": AUDIT.encode("utf-8"),
    }
    for name in ("cards.json", "general-system.en.txt"):
        if _digest(payload[name]) != original["files"][name]:
            raise ValueError(f"Original grounded output changed during export: {name}")
    document = json.loads(payload["cards.json"])
    for card in document["cards"]:
        if card["id"] in PUBLIC_REPLIES:
            card["reply"] = PUBLIC_REPLIES[card["id"]].copy()
        if card["id"] == "contact":
            card["status"] = "withheld"
    payload["cards.json"] = _json_bytes(document)
    manifest = {
        "schema_version": 1,
        "bundle_version": RELEASE_VERSION,
        "profile": RELEASE_PROFILE,
        "files": {name: _digest(value) for name, value in payload.items()},
        "card_count": len(responder.cards),
        "wording_status": original["wording_status"],
        "quality_status": "preview_with_known_limitations",
        "public_redactions": PUBLIC_REDACTIONS,
        "provenance": {
            "bundle_version": original["bundle_version"],
            "manifest_sha256": responder.bundle_sha256,
            "source_hashes": original["source_hashes"],
        },
    }
    payload["manifest.json"] = _json_bytes(manifest)
    if any(EMAIL_ADDRESS.search(value.decode("utf-8")) for value in payload.values()):
        raise ValueError("Public export still contains a contact address; nothing was written.")
    if output.exists():
        if not output.is_dir() or {p.name for p in output.iterdir()} != MANAGED_FILES | {"manifest.json"}:
            raise ValueError("Existing release has missing or unmanaged files; use a new release directory.")
        for name, value in payload.items():
            path = output / name
            if path.is_symlink() or not path.is_file() or path.read_bytes() != value:
                raise ValueError(f"Existing release changed; refusing to overwrite: {name}")
        GroundedResponder(output)
        return manifest
    # Recheck the strict sources immediately before publishing the export locally.
    checked = GroundedResponder(source, source_root=source_root)
    if checked.bundle_sha256 != responder.bundle_sha256:
        raise ValueError("Original grounded manifest changed during export.")
    output.mkdir(parents=True)
    for name, value in payload.items():
        (output / name).write_bytes(value)
    GroundedResponder(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_RELEASE_BUNDLE)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    args = parser.parse_args()
    manifest = export_bundle(args.output, args.source, source_root=args.source_root)
    print(f"Exported {manifest['card_count']} runtime cards as {manifest['bundle_version']}.")


if __name__ == "__main__":
    main()
