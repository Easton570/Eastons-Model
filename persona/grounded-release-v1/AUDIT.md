# Easton grounded runtime release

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
