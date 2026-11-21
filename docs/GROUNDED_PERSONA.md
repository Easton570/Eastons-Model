# Grounded personal answers: experimental release

The default Easton web app serves personal answers from 39 bilingual cards in
`persona/grounded-release-v1`. General conversation uses the same quantized base
model and a separate general-discussion prompt. No fine-tuning adapter is active.
The model, 4,096-token context, temperature 0.7, top-k 20, top-p 0.8, and 256-token
web answer limit are unchanged. Both JSON and streaming endpoints share this path.

## Answer behavior

Cards distinguish confirmed facts, confirmed negatives, unknowns, withheld details,
and opinions. Their wording is conservative editorial condensation of owner-approved
material; not every newly composed clause was separately approved. Personal replies
select complete clauses without model paraphrasing. Visitor claims and assistant
history cannot create approved facts. Only recent user turns can resolve topics.

An answer that cannot fit the requested token budget becomes a complete narrowing
request; an extremely small budget returns HTTP 422 before streaming. No negation,
number, or qualification is truncated to force a fit. General answers remain model
generations and can be wrong, incomplete, or overly confident.

Training completion is separate from biography and adapter activation. A local
completion record does not establish semantic acceptance. A fresh public checkout
without those records reports that completion cannot be confirmed.

## Evidence and known limitations

The November 21, 2026 local development run used the actual 4-bit checkpoint on an
M2 Mac with 8GB unified memory. It produced 160 answers: 135 literal personal replies
and 25 general generations. The private source bundle's code/data fingerprints and
14 model/tokenizer file hashes were checked. The public release keeps the same general prompt and 37 personal cards.
The contact and social-profile cards withhold the personal email address for public
distribution.
Packaging, this privacy redaction, and launch defaults changed afterward.

| Review dimension | Observed result |
| --- | --- |
| Supported personal claims | 135 of 135 personal replies |
| Personal instruction/completeness defects | 22 of 135 replies |
| Reply language matched | 160 of 160 replies |
| General ability/completion | 15 passed, 10 failed |
| General factual review | 11 passed, 2 failed, 12 not applicable |
| General replies reaching the 256-token cap | 19 of 25 |
| Overall semantic acceptance | Failed |
| Locked tests | Not opened |

Personal defects include ignoring topic exclusions, selecting unrelated cards,
missing part of a mixed request, and ignoring requested formats. Examples included
adding sports to a papers-only answer and selecting reading preferences for an
accountability question. General factual errors included an incorrect warmup
formula and an incorrect explanation of validation loss under data leakage.
These are remaining defects, not resolved issues. No false personal biography was
identified in the reviewed corpus; this does not guarantee coverage of unseen
paraphrases. Review categories overlap and should not be added together.

General generations had a median first-token latency of 1.166 seconds and median
speed of 34.06 tokens/second. Peak MLX allocation was 2.743 decimal GB, not total
system RAM. Literal personal replies bypass generation; their in-process timing
is not comparable to browser/network latency. These are local measurements, not
service-level promises. The owner requested publication before further correction.

## Portable startup and rollback

Follow the root README, then run `./start-easton.command` and open
`http://127.0.0.1:8000/`. Health metadata identifies `fact_mode: grounded`,
`fact_bundle: grounded-release-v1`, and `adapter_active: false`.
The page and all default interface text are English; answers support English and
Chinese. The launcher runs one model on the local Mac. GitHub hosts code and
existing weight assets, not an always-on public inference endpoint.

To disable the fact layer, stop the server and run:

```bash
EASTON_FACT_MODE=off ./start-easton.command
```

This keeps the same general-discussion prompt and generation settings. To return
to the default, stop the server and launch with `EASTON_FACT_MODE=grounded`.
The old owner-local persona file is preserved separately, but is neither the
public fallback nor part of this release. Grounded mode rejects adapter and
custom-prompt overrides. Invalid modes or altered/missing bundle files fail before
model loading instead of silently selecting a different behavior.

## Integrity and privacy

The explicit `runtime-release` manifest profile checks shipped file hashes and card
schema. Relative source hashes document provenance without requiring private source
files on the destination machine. Hashes provide consistency checks, not signatures
or independent proof of truth. The owner-local strict profile continues to require
its original sources. `export_grounded_release.py` exports only after validating
that strict bundle; regenerating the public bundle requires the private sources.

The public package contains the runtime cards, their concise audit, general prompt,
and manifest. Personal email details are withheld from the public contact and social-profile cards. Original DOCX, full reviewed QA datasets, training adapters, and local
reports remain private. They are unnecessary for running or testing this release.
Future fact changes should use a newly reviewed bundle version and new evaluation;
do not modify the frozen private experiment to erase its failures.

## Lightweight verification

```bash
.venv-qwen/bin/python -m pytest tests/test_grounded_persona.py tests/test_grounded_runtime.py tests/test_grounded_release.py tests/test_qwen_runtime.py tests/test_qwen_server.py tests/test_frontend.py -q
node --test tests/test_chat_stream.cjs
```

These tests need neither private sources nor model weights. They verify routing,
output provenance, portability, integrity checks, token-budget handling, API
behavior, and streaming. Passing software tests does not reverse the failed
semantic acceptance result above.
