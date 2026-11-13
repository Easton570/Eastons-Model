# Personal chatbot implementation plan

Status: historical GPT-2 proposal, superseded for general chat by the Easton MLX backend. RAG and personal-data training remain unimplemented. This document does not implement the service, run
training, change existing training defaults, or publish anything to GitHub.

## Objective and constraints

Build an English-first personal-information assistant using the handwritten
GPT-2 small model, its existing official pretrained weights, and the existing
FastAPI application. Answer questions about approved biography, projects, and
research interests with inspectable sources. Represent the product as an AI
assistant for the owner, not as the human personally replying.

Preserve the handwritten generator. An optional frozen embedding encoder is a
separate retrieval component, not a replacement for the generator. Start with
local files and a local index; no paid inference API or hosted vector database
is required. CPU inference is supported, but latency must be measured on the
actual machine. Full-parameter training may be slow and memory constrained.

## ADR-001: Retrieval first, then evidence-conditioned SFT

Status: proposed.

Decision: establish a retrieval/FAQ baseline and a held-out evaluation set before
training. Run base GPT-2 with retrieved and oracle evidence. If it cannot use
correct evidence, perform supervised fine-tuning on evidence/question/answer
examples. Keep factual updates in the knowledge base; use SFT to improve the
answering behavior and style.

Consequences: facts can be updated and traced without retraining. Retrieval and
generation failures can be measured separately. However, base GPT-2 is an English
continuation model; retrieval alone does not make it follow instructions or
guarantee correct answers. SFT also requires independent verification.

Alternatives: SFT alone makes updates and provenance harder. Training from random
initialization is unnecessary for this application. A larger instruction model
would be a different generator and is outside this handwritten-GPT-2 plan.

## Request flow

```mermaid
flowchart LR
    UI[Existing chat page] --> API[FastAPI personal-chat endpoint]
    API --> RET[Retrieve approved evidence]
    KB[Versioned local knowledge index] --> RET
    RET --> POLICY{Answer policy}
    POLICY -->|Approved FAQ match| FAQ[Reviewed answer]
    POLICY -->|Insufficient evidence| NO[Fixed abstention or clarification]
    POLICY -->|Generation enabled| PACK[Token-budgeted prompt]
    PACK --> GPT[Handwritten GPT-2: base or SFT checkpoint]
    GPT --> RES[Reply and retrieved-source metadata]
    FAQ --> RES
    NO --> RES
    RES --> UI
```

## ADR-002: Extend the existing FastAPI app, without a new serving stack

Status: proposed.

Add `POST /api/personal-chat` alongside the existing `POST /api/chat`. Reuse the
existing request fields (`message`, `history`, decoding controls), response fields
(`reply`, `history`, `elapsed_ms`), application lifespan, worker thread, model
instance, and inference lock. The existing general-chat endpoint remains usable.

Load the approved index, profile settings, and optional embedding encoder once
during lifespan startup. Serialize the first version's retrieval/generation work
with the existing lock; return the existing 429 response when busy. Health checks
remain responsive. Keep one server worker to avoid duplicate model allocations.

Extend the personal response with:

```json
{
  "reply": "I built a handwritten GPT-2 model and connected it to FastAPI.",
  "history": [],
  "elapsed_ms": 0,
  "answer_mode": "generated",
  "sources": [
    {"id": "project_gpt2", "title": "GPT-2 project", "url": null,
     "excerpt": "The project implements GPT-2 and serves it through FastAPI."}
  ],
  "knowledge_version": "example-v1"
}
```

This is a schema example, not a measured response. Allowed answer modes are
`generated`, `faq`, `excerpt`, and `insufficient_evidence`. Sources are constructed
from index metadata by the server, never from generated URLs. Display them as
retrieved sources: attaching a document does not prove every generated claim.
The response history should contain the actual retained turns, as today.

The frontend switches its request to the personal endpoint and adds a compact
source list and answer-mode label. Streaming is a later UI feature; the current
generator returns a completed sequence and must not be described as streaming.

Proposed modules under the repository root:

| Module | Responsibility |
|---|---|
| `personal/knowledge.py` | Approved documents, metadata, versions, deletion/rebuild rules |
| `personal/retrieval.py` | `search(query) -> list[Evidence]` |
| `personal/prompting.py` | Preserve evidence/question within the context budget |
| `personal/service.py` | FAQ matching, abstention, retrieval, generation and source assembly |
| `prepare_personal_index.py` | Offline document validation, chunking and index creation |
| `train_persona.py` | Evidence-conditioned SFT using the handwritten GPT class |
| `evaluate_personal.py` | Retrieval, oracle-evidence and end-to-end evaluations |

These modules are proposed, not created by this document. Existing `serve.py`
already supports `--checkpoint`, so an SFT checkpoint can use the current loader.
The SFT exporter must retain the model config and tokenizer fingerprint required
by that loader. Distinguish its resumable training format from plain-text training.

## ADR-003: Small, local retrieval index

Status: proposed.

Use Markdown or JSONL for reviewed source documents and SQLite or JSONL for
metadata. For semantic retrieval, use a frozen
`sentence-transformers/all-MiniLM-L6-v2` encoder and a normalized NumPy vector
matrix. For a small personal corpus this avoids an external vector service.
An approved FAQ exact/alias match provides a deterministic first path. Add lexical
search or reranking only if measured failures on names and paraphrases justify it.

Initial parameters to evaluate, not guaranteed optimal settings:

- Split on headings/paragraphs into roughly 120-160 GPT-2 tokens, with about 20
  tokens of overlap only where needed to preserve context.
- Also check the embedding tokenizer's length limit; its tokens are not GPT-2
  tokens. MiniLM's default input truncation is 256 word pieces.
- Retrieve five candidates, deduplicate overlapping passages, and fit the best
  two or three into the evidence budget.
- Choose acceptance thresholds on a development set. Cosine similarity is not
  a calibrated probability of answerability; do not label it as confidence.
- Ambiguous questions get a clarification. Include a short recent user question
  when resolving an explicit follow-up; prior generated answers are not facts.
- Rebuild the versioned index offline after changes. Atomically replace it and
  ensure deleted/superseded records no longer appear. No public ingestion API is
  needed for the first version.

## Context budgeting: required change

The existing chat function drops history and then keeps `tokens[-budget:]`.
Simply prepending personal documents would allow them to be silently discarded.
The personal prompt builder must pack components before generation.

With the current 1,024-token window, reserve up to 128 output tokens, so the final
encoded input must be at most 896 tokens. A starting allocation is:

| Component | Approximate maximum GPT-2 tokens |
|---|---:|
| Identity, brief rules, delimiters | 96 |
| Retrieved evidence, including identifiers | 400 |
| Recent complete conversation turns | 160 |
| Current question | 128 |
| Generated answer | 128 |

The remaining 112 tokens provide headroom. Re-encode the complete prompt and
enforce the actual total; separate token counts do not replace this final check.
Drop older history first, then lower-ranked evidence. Keep the identity, current
question, and useful evidence intact. If the question alone exceeds its allowed
budget, request a shorter question instead of silently cropping it. Reject any
invalid packed prompt before calling generation, avoiding sliding-window loss
of evidence during the response.

Use a consistent plain-text `Notes / Human / Assistant` format during both SFT
and inference. GPT-2 has no built-in system-message hierarchy or modern chat
template. Prompt rules alone are not an enforcement mechanism.

## Personal materials to prepare

Suggested initial quantities are planning targets, not minimums or guarantees.

| Material | Suggested initial preparation | Purpose |
|---|---|---|
| Approved biography | One 300-600-word English profile | Identity and factual answers |
| Education and experience | One dated, reviewed timeline | Roles, institutions and dates |
| Projects | 3-10 summaries, 150-400 words each | Goal, own contribution, stack, result, links |
| Research interests | 5-10 topics with short explanations | Interests and reasons |
| Selected writing | 5-20 articles/notes, if available | Knowledge and writing examples |
| Reviewed FAQ | 50-100 distinct questions and answers | Reliable answers and evaluation seeds |
| Style examples | 30-80 short answers written/approved by the owner | Tone, length and explanation style |
| Public contact and links | An explicit allowlist | Controlled contact answers |
| Unknowns and boundaries | 20-40 questions with intended refusal/clarification | Avoid invented personal facts |

Start with existing accurate materials rather than manufacturing a target word
count. English-first is a scope choice aligned with the base GPT-2 checkpoint.
Chinese-only or bilingual generation requires a separate capability evaluation;
a multilingual retriever alone does not solve the generator's language limits.

Each source record needs a stable ID, title, content, public source URL if any,
update date, version, and explicit permission to appear in the public chatbot.
Use placeholders until the owner confirms the contents:

```json
{
  "id": "project_gpt2",
  "title": "GPT-2 project",
  "text": "I implemented GPT-2 from scratch and connected it to FastAPI.",
  "source_url": null,
  "updated_at": "YYYY-MM-DD",
  "version": 1,
  "visibility": "public",
  "approved": false
}
```

This example must be approved before indexing. Index only approved public
records for the public app. Keep raw personal documents, training datasets,
indexes, and generated checkpoints out of the public source repository unless
their publication is separately intended. Do not automatically ingest visitors'
messages into the owner's factual knowledge or training data.

## SFT data and training

Only begin SFT after the retrieval and oracle-evidence evaluations identify a
generator failure. An initial pilot can use a few hundred carefully reviewed
examples; expand toward 500-1,500 diverse examples if useful. Repeating the same
facts or paraphrases is not equivalent to increasing data diversity.

Use evidence-conditioned examples, not just a concatenation of personal essays:

```json
{
  "id": "qa_gpt2_serving_01",
  "group_id": "project_gpt2_serving",
  "type": "supported",
  "question": "How can visitors use your GPT-2 project?",
  "evidence": [
    {"id": "project_gpt2", "text": "The handwritten GPT-2 model is connected to a chat webpage through FastAPI."}
  ],
  "answer": "They can use the chat webpage, which sends requests to my GPT-2 model through FastAPI.",
  "source_ids": ["project_gpt2"],
  "approved": false
}
```

Include supported questions, paraphrases, short introductions, multi-turn
references, irrelevant distractors, ambiguous questions, and genuinely
unanswerable questions. An unanswerable example uses no supporting evidence and
an approved answer such as `I do not have that information in the provided notes.`
Use generic or explicitly synthetic contexts where needed to test following the
supplied evidence rather than memorizing the owner's identity. Human-review any
machine-generated augmentation against its source.

Split by source/fact/topic groups before paraphrasing or chunking, approximately
80/10/10 when the group count permits. Keep all variants of an example together.
A held-out question may retrieve its evidence from the knowledge index; that is
the intended RAG task. Its labeled question/answer pair must not enter SFT train.
Include some documents absent from SFT but available in the retrieval index to
test the ability to use newly supplied facts.

Training changes required:

- The current GPT forward method returns logits only. Do not pass Hugging Face
  `labels` or trainer-specific arguments to it as if it were a Transformers model.
- Tokenize the prompt and answer consistently; mask prompt and padding labels
  with `-100`. Supervise the answer and its genuine EOS token.
- Shift exactly once. For unshifted full sequences, compare `logits[:, :-1]`
  against `labels[:, 1:]`. Existing plain-text `get_batch` already pre-shifts
  targets; do not apply another shift to those targets.
- Right-pad if batching examples, masking padding by lengths/positions. If EOS
  is reused as the padding ID, do not mask every EOS token indiscriminately.
- Use token-weighted answer loss for evaluation. Skip or reject examples with
  no supervised answer tokens. Never truncate away the entire target answer.
- Preserve AdamW, peak LR `5e-5`, matrix decay `0.1`, no bias/LayerNorm decay,
  and norm clipping `1.0` as the initial configuration.
- Start with batch 1, a feasible sequence cap such as 512, and gradient
  accumulation 8. Prompt format must match serving; adjust evidence budgets
  within the training cap. Profile memory before increasing sequence length.
- Try 1-3 epochs with evaluation after each epoch. Calculate optimizer updates
  from data size, effective batch size and epochs; do not blindly run 2,000 steps.
  For example, 800 training examples, effective batch 8 and three epochs mean
  300 updates, with a possible 30-update warmup. Retain the existing cosine
  endpoint at 10% of peak. This is a proposed starting experiment.
- Save a separate best checkpoint plus config, tokenizer fingerprint, dataset
  version, optimizer identity, sampling/RNG state and schedule settings.
  Evaluate multiple seeds for any claimed improvement.

## Evaluation and release criteria

Prepare 50-100 independent, owner-reviewed evaluation questions before tuning,
including supported questions, unseen paraphrases, unknown facts, ambiguous
follow-ups, long inputs, and questions about updated/deleted facts. Separate a
development set for thresholds/model selection from a final held-out test set.

Run these comparisons on the same questions and decoding settings:

| Generator | Retrieval off | Retrieval on |
|---|---|---|
| Base GPT-2 | Baseline A | Baseline B |
| SFT GPT-2 | Baseline C | Candidate D |

Also supply manually verified correct evidence to the generator (oracle
evidence). If it fails there, improving retrieval will not fix that failure.
Start with deterministic decoding (`do_sample=False`) to compare systems; this
does not itself make answers factual.

Measure retrieval Recall@5 and inclusion of gold evidence in the final packed
prompt; answer factual correctness/support; appropriate abstention and false
refusals; invented facts; repetition/empty outputs; latency; and generated-answer
coverage. Report FAQ/excerpt answers separately from GPT-2-generated answers.
Do not let high fallback usage conceal low generation capability. Evaluate
answer-only validation loss/perplexity as training diagnostics, not the primary
product metric.

Provisional acceptance targets to calibrate, not measured results: retrieval
Recall@5 at least 90% on answerable development questions; no invented critical
personal facts on the reviewed test set; and at least 90% appropriate handling
of unanswerable test questions. Report counts and coverage as well as rates.
Enable open-ended generation only if it clears the agreed factuality checks;
otherwise retain reviewed FAQ/excerpt answers for public use.

Implementation checks must cover token budgets and pinned evidence, source IDs
and versions, public-only indexing, deletion/rebuild behavior, abstention,
assistant-label masking and EOS, one-token shifting, exact SFT resume, existing
API compatibility, 429 serialization, responsive health checks, and loading an
SFT checkpoint through the existing serving loader.

## Delivery sequence

1. Review public materials and prepare the independent evaluation questions.
2. Build the offline index and inspect retrieved passages without generation.
3. Add the personal endpoint, budgeted prompt, FAQ/abstention paths and sources.
4. Run base-model, retrieval and oracle-evidence evaluations.
5. If needed, build reviewed SFT data and run a small training pilot.
6. Compare the four variants, review errors, and select a checkpoint/policy.
7. Publish only after reviewing the working result and approved public material.

## References

- [GPT-2 model card](https://huggingface.co/openai-community/gpt2)
- [Retrieval-Augmented Generation paper](https://arxiv.org/abs/2005.11401)
- [Sentence Transformers retrieval guidance](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
- [MiniLM embedding model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [SFT objective, shifting and masking](https://huggingface.co/docs/trl/en/sft_trainer)
