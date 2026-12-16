# Easton Persona v2 — Sanitized Structured Memory Bundle

This runtime bundle (`persona-v2`) powers Easton's hybrid retrieval-and-generation
architecture (`EASTON_FACT_MODE=persona_rag`) and serves as the single source of
truth for the cloud RAFT SFT + DPO post-training pipeline.

## Privacy and Sanitization Guarantees

1. **Zero confidential identifiers**: Employer, venture-fund, incubator, and startup
   names, specific job titles, work cities, due-diligence company names, internal
   project/benchmark/model codenames, generalized non-public project names, unreleased
   manuscripts, phone numbers, email addresses, and personal LinkedIn URLs are
   completely excluded from this bundle and all derived training/evaluation sets.
2. **Unified first-person voice**: All memory units and boundary guardrails use
   natural first-person phrasing ("I" / "我"), eliminating third-person persona
   splits while preserving explicit distinctions among confirmed facts, confirmed
   negatives, unrecorded metrics, confidential boundaries, and personal philosophy.
3. **Integrity verification**: `manifest.json` pins SHA-256 digests of every managed
   file in `persona/persona-v2`, verified before runtime startup or dataset creation.
