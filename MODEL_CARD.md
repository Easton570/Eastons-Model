# Easton Model Card

Easton is the model deployment and personal chatbot distributed by **Easton's Model**. Its pretrained weights are the existing **Qwen3-4B-Instruct-2507** checkpoint in **MLX 4-bit** form. This release does not introduce new pretraining or fine-tuning, and does not alter the upstream weight tensors. The Easton name, system prompt, local application, and distribution packaging are project customizations.

## Source and license

- Base model: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Quantized checkpoint: https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit
- Pinned source revision: `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`
- Weight license: Apache License 2.0; the complete text is included as `LICENSE-QWEN`.
- Upstream model card: included in release assets as `UPSTREAM_README.md`.

## Intended use

Local conversational assistance in English and Chinese on Apple Silicon, through the project's FastAPI chat interface. The default deployment targets an M2 Mac with 8GB unified memory, a 4,096-token context budget, and a single active generation. Larger contexts require additional memory.

## Personalization

Easton presents a first-person AI digital counterpart of its creator. The default
grounded mode selects literal clauses from 39 bilingual cards derived from
owner-approved material. General conversation uses a separate server-owned prompt.
Both JSON and streaming chat use the same routing and output validation. The
interface discloses that replies are automated representations, not live messages.

The public runtime bundle is in `persona/grounded-release-v1`. Its hashes are
checked before model loading; private source documents are not runtime dependencies.
Use `EASTON_FACT_MODE=off` for general chat without the fact layer.
Experimental local fine-tuning runs exist, but their adapters are not deployed or
distributed in this release. The served pretrained tensors remain unchanged.
Technical attribution remains in project documentation.

## Distribution

GitHub Release assets contain the original weight file split into parts smaller than 2GiB, all required tokenizer and configuration files, provenance metadata, and `easton-manifest.json`. `download_easton.py` checks each part and the reconstructed weight file using SHA-256. The reconstructed file remains named `model.safetensors`, and the original `qwen3` architecture identifiers are retained for runtime compatibility.

## Limitations

Quantization reduces memory usage and can change numerical outputs compared with full-precision weights. Outputs may contain factual mistakes, incomplete reasoning, or repetition. The Easton branding does not change these limitations. This model is not a substitute for independently verified information in consequential decisions.

This grounded release has not passed overall semantic acceptance. Development
review found 22 instruction/completeness defects among 135 personal replies, despite
all their personal claims having source support. General chat also produced factual
errors and unfinished answers. The fixed corpus does not establish universal
personal-fact coverage. See `docs/GROUNDED_PERSONA.md` for counts and scope.
