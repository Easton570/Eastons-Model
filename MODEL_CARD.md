# Easton Model Card

Easton is the model deployment and personal chatbot distributed by **Easton's Model**. Its pretrained weights are the existing **Qwen3-4B-Instruct-2507** checkpoint in **MLX 4-bit** form. This release does not introduce new pretraining or fine-tuning, and does not alter the upstream weight tensors. The Easton name, system prompt, local application, and distribution packaging are project customizations.

## Source and license

- Base model: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Quantized checkpoint: https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit
- Pinned source revision: `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`
- Weight license: Apache License 2.0; the complete text is included as `LICENSE-QWEN`.
- Upstream model card: included in release assets as `UPSTREAM_README.md`.

## Intended use

Local conversational assistance in English and Chinese on Apple Silicon, through the project's FastAPI chat interface. The default deployment targets an M2 Mac with 8GB unified memory, a 2,048-token context budget, and a single active generation. Larger contexts require additional memory.

## Distribution

GitHub Release assets contain the original weight file split into parts smaller than 2GiB, all required tokenizer and configuration files, provenance metadata, and `easton-manifest.json`. `download_easton.py` checks each part and the reconstructed weight file using SHA-256. The reconstructed file remains named `model.safetensors`, and the original `qwen3` architecture identifiers are retained for runtime compatibility.

## Limitations

Quantization reduces memory usage and can change numerical outputs compared with full-precision weights. Outputs may contain factual mistakes, incomplete reasoning, or repetition. The Easton branding does not change these limitations. This model is not a substitute for independently verified information in consequential decisions.
