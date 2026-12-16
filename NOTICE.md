# Attribution and Model Provenance

Easton's Model is an independent open-source project maintained by Easton570. Easton is the application and personal counterpart name; it is not an official Qwen, Alibaba, Apple, OpenAI, or Hugging Face product.

## Foundation Weights

- Base model: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- Quantized MLX distribution: [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) (revision `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`)
- Redistributed Qwen weights, tokenizer, and configuration are licensed under Apache License 2.0 (`LICENSE-QWEN`).

Release assets in `easton-v1.0.0` split the upstream quantized weights into verified chunks reconstructed byte-for-byte by `scripts/download_weights.py`. Project-owned source code is MIT-licensed (`LICENSE`).

## Historical Architecture Branches

From-scratch PyTorch implementations of GPT-2 small (`codex/gpt2-from-scratch`) and modern Transformer/LLaMA blocks (`codex/transformer-lab`) are preserved on dedicated branches for architecture reproduction and study.
