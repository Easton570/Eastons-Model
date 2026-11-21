# Attribution and model provenance

Easton's Model is an independent project maintained by Easton570. Easton is the assistant/application name. It is not an official Qwen, Alibaba, Apple, OpenAI, or Hugging Face product.

## Current Easton weights

- Base model: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- Quantized distribution: [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit).
- Pinned conversion revision: `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`.
- License for redistributed Qwen weights, tokenizer, and configuration: Apache License 2.0, reproduced in `LICENSE-QWEN` and included in the release.

The published model tensors are the existing MLX Community quantization. The served weights have no additional pretraining or fine-tuning. Local experimental adapters are not activated or distributed in this release. Assistant naming is supplied through the application and system prompt. Release packaging splits the original file into transport chunks and reconstructs it byte-for-byte, with hashes recorded in the manifest. Runtime architecture and tokenizer metadata retain their upstream identifiers.

The MLX runtime and other dependencies retain their respective licenses. Project-owned source code is MIT-licensed.

## Historical research material

The preserved handwritten GPT-2 baseline follows OpenAI's GPT-2 architecture. Its optional original checkpoint source is `openai-community/gpt2`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, identified upstream as MIT-licensed. That checkpoint is not the default Easton model and is not included in the Easton weight release. Handwritten experimental GPT and LLaMA code is retained for education and architecture experiments.
