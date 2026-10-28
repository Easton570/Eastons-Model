# Third-party materials

This repository contains an educational GPT-2 implementation. It is not an official OpenAI or Hugging Face product.

The source code in this repository is distributed under the MIT license. Dependencies retain their own licenses.

Pretrained weights, configuration, vocabulary, and merges are downloaded separately from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2), pinned to revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The upstream model is identified as MIT-licensed. Those files are not committed to this repository; consult the upstream model card and original [OpenAI GPT-2 repository](https://github.com/openai/gpt-2) for attribution, licensing, and intended-use information.

The implementation follows the GPT-2 architecture described in [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). Transformers is used as an independent reference in tests, not as the inference model or tokenizer.
