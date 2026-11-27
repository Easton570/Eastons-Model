# Research code attribution

Easton570 maintains the project-owned handwritten PyTorch source under the [MIT License](LICENSE).

The original handwritten GPT-2 baseline follows OpenAI's GPT-2 architecture. The optional public GPT-2 checkpoint comes from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The upstream release identifies it as MIT-licensed.

The handwritten LLaMA-compatible decoder loads compatible checkpoints supplied by the user. Each checkpoint retains its upstream license. Transformers, PyTorch and the other dependencies retain their respective licenses.
