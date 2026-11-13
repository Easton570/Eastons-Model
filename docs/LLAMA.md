# Handwritten LLaMA assembly

The `llama` package assembles RMSNorm, SwiGLU, half-split RoPE, and grouped query
attention into a complete decoder. All forward computation uses the handwritten
PyTorch implementation. Transformers is used only for reference tests and, in
the text-generation CLI, the checkpoint's tokenizer.

The existing `gpt2` implementation records the earlier architecture experiments.
Its GPT-2 loader, training CLI, and FastAPI application retain their existing
entry points. Use the new `llama` package and `generate_llama.py` for this model.

## Architecture and weight names

The decoder computes:

```text
model.embed_tokens
  -> model.layers[i]:
       x = x + self_attn(input_layernorm(x))
       x = x + mlp(post_attention_layernorm(x))
  -> model.norm
  -> lm_head
```

Representative checkpoint keys are:

```text
model.embed_tokens.weight
model.layers.0.input_layernorm.weight
model.layers.0.self_attn.q_proj.weight
model.layers.0.self_attn.k_proj.weight
model.layers.0.self_attn.v_proj.weight
model.layers.0.self_attn.o_proj.weight
model.layers.0.post_attention_layernorm.weight
model.layers.0.mlp.gate_proj.weight
model.layers.0.mlp.up_proj.weight
model.layers.0.mlp.down_proj.weight
model.norm.weight
lm_head.weight
```

- All attention and MLP projections are bias-free.
- `lm_head.weight` and `model.embed_tokens.weight` are independent Parameters.
  Both must appear in the checkpoint; loading never replaces one with the other.
- HF LLaMA Linear matrices load directly, with no transposition or Q/K permutation.
  This loader accepts HF-converted weights, not raw Meta-format checkpoints.
- RoPE uses `rotate_half`: the first and second halves are paired. Full-width
  cosine/sine tables are precomputed once per model and shared by every layer.
  They are nonpersistent buffers, reconstructed from the saved configuration.
- Q and compact K are rotated before K/V expansion. `repeat_kv` produces contiguous
  groups, such as `kv0, kv0, kv1, kv1`.
- RMSNorm statistics and attention softmax use float32, matching the reference
  HF LLaMA computation. Initialization uses `initializer_range`, without the
  earlier GPT-2 residual projection scaling.

## Create a small trainable model

```python
import torch
from llama import LlamaConfig, LlamaForCausalLM

config = LlamaConfig(
    vocab_size=71,
    hidden_size=24,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=32,
    rope_theta=10000.0,
    rms_norm_eps=1e-5,
)
model = LlamaForCausalLM(config)
input_ids = torch.randint(0, config.vocab_size, (2, 8))
logits = model(input_ids)  # [batch, sequence, vocabulary], without softmax
loss = torch.nn.functional.cross_entropy(
    logits[:, :-1].reshape(-1, config.vocab_size), input_ids[:, 1:].reshape(-1)
)
loss.backward()
assert model.lm_head.weight is not model.model.embed_tokens.weight
```

The no-argument configuration keeps the experiment's 768 hidden units, 12 layers,
12 query heads, 4 KV heads, intermediate width 2048, and context length 1024.
These are experimental defaults, not the dimensions of a particular pretrained
LLaMA release. Always use its actual `config.json` when loading a checkpoint.

## Load HF-format weights

```python
from llama import from_pretrained

model = from_pretrained("/path/to/hf-llama-checkpoint", local_files_only=True)
```

The loader supports `config.json` plus either `model.safetensors` or
`model.safetensors.index.json` and its referenced shards. It derives the vocabulary,
hidden size, MLP width, head counts, layer count, context length, RMS epsilon, and
RoPE base from the HF configuration. It validates the entire key/shape set before
copying weights. It returns an evaluation-mode model.

An explicit HF repository ID is also accepted. Pass `revision` to select a commit;
gated repositories require access through the user's existing Hugging Face login.
There is no default remote model download. The loader materializes parameters
directly in the requested dtype, avoiding a temporary full float32 model when
loading half-precision weights. Destination weights and source safetensors still
coexist; it does not provide quantization or offloading.

For an already available HF state dictionary:

```python
from llama import LlamaForCausalLM, config_from_huggingface, load_llama_weights

config = config_from_huggingface(hf_model.config.to_dict())
model = LlamaForCausalLM(config)
load_llama_weights(model, hf_model.state_dict())
```

## Generate text

Install the base requirements and the tested tokenizer/reference dependency:

```bash
python -m pip install -r requirements.txt 'transformers==4.57.1'
python generate_llama.py --model /path/to/hf-llama-checkpoint --offline \
  --prompt "Hello" --max-new-tokens 32 --greedy
```

The checkpoint directory must also contain its HF tokenizer files. The CLI uses
that tokenizer's EOS ID, not GPT-2's EOS ID. It prints only the completion. The
existing autoregressive sampler recomputes the visible context at each step and
uses its existing sliding-window behavior when the context limit is reached.

## Model choice for an M2 with 8 GB of memory

An 8B model requires roughly 16 GB just for unquantized FP16/BF16 weights. This
exceeds 8 GB of unified memory before activations, the runtime, and macOS. A 4-bit
GGUF or MLX conversion requires a different loader/runtime; it cannot be passed
to this safetensors loader as a drop-in checkpoint.

[TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
is a smaller compatibility candidate, not a Meta Llama-3 model. Its published
configuration uses this exact architecture subset: 22 layers, hidden size 2048,
intermediate size 5632, 32 query heads, 4 KV heads, RoPE base 10000 without scaling,
and an untied output head. Its safetensors file is approximately 2.2 GB. Runtime
memory exceeds the weight size; CPU latency has not been benchmarked here.

For a downloaded checkpoint and short completion smoke test:

```bash
python generate_llama.py --model /path/to/TinyLlama-1.1B-Chat-v1.0 --offline \
  --device cpu --dtype bfloat16 --prompt "The capital of France is" \
  --max-new-tokens 8 --greedy
```

Use the tokenizer's chat template for chat-style prompts. This CLI currently
accepts a plain completion prompt. The offline verification described below uses
tiny reference models, not downloaded TinyLlama or Meta pretrained weights.

## Compatibility boundary and verification

This version supports the standard, unscaled LLaMA decoder with full-head RoPE,
SiLU/SwiGLU, bias-free projections, and untied input/output embeddings. It rejects
scaled RoPE variants (including `llama3`, linear, and dynamic scaling), tied-head
configurations, quantized weights, sliding-window attention, and nonstandard head
dimensions. Matching module names alone does not make all LLaMA releases compatible.

Inputs are unpadded token batches of equal length. There is no padding mask,
custom position offset, or KV cache in this version. Chat templates and instruction
following depend on the selected model and tokenizer; the CLI performs completion.

The offline tests build independent, randomly initialized tiny HF LLaMA models,
copy their weights, and compare logits and gradients. They also test single and
sharded safetensors, strict loading, independent output weights, training, and
generation. These tests establish implementation/format parity, not pretrained
language quality or a download of a real multi-billion-parameter checkpoint.

```bash
python -m pytest -q tests/test_llama.py tests/test_llama_pretrained.py
```

The earlier GPT-2 parity tests still target the original architecture and retain
their four known failures after the prior architectural replacements.
