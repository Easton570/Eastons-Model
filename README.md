# Transformer Lab

This branch contains the handwritten PyTorch architecture experiments that grew out of the GPT-2 reproduction. The experimental GPT combines RMSNorm, SwiGLU, half-split RoPE and grouped-query attention. A second decoder uses Hugging Face LLaMA parameter names and accepts compatible safetensors checkpoints.

For the personal chatbot and adapter preview, open [Easton on main](https://github.com/Easton570/Eastons-Model/tree/main). For the original 12-layer GPT-2 model, official weights and FastAPI demo, open [GPT-2 From Scratch](https://github.com/Easton570/Eastons-Model/tree/codex/gpt2-from-scratch).

## Run the examples and tests

Use Python 3.11 and a fresh virtual environment. The examples use random weights and the tests generate their own tiny fixtures.

```bash
git clone --single-branch --branch codex/transformer-lab https://github.com/Easton570/Eastons-Model.git
cd Eastons-Model
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python 'Multi-Head Attention.py'
python 'Transformer Block + Stack.py' --tiny
python -m pytest -q
```

## Explore the models

| Source | What to run or study |
| --- | --- |
| [Experimental GPT](gpt2/model.py) | The default configuration uses 12 layers, 12 query heads and 4 KV heads. The training CLI supports random initialization and resuming a matching checkpoint. |
| [LLaMA implementation](llama) | Load a compatible HF-format checkpoint with independent input and output embeddings. The [LLaMA guide](docs/LLAMA.md) covers configuration, RoPE compatibility and generation. |
| [Original GPT-2 reference](legacy/gpt2_model.py) | The numerical tests use this implementation for comparison with the original GPT-2 weights. Those weights have different attention, position and FFN parameters from the experimental GPT. |
| [Training](train.py) | Run next-token training with AdamW, warmup and cosine decay. [Verification](verify_training.py) checks checkpoint recovery. |
| [Optimizer experiments](experiments) | The historical Adam/AdamW comparison expects the original pretrained GPT-2 architecture. Run it in the original GPT-2 checkout using the instructions below. |

### Train a small experimental GPT

The tokenizer loads its public vocabulary and merges on first use. The tiny model trains on the [sample corpus](examples/tiny_corpus.txt). The same tokenizer is required for subsequent checkpoint generation.

```bash
python train.py --tiny --data examples/tiny_corpus.txt \
  --steps 10 --warmup-steps 2 --block-size 32 --batch-size 1 \
  --eval-every 5 --eval-batches 2 --save-every 5 --output checkpoints/tiny.pt
python generate.py --offline --checkpoint checkpoints/tiny.pt \
  --prompt "Once upon a time" --greedy --max-new-tokens 8
```

### Reproduce the optimizer comparison

Start in the Transformer Lab checkout with its Python environment active. The command below makes a separate working copy of the original architecture and places the historical experiment scripts alongside it. The checkpoint download requires about 548 MB.

```bash
git worktree add --detach ../easton-gpt2-optimizers 0326c2abe9f6b2ae5bcd97fc00dbe6dc3f7d376f
mkdir -p ../easton-gpt2-optimizers/experiments
cp experiments/compare_optimizers.py experiments/plot_optimizer_comparison.py ../easton-gpt2-optimizers/experiments/
cd ../easton-gpt2-optimizers
python download_model.py
python experiments/compare_optimizers.py --model assets/gpt2 --output reports/optimizer-comparison
```

The comparison writes the paired metrics and experiment settings under `reports/optimizer-comparison`. Plotting the results also requires matplotlib.

## License

See the [project license](LICENSE) and [model attribution](NOTICE.md).
