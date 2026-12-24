# Easton Persona v2: Hybrid Memory RAG + Cloud SFT/DPO → Mac MLX

This guide documents the end-to-end architecture and cloud-to-Mac workflow that
replaces brittle regex literal-card stitching and underfitted closed-book LoRA runs
with **Easton Persona v2**.

## Why Persona v2 resolves hallucinations and semantic confusion

1. **Facts anchored by hybrid retrieval (`persona_rag.py`)**: Instead of forcing a
   4-bit 4B checkpoint to memorize dates, counts, and boundaries closed-book—or
   bypassing the model with rigid clause pasting—`EASTON_FACT_MODE=persona_rag`
   retrieves structured bilingual atomic memories (`persona/persona-v2/memories.json`)
   paired with co-linked epistemic and confidentiality guardrails.
2. **Unified first-person Easton persona (`persona/persona-v2/system.en.txt`)**:
   Eliminates third-person customer-service splits (`"ask Easton directly"`), keeping
   all narratives, clarifications, and privacy refusals in Easton's natural first-person voice.
3. **Full-linear RAFT SFT + DPO (`training/train_cloud_sft_dpo.py`)**:
   - Adapts all 7 Qwen3 linear modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
     `gate_proj`, `up_proj`, `down_proj`) across the top 24–36 layers rather than
     only 4 layers of `q_proj`/`v_proj`.
   - **Stage 1 (RAFT SFT)** trains with assistant-only completion loss masking and
     distractor-injected memory contexts so the model synthesizes relevant memories
     fluently while ignoring unrelated snippets and obeying topic exclusions.
   - **Stage 2 (DPO)** penalizes fabricated quotes/metrics, USD-fund vs. US-work
     conflation, premature graduation/publication claims, third-person splits, and
     role-reversal contradictions.
4. **Zero-leakage privacy firewall (`training/privacy_guard.py`)**: Every memory unit
   and SFT/DPO example is scanned before write and during evaluation so confidential
   organization names, job titles, work cities, project codenames, and contact PII
   never enter the repository or training weights.

---

## Step 1: Train on Google Colab (or any CUDA GPU)

Open [`training/colab_train_easton_v2.ipynb`](../training/colab_train_easton_v2.ipynb)
in Google Colab (recommended runtime: **L4** or **A100** for full BF16 two-stage
composition; **T4 15 GB** automatically uses 4-bit NF4 QLoRA), or run directly on a
Linux CUDA machine:

```bash
pip install -r training/requirements-cloud-train.txt
python3 -m training.build_dataset
python3 -m eval.evaluate_persona_v2
python3 -m training.train_cloud_sft_dpo \
    --num-layers 24 \
    --sft-rank 16 \
    --dpo-rank 8 \
    --sft-epochs 3 \
    --dpo-epochs 2 \
    --output-dir training/outputs/easton-persona-v2
```

When training finishes, the script automatically converts the PEFT checkpoint(s) into
Apple MLX layout (`lora_a: [in, r]`, `lora_b: [r, out]`, `scale = alpha / r`), verifies
every tensor against [`validate_adapter_path`](../qwen_runtime.py), and outputs:

- `training/outputs/easton-persona-v2/easton-persona-v2-mlx.zip`
- `training/outputs/easton-persona-v2/SHA256SUMS.txt`

---

## Step 2: Deploy on your Apple Silicon Mac

1. Ensure the base 4-bit checkpoint is installed (`models/qwen3-4b-instruct-2507-4bit` via `python3 scripts/download_weights.py`).
2. Verify and extract the downloaded MLX adapter into `adapters/`:

```bash
shasum -a 256 -c SHA256SUMS.txt
mkdir -p adapters
unzip -o easton-persona-v2-mlx.zip -d adapters/
```

3. Start (or cleanly restart) Persona v2:

```zsh
./start-persona.command --restart
```

To pull the latest `persona-v2` memories and runtime from `origin/main` and restart in one command later, run:

```zsh
./start-persona.command --sync
```

If the server is already running, verified updates to `persona/persona-v2/memories.json` (either from `git pull` or after running `.venv-qwen/bin/python persona_rag.py --seal`) hot-reload automatically on the next `/api/health` or `/api/chat` call without reloading the 4-bit MLX weights or retraining your existing LoRA adapter.

Open `http://127.0.0.1:8000/`. `/api/health` will report:
- `fact_mode: "persona_rag"`
- `fact_bundle: "persona-v2"`
- `memory_count: 27`
- `adapter_active: true`

---

## Step 3: Run the offline & live acceptance gates

Offline verification (requires no GPU or model weights):

```bash
python3 -m eval.evaluate_persona_v2
```

Live end-to-end verification against your running Mac server:

```bash
python3 -m eval.evaluate_persona_v2 --endpoint http://127.0.0.1:8000
```
