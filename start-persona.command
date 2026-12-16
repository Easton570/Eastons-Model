#!/bin/zsh
set -eu
TASK_DIR="${0:A:h}"
cd "$TASK_DIR"

if [[ ! -x .venv-qwen/bin/python ]]; then
    print "Create .venv-qwen and install requirements-qwen.txt as described in README.md."
    exit 1
fi

# Check the port before loading a second model into an 8GB machine.
.venv-qwen/bin/python - "${PORT:-8000}" <<'PYTHON'
import socket
import sys
port = int(sys.argv[1])
if not 1 <= port <= 65535:
    raise SystemExit("PORT must be between 1 and 65535.")
with socket.socket() as probe:
    if probe.connect_ex(("127.0.0.1", port)) == 0:
        raise SystemExit(f"A server is already running at http://127.0.0.1:{port}. No second model was loaded.")
PYTHON

mkdir -p reports
print $$ > reports/qwen-server.pid

export CHAT_BACKEND=mlx
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export QWEN_CONTEXT_LENGTH="${QWEN_CONTEXT_LENGTH:-4096}"
export EASTON_FACT_MODE="${EASTON_FACT_MODE:-persona_rag}"
export EASTON_FACTS_PATH="${EASTON_FACTS_PATH:-$TASK_DIR/persona/persona-v2}"

DEFAULT_ADAPTER="$TASK_DIR/adapters/easton-persona-v2"
if [[ -z "${QWEN_ADAPTER_PATH:-}" && -f "$DEFAULT_ADAPTER/adapters.safetensors" && -f "$DEFAULT_ADAPTER/adapter_config.json" ]]; then
    export QWEN_ADAPTER_PATH="$DEFAULT_ADAPTER"
    print "Loading Easton Persona v2 with fine-tuned MLX adapter at $DEFAULT_ADAPTER"
else
    print "Loading Easton Persona v2 hybrid memory mode (place exported adapter in adapters/easton-persona-v2 to enable LoRA)."
fi

exec .venv-qwen/bin/python -m uvicorn server:app --host 127.0.0.1 --port "${PORT:-8000}" --workers 1
