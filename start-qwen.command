#!/bin/zsh
set -e
TASK_DIR="${0:A:h}"
cd "$TASK_DIR"
if [[ ! -x .venv-qwen/bin/python ]]; then
    print 'Create .venv-qwen and install requirements-qwen.txt as described in README.md.'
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
export EASTON_FACT_MODE="${EASTON_FACT_MODE:-grounded}"
exec .venv-qwen/bin/python -m uvicorn server:app --host 127.0.0.1 --port "${PORT:-8000}" --workers 1
