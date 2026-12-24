#!/bin/zsh
set -eu
TASK_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$TASK_DIR"

RUN_SHELL="/bin/zsh"
if [ ! -x "$RUN_SHELL" ]; then
    RUN_SHELL="$(command -v zsh || command -v bash || echo /bin/sh)"
fi

DO_SYNC=0
DO_RESTART=0
VERIFY_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --sync)
            DO_SYNC=1
            DO_RESTART=1
            ;;
        --restart)
            DO_RESTART=1
            ;;
        --verify-only)
            VERIFY_ONLY=1
            ;;
        *)
            printf '%s\n' "Usage: ./start-persona.command [--restart] [--sync] [--verify-only]"
            exit 1
            ;;
    esac
done

if [ "$DO_SYNC" -eq 1 ] && [ -z "${EASTON_POST_SYNC:-}" ]; then
    printf '%s\n' "Syncing latest Easton Persona v2 memories and runtime from origin/main..."
    if [ "$(git branch --show-current)" != "main" ]; then
        git checkout main
    fi
    git pull --ff-only
    if [ "$VERIFY_ONLY" -eq 1 ]; then
        EASTON_POST_SYNC=1 exec "$RUN_SHELL" "$TASK_DIR/start-persona.command" --restart --verify-only
    else
        EASTON_POST_SYNC=1 exec "$RUN_SHELL" "$TASK_DIR/start-persona.command" --restart
    fi
fi

PY_BIN="${EASTON_PYTHON_BIN:-.venv-qwen/bin/python}"
if [ ! -x "$PY_BIN" ]; then
    if [ "$VERIFY_ONLY" -eq 1 ]; then
        PY_BIN="python3"
    else
        printf '%s\n' "Create .venv-qwen and install requirements-qwen.txt as described in README.md."
        exit 1
    fi
fi

export CHAT_BACKEND=mlx
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export QWEN_CONTEXT_LENGTH="${QWEN_CONTEXT_LENGTH:-4096}"
export EASTON_FACT_MODE="${EASTON_FACT_MODE:-persona_rag}"
export EASTON_FACTS_PATH="${EASTON_FACTS_PATH:-$TASK_DIR/persona/persona-v2}"

if [ "$EASTON_FACT_MODE" = "persona_rag" ]; then
    "$PY_BIN" - <<'PYTHON'
import os
from pathlib import Path
from eval.evaluate_persona_v2 import run_offline_acceptance
from persona_rag import DEFAULT_PERSONA_V2_BUNDLE

bundle = Path(os.environ["EASTON_FACTS_PATH"]).expanduser().resolve()
is_default = bundle == DEFAULT_PERSONA_V2_BUNDLE.resolve()
report = run_offline_acceptance(
    bundle_path=bundle,
    include_datasets=False,
    check_held_out_cases=is_default,
)
if report["status"] != "passed":
    raise SystemExit(f"Persona v2 RAG preflight failed: {report['failed_cases']}")
if is_default:
    print(
        f"Verified Persona v2 RAG memory bundle ({report['memory_count']} memories, "
        f"{report['passed_cases']}/{report['total_cases']} recall checks passed, 0 privacy leaks)."
    )
else:
    print(f"Verified custom Persona v2 RAG memory bundle ({report['memory_count']} memories, 0 privacy leaks).")
PYTHON
fi

if [ "$VERIFY_ONLY" -eq 1 ]; then
    exit 0
fi

if [ "$DO_RESTART" -eq 1 ]; then
    EASTON_PYTHON_BIN="$PY_BIN" "$RUN_SHELL" "$TASK_DIR/stop-persona.command"
fi

# Check the port before loading a second model into an 8GB machine.
"$PY_BIN" - "${PORT:-8000}" <<'PYTHON'
import socket
import sys
port = int(sys.argv[1])
if not 1 <= port <= 65535:
    raise SystemExit("PORT must be between 1 and 65535.")
with socket.socket() as probe:
    if probe.connect_ex(("127.0.0.1", port)) == 0:
        raise SystemExit(
            f"A server is already running at http://127.0.0.1:{port} "
            "(Persona v2 memories hot-reload automatically; run ./start-persona.command --restart to restart)."
        )
PYTHON

mkdir -p reports
printf '%s\n' "$$" > reports/qwen-server.pid

DEFAULT_ADAPTER="$TASK_DIR/adapters/easton-persona-v2"
if [ -z "${QWEN_ADAPTER_PATH:-}" ] && [ -f "$DEFAULT_ADAPTER/adapters.safetensors" ] && [ -f "$DEFAULT_ADAPTER/adapter_config.json" ]; then
    export QWEN_ADAPTER_PATH="$DEFAULT_ADAPTER"
    printf '%s\n' "Loading Easton Persona v2 with fine-tuned MLX adapter at $DEFAULT_ADAPTER"
else
    printf '%s\n' "Loading Easton Persona v2 hybrid memory mode (place exported adapter in adapters/easton-persona-v2 to enable LoRA)."
fi

exec "$PY_BIN" -m uvicorn server:app --host 127.0.0.1 --port "${PORT:-8000}" --workers 1
