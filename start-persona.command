#!/bin/zsh
set -eu
TASK_DIR="${0:A:h}"
cd "$TASK_DIR"
export EASTON_FACT_MODE="${EASTON_FACT_MODE:-persona_rag}"
export EASTON_FACTS_PATH="${EASTON_FACTS_PATH:-$TASK_DIR/persona/persona-v2}"
DEFAULT_ADAPTER="$TASK_DIR/adapters/easton-persona-v2"
if [[ -z "${QWEN_ADAPTER_PATH:-}" && -f "$DEFAULT_ADAPTER/adapters.safetensors" && -f "$DEFAULT_ADAPTER/adapter_config.json" ]]; then
    export QWEN_ADAPTER_PATH="$DEFAULT_ADAPTER"
    print "Loading Easton Persona v2 with fine-tuned MLX adapter at $DEFAULT_ADAPTER"
else
    print "Loading Easton Persona v2 hybrid memory mode (place exported adapter in adapters/easton-persona-v2 to enable LoRA)."
fi
exec "$TASK_DIR/start-qwen.command" "$@"
