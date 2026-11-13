#!/bin/zsh
set -e
TASK_DIR="${0:A:h}"
exec "$TASK_DIR/start-qwen.command" "$@"
