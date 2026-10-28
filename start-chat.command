#!/bin/zsh
set -e
TASK_DIR="${0:A:h}"
cd "$TASK_DIR"
if [[ ! -x .venv/bin/python ]]; then
    print 'Create .venv and install requirements.txt as described in README.md.'
    exit 1
fi
exec .venv/bin/python chat.py --offline "$@"
