#!/bin/zsh
set -e
TASK_DIR="${0:A:h}"
cd "$TASK_DIR"
if [[ ! -x .venv/bin/python ]]; then
    print 'Create .venv and install requirements-web.txt as described in README.md.'
    exit 1
fi
exec .venv/bin/python serve.py --offline --open "$@"
