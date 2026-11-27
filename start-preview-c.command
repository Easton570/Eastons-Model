#!/bin/zsh
set -eu
cd "${0:A:h}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
print "Easton Preview C will be available at http://127.0.0.1:8011/ when the model is ready."
exec .venv-qwen/bin/python -m experiments.serve_semantic_transfer --preview-c
