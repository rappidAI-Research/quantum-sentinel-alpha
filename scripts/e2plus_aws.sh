#!/usr/bin/env bash
# The normal entry point only reads local metadata/data and tokenizes on CPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="${E2PLUS_PYTHON:-.venv/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
stage="${1:-preflight}"
if [ "$#" -gt 0 ]; then shift; fi
case "$stage" in
  intake|prepare)
    exec "$py" -B -m sentinel.garden.e2plus "$stage" "$@"
    ;;
  authored-verify)
    exec "$py" -B -m sentinel.garden.e2plus_authored "$@"
    ;;
  authored-prepare)
    exec "$py" -B -m sentinel.train.e2plus "$stage" "$@"
    ;;
  eval-preflight)
    exec "$py" -B -m sentinel.eval.e2plus preflight "$@"
    ;;
  evaluate)
    exec "$py" -B -m sentinel.eval.e2plus evaluate "$@"
    ;;
  step346-preflight)
    exec "$py" -B -m sentinel.eval.e2plus_step346 preflight "$@"
    ;;
  step346-evaluate)
    exec "$py" -B -m sentinel.eval.e2plus_step346 evaluate "$@"
    ;;
  preflight|freeze|review|authored-freeze)
    tok="${E2PLUS_TOKENIZER_DIR:-${SENTINEL_FOUNDATION_DIR:-}}"
    if [ -z "$tok" ]; then
      tok=$("$py" -B - <<'PY'
from huggingface_hub import snapshot_download
from sentinel.train.config import E2_CONFIG, load_train_config

c = load_train_config(E2_CONFIG)
print(snapshot_download(c.model_id, revision=c.revision, local_files_only=True))
PY
)
    fi
    if [ "$stage" = "review" ]; then
      exec "$py" -B -m sentinel.garden.e2plus_review --tokenizer-dir "$tok" "$@"
    fi
    exec "$py" -B -m sentinel.train.e2plus "$stage" --tokenizer-dir "$tok" "$@"
    ;;
  dry-run)
    exec "$py" -B -m sentinel.train.e2plus "$stage" "$@"
    ;;
  train)
    if [ "${E2PLUS_GPU_APPROVED:-0}" != "1" ]; then
      echo "Separate E2+ GPU approval is required." >&2
      exit 2
    fi
    exec timeout --signal=INT --kill-after=60s "${E2PLUS_TRAIN_LIMIT_SECONDS:-14400}s" \
      "$py" -B -m sentinel.train.e2plus "$stage" "$@"
    ;;
  *)
    echo "Usage: $0 [intake|preflight|prepare|review|authored-verify|authored-prepare|freeze|authored-freeze|dry-run|train|eval-preflight|evaluate|step346-preflight|step346-evaluate] [options]" >&2
    exit 2
    ;;
esac
