#!/usr/bin/env bash
# E3 on AWS. Preflights are CPU-only. Each GPU stage needs its own approval variable.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="${E3_PYTHON:-.venv/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
stage="${1:-ab-preflight}"
if [ "$#" -gt 0 ]; then shift; fi
tok="${E3_TOKENIZER_DIR:-${SENTINEL_FOUNDATION_DIR:-}}"
if [ -z "$tok" ]; then
  tok=$("$py" -B - <<'PY'
from huggingface_hub import snapshot_download
from sentinel.train.config import E2_CONFIG, load_train_config

c = load_train_config(E2_CONFIG)
print(snapshot_download(c.model_id, revision=c.revision, local_files_only=True))
PY
)
fi
case "$stage" in
  ab-preflight) exec "$py" -B -m sentinel.eval.e3 preflight --tokenizer-dir "$tok" "$@" ;;
  ab-run) exec "$py" -B -m sentinel.eval.e3 run --tokenizer-dir "$tok" "$@" ;;
  ab-report) exec "$py" -B -m sentinel.eval.e3 report --tokenizer-dir "$tok" "$@" ;;
  c-preflight) exec "$py" -B -m sentinel.train.e3c preflight --tokenizer-dir "$tok" "$@" ;;
  c-train) exec "$py" -B -m sentinel.train.e3c train --tokenizer-dir "$tok" "$@" ;;
  c-evaluate) exec "$py" -B -m sentinel.train.e3c evaluate --tokenizer-dir "$tok" "$@" ;;
  d-preflight) exec "$py" -B -m sentinel.eval.e3d preflight --tokenizer-dir "$tok" "$@" ;;
  d-run) exec "$py" -B -m sentinel.eval.e3d run --tokenizer-dir "$tok" "$@" ;;
  d2-preflight) exec "$py" -B -m sentinel.eval.e3d2 preflight --tokenizer-dir "$tok" "$@" ;;
  d2-run) exec "$py" -B -m sentinel.eval.e3d2 run --tokenizer-dir "$tok" "$@" ;;
  *)
    echo "Usage: $0 [ab-preflight|ab-run|ab-report|c-preflight|c-train|c-evaluate|d-preflight|d-run|d2-preflight|d2-run] [options]" >&2
    exit 2
    ;;
esac
