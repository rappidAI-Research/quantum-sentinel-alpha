#!/usr/bin/env bash
# Sentinel Garden v8 on AWS (docs/GARDEN_V8_TRAINING.md). `materialize` rebuilds the code-bearing export from the
# committed v8 metadata (network for pinned sources only). `plan` is CPU only. `train` needs separate owner GPU
# approval (GARDEN_V8_TRAIN_APPROVED=1) and runs under a persistent wall-time and cost ledger per arm that spans
# resumed attempts; rerunning the same command resumes from the last checkpoint.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="${GARDEN_V8_PYTHON:-${Q_PYTHON:-.venv/bin/python}}"
stage="${1:-}"
if [ "$#" -gt 0 ]; then shift; fi
arm=""
args=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --arm) arm="${2:-}"; shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
config() {
  case "$arm" in
    primary|control) echo "configs/train/qlora_qwen35_9b_garden_v8_${arm}.yaml" ;;
    *) echo "use --arm primary|control" >&2; exit 2 ;;
  esac
}
case "$stage" in
  materialize)
    # ESS_TOKENIZER_JSON: the pinned foundation tokenizer.json (prompt budget of the reconstructed inputs)
    "$py" -B -m sentinel.ess.pilot download
    "$py" -B -m sentinel.garden.v8.factory materialize "${args[@]}"
    "$py" -B -m sentinel.garden.v8.factory rebuild
    exec "$py" -B -m sentinel.garden.v8.assemble build --check
    ;;
  plan)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.garden_v8 plan --config "$(config)" "${args[@]}"
    ;;
  train)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.garden_v8 train --config "$(config)" "${args[@]}"
    ;;
  *)
    echo "Usage: $0 [materialize | plan --arm primary|control | train --arm primary|control [--max-hours H]]" >&2
    exit 2
    ;;
esac
