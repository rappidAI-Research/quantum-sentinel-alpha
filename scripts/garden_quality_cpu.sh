#!/usr/bin/env bash
# Keep network acquisition separate from offline CPU processing.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="${PYTHON:-.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
six=artifacts/garden/quality_repairs
out=artifacts/garden/regression_pairs
first="$six/internal/train.patch.chat.jsonl"
second="$out/train.patch.chat.jsonl"
expanded=false
curated=false
if [ "${1:-}" = --expanded ]; then
  expanded=true
  shift
elif [ "${1:-}" = --curated ]; then
  curated=true
  shift
fi
if [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$1" != full ]; }; then
  echo "only full accepts an output path" >&2
  exit 2
fi
case "${1:-}" in
  fetch)
    "$py" -B -m sentinel.garden.quality_repairs "$six/cache" --fetch
    "$py" -B -m sentinel.garden.regression_pairs --fetch
    exit 0 ;;
  build|verify|full) ;;
  *) echo "usage: $0 [--expanded|--curated] fetch|build|verify|full [new-training-file]" >&2; exit 2 ;;
esac
: "${SENTINEL_FOUNDATION_DIR:?Set the local pinned Ornith tokenizer directory}"
regression=("$py" -B -m sentinel.garden.regression_pairs --tokenizer-dir "$SENTINEL_FOUNDATION_DIR" --six "$first")
if [ "$1" = build ]; then
  mkdir -p "$six/internal" "$out"
  if [ ! -e "$first" ]; then
    "$py" -B -m sentinel.garden.quality_repairs "$six/cache" --tokenizer-dir "$SENTINEL_FOUNDATION_DIR" --output "$first"
  fi
  if [ "$curated" = false ] && [ ! -e "$second" ]; then
    "${regression[@]}" --build "$second"
  fi
fi
if [ "$curated" = true ]; then
  second="$out/curated.patch.chat.jsonl"
  regression+=(--curated)
  if [ "$1" = build ] && [ ! -e "$second" ]; then
    "${regression[@]}" --build "$second"
  fi
elif [ "$expanded" = true ]; then
  prior="$second"
  second="$out/expanded.patch.chat.jsonl"
  regression+=(--expanded)
  if [ "$1" = build ] && [ ! -e "$second" ]; then
    "${regression[@]}" --prior "$prior" --build "$second"
  fi
fi
if [ "$1" = full ]; then
  if [ "$#" = 2 ]; then exec "${regression[@]}" --with-base "$second" --output "$2"; fi
  exec "${regression[@]}" --with-base "$second"
fi
exec "${regression[@]}" --verify "$second"
