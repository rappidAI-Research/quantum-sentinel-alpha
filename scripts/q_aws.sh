#!/usr/bin/env bash
# Q0/Q1 foundation transfer on AWS. Only `download` uses the network. Each GPU stage needs its own approval
# variable and runs under a persistent wall-time and cost ledger that spans resumed attempts.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="${Q_PYTHON:-.venv/bin/python}"
stage="${1:-preflight}"
if [ "$#" -gt 0 ]; then shift; fi
if [ "$stage" != "download" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
case "$stage" in
  download|identity|preflight|q0|eval|train|export)
    exec "$py" -B -m sentinel.eval.q "$stage" "$@"
    ;;
  *)
    echo "Usage: $0 [download|identity|preflight|q0|train --until 200|346|eval --stage q1-step200|q1-step346|export] [--max-hours H]" >&2
    exit 2
    ;;
esac
