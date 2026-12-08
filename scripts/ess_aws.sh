#!/usr/bin/env bash
# ESS-0/ESS-1 on AWS. `materialize` downloads the pinned PatchEval dataset and images (network); it only
# creates and exports containers, it never starts one. GPU inference needs ESS1_GPU_APPROVED=1 and runs under a
# persistent wall-time and cost ledger. The teacher arm is prepared locally and never sent from here.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
py="${ESS_PYTHON:-${Q_PYTHON:-.venv/bin/python}}"
stage="${1:-}"
if [ "$#" -gt 0 ]; then shift; fi
if [ -z "${ESS_TOKENIZER_JSON:-}" ]; then
  # Ornith and Qwen3.5-9B ship byte-identical tokenizer.json files; either pinned snapshot works
  ESS_TOKENIZER_JSON="$("$py" - <<'EOF'
from huggingface_hub import hf_hub_download
from sentinel.foundation_model import load_foundation
f = load_foundation()
print(hf_hub_download(f.model_id, "tokenizer.json", revision=f.revision, local_files_only=True))
EOF
)"
  export ESS_TOKENIZER_JSON
fi
case "$stage" in
  materialize)
    "$py" -B -m sentinel.ess.pilot download
    "$py" -B -m sentinel.ess.pilot materialize
    exec "$py" -B -m sentinel.ess.pilot build --check
    ;;
  baselines|report|protocol|teacher-requests)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.ess.ess1 "$stage" "$@"
    ;;
  run)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.ess.ess1 run "$@"
    ;;
  *)
    echo "Usage: $0 [materialize|baselines|run --arm ornith_e2_step200|qwen_q1_step200|qwen_q1_step346 [--max-hours H]|report|teacher-requests|protocol]" >&2
    exit 2
    ;;
esac
