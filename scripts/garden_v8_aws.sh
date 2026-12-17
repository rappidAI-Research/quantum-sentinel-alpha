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
    --arm)
      if [ "$stage" = v81-preflight ]; then args+=(--arm "${2:-}"); else arm="${2:-}"; fi
      shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
config() {
  case "$arm" in
    primary|control) echo "configs/train/qlora_qwen35_9b_garden_v8_${arm}.yaml" ;;
    *) echo "use --arm primary|control" >&2; exit 2 ;;
  esac
}
v81config() {
  case "$arm" in
    d1_qwen_v8_control_s2) echo "configs/train/qlora_qwen35_9b_garden_v81_d1_v8_control_s2.yaml" ;;
    d1_qwen_v81_control_s1234) echo "configs/train/qlora_qwen35_9b_garden_v81_d1_control_s1234.yaml" ;;
    d1_qwen_v81_control_s2) echo "configs/train/qlora_qwen35_9b_garden_v81_d1_control_s2.yaml" ;;
    d2_ornith_v81_control_s1234) echo "configs/train/qlora_ornith15_9b_garden_v81_d2_control_s1234.yaml" ;;
    d3_qwen_v81_grounded_s1234) echo "configs/train/qlora_qwen35_9b_garden_v81_d3_grounded_s1234.yaml" ;;
    *) echo "use --arm d1_qwen_v8_control_s2|d1_qwen_v81_control_s1234|d1_qwen_v81_control_s2|d2_ornith_v81_control_s1234|d3_qwen_v81_grounded_s1234" >&2; exit 2 ;;
  esac
}
case "$stage" in
  materialize)
    # ESS_TOKENIZER_JSON: the pinned foundation tokenizer.json (prompt budget of the reconstructed inputs)
    "$py" -B -m sentinel.ess.pilot download
    "$py" -B -m sentinel.garden.v8.factory materialize "${args[@]}"
    "$py" -B -m sentinel.garden.v8.factory rebuild
    "$py" -B -m sentinel.garden.v8.assemble build --check
    # the frozen v8 validation families as evaluation items (checked against the committed manifest)
    exec "$py" -B -m sentinel.eval.garden_v8_eval materialize
    ;;
  plan)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.garden_v8 plan --config "$(config)" "${args[@]}"
    ;;
  compare)
    # CPU: the matched-control report (what differs between the arms and what the comparison isolates)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.garden_v8 compare --config "$(arm=primary; config)" "${args[@]}"
    ;;
  eval)
    # governed cohorts (Garden v6 validation/development, patch, coding) for E2, Q1 and v8 arms in one runtime;
    # needs GARDEN_V8_EVAL_APPROVED=1. Stages: v8 (final step, primary endpoint) | v8-step200 (secondary)
    exec "$py" -B -m sentinel.eval.q eval "${args[@]}"
    ;;
  eval-cases)
    # frozen v8 validation families (--cases v8_validation) or the ESS corpus (--cases ess, also ESS1_GPU_APPROVED=1)
    # --arm is consumed by the option loop above (it selects training configs elsewhere): forward it here
    [ -n "$arm" ] || { echo "eval-cases needs --arm ARM" >&2; exit 2; }
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.eval.garden_v8_eval run --arm "$arm" "${args[@]}"
    ;;
  eval-check)
    # CPU, read only: every evaluation arm's checkpoint, provenance and model identity (no GPU, no approval)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    if [ -n "$arm" ]; then args=(--arm "$arm" "${args[@]}"); fi
    exec "$py" -B -m sentinel.eval.garden_v8_eval check "${args[@]}"
    ;;
  report)
    "$py" -B -m sentinel.eval.garden_v8_eval report --cases v8_validation
    "$py" -B -m sentinel.eval.garden_v8_eval report --cases ess
    exec "$py" -B -m sentinel.eval.q export
    ;;
  train)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.garden_v8 train --config "$(config)" "${args[@]}"
    ;;
  v81-plan)
    # CPU: the bound v8.1 arm (export, seal, matched 842 steps, tokens, cost estimate); no GPU, no approval
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.garden_v8 plan --config "$(v81config)" "${args[@]}"
    ;;
  v81-train)
    # GPU (owner gate G2, GARDEN_V81_TRAIN_APPROVED=1): budgeted supervisor + worker, resumable from the last checkpoint
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.garden_v8 train --config "$(v81config)" "${args[@]}"
    ;;
  v81-preflight)
    # CPU by default (add --gpu on the GPU host): every check reported separately; non-zero exit on a critical failure
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.v81_preflight "${args[@]}"
    ;;
  v81-cases)
    # Garden v8.1 A2 (CPU, read only): code-free case matrix of every completed evaluation artifact, then its analysis
    "$py" -B -m sentinel.eval.v81_cases export
    "$py" -B -m sentinel.eval.v81_cases export-q
    exec "$py" -B -m sentinel.eval.v81_cases analyze --out runs/garden_v8/eval/case_analysis_v2.json
    ;;
  v81-report-cd)
    # Garden v8.1 A5 (CPU): ESS A-D report with the per-arm context utility (after eval-cases --cases ess_cd)
    exec "$py" -B -m sentinel.eval.garden_v8_eval report --cases ess_cd
    ;;
  v81-build)
    # Garden v8.1 Beta on this host (CPU, network for the pinned public fix commits; ESS_TOKENIZER_JSON = the pinned
    # foundation tokenizer.json): replay the recorded intake candidate list, then write the export only if it matches
    # the frozen manifest byte for byte. Nothing frozen is rewritten; a mismatch exits non-zero and writes no export.
    # The current export (Beta-2) comes from the second-wave run, which covers both waves.
    "$py" -B -m sentinel.garden.v81.intake run --replay --second-wave
    exec "$py" -B -m sentinel.garden.v81.build --materialize
    ;;
  v82-curate)
    # CPU, after v81-build: write the curated Garden v8.2 export (docs/GARDEN_V82.md) under runs/garden_v82/export
    # only if it reproduces the committed manifest and selection byte for byte; a mismatch writes nothing
    exec "$py" -B -m sentinel.garden.v82.curate materialize
    ;;
  v82-detection-repair)
    # CPU, after v81-build: write the Garden v8.2 detection + repair export (docs/GARDEN_V82_DETECTION_REPAIR.md) under
    # runs/garden_v82/export_dr only if it reproduces the committed manifest and selection byte for byte
    exec "$py" -B -m sentinel.garden.v82.detection_repair materialize
    ;;
  v81-cohorts)
    # CPU, network for the pinned public fix commits of APPROVED repositories only (ESS_TOKENIZER_JSON as v81-build):
    # the C1/C2 cohort build from the recorded pool; calibration items are written, confirmation is counted and
    # committed only (never written)
    exec "$py" -B -m sentinel.garden.v81.cohort_build build --replay "${args[@]}"
    ;;
  v81-unseal)
    # CPU, once, after every arm of the frozen study plan completed (GARDEN_V81_UNSEAL_APPROVED=1, owner decision):
    # rebuild the confirmation items and write them only if they match the committed commitment
    exec "$py" -B -m sentinel.garden.v81.cohort_build materialize-confirmation --replay "${args[@]}"
    ;;
  v81-smoke)
    # GPU (GARDEN_V81_SMOKE_APPROVED=1, about 0.5 h per foundation): 2-step scratch training, crash and resume,
    # dtype record; pass --foundation qwen|ornith
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$py" -B -m sentinel.train.v81_smoke run "${args[@]}"
    ;;
  v81-report-d1)
    # CPU: the pre-registered D1 analysis (A2: repository-cluster interval) from the cohort evaluation artifacts
    exec "$py" -B -m sentinel.eval.garden_v8_eval report --cases d1
    ;;
  v81-screening)
    # CPU: exploratory candidate-minus-reference screen over the non-confirmation sets (pass --candidate A --reference B)
    exec "$py" -B -m sentinel.eval.garden_v8_eval screening "${args[@]}"
    ;;
  v81-cohorts-v2)
    # Evaluation host only, with the owner's key (GARDEN_V81_COHORT_KEY_FILE): seal, build, or unseal the keyed v2
    # cohort; pass seal | build | unseal (unseal: GARDEN_V81_UNSEAL_APPROVED=1, after the frozen plan's training)
    exec "$py" -B -m sentinel.garden.v81.cohorts_v2 "${args[@]}"
    ;;
  v81-report-d1-v2)
    exec "$py" -B -m sentinel.eval.garden_v8_eval report --cases d1_v2
    ;;
  v81-repair-export)
    exec "$py" -B -m sentinel.garden.v81.repair "${args[@]}"
    ;;
  v81-tier-a)
    # CPU + Docker sandbox (no network in the container): upstream regression tests of the new Beta-2 families
    exec "$py" -B -m sentinel.garden.v81.tier_a run "${args[@]}"
    ;;
  v81-verify)
    # CPU, read only: recompute the Beta export and compare with the frozen manifest (never writes)
    exec "$py" -B -m sentinel.garden.v81.build --verify
    ;;
  *)
    echo "Usage: $0 [materialize | plan --arm primary|control | compare | train --arm primary|control [--max-hours H]" >&2
    echo "          | eval --stage v8|v8-step200 | eval-check [--arm ARM] | eval-cases --arm ARM --cases v8_validation|ess" >&2
    echo "          | eval-cases --arm ARM --cases ess_cd|c_calibration|c_confirmation|v2_calibration|v2_confirmation | report" >&2
    echo "          | v81-cases | v81-report-cd | v81-build | v82-curate | v82-detection-repair | v81-verify | v81-cohorts | v81-unseal" >&2
    echo "          | v81-smoke --foundation qwen|ornith | v81-report-d1 | v81-report-d1-v2 | v81-tier-a | v81-repair-export verify|materialize" >&2
    echo "          | v81-screening --candidate A --reference B | v81-cohorts-v2 seal|build|unseal" >&2
    echo "          | v81-preflight [--arm A] [--gpu] | v81-plan --arm A | v81-train --arm A]" >&2
    exit 2
    ;;
esac
