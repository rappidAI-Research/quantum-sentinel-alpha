#!/usr/bin/env bash
# DSO1 Phase 0 and Phase 1 on the GPU machine: docs/DSO1_AUDIT.md § 8, docs/GPU_RUNBOOK.md § 18.
# Approved by the owner on 2026-11-30 (docs/TRAINING_AUTHORIZATION.md).
#
# Stages, in this order:
#   scripts/dso1_gpu.sh x0                   # CPU: diagnostics on the saved TO1/TO2 scores, run data hashes (X0, X0b)
#   scripts/dso1_gpu.sh xf                   # GPU about 0.3 h: foundation teacher-forced scores, development and validation (X-F)
#   scripts/dso1_gpu.sh x2                   # GPU about 3-6 h: zero-shot, thinking vs non-thinking, foundation only (X2')
#   scripts/dso1_gpu.sh train <seed2|half_data>     # GPU about 2.8 h / 1.4 h: X-S, X-L
#   scripts/dso1_gpu.sh evaluate <seed2|half_data>  # GPU about 1 h each: scores, plateau, comparison with E2 (no generation)
#   DRY_RUN=1 scripts/dso1_gpu.sh x2         # print the commands, run nothing
#
# Finished outputs are skipped on a rerun, and an interrupted training run resumes (helpers from scripts/to1_gpu.sh).
# There is no final stage: no stage reads final_test or holdout_reserved. Zero-shot probe cases include
# training records and are run on the foundation only (run_model and decision_scores refuse an adapter on them).
set -euo pipefail
TAG=dso1
EXPERIMENTS=(seed2 half_data)
# shellcheck source=scripts/to1_gpu.sh
. "$(dirname "$0")/to1_gpu.sh"

V1=runs/eval/to1
V2=runs/eval/to2
O=runs/eval/dso1
E2RUN=runs/train/qsa-qlora-ornith15-9b-v6-to1-decision_w10
E2SCORES=$V1/decision_w10
PROBE_PAIRS=100        # X2': train pairs (all 58 validation pairs are added); pre-registered in docs/DSO1_AUDIT.md § 8
PROBE_SEED=1234
THINK_TOKENS=4096      # budget of a thinking reply; a reply cut off inside <think> is invalid and counted
# the foundation vendor's recommended sampling for its thinking mode (greedy decoding can loop in thinking mode)
SAMPLING=(--do-sample --temperature 0.6 --top-p 0.95 --top-k 20 --generation-seed 0)

# score file of one checkpoint in an evaluation directory (score_dir names them <run>__step-NNNNNN.json)
step_file() {  # step_file DIR RUN STEP
  printf '%s/%s__step-%06d.json' "$1" "$2" "$3"
}

x0() {
  run mkdir -p "$O/x0"
  run_once "$O/x0/data.json" python -m sentinel.eval.dso1_audit data --workdir "$G" --output "$O/x0/data.json"
  # E0 (V6 step 275), E2 step 200, E3 step 200, F1 step 200, F2 step 120: the candidates of the Ergebnisbericht
  local split dir args f
  for split in development validation; do
    dir=dev-bf16
    [ "$split" = validation ] && dir=cal-bf16
    args=()
    for f in "E0-275=$(step_file "$V1/e0/$dir" qsa-qlora-ornith15-9b-v6 275)" \
             "E2-200=$(step_file "$E2SCORES/$dir" qsa-qlora-ornith15-9b-v6-to1-decision_w10 200)" \
             "E3-200=$(step_file "$V1/detection_only/$dir" qsa-qlora-ornith15-9b-v6-to1-detection_only 200)" \
             "F1-200=$(step_file "$V2/pair_rank/$dir" qsa-qlora-ornith15-9b-v6-to2-pair_rank 200)" \
             "F2-120=$(step_file "$V2/lr5e-5/$dir" qsa-qlora-ornith15-9b-v6-to2-lr5e-5 120)"; do
      if dry || [ -f "${f#*=}" ]; then
        args+=(--run "$f")
      else
        echo "missing ${f#*=}: left out of the $split diagnostics" >&2
      fi
    done
    if [ ${#args[@]} -gt 0 ]; then
      run_once "$O/x0/scores-$split.json" python -m sentinel.eval.dso1_audit scores --split "$split" --workdir "$G" "${args[@]}" --output "$O/x0/scores-$split.json"
    fi
  done
  # X0b: every run must have been trained on the data the analysis assumes (51ab4c9d… for detection + patch)
  echo "+ data sha256 of each run.json (expected $V6_DATA_SHA256 for V6, E0, E2, F1, F2)" >&2
  dry || for f in runs/train/*/run.json; do
    python -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1], r['data']['sha256'], r['data'].get('tasks'))" "$f"
  done | tee "$O/x0/data_sha256.txt" >&2
}

xf() {
  run mkdir -p "$O/foundation"
  run_once "$O/foundation/dev-bf16.json" python -m sentinel.eval.decision_scores score --model "$M" --revision "$REV" \
    --cases "$DEV/dev.eval_cases.jsonl" --output "$O/foundation/dev-bf16.json"
  run_once "$O/foundation/cal-bf16.json" python -m sentinel.eval.decision_scores score --model "$M" --revision "$REV" \
    --records "$CAL" --output "$O/foundation/cal-bf16.json"
  run_once "$O/foundation/scores-development.json" python -m sentinel.eval.dso1_audit scores --workdir "$G" \
    --run "foundation=$O/foundation/dev-bf16.json" --output "$O/foundation/scores-development.json"
  run_once "$O/foundation/scores-validation.json" python -m sentinel.eval.dso1_audit scores --split validation --workdir "$G" \
    --run "foundation=$O/foundation/cal-bf16.json" --output "$O/foundation/scores-validation.json"
}

x2() {
  local P=$O/x2 set
  run mkdir -p "$P/runs"
  run_once "$P/probe-train.jsonl" python -m sentinel.eval.decision_scores probe-cases --records "$G/train.jsonl" \
    --pairs "$PROBE_PAIRS" --seed "$PROBE_SEED" --output "$P/probe-train.jsonl"
  run_once "$P/probe-validation.jsonl" python -m sentinel.eval.decision_scores probe-cases --records "$CAL" \
    --pairs 1000 --seed "$PROBE_SEED" --output "$P/probe-validation.jsonl"
  for set in train validation; do
    # A: the evaluation protocol (non-thinking, greedy); B: thinking with the vendor's sampling;
    # C: non-thinking with the same sampling, so B - C isolates reasoning from the decoding change
    run_once "$P/runs/$set-nothink-greedy.json" python -m sentinel.eval.run_model --model "$M" --revision "$REV" \
      --cases "$P/probe-$set.jsonl" --output "$P/runs/$set-nothink-greedy.json" < /dev/null
    run_once "$P/runs/$set-think-sampled.json" python -m sentinel.eval.run_model --model "$M" --revision "$REV" \
      --cases "$P/probe-$set.jsonl" --enable-thinking "${SAMPLING[@]}" --max-new-tokens "$THINK_TOKENS" \
      --output "$P/runs/$set-think-sampled.json" < /dev/null
    run_once "$P/runs/$set-nothink-sampled.json" python -m sentinel.eval.run_model --model "$M" --revision "$REV" \
      --cases "$P/probe-$set.jsonl" "${SAMPLING[@]}" --output "$P/runs/$set-nothink-sampled.json" < /dev/null
    run_once "$P/report-$set.json" python -m sentinel.eval.dso1_audit runs --cases "$P/probe-$set.jsonl" \
      --run "nothink-greedy=$P/runs/$set-nothink-greedy.json" --run "nothink-sampled=$P/runs/$set-nothink-sampled.json" \
      --run "think-sampled=$P/runs/$set-think-sampled.json" --output "$P/report-$set.json"  # B - A, C - A and B - C
  done
}

# DSO1 evaluation of a new run: teacher-forced scores and the plateau next to E2; no calibration, no generation,
# no selection (X-S and X-L measure variance and the learning curve; they are not candidates)
evaluate_light() {
  local E=$1 from=180 last=346
  local R=runs/train/qsa-qlora-ornith15-9b-v6-$TAG-$E D=$O/$E
  if [ "$E" = half_data ]; then
    from=90   # the same share of training (52 %) as E2's step 180 of 346
    last=173  # about half the optimizer steps of E2
  fi
  run mkdir -p "$D"
  run_once "$O/calibration.eval_cases.jsonl" python -m sentinel.eval.decision_scores cases --records "$CAL" --output "$O/calibration.eval_cases.jsonl"
  adapter_args "$R"
  score_dir "$D/dev-bf16" "${ADAPTER_ARGS[@]}" --cases "$DEV/dev.eval_cases.jsonl"
  score_dir "$D/cal-bf16" "${ADAPTER_ARGS[@]}" --records "$CAL"
  run_once "$D/analysis.json" python -m sentinel.eval.decision_scores analyze "$D"/dev-bf16/*.json \
    --cases "$DEV/dev.eval_cases.jsonl" --plateau-from-step "$from" --output "$D/analysis.json"
  run_once "$D/analysis-validation.json" python -m sentinel.eval.decision_scores analyze "$D"/cal-bf16/*.json \
    --cases "$O/calibration.eval_cases.jsonl" --plateau-from-step "$from" --output "$D/analysis-validation.json"
  # shellcheck disable=SC2046
  run_once "$D/diagnostics.json" python -m sentinel.train.diagnostics --config "configs/train/qlora_ornith15_9b_v6_${TAG}_$E.yaml" \
    $(training_log "runs/train-$TAG-$E.log" "$R") --window "1-$last" --output "$D/diagnostics.json"
}

one_experiment() {
  local E=${1:-}
  if [[ ! " ${EXPERIMENTS[*]} " == *" $E "* ]]; then
    echo "usage: $0 $2 <${EXPERIMENTS[*]}>" >&2
    exit 2
  fi
  EXPERIMENTS=("$E")
}

case "${1:-}" in
  x0) x0 ;;
  xf) xf ;;
  x2) x2 ;;
  train)
    one_experiment "${2:-}" train
    train
    ;;
  evaluate)
    one_experiment "${2:-}" evaluate
    evaluate_light "$2"
    ;;
  *)
    sed -n '2,15p' "$0" >&2
    exit 2
    ;;
esac
