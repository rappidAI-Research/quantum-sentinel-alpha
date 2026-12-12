#!/usr/bin/env bash
# DSO1 Phase 0 and Phase 1 on the GPU machine: docs/DSO1_AUDIT.md § 8, docs/GPU_RUNBOOK.md § 18.
# Approved by the owner on 2026-11-30 (docs/TRAINING_AUTHORIZATION.md).
#
# Stages, in this order:
#   scripts/dso1_gpu.sh x0                   # CPU: diagnostics on the saved TO1/TO2 scores, run data hashes (X0, X0b)
#   scripts/dso1_gpu.sh xf                   # GPU about 0.3 h: foundation teacher-forced scores, development and validation (X-F)
#   scripts/dso1_gpu.sh x2-preflight         # bounded GPU diagnostics: performance and three cache comparisons
#   scripts/dso1_gpu.sh x2-controlled --gpu-budget-usd 2   # separate controlled pilot, see GPU_RUNBOOK § 20
#   scripts/dso1_gpu.sh x2-legacy            # CPU: move X2' artifacts made before checkpointed execution to a history folder
#   scripts/dso1_gpu.sh x2                   # GPU about 4-5 h (worst case about 17 h): X2', resumable; rerun to resume
#   scripts/dso1_gpu.sh g1 audit               # read-only G1 regions and matched E2/X-S reference metadata
#   scripts/dso1_gpu.sh g1 review              # CPU: verify unresolved fixed regions in the local terminal
#   scripts/dso1_gpu.sh g1 reduced preflight    # CPU: freeze and tokenize the approved matched training cohort
#   scripts/dso1_gpu.sh g0 preflight            # CPU: audit/freeze the DSO3 evidence ablation (full v6 cohort)
#   G0_GPU_APPROVED=1 scripts/dso1_gpu.sh g0 train [--resume]   # separate G0 optimizer run
#   G0_GPU_APPROVED=1 scripts/dso1_gpu.sh g0 evaluate           # step 200; no protected evaluation
#   scripts/dso1_gpu.sh train <seed2|half_data>     # GPU about 2.8 h / 1.4 h: X-S, X-L
#   scripts/dso1_gpu.sh evaluate <seed2|half_data>  # GPU about 1 h each: scores, plateau, comparison with E2 (no generation)
#   DRY_RUN=1 scripts/dso1_gpu.sh x2         # print the commands, run nothing
#
# Finished outputs are skipped on a rerun, and an interrupted training run resumes (helpers from scripts/to1_gpu.sh).
# X2' generation is checkpointed case by case (docs/EVAL_INFRASTRUCTURE.md): Ctrl+C stops after the current case
# (twice: at once), SIGTERM at once; rerunning `x2` resumes exactly where it stopped. Optional limits for one
# invocation: MAX_WALL_HOURS=6 MAX_GENERATED_TOKENS=500000; GPU_HOURLY_USD (default 1.861) prices the progress display.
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

P2=$O/x2
GPU_HOURLY_USD=${GPU_HOURLY_USD:-1.861}  # g6e.xlarge on-demand (docs/TRAINING_OPTIMIZATION_V2.md § 8); display only

x2_cases() {
  run mkdir -p "$P2/runs"
  run_once "$P2/probe-train.jsonl" python -m sentinel.eval.decision_scores probe-cases --records "$G/train.jsonl" \
    --pairs "$PROBE_PAIRS" --seed "$PROBE_SEED" --output "$P2/probe-train.jsonl"
  run_once "$P2/probe-validation.jsonl" python -m sentinel.eval.decision_scores probe-cases --records "$CAL" \
    --pairs 1000 --seed "$PROBE_SEED" --output "$P2/probe-validation.jsonl"
}

# the three pre-registered variants (docs/DSO1_AUDIT.md § 8), unchanged
variant_args() {  # variant_args A|B|C -> VARIANT_ARGS, VARIANT_FILE, VARIANT_LABEL
  case "$1" in
    A) VARIANT_ARGS=(); VARIANT_FILE=nothink-greedy; VARIANT_LABEL="Foundation | A: non-thinking / greedy" ;;
    B) VARIANT_ARGS=(--enable-thinking "${SAMPLING[@]}" --max-new-tokens "$THINK_TOKENS"); VARIANT_FILE=think-sampled; VARIANT_LABEL="Foundation | B: thinking / sampled" ;;
    C) VARIANT_ARGS=("${SAMPLING[@]}"); VARIANT_FILE=nothink-sampled; VARIANT_LABEL="Foundation | C: non-thinking / sampled" ;;
  esac
}

# one variant on one case set: run_model skips a complete artifact with exactly these settings, resumes its
# checkpoint, and refuses (exit 4) an artifact or checkpoint made with other settings, code or kernels
x2_variant() {  # x2_variant SET A|B|C
  local set=$1 limits=() status=0
  variant_args "$2"
  [ -n "${MAX_WALL_HOURS:-}" ] && limits+=(--max-wall-hours "$MAX_WALL_HOURS")
  [ -n "${MAX_GENERATED_TOKENS:-}" ] && limits+=(--max-generated-tokens "$MAX_GENERATED_TOKENS")
  run python -m sentinel.eval.run_model --model "$M" --revision "$REV" --cases "$P2/probe-$set.jsonl" ${VARIANT_ARGS[@]+"${VARIANT_ARGS[@]}"} \
    --progress-title "DSO1 X2' ($set)" --progress-variant "$VARIANT_LABEL" --gpu-hourly-usd "$GPU_HOURLY_USD" ${limits[@]+"${limits[@]}"} \
    --output "$P2/runs/$set-$VARIANT_FILE.json" < /dev/null || status=$?
  if [ "$status" -eq 75 ]; then
    echo "X2' stopped before $set/$VARIANT_FILE was complete; completed cases are kept. Resume: scripts/dso1_gpu.sh x2" >&2
    exit 75
  elif [ "$status" -ne 0 ]; then
    exit "$status"
  fi
}

x2() {
  local set v
  x2_cases
  # the short variants first: a stop or a budget leaves complete A and C runs rather than half of everything
  for v in A C B; do
    for set in train validation; do
      x2_variant "$set" "$v"
    done
  done
  # a report only from three complete runs of one environment (dso1_audit refuses mixed environments)
  for set in train validation; do
    run_once "$P2/report-$set.json" python -m sentinel.eval.dso1_audit runs --cases "$P2/probe-$set.jsonl" \
      --run "nothink-greedy=$P2/runs/$set-nothink-greedy.json" --run "nothink-sampled=$P2/runs/$set-nothink-sampled.json" \
      --run "think-sampled=$P2/runs/$set-think-sampled.json" --output "$P2/report-$set.json"  # B - A, C - A and B - C
  done
}

# Every invocation performs all checks in fresh model processes. Preserve the historical preflight reports.
x2_preflight() {
  local F=$P2/preflight/v2 failed=0
  local probes=(--cases "$P2/probe-train.jsonl" --fallback-cases "$P2/probe-validation.jsonl" --paired-diagnostics --thinking-probe)
  x2_cases
  run mkdir -p "$F"
  variant_args B
  run python -m sentinel.eval.preflight perf --model "$M" --revision "$REV" --cases "$P2/probe-train.jsonl" \
    --case-limit 4 "${VARIANT_ARGS[@]}" --full-cases 316 --gpu-hourly-usd "$GPU_HOURLY_USD" --output "$F/perf-B.json" || failed=1
  variant_args A
  run python -m sentinel.eval.preflight perf --model "$M" --revision "$REV" --cases "$P2/probe-train.jsonl" \
    --case-limit 4 --full-cases 316 --gpu-hourly-usd "$GPU_HOURLY_USD" --output "$F/perf-A.json" || failed=1
  run python -m sentinel.eval.preflight cache-equivalence --model "$M" --revision "$REV" "${probes[@]}" \
    --output "$F/cache-optimized-bf16.json" || failed=1
  run python -m sentinel.eval.preflight cache-equivalence --model "$M" --revision "$REV" "${probes[@]}" \
    --reference-kernels --fixed-prefix-only --output "$F/cache-reference-bf16.json" || failed=1
  run env NVIDIA_TF32_OVERRIDE=0 python -m sentinel.eval.preflight cache-equivalence --model "$M" --revision "$REV" "${probes[@]}" \
    --dtype float32 --reference-kernels --fixed-prefix-only --output "$F/cache-reference-fp32.json" || failed=1
  if [ "$failed" -ne 0 ]; then
    echo "x2-preflight: at least one check needs attention (see the 'problems' in $F/*.json); do not start x2 yet" >&2
    exit 1
  fi
  if dry; then
    echo "x2-preflight: dry run complete" >&2
  else
    echo "x2-preflight: all checks passed ($F)" >&2
  fi
}

# X2' artifacts written before checkpointed execution (no fingerprint; made without the inference cache, with other
# kernels) are moved, never deleted: they stay historical evidence and are never combined with new runs
x2_legacy() {
  local dest f moved=0
  dest=$P2/legacy-$(date -u +%Y%m%dT%H%M%SZ)
  for f in "$P2"/runs/*.json "$P2"/report-*.json; do
    [ -e "$f" ] || continue
    if python -c "import json,sys; sys.exit(0 if 'execution' in json.load(open(sys.argv[1])) else 1)" "$f" 2>/dev/null; then
      continue
    fi
    run mkdir -p "$dest"
    run mv "$f" "$dest/"
    moved=$((moved + 1))
  done
  if [ "$moved" -gt 0 ] && ! dry; then
    printf '%s\n' "Moved by scripts/dso1_gpu.sh x2-legacy on $(date -u +%FT%TZ): X2' artifacts made before checkpointed execution" \
      "(no inference cache, earlier kernel configuration). Historical evidence only; not combined with later runs." > "$dest/README.txt"
  fi
  if [ "$moved" -gt 0 ]; then
    echo "$moved legacy X2' file(s) moved to $dest" >&2
  else
    echo "no legacy X2' files in $P2" >&2
  fi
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

g1_reduced() {
  local stage=${1:-} arm seed config root=$O/g1-reduced-v1
  [ "$#" -eq 0 ] || shift
  case "$stage" in
    preflight|report|exploratory-report)
      run python -m sentinel.eval.g1_reduced "$stage" "$@"
      return ;;
    smoke|train)
      arm=${1:-}
      seed=${2:-}
      if [[ "$arm" != e2 && "$arm" != g1 ]] || [[ "$seed" != 2 && "$seed" != 1234 ]]; then
        echo "usage: $0 g1 reduced $stage <e2|g1> <1234|2>" >&2
        return 2
      fi
      shift 2 ;;
    score|evaluate) ;;
    *)
      echo "usage: $0 g1 reduced preflight|smoke|train|score|evaluate|report|exploratory-report [arguments]" >&2
      return 2 ;;
  esac
  if [ "$stage" = evaluate ] && [ "${2:-}" = calibrate ]; then
    run python -m sentinel.eval.g1_evaluate --cohort-manifest "$root/exclusions.json" "$@"
    return
  fi
  if ! dry && [ "${G1_GPU_APPROVED:-0}" != 1 ]; then
    echo "G1 GPU stages require separate owner approval (G1_GPU_APPROVED=1)" >&2
    return 2
  fi
  case "$stage" in
    smoke|train)
      config="configs/train/qlora_ornith15_9b_dso1_g1_reduced_${arm}_seed$seed.yaml"
      local limit=${G1_TRAIN_TIMEOUT:-4h} smoke=()
      if [ "$stage" = smoke ]; then
        limit=${G1_SMOKE_TIMEOUT:-15m}
        smoke=(--g1-smoke)
      fi
      run timeout --foreground --signal=INT --kill-after=60s "$limit" python -m sentinel.train \
        --config "$config" --cohort-manifest "$root/exclusions.json" --g1-readiness "$root/readiness.json" \
        --g1-smoke-report "$root/smoke-$arm.json" ${smoke[@]+"${smoke[@]}"} "$@" ;;
    score)
      run timeout --foreground --signal=INT --kill-after=60s "${G1_SCORE_TIMEOUT:-20m}" python -m sentinel.eval.g1_reduced score "$@" ;;
    evaluate)
      run timeout --foreground --signal=INT --kill-after=60s "${G1_EVAL_TIMEOUT:-75m}" \
        python -m sentinel.eval.g1_evaluate --cohort-manifest "$root/exclusions.json" --gpu-hourly-usd "$GPU_HOURLY_USD" "$@" ;;
  esac
}

g1() {
  local stage=${1:-} seed=1234 reviews=() config readiness=$O/g1/readiness.json
  [ -n "${G1_REGION_REVIEWS:-}" ] && reviews=(--region-reviews "$G1_REGION_REVIEWS")
  [ "$#" -eq 0 ] || shift
  case "$stage" in
    reduced)
      g1_reduced "$@"
      return ;;
    audit)
      run python -m sentinel.eval.g1_preflight --references ${reviews[@]+"${reviews[@]}"} "$@"
      return ;;
    review)
      run python -m sentinel.garden.g1_review ${reviews[@]+"${reviews[@]}"} "$@"
      return ;;
    references|report)
      run python -m sentinel.eval.g1_compare "$stage" ${reviews[@]+"${reviews[@]}"} "$@"
      return ;;
    preflight|tokens|smoke|train|evaluate)
      seed=${1:-1234}
      [ "$#" -eq 0 ] || shift
      if [ "$seed" != 2 ] && [ "$seed" != 1234 ]; then
        echo "G1 seed must be 1234 or 2" >&2
        return 2
      fi ;;
    *)
      echo "usage: $0 g1 audit|review|reduced|references|preflight|tokens|smoke|train|evaluate|report [arguments]" >&2
      return 2 ;;
  esac
  config="configs/train/qlora_ornith15_9b_v7_dso1_g1_seed$seed.yaml"
  case "$stage" in
    preflight|tokens)
      local check=()
      [ "$stage" = preflight ] || check=(--check-tokens)
      run python -m sentinel.train --config "$config" --dry-run ${check[@]+"${check[@]}"} ${reviews[@]+"${reviews[@]}"} "$@"
      return ;;
    evaluate)
      if [ "${1:-}" = calibrate ]; then
        run python -m sentinel.eval.g1_evaluate "$seed" ${reviews[@]+"${reviews[@]}"} "$@"
        return
      fi ;;
  esac
  if ! dry && [ "${G1_GPU_APPROVED:-0}" != 1 ]; then
    echo "G1 GPU stages require separate owner approval (G1_GPU_APPROVED=1)" >&2
    return 2
  fi
  case "$stage" in
    smoke)
      run timeout --foreground --signal=INT --kill-after=60s "${G1_SMOKE_TIMEOUT:-15m}" \
        python -m sentinel.train --config "$config" --g1-smoke --g1-readiness "$readiness" \
        --g1-smoke-report "$O/g1/smoke.json" ${reviews[@]+"${reviews[@]}"} "$@" ;;
    train)
      run timeout --foreground --signal=INT --kill-after=60s "${G1_TRAIN_TIMEOUT:-4h}" \
        python -m sentinel.train --config "$config" --g1-readiness "$readiness" \
        --g1-smoke-report "$O/g1/smoke.json" ${reviews[@]+"${reviews[@]}"} "$@" ;;
    evaluate)
      run timeout --foreground --signal=INT --kill-after=60s "${G1_EVAL_TIMEOUT:-75m}" \
        python -m sentinel.eval.g1_evaluate "$seed" --gpu-hourly-usd "$GPU_HOURLY_USD" ${reviews[@]+"${reviews[@]}"} "$@" ;;
  esac
}

g0() {
  umask 077
  local stage=${1:-} cfg=configs/train/qlora_ornith15_9b_v6_dso3_g0.yaml
  local py=${G0_PYTHON:-.venv/bin/python} seconds
  [ "$#" -eq 0 ] || shift
  case "$stage" in
    preflight)
      run env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$py" -B -m sentinel.eval.g0 preflight "$@"
      return ;;
    train) seconds=${G0_TRAIN_LIMIT_SECONDS:-14400} ;;
    evaluate) seconds=${G0_EVAL_LIMIT_SECONDS:-9000} ;;
    *) echo "usage: $0 g0 preflight|train [--resume]|evaluate" >&2; return 2 ;;
  esac
  if ! [[ "$seconds" =~ ^[1-9][0-9]{0,5}$ ]]; then
    echo "G0 deadline must be a positive number of seconds" >&2; return 2
  fi
  if ! dry && [ "${G0_GPU_APPROVED:-0}" != 1 ]; then
    echo "G0 GPU stages require separate operator approval (G0_GPU_APPROVED=1)" >&2; return 2
  fi
  local command=()
  case "$stage" in
    train)
      if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != --resume ]; }; then
        echo "only --resume may be added to the frozen G0 training command" >&2; return 2
      fi
      command=(-m sentinel.train --config "$cfg" "$@") ;;
    evaluate)
      if [ "$#" -ne 0 ]; then
        echo "G0 always evaluates step 200 on the frozen splits; no arguments accepted" >&2; return 2
      fi
      command=(-m sentinel.eval.g0 evaluate --gpu-hourly-usd "$GPU_HOURLY_USD" --max-seconds "$seconds") ;;
  esac
  run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout --foreground --signal=INT --kill-after=60s \
    "$seconds" "$py" -B "${command[@]}"
}

case "${1:-}" in
  g0) shift; g0 "$@" ;;
  g1) shift; g1 "$@" ;;
  x0) x0 ;;
  xf) xf ;;
  x2) x2 ;;
  x2-preflight) x2_preflight ;;
  x2-controlled)
    shift
    run python -m sentinel.eval.research --train-cases "$P2/probe-train.jsonl" --validation-cases "$P2/probe-validation.jsonl" \
      --root "$O/dso1-x2-controlled-v1" --hourly "$GPU_HOURLY_USD" "$@"
    ;;
  x2-legacy) x2_legacy ;;
  train)
    one_experiment "${2:-}" train
    train
    ;;
  evaluate)
    one_experiment "${2:-}" evaluate
    evaluate_light "$2"
    ;;
  *)
    sed -n '2,22p' "$0" >&2
    exit 2
    ;;
esac
