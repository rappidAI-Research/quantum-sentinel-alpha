# Garden v8.1 GPU qualification and continuation

The original Qwen smoke remains valid on its frozen runtime. The historical Ornith smoke report remains in place. The controlled Ornith route is available only when the legacy report failed exactly `optimizer_state_matches` and the controlled diagnostic was recorded by the audited clean commit `2f5581302b22d081ff54b04f539ec8579959aa38`.

The gate checks the original Step-1 checkpoint and the identical branch copies, the reviewed Ornith scratch bindings, complete before/after observations and the charged reference, SIGKILL and recovery attempts. It checks the completed branches against their observed checkpoints and recomputes all numerical comparisons from the three Step-2 snapshots at the original 0.001 limit. The live package, GPU and CUDA kernel checks must match the frozen runtime. The Step-1 restoration and pre-serialization live observations come from the trusted local diagnostic receipts. The gate validates these receipts against the diagnostic provenance and the stored checkpoints. It cannot reconstruct transient GPU memory from old files.

`eval-repro` still uses the Qwen v8 Control final checkpoint and the ten original ESS B items. Its existing tolerance is 0.05. Its new report binds the qualified foundations, original score inputs, final adapter, measured scores and the actual combined smoke reservation. ESS C/D checks that evidence again before evaluation. The Garden and ESS approvals and existing per-arm evaluation ledgers still apply.

## AWS continuation

Use the original AWS host and environment. Preserve the existing runtime reference, smoke reports, diagnostic directory, checkpoint files and ledger. Set `QUALIFICATION_SHA` to the final commit and `RESUME_ATTEMPT` to the directory name of the completed controlled Ornith diagnostic. The previously documented name was `ornith-shared-step1-01`.

```bash
set -euo pipefail
: "${QUALIFICATION_SHA:?Set the verified qualification commit}"
: "${RESUME_ATTEMPT:?Set the actual completed Ornith attempt name}"
git fetch origin research/dso1-g1-preflight
test "$(git rev-parse FETCH_HEAD)" = "$QUALIFICATION_SHA"
git checkout --detach "$QUALIFICATION_SHA"
git diff --exit-code HEAD
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GARDEN_V8_PYTHON="$PWD/.venv/bin/python"
"$GARDEN_V8_PYTHON" -m sentinel.train.v81_smoke qualify --resume-attempt "$RESUME_ATTEMPT"
"$GARDEN_V8_PYTHON" -m sentinel.train.v81_resume budget
```

Run reproduction once the operator has set the existing smoke approval and the combined ledger has room under its original two-hour ceiling. Use the rate shown in the ledger if it differs from the CLI default.

```bash
set -euo pipefail
test "${GARDEN_V81_SMOKE_APPROVED:-}" = 1
"$GARDEN_V8_PYTHON" -m sentinel.train.v81_smoke eval-repro --resume-attempt "$RESUME_ATTEMPT"
```

The reproduction must exit successfully. The diagnostic-only extension does not authorize an extension for reproduction. If `remaining_original_seconds` is exhausted or insufficient, stop with the ledger intact and obtain an explicit budget decision before continuing. An existing reproduction report is preserved. An older reproduction report without the new evidence binding cannot satisfy the ESS C/D gate.

After successful reproduction, run ESS C/D with the existing G1 approvals and limits.

```bash
set -euo pipefail
test "${GARDEN_V8_EVAL_APPROVED:-}" = 1
test "${ESS1_GPU_APPROVED:-}" = 1
for arm in ornith_e2_step200 qwen_q1_step200 qwen_q1_step346 qwen_v8_primary qwen_v8_control qwen_v8_primary_step200 qwen_v8_control_step200; do
  bash scripts/garden_v8_aws.sh eval-cases --arm "$arm" --cases ess_cd --max-hours 0.285
done
bash scripts/garden_v8_aws.sh v81-report-cd
bash scripts/garden_v8_aws.sh v81-cases
```

These commands start evaluation only after the existing approval gates pass. They do not repeat training or materialize datasets. Original ESS A/B files and historical smoke reports remain available.
