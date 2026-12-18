# Garden v8.1 targeted Ornith resume verification

The AWS Beta-2 replay and CPU/GPU preflight passed. The Qwen smoke reported success. Ornith completed both training paths, its adapters passed, and only the optimizer comparison exceeded the existing 0.001 limit. These measurements are from the operator's AWS report.

| Foundation | Step 1 max AdamW exp_avg difference | Step 2 max AdamW exp_avg difference |
| --- | ---: | ---: |
| Qwen | 0.0000191680 | 0.0007914615 |
| Ornith | 0.0000183863 | 0.0013119155 |

The comparison at Step 1 already contains a difference between the two independent starts. Seeding Python and Torch CPU and CUDA permits reproducible random sequences. PyTorch and the CUDA extension kernels can still produce numerical variability. The smoke does not request deterministic algorithms, and the same per-epoch sample order is derived from a deterministic hash of seed, epoch, task and record ID. The normal trainer initializes its scheduler before loading AdamW and then loads the scheduler, restores Python and Torch CPU and CUDA RNG, and trusts the verified checkpoint progress. The diagnostic records the actual runtime settings and leaves the existing kernels and determinism settings in place.

## Comparison

The diagnostic takes the existing Ornith uninterrupted Step-1 checkpoint, verifies its checksums and live provenance, and copies it into new scratch run directories. Each worker uses the original schedule and runs one optimizer update.

1. The reference loads Step 1 and completes Step 2. A second fresh process repeats the same update as the numerical control. It commits a separate diagnostic observation and receives SIGKILL before the trainer saves Step 2 to its own checkpoint directory.
2. The recovery process opens that interrupted run directory. It verifies that the only training checkpoint is still the identical Step 1, then completes Step 2.
3. Before any forward, each process compares restored adapter tensors, optimizer tensors and groups, scheduler, Python RNG, Torch CPU and all visible CUDA RNG states, and cursor against the verified source. It also checks the scheduled learning rate, actual next micro-batch order and AdamW step counters. After the optimizer update it checks the actual sample order and learning rate again, compares the live state with the production serializer's result, and records the maximum absolute difference for adapter tensors and each AdamW moment.

The diagnostic distinguishes restore and serialization failures from differences after executing the update. A numerical control over the original limit makes the comparison inconclusive even when the checkpoint restored exactly. A continuation over the limit with a passing control fails the continuation comparison. The thresholds stay at 0.001, and step counters, scheduler, RNG, cursor and within-step sample ordering are checked exactly. The diagnostic never qualifies a historical failed report or unlocks ESS reproduction. The successful Qwen run does not need to be repeated.

## AWS continuation

Use the original AWS host with its frozen runtime reference, existing Ornith checkpoint and Beta-2 files. From the repository checkout, with the original Python environment and `ESS_TOKENIZER_JSON` set, run the following. Substitute the verified commit SHA reported with the change.

```bash
set -euo pipefail
: "${RESUME_HOTFIX_SHA:?Set the verified resume hotfix SHA}"
: "${ESS_TOKENIZER_JSON:?Set the pinned tokenizer.json path}"
git fetch origin research/dso1-g1-preflight
test "$(git rev-parse FETCH_HEAD)" = "$RESUME_HOTFIX_SHA"
git checkout --detach "$RESUME_HOTFIX_SHA"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m sentinel.train.v81_resume budget
```

With at least 2,700 seconds left in the original combined ledger and the operator's smoke approval, use a unique attempt name and run:

```bash
GARDEN_V81_SMOKE_APPROVED=1 .venv/bin/python -m sentinel.train.v81_resume run \
  --attempt ornith-shared-step1-01 --max-hours 0.75
```

If the original ledger has less time, request the shortfall up to **0.75 GPU hours** for the diagnostic, at most **1.40 USD** at the original rate of 1.861 USD/hour. The following command illustrates a fully approved 0.75-hour extension. Use the approved shortfall as `--extra-hours`. This changes the diagnostic ceiling to 2 hours plus the approved extension on the same ledger. Repeated attempts consume that same ceiling. The 45-minute allowance is a cap for three loads and updates, including preflight, and remains an estimate until measured on the L40S.

```bash
GARDEN_V81_SMOKE_APPROVED=1 GARDEN_V81_RESUME_EXTRA_APPROVED=1 \
  .venv/bin/python -m sentinel.train.v81_resume run \
  --attempt ornith-shared-step1-01 --max-hours 0.75 --extra-hours 0.75
```

The result is `runs/garden_v81/smoke/d2_ornith_v81_control_s1234/resume-check/<attempt>/diagnostic_report.json`. A worker failure retains its observations and the charged attempt. Review the failure instead of overwriting or deleting the previous runs. This diagnostic is separate from the historical gate for ESS reproduction.
