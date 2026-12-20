# Garden v8 — detection-first training and its matched control

Status: **implemented and CPU-tested, not run.** No GPU training starts without separate owner approval
(`GARDEN_V8_TRAIN_APPROVED=1`). Every count in a plan comes from the actual v8 export; nothing below is a
result.

## Why the token-level SFT objective keeps reaching the same ceiling

The evidence is from this repository's own runs:

- **The decision is almost invisible to the loss.** In E2's data the decision is one token: 0.87 % of the
  supervised tokens and on average 2.28 % of its own example's loss. Patch replies hold 60 % of the supervised
  tokens (docs/TRAINING_OPTIMIZATION_V1.md). The validation loss could not register the decision swings
  observed between checkpoints.
- **Gains came from moving the operating point, not from ranking.** E2's recall rose from 9.7 % (foundation)
  to 41.6 %, mostly because FPR moved from 4 % to 15 %. The derived binormal AUC stayed at about 0.64–0.72
  (docs/TRAINING_OPTIMIZATION_V2.md). Decision weight 10 shifted the trade-off; it did not create
  discrimination.
- **The foundation is not the bottleneck.** Ornith E2 and Qwen Q1 converge to about 0.73 Development
  cross-pair AUC after comparable training. E3 (classification heads, discriminative LoRA), extended thinking
  and E2+ additions did not move it materially.
- **The labels are often not inferable from what the model sees.** In 28 of 40 ESS-0 pilot families the
  verified fix changes code outside the analysed function. Within a pair, a length shortcut alone reaches a
  matched-pair AUC of 0.78–0.88 (docs/ESS_PROTOCOL.md). A token-level objective on such data rewards
  imitation of targets that the input often cannot justify.

The conclusion is that the ceiling is mainly a supervision and data problem. v8 therefore changes the data
(verified families, reconstructed context, evidence-grounded targets, semantic facts). The objective changes
stay few and interpretable.

## Primary arm (detection-first)

| Component | Setting | Why |
| --- | --- | --- |
| Tasks | Detection only, no patch task. Semantic-analysis records are an auxiliary detection-side signal | Patch replies dominated E2's token loss |
| Targets | Evidence-grounded detection replies in the frozen quickeval-review-v2 contract (decision first) | Evaluation parsing and decision scoring stay unchanged |
| Per-example normalization | Each example's loss is the mean over its own supervised tokens | Long replies do not dominate |
| Decision-token weight | 10 | As in E2/Q1 (unchanged factor) |
| Pairwise ranking | `softplus(-(s_vulnerable - s_corrected))` on length-neutral verified pairs, weight 1.0 × the pair's tier weight; a pair is one micro-batch | Targets discrimination directly, threshold-free; `s` = logit(finding) − logit(no_finding) is exactly the evaluation score, and the abstain logit gets no gradient from this term |
| Tier exposure weights | Per-record `weight` from the export (A 1.0, B 0.75, C 0.4; semantic records carry their own) | Verified evidence counts more than weaker evidence |
| Abstention | Insufficient-context records kept with decision `abstain` | Explicit supervision for missing context |

## Control arm (matched)

It uses the same export, families, prompts (including reconstructed context), decisions, CWEs and lines. The
differences:

- Detection records only, with `control_target`: the same decision, CWE and lines with a minimal Garden-style
  evidence sentence.
- Uniform weights and the E2 objective: decision weight 10, no pair ranking.

**Matching.** The primary arm's optimizer steps are computed from its encoded examples:
`sum over epochs of len(example_windows(pair_batches(...), 16))`. The control's detection records are ordered
by `sha256(seed, "garden-v8-control", record_id)` and cycled (or cut) to `16 × ceil(steps / epochs)` examples
per epoch. The trainer caps both arms at exactly the primary's steps, so the learning-rate schedules are
identical. Repeats get the record ids `<id>#rN` and are reported (`control_repeat`).

Supervised tokens are reported per arm, not forced equal. With per-example normalization every example
carries the same weight, so examples per step are the matched unit of exposure.

## What the comparison isolates

| Comparison | Isolates |
| --- | --- |
| Primary − control | The combined effect of the supervision format and objective (evidence-grounded targets, semantic records, tier weights, pair ranking), holding the v8 families, context, steps and schedule fixed |
| Control − Q1/E2 (on Garden validation and development) | The effect of the v8 data with an E2-style objective |
| Not separated | Pair ranking versus semantic records versus tier weights. They are bundled deliberately and get ablations only if the primary arm wins |

Left out on purpose:

- curriculum learning: there is no validated complexity measure yet
- additional contrastive heads: E3 heads did not help
- patch co-training: there is no evidence it helps detection, and it dominates the token loss

## Implementation

- `sentinel/train/garden_v8.py`:
  - export verification (file and per-record SHA-256, the record contract, pair integrity, family-disjoint
    splits) and arm construction
  - overlength accounting: refused above 1 %, never truncated, removed before training so the trainer drops none
  - matched schedule, encoding digests and readiness binding
  - CPU `plan`
  - budgeted `train` supervisor and `_worker`
- `sentinel/train/trainer.py` (additive):
  - a Garden v8 mode with approval, single writer, fresh directory and checkpoint provenance binding the
    export manifest SHA-256, arm and matched steps
  - the capped schedule and per-example `weight` on the normalized loss
  - existing configurations behave exactly as before: weights default to 1.0, and encoding digests bind a
    weight only when it differs from 1.0
- `configs/train/qlora_qwen35_9b_garden_v8_{primary,control}.yaml`:
  - Qwen3.5-9B with the Q1 NF4 QLoRA settings, LoRA modules and schedule
  - the arms differ only in `run_name`, `output_dir`, `data.garden_v8.arm` and `objective`, checked key by key
  - observation cadence differs from Q1 only in `eval_every_steps`, `save_every_steps` (50) and
    `keep_last_checkpoints` (20); the optimization settings are Q1's, checked key by key

The final QA pass (docs/GARDEN_V8_QA.md) audited this objective with CPU gradient tests on a tiny Qwen3.5 model:
mixed pair/single micro-batch accumulation equals the per-example reference gradient, an interrupted run resumes
to the same adapter, and the ranking term now carries the pair's tier weight.

## Readiness checklist

1. The v8 export is materialized and matches `data/garden/v8/export_manifest.json`, and the evaluation items
   match `data/garden/v8/eval_inputs_manifest.json` (`materialize`).
2. `plan --arm primary` and `plan --arm control` show the same optimizer steps, at most 1 % overlength per
   split, and the expected composition by tier, decision, language and CWE.
3. The Qwen3.5-9B snapshot is present offline; the trainer verifies the pinned revision and kernels.
4. Owner approval: `GARDEN_V8_TRAIN_APPROVED=1`.

## AWS commands

```bash
bash scripts/garden_v8_aws.sh materialize
```

```bash
bash scripts/garden_v8_aws.sh plan --arm primary
```

```bash
bash scripts/garden_v8_aws.sh plan --arm control
```

```bash
GARDEN_V8_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh train --arm primary
```

```bash
GARDEN_V8_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh train --arm control
```

Evaluation (separate approval; pre-registered checkpoints only, see docs/GARDEN_V8_QA.md and docs/GPU_RUNBOOK.md):

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval --stage v8
```

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm qwen_v8_primary --cases v8_validation
```

- **Budget:** each arm has a ledger in `runs/garden_v8/ledgers/<arm>`, default cap 8 h and ceiling 12 h
  (`--max-hours`). The worker stops itself shortly before the limit, and rerunning resumes from the last
  checkpoint.
- **Estimates:** `plan` scales the Q1 basis (45 s per optimizer step of 16 examples at 4,096 tokens) by the
  arm's mean tokens per example, at 1.861 USD/h. The GPU memory need is that of Q1's NF4 run, since the
  maximum length is unchanged.
