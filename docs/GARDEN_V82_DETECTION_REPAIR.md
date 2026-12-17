# Garden v8.2 detection + repair: E2's two tasks on the curated data (2026-12-17)

**What it is.** One SFT candidate, `configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml`. It trains E2's two tasks, detection and repair, on the curated Garden v8.2 data. There is no semantic task. **Not trained.** No improvement over E2 Step 200 is claimed; the Q stage will measure it.

**What is new:**
- the export `sentinel.garden.v82.detection_repair`: manifest, selection and rights record in `data/garden/v82/dr/`, private rows in `runs/garden_v82/export_dr`;
- a narrow `patch` task contract in `sentinel.sft`;
- the governed gate entry;
- the Q stage `sft-ornith-v82-detection-repair`.

**Unchanged.** V8.2 (baseline), r2, their manifests and configurations, and every completed run.

**Version 2 (current, § 8).** Detection comes from curation r3, and repair covers both pair conditions. §§ 2–4 give the numbers of version 1; § 8 gives the current ones.

## 1. E2, reconstructed from the code

| Part | E2 (`configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml`) | Reused here? |
| --- | --- | --- |
| Foundation | Ornith-1.5-9B @ `489cb97`, nf4 double-quant, bf16 compute | yes |
| LoRA | r 16, α 32, dropout 0.05, the same 200 target modules | yes |
| Optimizer | seed 1234, lr 1e-4, warmup 0.03, wd 0, max grad norm 1.0, cosine, gradient checkpointing | yes |
| Batching | micro-batch 1 × accumulation 16; 2 epochs | yes (the steps follow from the data) |
| Data | Garden v6 `train.chat.jsonl`: 2,024 detection + 734 patch, the same examples as Q1. 346 steps; Step 200 selected (2.78 h) | no: curated v8.2 (§ 2) |
| Detection | prompt `quickeval-review-v2` (`sentinel.eval.prompt.build_messages`). Reply: `{"decision", "cwe", "start_line", "end_line", "evidence"}`, or `{"decision", "evidence"}` (`sentinel.garden.render`) | same prompt and reply keys (`reply: messages`). The evidence sentence is v8's grounded one, not v6's advisory sentence |
| Repair | task `patch`, prompt `sentinel-patch-v1`: file, context, the finding's CWE and lines, `advisory_summary = target["evidence"]`, the numbered vulnerable excerpt. Reply: one unified diff with excerpt line numbers (`sentinel.garden.supervision.patch_case`) | same prompt, contract and construction (§ 3) |
| Supervision | prompt masked; detection decision token × 10; patch loss weight 1.0; loss = mean of the per-example mean token losses (`objective.normalization: legacy`) | identical: `sentinel.sft` computes exactly this with `decision_token_weight: 10` and no patch weight (= 1.0) |
| Order | tasks mixed in one deterministic per-epoch order (`sentinel.train.data.batches`) | the same function |
| Overlength | dropped and counted, never truncated | the same; 0 dropped |
| Observation | eval and save every 10 steps, keep 40 | every 25 / keep 20 (observation only; the endpoint is the final step) |
| Evaluation | Q stages: detection metrics and governed Garden v6 patch cases, one runtime | the same Q pipeline (§ 5) |

**Deviations forced by the current pipeline:**
- `sentinel.sft` uses the final step as the fixed endpoint. E2's Step 200 was selected among checkpoints.
- The trainer is the modular SFT loop, not the historical trainer. Loss, order and masking are the same functions.

## 2. Detection data

All 2,017 detection records of r2 (train 1,864, validation 153) are kept. Each line is byte-identical to its r2 line, which the builder checks.

| | finding | no_finding | abstain |
| --- | ---: | ---: | ---: |
| Train | 722 | 726 | 416 |
| Validation | 58 | 58 | 37 |

**Inherited from v8.2:** no Tier C without execution evidence, no known conflicts, duplicates or contradicting verifier results.

**r2 record tiers.** r2 keeps 46 train and 6 validation records at Tier C. Their families' fix is execution-verified; that is fix-level evidence, as for every Tier A family. No record has label-level verification (GARDEN_V82.md § 14.1).

## 3. Repair data

**The documented pool is not usable here.** The v8.1 repair index (`data/garden/v81/repair_v1.json`: 594 Garden v6 patch hashes) can only be materialized from the Garden v6 work directory, which is not on this host.

The builder therefore builds the repair examples the way E2's supervision did. It uses each curated family's own verified vulnerable/corrected pair (the B_context pair, else A_isolated; one example per family). The patch is the diff between the two excerpts the detection records show.

Checks per example, in order; the first failing one is recorded in `selection.json`:

| Check | Train | Validation |
| --- | ---: | ---: |
| Families with a pair | 405 | 33 |
| Pair incomplete (a partner left the curation) | −8 | 0 |
| Patch outside the finding's span (scorer rule, ±2 lines) | −6 | −1 |
| Patch adds a syntax error | 0 | −1 |
| Shares an advisory or commit with a Garden v6 record outside the training role (the Q cases) | 0 | −28 |
| License file not verifiable at the commit (abbreviated register SHA) | −1 | 0 |
| PatchEval's pinned files are not the ones at the fix's first parent and the fix (other revisions) | −2 | 0 |
| License file at a fix commit or its first parent differs from the approved one | 0 | 0 |
| Duplicate prompt | 0 | 0 |
| **Kept** | **388** | **3** |

**Rights** (`data/garden/v82/dr/rights.json`, checked upstream):
- For every kept example, the approved license file is byte-identical (SHA-256) at every fix commit and at its first parent. A merge fix uses its first parent, as Garden builds it.
- Where a family pins its file hashes (PatchEval), those files must be the ones at these revisions.
- 354 are covered by `approvals.yaml`, 37 by `approvals_v81.yaml`.
- Licenses: MIT 197, Apache-2.0 138, BSD 44, Zlib 5, AGPL-3.0 3, ISC 2, GPL-3.0 1, Unlicense 1 (copyleft only with the owner's recorded approval).

**Evidence for the patch itself:**

| Evidence | Train | Validation |
| --- | ---: | ---: |
| The executed fix changes no other code, so the verified change is this patch (up to blanked comments) | 69 | 1 |
| The executed fix also changes other code; the execution does not cover this patch alone | 48 | 2 |
| Matched Vitest assertions, pending review | 1 | 0 |
| Static mechanism in this function only (Tier B) | 270 | 0 |

No patch is shown to remove the vulnerability (`security_verified` stays false, as in E2).

**Size.** Changed lines: median 6, p90 17, max 112. 388 examples use B_context, 3 A_isolated.

## 4. Pipeline changes (narrow)

- **`sentinel.sft.config`:** task `patch` exists only together with `detection`.
- **`sentinel.sft.dataset`:** the patch contract:
  - E2's system prompt;
  - a unified diff for the file shown, inside the excerpt, that applies strictly;
  - a kept `finding` twin in the same split and group, with the same CWE and lines.
- **`sentinel.sft.train`:** a dropped finding takes its patch with it, counted as dropped.
- **Unchanged:** encoding, masking and loss (`sentinel.train.data`), shared with E2.
- **`sentinel.sft.gates`:** the export is governed with its own owner approval, `GARDEN_V82_REPAIR_TRAIN_APPROVED` (the v8.2 approval covered the curated export, not these repair records), no exclusion file, a fresh offline `detection_repair.identities` audit and the binding sign-off. Its patch lines count as Garden content.
- **Readiness** (`data/sft/qsa-sft-ornith15-9b-v82-detection-repair-s1234.json`):
  - binding `3580b0631673d4ebb38168aa3ff376675c9c39068803acc881ca14c5eece1a0e`;
  - 2,252 / 156 examples;
  - 141 steps per epoch, **282 steps**;
  - 0 dropped;
  - CPU estimate 1.31 GPU-h (budget 2.5 h).

## 5. Evaluation

`python -m sentinel.eval.q eval --stage sft-ornith-v82-detection-repair` evaluates four arms in one runtime, on the same governed Garden v6 cohorts and patch cases:
- E2 Step 200;
- the v8.1 multi-task run (`ornith_sft_beta2_multitask`);
- the v8.2 multi-task candidate;
- this candidate.

The report gives the candidate minus each reference (`compare`), the E2 re-evaluation consistency and the targets. Detection metrics are accuracy, precision, recall, FPR, strict recall and ROC-AUC. `repair` lists each arm's patch metrics:
- well-formed, applies, syntax OK;
- exact / normalized match with the upstream fix;
- touches span.

Every difference is exploratory (reused development data, no confirmation cohort). The v8.2 multi-task arm must have been trained and verified first.

## 6. Commands (AWS host, repository root)

```bash
bash scripts/garden_v8_aws.sh v82-detection-repair
```

```bash
.venv/bin/python -m sentinel.garden.v82.detection_repair verify
```

```bash
.venv/bin/python -m sentinel.sft preflight configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml --cpu
```

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m sentinel.sft preflight configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

```bash
SENTINEL_SFT_TRAIN_APPROVED=1 GARDEN_V82_REPAIR_TRAIN_APPROVED=1 SENTINEL_SFT_DATA_BINDING=3580b0631673d4ebb38168aa3ff376675c9c39068803acc881ca14c5eece1a0e HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.sft train configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

```bash
.venv/bin/python -m sentinel.sft verify configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

```bash
SENTINEL_SFT_EVAL_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.eval.q eval --stage sft-ornith-v82-detection-repair
```

**Order and notes:**
1. Materialize the export after `v81-build`.
2. `rights` is not needed on AWS: the rights record is committed.
3. A training run that stops resumes with `--resume`.

## 7. Limitations

- **Repair supervision.** It teaches the upstream fix restricted to the function, as in E2. In 48 cases the fix also changes code elsewhere, so the patch is part of a fix.
- **Repair validation.** It has only 3 examples. The 28 others are Q evaluation cases and stay out, so in-run patch loss is a weak signal. Detection validation uses the same 33 families as every v8.2 configuration (observation only).
- **Evidence text.** The patch prompt's advisory text is v8's evidence sentence, which is often a template ("lacks an effective safeguard against …"), not an advisory.
- **What the comparison can show.** Against E2 the difference is total: data, curation, evidence sentences, endpoint and steps (282 vs Step 200 of 346). It cannot isolate one factor.

## 8. Version 2: scaled toward E2's size, without a weaker evidence floor (2026-12-17)

The owner asked for about E2's number of examples at higher quality. Two changes do that without admitting a record that lacks the evidence the earlier version required.

**1. Curation r3** (`curate --profile r3`, `data/garden/v82/r3/`): r2 plus the Tier C families whose Go vulndb REVIEWED report names the family's target function and lists its fix commit (`data/garden/v82/symbol_review.json`, vulndb `f764e30`).
- The rule adds 17 train and 3 validation families: 81 train and 14 validation detection records.
- They keep Tier C. Their evidence level is `family_human_reviewed_symbol_only`. This is human review of the localization; `vulnreport` may propose the changed functions, so it is not fully independent.
- r3 is not governed on its own: it trains only through this export and its own approval.
- Baseline and r2 are unchanged.

**2. Repair for both pair conditions.** B_context and A_isolated, as the detection records come in both. The two examples of a family are views of the same verified fix: `repair_families` counts the independent ones.

| | Training | Validation |
| --- | ---: | ---: |
| Detection finding / no_finding / abstain | 753 / 757 / 435 (1,945) | 64 / 64 / 39 (167) |
| Detection families | 424 | 36 |
| Repair examples (B_context / A_isolated) | 733 (402 / 331) | 4 (2 / 2) |
| Repair families (independent fixes) | 404 | 3 |
| **Examples total** | **2,678** (E2: 2,758) | 171 |

**Repair evidence (training):**
- whole change execution-verified: 137;
- partial change execution-verified: 74;
- pending review: 2;
- static mechanism in the function: 489;
- reviewed vulnerable function: 31.

**Repair exclusions (training):**
- pair incomplete: 16;
- outside the span: 8;
- revision unconfirmed: 4;
- rights not verifiable: 2.

In validation, 57 repair examples are excluded as Q evaluation cases.

**Rights.** For 407 families the license file is bound at every fix commit and its first parent. 675 kept examples are covered by `approvals.yaml`, 62 by `approvals_v81.yaml`.

**Readiness:**
- 2,678 / 171 examples, 168 steps per epoch, **336 steps** (E2: 346);
- 0 dropped;
- CPU estimate 1.48 GPU-h, budget 2.5 h;
- binding `3580b0631673d4ebb38168aa3ff376675c9c39068803acc881ca14c5eece1a0e`.

**Not reached, and why.** The number of independent vulnerabilities stays below E2's: 424 detection families against about 848. More independent families need evidence that is not here:
- execution re-runs (Docker on a build host);
- the owner's decision on SVEN (X1);
- building the 144 reviewed-symbol vulndb candidates.

Admitting the 431 Tier C families without additional evidence would match E2's family count only at E2's evidence level. That is not done here.
