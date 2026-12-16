# Conventional SFT pipeline (`sentinel.sft`)

Status 2026-12-14, after the multi-task engineering pass (§§ 11–12).
- **Detection candidate (§ 6):** trained by the owner on a GPU (514 steps). Its result is owner-reported and not in this repository; it did not reach the research objective (docs/ERGEBNISBERICHT_V2_2.md).
- **Multi-task candidate (§ 11):** implemented and verified on CPU only. **No GPU run has been started.** It needs the owner's decisions in § 11.4.

Training and evaluating the real foundation need the owner's separate approvals (§ 4).

## 1. Why a separate, small pipeline

Review of the existing training stack (`sentinel/train`, about 7,600 lines):

| Finding | Consequence |
| --- | --- |
| `trainer.train()` / `_train()` is one ~540-line function with branches for eight experiments (semantic, G0, G1 region-first, E2+, Q1, Garden v8, v8.1 smoke, reduced cohort). Approvals, data rules and frozen schedules live inside the loop. | Every new candidate means editing the shared loop, and every edit risks the historical runs. |
| `TrainConfig` validation (`train/config.py`) holds experiment-specific rules (E2+, Garden v8 arms, semantic layers, cohorts). | A new configuration has to be registered in central code. |
| Generic encoding (`train/data.py`) sits in the same module as the Garden v6 governance loader and the G1 region contract. | Reuse imports governance code. This is acceptable, but it is coupling. |
| Beta-2 trains only through `garden_v8.load_arm`, which binds the original export. Since quarantine v1, `trainer.train()` refuses it, and correctly so. | There was no supported path to train on the post-quarantine data. |
| About 1,500 lines of v8.1-specific qualification (`v81_smoke`, `v81_resume`, `v81_qualification`, `v81_preflight`). | These are experiment scaffolding, not a reusable workflow. |
| Q evaluation stages are hard-coded arm registries. | A new candidate needs a small, explicit registration (done for `sft-ornith`). |

**Decision.** The historical code stays unchanged, so its artifacts remain reproducible. A new compact package reuses the generic pieces:
- pinned model loading and LoRA, extracted unchanged as `trainer.load_pinned_causal_lm` and `trainer.attach_lora`; the old functions delegate to them;
- encoding, batching, per-example loss, gradient-accumulation windows;
- the checkpoint checksum helpers;
- the metric definitions.

Nothing else was refactored. No new dataset version was created.

## 2. Components

| Module | Responsibility |
| --- | --- |
| `config.py` | One YAML file, `schema_version: sft-1`, validated strictly: unknown or missing keys, types, ranges. Its SHA-256 binds checkpoints and reports. |
| `dataset.py` | Manifest-verified JSONL splits (file and per-line SHA-256), task filter, reply field, exclusions bound to their own pinned digest and the train file's digest. Fail-closed integrity checks: duplicate ids, label ≠ reply, contradictory identical prompts, identical prompts across splits, groups in both splits. Repeats and balance are reported. Produces the data binding hash. |
| `gates.py` | Approvals (§ 4). Protected cohort manifests are never training data. |
| `model.py` | Pinned foundation, revision proof by file digests (`hf_revision`), LoRA/QLoRA. |
| `checkpoint.py` | Atomic, checksummed checkpoints in the layout the evaluation backends already verify. Resume requires the identical binding. A checkpoint is never overwritten. |
| `budget.py` | One persistent wall-clock/cost ledger per run, shared by all attempts, with a lock. Refuses a spent budget, a changed limit or an unclosed attempt. Two explicit owner actions, each recorded with a note: `budget-extend` raises the limit, either by an added allowance (`--add-hours`) or to a new total (`--new-total-hours`); `budget-recover` charges a dead attempt. The configuration and its binding stay unchanged. |
| `train.py` | The loop (§ 3), CPU readiness (`plan`), readiness check on the training host. |
| `evaluate.py` | Decision-position scoring; accuracy, precision, recall, FPR, abstention recall with Wilson intervals; ROC-AUC and cross-pair AUC (`v81_metrics`); hand-over of a verified final adapter to `sentinel.eval.q`. |
| `report.py` | `report.md` from `run.json`, including what is *not* measured. |
| `checks.py` | `preflight` (every precondition of `train`, each failure with what to do) and `verify` (a finished run's artifacts). Neither trains, loads the model or sets an approval. |

```
python -m sentinel.sft check-config CONFIG                 # validate, print the digest
python -m sentinel.sft check-data CONFIG                   # verify data, exclusions, integrity; binding hash
python -m sentinel.sft plan CONFIG [--write] [--online]    # CPU readiness with the pinned tokenizer
python -m sentinel.sft preflight CONFIG [--cpu]            # every precondition of train (exit 0 ready, 4 decisions missing, 1 fail)
python -m sentinel.sft train CONFIG [--resume]             # approvals required for the real foundation
python -m sentinel.sft evaluate CONFIG [--step N]          # score a checkpoint on the validation split
python -m sentinel.sft report CONFIG
python -m sentinel.sft verify CONFIG                       # a finished run's artifacts
python -m sentinel.sft budget-recover CONFIG --charge-seconds S --note TEXT
python -m sentinel.sft budget-extend CONFIG (--add-hours H | --new-total-hours T) --note TEXT
```

## 3. Training semantics

- **Loss and optimizer:** mean token loss over the assistant reply. The label's first token is optionally weighted (`decision_token_weight`, 10 as in E2). AdamW, cosine schedule with warmup, gradient clipping.
- **Multi-task (§ 11):** every example counts equally: the loss of a micro-batch is the mean over its examples of each example's own mean reply-token loss. A long analysis reply therefore does not outweigh a short detection reply by its token count. The decision-token weight applies to detection examples only; semantic examples get the plain token loss.
- **Order:** deterministic per-epoch order. Gradient-accumulation windows are aligned to each epoch.
- **`run.json`:** written atomically at the start, at every checkpoint and at the end, whatever the outcome. The start write happens only after the budget lock and ledger checks pass, so a refused attempt leaves an earlier run's record untouched.
- **Budget:** checked after every optimizer step, and before every evaluation; an evaluation that the remaining budget would not cover is recorded as skipped.
- **Outcomes:**

  | Status | What happened |
  | --- | --- |
  | `completed` | Final evaluation and checkpoint written. |
  | `stopped_budget` | Checkpoint written. Resumable after `budget-extend`. |
  | `failed` | Non-finite loss or gradient norm, non-finite validation scores, or any error. A non-finite gradient is caught before the optimizer step, so no weight and no checkpoint holds that state. |
  | `interrupted` | Ctrl-C or SIGTERM. |

- **Resume:** the checkpoint's checksums and binding are verified before the model loads. The run then continues where it stopped, with the same order, schedule, optimizer and RNG state. On CPU the resumed adapter is byte-identical to an uninterrupted run (tested). On a GPU, non-deterministic kernels can make it numerically close rather than identical.
- **Restart:** an attempt that ended before its first optimizer step (e.g. the model failed to load) can be started again in the same directory. Its record goes into `attempt_history`, and the ledger keeps counting. A completed run, or one that got past step 0, is never restarted.
- **Real-foundation preconditions:** all on CPU, before the budget, `run.json` or any GPU memory is touched:
  - a clean committed checkout (tracked files);
  - packages equal to the host's frozen runtime reference (`runs/garden_v81/runtime_reference.json`), when one exists;
  - the pinned tokenizer files (digest-verified; the host's `HF_HUB_OFFLINE` decides whether a missing snapshot may be fetched);
  - the committed CPU readiness.

  After loading, training requires full GPU placement and the optimized Gated DeltaNet kernels, as the historical trainer does for controlled NF4 runs. Evaluation does not: the reference kernels give correct scores.
- **Readiness:** a run whose CPU readiness is committed (`data/sft/<run_name>.json`) trains only if the host reproduces the same configuration, data binding, encoding digests, label tokens, schedule and drops. For a governed dataset the record is mandatory.

## 4. Gates

They add to the project's gates and never replace them.

| Action | Requires |
| --- | --- |
| Train or evaluate the pinned foundation | `SENTINEL_SFT_TRAIN_APPROVED=1` or `SENTINEL_SFT_EVAL_APPROVED=1` (owner GPU approval) |
| Train on Garden v8.1 Beta-2 (any model) | All of the below |

**Governance is decided by content, not by file names.**
- A dataset holding any line of the committed Garden v8 or v8.1 exports (by line hash) trains only through the frozen Beta-2 manifest itself; a reformatted copy or a subset is refused.
- Manifests or data directories inside the cohort and evaluation trees are refused after path resolution.
- Other data sources are not detected; their rights review precedes the owner's GPU approval.

For Beta-2:
- `GARDEN_V81_TRAIN_APPROVED=1`;
- the task selection `detection` or `[detection, semantic]`, nothing else;
- the exclusion file of that selection: quarantine v1 (`23ddb4f2…`) for detection, its multi-task extension (`0db97354…`, § 11.2) for both tasks;
- a fresh audit (`sentinel.garden.v81.quarantine`, or `quarantine_multitask` for both tasks) whose kept rows equal the run's, per task;
- a committed CPU readiness record;
- `SENTINEL_SFT_DATA_BINDING=<binding>`: the owner's sign-off of exactly this data binding, which docs/GARDEN_V81_FINAL_QA.md requires before any post-quarantine run. No repository file grants it.

Tests inject a tiny CPU model and synthetic data. That path needs no approval and can never load the foundation or a governed dataset without the gates above.

## 5. Verification

**CPU tests.** The `inference-cpu` job runs all 106 SFT tests, with torch, transformers and peft pinned in `constraints/train-cpu.txt`:

| File | Tests | Torch-free (main CI job) |
| --- | ---: | ---: |
| `tests/test_sft_core.py` | 37 | 37 |
| `tests/test_sft_reliability.py` | 26 | 14 |
| `tests/test_sft_training.py` | 8 end-to-end | 0 |
| `tests/test_sft_multitask.py` (§ 11) | 22 | 20 |
| `tests/test_sft_checks.py` (`preflight`, `verify`) | 13 | 10 |

The main CI job runs the torch-free subset. The first independent code review of this change found eight defects (run.json overwritten by a refused attempt, no way to extend a spent budget, governance keyed on manifest bytes, unresolved protected paths, unbound exclusion files, no budget check before evaluation, a wrong comment, an untested stage hand-over). All are fixed and covered by tests.

- **Configuration:** validity and digest; 9 refusal cases; the pinned foundation file.
- **Data:**
  - tampering, an extra line, contradictory labels (refused until a pinned exclusion), changed exclusion digest;
  - group and prompt leakage, label ≠ reply, task filter, reply field.
- **Gates:** real foundation; Beta-2 approval order; protected cohorts.
- **Gates, by content and by path:** copied Garden lines under another manifest; protected paths spelled `./`, `..` or absolute.
- **Budget:** ledger across attempts, lock, changed limit, unclosed attempt, explicit recovery and extension.
- **Training (tiny Qwen3.5-architecture model, benign colour task):**
  - **It learns:** accuracy 0.33 → ≥ 0.75 and ROC-AUC ≥ 0.8 on unseen validation groups (locally 0.917 and 1.0); loss falls.
  - **Artifacts:** checkpoints, `run.json` and `report.md`.
  - **Compatibility:** the final adapter passes `describe_adapter`; checkpoint evaluation reproduces the in-run evaluation.
  - **Reproducibility:** identical losses and byte-identical adapters across runs.
  - **Crash recovery:** a crash at step 10 resumes from step 8 to a byte-identical final adapter.
  - **Refusals:** a changed configuration or a damaged checkpoint is refused.
  - **Failure modes:** a budget stop blocks further attempts without touching `run.json`, and the run completes after an explicit extension; a non-finite loss fails closed without a checkpoint.
  - **Hand-over:** the adapter is handed to the Q evaluator, and a mismatched base model is refused.
  - **Readiness:** a host whose encoding differs is refused.
- **Q stage:** `tests/test_q.py` runs `sft-ornith` and `sft-ornith-multitask` with fixture backends: E2 is re-evaluated next to the candidates, with archive consistency, the paired comparisons and targets.
- **Multi-task (benign colour task with analysis twins):**
  - both contracts;
  - 7 configuration refusals, and one canonical task order;
  - 6 contract and twin violations, and a semantic record without a string id;
  - an exclusion that must take the twin along;
  - contradictory twins refused until both pairs are excluded;
  - an overlong detection example drops its semantic twin too;
  - per-task readiness;
  - end-to-end training with per-task validation loss and detection-only decision metrics;
  - a crash at step 9 resumed to a byte-identical adapter.
- **Operations:**
  - `preflight`: ready, missing approvals (never set), the CLI path without a foundation pin, missing tokenizer, readiness drift, budget states, unreadable or foreign ledgers, a corrupt `run.json`, the real candidates without their export, exit codes;
  - `verify`: a completed run, an altered adapter, a stale or missing report, an interrupted run;
  - budget extension: `--add-hours` and `--new-total-hours` exclusive, a bare `--hours` refused, no reduction, at least 1 s and at most 72 h each; `budget-recover` without an open attempt.

**Independent review of the multi-task change** (code-review, high). Eight findings; all were addressed, and each fix has a regression test:
1. `preflight` decided "real foundation" from the configuration, while the `train` CLI always loads the foundation. It could report ready for a run that `train` refuses. Now it checks the CLI's path by default.
2. A detection example dropped as overlong could leave its semantic twin in training. Twins are now dropped together.
3. A non-string semantic `record_id`: on inspection, `_read` already refuses it before `_example`. A regression test pins that.
4. Five minor points:
   - `budget-extend` with a sub-second allowance crashed;
   - a misleading `data.task` message for non-lists;
   - a corrupt or foreign budget ledger crashed `preflight`;
   - `budget-recover` showed a traceback;
   - "isolates the semantic task" overstated the comparison (§ 11.4).

**Real data (CPU, private Beta-2 export).** The quarantine audit (`python -m sentinel.garden.v81.quarantine`) reproduces the AWS result: 6 excluded, 4,098 detection rows kept, 0 conflicts, 308 validation rows, kept-rows digest `36dff86a…`. `check-data` independently computes the same kept-rows digest. In addition:

| Check | Result |
| --- | --- |
| Identical prompts in train and validation | 0 |
| Families in both splits | 0 |
| Exact repeats in train | 10 (§ 7) |
| Ornith tokenizer files | match the pinned digests |
| Dropped as overlong | 0 |
| Label tokens | distinct: `finding`, `no`, `ab` |

## 6. Candidate `configs/sft/ornith15_9b_beta2_detection_s1234.yaml` (run by the owner, 514 steps)

The configuration's header still says "Not run". It stays unchanged: its digest binds the owner's run, its checkpoints and its committed readiness record.

**Recipe.** E2's recipe:
- Ornith-1.5-9B @ `489cb97`, QLoRA NF4, LoRA r16/α32 on 200 modules;
- learning rate 1e-4, 2 epochs, 16 examples per step, decision-token weight 10.

It runs on the Beta-2 detection records after quarantine v1, with minimal targets (`control_target`).

**CPU readiness** (`data/sft/qsa-sft-ornith15-9b-beta2-detection-s1234.json`):

| Item | Value |
| --- | --- |
| Train examples | 4,098 (1,600 finding / 1,602 no_finding / 896 abstain) |
| Validation examples | 308 |
| Optimizer steps | 514 |
| Mean tokens per example | 1,368 |
| Estimate | about 2.2 GPU-h (about 4 USD) plus evaluation |
| Budget cap | 3 h |

**Endpoint.** The final step, fixed now. No checkpoint is selected on development data.

**Comparison with E2.** E2 trained detection *and* patch on Garden v6. The candidate trains detection only on Beta-2. A comparison therefore measures the total difference, not a data effect.

### AWS commands (in this order; each GPU step only after the owner's approval)

Prerequisite: the Beta-2 export is materialized and verified on the host, and the tree is a clean checkout of the pushed commit.

```bash
bash scripts/garden_v8_aws.sh v81-verify
```

```bash
.venv/bin/python -m sentinel.sft check-data configs/sft/ornith15_9b_beta2_detection_s1234.yaml
```

The printed `binding_sha256` must be `cc8189b26c51bded918ad5cb20dbea81d0de0b0557bbafe5d9c305ea40534817`. Then reproduce the committed readiness offline. The output must equal the committed record:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m sentinel.sft plan configs/sft/ornith15_9b_beta2_detection_s1234.yaml > /tmp/sft_plan.json && diff <(python3 -m json.tool --sort-keys /tmp/sft_plan.json) <(python3 -m json.tool --sort-keys data/sft/qsa-sft-ornith15-9b-beta2-detection-s1234.json)
```

Training (owner approvals: GPU, Beta-2, data binding):

```bash
SENTINEL_SFT_TRAIN_APPROVED=1 GARDEN_V81_TRAIN_APPROVED=1 SENTINEL_SFT_DATA_BINDING=cc8189b26c51bded918ad5cb20dbea81d0de0b0557bbafe5d9c305ea40534817 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.sft train configs/sft/ornith15_9b_beta2_detection_s1234.yaml
```

After an interruption, the same command with `--resume`. Then the comparable evaluation. E2 Step 200 is re-evaluated in the same runtime, with validation-only calibration per arm:

```bash
SENTINEL_SFT_EVAL_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.eval.q eval --stage sft-ornith
```

The result is `runs/q/eval/sft-ornith/shareable.json`. Its sections:
- `arms.*.generated_development`: accuracy, precision, recall, FPR and strict recall, by E2's definitions;
- `sft.*`: the paired comparison with uncertainty;
- `sft.e2_reevaluation_consistency`: must show E2 reproducing its archive.

## 7. Data quality of the candidate data

From the committed artifacts and the CPU checks above. Nothing was relabelled.

- **Contradictions:** 3 groups (6 rows) quarantined. 0 remain in detection. The audit counts 3 semantic-task conflicts outside its scope; the candidate does not use the semantic task.
- **Duplicates:** 10 pairs of identical prompts with the same label (`insufficient`, abstain), each pair from two different families (the same excerpt in two advisories). That is 20 rows, 0.5 %. Reported, kept.
- **Independence and leakage:**
  - train and validation are disjoint by family (887 / 68) and repository (621 / 55);
  - no prompt occurs in both;
  - the Garden v6 validation and development cohorts, on which E2's reference numbers were measured, share **0** repositories with Beta-2 training (75 development-role and 56 retired-development repositories checked).
  - The v8.1 C2 calibration cohort is not independent: 8 of its 10 repositories are in training (docs/GARDEN_V81_FINAL_QA.md).
- **Balance:**

  | Split | finding | no_finding | abstain |
  | --- | ---: | ---: | ---: |
  | Train | 1,600 (39 %) | 1,602 (39 %) | 896 (22 %) |
  | Validation | 123 | 122 | 63 |

  Train by language: Go 1,325, Python 1,308, JavaScript 876, TypeScript 589. Validation has less TypeScript (29 of 308).

  The largest family holds 0.15 % of training. There are 166 distinct CWEs; the five largest account for 31 % of positives.
- **Annotation confidence:**
  - Labels come from the fix history: vulnerable before the fix, corrected after it, abstain when context is withheld. They were not independently annotated.
  - Execution-verified (Tier A): 502 rows (12 %). Tier B: 1,511 (37 %). Tier C: 2,085 (51 %).
  - Minimal targets carry no explanation. Grounded targets are templated CWE sentences.

## 8. Limits

- **Not done:** no GPU qualification of this loop on the real foundation (QLoRA + gradient checkpointing on Ornith). The building blocks are the ones the historical runs used; the loop around them is new. Its first real run is also its qualification and is reported as such.
- **What the in-run evaluation is:** monitoring only, by decision position without a tuned threshold. Strict recall, CWE and localization come only from the Q stage.
- **Development cohort:** it is reused data. Earlier model and checkpoint decisions used it repeatedly (docs/GARDEN_V7_EVIDENCE.md), and E2 is the reference that survived them, so the comparison can favour E2. Every difference there is exploratory; a confirmatory claim needs an independent cohort (v2) and the existing study gates.
- **Sample size:** development has 239 cases (113 positive, 99 negative). One false positive moves the FPR by about 1 point, and the 95 % interval of a recall near 0.4 spans about ±9 points. Only large differences can be read; the Q stage reports paired intervals.

## 9. Final quality pass (2026-12-14)

Every module was read in full. Each suspected defect was reproduced before it was fixed, and each fix has a regression test (`tests/test_sft_reliability.py`). A second independent review of the change set followed; its findings are fixed too.

| # | Defect (how it showed) | Correction |
| --- | --- | --- |
| 1 | **A non-finite gradient with a finite loss was applied.** Injected NaN gradients in the last steps: status `completed`, NaN weights in the final adapter, an evaluation that "predicted" one label for every case | The gradient norm is checked before the optimizer step: status `failed`, no update and no checkpoint of that state |
| 2 | **Non-finite scores became predictions.** The argmax over NaN log-probabilities picks the first label | `EvaluationError`; in training the run fails |
| 3 | **Duplicate YAML keys were silently accepted.** A second `learning_rate: 0.5` won | Refused, with the line number. Unhashable keys are a config error too |
| 4 | **Malformed records gave raw errors without a location** (`KeyError`, `ValueError`, `UnicodeDecodeError`) | Schema checks: string `record_id`; `{role, content}` messages; system only first; exactly the last message is the assistant reply; valid UTF-8. The error names file and line. All 8,824 real records pass, and the binding is unchanged |
| 5 | **A failure before the first checkpoint blocked the directory.** Restart said "already holds a run", resume said "no checkpoint". The only way out was a new `output_dir`, which changes the config digest and invalidates the committed readiness | Restart allowed when the earlier attempt never got past step 0 (§ 3) |
| 6 | **The real path had no GPU placement/kernel, package or clean-checkout checks.** The historical trainer has them. Without the optimized kernels the run would spend its budget on the slow fallback | Preconditions and post-load checks (§ 3), reusing `v81_preflight.check_git` / `check_packages` and `sentinel.eval.preflight` |
| 7 | **The readiness check ran after the 9B model load.** A deterministic CPU refusal cost GPU minutes and budget | Checked before the budget and the load, with the digest-verified pinned tokenizer |
| 8 | **`evaluate` printed metrics without saying whether the checkpoint is the run's result** | `run_status` and `final_checkpoint` in the output; unreadable `run.json` and evaluation errors handled |
| 9 | **"Bit-for-bit resume" was claimed for every host** | Qualified: exact on CPU, numerically close on GPU |

**Test-fixture defect found on the way.** All synthetic records shared one system-message dict, so a test that mutated it leaked into later tests. Each record now gets its own copy.

**Efficiency.** No throughput change was implemented. The only measurable gain is item 7: a refused attempt no longer loads the model.

Analysis, not implemented: computing the LM head only for reply positions (`logits_to_keep`) would save about 10 % of the forward FLOPs, since about 1,340 of the mean 1,368 tokens per example are prompt (29 are supervised). It changes the loss path and therefore needs its own GPU qualification.

**Verified unchanged on the real data.**
- `check-data` gives binding `cc8189b2…` and kept-rows digest `36dff86a…`.
- `plan` reproduces the committed readiness record exactly, offline.
- No quarantined line is among the kept examples.
- ESS and the protected cohorts are disjoint from training.
- The 68 validation families are the frozen v8 evaluation families. They are used for observation only; nothing in `sentinel.sft` selects a checkpoint.

## 9a. Garden v8.2 reliability fixes (2026-12-16)

These are in docs/GARDEN_V82.md § 8; each has a regression test, and both readiness records reproduce unchanged:
- **Strict JSON:** records, replies, analysis objects, the manifest and exclusion files refuse duplicate keys and non-finite numbers. A reply with two `decision` keys used to pass the label check while training the other label.
- **Damaged checkpoint:** resuming from it raises an error that names the earlier intact checkpoint; setting the damaged one aside resumes from there.
- **Metrics:** `abstention_case_finding_rate` and `over_abstention_rate`, as in QuickEval.
- **Q stage reports:** the SFT stages no longer present the Q1 preregistration as theirs.

## 10. GPU qualification still required

CPU tests prove the logic, not a real-foundation run. Before the result of the first real run counts as a qualified run, its own record must show:
- the loaded revision proof and the tokenizer digests;
- full GPU placement and optimized kernels (checked automatically);
- no package drift from the frozen reference;
- finite losses and gradient norms throughout;
- peak memory within the GPU;
- a checkpoint save and verification.

A resume on the GPU has not been exercised for this loop. The historical smoke runs qualified the shared building blocks (QLoRA on Ornith, checkpoint resume) on the same host, not this loop.

The owner's detection run (514 steps) is evidence that the loop ran to completion on the GPU host. Its record is not in this repository, so the points above are not checked here. The multi-task candidate adds replies of up to 3,825 tokens (mean 1,397); its peak memory has not been measured on the GPU.


## 11. Multi-task candidate `configs/sft/ornith15_9b_beta2_multitask_s1234.yaml` (not run)

One new candidate: the detection candidate's recipe (§ 6) on the eligible detection **and** semantic records of the frozen Beta-2 export. No new foundation, architecture, Garden version, head or ranking objective; the adapter is a plain PEFT LoRA adapter like the detection candidate's.

### 11.1 Task contracts (`dataset.py`, fail closed)

| Task | Reply | Label |
| --- | --- | --- |
| `detection` | the configured reply source (`control_target`); it must start with `{"decision": "<label>"` | `decision` field; equal to the reply's decision |
| `semantic` | the export's assistant message: one JSON object with exactly `security_property, inputs, data_flow, conditions, safeguards_observed, safeguards_missing, decision, cwe, locations, uncertainty` | the object's `decision`; `cwe` is non-null exactly for `finding` |

**Twin rule.** Every semantic record `X:semantic` needs its detection twin `X` among the kept records, in the same split and family, with the same decision and, for a finding, the same CWE. An exclusion that removes a detection row but keeps its semantic twin is refused. A configuration lists both tasks (`task: [detection, semantic]`) with one reply source per task; a semantic-only selection is refused. Single-task configurations bind exactly as before (regression anchors in `tests/test_sft_core.py`).

### 11.2 Quarantine extension (PROPOSED, not approved)

`data/garden/v81/quarantine_v1_multitask.json` (`0db97354…`) is quarantine v1 plus the semantic siblings of its six detection rows: lines 822/7190, 1110/8042, 1112/8044. These are exactly the three semantic conflict groups that the v1 audit counts outside its scope. Without them, the multi-task run would train on identical inputs with contradictory decisions. The file is bound to v1's digest, the export manifest and the train file, and it carries `training_approved: false`. No file grants it: the owner approves it only by signing off the multi-task data binding. `python -m sentinel.garden.v81.quarantine_multitask` audits it read-only:
- 12 lines excluded;
- 4,098 detection rows kept (digest `36dff86a…`, the same as the detection candidate) and 4,098 semantic rows (`d93de095…`);
- 0 remaining conflicts;
- 308 + 308 validation rows.

### 11.3 Qualification of the data (CPU, private export; its file hashes match the manifest)

| Check | Result |
| --- | --- |
| Train / validation | 8,196 (4,098 per task) / 616 (308 per task) |
| Labels per task, train | 1,600 finding / 1,602 no_finding / 896 abstain |
| Twins | 4,406 semantic records paired; 0 detection records without a twin |
| Semantic decision and CWE vs. detection twin | equal for every kept pair |
| Contradictions, cross-split prompts, families in both splits | 0, 0, 0 |
| Exact repeats in train | 20: the 10 known abstain pairs (§ 7), in both tasks |
| Dropped as overlong (4,096) | 0; longest example 3,825 tokens |
| Validation independence | as § 7: disjoint families and repositories; the v6 cohorts of the Q stage share 0 repositories with training |

**What the semantic records are.** The Garden v8 pipeline generated the analysis objects; people did not write or review them. Their own `uncertainty` field says that catalog matches are heuristic. Their decision and CWE repeat the detection twin's, so they add no new label information. What they add is supervised explanation text, whose accuracy has not been verified independently. Nothing was relabelled.

**Provenance and rights.** Every semantic record shares its twin's family, and therefore its advisory and repository. It is a row of the same frozen, manifest-pinned files. The semantic text was not separately re-reviewed for rights; it is derived from the same sources (assumption: covered by the export's rights review).

**Decision: uniform example weight 1.0.** The export assigns the semantic records per-record weights (0.2 / 0.375 / 0.5) for the Garden v8 arm recipes. This conventional recipe does not apply them, so every example counts once (§ 3). As a result, the semantic task carries the same weight per example as detection.

### 11.4 Readiness, budget and owner decisions

`data/sft/qsa-sft-ornith15-9b-beta2-multitask-s1234.json`:

| Item | Value |
| --- | --- |
| Data binding | `42f239e0c0808d7b1337ad5d1a3d50cf6dbe542bbc7331cb3dcb9543f05160e4` |
| Optimizer steps | 1,026 (2 epochs × 513, 16 examples per step) |
| Mean tokens per example | 1,397 (detection 1,368, semantic 1,426) |
| Supervised tokens per example | detection 28.7, semantic 286.4 |
| Estimate | about 4.4 GPU-h (about 8.1 USD) for training; evaluation not included |
| Budget cap | 6 h (`max_hours`) |

The configuration differs from the detection candidate only in the semantic task, the exclusion file, `eval_every_steps` (100) and the budget (tested). Each detection example is seen as often as in the detection run (2 epochs). The union, however, doubles the optimizer steps (1,026 vs 514) and stretches the cosine schedule. A comparison therefore measures adding the semantic records as a whole; it does not separate the task effect from the extra updates.

**In-run evaluation.** Decision metrics use the 308 detection validation examples only. `validation_loss` stays the detection loss, comparable with the detection run, and `validation_loss_by_task` adds the semantic loss.

**Owner decisions required before any GPU step:**
1. Approve the quarantine extension by signing off the binding: `SENTINEL_SFT_DATA_BINDING=42f239e0c0808d7b1337ad5d1a3d50cf6dbe542bbc7331cb3dcb9543f05160e4`.
2. `GARDEN_V81_TRAIN_APPROVED=1` and `SENTINEL_SFT_TRAIN_APPROVED=1` for this run.
3. Separately, `SENTINEL_SFT_EVAL_APPROVED=1` for the comparative evaluation.

### 11.5 Comparative evaluation

`python -m sentinel.eval.q eval --stage sft-ornith-multitask` evaluates three arms in one runtime:
- E2 Step 200, re-evaluated;
- the detection SFT run;
- the multi-task SFT run.

It uses validation-only calibration per arm and reports the paired comparisons `ornith_sft_beta2_multitask_minus_ornith_e2_step200` and `…_minus_ornith_sft_beta2`, the E2 re-evaluation consistency and the targets. The default budget is 6 h, with a ceiling of 7 h. The detection arm's final adapter must be on the host and verify (`python -m sentinel.sft verify configs/sft/ornith15_9b_beta2_detection_s1234.yaml`).

## 12. Operational runbook (both candidates)

`CONFIG` is `configs/sft/ornith15_9b_beta2_multitask_s1234.yaml` (or the detection candidate's file). Run every command from a clean checkout of the pushed commit, with the export materialized (`bash scripts/garden_v8_aws.sh v81-verify`). GPU steps come only after the owner's approvals.

1. **CPU checks (no GPU, no approvals).** This reports every precondition with what to do. `--cpu` skips the GPU host's checks, so it proves CPU readiness only:
   ```bash
   .venv/bin/python -m sentinel.sft preflight CONFIG --cpu
   ```
2. **On the GPU host.** The full preflight adds GPU and VRAM, CUDA, bf16 and the recurrent kernels, bitsandbytes, disk, RAM and the pinned weights in the local cache. Exit code 0 means ready, 4 means only owner decisions are missing, 1 means a failure; each failure names its fix.
   ```bash
   HF_HUB_OFFLINE=1 .venv/bin/python -m sentinel.sft preflight CONFIG
   ```
   If the tokenizer is not cached, run `plan CONFIG --online` once. If the weights are missing, run `huggingface-cli download <model> --revision <pinned>`; the digests are checked when the model loads.
3. **Train** (owner approvals; § 11.4 for the binding):
   ```bash
   SENTINEL_SFT_TRAIN_APPROVED=1 GARDEN_V81_TRAIN_APPROVED=1 SENTINEL_SFT_DATA_BINDING=<binding> HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.sft train CONFIG
   ```
   A refusal prints its reason and points to `preflight`. Ctrl-C or SIGTERM closes the ledger and keeps the last checkpoint.
4. **Interrupted:** the same command with `--resume`. It verifies the checkpoint's checksums and binding before the model loads.
5. **Process killed (SIGKILL, host loss):** the ledger keeps an open attempt. Take its duration from the host's records, then:
   ```bash
   .venv/bin/python -m sentinel.sft budget-recover CONFIG --charge-seconds S --note "host lost at ..."
   ```
6. **Stopped at the budget (`stopped_budget`):** the owner decides on an extension, stating either the hours added or the new total for all attempts; a bare `--hours` is refused as ambiguous. Then resume.
   ```bash
   .venv/bin/python -m sentinel.sft budget-extend CONFIG --add-hours 1 --note "owner: finish the schedule"
   ```
7. **After the run:** check the artifacts (run status, every checkpoint, the final adapter as plain LoRA, the final evaluation, the report and the ledger):
   ```bash
   .venv/bin/python -m sentinel.sft verify CONFIG
   ```
8. **Comparative evaluation** (owner approval `SENTINEL_SFT_EVAL_APPROVED=1`): `sentinel.eval.q eval --stage sft-ornith` (detection) or `--stage sft-ornith-multitask` (§ 11.5).

**Later 8-bit inference.** The adapter is plain PEFT LoRA on the pinned Ornith revision, with no saved modules or extra heads, and `verify` checks this. It loads onto an 8-bit or NF4 base with `PeftModel.from_pretrained`. It was trained against the NF4 base, so 8-bit inference quality has to be measured; it is not assumed.
