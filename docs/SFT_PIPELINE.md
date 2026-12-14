# Conventional SFT pipeline (`sentinel.sft`)

Status 2026-12-14, after the final quality pass (§ 9). Implemented and verified on CPU. **No GPU run has been started.** Training and evaluating the real foundation need the owner's separate approvals (§ 4).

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
| `budget.py` | One persistent wall-clock/cost ledger per run, shared by all attempts, with a lock. Refuses a spent budget, a changed limit or an unclosed attempt. Two explicit owner actions, each recorded with a note: `budget-extend` raises the limit; `budget-recover` charges a dead attempt. The configuration and its binding stay unchanged. |
| `train.py` | The loop (§ 3), CPU readiness (`plan`), readiness check on the training host. |
| `evaluate.py` | Decision-position scoring; accuracy, precision, recall, FPR, abstention recall with Wilson intervals; ROC-AUC and cross-pair AUC (`v81_metrics`); hand-over of a verified final adapter to `sentinel.eval.q`. |
| `report.py` | `report.md` from `run.json`, including what is *not* measured. |

```
python -m sentinel.sft check-config CONFIG                 # validate, print the digest
python -m sentinel.sft check-data CONFIG                   # verify data, exclusions, integrity; binding hash
python -m sentinel.sft plan CONFIG [--write] [--online]    # CPU readiness with the pinned tokenizer
python -m sentinel.sft train CONFIG [--resume]             # approvals required for the real foundation
python -m sentinel.sft evaluate CONFIG [--step N]          # score a checkpoint on the validation split
python -m sentinel.sft report CONFIG
python -m sentinel.sft budget-recover CONFIG --charge-seconds S --note TEXT
python -m sentinel.sft budget-extend CONFIG --hours H --note TEXT
```

## 3. Training semantics

- **Loss and optimizer:** mean token loss over the assistant reply. The label's first token is optionally weighted (`decision_token_weight`, 10 as in E2). AdamW, cosine schedule with warmup, gradient clipping.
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
- the owner-approved quarantine v1 as the exclusion file;
- a fresh `sentinel.garden.v81.quarantine` audit whose kept rows equal the run's;
- a committed CPU readiness record;
- `SENTINEL_SFT_DATA_BINDING=<binding>`: the owner's sign-off of exactly this data binding, which docs/GARDEN_V81_FINAL_QA.md requires before any post-quarantine run. No repository file grants it.

Tests inject a tiny CPU model and synthetic data. That path needs no approval and can never load the foundation or a governed dataset without the gates above.

## 5. Verification

**CPU tests.** `tests/test_sft_core.py` (31 tests) and the torch-free part of `tests/test_sft_reliability.py` (14 tests) run in the main CI job. The `inference-cpu` job runs `tests/test_sft_training.py` (8 end-to-end tests) and all 26 `test_sft_reliability.py` tests, with torch, transformers and peft pinned in `constraints/train-cpu.txt`. The first independent code review of this change found eight defects (run.json overwritten by a refused attempt, no way to extend a spent budget, governance keyed on manifest bytes, unresolved protected paths, unbound exclusion files, no budget check before evaluation, a wrong comment, an untested stage hand-over). All are fixed and covered by tests.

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
- **Q stage:** `tests/test_q.py` runs `sft-ornith` with fixture backends: E2 is re-evaluated next to the candidate, with archive consistency, the paired comparison and targets.

**Real data (CPU, private Beta-2 export).** The quarantine audit (`python -m sentinel.garden.v81.quarantine`) reproduces the AWS result: 6 excluded, 4,098 detection rows kept, 0 conflicts, 308 validation rows, kept-rows digest `36dff86a…`. `check-data` independently computes the same kept-rows digest. In addition:

| Check | Result |
| --- | --- |
| Identical prompts in train and validation | 0 |
| Families in both splits | 0 |
| Exact repeats in train | 10 (§ 7) |
| Ornith tokenizer files | match the pinned digests |
| Dropped as overlong | 0 |
| Label tokens | distinct: `finding`, `no`, `ab` |

## 6. Candidate `configs/sft/ornith15_9b_beta2_detection_s1234.yaml` (not run)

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

## 10. GPU qualification still required

CPU tests prove the logic, not a real-foundation run. Before the result of the first real run counts as a qualified run, its own record must show:
- the loaded revision proof and the tokenizer digests;
- full GPU placement and optimized kernels (checked automatically);
- no package drift from the frozen reference;
- finite losses and gradient norms throughout;
- peak memory within the GPU;
- a checkpoint save and verification.

A resume on the GPU has not been exercised for this loop. The historical smoke runs qualified the shared building blocks (QLoRA on Ornith, checkpoint resume) on the same host, not this loop.
