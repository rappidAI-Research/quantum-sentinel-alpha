# Garden v8.2 detection + repair: E2's two tasks on the curated data (2026-12-17)

**What it is.** One SFT candidate, `configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml`. It trains E2's two tasks, detection and repair, on the curated Garden v8.2 data. There is no semantic task. **Completed.** The owner supplied the [two-arm result against E2](E2_RECOVERY.md) on 2026-12-19. Earlier planning and launch instructions below are historical. Do not restart the run.

**What is new:**
- the export `sentinel.garden.v82.detection_repair`: manifest, selection and rights record in `data/garden/v82/dr/`, private rows in `runs/garden_v82/export_dr`;
- a narrow `patch` task contract in `sentinel.sft`;
- the governed gate entry;
- the Q stage `sft-ornith-v82-detection-repair`.

**Unchanged.** V8.2 (baseline), r2, their manifests and configurations, and every completed run.

**Version 4 (current, § 11; owner-approved for training).** Detection comes from curation r5 (r3 on the evidence of the isolated re-runs, plus the owner's property review), and repair covers both pair conditions. §§ 2–4 give the numbers of version 1, § 8 of version 2, § 10 of version 3, § 11 the current ones.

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
- **Readiness of version 1** (`data/sft/qsa-sft-ornith15-9b-v82-detection-repair-s1234.json` now holds version 3, § 10):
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
SENTINEL_SFT_TRAIN_APPROVED=1 GARDEN_V82_REPAIR_TRAIN_APPROVED=1 SENTINEL_SFT_DATA_BINDING=4395655302f8ba7e42643b2ce805f408dce7582a74745fdffc115babb00488a0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.sft train configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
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
- binding `3580b0631673d4ebb38168aa3ff376675c9c39068803acc881ca14c5eece1a0e` (version 2, superseded by § 10).

**Not reached, and why.** The number of independent vulnerabilities stays below E2's: 424 detection families against about 848. More independent families need evidence that is not here:
- execution re-runs (Docker on a build host);
- the owner's decision on SVEN (X1);
- building the 144 reviewed-symbol vulndb candidates.

Admitting the 431 Tier C families without additional evidence would match E2's family count only at E2's evidence level. That is not done here.

## 9. How reliable is Tier B? (`sentinel.garden.v82.tier_b_audit`, 2026-12-18)

**Method.** Static mechanism evidence is measured against execution in the Beta-2 families. A family is gold when its latest verifier outcome in `data/garden/v82/execution.json` is definitive:
- `verified_property_difference` counts as agreement;
- `unsupported_or_disputed` counts as disagreement.

Not gold:
- outcomes pending review against the property (a matched Vitest assertion difference: B 1, C 2), since the curated exports do not accept them either;
- `no_regression_test` and unfinished outcomes.

The record is `data/garden/v82/tier_b_audit.json` (`build` / `verify`, byte for byte). Intervals are Wilson 95 %. Tier A agrees in 119 of 119 by construction (A *is* the verified outcome) and is not a measurement.

| Register tier | Agreement | 95 % interval | Without `reference_fix_fails_poc` | 95 % interval |
| --- | ---: | --- | ---: | --- |
| B (static mechanism) | 17 / 30 = 57 % | 39–73 % | 17 / 24 = 71 % | 51–85 % |
| C (advisory only) | 15 / 33 = 45 % | 30–62 % | 15 / 22 = 68 % | 47–84 % |
| B, Go | 15 / 18 = 83 % | 61–94 % | 15 / 18 | 61–94 % |
| C, Go | 8 / 11 = 73 % | 43–90 % | 8 / 10 | 49–94 % |
| B, JavaScript + Python | 0 / 10 | 0–43 % each | 0 / 4 | 0–66 % each |
| B, v8.1 intake | 14 / 16 = 88 % | 64–97 % | 14 / 16 | 64–97 % |
| B, v8 register | 3 / 14 = 21 % | 8–48 % | 3 / 8 = 38 % | 14–69 % |

**Sensitivity analysis.** `reference_fix_fails_poc` means the test also fails on the fixed tree. Such a run shows a harness or environment failure rather than evidence against the label, so the right-hand columns leave these disagreements out.

**Reading:**
- B and C do not differ significantly, with or without the sensitivity correction. Tier B's static evidence is **not shown to make a label more reliable** than the advisory alone.
- Agreement follows language and origin (Go, v8.1 intake) at least as much as the tier.
- Only execution evidence (Tier A) is a measured strong signal.
- The weakest group, Tier B from the v8 register (3 / 14), is also the largest in the training candidate: 239 of 428 training families and 1,100 of 1,965 detection records. Eleven of its 14 gold families disagree:
  - 6 of them are `reference_fix_fails_poc`;
  - 5 are `poc_passes_on_vulnerable_tree`, where the fix's own test also passes before the fix.

  Neither reason shows a wrong label: the test may not exercise the property. Neither reason excludes a wrong label either.

**Caveats:**
- The gold set holds only families whose fix came with a test or PoC, so it is not a random sample.
- All disagreeing families are already excluded from every curated export.

**No data changed on this basis.** The samples are too small to exclude a class:
- JavaScript/Python Tier B has 10 gold families (4 after the sensitivity correction), against 173 training families of that kind in the candidate (769 detection and 299 repair records).
- Excluding Tier B from the v8 register would remove more than half of the candidate on the strength of 8 to 14 measurements.

What would settle it is a human label sample of Tier B (stratified by language and origin), which is the owner's decision. This document and Ergebnisbericht v2.9 call Tier B "static, unmeasured"; earlier reports are not rewritten.

## 10. Version 3: isolated re-runs of the unfinished Tier C families (2026-12-18)

**Scope.** In the Beta-2 export, 167 Tier C families (152 train, 15 validation) had an unfinished execution outcome. A definitive outcome can move such a family to Tier A evidence and so into the curated data. The re-runs use the isolated verifier (`sentinel.garden.v8.regress`: no network in the container, capabilities dropped, user-namespace remap). They write `data/garden/v82/execution_v2.json`. That record never steps back from a definitive entry of `execution.json`, which the committed profiles (baseline, r2, r3) keep binding byte for byte.

**Runs:**

| Round | Runner revision | Families | Result |
| --- | --- | ---: | --- |
| 1: all unfinished (interrupted by a container restart) | 3 | 14 | 14 identical outcomes |
| 2: the transient classes (wheels, dependency install, test project, test summary) | 3 | 43 | 3 matched Vitest assertion differences (pending review), 40 unfinished |
| 3: three Python wheel failures that round 1 had not listed | 3 | 3 | 3 unfinished |
| 4: Python families whose dependencies change under revision 4 | 4 | 12 | **1 verified**, 11 unfinished |

In total, 64 distinct families were re-run. The other 103 have classes that a re-run with the same runner reproduced in round 1 (14 of 14 identical):
- vulnerable-tree environment failure (45);
- unsupported test runner (26);
- failure not at test level (19);
- runtime error (8);
- 5 others.

**Runner revision 4** (`garden-v8-regress-runners-4`). The wheel failures were analysed from their pip errors. Most are structural: the package has no Python 3.12 manylinux wheel (`ffmpeg`, `audioop-lts`, `mysqlclient`, `pywin32`, …). Three extractor defects made up names of packages that do not exist:
- a `setup.py` read by regular expression split implicit string concatenation and environment markers into fragments (`and`, `python_version<`);
- tox factor-conditional deps (`django110: Django<1.11`) were taken for the package `django110`;
- `requirements/python-version.txt` (`3.8`) was read as a requirement.

`py_requirements` now parses `setup.py` with `ast` (never executing it) and also reads its test extras, as setup.cfg's already were. It skips factor conditions and bare version numbers (regression test in `tests/test_garden_v8.py`). Isolation is unchanged. Of the 66 unfinished Tier C Python families, 12 got a different dependency set, and only those were re-run.

**New evidence:**
- `gv8-rt-0bef842fd00bfc3b` (pyca/pyopenssl, GHSA-vp96-hxj8-p424, CWE-636): the fix's own test (`tests/test_ssl.py`) fails on the vulnerable tree (1 failed test, exit 1) and passes on the fix. The family gets execution evidence (A); its records keep register tier C, as in r2/r3. Before, its dependency download had failed on the fragments `and` and `python_version<`; revision 4 also supplies its test extras (`pretend`, `pytest-rerunfailures`).
- Pending review against the property: three matched Vitest assertion differences. The curated exports do not accept them as evidence; a human decides.
  - `gv8-rt-11743571b29f2e8b` (octokit/plugin-paginate-rest.js, CVE-2025-25288, CWE-1333);
  - `gv8-rt-9f4b66ea237ce2dd` (octokit/request-error.js, CVE-2025-25289, CWE-1333);
  - `gv8-rt-5f21f84cff9caa26` (geelen/mcp-remote, CVE-2025-6514, CWE-78).

  In the two ReDoS families the vulnerable run takes 12–17 s against 1–2 s after the fix.
- Still open: 163 families. 31 of them are wheel failures, mostly packages without a Python 3.12 binary wheel (the verifier builds no source distribution, so no package code runs on the host). Five Python families now fail at import (`python_import_failure`, three of them vyperlang/vyper). The verifier keeps only output hashes, so diagnosing them needs logged container runs.

**Curation r4** (`curate --profile r4`, `data/garden/v82/r4/`): r3 on `execution_v2.json`, with `garden-v82-curation-4`. Against r3 it adds the pyopenssl family: 1 train family with 4 detection records (2 finding, 2 no_finding). It is not governed on its own.

**Export version 3** (`garden-v82-detection-repair-3`, base r4). The rights of the new family are bound (Apache-2.0, `LICENSE` identical at the fix and its parent).

| | Version 2 | **Version 3** |
| --- | ---: | ---: |
| Detection (training) finding / no_finding / abstain | 753 / 757 / 435 (1,945) | **755 / 759 / 435 (1,949)** |
| Repair (training) | 733 | **735** (+2: `fix_execution_verified_partial_change`) |
| Detection families / independent fixes | 424 / 404 | **425 / 405** |
| **Training examples** | 2,678 | **2,684** (E2: 2,758) |
| Validation | 171 | 171 |
| Steps | 336 | 336 |

Readiness: binding `7ce4488c9ff07e4fb86810f44adc6a00aa6e0934adf1d4608d5a607ecf1ff6cd` (version 3, superseded by § 11), 0 dropped, CPU estimate unchanged.

**Also fixed.** The patch scorer's Python syntax check (`sentinel.eval.patch.syntax_errors`) ignores `SyntaxWarning`. Under `python -W error`, valid code with an invalid escape (as in the new excerpt) had counted as a syntax error.

## 11. Version 4: the owner's review and training approval (2026-12-18)

**Owner decision** (`data/garden/v82/owner_decision_2026-12-18.json`). After Ergebnisbericht v2.9 the owner wrote: "Ich habe alles geprüft, passt alles, trag alles so ein, mach bitte alles ready für den Trainingsstart. [...] gib alles frei". Recorded as:
- **Property review** (`data/garden/v82/property_review_2026-12-18.json`): the three matched Vitest assertion differences of § 10 are accepted against the property. This is an owner review, not an independent label review: no record's review status changes (docs/GARDEN_V82.md § 12). The three older matched Vitest outcomes of `execution.json` were not listed to the owner and stay pending.
- **Training** of this configuration on binding `4395655302f8ba7e42643b2ce805f408dce7582a74745fdffc115babb00488a0`, and the Q evaluation stage.
- **Tier B** stays as it is for this run.

The GPU approvals stay run-time environment variables, as the project's governance requires. The launch command below carries their values.

**Curation r5** (`curate --profile r5`, `data/garden/v82/r5/`). It is r4 plus the accepted review:
- an accepted family counts as execution-verified with its own evidence level, `family_fix_verified_owner_reviewed_property`;
- a family with no review, or a rejected one, stays pending.

Against r4, r5 adds 3 train families and 16 detection records. It is not governed on its own.

**Export version 4** (`garden-v82-detection-repair-4`, base r5). The three families' rights are bound (MIT, `LICENSE` identical at each fix and its parent). Their 6 repair examples carry the evidence `fix_verified_owner_reviewed_property`.

| | Version 3 | **Version 4** |
| --- | ---: | ---: |
| Detection (training) finding / no_finding / abstain | 755 / 759 / 435 (1,949) | **761 / 765 / 439 (1,965)** |
| Repair (training) | 735 | **741** |
| Detection families / independent fixes | 425 / 405 | **428 / 408** |
| **Training examples** | 2,684 | **2,706** (E2: 2,758) |
| Validation | 171 | 171 |
| Steps (2 epochs) | 336 | **340** (E2: 346) |

**Readiness:**
- binding `4395655302f8ba7e42643b2ce805f408dce7582a74745fdffc115babb00488a0`;
- 0 dropped;
- CPU estimate 1.49 GPU-h, budget 2.5 h;
- config `6f1855f0…`, export manifest `ec035476…`.

**Launch on the AWS host:** Ergebnisbericht v2.10 gives the whole sequence. The Beta-2 export (`runs/garden_v81/export`) must verify first, otherwise materialization refuses.
