# Garden v8 — final quality assurance, semantic refinement and training optimization

Status: **refined, CPU-verified, not trained.** No GPU training, GPU evaluation or paid teacher inference ran
in this pass. Every number below is measured on CPU from the committed metadata and the local export, or is
labelled as an estimate. Model performance is not claimed anywhere; the last section separates what was
observed from what is only expected.

The review in section 3 is an **AI-assisted review**, not an independent human review.

## 1. Baseline (immutable reference)

The v8.0 export (commit `ff9792f`) is kept as the comparison reference:

- `data/garden/v8/reference_v8_0/`: its export manifest, statistics, audit, training plan and frozen
  evaluation families (identifiers and hashes only)
- `runs/garden_v8/export_v8_0/` and `runs/garden_v8/families_v8_0/` (local, code-bearing)

Reference values: 733 training families; 3,625 detection + 3,625 semantic training records (7,250 examples);
detection tiers A/B/C 466/1,305/1,854; 591 length-balanced ranking pairs; 903 optimizer steps; Qwen3.5-9B
with NF4 QLoRA. E2 Step 200 stays the historical reference.

## 2. Executable verification

The remaining cases ran in the same isolation as before:
- user-namespace remapping, no network, all capabilities dropped
- no-new-privileges, seccomp, resource limits
- images pinned by digest with `--pull never`

Changes:

- **Disk hygiene.** A repository's git cache is deleted once its last pending family is processed. Each
  dependency cache is cleared above 12 GB, and the guard stops all runs below 8 GB free. The previous pass
  stopped at the disk guard; this one did not.
- **Robust cleanup.** A slow `docker image rm` (I/O contention) aborted the whole PatchEval run. Image removal
  is now best effort with a longer retry.
- **npm runners.** Jest wrappers (`kcd-scripts`, `tsdx`, `react-scripts test`) and `esmocha` are recognized.
  The rest of the unsupported tail (grunt/QUnit, karma, make, bun) needs a browser or toolchains that cannot
  run in this isolation.
- **PyPI dependencies.** 55 of 248 cases failed on test imports such as hypothesis, trio, six, django, mock
  and responses. These were missing because test dependencies were only partly collected. Collection now
  also reads:
  - Poetry groups, PEP 735 dependency groups, PDM, uv and Hatch test environments
  - `tox.ini`, `Pipfile` and `*-requirements.txt`

  Those 55 cases were re-queued. Wheels remain binary-only, so no package code runs on the host.

| Source | processed (v8.0 → now) | executable verified (v8.0 → now) | remaining |
| --- | ---: | ---: | --- |
| Go (upstream regression tests) | 176 → 223 of 223 | 40 → 53 | none |
| npm (upstream regression tests) | 293 → 352 of 352 | 30 → 33 | none; 37 unsupported runners (browser/grunt/karma/make/bun), 24 dependency installs |
| PyPI (upstream regression tests) | 174 → 152 of 248 | 7 → 7 | 96 running (74 never run + 55 re-queued import failures, minus those done); 20 binary-wheel gaps |
| PatchEval (PoC) | 105 → 127 of 142 | 86 → 105 | 15 running |

Promotions follow the existing rules only:
- a PoC or regression test that fails on the vulnerable tree and passes after the original fix gives Tier A
- a contradicting result rejects the family, it is never downgraded

Built families by tier: A 155 → 171, B 305 → 292, C 436 → 425. Approved Tier A: 103 → 119; rights-pending Tier A: 44 → 43. Rejections 69 → 77: not_acquired 24, decisive_change_outside_visible_input 21, no_cwe_label 19, contradictory_executable_evidence 10, target_exceeds_150_lines 3.

## 3. Semantic audit

### Deterministic checks (whole export, every record)

`sentinel/garden/v8/quality.py` checks every record from its model-visible input and target. The classes
marked *guaranteed* must be zero, or `assemble build` fails.

| Defect class | v8.0 | refined |
| --- | ---: | ---: |
| Identical visible input, different decisions (guaranteed) | 7 | 0 |
| no_finding evidence cites a line that the vulnerable version also has (guaranteed) | 1,038 | 0 |
| Cited line outside the visible code (detection and semantic) (guaranteed) | 6,829 | 0 |
| Finding span starts or ends on a blank line (guaranteed) | 219 | 0 |
| Semantic claim "call nested under its own condition" (guaranteed) | 2,331 | 0 |
| Withheld-definition marker in the input (guaranteed) | 241 | 0 |
| Semantic decision/CWE differs from detection (guaranteed) | 0 | 0 |
| Abstention names a callee the code does not call (guaranteed) | 0 | 0 |
| Evidence names an identifier missing from the input (guaranteed) | 0 | 0 |
| Condition A pair although the decisive change is outside the function (guaranteed) | 232 | 0 |

Root causes and fixes:

- **Contradictory evidence for safe code.** 73 % of the cited checks in v8.0 corrected evidence were lines
  that also occur verbatim in the vulnerable function, which is labelled `finding`. The sentence picked the
  first guard in the function, not one the fix added. Now only a check on a fix-added line is cited, and a
  line the fix merely moved does not count. Otherwise the sentence localizes the changed lines.
- **Unsupported causal claims.** Vulnerable evidence named any parameter flow ("`x` reaches `f`…") even
  when the callee was not a sink of the weakness's class. Now a flow is named only for a CWE-consistent sink
  on a localized line, and without identifier names. The fact extractor tracks parameters only, so it cannot
  tell which argument the attacker controls; the review found three such misattributions.
- **Abstention items.**
  - Their semantic targets cited file line numbers instead of excerpt lines (6,483 out-of-range claims).
  - The `<definition not provided>` placeholder occurred only in abstention inputs, so a single feature
    decided the label (AUC 0.80 in condition B). The placeholder is removed. The abstention label itself is
    sound: the caller's visible input is byte-identical in both trees while the outcome differs.
- **Self-nested condition claims.** "The call at line 7 is nested under the condition at line 7" was
  generated for calls inside the condition. These claims are dropped. Normalization calls (`trim`, `int`,
  `filter`, …) are no longer reported as safeguards.
- **Spans.** Spans no longer start or end on a blank line. A pure insertion is localized at its neighbouring
  lines.
- **Inferability.** When a fix also changes a definition outside the function that the function references
  (a callee or module constant), the isolated function cannot show the difference:
  - Condition A is dropped for that pair.
  - Condition B is kept only if each side's context shows the definition. Otherwise the family is rejected
    (`decisive_change_outside_visible_input`).
- **Leakage through comments.** Comment blanking missed the interior lines of block comments and docstrings.
  The review found one corrected input saying it was changed "to fix XSS related issues". Blanking now
  covers block-comment interiors and function or class docstrings; a Python string expression is not a
  docstring and stays.
- **Generic evidence.** 31 % of non-abstention evidence ended with "…against the weakness" because the CWE
  name catalog held only PatchEval's CWEs. Names now come from the MITRE CWE list as well
  (`data/garden/v8/cwe_names.json`, identifiers and names only, with the MITRE terms).
- **Quarantine.** Identical visible inputs with different decisions (across families) are removed with their
  semantic twins: 14 records in the approved pool (4 pair partners kept unpaired).

### Stratified review (AI-assisted, not independent human review)

`sentinel/garden/v8/review.py` drew 10 training families per tier × language stratum (120 families) in hash
order. An AI assistant then judged nine checks per family from compact renderings: inferability, CWE
plausibility, context, whether the corrected code satisfies the property, evidence support, localization,
abstention, causal claims and contradictions. The ledger `data/garden/v8/qa/review.jsonl` holds identifiers,
check outcomes and code-free notes; every row is marked as AI-assisted.

| Verdict | families |
| --- | ---: |
| ok | 65 |
| repaired | 48 |
| uncertain | 7 |
| quarantined | 0 |

Failed checks: cwe_plausible 4, no_unsupported_causal_claim 3, no_contradiction 1. Checks left open (uncertain): cwe_plausible 9, inferable 7, localization_plausible 4, evidence_supported 1.

By tier: A: ok 26, repaired 11, uncertain 3; B: ok 17, repaired 22, uncertain 1; C: ok 22, repaired 15, uncertain 3.

Systematic findings from the review were fixed across the whole corpus, not per family:
- CWE names
- named flows
- comment interiors
- moved-line citations

What the review did not change:
- Families judged "uncertain" stay in the corpus. Their mechanism is subtle (protocol or option semantics),
  but the label comes from a verified fix and no systematic rule identifies them.
- The CWE labels judged implausible stay as published. They are the advisories' own labels, and
  re-labelling without a second source would be guesswork; this is listed as a limitation.

## 4. Quality distribution

| Stratum | share of example weights (primary) |
| --- | ---: |
| detection:A | 0.163 |
| detection:B | 0.281 |
| detection:C | 0.222 |
| semantic:A | 0.082 |
| semantic:B | 0.141 |
| semantic:C | 0.111 |

Decisions: abstain 0.144, finding 0.261, no_finding 0.262 (semantic examples carry no decision, 0.333). Languages: go 0.328, javascript 0.225, python 0.308, typescript 0.139. Largest single-family share: 0.0029. Ranking weight by tier (sum of pair weights): A 38.0, B 73.5, C 77.2.

These are shares of per-example weights, not of gradients. Gradient contributions were measured on a stand-in
(`sentinel/train/v8_gradients.py`). The setup:
- a tiny Qwen3.5-architecture model (4 layers, hidden 64) with a compact vocabulary
- real v8 optimizer steps (pair micro-batches, the trainer's division by the step's examples), examples up to
  1,024 tokens
- the production loss, decomposed into decision token, other detection tokens, semantic tokens and ranking

The decomposition reproduces `pair_objective_loss` to 2e-6.

| Part | share of squared gradient norm at initialization | after warm-up | cosine with the decision gradient (after warm-up) |
| --- | ---: | ---: | ---: |
| detection:decision | 0.6381 | 0.4529 | — |
| detection:other | 0.3389 | 0.5011 | 0.008 |
| semantic:tokens | 0.0226 | 0.0460 | 0.036 |
| ranking | 0.0004 | 0.0000 | 0.004 |

Export manifest 35c10bc7d3b5…, 3164 examples up to 1024 tokens; 4 measured steps, 20 warm-up steps.

Reading:
- The semantic auxiliary task does not dilute the decision term at the gradient level. It takes 2–5 % of the
  squared gradient norm, is nearly orthogonal to the decision gradient (cosine 0.04) and aligns with the
  other detection tokens (0.68).
- The ranking term is almost inert on the stand-in. This is expected: a tiny random model represents a
  vulnerable function and its fix almost identically, so the margin gradients cancel. It does not show how a
  9B model behaves.

Weighting decisions:
- **Semantic weight:** left at 0.5 × tier, because no dilution was measured.
- **Ranking weight:** left at 1.0. A stand-in cannot justify tuning it.
- **Ranking per tier:** each pair's ranking term now carries its tier weight, a coherence fix, not a tuning.

## 5. Shortcuts

`quality.shortcuts` measures single-feature AUCs on the model-visible inputs:
- finding vs no_finding, overall and per condition
- abstain vs the rest
- within-pair ordering

The features are:
- code lines and prompt characters
- blank lines, line length and tab indentation
- comment lines
- security vocabulary in code and context
- context presence, characters and block counts per role
- path depth and test-like paths

|AUC − 0.5| > 0.10 is flagged.

Flagged in v8.0: `abstain_vs_rest:B_context:blocks_withheld=0.8055`; `abstain_vs_rest:all:blocks_withheld=0.6517`; `within_pair_vulnerable_greater:prompt_chars=0.297`. Flagged in the refined export: none. Cross-pair length AUCs: code lines 0.542 → 0.543, prompt characters 0.523 → 0.522; lexical leave-one-family-out baseline 0.549 → 0.553; advisory identifiers in inputs 0 → 0.

The v8.0 pair balancing equalized code lines only. Within the kept pairs, the vulnerable prompt was still
shorter in characters in 70 % of pairs, so the ranking loss could reward "longer is safe". Pairs are now
balanced jointly on characters and lines. Fixes lengthen the code in 86 % of pairs, so fewer pairs remain
length-neutral: 329 training (v8.0: 591) and 34 validation ranking pairs. The others stay as unpaired training examples.

## 6. Context

Selection stays label-blind and identical for both trees and every variant. Fix knowledge is used only to
measure coverage: the definitions a fix changed outside the function that the function references.

| Profile | decisive outside definitions visible in B | mean B prompt tokens |
| --- | ---: | ---: |
| ESS-1 procedure | 122 of 143 (85.3%) | 1756 |
| v8 options | 124 of 143 (86.7%) | 1780 |

Measured on all 143 families with decisive outside definitions plus 60 hash-sampled others, both sides each. Missing context (items without a condition-B record): 2.4%.

v8 options:
- referenced module constants up to 40 lines (ESS-1: 15)
- the import block dropped first instead of last when the prompt must fit 3,584 tokens

The gain is small and costs 1.4 % more tokens. The remaining misses are unresolved method calls and
non-definition references, which this extractor cannot resolve.

## 7. Objective audit

Checked in `sentinel/train/trainer.py`, `sentinel/train/garden_v8.py` and the encoding and batching code, with
CPU tests on the tiny model (`tests/test_garden_v8_objective.py`):

| Item | Finding | Action |
| --- | --- | --- |
| Per-example normalization, decision-token indexing | Correct: the token at input position i is predicted at logit i − 1; weight 10 inside the normalization | none |
| Mixed single and pair micro-batches | The accumulated gradient equals the per-example, unpadded reference (padding and masks included) | test |
| Ranking vs tier weights | Unweighted: an advisory-only Tier C pair ranked as strongly as an executable Tier A pair | ranking × mean pair weight |
| Ranking vs abstain and the evaluation score | `s = logit(finding) − logit(no_finding)` equals the evaluation's `finding_score`; the abstain logit gets zero gradient; abstention is trained by the decision token's cross-entropy | test, documented |
| Pairwise vs cross-pair | Ranking optimizes within-pair order; the primary endpoint is cross-pair AUC. Pairs are length-neutral, so within-pair order cannot be met by length | documented |
| Semantic dilution | Not observed at the gradient level (section 4) | none |
| LR schedule, clipping | Cosine with warm-up over the exact matched steps; clipping once per optimizer step after accumulation | none |
| Checkpoint/resume | An interrupted v8 run resumes from its last checkpoint to the same adapter as an uninterrupted run | test |
| Control arm | Same per-example normalization, decision weight 10, uniform weights, no ranking, same steps | none |

## 8. Efficiency

| Item | v8.0 | refined |
| --- | --- | --- |
| Validation and checkpoint cadence | every 10 steps (90 evaluations, 40 kept checkpoints) | every 50 steps (16 evaluations, 20 kept; final step always saved) |
| Estimated validation overhead (forward-only 308 examples ≈ 4.46 training steps each) | ≈ 44% of training | ≈ 8.5% |
| Checkpoint storage (≈ 0.5 GB each) | up to ≈ 20 GB | ≈ 10 GB |
| Padding in pair micro-batches | not measured | 0.22% of tokens |
| Optimizer steps (both arms) | 903 | 842 |
| Estimated training time and cost, primary / control | 3.77 h / 3.6 h | 3.52 h (6.56 USD) / 3.42 h (6.37 USD) |

Runtime figures are estimates. They scale the Q1 basis (45 s per step of 16 examples at 4,096 tokens) by the
mean tokens per example. No GPU speed-up is claimed.

Settings kept as they were:
- gradient checkpointing stays on (the Q1 memory basis)
- examples are encoded once per arm
- execution is deterministic: hash-ordered batches, seeded schedule, resume to the same adapter (tested)

## 9. Evaluation workflow

Fixed before training (`sentinel/eval/garden_v8_eval.PREREGISTRATION`):

- **Checkpoints:** the final step of each v8 arm is the primary endpoint and Step 200 is secondary. No
  checkpoint is selected by validation loss or any result.
- **Primary comparison:** v8 primary minus v8 control on the frozen v8 validation families, condition B,
  cross-pair AUC and recall at FPR 0.10 (teacher-forced scores, threshold-free). Paired family-cluster
  bootstrap 95 % intervals.

Three sets, reported separately:

| Set | Status | Runner |
| --- | --- | --- |
| Governed Garden v6 cohorts (validation for calibration, development), patch and coding regression | reused development data, exploratory | `sentinel.eval.q eval --stage v8` / `v8-step200`: E2 Step 200, Q1 Step 200/346 and both v8 arms, one runtime |
| Frozen v8 validation families (68 families, 142 A and 166 B items) | never trained on; seen only as validation loss; same construction pipeline | `sentinel.eval.garden_v8_eval run --cases v8_validation` |
| ESS corpus (PatchEval pilot, excluded from v8 training) | separate, conditions A and B | `sentinel.eval.garden_v8_eval run --cases ess` |

Metrics:
- teacher-forced: cross-pair AUC, matched-pair AUC, recall at matched FPR, strict pair ordering
- generated: precision, FPR, strict recall, CWE accuracy, localization, abstention recall, unsupported
  evidence identifiers
- regression: patch generation and coding

The protected holdout is never read. The validation family set changed by one family against v8.0: a Tier C
Garden family was replaced by the newly verified Tier A PatchEval family of the same advisory, in the same
bucket. No training had run, so re-freezing was legitimate.

## 10. Matched control

From `data/garden/v8/qa/control_report.json`:

| | primary | control |
| --- | ---: | ---: |
| Optimizer steps | 842 | 842 |
| Training examples | 6,756 | 6,736 |
| Detection / semantic examples | 3,378 / 3,378 | 6,736 / 0 |
| Unique training families | 721 | 721 |
| Detection repeats | none | 1 full + 3,358 |
| Supervised tokens (detection / semantic) | 162,254 / 966,214 | 193,805 / 0 |
| Total tokens | 9,265,340 | 8,972,764 |
| Weighting | tier A 1.0, B 0.75, C 0.4; semantic 0.5 × tier | uniform |
| Ranking | 329 pairs, tier-weighted | none |
| Estimated hours | 3.52 | 3.42 |

**Isolated:** the bundled v8 intervention, holding fixed:
- families, inputs, decisions and runtime
- optimizer steps and learning-rate schedule

The intervention consists of:
- grounded targets
- the semantic auxiliary task
- tier weighting
- tier-weighted ranking

**Not isolated:**
- which component causes a difference
- exposure: the control repeats detection examples to fill the steps, while the primary sees semantic
  examples
- supervised tokens: per-example normalization equalizes examples, not tokens
- any comparison with E2/Q1, which used different data, steps and foundation history

## 11. Implementation review

Defects found and fixed in this pass, in addition to sections 2–9:

- `audit.missing_context_rate` became negative once condition A can be absent. It now measures items without
  a B record.
- The shortcut and review block counters missed the first context block, which follows `Context: ` on the
  same line.
- `plan` called weight shares "expected token loss share". They are renamed to `example_weight_share`, with a
  note that they are not gradients.
- The factory rebuild failed when a verification outcome was re-queued during a build. The cached families
  made the rerun cheap.
- Garden v8 configurations had to equal Q1's `training` section, which blocked the cadence change. Only the
  three observation keys may differ now.

Determinism: two consecutive `assemble build` runs produced byte-identical manifests and export files, and
`assemble build --check` reproduced the committed manifest. Tests: 1,878 passed and 18 skipped in the full local suite. Three tests failed. Two are Docker-sandbox tests that run only where Docker is available locally and fail here on the container's parser binding. The third, the v7 historical review package hash, fails identically on the v8.0 baseline commit; none of the three is affected by this pass. The tiny-model objective tests (`tests/test_garden_v8_objective.py`, 4 tests) pass and run in the CPU inference CI job.

## 12. Before and after

### Observed (measured on CPU)

| Quantity | v8.0 | refined |
| --- | ---: | ---: |
| Families built (A/B/C) | 896 (155/305/436) | 888 (171/292/425) |
| Approved families (A/B/C) | 801 (103/282/416) | 789 (119/269/401) |
| Training / validation families | 733 / 68 | 721 / 68 |
| Rights pending (kept out) | 73 | 71 |
| Training detection + semantic records | 3,625 + 3,625 | 3,378 + 3,378 |
| Detection tiers A/B/C | 466/1305/1854 | 504/1158/1716 |
| Decisions finding/no_finding/abstain | 1445/1445/735 | 1330/1331/717 |
| Ranking pairs (length-neutral) | 591 (lines only) | 329 (characters and lines) |
| Guaranteed supervision defects | 10,897 | 0 |
| Flagged surface shortcuts | 3 | 0 |
| Comment lines blanked (fix narration) | 1,025 | 1,011 |
| Evidence replaced by the generic sentence | 153 | 14 |
| Optimizer steps | 903 | 842 |
| Supervised tokens (primary) | 1,388,838 | 1,128,468 |
| Estimated hours (primary) | 3.77 | 3.52 |
| AI-assisted family review | none | 120 families (stratified) |

### Expected, not observed

The changes remove contradictory, unsupported and leaked supervision, and a length shortcut within ranking
pairs. Better generalization is a reasonable expectation but is not measured: no model was trained or
evaluated in this pass. The pre-registered comparison in section 9 decides it.

## 13. Limitations

- The review is AI-assisted. No independent human review took place.
- CWE labels come from the advisories or PatchEval. The review judged 4 of 120 (3 %) implausible; they were
  not re-labelled.
- About 6 % of the reviewed families have subtle, possibly non-inferable mechanisms and remain.
- Tier B rests on catalogs matched by name; it is static evidence, not proof of exploitability.
- Verification did not finish within this pass (PyPI 96 of 248 cases and PatchEval 15 of 142 were still running when this export was frozen). It resumes with the same commands, and
  `factory build` then rebuilds only the families whose verification changed.
- Rights-pending families (71 families, 43 of them Tier A) stay outside the approved corpus.
- The gradient analysis uses a tiny stand-in model, and runtime figures are estimates.
- Fewer ranking pairs remain after joint length balancing; the ranking term's effect is unknown until trained.

## 14. Commands

See docs/GPU_RUNBOOK.md (Garden v8): `materialize`, `plan`, `compare`, `train` (approval),
`eval --stage v8|v8-step200`, `eval-cases` (approval) and `report`. Local QA:

```bash
python -m sentinel.garden.v8.assemble build --check
```

```bash
python -m sentinel.garden.v8.context_audit --sample 60
```

```bash
python -m sentinel.train.v8_gradients --tokenizer-dir PATH --output data/garden/v8/qa/gradient_diagnostics.json
```

```bash
python -m sentinel.garden.v8.review summary
```

## 15. Evaluation infrastructure hotfix (after training)

Garden v8 primary and control training, the Q `v8` evaluation stage and the primary v8-validation comparison
ran at the frozen commit `4c7bc163e9e5eef02d1e013d4d6ce9955228893b`. Two launcher defects blocked the historical
reference arms on the frozen v8 validation families and the ESS corpus:

1. **Wrapper argument forwarding.** The option loop of `scripts/garden_v8_aws.sh` consumes `--arm`, which selects
   the training configuration for `plan`, `compare` and `train`. The `eval-cases` branch did not pass it on to
   `sentinel.eval.garden_v8_eval run`, which requires it. `eval-cases` now forwards `--arm` (and refuses to start
   without one). Every other branch is unchanged, as the wrapper tests check.
2. **Historical E2 backend.** `sentinel.ess.ess1._backend` imported `sentinel.eval.compare` (the generated-run
   comparison report), which has neither `load_data` nor `_pinned_checkpoint`. Both live in
   `sentinel.eval.g1_compare`. The working Q pipeline imports `g1_compare as compare` in `sentinel.eval.g0.inputs`
   and calls `load_data(None, legacy=True)` and `_pinned_checkpoint(SEED=1234, base, legacy=True, step=200)`. The
   loader now uses that module and contract, with the same path guards. Both resolution paths load the identical
   E2 configuration (same SHA-256). Q1 arms keep `q.q1_checkpoint`; a v8 arm passed to this loader is refused.

   A monkey patch inside the supervising process cannot fix this, because the budgeted run starts the arm in a
   new interpreter (`garden_v8_eval run` → `_worker`); the fix is in the module itself.

**Added (read only, CPU):** `garden_v8_eval check` (`bash scripts/garden_v8_aws.sh eval-check`). For every one of
the seven registered arms it:
- resolves the checkpoint exactly as a run does (checksums, provenance, tokenizer proof), without loading
  weights
- compares the adapter and model identity with the header of every evaluation artifact already written
- reports per case set and condition whether the arm is complete

**Unchanged:** training data, exports, model weights, checkpoints, evaluation inputs and their manifests,
metrics, thresholds, calibration, preregistered criteria, the trainer, and the Q pipeline.

Compatibility with completed artifacts:
- An arm's artifact header records model, revision, adapter hash, prompt hash, decision token ids, inputs-manifest
  hash and decoding, but no git commit. Completed v8-validation artifacts therefore resume unchanged, and any
  identity difference is refused.
- Completed Q stages return "already complete" without running.
- v8 checkpoints are bound to the export, configuration and readiness, and record their training commit as
  provenance. They do not require the evaluation commit to equal the training commit.

Tests:
- `tests/test_garden_v8_eval_hotfix.py` covers:
  - wrapper forwarding for all seven arms and both case sets, the unchanged other branches, and refusal
    without an arm
  - E2 and Q1 backend initialization contracts, dispatch of all seven arms, identity checks against existing
    artifacts, and the real loader in a fresh interpreter
  - approval, budget reservation, the supervisor-to-worker command, resume without duplicates, and refusal
    of a different adapter
- Against the pre-hotfix code, 20 of these tests fail.
