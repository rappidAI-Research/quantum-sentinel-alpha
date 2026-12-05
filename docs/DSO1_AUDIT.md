# DSO1 audit: independent review of TO2, DSO1 and the research chain

Date: 2026-11-30. Reviewed state: `main` `aebb657` plus the DSO1 branch commit `d5313eb`.

What this audit did not do:
- No GPU and no training.
- It did not read any final test or holdout.
- It did not change any historical measurement or selection rule v2.

Garden v6 and every training artifact are unchanged.

The DSO1 analysis was reviewed as if a different team had written it. That includes its code (`sentinel/eval/dso1_audit.py`) and the TO1/TO2 decisions behind it.

**Evidence labels:**

| Label | Meaning |
| --- | --- |
| **[R]** | Reproduced here from raw files. |
| **[D]** | Documented (Ergebnisbericht v1.1, earlier docs) and not recomputed. |
| **[A]** | Derived arithmetic. |
| **[H]** | Hypothesis. |
| **[M]** | Missing. |

---

## 1. Executive summary

1. **The training and evaluation pipeline holds up.**
   - No implementation error was found in:
     - tokenization, label masking, chat template and train–inference prompt parity;
     - loss normalization, gradient accumulation, decision weighting, pair loss, clipping and scheduler;
     - calibration, metrics, pair grouping, selection, checkpoint and adapter integrity.
   - With the pinned tokenizer (SHA256-verified) and the repository's own code, this audit reproduced the documented token statistics **exactly**:
     - 2,559,748 train tokens, of which 233,463 supervised;
     - median and maximum length 775 / 3,064;
     - validation 197,996 / 18,692 tokens;
     - 0 dropped examples;
     - decision token 0.87 %, patch 60.0 %;
     - decision token ids 64919 / 2083 / 365.

2. **Two conclusions of the TO2/DSO1 chain were wrong.** Both errors are mine.
   - **C2 (major): the D1 gate could not see what the pair objective changes.**
     - The development AUC compares 113 × 99 = 11,187 finding/negative pairs. Only 92 of them (0.82 %) are a vulnerable function against its own fix.
     - Perfect within-pair ordering moves the AUC by at most about 0.003, so "+0.03 AUC" was unreachable through the objective's main mechanism.
     - F1's rejection ("pair line ended") and TO2's stopping conclusion ("the ceiling is data and foundation") therefore do **not** follow.
     - The pair line is **inconclusive**. E2 stays selected under rule v2; that does not change.
   - **C1 (major): DSO1's claim that F1's pair gain is "consistent with a threshold shift" is refuted** [A].
     - With an unchanged ranking, a lower threshold can add at most as many discriminated pairs as it newly flags vulnerable halves.
     - +12.5 pairs would need +13.6 points of paired recall. The documented greedy operating points differ by about 5 points.
     - F1 probably did improve within-pair decisions. The final check (`threshold_shift_check`) needs the score files.

3. **Several DSO1 numbers were wrong. Two bugs in my diagnostics tool caused some of them** [R]. Fixed, with regression tests:
   - Withheld-code detection missed JavaScript/TypeScript signatures (11.6 % of train contexts).
     - The correct figures: abstentions have withheld code in 99.6–100 % of cases (DSO1 said 85–96 %); findings in 36–44 % (DSO1 said 33–39 %).
   - Comment detection treated Go `*p = …` and JavaScript `#field` lines as comments.
   - DSO1 also read **character shares as loss shares.**
     - Patch tokens are 60.0 % of supervised tokens but only **26.6 % of the loss weight**: the loss is a per-example mean.
     - Evidence is 41 % of detection-reply tokens (DSO1 said 56 % of characters).
   - "AUC 0.93 needed" and "34 % is the most any threshold gives" hold only under the binormal assumption.

4. **Findings that survive the audit:**
   - [R] The supervision is not code-grounded:
     - 77 % of finding explanations are advisory titles;
     - 85 % name the package;
     - 9 % name a code identifier;
     - negatives and abstentions are each one template.
   - [R] The decision is the first reply token, and reasoning is disabled.
   - [R] Training negatives are patched twins only.
   - [R] 93 % of development negatives are patched twins.
   - [A] Calibration and threshold work is exhausted: E2's greedy and calibrated decisions differ in 1 of 239 cases [D].
   - [A] The development set (113 findings / 99 negatives) cannot confirm the aspirational targets. Even recall ≥ 80 % at ±5 points needs about 246 findings.
   - All of these are measured properties. **None is yet shown to cause the low recall**; that needs interventions.

5. **DSO1's plan needed rework (§ 8):**
   - X2 was underpowered: 146 cases cannot resolve +5 points.
   - M2's diff-derived rationales would have put **privileged information** in the targets (names of helpers the vulnerable code does not contain).
   - X3 used AUC as its primary metric, the metric that cannot see the pair effect.
   - Missing:
     - a data **learning curve** (more data, or better supervision?);
     - a **seed-variance** measurement (every conclusion so far rests on one seed);
     - a cheap **evidence ablation** (is the advisory-title supervision harmful, or harmless?);
     - a **confirmation set**, because development is used up as selection evidence.

6. **Recommendation:**
   - No more objective tuning.
   - First the code-free score diagnostics (X0) and the label/decidability audit (X1).
   - Then a small, approved diagnostic GPU block that separates the three remaining explanations: data quantity, supervision content, reasoning.
   - Only then supervision interventions with two seeds and arm-specific primary metrics.
   - No foundation switch without a matched comparison.

---

## 2. Scope and evidence base

| Source | Available here | Used for |
| --- | --- | --- |
| Ergebnisbericht v1.1 (19 pages) | yes | every documented model metric [D] |
| Research backup `quantum-sentinel-to2-backup.tar.gz` | **no** (checksum file only; no computer connected) | — |
| Garden v6 train / validation / development records | yes; the training loader's governance and checksum checks pass | [R] data findings |
| Pinned tokenizer and chat template of `ornith-ai/Ornith-1.5-9B@489cb97…` | yes, downloaded; 6 files match `configs/model/foundation.yaml` SHA256 | [R] tokenization and parity |
| Repository code and docs | yes | code audit |
| Final test, holdout | present on disk, **not read** | — |

**Reproducibility anchor.** `load_training_data(configs/garden/seed_v6.yaml, tasks=(detection, patch))` gives data SHA256 `51ab4c9d54ea8139311877533a9aadf8b831ce4e70337279effa16cef7a12e9a` [R].
- E2 and F1/F2 should record exactly this value in `run.json` → `data.sha256`. E3 is detection-only, so its hash differs.
- [M] Not compared yet (Appendix A).

---

## 3. Components reviewed

| Component | Result | How |
| --- | --- | --- |
| Data loading and governance (`train/data.py`) | no defect | Code read; the real loader run on Garden v6: manifest, approvals, hashes and checksums pass |
| Tokenization, masking, chat template | no defect | [R] Real tokenizer. The generation prompt ends `<think>\n\n</think>\n\n`. 0 of 2,024 detection replies lack the decision prefix; 0 drops; the evaluation prompt equals the training prompt byte for byte. |
| Decision token ids (train vs eval) | no defect | [R] Train (from the data) and eval (from the tokenizer) agree: finding 64919, no 2083, ab 365 |
| Loss normalization, accumulation, last window | no defect | Code: per-example mean, divided by the real window size. Epoch 1 ends after step 173; its last window holds 6 examples [R diagnostics]. |
| Decision weighting | no defect | Code. [R] The weight share is 2.2 % (w = 1) and 18.5 % (w = 10) of a detection example (median); the config comment says "about 16–22 %". |
| Pairwise ranking (F1) | no defect | Code: right padding keeps the decision positions; micro-batch [finding, no_finding] is checked; normalization is per example. [R] 1,468 train and 116 validation pair examples survive encoding. |
| Optimizer, scheduler | no defect; one note | AdamW, cosine with warm-up 10 of 346 steps. HF warm-up gives LR 0 at the first step [R], so one step does nothing: negligible. |
| Gradient clipping | no defect; methodological note | Binding in 21 / 44 / 39 of 51 steps (E2 / F1 / F2) [D]. With F2 it weakens "lower LR" as a clean manipulation. |
| Validation during training | no defect | Code: `model.eval()` / `train()`; teacher-forced decisions and pair ranking |
| Quantization, train–inference | no defect; note | Adapters trained on NF4-dq are evaluated on BF16 (protocol). [D] NF4 evaluation lowers AUC by 0.010–0.018 and changes 12.6–18.4 % of decisions: the precision of the evaluation materially changes decisions near the threshold. |
| Teacher-forced scorer (`decision_scores.py`) | **comment defect (fixed)** | The row comment claimed the decision equals the generation's whenever "two flags hold"; the code checks only one. The behaviour stays; the comment now says what the code does. Effect bounded by `greedy_matches_generation_conditions` in every `analysis.json` [M]. |
| Calibrated decoding (`backends.py`) | no defect | The forced prefix is used only if greedy decoding would produce it; the bias acts on the same three tokens as calibration; the budget accounts for forced tokens |
| Metrics (`metrics.py`) | no defect | Code. [R] Development pair groups: 92 complete pairs, 21 lone findings, 1 lone post-fix; no mixed groups |
| Selection rule v2 | no defect; note | Code matches the documented rule. Note: accuracy includes the 27 abstention cases (11 %). F1 200 G (+11 TP, +3 FP) ties E2 because E2 abstains correctly on 14 more cases. The rule is unchanged; conclusions such as "E2 is best" are relative to it. |
| Plateau and swing metrics | no defect | Code: groups per run, steps ≥ 180, flips from step 100 within one run |
| Checkpoints, averaging | no defect | Code. Atomic writes, checksum verification (PR #22 review rounds) |
| DSO1 diagnostics (`dso1_audit.py`) | **two defects (fixed)** and three gaps (closed) | § 4, § 6 |
| DSO1 analysis document | **errors C1–C9 (corrected in place)** | § 4, § 5 |

---

## 4. Confirmed errors, by severity

Severity scale:
- **major**: a wrong conclusion that steered or would steer a decision;
- **moderate**: a wrong or misleading number in an argument;
- **minor**: a number off without changing a conclusion.

| ID | Severity | Where | Error | Status |
| --- | --- | --- | --- | --- |
| **C2** | major | TO2 decision D1 and the stopping criterion (my design) | The AUC gate is blind to within-pair discrimination: 0.82 % of the comparisons. F1's rejection and "the ceiling is data/foundation" do not follow. | Post-hoc note in TRAINING_OPTIMIZATION_V2.md; pre-registered gates and results unchanged; pair line = inconclusive |
| **C1** | major | DSO1 § 1, § 3 M-3 | "F1's gain is consistent with a threshold shift" is refuted by the bound in § 5 | Corrected in place; `threshold_shift_check` added for the final answer |
| **C5** | moderate | DSO1 § 1, M-2 | Character shares read as loss shares: "61 % patch, 56 % evidence". In tokens [R]: 60.0 % and 41 %. In loss weight: patch 26.6 %. | Corrected in place |
| **C3** | moderate | DSO1 § 1, § 4.1 | "The target needs AUC ≈ 0.93". The target is a point; 0.93 holds only under the binormal model; any concave ROC through (0.1, 0.8) has AUC ≥ 0.85. | Corrected |
| **C4** | moderate | DSO1 § 1, § 5 | "34 % is the most any threshold can give at FPR 10 %" is a binormal estimate, not a bound | Corrected |
| **C6** | moderate (bug) | `dso1_audit.withheld_names` | Missed `name(args)`, `var x = function`, `Obj.prototype.x = function` signatures: 94 / 813 train and 9 / 117 development contexts. Shares were wrong: abstentions 85 / 96 % → 99.6 / 100 %; findings 33 / 29 / 39 % → 36 / 31 / 44 %; fix calls withheld helper 1.4 → 1.8 % (train). | Fixed; regression test fails on the old code |
| **C6b** | minor (bug) | `dso1_audit._semantic` | `*` and `#` code lines (Go dereference, generator methods, private fields) counted as comments. Reported pair aggregates did not change [R]. | Fixed with language-aware comment handling; regression tests fail on the old code |
| **C6c** | minor | `dso1_audit.evidence_profile` | Package names matched as substrings: 86 % → 85 % with whole words | Fixed |
| **C7** | minor | DSO1 § 1 | "93 of 99 (94 %) patched twins": 92 of the 93 post-fix negatives have their twin in development (93 %) | Corrected |
| **C8** | minor | DSO1 § 2.4 | "+0.03 was about one standard error for a single seed": it is one SE of a single AUC; the SE of a paired difference is smaller and unmeasured | Corrected |
| **C9** | moderate (plan) | DSO1 § 8–9 | X2 underpowered; M2 privileged information; X3's primary metric blind to the pair effect; missing learning curve, seed variance, evidence ablation and confirmation set | Plan superseded by § 8 below |
| **C10** | minor (comment) | `decision_scores.score_rows` | Comment overstated equality with generation | Comment fixed; behaviour and history unchanged |
| **C11** | moderate (bug, found by the external review of PR #23) | `dso1_audit.pair_scores` | `auc_within_pairs_only` compared every vulnerable half with every fix, i.e. mostly across functions. Pairs (1, 0) and (11, 10) gave 0.75 instead of 1.0. It came from the original DSO1 code, and this audit missed it. No reported number used it: no score file has been analysed yet. | Fixed (matched twins, ties count half); regression test fails on the old code |
| **C12** | moderate (bug, introduced by this audit, found by the external review) | `dso1_audit.threshold_shift_check` | Decided "explainable by a threshold shift" from counts only. Swapped cases with equal counts passed, although no threshold can both add and remove flags. | Fixed: the case-level `flags_nested` is reported next to the magnitude test `gain_exceeds_threshold_bound`; regression test |
| **C13** | moderate (bug in the new Phase 1 code, found by the external review) | `dso1_audit` generated-run comparison | An invalid or abstained reply on a fixed half counted as a true negative and as a discriminated pair, so cut-off thinking replies could have looked like gains in X2′ | Fixed: only an explicit `no_finding` is a true negative (as in `sentinel.eval.metrics`); an unanswered fix is its own pair outcome; regression test fails on the old code |
| **C14** | moderate (gap in the new Phase 1 code, found by the external review) | `dso1_audit runs` | Compared each run only with the first (B − A, C − A), never B − C, the comparison that separates reasoning from the sampling change | Fixed: every pair is compared (`comparisons`); the script orders A, C, B so that `nothink-sampled->think-sampled` is B − C; regression test |

No error was found in any historical measurement in the Ergebnisbericht. Every confusion matrix, rate, F1 value and gate threshold recomputes from its counts [A] (DSO1 § 2.2, re-checked).

---

## 5. Corrected calculations and conclusions

**C1/C2: what F1 shows, recomputed** [A].
- *Threshold bound.* Take one ranking at two thresholds t′ < t. The flagged sets are nested. A pair can only become "discriminated" if its vulnerable half becomes flagged. So:
  - the gain is ≤ the number of newly flagged vulnerable halves;
  - when the threshold rises, the gain is ≤ the number of newly cleared fixed halves.
- F1's plateau gain of +12.5 discriminated pairs (of 92) therefore needs ≥ 13.6 points more recall on paired findings, if it were E2's ranking at a lower threshold.
- The documented greedy recalls:
  - E2: 41.6 % (step 200), 46.9 % (step 210);
  - F1: 51.3 % (200), 50.4 % (230), 45.1 % (240).
  - Mean difference about +4.7 points overall.
- Caveats:
  - few checkpoints;
  - overall recall, not paired recall;
  - plateau decisions are teacher-forced greedy, while the table is generated;
  - the three-way argmax makes "a threshold" approximate.
- **Conclusion:** a threshold shift explains at most about a third of the gain [A]. The remainder points to a real within-pair improvement [H, strongly suggested]. `dso1_audit scores … --run E2=… --run F1=…` → `threshold_shift_check` decides it.
- *AUC sensitivity.* Within-pair comparisons are 92 / 11,187 = 0.82 %. Moving within-pair ordering from p to 1 changes the AUC by 0.0082 × (1 − p), which is ≤ 0.003 for p ≥ 0.65. A pair objective can raise the AUC by 0.03 only by changing **cross-function** ranking, which F1 did not do [D: plateau AUC 0.7339 vs 0.7347].
- **Corrected reading of TO2:**
  - F1 did not improve the ranking of which functions look vulnerable.
  - It probably improved telling a function from its fix.
  - At its rule-v2 operating point it traded abstention for detection (+11 TP, +3 FP, −14 correct abstentions).
  - None of this establishes a data or foundation ceiling.

**C3/C4: the aspirational targets** [A].
- Recall 80 % at FPR 10 % is one ROC point. Equal-variance binormal: AUC ≈ 0.93. Any concave ROC through it: AUC ≥ 0.85.
- Recall 65 % at FPR 10 % corresponds to AUC ≈ 0.88 (binormal) or ≥ 0.775 (concave).
- At E2's AUC 0.7314, binormal predicts 34 % recall at FPR 10 %. The empirical curve needs the score files (`diagnostic_recall_at_fpr`).

**C5: what the loss pays for** [R, real tokenizer].

| Share | Supervised tokens | Loss weight (per-example mean) |
| --- | --- | --- |
| Patch task | 60.0 % | 26.6 % (734 of 2,758 examples) |
| Evidence in detection replies | 41 % of reply tokens | about 41 % of a detection example's weight (tokens are weighted equally within an example) |
| Decision token, w = 1 (V6) | 0.87 % | 2.2 % of a detection example (median), 1.7 % overall |
| Decision token, w = 10 (E2, F1, F2) | — | 18.5 % of a detection example (median), 13.8 % overall |

**Statistical resolution** [A, re-checked].
- The Wilson intervals were confirmed by an independent score inversion, e.g. E2 recall 47/113 → 32.9–50.8 %.
- The Hanley-McNeil SE 0.0339 was confirmed by simulation (0.0335).
- Sample sizes for a 95 % Wilson half-width at the target values:

  | Target | Half-width | Cases needed | Development has |
  | --- | --- | --- | --- |
  | Recall 80 % | ±5 pt | 246 findings | 113 |
  | FPR 10 % | ±3 pt | 384 negatives | 99 |
  | Precision 90 % | ±4 pt | 216 positive predictions | — |
  | Strict recall 65 % | ±5 pt | 350 findings | 113 |

**Corrected data figures** [R]. They are in DSO1 § 4.2, marked "corrected (audit C6)". The conditional label distribution is new:

| Split | Withheld code in context: finding / no_finding / abstain | No withheld code: finding / no_finding / abstain |
| --- | --- | --- |
| Train | 39 / 34 / 27 % | 60 / 40 / 0 % |
| Development | 43 / 34 / 23 % | 52 / 48 / 0 % |

Abstention never occurs without withheld code; it is a necessary cue, not a sufficient one.

---

## 6. Improvements made (this audit)

Code:
- `sentinel/eval/dso1_audit.py`:
  - **Fixes:**
    - `semantic_lines`: language-aware comments, including `/* … */` blocks;
    - `withheld_names`: every signature form;
    - whole-word package matching.
  - **Additions:**
    - `scores --split validation`: case-level analysis on the calibration split, so development is reused less;
    - `auc_cross_pairs` and `within_pair_share_of_comparisons`: the AUC decomposed;
    - pair counts at the decisions (`at_decisions`);
    - `threshold_shift_check` per run pair: is B's pair gain explainable as A's ranking at another threshold?
    - `shares_any_word_with_the_code`: an upper bound next to the strict code-identifier measure.
- `sentinel/eval/decision_scores.py`: corrected comment only (C10).

Tests: `tests/test_dso1_audit.py`, from 5 to 13 tests:
- regression tests for C6 and C6b, each shown to **fail on the old code** (3 failed) and pass on the fix;
- tests for the cross-pair AUC, for `threshold_shift_check` (a nested-threshold case and a ranking-change case) and for the validation split.

Docs:
- `DSO1_ANALYSIS.md`: corrections in place, with the original wording kept;
- `TRAINING_OPTIMIZATION_V2.md`: post-hoc note on D1, gates unchanged;
- `STATUS.md`;
- this report.

Nothing else was changed:
- No training code was changed.
- No label, dataset, historical result or selection rule was touched.

---

## 7. Tests and checks actually run

| Check | Result |
| --- | --- |
| `pytest` (full suite, CPU, this container, after all edits) | 718 passed, 12 skipped (GPU / foundation-file tests) |
| `pytest tests/test_foundation_compat.py` with `SENTINEL_FOUNDATION_DIR` set to the downloaded pinned small files | 5 passed (the template, tokenizer, weight-name mapping and module list match the pinned revision) |
| `python -m sentinel.foundation` | passed (registry, eval cases, coding suite, Garden v1–v6 metadata) |
| `pytest tests/test_dso1_audit.py` without torch (CI condition, `sys.modules['torch'] = None`) | passed |
| New regression tests against the pre-audit `dso1_audit.py` | 3 failed (as intended), 5 passed |
| Pinned tokenizer files against `foundation.yaml` SHA256 | 6 / 6 match |
| Tokenization of Garden v6 with the trainer's `encode_all` | numbers in § 1 (2,559,748 / 233,463 / 775 / 3,064 / 197,996 / 18,692 / 0 drops) |
| `python -m sentinel.train.diagnostics --tokenizer-dir …` (E2 config) | same token shares; 173 steps per epoch, 346 total; 0 replies without the prefix |
| `python -m sentinel.eval.dso1_audit data` before and after the fixes | differences listed in § 4 (C6) |
| Wilson intervals by independent score inversion; AUC SE by simulation (3,000 reps) | match |

---

## 8. Revised DSO1 plan

> **Status 2026-12-01** (reported by the owner; not recomputed here).
> - X0, X0b and X-F are complete.
> - **X1 (human review) is deferred** by the owner, because the original review packages are not fully available on the GPU instance. Until it is done, label noise and decidability remain **unresolved scientific limitations**: every model result is still read against unadjudicated labels.
> - X2′ was started and interrupted after more than 20 h: generation ran without the inference cache.
> - `docs/EVAL_INFRASTRUCTURE.md` fixes this, without changing the X2′ design. It adds the cache, checkpoints, resume, per-case seeding, progress and a preflight.
> - The earlier greedy result A came from another kernel and cache configuration. It is kept as historical evidence and not combined with new runs: A is generated again together with B and C, in one environment.
> - G2 stays conditional on the X2′ evidence and on its authorization. E2 step 200 stays the reference adapter.

This plan replaces DSO1 § 8–10. Each item says what it tests and why it is needed, given what is and is not known.

**Removed or merged:**
- M6 (the abstention contract) is folded into X0: decide only after `findings_abstained` is known.
- M5(a) (training on the pending negatives) waits for X1.
- The original M2 (rationales derived from the diff) is replaced by G0/G1: it leaked privileged information.

### Phase 0: no GPU (needs only the code-free score upload)

| ID | What | Answers | Decision rule (pre-registered) |
| --- | --- | --- | --- |
| **X0** | `dso1_audit scores` on development and validation for the foundation (if scored), E0, E2, E3, F1 and F2 | Is F1's pair gain a threshold shift? How much do the two halves of a pair share their score? Ordering on pairs where the fix is not longer; findings abstained; recall at fixed FPR (diagnostic) | E2 → F1 `gain_exceeds_threshold_bound` on development **and** validation (the magnitude test; `flags_nested` is reported, but different models are never exactly nested) → the pair objective stays a candidate for later supervision arms. Correlation between the halves ≥ 0.7 → scores mostly describe the function. E2 abstains on ≥ 10 findings → the abstention design moves up. |
| **X0b** | Compare `run.json` → `data.sha256` of E2, F1 and F2 with `51ab4c9d…` | Was the run trained on exactly this data? | Any mismatch stops all comparisons until explained |
| **X1** | The existing 147-package human review, plus a **blinded** development adjudication of about 60 cases: stratified over detected and missed findings, flagged and cleared negatives, abstentions; reviewers do not see model outputs | Label noise; decidability from excerpt + context | ≥ 20 % of missed findings not decidable → report an adjudicated ceiling, and prioritise context over model work. ≥ 10 % of negatives unsafe → quantify negative noise before any training. |

### Phase 1: small diagnostic GPU block (approved 2026-11-30; about 10–13 GPU h, about USD 19–24 at USD 1.861/h; `scripts/dso1_gpu.sh`, runbook § 18)

| ID | What | Why it is needed | Pre-registered reading |
| --- | --- | --- | --- |
| **X2′** | Ornith zero-shot. Cases: 100 train pairs (seeded hash) + all 58 validation pairs (316 cases). Three runs per set: A = non-thinking greedy (protocol); B = thinking with the vendor's sampling (T 0.6, top-p 0.95, top-k 20, ≤ 4,096 tokens); C = non-thinking with the same sampling (decoding control). Prompt v2 otherwise. The size was cut from the first draft (200 pairs) because thinking replies cost about 1–2 k tokens each. | Does test-time reasoning help at all? Train records are valid zero-shot cases for an untrained foundation and spare development. `run_model` and `decision_scores` refuse an adapter on these cases. | Balanced accuracy, B − A and B − C, with paired bootstrap intervals; exact McNemar on cases and on discriminated pairs. Reasoning helps only if B beats both A and C with the interval excluding 0 on train, and validation points the same way. More than 5 % invalid B replies → inconclusive. A gain → reasoning stays in G2; otherwise G2 drops (counter-evidence: Ullah et al., IEEE S&P 2024, report unreliable reasoning and flagged patched code). |
| **X-F** | Foundation teacher-forced scores on validation and development, if not already in the backup | Baseline AUC and pair ordering (fine-tuning gain measured, not derived) | Descriptive |
| **X-L** | E2 config with `data.train_fraction: 0.5` (whole advisories by seeded hash, seed 1234; 974 detection + 363 patch examples; validation unchanged; 2 epochs, so about 173 steps) | Is quantity the binding constraint? | Plateau AUC from step 90 (the same 52 % of training as E2's step 180) vs E2's plateau. A drop ≥ 0.03 (and larger than the X-S noise floor) → quantity matters, so licensing more data is worth the effort. A drop < 0.01 → more data of this kind is unlikely to help, so supervision and format come first. |
| **X-S** | E2 config with seed 2 | Every conclusion so far rests on one seed. This is a variance measurement, not a repetition for a better result, but it re-runs a completed configuration and so **needs explicit approval**. | Its plateau AUC difference to E2 is the noise floor for every later comparison |

### Phase 2: supervision interventions (Garden v7 supervision layer: same records and labels; approval for the derived targets)

The owner now schedules G1 before G0. The comparison gates below remain in force. See the [frozen G1 protocol](DSO1_G1_PROTOCOL.md).

**DSO3 update, 2026-12-05:** after G1/P1/P2 and Garden v7 preparation, the owner prioritizes the
[G0 seed-1234 pilot](DSO3_G0_PROTOCOL.md) on the original v6 cohort. The thresholds and two-seed
adoption requirement below are unchanged.

Each arm runs against E2 and E2-seed-2, with two seeds per arm (about 4.5 h each, so about 27 GPU h ≈ USD 50 for three arms).

| Arm | Change (one variable) | Targets | Primary metric (pre-registered) | No-harm guards |
| --- | --- | --- | --- | --- |
| **G0** | Drop the advisory evidence text; the reply is decision + CWE + lines | Is the title and template supervision harmful or harmless? Cheapest test, with no new information. | Cross-pair AUC and within-pair ordering, both reported; adopt only if neither falls (≥ −0.01 / ≥ −3 points) | Strict recall not lower |
| **G1** | "Look here, then decide": a verified `region` field before `decision`. Vulnerable half: the target span. Fixed half: the lines the fix touched. Abstention: `localization.call_line`. Optionally a short verbatim quote of the region. **No identifier the input does not contain.** | Does pointing the model at the discriminating lines improve fix-aware decisions? | Within-pair ordering on development + validation (150 pairs): ≥ E2 + 8 points (about 2 SE of a difference), with the paired interval excluding 0 | Cross-pair AUC ≥ E2 − 0.01; region overlap reported |
| **G2** | Only if X2′ is positive: G1 + reason-then-decide (`analysis` before `decision`). The rationale names only visible code. | Does reasoning help once supervised? | Cross-pair AUC ≥ E2 + 0.04, with the paired bootstrap interval excluding 0 | Within-pair ordering not worse; evaluation cost recorded (3–5× generation) |

Adoption needs both seeds to pass. A single-seed pass is reported as "not established".

### Phase 3: measurement (parallel to Phase 1–2, no GPU)

- **A confirmation set.** Development is used up as selection evidence: about 60 candidates were selected on it.
  - Options (owner/legal decision, never the final test or holdout):
    1. records excluded from training only for licence reasons, used for evaluation only, if evaluation use is cleared;
    2. advisories published after the frozen cutoff.
  - Target size: ≥ 250 findings and ≥ 380 negatives (§ 5).
- **Background negatives.** Ordinary functions from the same repositories that no known fix touched, labelled "no known vulnerability". Reported as a separate FPR, which development cannot measure today.

### Stopping rules

- G0, G1 and (if run) G2 all fail, and X-L shows no data effect: stop training on Garden v6/v7. Put the effort into adjudication, context and the confirmation set.
- X1 finds ≥ 20 % undecidable: re-plan around context before any training.

---

## 9. Research strategy review

**Is the current approach suited to the aspirational targets?** Not as it stands. That follows from measurement, not from a performance limit:
- The selection set cannot confirm the targets, by sample size (§ 5), and is optimistically biased after about 60 selections.
- The FPR target is measured almost only on patched twins (93 % of negatives), the hardest kind of negative. Deployment FPR on ordinary code is unmeasured.
- Labels and decidability are not adjudicated. The ceiling of a perfect model on this benchmark is unknown.
- Every training comparison is single-seed.

**Prerequisites for approaching the targets credibly**, in order:
1. An adjudicated, sufficiently large confirmation set, with separate metrics for:
   - cross-function detection;
   - within-pair discrimination;
   - ordinary-code FPR;
   - strict recall.
2. A known noise floor: seed variance.
3. Evidence of which lever moves the curve: data quantity (X-L), supervision content (G0/G1), test-time reasoning (X2′/G2).
4. Only then capacity (foundation) and scale (data licensing).

**Architecture.** Three alternatives to "decide in the first token":
- (a) region-first or reason-first generation (G1/G2);
- (b) a classification head or linear probe on hidden states: cheap, deterministic scores, and usable to compare foundations without fine-tuning;
- (c) a harness, where static analysis proposes candidate flows and the model triages them. Recent work points this way (VulnLLM-R with CodeQL context; arXiv 2611.16565). It changes the task, so it is a product-level decision, not a training tweak.

There is no evidence yet to prefer (c) over (a). X0–X2′ are cheap and come first.

**Foundation.**
- Still no evidence of a limit: reasoning mode, other foundations and probes were never measured.
- Ornith's missing LICENSE file remains a release blocker.
- A cheap, matched comparison is possible later: linear probes, or X2′ repeated for Qwen3.5-9B (Apache-2.0, same architecture).
- Larger models (e.g. Qwen3.6-27B) need non-BF16 evaluation on one L40S or a larger instance. That is a protocol and cost decision.

**Development-set overfitting.**
- Freeze development as a *diagnostic* set.
- Case-level error analysis goes to validation where possible (`--split validation`).
- Any future model choice needs the confirmation set.

---

## 10. Adversarial review: how these conclusions could be wrong

| Conclusion | Strongest counter-argument | How it is tested |
| --- | --- | --- |
| F1 improved within-pair decisions (C1) | Teacher-forced plateau operating points may differ from the few generated ones; the three-way argmax is not a threshold | `threshold_shift_check` on the score files, on development and validation |
| The pair line is inconclusive (C2) | F1 also raised FPR at its rule-v2 point (18.2 vs 15.2 %); a within-pair gain without cross-function gain may not help users | G1 tests the direction with a cleaner design; within-pair ordering and FPR on twins are reported together |
| Threshold and calibration work is exhausted | Binormal approximation; the empirical ROC may have room at other FPRs | `diagnostic_recall_at_fpr` from the score files |
| Supervision is not code-grounded, so it limits learning | Evidence comes after the decision; it may be neutral | G0 (ablation) measures exactly this |
| Decision-first limits the model | CoT does not reliably help vulnerability detection (Ullah et al. 2024); reasoning can raise false positives on patched code | X2′ before any G2 |
| The low recall is a model weakness | Part may be label noise or undecidable cases | X1 (blinded) |
| More data would not help | Untested | X-L |
| Ornith is adequate | Untested | X2′ for a second foundation, or probes |
| The tool's evidence metrics are sound | They are heuristic definitions (title-like, code identifier) | The conclusions rely on large gaps (77 % vs 9 %); the upper bound `shares_any_word_with_the_code` is reported next to them |
| Length is not what the model uses for pairs | 86 % of development fixes are longer; only 13 development + 9 validation pairs have a fix that is not longer | Reported separately; honestly underpowered (22 pairs) |

---

## 11. Not verifiable here, and missing artifacts

- [M] Every model score, plateau value, NF4 table, average and generated metric: the backup was not accessible. The code-free package in DSO1 Appendix A, together with validation `cal-bf16`, resolves this.
- [M] `run.json` data hashes (X0b), F2 telemetry, foundation teacher-forced AUC, `greedy_matches_generation_conditions`.
- [M] Human label validation, solvability adjudication, residual noise in negatives.
- [M] Seed variance, learning curve.

---

## 12. Remaining risks and status

- The audit is by the same agent that wrote the code and DSO1. The adversarial pass reduces this risk but does not remove it. An independent reviewer (Codex) should review the branch before any merge.
- Code changes in this audit are confined to the diagnostics tool and one comment. Training and evaluation behaviour is unchanged.
- The full test suite was run after all edits: 718 passed, 12 skipped. The foundation compatibility tests also passed against the real pinned files.

**Next steps, in order:**
1. Upload the code-free score package. Include `cal-bf16` and `run.json` → `data.sha256`.
2. Run X0 and X0b.
3. Start X1.
4. Decide on the Phase 1 GPU block.
5. Implement G0/G1 targets only after Phase 1.

## Appendix A: additional commands

Data hash of each run (on the Mac, in the backup):
```bash
cd ~/Downloads/Quantum-Sentinel-Backup && grep -rho '"sha256": "51ab4c9d[0-9a-f]*"' --include=run.json . | sort | uniq -c
```

Validation scores (the calibration split) are already covered by the `*/cal-bf16/*.json` pattern of the DSO1 Appendix A package. Analyse them with:
```bash
python -m sentinel.eval.dso1_audit scores --split validation --workdir artifacts/garden/seed_v6 --run E2-200=<cal-bf16 json of E2 step 200> --run F1-200=<cal-bf16 json of F1 step 200>
```

## Appendix B: sources

- Ullah et al., "LLMs Cannot Reliably Identify and Reason About Security Vulnerabilities (Yet?)", IEEE S&P 2024, arXiv 2312.12575.
- VulnLLM-R, arXiv 2512.07533; R2Vul, arXiv 2504.04699; PrimeVul, arXiv 2403.18624; "Look Here, Then Decide", arXiv 2611.16565.
