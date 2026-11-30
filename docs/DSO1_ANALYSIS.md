# Data & Supervision Optimization v1 (DSO1): post-TO2 root-cause analysis and plan

Date: 2026-11-30. Repository state: `main` at `aebb657` (PR #22 merged).

> **Corrected by the independent audit of the same day (`docs/DSO1_AUDIT.md`).**
> - Three conclusions of this document were wrong or overstated: the F1 threshold explanation (C1), the AUC gate (C2) and the AUC/recall bounds (C3, C4). Several measured shares were also off (C5–C8).
> - Each affected statement below is corrected in place and marked "corrected (audit Cn), originally: …", so the original wording stays visible.
> - Sections 8–10 (plan, experiments, recommendation) are superseded by § 8–10 of the audit.

No GPU was used and nothing was trained. No final test or holdout was read. Garden v6, every existing evaluation result and selection rule v2 are unchanged.

## Evidence labels

Every statement in this document carries one of these labels:

| Label | Meaning |
| --- | --- |
| **[R]** | Reproduced here from raw files: Garden v6 `train.jsonl`, `validation.jsonl`, `development/records.jsonl`, and the repository code. |
| **[D]** | Documented: Ergebnisbericht v1.1 (2026-11-30), terminal screenshots and earlier docs. Not recomputed here. |
| **[A]** | Arithmetic derived from [R] or [D] numbers. The method is stated each time. |
| **[H]** | Hypothesis. The test that would confirm or refute it is named. |
| **[M]** | Missing: needed, but not available in this environment. |

**Scope of the evidence.** The research backup (`quantum-sentinel-to2-backup.tar.gz`, 146 MB, SHA256 `f213701b…650c`) could not be read here. Only its checksum file was available, and no computer was connected. So every model metric in this document is [D] or [A]: no score file, run artifact, calibration file or training log of E0, E2, E3, F1 or F2 was opened.

The data analysis is [R], because the Garden v6 working directory is present in this environment. Its contents match the training run's counts:
- 2,024 detection and 734 patch training examples;
- 146 validation records;
- 239 development records.

Appendix A lists the code-free files that would turn the open [D] model claims into [R], and the commands to package them.

---

## 1. Executive summary

1. **The bottleneck is discrimination, not the decision threshold.**
   - [A] E2's operating point lies where its measured ROC-AUC predicts. With AUC 0.7314 at step 200 (binormal), FPR 15.2 % implies a recall of 43.8 %. The model reached 41.6 %.
   - [D] The calibration bias at step 200 changed 1 of 239 decisions.
   - [A] F1 step 200 (recall 51.3 % at FPR 18.2 %) sits on the same curve. The curve predicts 48.6 %.
   - [A] At this AUC the equal-variance binormal model predicts about 34 % recall at FPR 10 %. The real curve can differ; it needs the score files. Corrected (audit C4), originally: "about 34 % recall is the most any threshold can give".
   - The aspirational target is a point on the curve (recall 80 % at FPR 10 %), not an AUC. Under the binormal model it corresponds to AUC ≈ 0.93. Any concave ROC curve through that point has AUC ≥ 0.85. Corrected (audit C3), originally: "needs an AUC of about 0.93".
   - **Threshold, calibration and averaging work is exhausted.**

2. **The two TO2 objectives did not change the ranking.**
   - [D] Plateau AUC: E2 0.7347, F1 0.7339, F2 0.7097.
   - **Self-correction:** the D1 "discriminated pairs" gate that F1 passed depends on the threshold. A checkpoint that flags more findings also discriminates more pairs, without ranking any pair better.
   - Corrected (audit C1). Originally: "[A] F1's gain is consistent with an operating-point shift. [H] F1 did not learn better pair discrimination."
     - With the same ranking, a lower threshold can add at most as many discriminated pairs as it newly flags vulnerable halves. F1's +12.5 pairs would therefore need about 13.6 points more recall on paired findings.
     - The documented greedy operating points differ by about 5 points (§ 3.2, M-3).
     - So a threshold shift explains at most part of the gain. F1 probably did improve within-pair decisions [A, to be confirmed with `dso1_audit scores` → `threshold_shift_check`].
   - Corrected (audit C2): the AUC gate could not see that effect. Only 92 of the 11,187 finding/negative comparisons in the AUC are twins (0.82 %), so even perfect within-pair ordering moves the AUC by at most about 0.002–0.003. The pair line is therefore **inconclusive, not refuted**.

3. **The model is trained to decide in one token, before any reasoning.**
   - [R] The reply starts with `{"decision": "`, and the system prompt says "no reasoning steps".
   - [R] Thinking is disabled at training and evaluation (`enable_thinking=False`).
   - [R] CWE, lines and evidence are generated after the decision, so they cannot inform it.
   - [D] The foundation is a hybrid reasoning model, but its reasoning mode was never evaluated.
   - [H] Forbidding test-time reasoning caps what the 9B model can show. This is the largest untested lever.

4. **The supervision teaches almost nothing code-grounded about why code is vulnerable or safe.** [R]
   - Patch rewrites make up 60.0 % of supervised tokens [R], but the loss is a per-example mean, so they carry 26.6 % of the loss weight (734 of 2,758 examples).
   - Evidence text makes up 41 % of the detection-reply tokens [R].
   - The decision is 0.87 % of supervised tokens [R]. As loss weight it is 2.2 % of a detection example (median); E2's weight of 10 raises that to 18.5 %.
   - Corrected (audit C5), originally: "61 % of all supervised characters … 56 % of the detection-reply characters", read as the share the loss pays for.
   - Of the 848 real finding explanations:
     - 77 % are advisory titles (12 words or fewer, no full stop; median 8 words);
     - 85 % name the package or repository (corrected (audit C6) to whole-word matching, originally 86 %);
     - 9 % name a code identifier.
   - All 755 negative explanations are one template: "Patched version of this function: the upstream fix for the CWE-N weakness is applied." All 222 abstentions are one template too.
   - [H] The model is rewarded for recalling project identity, which both halves of a pair share. It is never told which lines make the difference.

5. **The development set measures a very particular task.** [R]
   - 93 of 99 negatives are post-fix versions, and 92 of them (93 %) have their vulnerable twin in development. Corrected (audit C7), originally: "93 of 99 (94 %) are patched twins".
   - The median fix changes 4 semantic lines. In 38 % of pairs the fix changes at most 2 lines.
   - So "FPR" on development means "flags patched code", not "flags ordinary code". No metric measures the false-positive rate on ordinary code.
   - The aspirational targets (FPR ≤ 10 %, precision ≥ 90 %) therefore demand near-perfect within-pair discrimination. The literature calls this hard even for much larger models (PrimeVul).
   - This does not lower the targets. It means they must be read for what they measure.

6. **The training negatives are 100 % patched twins.** [R] No ordinary safe code, no defended sibling and no tool-test negative is in training.
   - The prepared independent human review (147 packages) has not been done [D: GARDEN_V6 § 6]. It is the gate for the 151 accepted heuristic negatives: 116 tool-test negatives and the defended siblings.
   - The 199 CodeQL tool-test findings are trained without their matched negatives.

7. **No implementation bug was found.** [R]
   - Checked: loss normalization, masking, decision weighting, accumulation, clipping, scheduler, tokenization, train-inference prompt parity, checkpoint and adapter verification.
   - Methodological weaknesses were found instead (§ 3), including two in my own TO2 design.

8. **The foundation is not shown to be the limit.**
   - [D] Zero-shot non-thinking recall is 9.7 %, and fine-tuning raised AUC to about 0.73.
   - [M] No other foundation and no reasoning mode was ever measured on our protocol.
   - Switching foundation now would change several variables at once, with no evidence to justify it.

**Recommendation (§ 10):**
1. Run the CPU diagnostics on the existing score files (Appendix A).
2. Perform the existing human review together with a small expert audit of the development labels.
3. Then, in one approved GPU block, test the two supervision changes that address the measured gaps, against E2:
   - code-grounded, diff-derived rationales;
   - a reason-then-decide output format.

Before that, a cheap zero-shot pretest (§ 9, X2) should check whether reasoning helps at all. Pause any further objective or hyperparameter tuning.

---

## 2. Reproduction and validation of earlier results

### 2.1 Reproduced from raw data [R]

`python -m sentinel.eval.dso1_audit data --workdir artifacts/garden/seed_v6` reproduces the data numbers below. The earlier supervision audit (`sentinel.train.supervision_audit`) agrees with them.

| Claim in the report | Reproduced | Result |
| --- | --- | --- |
| 2,024 detection + 734 patch train examples, 146 validation records, 239 development records | yes | identical |
| Dev composition: 113 findings, 99 negatives, 27 abstentions | yes | Negatives: 93 post-fix, 6 defended siblings |
| Complete pairs: train 734, validation 58, development 92 | yes | identical |
| 848 real train findings, evidence = advisory summary | yes | 848 of 848. Each is a different advisory (at most one finding per advisory). |
| 199 CodeQL tool-test findings without negative twins | yes | identical. 0 negatives of that kind are in training. |
| Fixed half longer: train 88 %, validation 84 %, development 86 % | yes | 88.2 %, 84.5 %, 85.9 % |
| Insertion-point targets 24–28 % | yes (as fix-only-adds pairs) | train 26.6 %, validation 24.1 %, development 23.9 % |
| No identical code with different labels | partly | Exact duplicates: 0. After whitespace and comment normalization: 1 train pair (GHSA-689x-x68p-fph3) has semantically identical halves; validation and development have 0. |
| MoreFixes share: validation 5 %, development 36 % | yes | 8 / 146 and 87 / 239 |
| No repository or advisory shared between train and development | yes | 0 repositories, 0 advisories |

### 2.2 Internal consistency of the documented model metrics [A]

These checks recompute each figure from the confusion counts in the report. All of them pass.

**Confusion arithmetic:**
- E2 200 K: TP 47, FP 15, FN 66, TN 78, 19 correct abstentions.
  - P = 47/62 = 75.8 %, R = 41.6 %, FPR = 15.2 %, F1 = 53.7 %, accuracy = 144/239 = 60.3 %.
- F1 200 G: TP 58, FP 18.
  - P 76.3 %, R 51.3 %, FPR 18.2 %, F1 61.4 %.
  - Accuracy 144/239 implies TN 81 and 0 abstained negatives.
- F2 120: P 71.7 %, R 33.6 % ⇒ TP 38, FP 15, FPR 15.2 %.

**Gates:**
- D1: AUC 0.7347 + 0.03 = 0.7647; pairs 20.11 + 4 = 24.11; accuracy 60.3 − 2 = 58.3.
- D2: AUC 0.7347 − 0.01 = 0.7247; swing 38 × 0.7 = 26.6.
- Relative changes: F1 +62.2 % pairs and +25.4 % swing; F2 −18.9 % swing.

### 2.3 Not verifiable here [M]

- Every AUC, every plateau value and the NF4 table.
- The averaging results, every per-case outcome and every training curve.
- F2's training telemetry. Some of it is also missing from the report itself.
- The teacher-forced foundation AUC: the report gives only binormal estimates.
- Whether the run's `data_sha256` equals the local working directory's. The local working directory passes the training loader's checksum checks [R], but the run's recorded hash was not compared.

### 2.4 Statistical resolution of the development set [A]

**Wilson 95 % intervals for E2 200 K:**

| Metric | Value | 95 % interval |
| --- | --- | --- |
| Recall | 41.6 % | 32.9–50.8 % |
| FPR | 15.2 % | 9.4–23.5 % |
| Precision | 75.8 % | 63.8–84.8 % |
| Accuracy | 60.3 % | 53.9–66.2 % |

For F1 200 G: recall 42.2–60.3 %, FPR 11.8–26.9 %.

**AUC:**
- The Hanley-McNeil standard error at AUC 0.73 with 113 / 99 cases is 0.034. A paired comparison on the same cases has a smaller error, but pairs are correlated.
- The +0.03 AUC gate was about one standard error of a single AUC. The standard error of a paired difference between two models on the same cases is smaller but was never measured, and plateau averaging does not reduce case-sampling noise. Corrected (audit C8), originally: "about one standard error for a single seed".

**Decision stability:**
- [D] NF4 against BF16 changes 30–44 of 239 decisions (12.6–18.4 %) while AUC moves by at most 0.018.
- [D] E2 changes 38 decisions between consecutive checkpoints only 10 steps apart.
- Many cases sit near the threshold. Operating-point differences of a few points between candidates are within noise.
- [A] The development set has been used to select among at least about 60 evaluated candidates, so the selected candidate's development numbers are optimistically biased (winner's curse).

---

## 3. Implementation and methodology issues (B3)

### 3.1 Checked, no defect found [R]

| Area | What was checked | Result |
| --- | --- | --- |
| Prompt parity | `encode_example` renders the prompt with the same `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` call as `HFBackend.generate`. It refuses a template that leaves `<think>` open. The reply plus `<\|im_end\|>` is the only supervised span. | correct (compat tests exist) |
| Masking | Prompt tokens get `IGNORE_INDEX`. Examples that do not fit are dropped, never truncated. | correct |
| Loss normalization | Default path: the HF mean token loss per micro-batch (micro-batch 1, so one example). Objective path: the per-example weighted mean, then the mean over the micro-batch. Each loss is divided by its own accumulation window, so the last window of an epoch is not underweighted. | correct; every example has equal weight whatever its length |
| Decision weighting | The weight sits at position `decision_index − 1`, the logit that predicts the decision token. The token ids are read from the data and checked for uniqueness. | correct |
| Pair objective | `softplus(−(s_v − s_f))`. It refuses anything other than a [finding, no_finding] micro-batch of one pair. Steps are counted in examples. | correct |
| Clipping, scheduler | `clip_grad_norm_` runs once per optimizer step, after accumulation. Cosine schedule with warm-up over the exact total step count (pair mode included). | correct |
| Checkpoints, adapters | Checksummed, loaded with `weights_only`. Swapped adapters are verified (`check_adapters`). Averages are written atomically. | correct |
| Selection | Rule v2 is unchanged. A calibrated candidate needs provenance. A foundation run is never eligible. | correct |

**Caveat:** I wrote most of this code, so this is not an independent review. Codex reviewed every change in PRs #21 and #22.

### 3.2 Methodological weaknesses

**M-1. Decision first, no reasoning.** [R]
- `quickeval-review-v2` demands "a single JSON object … no reasoning steps", with `decision` as the first key.
- Training supervises exactly that, and thinking is disabled.
- The whole security judgement must therefore form in one forward pass, at the first reply position. The trained CWE, lines and evidence come after the decision and can only shape it indirectly, through shared weights.
- This was a deliberate choice for the strict JSON contract during the Ornith integration (docs/FOUNDATION.md). It was never tested as a quality decision.

**M-2. What the loss pays for.** [R]
- [R, real tokenizer] Patch rewrites are 60.0 % of supervised tokens but 26.6 % of the loss weight: every example weighs the same (per-example mean).
- [R] Evidence text is 41 % of detection-reply tokens, and that text is advisory titles or templates (§ 4.2).
- [R] The decision is 0.87 % of supervised tokens. As loss weight it is 2.2 % of a detection example (median) or 1.7 % of all examples; with E2's weight of 10 it is 18.5 % and 13.8 %.
- Corrected (audit C5), originally: "61 % / 56 % of characters … what the loss pays for".
- A low validation loss mostly means "reproduces advisory titles, templates and fixes".

**M-3. A threshold-dependent pair gate and an AUC gate blind to pairs (design errors in TO2).** [A]
- "Mean discriminated pairs" counts pairs with finding = flagged and fix = not flagged, at the greedy decision.
- Moving the threshold so that more findings are flagged raises it even if no pair is ranked better.
- Corrected (audit C1/C2). Originally: "F1's operating points lie on E2's ROC curve (§ 1), so its +62 % is consistent with a threshold effect."
  - That inference was wrong. With an unchanged ranking, a lower threshold raises discriminated pairs by at most the number of newly flagged vulnerable halves: 12.5 pairs need +13.6 points of paired recall.
  - The documented greedy recalls differ by about 5 points (E2 G 41.6 / 46.9 %, F1 G 51.3 / 50.4 / 45.1 %).
  - The AUC gate was the actual flaw: within-pair comparisons are 0.82 % of the AUC.
- D1 should have used the threshold-free share of pairs with s(vulnerable) > s(fix). That number is already in every `analysis.json` (`pairs.score_margin_vulnerable_minus_fixed.share_positive`) but was not part of the gate.

**M-4. Pair ordering versus the length shortcut.**
- [D] F1 orders 48 of 58 validation pairs correctly (82.8 %).
- [R] "The longer half is the fix" orders 49 of 58 correctly (84.5 %).
- [H] The validation ordering therefore does not show semantic discrimination. Only the pairs where the fix is not longer can (9 in validation, 13 in development, so the power is small). `dso1_audit scores` reports both subsets.

**M-5. The clipping regime.**
- [D] In steps 150–200, the clip threshold was reached in 21/51 (E2), 44/51 (F1) and 39/51 (F2) steps.
- [H] With clipping active in 76 % of steps, F2's halved learning rate was not a clean halving of the effective step. F1's extra loss mostly shrank the other gradients.
- This does not by itself explain the results (no causal claim). It weakens the interpretation of F2 as "the effect of the learning rate".

**M-6. One seed, many decisions.**
- Every TO1/TO2 comparison is one seed per arm. Plateau averaging removes checkpoint noise but not the noise of seed and case sampling.
- The E2 vs E0 and F1 vs E2 conclusions are single-seed conclusions.

**M-7. Development reuse.**
- Development has been the selection set for V6, TO1, TO2 and the averages.
- It can still rank diagnostics. It is not independent evidence of quality (§ 2.4).

---

## 4. Root-cause analysis

### 4.1 B1: discrimination and decision scores

**Threshold versus discrimination.** [A, binormal approximation]

| Model | Measured AUC | Recall predicted by the ROC at FPR 5 / 10 / 15.2 / 20 % | Actual operating point |
| --- | --- | --- | --- |
| E2 step 200 (BF16) | 0.7314 | 22 / 34 / 44 / 51 % | 41.6 % at 15.2 % |
| E2 plateau | 0.7347 | 22 / 35 / 44 / 52 % | — |
| F1 plateau | 0.7339 | 22 / 35 / 44 / 52 % | step 200 G: 51.3 % at 18.2 % (curve: 49 %) |
| F2 plateau | 0.7097 | 19 / 31 / 40 / 48 % | step 120: 33.6 % at 15.2 % (curve: 40 %) |

- Decisions sit on, or slightly below, the ranking's own curve. No threshold choice can turn AUC 0.73 into the targets.
  - Recall 80 % at FPR 10 % corresponds to AUC ≈ 0.93 under the binormal model; any concave ROC through that point has AUC ≥ 0.85 (corrected, audit C3).
  - Recall 65 % at FPR 10 % needs AUC ≈ 0.88.
- Development threshold sweeps are diagnostic only. They are never used to calibrate.

**Calibration transfer.** [D]
- E2's bias, chosen on validation at max FPR 15 %, gives a development FPR of 15.2 %. The transfer works.
- At step 200 the bias (−0.125) is so small that the greedy and calibrated decisions are identical in 238 of 239 cases.
- Per source [D]:

  | Source | Recall | FPR |
  | --- | --- | --- |
  | GHSA/OSV | 38.4 % | 12.3 % |
  | MoreFixes | 47.5 % | 19.0 % |

  - Validation is 5 % MoreFixes, development 36 %. The aggregate transfer hides a source shift [H, needs scores per source].

**NF4 against BF16.** [D]
- The AUC difference is at most 0.018, but 12.6–18.4 % of decisions change.
- Quantization does not explain the low recall. It does show how close to the threshold the scores are.

**Abstention.** [D]
- Abstention recall ranges from 18.5 % (F1 200 G) to 85.2 % (F2 210 G) across the documented candidates; E2 200 K reaches 70.4 %. Over-abstention is about 8 %.
- [M] How many of E2's 66 false negatives are abstentions is not in the report. `dso1_audit scores` reports `findings_abstained` directly.
- [R] Abstention is cued by withheld code: 99.6 % of train abstentions and 100 % of development abstentions name withheld code. But 36 % (train) and 44 % (development) of real findings name withheld code too.
  - Corrected (audit C6): the original 85 / 96 % and 33 / 39 % came from a parser that missed JavaScript/TypeScript signatures.
- [H] The finding/abstain boundary is therefore genuinely ambiguous, and abstention costs recall.

**Case-level analyses** [M]:
- findings no model detects;
- pairs F1 improved or broke;
- the correlation between the two halves of a pair, which tells whether the score is a property of the function or of the vulnerability;
- ordering on pairs where the fix is not longer.

All of these need the existing score files. `sentinel.eval.dso1_audit scores` computes them (Appendix A).

### 4.2 B2: training data and supervision

**Measured properties** [R] (`dso1_audit data`):

| Property | Train | Validation | Development |
| --- | --- | --- | --- |
| Real findings | 848 | 70 | 113 |
| … evidence is title-like (≤ 12 words, no full stop) | 77 % | 83 % | 55 % |
| … evidence names the package or repository (whole word; corrected, audit C6) | 85 % | 73 % | 77 % |
| … evidence names a code identifier | 9 % | 11 % | 14 % |
| Median evidence words | 8 | 9 | 11 |
| Negative evidence | 100 % one template | 100 % template | 100 % template |
| Negative kinds | 755 post-fix | 58 post-fix | 93 post-fix + 6 defended siblings |
| Complete pairs | 734 | 58 | 92 |
| Median semantic lines changed by the fix | 4.5 | 4 | 4 |
| Fix changes ≤ 2 semantic lines | 29 % | 29 % | 38 % |
| Fix only adds lines (insertion point) | 27 % | 24 % | 24 % |
| Fixed half longer | 88 % | 84 % | 86 % |
| Fix calls a helper the context withholds (corrected, audit C6) | 1.8 % | 0 % | 3.3 % |
| Context differs between the halves | 20 % | 17 % | 17 % |
| Findings whose context withholds code (corrected, audit C6; originally 33 / 29 / 39 %) | 36 % | 31 % | 44 % |
| CWE of the finding never / < 5 times in train | — | 2 / 5 of 70 | 7 / 18 of 113 |
| Findings published after the foundation release (2026-08-18) | 1.8 % | 2.9 % | 1.8 % |

Notes on the rows:
- "Fix only adds lines" means the vulnerable half has no line that the target can point to.
- "Context differs between the halves" means the context names different helpers in the two halves.
- "Fix calls a helper the context withholds" is a regex measure.

**Findings:**
- **Advisory summaries are not code-grounded explanations.** [R]
  - A typical target is "<Project> vulnerable to <class>". It is true but explains nothing about the excerpt.
  - Because it names the project, it trains the model to recognise the project, which both halves of a pair share. [H]
  - Whether this hurts discrimination cannot be tested by correlation: every development case's own evidence is a label, not an input. Only an intervention can test it (X3-G1).
- **Negatives are explained by assertion, not by code.** [R] "The upstream fix … is applied" never says which line applies it. The model is never shown the contrast in words.
- **Pairs are well formed.** [R] The fixes are mostly visible:
  - only 2–3 % of fixes call a withheld helper;
  - 0 development pairs are semantically identical.
  - The earlier hypothesis "fixes depend on unseen code" is **refuted** at the excerpt level.
  - What remains is that a fix is small (median 4 lines) and often a single added check (24–27 %).
- **The training negatives cover only patched twins.** [R] All 755 train negatives are post-fix twins.
  - Accepted heuristic negatives wait for the human review that was never done [D]:
    - 116 tool-test negatives that match the 199 trained tool-test findings;
    - defended siblings (151 negatives in total, with the tool-test ones).
  - Consequences:
    - The tool-test findings teach "short snippet ⇒ finding" without a counterweight. Their length-shortcut AUC is 0.62 in train, against 0.55 without them [D: earlier audit].
    - The model never sees ordinary safe code.
- **Label noise in negatives is real but unquantified.** [D: GARDEN_V6 § 3] The wider later-fix check excluded 160 v5 post-fix negatives (about 10 %) that a later security fix had changed again. The residual rate after v6's checks is unknown. The human review question `hard_negative_safe` would measure it.
- **Data volume per concept is small.** [R]
  - 848 real vulnerabilities across many CWEs; the most frequent, CWE-79, has 95.
  - Development is 29 % CWE-79, train 11 %.
- **Leakage and contamination.** [R]
  - No shared repositories or advisories between train and development.
  - 98 % of findings in every split were published before the foundation's release, so the foundation may have seen the vulnerable code and the fix in pretraining. That would help both halves alike. It is not a measured effect. [H]

### 4.3 B5: evaluation quality

**What the development set measures.** [R]
- 93 % of negatives are patched twins (corrected, audit C7), and 86 % of the fixed halves are longer.
- The 21 unpaired findings and 7 unpaired negatives are too few to measure detection on ordinary code.
- The targets "FPR ≤ 10 %" and "precision ≥ 90 %" are therefore statements about telling a function from its own fix.
- Nothing in the suite measures false positives on code that was never vulnerable, the main cost in deployment. [M]

**Solvability.**
- [R] Excerpt-level checks argue that most development pairs are decidable in principle:
  - the fix is visible;
  - 98 % of finding targets touch the diff;
  - only 3 % of fixes call withheld helpers.
- [M] Whether the vulnerability itself is decidable without callers, routes, configuration or framework semantics was never adjudicated. 44 % of development findings withhold code (corrected, audit C6).
- The 147 human review packages and a small development audit (§ 9, X1) answer this.

**Label reliability.**
- [D] Labels come from fix commits, with strict extraction rules: 70–76 % of candidates are rejected rather than guessed.
- [M] No human has validated a development label.
- A development finding is "the function the fix changed". It is right for the vulnerability, but the advisory's evidence may describe something larger.

**Strict recall.**
- [D] 29–47 % of true positives also have a correct CWE and overlapping lines, for every model including the foundation.
- [R] The line target touches the diff in 98–100 % of pairs. It is a good, code-grounded target, but it is generated after the decision (M-1).

### 4.4 B4: foundation

[D] Ornith-1.5-9B on development, zero-shot, without thinking:
- recall 9.7 %, FPR 4.0 %, accuracy 42.3 %, abstention 0 %;
- binormal d′ ≈ 0.45, i.e. AUC ≈ 0.62.

Fine-tuning reached AUC 0.73.

What has **not** been measured [M]:
- reasoning mode;
- any other foundation on the same protocol;
- the teacher-forced foundation AUC;
- coding ability on our tasks (the coding-v1 regression is historical only).

The claim "the foundation is the limit" therefore has no support, and neither has its opposite.

**Governance.** [D] Ornith's model card says MIT, but its LICENSE file is absent at the pinned revision and on `main`. The model is built on Qwen3.5 (Apache-2.0). This must be resolved before any weight release, whatever the quality.

**Alternatives** (secondary sources, licenses to be checked on the original LICENSE files):

| Candidate | Why | Cost and risk |
| --- | --- | --- |
| Qwen3.5-9B (the previous pin, Apache-2.0) | Same architecture and tokenizer, clean license, a direct control for Ornith's extra training | Same size: no capacity gain |
| Qwen3.6-27B dense (Apache-2.0, April 2026, thinking + non-thinking) | About 3× the parameters, a dense coding-oriented model | BF16 (about 54 GB) does not fit one 48 GB L40S, so the BF16 protocol needs a larger instance. QLoRA training in NF4 (about 15 GB of weights) likely fits; slower. |
| Qwen3.6-35B-A3B (MoE) | Strong agentic coder, cheap inference | MoE QLoRA tooling and LoRA targets differ. License not verified. |

Published evidence points the same way as M-1:
- Reasoning-supervised small models (R2Vul, VulnLLM-R) report gains over plain classifiers.
- A self-hosted Qwen 3.5 scored 35 % on real-world web-vulnerability detection, against 63 % for the best frontier model.

A foundation switch should follow a matched zero-shot comparison (X2), not precede it.

---

## 5. Prioritized model weaknesses

1. **Pair discrimination.** [A]
   - The model often cannot tell a function from its own fix.
   - Development FPR is almost entirely "flagged patched twin". F1's gain is likely a threshold shift.
   - Severity: it decides the precision and FPR targets.
2. **Detection of the vulnerable function itself.** [D]
   - 66 of 113 findings are missed at an FPR of 15 %. At FPR 10 % the binormal model predicts about 34 % recall (corrected, audit C4).
   - [M] Which classes are missed (CWE, context, source) needs the case-level scores.
3. **No test-time reasoning.** [R] The decision is made before any analysis (M-1).
4. **Explanations.** [D] Only 16 of 47 true positives are strict: correct CWE and overlapping lines. The trained evidence does not teach code-level explanations (§ 4.2).
5. **Instability near the threshold.** [D] 12–18 % of decisions change under quantization, and about 16 % change between consecutive checkpoints.
6. **The finding/abstain boundary.** [R/H]
   - Abstention is cued by withheld code, which 36–44 % of findings also show (corrected, audit C6).
   - Abstention recall swings between 18.5 % and 85.2 % across candidates.
7. **Distribution shift to MoreFixes and CWE-79.** [R/D] MoreFixes is 36 % of development but 5 % of validation; CWE-79 is 29 % of development findings but 11 % of training findings.

---

## 6. Assessment of data quality and supervision

| Aspect | Verdict | Evidence |
| --- | --- | --- |
| Decision labels of findings | Probably good, not adjudicated | Strict extraction from fix commits [D]; no human validation [M] |
| Negative labels | Good with a known residual risk | Later-fix exclusions [D]; residual rate unknown [M] |
| Pairs | Well formed; small, visible fixes | [R] § 4.2 |
| Localization targets | Good and code-grounded | Touch the diff in 98–100 % of pairs [R]; 24–27 % insertion points |
| Evidence for findings | **Weak**: titles that name the project | [R] 77 % title-like, 85 % name the package, 9 % name code |
| Evidence for negatives and abstentions | **Uninformative**: one template each | [R] |
| CWE labels | Mostly specific, 10–12 % coarse | [D] |
| Negative coverage | **Too narrow**: patched twins only | [R] |
| Tool-test findings | Shortcut risk without their negatives | [R/D] |
| Context | Adequate for the fix; unknown for the vulnerability | [R] 2–3 % of fixes call withheld helpers; adjudication missing [M] |

**Conclusion:** a targeted Garden revision is warranted, but not for more records. It should change the **supervision layer** (§ 8, M2), validate the **labels** that exist (M1), and add the **negatives** that are already accepted and waiting for review (M5). Garden v6 stays frozen as the baseline.

---

## 7. Foundation assessment

- There is no evidence that Ornith-1.5-9B limits quality more than the supervision does.
- Its reasoning mode, the most relevant capability, was switched off in every measurement.
- Before any switch:
  1. measure Ornith with reasoning, zero-shot (X2);
  2. measure Qwen3.5-9B and, if the budget allows, Qwen3.6-27B on the same validation protocol.
- Resolve Ornith's missing LICENSE before any release in any case.

---

## 8. DSO1 development plan

> **Superseded** by `docs/DSO1_AUDIT.md` § 8, which reworks this plan:
> - M2 is redesigned (privileged information);
> - X2 is redesigned (it was underpowered);
> - X3 gets a primary metric per arm;
> - a data learning curve, the foundation AUC and a seed-variance measurement are added.
>
> The original plan is kept below as written.

Each measure gives the problem, the evidence, the cause, the solution, the affected components, the expected effect, the risks, the verification, the priority and the resources. Nothing below is implemented yet, except the diagnostics tool (M0). Each later step needs the owner's approval.

### M0: case-level score diagnostics (implemented, CPU)

| Field | Content |
| --- | --- |
| Problem | Aggregates hide whether errors come from the ranking, pairs, abstention, sources or classes; F1's gain is unexplained |
| Evidence | § 1 (2), § 3.2 (M-3, M-4) |
| Cause | Only plateau aggregates and greedy pair counts were reported |
| Solution | `python -m sentinel.eval.dso1_audit scores`: threshold-free within-pair ordering, also on pairs where the fix is not longer; correlation between the halves; recall at fixed FPR (diagnostic only); abstention losses; findings no run detects; pair transitions E2→F1→F2; recall and FPR by source, language, CWE coverage, withheld context and diff size |
| Components | `sentinel/eval/dso1_audit.py` (new), `tests/test_dso1_audit.py` |
| Expected effect | Settles § 1 (2) and weaknesses 1, 2 and 6 with [R] evidence |
| Risks | Development diagnostics tempt post-hoc tuning; the output says so, and nothing feeds back into calibration or selection |
| Verification | Unit tests on synthetic sets (5 pass); a runtime check on the real development cases with synthetic scores |
| Priority | **P0** |
| Resources | Minutes of CPU; Appendix A files from the backup |

### M1: label and solvability validation (human)

| Field | Content |
| --- | --- |
| Problem | No development or training label has been validated by a person; residual noise in negatives and solvability are unknown |
| Evidence | § 4.2, § 4.3; 147 review packages exist but were not reviewed [D] |
| Cause | The review was planned (GARDEN_V6 § 6) but not done |
| Solution | (a) Perform the existing 147-package independent review. (b) Add a development audit of about 60 cases (30 findings no model detects (from M0), 15 negatives every model flags, 15 random), using the same questions plus "decidable from excerpt + context?" Record the answers as annotations; never relabel the benchmark. |
| Components | `artifacts/garden/seed_v6/review_packages`, `sentinel/garden/human_review` (existing); a new annotation file under `data/garden/` |
| Expected effect | A measured label-noise and solvability rate (an adjudicated ceiling); unlocks 151 accepted negatives if they validate |
| Risks | Reviewer time; one reviewer is a bias (use two for the development audit if possible) |
| Verification | Agreement rate between reviewers; the share of "not decidable" among missed findings |
| Priority | **P0** |
| Resources | About 8–12 h of qualified human time; no GPU |

### M2: code-grounded rationales (Garden v7 supervision layer)

| Field | Content |
| --- | --- |
| Problem | Explanations are advisory titles and templates; nothing tells the model which lines matter |
| Evidence | § 4.2 (77 % titles, 9 % code identifiers, 100 % template negatives) |
| Cause | Garden used the advisory summary as the only available evidence text |
| Solution | Derive the rationale for both halves of every verified pair from the diff, deterministically. Finding: "Line N passes `<expression>` to `<call>`; no `<check the fix adds>` precedes it." Fixed half: "Line M applies `<check>` before `<call>`." Every quoted identifier and line number is checked mechanically against the excerpt. Keep the advisory title as a separate, optional field, not as the explanation. No LLM teacher in v1, so no teacher license or contamination question. |
| Components | `sentinel/garden/render.py`, `supervision.py`, a new `rationale.py`, manifest binding (`target_sha256`), a new dataset id `sentinel-garden-v7`, `configs/garden/seed_v7.yaml`; v6 is untouched |
| Expected effect | [H] Better within-pair ordering and strict recall; less identity recall |
| Risks | Template rationales are formulaic. Diffs that only rename or move code produce poor rationales (flag and exclude these). A derived text needs an owner decision on whether the existing approvals cover it. |
| Verification | X3-G1 against E2, threshold-free pair ordering (also on pairs where the fix is not longer), AUC, strict recall |
| Priority | **P1** |
| Resources | About 2–3 days of implementation and tests; CPU rebuild |

### M3: reason-then-decide format (prompt v3)

| Field | Content |
| --- | --- |
| Problem | The decision is the first token; reasoning is forbidden |
| Evidence | § 3.2 M-1; the literature (R2Vul, VulnLLM-R) |
| Cause | The design choice for the strict JSON contract |
| Solution | Prompt `quickeval-review-v3`: `{"analysis": "<rationale>", "decision": …, "cwe": …, "start_line": …, "end_line": …}`, trained with the M2 rationales, so the model writes the code analysis before the decision. A variant that uses the model's thinking mode is tested zero-shot first (X2). Teacher-forced decision scores read the decision position after the generated analysis (two-stage scoring). Results are never mixed with v2 runs; `compare` already refuses different prompts. |
| Components | `sentinel/eval/prompt.py` (v3 added, v2 kept), `parse.py`, `decision_scores.py` (scoring after the analysis), `train/data.py` (`DECISION_PREFIX` position), `garden/render.py` |
| Expected effect | [H] A higher AUC through test-time computation |
| Risks | Longer generations (evaluation time about 3–5×); the rationale can drift from the decision; harder to score teacher-forced |
| Verification | X2, then X3-G2 |
| Priority | **P1** (after X2) |
| Resources | About 2 days of implementation; GPU in X2 and X3 |

### M4: an honest pair metric and gates

| Field | Content |
| --- | --- |
| Problem | A threshold-dependent pair gate (M-3); single-seed gates of about one standard error |
| Solution | Use the threshold-free within-pair ordering, reported for all pairs and for pairs where the fix is not longer, as the pre-registered pair metric. Report paired DeLong or bootstrap intervals for AUC differences. Adopt only with two seeds. |
| Components | `decision_scores.py` (plateau and paired AUC), the docs |
| Priority | **P1**, together with X3 |
| Resources | About 0.5 day |

### M5: negative coverage (pending owner approval and M1)

| Field | Content |
| --- | --- |
| Problem | Training negatives are patched twins only; the 199 tool-test findings lack their negatives |
| Evidence | § 4.2 |
| Solution | (a) After M1 validates them, add the 116 accepted tool-test negatives and the defended siblings to training (a separate approval). (b) Add a separate **background-negative evaluation set**: functions of development repositories that no known security fix touched, reported as its own FPR. It never replaces the development metrics. |
| Components | Garden curation (existing kinds), a new evaluation role, `EVALUATION.md` |
| Expected effect | [H] Fewer false positives on ordinary code; removes the tool-test length cue |
| Risks | Background negatives are not guaranteed safe (unknown vulnerabilities); label them as "no known vulnerability" |
| Verification | Length-shortcut AUC in train; the background-negative FPR |
| Priority | **P2** |
| Resources | About 1–2 days; owner approvals |

### M6: the abstention contract

| Field | Content |
| --- | --- |
| Problem | Abstention and finding share the withheld-code cue; abstention recall swings between 18.5 % and 85.2 % |
| Solution | Decide after M0 (how much recall abstention costs). Options: rationale-driven abstention ("the vulnerable behaviour depends on `<callee>`, which is not shown"), or score abstention separately from the finding/no-finding ranking. |
| Priority | **P2**, conditional on M0 |

### Not proposed, with reasons

- More learning-rate, weight or rank sweeps: TO1 and TO2 show the ranking does not move (§ 4.1).
- More pair-objective variants: these need M0 first.
- More records at a lower evidence bar: GARDEN_V6 § 7.
- A foundation switch now: § 7.

---

## 9. Controlled experiments (pre-registered)

The general rules:
- every development result is labelled as a diagnostic on a reused set;
- BF16 is the primary protocol;
- selection rule v2 is unchanged;
- nothing is calibrated on development;
- the final test and holdout stay untouched.

**X0 (CPU, no approval needed beyond uploading the score files): M0 on E0, E2, E3, F1, F2 and the foundation.**

Decisions:
- (a) If F1's threshold-free development pair ordering is less than E2's + 0.03, F1's gain counts as a threshold effect and the pair-objective line stays closed. Superseded (audit): use `threshold_shift_check`, and read the pair line as inconclusive until then.
- (b) If the correlation between the halves of a pair is ≥ 0.7 for E2, the score is mainly a property of the function, and M2/M3 take priority over everything else.
- (c) If E2 abstains on ≥ 10 findings, M6 moves to P1.
- (d) If E2's ordering on pairs where the fix is not longer is ≤ 0.6, the length cue cannot be excluded, and M5 (a) moves up.

**X1 (human): M1.**
- If ≥ 20 % of audited missed findings are not decidable from excerpt + context, report an adjudicated ceiling and prioritize context in the Garden (callers, routes) over model work.
- If ≥ 10 % of audited negatives are not safe, quantify the negative noise before any training.

**X2 (GPU, about 3–4 h, about USD 6–8 on `g6e.xlarge` at USD 1.861/h): zero-shot reasoning pretest.**
- Ornith-1.5-9B on the **146 validation cases**, non-thinking against thinking, prompt v2 otherwise unchanged.
- Optionally Qwen3.5-9B with the same protocol, as a foundation control (+2–3 h).
- Success: the thinking mode raises balanced accuracy on finding/no-finding by ≥ 5 points, or raises recall by ≥ 10 points with FPR at most +5 points. Report Wilson intervals.
- If it fails, reasoning helps little zero-shot. M3 then needs M2's supervision to show any effect, and its priority drops below M2.

**X3 (GPU, 2 arms × 2 seeds × about 4.5 h ≈ 18 h, about USD 34): supervision intervention.**
- Arm G1: E2 config + Garden v7 rationales, decision-first (isolates the supervision content).
- Arm G2: G1 + prompt v3, reason-then-decide (adds the format), only if X2 does not fail.
- Reference: E2, plus one new E2 seed for the seed variance (+4.5 h).
- Pre-registered success, against the E2 seeds:
  - mean dev plateau AUC ≥ E2 + 0.04, with the paired bootstrap interval excluding 0;
  - threshold-free pair ordering on development ≥ E2 + 0.05, and not worse on pairs where the fix is not longer;
  - validation AUC not worse;
  - strict recall at the selected operating point not worse.
- Adopt only if both seeds pass. If G1 fails and G2 fails, supervision content and format are not the binding constraint at 9B: only then run a matched foundation comparison (Qwen3.6-27B, separate approval and cost estimate).

**Stopping rule.** If X3 fails, stop model training on Garden v6/v7 and spend the next phase on data adjudication and context (M1, M5), not on more training runs.

---

## 10. Recommendation: what to do next

1. **Now, no GPU:**
   - upload the code-free score package from the backup (Appendix A) and run X0;
   - in parallel, start the existing 147-package human review and the development audit (X1).
2. **After X0 and X1:**
   - implement M2 (the Garden v7 supervision layer) and M4;
   - in one approved block, run X2 (half a day of GPU), and X3 if X2 does not fail.
3. **Pause:** objective, learning-rate and averaging work, foundation switches, and any final-test use.

The single most promising lever is **code-grounded supervision that names the lines separating a vulnerable function from its fix, combined with letting the model reason before it decides**. Both are untested; both address measured gaps. Neither is proven to help.

---

## Appendix A: raw artifacts needed, and how to provide them

### What is needed

**Needed (code-free):** teacher-forced score files, `analysis*.json`, `selection.json`, calibration files and the diagnostics.
- Score rows hold case ids, labels, CWE, language, source and three log-probabilities. They contain no code.
- Expected size: a few MB.

**Not needed:** adapters, checkpoints, training data, run artifacts with generated text. Generated evidence can quote upstream code; keep it local unless a specific question needs it.

### On the Mac, from the downloaded backup

Each command below is in its own block so it can be copied separately.

Go to the backup:
```bash
cd ~/Downloads/Quantum-Sentinel-Backup
```

Pack the score, analysis, calibration, selection and diagnostics files:
```bash
find . \( -path '*/dev-bf16/*.json' -o -path '*/dev-nf4*/*.json' -o -path '*/cal-bf16/*.json' -o -path '*/calibration/*.json' -o -name 'analysis*.json' -o -name 'selection.json' -o -name '*diagnostics*.json' -o -name '*-scores.json' -o -name '*-runs.json' -o -name 'screen*.json' \) -not -path '*/adapter/*' -print0 | tar --null -czf ~/Downloads/dso1-scores.tar.gz -T -
```

Check that no file in the package contains a `"code"` field. It should print 0:
```bash
tar -xOzf ~/Downloads/dso1-scores.tar.gz | grep -c '"code"'
```

List the contents and size:
```bash
tar -tzf ~/Downloads/dso1-scores.tar.gz | head -50 && ls -lh ~/Downloads/dso1-scores.tar.gz
```

Then upload `dso1-scores.tar.gz` to the session.

### Only if something is missing on the Mac and the AWS instance is already running

Do not start an instance for this. On the instance:
```bash
cd ~/quantum-sentinel-alpha && find runs/eval \( -path '*/dev-bf16/*.json' -o -path '*/dev-nf4*/*.json' -o -path '*/cal-bf16/*.json' -o -name 'analysis*.json' -o -name 'selection.json' -o -name '*diagnostics*.json' \) -print0 | tar --null -czf ~/dso1-scores.tar.gz -T -
```

On the Mac (replace `<host>` with your SSH alias):
```bash
scp <host>:~/dso1-scores.tar.gz ~/Downloads/
```

### Then (CPU, here or on any machine with the repository)

The run names below are examples. Use the score files of E2 step 200, F1 step 200, F2 step 120 and the foundation.
```bash
python -m sentinel.eval.dso1_audit scores --workdir artifacts/garden/seed_v6 --run E2-200=<e2 step-000200 dev-bf16 json> --run F1-200=<f1 step-000200 dev-bf16 json> --run F2-120=<f2 step-000120 dev-bf16 json> --output runs/eval/dso1/scores.json
```

## Appendix B: sources

- Ergebnisbericht v1.1 (2026-11-30); docs/TRAINING_OPTIMIZATION_V1.md, V2.md, GARDEN_V6.md, FOUNDATION.md.
- PrimeVul: Ding et al., "Vulnerability Detection with Code Language Models: How Far Are We?", arXiv 2403.18624.
- R2Vul: arXiv 2504.04699. VulnLLM-R: arXiv 2512.07533 (self-reported results).
- "Evaluating LLMs for Real-World Web Vulnerability Detection", arXiv 2606.21397 (self-hosted Qwen 3.5: 35 %).
- Qwen3.6-27B: the Alibaba Cloud blog (April 2026); the license is reported as Apache-2.0 by secondary sources and must be checked on the official LICENSE file.
