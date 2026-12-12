# Garden v8.1 — Phase A: experimental audit and root-cause analysis

Update 2026-12-12. The following text describes the initial audit. The final Q results are now in `data/garden/v8/results/q_v8.json` and the follow-up in `data/garden/v81/audit/final_results_analysis.json`. See [report v1.9](ERGEBNISBERICHT_V1_9.md).

Original status: **CPU analysis, nothing trained or evaluated on a GPU.** Every number below is recomputed from committed
files by the named command. The owner documents Masterplan v2.8, Ergebnisbericht v1.5, Handoff-Prompt v2.8 and
`Garden-V8-Final-Results.json` were not available to this analysis (not uploaded, not in the repository). The
development numbers of the final v8 arms are therefore quoted, not verified.

Sources:
- `data/garden/v8/results/` holds the five uploaded aggregate result files byte for byte:
  - frozen v8 validation (full comparison and its two published subsets)
  - ESS
  - Q stage `v8-step200`
- `data/garden/v81/audit/integrity.json` is the A1 output (`python -m sentinel.eval.v81_audit --write`).
- `data/garden/v81/audit/forensics.json` is the A3 output (`python -m sentinel.garden.v81.forensics --write`).

## A1 Experimental integrity

**Provenance.**
- All 16 central numbers of the brief match the result files exactly:
  - v8 validation (B_context): cross-pair AUC of E2, v8 control and v8 primary; the primary's recall, FPR, strict recall, recall at 10 % FPR and abstention recall.
  - ESS (B_context): cross-pair AUC of E2, Q1-346, v8 control and v8 primary; recall at 10 % FPR of Q1-346 and the primary; the primary's generated recall and FPR.
- The two published validation subsets are identical to the full comparison, so no result drifted between runs.
- The Q stage result checksum verifies.
- That Q stage was run at the hotfix commit `70fde21`.

**Comparability.**
- All seven arms share the following, as the artifact headers bind:
  - items (manifest-bound)
  - prompt (quickeval-review-v2)
  - teacher-forced decision tokens
  - greedy decoding without thinking
  - the scoring code
- What still differs between arms is intended: the foundation (E2 is Ornith, the rest Qwen3.5-9B), the training data and steps (E2/Q1 on Garden v6; v8 arms on the v8 export), and the target format.
  - E2/Q1 evidence imitates advisory summaries.
  - v8 primary evidence is template-grounded.
  - v8 control evidence is minimal.
- Generated evidence metrics are therefore format-dependent (below).

**Statistics.**

| Finding | Value | Consequence |
| --- | --- | --- |
| Replication of arm orderings (Spearman, v8 validation vs ESS, 7 arms) | cross-pair AUC B −0.04, A 0.21; recall@10 % FPR B 0.14, A −0.43; matched-pair AUC B **−0.86** | arm rankings do not replicate across cohorts |
| Paired SE of a cross-pair AUC difference (median of the 6 pre-registered contrasts) | v8 validation 0.026–0.027 (63–67 families); ESS 0.045–0.051 (40 families) | minimum detectable effect (80 % power): **0.074–0.077** (v8 validation), 0.126–0.143 (ESS) |
| Same for recall at 10 % FPR | SE 0.062–0.079 (v8 validation), 0.13–0.14 (ESS) | MDE 0.18–0.22 and 0.37–0.38 |
| Families needed for the v8 material-improvement thresholds | +0.03 cross-pair AUC: **439** (80 %), 588 (90 %); +0.08 recall@10 % FPR: **509** | the v8 criterion was not testable with 67 families |
| Multiplicity (exploratory family only) | 48 intervals per cohort: 5 (v8 validation) and 1 (ESS) exclude zero, 2.4 expected by chance; no contrast of this exploratory family survives Holm | the *exploratory* comparisons give no robust claim. The pre-registered primary comparison is judged on its own pre-registered rule, without this correction (see below) |
| Sign reversal | v8 primary − E2, matched-pair AUC: v8 validation B +0.119 [0.007, 0.231], ESS B −0.138 [−0.238, −0.050] | matched-pair metrics measure cohort-specific cues (A3) |
| Step effect, final − Step 200 (cross-pair AUC) | v8 validation B: primary +0.055, control +0.058; ESS B: +0.024, +0.011 | more steps helped both arms alike: not a property of the v8 method |
| Primary − control at the same step | Step 200: +0.054 (v8 val. B), +0.065 (Garden v6 dev, CI excl. 0), +0.076 (Garden v6 val., CI excl. 0), −0.036 (ESS B); final: +0.051 (v8 val. B, CI incl. 0), −0.023 (ESS B) | a Garden-pipeline-specific advantage of the primary at Step 200 is possible; it was not seen on ESS (40 families, MDE 0.13) |

**Metric definitions (read from `sentinel/ess/ess1.py`).**

- **Primary metrics use different scores.** Cross-pair AUC ranks by logprob(finding) − logprob(no_finding). Recall at a fixed FPR ranks by the three-way margin logprob(finding) − max(no_finding, abstain).
  - The two pre-registered primary metrics therefore rank by different scores.
  - Recall at FPR also moves with the abstain logit, which v8 training raised (abstention recall 0.61–0.81 vs 0.00–0.42 for E2/Q1).
- **Bootstrap pairs.** A family drawn twice in a bootstrap replicate contributes same-family pairs to the cross-pair statistic. This is about 1/families of the pairs (1.5 % at 67, 2.5 % at 40), second order for paired differences.
  - It is corrected in the v8.1 evaluator only; historical results are unchanged.
- **Grounding volume.** The v8 primary emits 0.26 checked identifiers per item, against 0.87 for E2 (B context).
  - Its "0 % unsupported identifiers" is real but rests on few, template-shaped claims.
  - The control emits none, so it has no rate.

**Correction note (2026-12-11, second review).** The first version of this report overstated several points.
- **Primary comparison.** The pre-registered primary comparison is judged by its own rule, not by the Holm correction of the 48 exploratory contrasts. Under that rule, primary − control on the frozen v8 validation families (B):
  - cross-pair AUC +0.051 [−0.012; 0.115]: a point gain above 0.03, with an interval that includes 0, so **inconclusive**;
  - recall at 10 % FPR +0.030: below 0.08, so **not met**.
  - The v8 criterion therefore failed.
- **Other corrections:**
  - "Refuted" is replaced where the evidence only fails to support a claim.
  - The semantic finding is limited to labels and tokens.
  - The tiny-model gradient result is an open hypothesis, not a probable cause.

## A2 Case-level analysis

The per-item artifacts exist only on the AWS host (`runs/garden_v8/eval/<cases>/<arm>/<condition>.jsonl`).

**Exporter.** `python -m sentinel.eval.v81_cases export` (or `bash scripts/garden_v8_aws.sh v81-cases`):
- verifies each artifact header against the frozen inputs manifest
- joins the private labels
- writes a **code-free** case matrix with SHA-256 manifest (identifiers, labels, scores, parsed decisions, numeric item features)
- skips incomplete conditions, never exports them partially

**Analysis.** `analyze` derives:
- error types per arm, with family-cluster intervals: false positive, false negative, over-abstention, missed abstention, CWE wrong versus MITRE-related, localization wrong / within 2 lines / too broad, unsupported identifier, invalid
- attribution: discrimination (the family's vulnerable item not scored above its corrected item) versus calibration (ordered right, decided wrong) versus schema
- strata by tier, language, context, positive-label CWE abstraction and length
- consensus items where every arm contradicts the label (annotation-review candidates)
- the item sets each pre-registered comparison gains and loses

Tested on synthetic artifacts with the real layout (tests/test_garden_v81.py).

**Not covered.** Per-case patch results of the Q stages (applicability, syntax). The Q artifacts are bound to the Garden v6 work directory and are not read by this exporter. The patch taxonomy therefore remains open (O5).

## A3 Dataset forensics (actual v8 export, 721 train families)

| Quantity | Value |
| --- | --- |
| Families (train) | 721: Tier A 106, B 249, **C 366 (51 %)**; Go 180, npm 289, PyPI 214, PatchEval 38 |
| Records (train) | 3,378 detection (1,330 finding, 1,331 no_finding, 717 abstain) + 3,378 semantic |
| Independent negatives | **0**: every no_finding is the corrected twin of a vulnerable function |
| CWE labels at MITRE Class/Pillar level | train 28.9 %, frozen v8 validation 32.4 %, ESS **45 %** |
| CWE-class distribution shift vs train (total variation) | v8 validation 0.29, ESS **0.48** |
| Evidence templates (B context, after replacing identifiers/numbers/CWE names) | abstain **2** templates; no_finding 19 (top 5 = 90 %); finding 38 (top 5 = 74 %) |
| Semantic vs detection targets | decision, CWE and location identical in 100 % (3,378/3,378): no independent label information |
| Localization targets | median 2 lines, 46 % single-line, 7.5 % cover ≥ half the function (ESS: median 3, 25 %) |
| Supervised tokens | primary 1.13 M, **85.6 % semantic**, 167 per example; control 0.19 M, 29 per example |
| Exposure | both arms 842 steps × 16 = 13,472 example slots, about 2 passes. The control repeats each detection record about 4 times, the primary about twice (plus semantic) |
| Near duplicates train → evaluation (5-shingle Jaccard) | none ≥ 0.7 (max 0.255 v8 validation, 0.128 ESS) |

**CPU baselines.** Higher score means "vulnerable". Family-grouped 5-fold CV within each cohort, plus transfer from the train split.

| Cohort (condition B) | shorter is vulnerable: matched / cross | best single surface scorer: cross | surface logistic CV: matched / cross | lexical NB CV: cross | transfer from train (NB / logistic): cross |
| --- | --- | --- | --- | --- | --- |
| v8 train | **0.795** / 0.541 | 0.556 | 0.677 / 0.574 | 0.540 | — |
| frozen v8 validation | **0.769** / 0.534 | 0.570 | **0.813** / 0.572 | 0.494 | 0.524 / 0.565 |
| ESS | **0.775** / 0.541 | 0.625 (fewer safeguard words) | 0.675 / 0.603 | 0.521 | 0.515 / 0.524 |

**Reading.**
- **Matched-pair metrics are dominated by length and safeguard-word cues.** A surface model reaches a matched-pair AUC of 0.81 on the v8 validation families. That is above E2 (0.72), Q1 (0.66–0.72) and the v8 control (0.75), and close to the v8 primary (0.84).
- **Cross-pair AUC is not explained by surface cues.** Surface and lexical baselines reach 0.49–0.63. Every model reaches 0.62–0.78, so the models' cross-pair signal is real.

## A4 Training objective

**Normalization (verified in `sentinel/train/trainer.py:example_losses`).**
- E2, Q1 and both v8 arms all use the per-example mean token loss with the decision token weighted 10. Per-example normalization was **not** a v8 change.
- The decision token's share of a detection example's loss is 10/(n+9) for n supervised tokens:
  - v8 control: finding about 19 %, no_finding and abstain about 36 %
  - v8 primary: 14 %, 20 % and 24 %
  - semantic records: 0 % (the decision word sits inside their JSON)
  - E2: 16–22 % (configuration note)
- Hence, per example, the control trains the decision about 1.5–1.8× harder than the primary.

**Gradient diagnostics.** These were measured in the v8 QA on a tiny Qwen3.5 architecture (4 layers) and are not transferable as magnitudes:
- the pair-ranking term held 0.04 % of the squared gradient norm initially and about 0 after warm-up
- semantic tokens held 2–5 %
- the decision token 45–64 %

No gradient conflict was measured: the cosines are 0.00–0.04, except detection-other vs semantic at 0.27–0.68, which is aligned rather than conflicting.

**Scale.**
- E2 trained on Garden v6: 2,024 detection plus 734 patch examples, 848 vulnerabilities, 161 CWEs. Step 200 corresponds to about 3,200 example slots.
- v8 trained on **721 families**, fewer independent vulnerabilities than v6, with 4× the example slots.

## A5 ESS context diagnostics (prepared, not run)

Conditions:
- **C (facts):** B plus deterministic program facts.
- **D (oracle):** B plus the units the fix touched. Diagnostic only, never a production condition.

Together they separate missing context from missing understanding. ESS-0 found the verified fix outside the analysed function in 28/40 families.

**Command.** `eval-cases --arm ARM --cases ess_cd`:
- writes C and D into the same artifact directory and header as the completed A/B run, so A/B are reused, never recomputed
- copies complete ESS-1 C/D artifacts of a historical arm when its header is identical (zero GPU work)
- uses its own ledger (default 1.5 h, ceiling 3 h per arm)
- needs `GARDEN_V8_EVAL_APPROVED=1` and `ESS1_GPU_APPROVED=1`

**Report.** `v81-report-cd` reports B−A, C−B and D−B per arm (paired family bootstrap).

**Expected cost.** 196 prompts per arm, about 0.15–0.3 h, so at most about 2.1 h and 4 USD for all seven arms (0.3–0.6 h per arm for A–D in docs/ESS_PROTOCOL.md).

## A6 Root causes

| ID | Cause | Status | Evidence | Quantified impact |
| --- | --- | --- | --- | --- |
| R1 | Evaluation is underpowered and arm rankings do not replicate | **confirmed** | A1 | MDE 0.077 cross-pair AUC (target 0.03); Spearman ≈ 0 (7 arms, itself a noisy statistic) |
| R2 | Matched-pair metrics measure length and safeguard-word cues | **confirmed** | A3 baselines | surface 0.75–0.81 matched-pair |
| R3 | The two primary metrics use different scores | **confirmed** | code | recall@FPR depends on the abstain logit |
| R4 | No independent negatives: cross-family discrimination is never supervised | **confirmed** (cause of FPR at low thresholds: probable) | A3 | 0 of 1,331 negatives are independent of a positive; matched − cross AUC gap −0.004 to 0.146 in B (median about 0.07, partly length-confounded, R2); generated FPR 0.05–0.40 across arms and cohorts |
| R5 | Grounding gain is largely target-format learning | **confirmed** | A1, A3 | 2–38 evidence templates; 0.26 identifiers per item |
| R6 | Semantic auxiliary repeats the detection labels and dominates the token count | **confirmed** for labels and tokens; the learning value of the explanations is **unmeasured** | A3, A4 | 100 % redundant decision/CWE/location labels, 85.6 % of supervised tokens; the explanation text may still carry signal, which only an ablation can show |
| R7 | CWE accuracy is structurally limited by abstract labels and exact-match scoring | **confirmed** (size of effect needs A2) | A3 | 29–45 % Class/Pillar labels; deterministic refinement possible for 4 families only |
| R8 | Fewer independent families than v6, more repetition | **confirmed** | A3/A4 | 721 vs 848; about 2–4 passes |
| P1 | Pair ranking contributes little gradient at 9B scale | **open hypothesis** | tiny-model gradients only (4 layers); not transferable as magnitudes | — |
| P2 | ESS reversal partly distribution shift (CWE classes) | probable | TVD 0.48 | — |
| P3 | Patch regression from detection-only training | probable (unverified numbers) | E2 58.7 % vs v8 34.8 % applicability (brief); Step 200: primary 35.9 %, control 46.7 % (verified) | — |
| X1 | "Per-example normalization rebalanced v8's loss" | **refuted** | code | — |
| X2 | Near-duplicate train → evaluation leakage | **not detected** at 5-shingle Jaccard ≥ 0.7 (max 0.255) | — | other contamination is not excluded: semantic paraphrases, the same weakness in a sibling function, and the foundations' own pre-training on public fixes |
| X3 | Surface shortcut explains cross-pair AUC | **not supported by the tested baselines** (length, guards, safeguard and sink words, lexical NB, a surface logistic model) | baselines ≤ 0.63 vs models 0.62–0.78 | untested cues remain possible |
| X4 | More steps help the v8 method specifically | **not supported** (point estimates, no interval for this contrast) | both arms +0.055/+0.058 | — |
| X5 | v8 primary is superior to E2/Q1 | **not supported**; equivalence is **not shown** either (a non-significant difference is not evidence of no difference) | A1 | — |
| O1 | Context acquisition vs understanding | open | needs ESS C/D (A5) | — |
| O2 | Case-level error taxonomy | open | needs the AWS export (A2) | — |
| O3 | Ornith vs Qwen | open | no comparison can resolve < 0.08 on existing cohorts | — |
| O4 | Value of Tier C | open | — | — |
| O5 | Patch error taxonomy | open | Q artifacts | — |

**Countermeasures, by expected impact and effort.**

1. **Evaluation able to see the effects we aim for (R1–R3).** This needs ≥ 400 independent families.
   - Sealed cohorts C1 (repository-disjoint) and C2 (temporal), committed before any v8.1 training (docs/GARDEN_V81_DATASET.md).
   - One threshold-free score for every primary metric.
   - Hierarchy-aware CWE scoring as a declared new metric; historical exact-match stays reported.
   - Matched-pair metrics are demoted to diagnostics.
2. **More independent families (R8).** About 516 new train-bucket advisories in already-approved repositories, a further 758 pending owner rights decisions.
3. **Independent, property-scoped negatives (R4).** Mined with structural verification (docs/GARDEN_V81_DATASET.md). Only 15 pass the strict rules (from about 160,000 scanned functions), so this is a start, not a solution.
4. **Diagnostics before training.** ESS C/D (O1, at most about 4 USD) and the case export (O2, CPU).
5. **Simplest objective that is not worse (R5, R6, P1).** The v8 control recipe is the v8.1 default. Semantic records and pair ranking return only with an ablation that shows a gain.
6. **Repair (P3).** Kept out of the detection adapter. A separate repair adapter is tested only after detection is settled (D4).

**Disagreement with the brief.** The brief proposes D1–D3 training next. The data argue against spending GPU on them now:
- **D1:** the v8.1 data change available today (15 hard negatives, 4 CWE refinements) is far below anything the evaluation could detect.
- **D2/D3:** existing cohorts cannot resolve effects below about 0.08 AUC, so they would repeat the v8 outcome: inconclusive.

The recommended order is therefore:
1. Data expansion and cohort building (CPU).
2. Diagnostics (small GPU).
3. Only then D1 with two seeds, under the v8.1 pre-registration (docs/GARDEN_V81_PREREGISTRATION.md).
