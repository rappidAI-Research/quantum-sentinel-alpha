# DSO2 evidence record and G1 disposition

The project retains calibrated full-cohort E2 step 200 as its reference. The owner suspended G0, G2 and the second matched G1 seed. The reduced E2 control answers a separate question about the matched cohort.

The owner supplied the AWS results below. Counts marked as inferred use documented denominators and rounded percentages. The real CPU diagnostic at `7168cfddd44501e3eb379bfbcc1aceba1fb66888` has now verified all eight matched evaluations and four checkpoints, with consistent archive lineage. The delivered `DSO2-shareable.json` has SHA256 `9312bcfc98d81ef764f5e3ba5ac5d0fbdf0336bb4e1d76caa7227067f66213f9`. Its aggregates were inspected for this update; private AWS source artifacts were not copied or replayed in the development environment. The original review started at `1091602ed8cb78592f6dba96a17b5e7116312909`. See [technical review](DSO2_REVIEW.md), [literature/foundations](DSO2_LITERATURE.md), [ranked roadmap](DSO2_ROADMAP.md) and [P1 protocol](DSO2_P1_PROTOCOL.md).

## Decision record

| Seed 1234 | E2 reduced | G1 reduced | G1 minus E2 |
|---|---:|---:|---:|
| Step 200, strict ordering across 150 pairs | 117 wins | 112 wins | −5 wins (−3.33 points) |
| Step 200, development cross-pair AUC | 0.7354 | 0.7162 | −0.0192 |
| Step 200, validation cross-pair AUC | 0.7243 | 0.7363 | +0.0120 |
| Step 340, exploratory strict ordering | 114 wins | 107 wins | −7 wins (−4.67 points) |
| Step 340, exploratory development cross-pair AUC | 0.7250 | 0.7065 | −0.0185 |
| Step 340, exploratory validation cross-pair AUC | 0.7131 | 0.7329 | +0.0198 |

At the primary checkpoint, the minimum gain required 12 additional wins over 117. G1 fell 17 short of 129. The development floor was 0.7254 and G1 missed it by 0.0092. Validation cleared its own floor. The two failures independently rule out adoption. The AWS diagnostic reports complete score coverage, paired 95% interval [-10.67, +4.00] percentage points, and repository-cluster sensitivity [-10.12, +3.42] points for the -3.33-point ordering difference. The observed result does not establish statistical inferiority.

Both seeds must pass under the recorded rule. Even a perfect second seed cannot change adoption. The owner describes the stop as predeclared. The repository documents the two-seed conjunction. The date of any separate advance stopping instruction remains unverified. Record seed 2 as suspended with outcome unknown. Keep step 340 exploratory. [Original gates](DSO1_AUDIT.md#8-revised-dso1-plan) · [Matched protocol](DSO1_G1_PROTOCOL.md)

A net loss of five strict wins permits very different histories. With the same 150 pairs and complete scores, the intersection of 117 and 112 wins lies between 79 and 112. E2 alone could therefore win on 5–38 pairs and G1 alone on 0–33. These bounds concern ordering. A correctly ordered pair can still have two incorrect generated decisions. The paired interval and repository dependence cannot be recovered from these marginal totals.

## Reading the reported oracle gap

The validation split contains 70 positives, 58 negatives and 18 abstention targets. The following reconstruction assumes that both reported recalls use all 70 positives.

| Step 340 validation quantity | Inferred count | Interpretation |
|---|---:|---|
| Oracle recall 82.86% | 58/70 | Training-time decision under the supplied target prefix |
| Oracle FPR 20.69% | 12/58, inferred from rounded rate | AWS diagnostic reconciled checksummed checkpoint and final run logs |
| Autonomous recall 45.71% | 32/70 | 38 positives received another decision |
| Autonomous FPR 25.86% | 15/58 | The remaining 43 include any abstentions on negatives |
| Autonomous precision 68.09% | 32/47 | The scorer omits abstention targets from this denominator |
| Strict recall 12.86% | 9/70 | 9/32 detected positives satisfy both strict conditions |
| Invalid replies 0% | 0/146 | Recorded response validity |

The two recalls differ by 26 net positives, or 37.14 percentage points using integer counts. Between 20 and 32 positives could be correct under both procedures. Consequently 26–38 may be oracle-only and 0–12 autonomous-only. The raw gap conceals disagreement in both directions. A larger positive prediction rate alone can raise recall. The later supplied oracle FPR is approximately 20.69%, implying about three fewer false positives than autonomous generation if the negative denominator is the same. This weakens a simple 'flagged more of everything' explanation but does not remove procedure/precision confounding.

The trainer supplies the target prefix, uses the training-time model representation and selects the largest of three decision logits. Autonomous evaluation runs the BF16 model, generates the prefix, decodes freely and parses a complete reply. The comparison changes information access, numerical representation and the decision rule together. The magnitude attributable to each is unidentified. Zero invalid replies removes logged format rejection as a numerical explanation for these 38 misses. It leaves semantic disagreement open. [Training measurement](../sentinel/train/trainer.py) · [Metric denominators](../sentinel/eval/metrics.py)

The 23 detected positives missing at least one strict condition could reflect class mismatch, location mismatch or both. The separate counts are unknown. Mean region line IoU was 25.68% for findings, 40.44% for negatives and 38.89% for abstentions. Those class means cannot identify a within-class association with correctness. Strict localization and proposed-region IoU use different fields and criteria.

## Evidence matrix

| Question | Evidence and scope | Remaining uncertainty |
|---|---|---|
| Has the measured plateau moved? | Reported development plateau AUC spans 0.7097–0.7347 across F2, X-L (0.7128), X-S (0.7285), F1 (0.7339) and E2. The E2–F1 difference is 0.0008. | A two-seed difference of 0.0062 supplies a single contrast. A population variance, equivalence margin and architectural ceiling are unknown. Plateau AUC and single-checkpoint cross-pair AUC use different aggregations. |
| Does quantity explain it? | The X-L difference from E2 is −0.0219, between the two registered interpretation bands. Training duration in optimizer steps differed. | The effect of sample count alone remains unidentified. |
| Can target geometry reveal labels? | Target construction differs by class. Some targets depend on a paired revision unavailable in the autonomous input. The oracle grants access to that information. | The degree of label information and the model's reliance on it are unknown. Oracle recall alone establishes neither reasoning nor shortcut use. |
| Did supervision change more than ordering? | Adding d unit-weight supervised tokens to N original supervised tokens changes the decision share from 10/(N+9) to 10/(N+d+9) under per-example normalization. | Actual gradient contributions depend on token losses and model parameters. The formula gives a coefficient share. |
| Is the evaluation representative? | Historical v6 audit reports 93 post-fix negatives among 99 development negatives. The MoreFixes share differs between validation (8/146) and development (87/239). Development supported repeated selection. | Deployment prevalence, ordinary-code error rates and independent confirmation remain unknown. Opposing split deltas have multiple possible explanations. |
| Are labels independently established? | Historical v6 checks rejected 160 previously accepted v5 negatives. Advisory evidence and scoped post-fix labels have different meanings. X1 human adjudication is outstanding. | The historical exclusion fraction cannot estimate residual v6 label error. Excerpt sufficiency, ambiguity and evidence accuracy remain unquantified. |
| Are duplicates and dependence resolved? | The prior full-cohort audit found one normalized identical training pair, zero such validation/development pairs and zero shared training/development repositories or advisories under recorded identities. | Near-duplicate sensitivity, pretraining exposure and the status of the specific pair in the reduced cohort are unknown here. Repository clustering can reduce effective sample size. |
| Is confidence reliable? | AUC measures ranking. Precision and recall describe particular decision behavior. | Calibration, margin distributions, ties and subgroup reliability require information absent from the supplied aggregates. |
| Is the foundation the limiting factor? | The matched arms share Ornith. The project reports X-F completed. The owner now supplies aligned X-F numbers in the register below; they have not yet been recomputed from AWS files. | Neither a causal foundation effect nor a comparative license, compute or capability advantage follows from these arms. |

The previous dataset audit describes the full authorized cohort. The matched experiment retained 2,707 training examples after 51 exclusions. Carrying full-cohort percentages over to that subset requires independent evidence. [Earlier analysis §§2–4](DSO1_ANALYSIS.md) · [Garden v6 scope and exclusions](GARDEN_V6.md) · [Matched cohort](DSO1_G1_PROTOCOL.md)

## Literature on measurement validity

These are external findings and methodological precedents. The numerical effects belong to the original studies. This review covers validity, uncertainty and reporting.

| Source | What the authors established or proposed | Consequence for interpretation |
|---|---|---|
| [Ding et al., PrimeVul](https://arxiv.org/abs/2403.18624) | Under their respective benchmark conditions one 7B model scored 68.26 F1 on BigVul and 3.09 on PrimeVul. Several dataset and evaluation properties differ. | Benchmark choice can dominate the observed score. The contrast bundles multiple changes. |
| [Croft, Babar and Kholoosi](https://arxiv.org/abs/2301.05456) | Their audit of four software datasets documented substantial and variable duplication and label problems. | Garden needs its own uncertainty statement. Importing their error rates would be unjustified. |
| [Gururangan et al., NAACL 2018](https://aclanthology.org/N18-2017/) | Human annotation conventions made some language-inference labels predictable from incomplete inputs. | Annotation artifacts are plausible in general. Their presence in Garden remains an open empirical question. |
| [Siska et al., ACL 2024](https://aclanthology.org/2024.acl-long.560/) | The authors examined sensitivity of aggregate model comparisons to assumptions about the distribution of benchmark prompts. | A result inherits its case mix. Pooling split AUC differences would obscure the opposite directions here. |
| [Vendrow et al., 2025 manuscript](https://arxiv.org/abs/2502.03461) | Reviewing examples from 15 benchmarks showed how label issues can obscure estimates of reliability. Errors persisted on reviewed examples. | Dataset ambiguity and genuine model errors can coexist. |
| [Akhtar et al., 2026](https://arxiv.org/abs/2602.16763) | They operationalized saturation across 60 benchmarks and examined associations with benchmark characteristics. | A flat trajectory within one model family is insufficient evidence of benchmark saturation. |
| [Reimers and Gurevych, EMNLP 2017](https://aclanthology.org/D17-1035/) | Repeated sequence-tagging runs showed substantial sensitivity to random initialization. | Seed uncertainty and uncertainty over evaluation cases answer different questions. |
| [Dodge et al., EMNLP 2019](https://aclanthology.org/D19-1224/) | Reported model comparisons can depend on tuning budget and selection. | Preserve the complete checkpoint history and the originally chosen primary endpoint. |
| [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | Their image and text classifiers exhibited differences between confidence and observed correctness. | The aggregate rankings supplied here cannot establish probability calibration. |
| [Kapoor and Narayanan](https://arxiv.org/abs/2207.07048) | Across scientific applications they documented reproducibility failures related to leakage. | Document what information existed at each measurement and when selection decisions occurred. |
| [Gebru et al., Datasheets for Datasets](https://arxiv.org/abs/1803.09010) | The authors propose structured documentation of collection, composition and intended uses. | Explicit scope and unresolved adjudication belong alongside reported results. This is a reporting framework. |

## Legacy local archive inventory

The old `sentinel.eval.dso2_archive` entry point remains available to reproduce the earlier lineage inventory. The owner handoff now uses the single comprehensive `sentinel.eval.dso2` command in [the review](DSO2_REVIEW.md#readiness-and-one-owner-action), which includes this inventory plus scientific diagnostics. Do not treat the legacy inventory as the DSO2 analysis.

Each invocation creates a private JSON file under `runs/eval/dso2/` and prints its path. Exit 0 means all listed lineage checks agreed. Exit 2 indicates a missing, malformed, inconsistent or blocked input. Inspect the named check locally. Keep all originals. A blocked dependent check carries no measurement.

The command reads the original exclusion ledger and receipt, two run records, metadata and adapter checksums at four checkpoints, and the eight expected split artifacts. It verifies the recorded hashes of state, provenance, adapter metadata, configuration and weights against those files. It checks receipt, revision, run, seed, step, split and adapter references, case counts, unique IDs and matching order across archives. It publishes only fixed labels, validated commit IDs, digests, statuses and counts. It ignores paths embedded in documents when opening files. It reads no dataset exports, optimizer states or protected splits. Run against a quiescent archive.

This establishes internal consistency within the stated scope. Independent authenticity would require a trusted external digest. Full dataset rederivation, numerical replay, per-case model diagnostics and scientific validation fall outside this inventory. The command neither updates readiness nor issues an adoption verdict.

## Evidence priorities and cost

1. Reconcile the archive. Success requires one consistent receipt, four bound checkpoints, eight bound split artifacts and agreement of case ordering. Record missing items explicitly. No GPU compute is required. CPU time depends chiefly on bytes read and storage throughput.
2. Maintain a dated decision record. Keep owner-supplied figures, inferred counts and independently verified results distinguishable. Attach a dated stopping instruction if one exists. Record unavailable intervals and seed outcomes as missing. This is a documentation task.
3. Resolve the status of independent adjudication and rights review. Report denominators for reviewed, disputed, indeterminate and unreviewed items separately. Human effort is the cost driver. At an illustrative 10 minutes per package, a single pass over 147 packages takes 24.5 person-hours, before dispute resolution. Qualified reviewer availability remains open.

These activities require zero GPU hours. An already running EC2 instance still incurs its ordinary charges. At the project's historical planning rate of USD 1.861 per instance-hour, 10 minutes of additional uptime would cost about USD 0.31. Actual elapsed time and billing rate determine expenditure. Any claims about unobserved model behavior require additional evidence and separate authorization. The current record supports the G1 disposition but leaves the dominant cause of the plateau unresolved.


## Unified register: preserve metric identity

Status **O** = supplied by owner, **D** = existing documentation, **A** = arithmetic from those values, **V** = independently recomputed from verified source artifacts. There are currently no new V model measurements in this checkout. CPU tests verify software, not the AWS numerical results. Historical source files, when available, are inspected by the diagnostic under their own protocol; incompatible or missing files remain explicit.

| Model / experiment | Metric and checkpoint | Development | Validation | Status / original source |
|---|---|---:|---:|---|
| Foundation, X-F | BF16 fixed-foundation global AUC | 0.4827 | 0.5367 | O; `runs/eval/dso1/foundation/{dev,cal}-bf16.json` |
| Original E2, X-F | BF16 global AUC, step 200 | 0.7314 | 0.7201 | O/D; original `to1/decision_w10/{dev,cal}-bf16` |
| Original E2 | BF16 plateau-averaged global AUC | 0.7347 | Not supplied here | O/D; all preregistered plateau checkpoints, not the best checkpoint |
| F1 | BF16 plateau-averaged global AUC | 0.7339 | Not supplied here | O/D; `to2/pair_rank` |
| F2 | BF16 plateau-averaged global AUC | 0.7097 | Not supplied here | O/D; `to2/lr5e-5` |
| X-S seed 2 | BF16 plateau-averaged global AUC | 0.7285 | 0.7137 | O; `dso1/seed2`. One seed contrast is not a variance estimate. |
| X-L half data | BF16 plateau-averaged global AUC | 0.7128 | 0.7085 | O; completed 168 steps; original conclusion inconclusive |
| E2 | Recall at empirical 10% FPR | 24.78% | 21.43% | O; checkpoint/averaging identity must be reconciled, not assumed |
| F1 | Recall at empirical 10% FPR | 33.63% | 28.57% | O; same unresolved checkpoint identity |
| V3 step 200 | Generated detection counts | TP 29, FP 8; strict hits 11 | Not supplied | D; [DSO1 analysis](DSO1_ANALYSIS.md), historical development run |
| V3 step 200 calibrated | Generated detection counts | TP 48, FP 19; strict hits 14 | Not supplied | D; same source; calibration and case identity required |
| V6 step 346 | Generated detection counts | TP 19, FP 4; strict hits 9 | Not supplied | D; same source |
| E0 / V6 step 275 | Generated detection counts | TP 37, FP 17; strict hits 13 | Not supplied | D; V6's later calibration/screening is not a new training arm |
| Original E2 step 200 calibrated | Generated accuracy/precision/recall/FPR/F1/strict recall | 60.3% / 75.8% / 41.6% / 15.2% / 53.7% / 14.2% | Not supplied | O/D; 239 cases, TP 47, FP 15, strict hits 16 |
| E3 step 200 calibrated | Generated detection counts | TP 34, FP 14; strict hits 14 | Not supplied | D; `to1/detection_only` |
| F1 step 200 greedy | Generated detection | TP 58, FP 18; recall 51.3%, FPR 18.2%, F1 61.4% | Not supplied | D; `to2/pair_rank/runs`; different abstention behavior matters |
| F0 | Same-E2-checkpoint NF4 versus BF16 sensitivity | Documented 30–44/239 decisions differ; AUC difference up to 0.018 | Not supplied | D; checkpoints 160/200/240/330, not interchangeable with G1's BF16 oracle intervention |
| Original E2 seed 1234 | Cross-pair / matched-pair AUC / strict ordering | 0.7305 / 0.8424 / 78.26% | 0.7184 / 0.8362 / 77.59% | O; historical reference only, not reduced control |
| Matched E2/G1 reduced, seed 1234 | Step 200 primary and 340 exploratory | See decision table above | See decision table above | O; eight exact artifacts and four checkpoints, newly verified by CPU workflow when available |

Original E2's X-F gain is +0.2487 development and +0.1834 validation global AUC (**A**). This contradicts the claim that training has achieved nothing. F1's supplied recall-at-10%-FPR gain is +8.85 and +7.14 percentage points (**A**); it is a useful diagnostic effect even though its plateau-AUC adoption gate was missed. These improvements do not establish deployment precision, generalization to ordinary code or a new approved reference.

**Definitions.** Global AUC compares every scored positive with every scored negative, crediting ties by 0.5. Cross-pair AUC excludes corresponding twins from those comparisons; matched-pair AUC includes only twins and credits ties by 0.5. Strict ordering counts positive margin over its own twin, ties as failures. Generated pair accuracy requires both parsed decisions correct; strict pair accuracy adds CWE and localization on the vulnerable half. These quantities cannot substitute for one another. Plateau AUC averages a fixed checkpoint schedule over the same cases, which does not multiply the effective sample size. Retrospective recall-at-FPR curves are not calibrated deployment operating points.

## Region geometry and causal alternatives

Owner-supplied validation region counts: finding 69 single/1 multiple; no-finding 34 single/24 multiple; abstain 18 single/0 multiple. Thus 24/25 multi-region targets are negative (96%), compared with 58/146 negatives overall (39.73%). This is a concrete annotation-class association, not proof of model exploitation. A post-hoc rule 'multiple -> negative, single -> finding' gets 93/128 binary cases right (72.66%), ignoring abstentions; it was constructed after seeing validation and is **not** a valid trained baseline.

The CPU workflow instead fits geometry-only, metadata-only, lexical-only and structural baselines on training cases, with repository/advisory-component folds and grouped external evaluation. It reports class counts, excluded overlapping groups and coverage. Validation labels do not fit features, thresholds or models. Geometry uses privileged target supervision and therefore measures annotation predictability, not deployable detection.

Finding targets originate in vulnerability spans, negative targets in visible fixed differences, abstention targets in verified call lines. Different mechanisms can encode count, size and position. Diff-derived targets use unavailable fix knowledge even when the target lines themselves are visible. This does not automatically invalidate supervised localization, but requires geometry/random-location controls before claiming security reasoning.

## Evidence matrix and falsification

| Conclusion / status | Supporting source | Strongest alternative interpretation | Decisive missing evidence |
|---|---|---|---|
| G1 fails its original adoption rule (O/A) | Primary strict ordering and development cross-pair floor | Correlated sampling noise could explain observed deltas; the general region-first hypothesis is not disproven | Verified case scores, ties, paired and cluster intervals |
| G1 oracle information is useful under some procedure (O) | 58/70 versus 32/70 recall, approximately 12/58 versus 15/58 FPs | Geometry, BF16/NF4 and teacher-forcing differences jointly explain the gap | Matched-BF16 intervention contrasts in DSO2-P1 |
| Target geometry predicts class descriptively (O/A) | 24/25 multi-region negatives | Legitimate patch complexity differs by class; model may ignore multiplicity | Train-only grouped baseline, per-class margins, randomized position control |
| Missing context is plausible (D/H) | Prior audit: withheld definitions in 36–44% of findings; insertion-point localization common | Many excerpts are still sufficient; keyword heuristic is not semantic adjudication | Qualified sufficiency review and relevant/irrelevant context intervention |
| Supervision quality is questionable, residual label error unknown (D/H) | Advisory-title evidence, template negatives, post-fix dominance; X1 deferred | Shallow evidence can coexist with correct labels and useful classification | Independent blinded review; no automatic relabeling |
| Numerical representation matters (D) | F0 reported decision flips | Small near-boundary shifts need not explain large rank gaps | Archived NF4/BF16 paired replay and controlled oracle inference |
| Additional region tokens dilute normalized decision coefficient (code-verified) | Per-example weighted-mean loss, coefficient 10/(N+9) | Coefficient is not gradient magnitude; useful region gradients may compensate | Frozen token receipt coefficients; controlled objective intervention only after approval |
| Foundation is the bottleneck (H, unestablished) | Weak X-F zero-shot AUC | E2 gains show learnable task signal; prompt/interface/context may dominate | Matched small foundation probe; no large download now |
| Current metrics establish ordinary-code usefulness (unsupported) | Balanced enriched benchmark metrics | Low prevalence makes false alerts dominant | Independently reviewed ordinary-code population and operating-point confirmation |

No local automatic statistic establishes exploitability, missing knowledge, causal reasoning failure or semantic label correctness. The diagnostic makes the available evidence inspectable and narrows which interventions are worth paying for.


## AWS CPU evidence received for DSO2-P1 (2026-12-03)

These are measurements in the delivered aggregate above, not new GPU results. The owner-run diagnostic reports **164 verified, 428 rejected with KeyError, two missing** checks. Rejections break down as 398 historical score checks, four precision checks and 26 generated/calibrated checks. They do not invalidate the eight independently verified matched evaluations. The systematic reader defect is documented in the P1 review below; re-reading the actual historical files on AWS remains necessary to determine how many pass the corrected reader.

| Observation | Measured scope | Interpretation / strongest alternative |
|---|---|---|
| G1 oracle recall 88.57% / 82.86%, oracle FPR 24.14% / 20.69% at steps 200 / 340 | Reconciled checkpoint and final training logs; NF4 target-prefix three-token decisions | An oracle signal exists under that procedure; it is not a matched BF16 localization effect. |
| Autonomous generated recall 44.29% / 45.71% | BF16 validation generated responses | Requires P1's identical score procedure before attributing the gap to regions. |
| 24 of 25 multi-region validation targets are negative | Findings: 69 single/1 double; negatives: 34 single/24 multiple; abstain: 18 single | Concrete class-correlated annotation geometry; model exploitation remains unproven. |
| Geometry Naive Bayes validation accuracy 53.42% | Training-fitted diagnostic probe, as owner reported | Cheap geometry contains some label signal; not an estimate of G1's reliance on it. |
| Within-finding overlap/correctness Pearson r = 0.1088 / 0.1136 | Validation, steps 200 / 340 | Weak positive association; selected/ambiguous targets, limited sample size and downstream errors can mask causal location value. |
| Decision-loss share, E2 → G1: finding 0.16030 → 0.12340; negative 0.22354 → 0.14046; abstain 0.20028 → 0.14725 | Frozen reduced training token audit, nominal weight 10 | Objective coefficients change with extra supervised tokens, especially negatives. This is not a measurement of gradient norms or proof of a performance cause. |
| 77% title-like evidence, 9.43% mentions a code identifier, 36.2% references withheld definitions | Original real training findings, reported CPU text heuristics | A semantic/context hypothesis, not proof that labels are wrong or that naming identifiers improves learning. |
| Historical uncalibrated F1 step 200 recall 51.33% vs E2 41.59%; FPR 18.18% vs 15.15% | Development generated metrics supplied by owner and included in historical evidence review | A meaningful intermediate recall/FPR tradeoff. It is not a same-FPR gain or a successful adoption outcome. |

At that earlier CPU-review stage, P1 was implemented for separately approved inference; no P1 results were then available. That status is superseded by the completed owner-run pilot below. Its original receipt, data hashes and historical protocols remain unchanged.

## Completed P1 and P2 context investigation

The owner supplied the completed P1 aggregate: **1,280 observations, 100% score coverage**. [DSO2_P1_RESULTS.md](DSO2_P1_RESULTS.md) records its source digest, complete condition metrics, paired intervals, runtime and limitations. This is inspection of the supplied aggregate, not a new local replay of private AWS observations. A discovered documentation error is disclosed there: executed pair ordering uses `finding - no_finding`, whereas old protocol prose stated `finding - max(no_finding, abstain)`. No historical score or success criterion is rewritten to conceal that discrepancy.

| Observation | Evidence status | Interpretation / strongest alternative |
|---|---|---|
| Primary oracle-minus-geometry ordering +8.33 points, paired 95% CI [-4.17, +25.00] | Measured, supplied P1 aggregate | Target location may add useful information; the location-specific contrast remains inconclusive and cannot establish causality. |
| Static ordering 33.33% at both steps; FPR 50% at 200 and 62.50% at 340 | Measured, supplied P1 aggregate | This independent region heuristic is not viable as an improvement. It does not disprove every localization or static-analysis method. |
| Random regions: step-200 recall 83.33%, FPR 84.72%, ordering 50% | Measured, supplied P1 aggregate | Predominantly increased finding propensity, not improved vulnerable/corrected discrimination. |
| Relevant missing context could help original E2 | Hypothesis, not a P1 finding | Extra code can also distract, change answerability or act as a source shortcut; an irrelevant length-matched arm is necessary. |
| Existing exports omit some definition bodies | Data-construction/code finding; actual recoverable counts require AWS preflight | Existing signatures/imports are already visible baseline information. Rephrasing them does not create semantic context. |
| Exact same-file source can be read under verified existing scope | Conditional engineering/governance conclusion | Requires the approved repository, committed excerpt revision/path and matching actual license bytes; absent cached objects or proof are blockers. No new source acquisition is authorized. |

The owner selected **original full-cohort E2 step 200**, unchanged BF16 scoring and original calibration for P2; the reduced E2 control is not substituted. [DSO2_P2_PROTOCOL.md](DSO2_P2_PROTOCOL.md) freezes the three conditions, 64-case selection, 1,024 added-token ceiling, 4,096 operational input limit, missing-data handling, paired gates and two-hour shared budget. P2 has no measured outcome yet. Generated strict recall is unmeasured in its initial score-only implementation.

The single next action is the AWS CPU preflight in [GPU_RUNBOOK.md](GPU_RUNBOOK.md), section 26. It determines real authorized context availability and runtime feasibility before separate GPU approval. G1 is preserved without further tuning of the tested region policy; G0, G2, G1 seed 2 and new training remain suspended. A conditional Garden v7 semantic-supervision plan exists, but no new labels, approvals or training targets have been produced.

## P2 CPU outcome and v7 disposition — 2026-12-03

Owner-supplied real AWS preflight: 21/22 gates verified; all 146 historical validation
score rows lacked the legacy-optional source field, with no conflicts. All 64 original
tokenization checks and the isolation/parser probe passed. Only 14/64 cases had usable
independent context and token-matched controls: finding 5/24, negative 5/24, abstention
4/16. Forty-nine lacked an independent definition; one failed parsing. This fails
52/64 overall coverage and binary-class coverage. No P2 GPU observation exists.

The original same-file-callee P2 policy is suspended, not retuned. The result establishes
insufficient coverage under that policy, not the uselessness of semantic context.
The next authorized work is CPU-only Garden v7 semantic-supervision preparation;
[the consolidated evidence record](GARDEN_V7_EVIDENCE.md) reconciles earlier documents
and the supplied aggregate artifacts. Qualified semantic review, protocol freeze and
any GPU work remain pending. Historical experiments and adoption criteria are unchanged.
