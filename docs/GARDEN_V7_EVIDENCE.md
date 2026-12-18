# Garden v7: historical evidence register

Status: research reconstruction, 2026-12-03. Baseline reviewed: `6ab87c7aebe142e780daab469f62db8b9680613f`, branch `research/dso1-g1-preflight`. This document changes no historical gate, approved dataset, label, split, training contract or execution authorization.

**The reference remains original full-cohort E2, seed 1234, step 200, calibrated.** G1 failed its original adoption criteria. P1 did not establish the proposed region mechanism. The owner's new P2 CPU evidence fails the frozen context-coverage gate: **14/64 available versus 52/64 required**, with only 5/24 in each binary class versus 20/24 required. P2 is **SUSPENDED**, with no GPU run and no measured P2 effect. An extension of that old protocol is not the next experiment.

The evidence supports redesigning the semantic unit, context provenance and supervision before another training proposal. It does **not** establish a foundation-model ceiling, a general failure of reasoning, a causal benefit of removing patch/evidence supervision, or a causal benefit of supplying context. The distinction between those statements is the central constraint on v7.

## 1. Evidence status and inspected sources

The register uses these statuses; a result can have more than one where, for example, an arithmetic derivation uses a supplied aggregate.

| Status | Meaning here |
|---|---|
| **Inspected** | Read directly in committed code, metadata, history or the named supplied document. This establishes what that source says or implements. |
| **Recomputed** | Arithmetic, structural parsing or manifest counts independently calculated from available bytes. It does not imply replay of private model execution. |
| **Supplied** | Owner report or supplied aggregate of an execution outside this workspace. The report can be inspected without independently verifying its private source artifacts. |
| **Heuristic** | A mechanically defined proxy; its output is not independent semantic adjudication. |
| **Hypothesis** | A plausible explanation or proposed intervention not established by the comparison. |
| **Unknown / not run** | Required evidence is absent, incomplete, unverified, or the experiment was not performed. |

No private AWS source excerpts, full training materialization, model weights, raw predictions, private per-case P1 observations or new P2 preflight receipts were inspected in this reconstruction. No protected final/holdout export was opened. Repository code and documents, committed manifests, git history, supplied aggregate JSON and the following documents were inspected.

| ID | Source and read scope | Evidentiary use |
|---|---|---|
| S1 | [Garden v1](SENTINEL_GARDEN.md), [v2](GARDEN_V2.md), [v3](GARDEN_V3.md), [v4](GARDEN_V4.md), [v5](GARDEN_V5.md), [v6](GARDEN_V6.md); relevant documents read in full | Historical extraction, acceptance, approval, role and dataset contracts; retrospective prose is not execution proof. |
| S2 | [TO1](TRAINING_OPTIMIZATION_V1.md), [TO2](TRAINING_OPTIMIZATION_V2.md), read in full; [evaluation contract](EVALUATION.md), relevant rule sections | Selection, calibration, original experiment gates and reported outcomes. |
| S3 | [DSO1 analysis](DSO1_ANALYSIS.md), [audit](DSO1_AUDIT.md), [G1 protocol](DSO1_G1_PROTOCOL.md), read in full | Revised causal questions, X-series conditions and frozen G1 comparison. |
| S4 | [DSO2 evidence](DSO2_EVIDENCE.md), [review](DSO2_REVIEW.md), [roadmap](DSO2_ROADMAP.md), [literature](DSO2_LITERATURE.md); relevant completed-result and decision sections inspected | Archive findings, historical distinctions and pilot proposals. Literature is motivation, not validation of Garden labels. |
| S5 | [P1 protocol](DSO2_P1_PROTOCOL.md), [P1 results](DSO2_P1_RESULTS.md), read in full; supplied [P1 aggregate](https://chatgpt.com/library?file_id=libfile_59290d4df59881918c5586f70155bee1&account_id=personal), all 1,214 text lines read | Completed P1 aggregate and implementation discrepancy. Aggregate SHA-256 `afeb9cfc7a9b5c8bc49f7151bfe7e1fbe21a67ec4c01fea854ef0c22184de265`. |
| S6 | [P2 protocol](DSO2_P2_PROTOCOL.md), [compatibility](DSO2_P2_COMPATIBILITY.md), [review](DSO2_P2_REVIEW.md), read in full; owner's new empirical P2 evidence in the present assignment | Old design versus new failed feasibility result. The new owner evidence supersedes prose presenting P2 preflight as still pending. |
| S7 | [DSO2 aggregate](https://chatgpt.com/library?file_id=libfile_a3c87ee8979c819192440e348a122fa2&account_id=personal), entire 5,042,622-byte JSON machine-parsed; relevant aggregates inspected, not every per-record line manually read | SHA-256 `9312bcfc98d81ef764f5e3ba5ac5d0fbdf0336bb4e1d76caa7227067f66213f9`. A supplied aggregate, not independent AWS replay. |
| S8 | [Gesamtmasterplan v2.6](https://chatgpt.com/library?file_id=libfile_a1cb7a9314b48191b54f21676794aef0&account_id=personal), all 1,080 extracted text lines / 21 pages; [Ergebnisbericht v1.3](https://chatgpt.com/library?file_id=libfile_a2f62f7317f48191a931d1a9c698851b&account_id=personal), all 1,654 lines / 30 pages including appended older versions; [Handoff v2.6](https://chatgpt.com/library?file_id=libfile_8dd06546c35c8191b15347488d9dba86&account_id=personal), all 144 lines | Fully read historical owner-facing accounts. Later frontmatter supersedes older appended status, while original outcomes and criteria remain historical evidence. |
| S9 | [Current assignment](https://chatgpt.com/library?file_id=libfile_96e04993090481919914831cc6ad4a07&account_id=personal) and binding owner evidence supplied with it | New P2 status, v7 research-only scope, prohibitions and required semantic redesign. |

All repository references are to the reviewed baseline unless explicitly described as a historical commit. Links to original protocols preserve details omitted from this register; the register does not redefine their criteria.

## 2. Metric taxonomy: denominators must remain explicit

| Measurement | Definition / denominator | What it does not measure |
|---|---|---|
| Generated finding recall | Correct `finding` decisions / all historically positive cases; E2 47/113 = 41.59% | Correct CWE, location, evidence, patch or exploitation semantics. |
| Binary precision | TP/(TP+FP) over finding/no-finding labels; E2 47/62 = 75.81% | Predictions on historically abstention-labelled cases are not silently certified false positives. |
| Generated FPR | Finding predictions / all historical negative cases; E2 15/99 = 15.15% | Universal safety of corrected code; abstaining on a negative is not a true negative decision. |
| Generated strict recall | Correct finding decision **and** required CWE **and** required location / all positives; E2 16/113 = 14.16% | Truth of free-text evidence, semantic explanation or functional patch success. |
| Conditional strict hit rate | Same strict hits / true-positive finding decisions; E2 16/47 = 34.04% | Overall strict recall. These percentages must never be substituted. |
| Conditional CWE / localization | E2 CWE 22/47 = 46.81%; location 30/47 = 63.83% among generated true positives | Unconditional recall of those fields. |
| Three-way decision accuracy | Correct finding, no-finding and abstain decisions / all cases; E2 144/239 = 60.25% | Binary-only accuracy or usefulness under deployment prevalence. |
| Global ROC-AUC | Pairwise ranking across all positive-negative combinations, ties half | Calibration, generated answer validity, within-fix discrimination alone. |
| Cross-pair AUC | Global comparisons excluding true vulnerable/fixed twins | Exact matched-twin ordering. |
| Matched-pair AUC | Average win/tie-half/loss on verified twins | Strict twin win rate; half-credit for ties changes the quantity. |
| Strict pair ordering | Positive margin strictly above its corrected twin's margin / all scheduled complete pairs; ties fail | Generated strict recall, correct binary classifications, CWE or localization. |
| Binary-discriminated pairs | Both vulnerable and fixed decisions correct at a declared operating point | Threshold-free ranking; gain can come from threshold movement. |
| Region IoU | Intersection/union of generated and bound target line sets; coverage and missing regions explicit | Security relevance or generated strict location correctness. |
| Plateau AUC | Historical predefined checkpoint-average statistic within the declared late-run window | A selected checkpoint's AUC or a new independent test set. |
| Coverage | Available observations or usable joint context / all frozen scheduled cases | Correctness on covered cases or benefit of context. |
| Supervised token share / example share | Respectively tokens / all supervised tokens, or tasks / all tasks | Gradient share, causal training influence or effective example difficulty. |

The executed score margin is `log p(finding) - log p(no_finding)`, with each exported log probability rounded to six decimals. Adding a constant finding bias changes decisions but not ordering or AUC. An argmax over three decision tokens, a global-vocabulary next-token argmax, and a valid fully generated JSON response are three different events. [Code: `finding_score`](../sentinel/eval/decision_scores.py), S2, S5–S7.

## 3. Dataset lineage: extraction growth is not semantic validation

The counts below are snapshot-specific. `accepted` is technical/quality acceptance; it is not permission to train. Approval is separately recorded. Current committed-manifest accepted/approved counts were recomputed locally; historical candidate/task counts are supplied in S1/S8.

| Stage | Intended change and actual construction | Recorded outcome and controls | What this establishes / does not establish |
|---|---|---|---|
| Garden v1 | Provenance-first, default-deny extraction: exact fix commit/first parent, one changed function, advisory CWE/evidence, paired post-fix negative, caller with withheld callee for abstention. | 4,830 candidates; 2,773 built; 2,309 accepted = 1,047 finding / 954 negative / 308 abstain; 941 pairs. Roles: 1,724 train, 191 validation, 235 holdout, 159 quarantine. Current snapshot has zero training-approved v1 records. | Establishes mechanically bound origin and extraction rules, not independently adjudicated vulnerability/safety or semantic sufficiency. |
| Garden v2 | Raise advisory cap 4→20; narrowly allow configuration-gated helper/member additions; ignore version-only hunks and exclude tooling. One-function core remains. | 6,623 candidates; 3,971 built; 3,226 accepted = 1,476/1,307/443; 1,278 pairs. Contemporary prose said no approvals yet; current manifest later contains 1,297 approvals (1,177 train + 120 validation). | More extractable records under the rule. The current approval snapshot must not be retroactively assigned to the original build date. |
| Garden v3 | Multiple candidate commits only when one runtime change is defensible, or identical positional edits permit deterministic earliest selection. | 7,751 candidates; 4,200 built; 3,427 accepted. 100/1,128 newly considered advisories yielded examples. Approved 1,464: 1,331 train (605/555/171), 133 validation (63/54/16); 540 + 54 patches; 1,871 train tasks / 187 validation tasks; 533 repositories. | Expansion and authorization, with an explicit refusal to guess among ambiguous fixes. Synthetic performance does not validate real-source transfer. |
| Garden v4 | Permit 2–3 functions in one file with ≤60 changed lines; contiguous first-parent fix chains; generalized callee notes to remove an abstention-only phrase; cross-version leakage checks and frozen roles. Combined-site heuristic initially chose most-changed site. | Same 7,751 candidates; 5,065 built; 4,047 accepted; 1,524 approved; 1,382 detection + 561 patches = 1,943 train tasks; 142 validation detections + 58 patches. | Changes extraction and surface cues. No separately observed v4 model experiment establishes a performance effect. |
| Garden v5 | Resolve PRs, raise cap to 40, require evidence-supported unique primary site, remove revealing fix/security comments, improve caller notes; defended-sibling candidates remain a separate review question. | 8,727 candidates; 4,831 built; 3,898 accepted; 338 combined fixes removed. After approval: 1,741 approved = 1,600 train + 141 validation; 649 train patches; **2,249 train tasks**; 85 approved repositories in that step. | Better-defined extraction is not independent semantic certification. Stale pre-approval prose saying the authorized set did not grow must not override this later approval snapshot. |
| Garden v6 | Add MoreFixes and CodeQL; cross-source later-fix audit of old corrected negatives; preserve approval/license/role constraints. | 10,299 candidates + 185 tool units; 6,224 built; 5,055 accepted; 2,170 approved = 2,024 train + 146 validation; 734 train + 58 validation patches; **2,758 train tasks**, 204 validation tasks; 666 approved repositories, 610 training. | Establishes the authorized v6 inventory. Adding sources and filters did not establish sufficient visible security context or trustworthy semantic rationales. |

V6 train detections are **848 real-source findings + 199 CodeQL findings + 755 negatives + 222 abstentions = 2,024**. All 755 training negatives are post-fix examples; 199 CodeQL findings are unpaired. The 848 real-source findings, 1,047 total findings, 2,024 detections and 2,758 tasks are different denominators. Development is 239 cases (113/99/27), with 92 twins, 93 post-fix and six defended-sibling negatives. Training-validation is 146 (70/58/18), with 58 twins. Final 91 and holdout 452 remain protected. [S1, S7, S8]

The v6 audit refuted **160 old v5 accepted post-fix negatives** through evidence of later fixes and left 24 unverified. That is evidence that “after this fix” was not sufficient as a safety criterion; it is not a measured residual error rate for retained v6 labels. The 151 heuristic negatives / 147-package independent-review queue was not completed. MoreFixes contributes 8/146 validation cases (5.48%) versus 87/239 development cases (36.40%): split/source composition can materially affect pooled comparisons. [S1, S3]

Historical surface classifiers fell from approximately 69% three-class accuracy on v3 to 49.7% on v5, but the cohorts changed. This identifies exploitable dataset surfaces in those diagnostic tasks; it does not show that the trained model used a particular shortcut or that the extraction change caused better security reasoning. [S1, S3]

## 4. Identity and reference policy

| Object | Frozen identity / distinction |
|---|---|
| Foundation | `ornith-ai/Ornith-1.5-9B@489cb97981b8654bcfcf30ce1f94ed1b62e07b53`; 8,953,803,264 text parameters. |
| Original v6 data | SHA-256 `51ab4c9d54ea8139311877533a9aadf8b831ce4e70337279effa16cef7a12e9a`. |
| Committed v6 manifest | SHA-256 `ca7b9cd43c4c99515ecf269d842cb99d4a5f1ab39de3a436eb38febc41ffee54`. |
| Original E2 | [Decision-weight-10 config](../configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml), full 2,758-task cohort, seed 1234, step 200; adapter `runs/train/qsa-qlora-ornith15-9b-v6-to1-decision_w10/checkpoints/step-000200/adapter`. Original matching validation calibration retained. |
| Common training settings | Fresh LoRA, NF4 double quantization / BF16, rank/alpha/dropout 16/32/0.05, LR 1e-4 unless an arm changes it, two epochs, micro-batch 1, accumulation 16, clip 1, cosine, 3% warmup, 4,096 tokens. Canonical evaluation is unquantized BF16. |
| Calibration | Validation-only 146 cases; maximum token-level FPR 0.15; maximize recall, then accuracy, then smaller absolute bias. Reported E2 bias approximately −0.1249 is rounded, not an executable replacement for the frozen artifact. |
| Reduced E2 / G1 | New 2,707-task matched cohort and 340-step schedule; distinct receipts, configs, targets and adapters. Neither replaces original E2. Historical G1 layer name `garden-v7-region-v1` is not the new proposed semantic v7. |

The standard v6 config hash `f9a0edf6dc25743b981720392b7c6cfb59c48fcd2ab4aa92c0d312da167d27d4` is **not** the E2 objective-config hash. A dataset identity, config identity, adapter identity and evaluation identity are separate requirements. [S2, S3, S6]

Historical selection rule v1 required reportability and invalid rate ≤2%, then maximum decision accuracy, lower FPR, higher strict recall and earlier checkpoint. Rule v2 additionally required recall ≥30% and FPR ≤20%, with the same tie-breaks. TO1 candidate screening used recall ≥27%, FPR ≤23%, at most eight generated candidates per run. These rules differ from calibration's ≤15% FPR constraint. Release goals remain precision ≥90%, recall ≥80%, FPR ≤10%, strict recall ≥65%, together with validity, functional patch and review requirements. No result below meets that release contract. [S2, S8]

## 5. Training and scoring experiments: original decisions preserved

| ID | Hypothesis, implementation and comparison | Observed outcome | Original decision and interpretation |
|---|---|---|---|
| V3 v0 | Initial 1,871-task training; 234 steps. Select step 200 on the 133-case real dev set under the then-current rule. | 22/63 TP, 8/54 FP, eight strict hits, 16/16 correct abstentions: accuracy 63.2%, recall 34.9%, FPR 14.8%, strict recall 12.7%. Final-step synthetic QuickEval (86 cases) reported recall 100%, strict 81.1%. | Synthetic-to-real gap is observed. Different datasets/checkpoints prevent a causal diagnosis. Old final-step output remains nonreportable. V3 later scored on v6 development (29 TP, eight FP, 11 strict) is another cohort, not this result. |
| V6 standard | Train on full v6, 346 steps, 14 evaluated checkpoints. | No checkpoint meets rule v2. Step 150: 65 TP / 32 FP; step 175: 14 TP / two FP, although validation loss falls 0.39678→0.39355. Epoch boundary is step 173. | Loss is not a sufficient model-selection metric; an operating-point swing is real. No discovered implementation defect explains it, and temporal coincidence with an epoch is not causality. |
| E0 | No new training: score/calibrate existing v6 checkpoints. | Selected step 275 calibrated, bias +0.2501: 37 TP, 17 FP, recall 32.7%, accuracy 54.4%, strict 13/113 = 11.5%. | Calibration gives an eligible reference but does not establish sufficient discrimination. |
| E1 / E4 | Dense-checkpoint baseline / lower-LR baseline proposed in TO1. | **Not run** in the supplied history. | Do not fill these cells with E2 or later F2 results. |
| E2 | Decision token loss weight 10; otherwise original detection+patch objective, dense checkpoints (35), 346 steps. | Full-cohort seed 1234 step 200 calibrated: 47 TP, 66 FN, 15 FP, 78 correct no-finding, six negative abstentions, 19/27 correct abstentions; 16 strict hits; 144/239 accuracy. Historical runtime 2.78 h, peak 18.72 GiB. | Remains the reference, not a released detector. The selected generated greedy/calibrated outputs agree on 238/239 cases; the one changed case is wrong in both, so calibration did not improve this generated result. |
| E3 | Detection-only training, 254 steps; [actual config](../configs/train/qlora_ornith15_9b_v6_to1_detection_only.yaml) omits weight-10 override, so decision weight is 1. | Step 200 calibrated: 34 TP, 14 FP, 79 FN; accuracy 56.1%, recall 30.1%, strict 14/113. Validation recall swings 70%→25.7% from step 160→170; epoch boundary 127. | Confounded patch removal, decision weight, sample stream and step schedule. It does not show that patches are harmful or harmless. |
| F0 precision / averaging | BF16 versus NF4 at fixed E2 steps 160/200/240/330; exact LoRA-delta averaging over specified checkpoints, rank 80 for the composed adapter. | NF4 AUC differences −0.0101/−0.0128/−0.0099/−0.0179; decisions change on 30/44/36/37 of 239 cases (12.6–18.4%). Five averaging candidates do not beat E2. | ≥5% decision-change trigger fires despite AUC changes <0.02; BF16 stays canonical. Exact delta averaging is not answer ensembling, and one unsuccessful averaging scheme does not refute all ensembles. |
| TO2 F1 | Add pair-ranking softplus loss, weight 1, to E2 weight-10 training. Group 734 twins into micro-batches: order and schedule change to 341 steps. | Plateau AUC 0.7339 versus 0.7347 (−0.0008); mean binary-discriminated pairs 32.6111 versus 20.1111. Swing 47.64 versus 38. Best generated step 200 greedy: 58 TP, 18 FP, 55 FN, 18 strict; accuracy 144/239, but only 5/27 correct abstentions versus E2 19/27. | Original D1 required plateau AUC ≥0.7647, mean pair discrimination ≥24.1111, selected accuracy ≥58.3%; first fails, other two pass. Gain <0.01 triggers stop. **Failed**, even though within-pair evidence can be encouraging. |
| TO2 F2 | Original E2 objective with LR 5e-5, 346 steps. | Plateau 0.7097, swing 30.80; best step 120 generated accuracy 56.9%, recall 33.6%, 38 TP, 15 FP, 13 strict. | Required plateau ≥0.7247 and swing ≤26.60 (30% reduction). Both fail; observed swing reduction 18.9%. No adoption. |
| TO2 F3 | Combine pair loss and lower LR only if both preceding gates pass. | **Not run**. | Correctly blocked; cannot be counted as a negative result. |

TO2 D0 originally routed AUC ≤0.80 to F1/F2 and ≥0.85 to calibration investigation; the 0.80–0.85 interval was not specified. Preserve that gap rather than inventing a historical decision. The D1 global-AUC gate was poorly aligned with its pair mechanism: 92 true twin comparisons are only 92/(113×99) = **0.8223%** of global dev comparisons. Improving those twins alone from about 0.65 to perfection would move global AUC only about 0.0029. That explains a design limitation; it does not retroactively pass F1. [S2, S3]

E2's 47 true positives partition into 16 with both correct CWE and line, six with CWE only, 14 with line only and 11 with neither. Its F1 is 0.5371; strict recall is 14.16%, while conditional strict is 34.04%. A v7 claim must identify whether it improves detection, attribution among detections, semantic evidence, or all three. [S7/S8 supplied; ratios recomputed]

## 6. DSO1: what the diagnostics resolved and left open

The original analysis treated some character proportions as if they were token/loss proportions. The audit corrected this: patches are about 60% of supervised tokens but only 734/2,758 = **26.61% of training tasks**. Advisory evidence is about 41% of detection target tokens. Neither statistic measures gradients. In the weight-10 normalized token objective, a decision token's nominal coefficient is `10/(N+9)`; adding `d` supervised region tokens changes it to `10/(N+d+9)`. This is a real objective change, not proof of the cause of G1's outcome. [S3, S7]

| Diagnostic | Identity / controls / gate | Outcome and evidentiary limit |
|---|---|---|
| X0 / X0b | Historical BF16 decision exports; verify case IDs, labels, cohort, checkpoint and representation; distinguish full/cross/matched AUC and threshold-only pair improvements. | Completed in later S8 account: ten score files, five trained arms × two splits; foundation dev reused existing BF16 no-adapter scores and foundation validation newly supplied. E0/E2/F1/F2 share v6 data; E3's task subset and V0's older cohort are expected differences. See table below. |
| X1 independent review | 147 packages; exact hashes and independent qualified labels required. Priority thresholds: ≥20% missed/undecidable from context motivates context work; ≥10% unsafe negatives motivates noise quantification. | Only 115 packages covered by the available attempt: 16 exact, 99 hash mismatches; 32 missing. No completed independent adjudication. No labels changed. Do not silently recreate the sample, hashes or human attestations. |
| X2′ native thinking | 100 train pairs + 58 validation pairs = 316 cases, foundation only. A greedy nonthinking; B sampled thinking (T=.6, p=.95, k=20); C identical sampling without thinking. Positive B>A and B>C, paired balanced-accuracy CI lower bound >0 on train and same validation direction; invalid >5% makes comparison inconclusive. | Initial no-cache run stopped after >20 h; cache fix raised a four-case speed probe 5.60→24.66 tok/s (later 26.39), not a quality-equivalence proof. B partial 37/200 had seven invalid (18.92%), all 4,096-token exhaustion with empty visible answer. Partial, paused, **not completed negative**: seven invalid could still fit a final ≤15/316 limit. |
| Separate bounded-thinking feasibility | 32-case probe, 1,536 reasoning + 384 answer budget; invalid ≤5%, forced termination and reasoning-budget exhaustion each ≤25% required. | Two invalid /32 = 6.25%, 16 forced /32 = 50%; exhaustion gate also failed. Blocks the full protocol, not a general refutation of reasoning or another model. |
| X-S seed sensitivity | Complete original E2 rerun, seed 2; retain full-cohort identity. | Plateau AUC 0.7285 dev / 0.7137 validation; dev difference versus E2 −0.0062. One seed contrast is not a variance estimate or evidence that all smaller differences are noise. |
| X-L half data | 974 detections + 363 patches = 1,337 tasks; actual 168 steps, not the planning approximation ~173. | Plateau 0.7128 dev / 0.7085 validation; dev drop 0.0219. Between the <0.01 weak-scaling and ≥0.03-plus-seed-noise signal bands: inconclusive. Dataset size, exposures and optimization steps change together. |

Supplied fixed-checkpoint X0 results (not plateau values):

| Arm / checkpoint | Global AUC dev / val | Matched AUC dev / val | Strict twin ordering dev / val |
|---|---|---|---|
| Foundation | 0.4827 / 0.5367 | 0.5217 / 0.5776 | 51.09% / 56.90% |
| E0 / 275 | 0.7132 / 0.6766 | 0.8043 / 0.6983 | 75.00% / 65.52% |
| E2 / 200 | 0.7314 / 0.7201 | 0.8424 / 0.8362 | 72/92 = 78.26% / 45/58 = 77.59% |
| E3 / 200 | 0.6931 / 0.7034 | 0.7880 / 0.7328 | 72.83% / 68.97% |
| F1 / 200 | 0.7313 / 0.7399 | 0.8533 / 0.8362 | 76/92 = 82.61% / 47/58 = 81.03% |
| F2 / 120 | 0.6932 / 0.6770 | 0.8152 / 0.7586 | 73.91% / 65.52% |

E2 cross-pair AUC is 0.7305 / 0.7184. X0's threshold-only diagnostic has E2→F1 binary-discriminated gains seven dev / two validation against bounds ten / five: `gain_exceeds_bound=false` on both; `flags_nested=false` on both. Earlier DSO1 audit prose calling the threshold explanation refuted on sparse aggregate evidence is **superseded by this later result**. The result neither proves a pure threshold explanation nor supports a gain beyond the diagnostic bound. Empirical recall at 10% FPR (foundation 14.16%/22.86%, E2 24.78%/21.43%, F1 33.63%/28.57%) is descriptive and is not new operating-point calibration. E2 abstained on 12 development findings, meeting the ≥10 priority trigger. [S3, S8; threshold implementation: `dso1_audit.threshold_shift_check`]

## 7. G1: matched reduced-cohort adoption failed

G1 tested whether producing a visible line region before the decision would improve vulnerable/fixed discrimination while preserving cross-function ranking. Targets are mechanically derived: finding primary spans plus manifest-bound sites, abstention call lines, fixed-side added/replaced executable lines from approved twins. Correctly bound coordinates are not independent proof of security semantics. Inputs remain the same visible code; output order, target content, prefix distribution and normalized decision coefficient change together. This does not isolate output order. [S3; `sentinel/garden/g1_regions.py`]

The full cohort had 31 unresolved training negatives: eight deletion/no-visible-change cases, 21 missing an approved vulnerable sibling and two remaining noise-only cases. The owner authorized a **separate matched reduced cohort**, excluding those 31 negatives plus ten corresponding findings and ten patch tasks: 41 records / 51 tasks removed. Retained: 1,983 detections (1,037 finding / 724 negative / 222 abstain) + 724 patches = 2,707 tasks, 170 steps/epoch, 340 total. Validation (146 + 58 patches) and development (239) stay fixed. Both E2 and G1 use fresh matched adapters and same-seed example order, checked by receipts. [S3, S7]

| Frozen comparison | Supplied outcome | Original gate / conclusion |
|---|---|---|
| Seed 1234, **absolute step 200**, 92 dev + 58 validation pairs | Reduced E2 71/92 + 46/58 = 117/150 (78%); G1 72/92 + 40/58 = 112/150 (74.67%). Difference −3.33 points; paired 95% CI [−10.67, +4.00]; repository sensitivity [−10.12, +3.42]. | Require ≥8-point gain, hence at least 129/150, and paired lower bound >0. **Fails**. CI does not establish statistical inferiority. |
| Cross-pair guard, same primary checkpoint | Dev 0.7354→0.7162 (−0.0192); validation 0.7243→0.7363 (+0.0120). | Loss ≤0.01 on **each** split. Development **fails** independently of pair ordering. |
| Completeness / seeds | Complete primary seed-1234 comparison reported; second seed paused by owner. | Complete scores and both seeds passing required. No adoption; absent second seed is not another failure estimate. |
| Exploratory step 340 | E2 114/150 versus G1 107/150; cross dev 0.7250/0.7065 and validation 0.7131/0.7329. | Exploratory only. Cannot replace step 200 or rescue the frozen gate. |

Original **full-cohort** E2 has 72/92 + 45/58 = 117/150; reduced E2 has 71/92 + 46/58 = the same total. Identical totals do not make those reference objects interchangeable.

G1 oracle-prefix NF4 training telemetry at step 340 reports validation recall 58/70 = 82.86%, FPR 12/58 = 20.69%; autonomous generated BF16 reports recall 32/70 = 45.71%, FPR 15/58 = 25.86%, strict recall 9/70 = 12.86%, invalid 0/146. That contrast changes supplied information, numeric representation and execution procedure. It motivates P1 but cannot quantify a causal region benefit. Region IoU (finding 25.68%, negative 40.44%, abstain 38.89%) is geometric overlap. The observation that 24/25 multiregion validation targets are negative, against 58/146 negatives overall, is a label association, not proof of model exploitation. [S3, S7]

G0 (remove advisory evidence) remains suspended; its original guard was cross-AUC ≥E2−0.01, ordering ≥E2−3 points and no lower strict recall. G2 (G1 plus visible rationale) was conditional on a positive X2′, with cross-AUC gain ≥0.04, paired CI >0, ordering not worse and cost reporting. It remains suspended. Neither is silently authorized by the new v7 question. [S3, S8]

## 8. P1: region geometry was feasible, the primary mechanism remained inconclusive

P1 reused the G1 adapter and frozen 64-case validation subset (24 twin pairs + 16 abstentions), step 200 primary and step 340 exploratory. Six conditions supplied autonomous, oracle, random, geometry-matched random, static-proposer or whole-function regions. Random conditions used three draws; deterministic conditions one. There were 1,280 observations but only **64 unique cases**, 640 observations per checkpoint. Repeated draws are not independent cases. All conditions used BF16 single-token `generate` after the actual/canonical prefix; they did not measure complete generated security answers. [S5]

| Step-200 arm | Finding recall | FPR | Abstention recall | Strict twin ordering |
|---|---:|---:|---:|---:|
| Autonomous | 50.00% | 20.83% | 56.25% | 62.50% |
| Oracle | 70.83% | 20.83% | 100.00% | 75.00% |
| Random, three draws | 83.33% | 84.72% | 8.33% | 50.00% |
| Geometry-matched random, three draws | 87.50% | 54.17% | 18.75% | 66.67% |
| Static proposer | 62.50% | 50.00% | 12.50% | 33.33% |
| Whole function | 37.50% | 25.00% | 25.00% | 58.33% |

The primary oracle-minus-geometry strict-ordering contrast was +8.33 points, paired CI [−4.17, +25.00], repository-cluster sensitivity [−8.00, +26.09]. Step 340 was +12.50 points, CI [−4.17, +29.17], exploratory. Neither interval establishes the proposed advantage. Static-minus-autonomous at step 200 was −29.17 points, CI [−50.00, −8.33], but this is a secondary descriptive comparison without multiplicity adjustment. It justifies no further tuning of that proposer, not a universal conclusion about static analysis. [S5]

All scored cases passed the score/global-next-token check; this establishes score coverage, not valid complete answers. The static-only proposer scored 29.69% three-way accuracy, 25% recall, 25% FPR, no no-finding predictions and 81.25% abstention. Region availability is not useful detection. Total recorded backend latency was 437.5006 seconds for 4,422 generated tokens; this is not total wall-clock budget consumption. [S5]

**Metric discrepancy retained:** written P1 material proposed finding minus the maximum alternative, but the executed aggregation calls `finding_score`, i.e. finding minus no-finding, after six-decimal log-probability rounding, averaging draw margins within case. The completed result must be described under the executed definition. Selecting the more favorable formula afterwards would be a new analysis. Private raw observations needed to recompute the alternative were not available here. Owner execution commit: `b6600ba6005927a688e630af84c46f384ce25291`; plan SHA-256 `88bca2cc4a1168b96c8b34d808201f42459e550cf315518ba843e5097669b560`. [S5; `sentinel/eval/dso2_p1_protocol.py`]

## 9. P2: empirical coverage failure, no inference result

The old P2 proposal would compare original E2 input, extra relevant same-file callee context, and equal-language/token irrelevant context drawn from another training group. It required the **original full-cohort calibrated E2 step 200**, not reduced E2 or G1. The scorer was a single `HFDecisionScorer` forward pass with `use_cache=False` in every condition, not P1's generation path. Original calibration would remain unchanged. The frozen design was 64 cases × three conditions = 192 scores, at most 1,024 added tokens, 4,096 total input/prefix/decision tokens, and a shared two-hour cumulative budget. No generated CWE, location, strict recall or evidence-quality result was scheduled. [S6]

| Preflight item | New owner-supplied result | Consequence |
|---|---|---|
| Historical/runtime compatibility | 21/22 gates verified; 146 historical validation rows lack `source`; no conflicting source values | Missing metadata remains explicit; no fabricated historical field. This is not a completed 22/22 pass. |
| Original tokenization | 64/64 original cases pass | Original inputs are usable; additional semantic information is a separate question. |
| Isolation / parser | Passed | Mechanical isolation and parsing readiness do not establish semantic relevance or call resolution. |
| Joint relevant + matched-control context | **14/64 = 21.875%** | Required 52/64; short by 38. Overall feasibility fails. |
| Finding coverage | **5/24 = 20.83%** | Required 20/24; short by 15. |
| Negative coverage | **5/24 = 20.83%** | Required 20/24; short by 15. |
| Abstention coverage | **4/16 = 25.00%** | Reported separately; cannot replace either binary-class gate. |
| Noncoverage | 49 cases without an independent additional definition; one parse failure | Account for remaining 50/64, not model errors. |
| GPU / effect | **No GPU run; P2 SUSPENDED** | No causal context-benefit estimate and no negative model-quality result. Do not continue or extend the old protocol. |

Implemented retrieval was restricted to direct same-file standalone named callees, with verified exact approved repository/revision/path/license and commit→tree→blob binding. It did not resolve cross-file calls, methods, dynamic dispatch, aliases, new caller context or general data/control-flow facts. Existing signatures/imports or duplicated excerpt text do not constitute newly recovered definitions. A security-relevant unit may exceed this extraction primitive; the observed coverage makes that limitation concrete. [S6, S9]

The original P2 advancement criteria remain historical: against **each** control, recall +≥10 points and observed FPR +≤2 points; paired recall CI lower bounds >0; all 192 scores and the complete design for affirmative advancement. With 24 findings, ≥three net new TPs (12.5 points) are needed; with 24 negatives, no net extra FP is permitted. These gates were never reached. A coverage failure does not falsify semantic context, and an 80%-coverage permission to diagnose would not have permitted complete-case deletion to claim success. [S6]

## 10. DSO2 supervision findings: observed proxies and open causal explanations

These are supplied DSO2 aggregate measurements over the frozen authorized v6 inventory, with arithmetic checked locally. Their **semantic interpretation remains heuristic**. Relevant implementation: `evidence_profile` and pair diagnostics in [`dso1_audit.py`](../sentinel/eval/dso1_audit.py).

| Observation | Denominator / definition | What it supports | What it does not establish |
|---|---|---|---|
| 653 title-like evidence strings | 653/848 real-source train findings = 77.00%. Implemented heuristic: ≤12 words and does not end in a period. | Many targets resemble short advisory titles. | Falsehood of every such target, or a qualified semantic audit. “Contains no full stop” is not the precise implemented condition. |
| 719 package-name matches | 719/848 = 84.79%; package whole-word overlap | Heavy package-name presence in evidence. | Model reliance on the name or leakage into an independently held-out deployment. |
| 80 code-identifier matches | 80/848 = 9.43%; shared camelCase/snake_case or backticked source substring; plain lowercase identifiers excluded | Low overlap under a particular lexical probe. | Only 9.43% semantically grounded evidence; this is not an exhaustive identifier/behavior detector. |
| 307 finding contexts mention withheld definitions | 307/848 = 36.20% | A substantial visible-context limitation worth qualified review. | Exactly 36.20% impossible cases; the visible code could still suffice in some. |
| 647 corrected excerpts longer | 647/734 twin pairs = 88.15%; code **character length**, not necessarily line count | A strong paired surface asymmetry. | Proof the model uses length or that the added code is a security guard. |
| 216 small semantic deltas | 216/734 = 29.43%; ≤2 changed semantic lines under language-aware comment/noise stripping | Many pairs have small changes under that heuristic. | Small semantic effect, correct causal localization or a trustworthy counterexample. |
| 195 only-addition pairs | 195/734 = 26.57% | A useful pairing stratum for audit. | That vulnerable/fixed distinctions are reducible to presence/absence of extra lines. |
| 146 context-different pairs | 146/734 = 19.89% | Twin inputs are not universally a pure isolated source edit. | A causal explanation of measured model differences. |
| 755 post-fix negatives; 199 unpaired CodeQL findings | All training negatives and a separate tool-derived positive stratum | Negative provenance and pair coverage need explicit strata. | Post-fix implies universally safe, or tool finding equals independently confirmed vulnerability. |
| About 60% patch target tokens | Token fraction, versus 26.61% task fraction | Long patch outputs dominate token volume. | Gradient dominance or benefit of removing patch training. |
| 221/222 train abstentions have withheld definitions | 99.55%; validation 18/18 | The abstention construction intentionally hides facts. | Persisting old abstention labels after adding those facts is necessarily correct. |

Validation differs: among 70 real-source findings, 58 title-like / 51 package-name / eight identifier-overlap / 22 withheld-definition cases; among 58 pairs, 49 corrected-longer / 17 small-delta / 14 only-addition cases. Small strata and different source composition prevent casual train-to-validation generalization. [S7]

The supplied reduced-cohort token audit reports mean decision coefficients falling from 0.16030→0.12340 for findings, 0.22354→0.14046 for negatives and 0.20028→0.14725 for abstentions under G1. This verifies an objective-normalization difference. It does not measure gradient magnitudes or prove why G1 failed. [S7]

## 11. Provenance contradictions and version-aware reconciliation

1. **Historical score schema did not gain a version bump when `source` appeared.** Inspected historical `decision_scores.py` at `be9d6d228b6e90e9f757189deab238f9f94499a3` exports the older nine-field rows without `source`; `874e815137ec586a931b19ed865875908bb27129` adds row `source` and summary `by_source`. Therefore a missing old field is not a contradiction. It remains missing, and source comparisons need independently bound case metadata. This supports interpreting the new P2 146-row blocker accurately, not pretending the original file carried more provenance than it did.
2. **DSO2's broad historical archive is not all independently verified.** Its checks count 164 verified, 428 rejected and two missing; 398 historical score rejections, four precision and 26 generated/calibration rejections include schema/layout problems. All eight matched scores at four checkpoints are verified in the supplied audit. Rejected historical compatibility checks do not automatically invalidate those separate matched comparisons. Conversely, 21/22 new P2 checks does not resolve every old archive item.
3. **Known numbers do not prove an artifact's calibration identity.** DSO2 `historical_generated["generated/E2/file-3"]` records step 200 with `calibrated:false`, while its 47 TP / 15 FP / 16 strict hits match the known E2 headline counts. The original calibrated reference is supplied by S2/S8 and retained unchanged; this aggregate alone does not independently reproduce its calibration provenance. DSO2's `historical_plateau` entries are incomplete, with null plateau AUC, so the historical plateau values above remain supplied historical results rather than newly reproduced values.
4. **Matched G1 identity is comparatively strong but bounded.** The supplied archive binds seed 1234, training commit `89e0068a414694de461be34e93af19cf3b4f819a` and evaluation commit `00008f56892ff30f99635ead438d02f94bbcbffc`. That is evidence in a supplied audit, not a claim that this workspace replayed private training.
5. **Threshold and partial-thinking conclusions changed as evidence improved.** Later X0 bound results supersede the earlier categorical threshold-refutation claim. Partial X2′ and the failed bounded feasibility probe must not be relabelled as a completed controlled negative thinking experiment.
6. **P1 written versus executed margin differs; P2 planned versus empirical status differs.** Preserve both facts. Use the actual executed P1 margin to interpret its result; use the owner's new P2 suspension to govern next steps. Neither discrepancy licenses retrospective favorable metric selection.

## 12. Implementation/history anchors

The following inspected commit anchors tie the narrative to changes in the repository. They are provenance pointers, not claims that a commit itself proves a scientific outcome.

| Lineage | Inspected anchors | Material change |
|---|---|---|
| Garden v1–v3 | `c182168`, `455ac9e`, `f240cd2`, `d745215`, `63b1d7d`, `8cd4184`, `db5976b` | Initial pipeline/tree-sitter review, v2 expansion, v3 multi-commit materialization, positional earliest selection, approval/readiness. |
| Garden v4–v6 | `85a6d38`, `0c61521`, `e2e7391`, `5c4a1fa`, `eb3fc35`, `3110132`, `4d1ff59`, `cbf760f`, `9d3dbba`, `63543f6` | Multifunction extraction, evidence-bound primary site, v5 rebuild/approvals, MoreFixes/CodeQL and later-fix audit, source-cap corrections and v6 approvals. |
| TO1 / TO2 | `c79317d`, `872f04a`, `c25d09b`, `ed8e7f1`, `874e815`, `2893375` | Objective/scoring/runner protocol, review, pair and exact-adapter-delta implementation, TO2 gate record. |
| DSO1 | `2fba4c4`, `f8e4ca3`, `3cb57b6`, `c99eb89`, `14362f0`, `3c3020f` | Audit, phase diagnostics, matched AUC/nesting checks, invalid-negative correction, B−C comparisons and cache infrastructure. |
| G1 | `d2bc33d`, `f1d1d97`, `08c0ec5`, `5fc61ea`, `89e0068`, `00008f5`, `1091602` | Fail-closed regions, frozen comparison, human-review path, matched reduction, phase budgets, EOS/exploratory-step handling and outcome archive. |
| DSO2 / P1 / P2 | `c8904ec`, `7461c03`, `403e3f0`, `7168cfd`, `ca409ea`, `b6600ba`, `41bc612`, `e5d8c87`, `ec5b3d6`, `502ca3f`, `6ab87c7` | Diagnostics, calibration execution checks, archive compatibility, P1 freeze/closure, isolated P2 parsing, read-only mount/umask fixes, old TO1 layout support and independent gates. |

Key inspected code paths are [`decision_scores.py`](../sentinel/eval/decision_scores.py) (scoring, rounding, exported source), [`dso1_audit.py`](../sentinel/eval/dso1_audit.py) (evidence heuristics, pair AUC, threshold bounds), [`g1_regions.py`](../sentinel/garden/g1_regions.py) (region derivation), [`dso2_p1_protocol.py`](../sentinel/eval/dso2_p1_protocol.py) (executed margin and draw aggregation) and [`dso2_p2_protocol.py`](../sentinel/eval/dso2_p2_protocol.py) (ceil-based coverage and integer advancement gates). Static implementation inspection does not certify unseen runtime execution.

## 13. Consequences for a distinct semantic v7

| Evidence-backed constraint | Necessary v7 design response | Still an untested hypothesis |
|---|---|---|
| Mechanically traceable labels coexist with weakly grounded evidence and unresolved independent review. | Record separately: provenance, visible facts, security interpretation, reviewer identity, uncertainty and sufficiency of the semantic unit. Never upgrade automated/AI checks to human adjudication. | Richer verified behavioral supervision improves transfer. |
| Same-file standalone-callee retrieval reaches only 14/64 joint-control cases. | Define and inventory the semantic unit before freezing a new experiment: relevant caller/callee, inputs, trust boundaries, guards, state/type facts and missing relationships, within separately authorized source scope. | A broader but bounded semantic unit produces useful context on enough cases. |
| Post-fix negatives and length/context asymmetries can encode artifacts. | Retain weakness scope and independently justify the corrected twin's relevant property; stratify by source, edit geometry and visible context. A successful patch is not universal benignness. | Semantically reviewed twins reduce shortcut reliance. |
| E3 and G1 change multiple training factors simultaneously. | Separate added input information, target-content changes, output ordering, token/objective weighting and pair supervision in genuinely matched comparisons. Preserve the original E2 reference. | Any one of those factors explains the previous plateau. |
| P1's primary interval crosses zero; X2′ is incomplete; P2 never reached inference. | Treat these as specific unresolved/failed-feasibility results, not accumulated proof that all alternative methods fail. Freeze a scientifically distinct question before new observations. | Reasoning, region guidance or context can help under a better-defined intervention. |
| Historical source/schema inconsistencies limit retrospective audit. | Bind each new dataset/view/adapter/evaluation to exact hashes and declared scorer, representation, calibration, coverage and denominator. Preserve missing historical metadata honestly. | Better provenance itself improves model quality; it only improves what can be established. |

The next reviewable deliverable is a CPU-only semantic dataset/sidecar specification and audit plan with explicit unknowns and evidence requirements. It must not be an automatic P2 retry, a continuation of old `garden-v7-region-v1`, a relabelled G1 adoption, or a claim that another GPU run is already warranted. New training, inference, data acquisition or source-scope expansion remains outside this historical reconstruction.

## 14. Real AWS Stage A preflight and annotation handoff (2026-12-05)

Source: owner-supplied `Garden-V7-shareable.json`, version
`garden-v7-cpu-preflight-v1`, clean code commit
`42f18eda5fe6bd4936964df2568ea2ef7ed47101`. The aggregate was inspected directly;
its private sources, candidate files and review cases were **not** available in the
development environment. These are supplied real execution measurements, not a
claim of an independent rerun on AWS.

| Measured result | Interpretation and limit |
|---|---|
| 2,170 governed records, 666 repositories; original data SHA `51ab4c9d54ea8139311877533a9aadf8b831ce4e70337279effa16cef7a12e9a` | Original v6 identity retained; training has 2,024 detection records from 610 repositories. Governance is not semantic adjudication. |
| 77,506 coordinate-bound facts; 1,953 records available, 217 unresolved | Syntactic coverage across train **and** validation. All unresolved reasons are `source_parse_failure_or_limit`; this does not establish semantic insufficiency. |
| 2,962 original tasks pass token checks; maximum total 3,064, maximum response 803 | Original detection/patch tasks only. New reviewed semantic evidence still needs its own token check; zero approved targets is not semantic token readiness. |
| No detected repository/advisory/commit/pair overlap between training and validation | Verified grouping checks, not proof against every form of semantic similarity. |
| 314 approximate near-code pairs with different labels: 293 train/train and 21 validation/validation | Bounded candidate search, explicitly incomplete recall. Ordinary vulnerable/corrected twins can be near-identical; this does not identify 314 defective labels. |
| 83 selected cases, 48 initial and 35 pair additions; 430 strata, no mandatory contradiction cases | The sampler considers both splits. Its actual selected training-only count must be recovered locally; the aggregate does not supply that split count. Ordered-stratum selection is not an unbiased sample of the corpus. |
| Zero qualified semantic training records; zero eligible matched tasks/steps | The training experiment remains blocked by actual semantic review, owner freeze and separate GPU authorization. |
| Four optional-context source-identity refusals | Preserved outside Stage A. No source matching is relaxed and no extra context enters the annotation input. |

The original aggregate's 13.83–34.58 review-hour range is the **planning assumption**
of 10–25 minutes for all 83 potentially mixed-split cases, not observed author/reviewer effort.
It is not the measured cost of a complete independent two-pass procedure.

The focused [annotation procedure](GARDEN_V7_ANNOTATION.md) now extends the existing
draft CLI: verify the original package, prepare only its training cases, seal a
historical-metadata-blind first pass, reconcile against unchanged labels, import
pending claims and measure actual qualified-review/pair yield. It preserves parser
barriers, explicit unknowns, declared prior exposure, unstarted cases and missing
time observations. Private drafts, originals and human attestations remain on AWS.

Independent adversarial AI **software/procedure** review identified and corrected
mutable sampling-policy acceptance, source-free sufficiency declarations, ambiguous
checker independence, missing reconciliation attribution and a hardcoded context
count. It did not evaluate real source annotations and is not qualified human review.

Confirmed: the original CPU infrastructure works on the reported AWS artifacts.
Inference: this supports attempting bounded annotation, not training. Hypothesis:
better semantic evidence can improve security discrimination. Unknown: actual
draft correctness, rejection distribution, complete-pair yield, human review time
and representative cohort size. A source access limitation cannot be filled with
invented annotations; the next action is the local preparation command in the runbook.

## 15. Authorized real-source annotation completed (2026-12-05)

This update supersedes section 14's source-access limitation for **only the 77
selected training cases** that the owner subsequently authorized and uploaded.
It does not grant access to other private material or protected/validation exports.
The packet and 4,260 quote/line/fact bindings were checked, 77 separate first passes
were sealed before label exposure, and 77 exact full-input-hash matches were found
in the unchanged approved training manifest. The sample contains 37 repositories,
32 complete pairs, only Go, and no unresolved parser cases.

Actual outputs: 77 first-pass/reconciliation assessments, 28 proposed semantic
drafts with 112 pending claims, 49 explicitly unchanged candidates, and separate
adversarial AI checks. Reconciliation dispositions are 14 sufficient, 20 conditional,
32 insufficient-context and 11 disputed. These are **AI assessments**, not proof of
14 correct or 11 wrong historical labels. No independently human-approved records
were created. Four pairs have drafts on both sides; no complete pair has both labels
supported by the AI reconciliation. Training remains unready and unauthorized.

The [full annotation record](GARDEN_V7_ANNOTATION_RESULTS.md) retains alternatives,
selection bias, corrections, exposure limits, missing human timing and the practical
qualified-review path. Sources/claims/reviewer records are private; only code-free
aggregates enter this repository. A narrow `pilot import-chatgpt` adapter reuses the
existing governed session/draft/report machinery to bind returned aliases on AWS,
without invented record hashes, stale checker bindings or human attestations. The
actual full AWS import and final qualified semantic token readiness remain pending.

No dataset, historical result, target label, adoption criterion, four optional-context
identity refusals, trained adapter or training authorization has changed.

## 16. Targeted pipeline quality review, 2026-12-05

The [quality follow-up](GARDEN_V7_HARDENING.md) separates reproducible implementation
defects from unproved model-improvement hypotheses. Confirmed fixes cover lexical
sampling starvation, runtime-configuration drift under a stale digest, indirect
clearing of review disputes, typed original-label bindings, versioned syntax facts
and annotation comparisons that previously ignored assumptions/roles.

The new explicit local preparation balances future training draws across available
languages while preserving the original 77-case selection. It reuses the established
annotation workflow with a separate producer-bound manifest. The original packet's
digests and 4,260 source/fact bindings were rechecked without executing or host-parsing
private code; its 28 drafts, 112 claims and 49 keep dispositions are unchanged.

Additional governed Python/JavaScript/TypeScript annotation has higher immediate
information value than unverified corpus expansion. Vul4Py and PatchEval-Verified
are documented as possible future behavioral evidence, with original-source rights,
overlap and oracle quality still unresolved. No new corpus, label, model result or
eligible-cohort count is claimed. Full AWS import and actual future-tranche yield
remain unverified in this environment.
