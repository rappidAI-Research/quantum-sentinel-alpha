# DSO2-P1 final research record

Recorded 2026-12-03. P1 completed; the owner prioritizes **original full-cohort E2 step 200 calibrated** and the P2 semantic-context feasibility audit. Preserve G1 and all P1 artifacts. Do not tune the tested G1 region policy further. G1 seed 2, G0 and G2 remain suspended. No historical adoption criterion changes, new training, protected-data access or automatic merge follow from this record.

## Evidence identity and measurement

The owner supplied the complete code-free `DSO2-P1-shareable.json` (30,483 bytes). The inspected text copy has SHA256 `afeb9cfc7a9b5c8bc49f7151bfe7e1fbe21a67ec4c01fea854ef0c22184de265`. Its frozen-plan digest is `88bca2cc4a1168b96c8b34d808201f42459e550cf315518ba843e5097669b560`; report version is `dso2-p1-region-mechanism-v1`. The owner identifies implementation commit `b6600ba6005927a688e630af84c46f384ce25291`. The aggregate does not itself contain a code-commit field, and this document does not claim independent revalidation of the private AWS observations, adapters or budget ledger.

All **1,280 scheduled observations** completed, with **100% score coverage**, no planned or unexpected missing scores, no recorded stop, and global vocabulary argmax within the three decision tokens on every observation. There are **64 distinct validation cases: 24 complete vulnerable/corrected pairs and 16 abstentions**, not 1,280 independent examples. Each checkpoint has 640 observations: 64 per nonrandom condition and 192 per random condition (three draws per case). Both checkpoints use the same cases and interventions. Step 200 is primary; step 340 is exploratory.

These are uncalibrated **three-token score decisions**, under the same BF16 representation and decision-scoring procedure. They are not complete generated security responses. No generated CWE accuracy, finding localization, evidence validity or generated strict recall was measured. Autonomous runs generate region prefixes and one decision token; forced-region runs generate one decision token. The report states no adoption evaluation.

**Documentation discrepancy, disclosed after execution:** the original [P1 protocol](DSO2_P1_PROTOCOL.md) prose described ordering as `finding − max(no_finding, abstain)`. The executed [P1 summarizer](../sentinel/eval/dso2_p1_protocol.py) actually calls [decision_scores.finding_score](../sentinel/eval/decision_scores.py): `log P(finding) − log P(no_finding)`, with each log probability rounded to six decimals first. Random-draw margins are averaged within each case before pair ordering. This record reports that executed calculation without changing any artifact or recomputing a different primary statistic. The discrepancy limits strict claims of protocol fidelity; it must not be hidden or resolved by choosing whichever margin gives a better result. Three-way decisions still use all three unrounded log probabilities.

For random conditions, recall/FPR/abstention are averages of per-draw decision indicators within each case. Their confusion matrices therefore contain fractional expected counts. Strict ordering is the fraction of pairs whose positive mean margin exceeds the corresponding negative mean margin; ties count as failures. All 24 pairs have scores in each condition. Percentages below are rounded only for display.

## Condition outcomes

| Step | Condition | Recall % | FPR % | Abstention recall % | Strict ordering % | Tied pairs / 24 |
|---|---|---:|---:|---:|---:|---:|
| 200 | Autonomous | 50.00 | 20.83 | 56.25 | 62.50 | 0 |
| 200 | Oracle | 70.83 | 20.83 | 100.00 | 75.00 | 1 |
| 200 | Label-blind random | 83.33 | 84.72 | 8.33 | 50.00 | 1 |
| 200 | Geometry random | 87.50 | 54.17 | 18.75 | 66.67 | 0 |
| 200 | Static proposal | 62.50 | 50.00 | 12.50 | 33.33 | 3 |
| 200 | Whole excerpt | 37.50 | 25.00 | 25.00 | 58.33 | 1 |
| 340 | Autonomous | 54.17 | 25.00 | 62.50 | 66.67 | 3 |
| 340 | Oracle | 70.83 | 16.67 | 100.00 | 79.17 | 2 |
| 340 | Label-blind random | 87.50 | 90.28 | 8.33 | 50.00 | 2 |
| 340 | Geometry random | 86.11 | 52.78 | 14.58 | 66.67 | 0 |
| 340 | Static proposal | 75.00 | 62.50 | 0.00 | 33.33 | 5 |
| 340 | Whole excerpt | 54.17 | 41.67 | 0.00 | 50.00 | 3 |

Oracle and geometry-random conditions are **privileged diagnostics**: both retain target-derived region geometry, and oracle additionally retains verified target locations. Label-blind random and whole excerpt do not receive target regions; source-excerpt length can still correlate with labels. Static proposals were available on all 64 cases. Full proposal coverage does not demonstrate correct localization.

The high random-region recall is accompanied by FPR of 84.72%/90.28% and only 50% strict ordering. It is not improved security capability. The static proposal increases FPR to 50% at step 200 and 62.50% at step 340, while ordering is 33.33% at both. Higher static recall cannot compensate for this failure to distinguish corrected code.

## Paired contrasts and uncertainty

All differences and interval endpoints below are **percentage points**. Intervals are the recorded 2,000-replicate paired bootstrap intervals, seed 1234. Ordering resamples the 24 pairs; repository sensitivity groups those pairs into 23 repositories. Recall/FPR intervals use 24 cases in their respective class; abstention intervals use 16. Three random draws are averaged within case, not treated as independent samples. Secondary and step-340 intervals are descriptive, with **no multiplicity-adjusted significance claims**.

| Step | Contrast (first minus second) | Ordering difference | Paired 95% interval | Repository-cluster 95% interval |
|---|---|---:|---|---|
| 200 | Oracle minus Geometry random **(primary)** | 8.33 | [-4.17, 25.00] | [-8.00, 26.09] |
| 200 | Geometry random minus Label-blind random | 16.67 | [-8.33, 41.67] | [-8.00, 41.67] |
| 200 | Static proposal minus Autonomous | -29.17 | [-50.00, -8.33] | [-52.00, -8.33] |
| 200 | Oracle minus Autonomous | 12.50 | [-8.33, 33.33] | [-8.33, 33.33] |
| 340 | Oracle minus Geometry random | 12.50 | [-4.17, 29.17] | [-4.35, 30.43] |
| 340 | Geometry random minus Label-blind random | 16.67 | [-8.33, 41.67] | [-8.00, 41.67] |
| 340 | Static proposal minus Autonomous | -33.33 | [-54.17, -12.50] | [-56.00, -12.50] |
| 340 | Oracle minus Autonomous | 12.50 | [-12.50, 37.50] | [-13.04, 34.78] |

| Step | Contrast | Recall difference [paired 95%] | FPR difference [paired 95%] | Abstention-recall difference [paired 95%] |
|---|---|---|---|---|
| 200 | Oracle minus Geometry random | -16.67 [-34.72, 0.00] | -33.33 [-48.61, -18.06] | 81.25 [70.83, 89.58] |
| 200 | Geometry random minus Label-blind random | 4.17 [-5.56, 15.28] | -30.56 [-50.00, -11.11] | 10.42 [2.08, 20.83] |
| 200 | Static proposal minus Autonomous | 12.50 [-12.50, 37.50] | 29.17 [8.33, 50.00] | -43.75 [-68.75, -18.75] |
| 200 | Oracle minus Autonomous | 20.83 [0.00, 45.83] | 0.00 [-20.83, 20.83] | 43.75 [18.75, 68.75] |
| 340 | Oracle minus Geometry random | -15.28 [-30.56, -1.39] | -36.11 [-52.78, -20.83] | 85.42 [75.00, 93.75] |
| 340 | Geometry random minus Label-blind random | -1.39 [-9.72, 6.94] | -37.50 [-56.94, -18.06] | 6.25 [-6.25, 16.67] |
| 340 | Static proposal minus Autonomous | 20.83 [0.00, 41.67] | 37.50 [20.83, 58.33] | -62.50 [-87.50, -37.50] |
| 340 | Oracle minus Autonomous | 16.67 [0.00, 37.50] | -8.33 [-29.17, 12.50] | 37.50 [12.50, 62.50] |

The **primary oracle-minus-geometry ordering contrast is +8.33 points, paired 95% CI [−4.17, +25.00]**; repository sensitivity also includes zero. Correct target locations may provide useful information, but a location-specific improvement is not established by this small pilot. Step 340 gives +12.50 points with CI [−4.17, +29.17] and does not resolve that uncertainty. Oracle exceeds autonomous ordering descriptively, but that secondary comparison also changes region geometry and can include serialization differences. It cannot isolate localization alone.

## Complete three-way confusion counts

Each cell lists predictions **finding / no_finding / abstain**. Expected-class denominators are 24 findings, 24 negatives and 16 abstentions. All invalid counts are zero. Random-arm cells are expected counts across the three draws, rounded to two decimals; their original support is unchanged.

| Step | Condition | Expected finding (24) | Expected no_finding (24) | Expected abstain (16) |
|---|---|---|---|---|
| 200 | Autonomous | 12.00 / 9.00 / 3.00 | 5.00 / 18.00 / 1.00 | 4.00 / 3.00 / 9.00 |
| 200 | Oracle | 17.00 / 5.00 / 2.00 | 5.00 / 19.00 / 0.00 | 0.00 / 0.00 / 16.00 |
| 200 | Label-blind random | 20.00 / 3.33 / 0.67 | 20.33 / 3.33 / 0.33 | 13.67 / 1.00 / 1.33 |
| 200 | Geometry random | 21.00 / 1.67 / 1.33 | 13.00 / 11.00 / 0.00 | 12.33 / 0.67 / 3.00 |
| 200 | Static proposal | 15.00 / 8.00 / 1.00 | 12.00 / 12.00 / 0.00 | 9.00 / 5.00 / 2.00 |
| 200 | Whole excerpt | 9.00 / 14.00 / 1.00 | 6.00 / 18.00 / 0.00 | 7.00 / 5.00 / 4.00 |
| 340 | Autonomous | 13.00 / 7.00 / 4.00 | 6.00 / 17.00 / 1.00 | 4.00 / 2.00 / 10.00 |
| 340 | Oracle | 17.00 / 5.00 / 2.00 | 4.00 / 20.00 / 0.00 | 0.00 / 0.00 / 16.00 |
| 340 | Label-blind random | 21.00 / 2.33 / 0.67 | 21.67 / 2.00 / 0.33 | 14.00 / 0.67 / 1.33 |
| 340 | Geometry random | 20.67 / 2.00 / 1.33 | 12.67 / 11.33 / 0.00 | 11.67 / 2.00 / 2.33 |
| 340 | Static proposal | 18.00 / 6.00 / 0.00 | 15.00 / 9.00 / 0.00 | 11.00 / 5.00 / 0.00 |
| 340 | Whole excerpt | 13.00 / 11.00 / 0.00 | 10.00 / 14.00 / 0.00 | 13.00 / 3.00 / 0.00 |

## Static component alone

The visible-call heuristic alone is a screen, not a verifier of findings or safety. On the same 64 cases it reports accuracy 29.69%, precision 50%, recall 25%, FPR 25%, F1 33.33%, abstention recall 81.25%, and finding rate on expected-abstention cases 18.75%. Recorded Wilson 95% intervals for both recall and FPR are [12.0%, 44.9%]. There are no invalid outputs.

| Expected class | Finding | No finding | Abstain |
|---|---:|---:|---:|
| Finding | 6 | 0 | 18 |
| No finding | 6 | 0 | 18 |
| Abstain | 3 | 0 | 13 |

This component supplies no useful standalone discrimination between the matched positive/negative classes in these counts. Its 100% region-proposal coverage must not be conflated with finding coverage, correct regions or a viable hybrid detector.

## Recorded latency and token consumption

These are per-observation backend latency measurements, not end-to-end AWS wall time. The sum derived from recorded counts and means is **437.5006 seconds**; it excludes unrecorded loading, setup, reporting, interruptions and idle time. Total billed time, actual dollar cost and remaining budget cannot be reconstructed from this shareable report. The aggregate contains **4,422 generated tokens**, including autonomous region generation and all one-token decision calls. Forced-prefix tokens are inputs, not generated outputs.

| Step | Condition | Calls | Mean seconds | Median | P90 | Maximum | Recorded generated tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 200 | Autonomous | 64 | 1.8844 | 1.7084 | 2.1592 | 6.2928 | 13.515 |
| 200 | Oracle | 64 | 0.1689 | 0.1297 | 0.2923 | 0.3887 | 5.919 |
| 200 | Label-blind random | 192 | 0.1687 | 0.1290 | 0.2923 | 0.3882 | 5.929 |
| 200 | Geometry random | 192 | 0.1692 | 0.1304 | 0.2924 | 0.3891 | 5.908 |
| 200 | Static proposal | 64 | 0.1688 | 0.1289 | 0.2931 | 0.3868 | 5.924 |
| 200 | Whole excerpt | 64 | 0.1687 | 0.1289 | 0.2926 | 0.3872 | 5.929 |
| 340 | Autonomous | 64 | 1.9109 | 1.7195 | 2.1738 | 6.3251 | 13.410 |
| 340 | Oracle | 64 | 0.1690 | 0.1297 | 0.2941 | 0.3901 | 5.917 |
| 340 | Label-blind random | 192 | 0.1687 | 0.1294 | 0.2937 | 0.3891 | 5.927 |
| 340 | Geometry random | 192 | 0.1693 | 0.1298 | 0.2939 | 0.3906 | 5.908 |
| 340 | Static proposal | 64 | 0.1688 | 0.1285 | 0.2948 | 0.3880 | 5.925 |
| 340 | Whole excerpt | 64 | 0.1687 | 0.1295 | 0.2939 | 0.3884 | 5.928 |

| Step | Condition | Generated tokens min / mean / median / P90 / max | Region-prefix tokens min / mean / median / P90 / max |
|---|---|---|---|
| 200 | Autonomous | 22 / 25.469 / 24 / 24 / 88 | 21 / 24.469 / 23 / 23 / 87 |
| 200 | Oracle | 1 / 1 / 1 / 1 / 1 | 16 / 21.281 / 18 / 30 / 66 |
| 200 | Label-blind random | 1 / 1 / 1 / 1 / 1 | 16 / 17.177 / 17 / 18 / 19 |
| 200 | Geometry random | 1 / 1 / 1 / 1 / 1 | 16 / 21.349 / 18 / 32 / 66 |
| 200 | Static proposal | 1 / 1 / 1 / 1 / 1 | 16 / 21.188 / 17 / 30 / 40 |
| 200 | Whole excerpt | 1 / 1 / 1 / 1 / 1 | 16 / 17.016 / 17 / 18 / 18 |
| 340 | Autonomous | 22 / 25.625 / 24 / 24 / 88 | 21 / 24.625 / 23 / 23 / 87 |
| 340 | Oracle | 1 / 1 / 1 / 1 / 1 | 16 / 21.281 / 18 / 30 / 66 |
| 340 | Label-blind random | 1 / 1 / 1 / 1 / 1 | 16 / 17.177 / 17 / 18 / 19 |
| 340 | Geometry random | 1 / 1 / 1 / 1 / 1 | 16 / 21.349 / 18 / 32 / 66 |
| 340 | Static proposal | 1 / 1 / 1 / 1 / 1 | 16 / 21.188 / 17 / 30 / 40 |
| 340 | Whole excerpt | 1 / 1 / 1 / 1 / 1 | 16 / 17.016 / 17 / 18 / 18 |

The forced-arm tokens/s figures reflect one-token scoring calls with prefill, not sustained autoregressive throughput. They must not be compared directly with the earlier 24.81 tokens/s full-generation benchmark or used as a P2 throughput guarantee.

## Limits, strongest alternatives and disposition

- **Measured:** full score coverage, broad primary uncertainty, weak static discrimination and high random-region false-positive rates under this fixed implementation and subset.
- **Inference:** the tested independent visible-call region policy is not a viable improvement; continuing to tune it on this reused validation subset would risk selection bias. The owner therefore moves to P2, preserving G1 as a research artifact.
- **Hypotheses:** useful privileged location information, label-correlated geometry, sensitivity to arbitrary region prompts, and unresolved downstream semantic limitations can coexist. High oracle recall alone does not distinguish them.
- **Strongest alternatives:** the pilot is small, omits unmatched findings, reuses an already examined validation pool, and tests one weak static heuristic. Failure does not disprove independent localization or static analysis generally. The primary interval allows both no benefit and a practically large location effect. Autonomous/forced serialization can affect secondary contrasts. The documented score-formula discrepancy prevents claiming exact agreement between all prose and executed analysis.
- **Unknown/unmeasured:** independent generalization, generated security-response quality under these interventions, causal use of region geometry, deployment alert burden, end-to-end cost, and whether authorized additional semantic context is obtainable for P2. Aggregate data cannot reproduce every paired statistic independently; private observations remain the authoritative audit source.

Original G1 step-200 adoption remains failed; step 340 remains exploratory and does not select a replacement checkpoint. No G1 adoption claim or historical-result rewrite follows. **Original full-cohort E2 step 200 calibrated remains the standalone reference**, not E2 Reduced. P2 must first establish authorized, genuinely additional semantic context; empty context, reworded original excerpts or privileged fixes are not substitutes.
