# DSO2 evidence record and G1 disposition

The project retains calibrated full-cohort E2 step 200 as its reference. The owner suspended G0, G2 and the second matched G1 seed. The reduced E2 control answers a separate question about the matched cohort.

The owner supplied the AWS results below. Counts marked as inferred use the documented denominators and rounded percentages. The private artifacts have yet to be independently reconciled. The protocol and code references use PR #27 at `00008f56892ff30f99635ead438d02f94bbcbffc`.

## Decision record

| Seed 1234 | E2 reduced | G1 reduced | G1 minus E2 |
|---|---:|---:|---:|
| Step 200, strict ordering across 150 pairs | 117 wins | 112 wins | −5 wins (−3.33 points) |
| Step 200, development cross-pair AUC | 0.7354 | 0.7162 | −0.0192 |
| Step 200, validation cross-pair AUC | 0.7243 | 0.7363 | +0.0120 |
| Step 340, exploratory strict ordering | 114 wins | 107 wins | −7 wins (−4.67 points) |
| Step 340, exploratory development cross-pair AUC | 0.7250 | 0.7065 | −0.0185 |
| Step 340, exploratory validation cross-pair AUC | 0.7131 | 0.7329 | +0.0198 |

At the primary checkpoint, the minimum gain required 12 additional wins over 117. G1 fell 17 short of 129. The development floor was 0.7254 and G1 missed it by 0.0092. Validation cleared its own floor. The two failures independently rule out adoption. A paired confidence interval, tie counts and complete score coverage remain unverified. The observed result alone cannot establish statistical inferiority.

Both seeds must pass under the recorded rule. Even a perfect second seed cannot change adoption. The owner describes the stop as predeclared. The repository documents the two-seed conjunction. The date of any separate advance stopping instruction remains unverified. Record seed 2 as suspended with outcome unknown. Keep step 340 exploratory. [Original gates](DSO1_AUDIT.md#8-revised-dso1-plan) · [Matched protocol](DSO1_G1_PROTOCOL.md)

A net loss of five strict wins permits very different histories. With the same 150 pairs and complete scores, the intersection of 117 and 112 wins lies between 79 and 112. E2 alone could therefore win on 5–38 pairs and G1 alone on 0–33. These bounds concern ordering. A correctly ordered pair can still have two incorrect generated decisions. The paired interval and repository dependence cannot be recovered from these marginal totals.

## Reading the reported oracle gap

The validation split contains 70 positives, 58 negatives and 18 abstention targets. The following reconstruction assumes that both reported recalls use all 70 positives.

| Step 340 validation quantity | Inferred count | Interpretation |
|---|---:|---|
| Oracle recall 82.86% | 58/70 | Training-time decision under the supplied target prefix |
| Autonomous recall 45.71% | 32/70 | 38 positives received another decision |
| Autonomous FPR 25.86% | 15/58 | The remaining 43 include any abstentions on negatives |
| Autonomous precision 68.09% | 32/47 | The scorer omits abstention targets from this denominator |
| Strict recall 12.86% | 9/70 | 9/32 detected positives satisfy both strict conditions |
| Invalid replies 0% | 0/146 | Recorded response validity |

The two recalls differ by 26 net positives, or 37.14 percentage points using integer counts. Between 20 and 32 positives could be correct under both procedures. Consequently 26–38 may be oracle-only and 0–12 autonomous-only. The raw gap conceals disagreement in both directions. A larger positive prediction rate alone can raise recall. The supplied oracle figure lacks its accompanying false-positive rate.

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
| Is the foundation the limiting factor? | The matched arms share Ornith. The project reports X-F completed. Its aligned numerical results were unavailable for this record. | Neither a causal foundation effect nor a comparative license, compute or capability advantage follows from these arms. |

The previous dataset audit describes the full authorized cohort. The matched experiment retained 2,707 training examples after 51 exclusions. Carrying full-cohort percentages over to that subset requires independent evidence. [Earlier analysis §§2–4](DSO1_ANALYSIS.md) · [Garden v6 scope and exclusions](GARDEN_V6.md) · [Matched cohort](DSO1_G1_PROTOCOL.md)

## Literature on measurement validity

These are external findings and methodological precedents. The numerical effects belong to the original studies. This review covers validity, uncertainty and reporting.

| Source | What the authors established or proposed | Consequence for interpretation |
|---|---|---|
| [Ding et al., PrimeVul](https://arxiv.org/abs/2403.18624) | Under their respective benchmark conditions one 7B model scored 68.26 F1 on BigVul and 3.09 on PrimeVul. Several dataset and evaluation properties differ. | Benchmark choice can dominate the observed score. The contrast bundles multiple changes. |
| [Croft, Babar and Kholoosi](https://arxiv.org/abs/2301.05456) | Their audit of four software datasets documented substantial and variable duplication and label problems. | Garden needs its own uncertainty statement. Importing their error rates would be unjustified. |
| [Gururangan et al., NAACL 2018](https://aclanthology.org/N18-2017/) | Human annotation conventions made some language-inference labels predictable from incomplete inputs. | Annotation artifacts are plausible in general. Their presence in Garden remains an open empirical question. |
| [Ailem et al., ACL 2024](https://aclanthology.org/2024.acl-long.560/) | The authors examined sensitivity of aggregate model comparisons to assumptions about the distribution of benchmark prompts. | A result inherits its case mix. Pooling split AUC differences would obscure the opposite directions here. |
| [Vendrow et al., 2025 manuscript](https://arxiv.org/abs/2502.03461) | Reviewing examples from 15 benchmarks showed how label issues can obscure estimates of reliability. Errors persisted on reviewed examples. | Dataset ambiguity and genuine model errors can coexist. |
| [Akhtar et al., 2026](https://arxiv.org/abs/2602.16763) | They operationalized saturation across 60 benchmarks and examined associations with benchmark characteristics. | A flat trajectory within one model family is insufficient evidence of benchmark saturation. |
| [Reimers and Gurevych, EMNLP 2017](https://aclanthology.org/D17-1035/) | Repeated sequence-tagging runs showed substantial sensitivity to random initialization. | Seed uncertainty and uncertainty over evaluation cases answer different questions. |
| [Dodge et al., EMNLP 2019](https://aclanthology.org/D19-1224/) | Reported model comparisons can depend on tuning budget and selection. | Preserve the complete checkpoint history and the originally chosen primary endpoint. |
| [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | Their image and text classifiers exhibited differences between confidence and observed correctness. | The aggregate rankings supplied here cannot establish probability calibration. |
| [Kapoor and Narayanan](https://arxiv.org/abs/2207.07048) | Across scientific applications they documented reproducibility failures related to leakage. | Document what information existed at each measurement and when selection decisions occurred. |
| [Gebru et al., Datasheets for Datasets](https://arxiv.org/abs/1803.09010) | The authors propose structured documentation of collection, composition and intended uses. | Explicit scope and unresolved adjudication belong alongside reported results. This is a reporting framework. |

## Local archive inventory

From the existing AWS checkout with its project environment, run

```bash
.venv/bin/python -B -m sentinel.eval.dso2_archive
```

Each invocation creates a private JSON file under `runs/eval/dso2/` and prints its path. Exit 0 means all listed lineage checks agreed. Exit 2 indicates a missing, malformed, inconsistent or blocked input. Inspect the named check locally. Keep all originals. A blocked dependent check carries no measurement.

The command reads the original exclusion ledger and receipt, two run records, metadata and adapter checksums at four checkpoints, and the eight expected split artifacts. It verifies the recorded hashes of state, provenance, adapter metadata, configuration and weights against those files. It checks receipt, revision, run, seed, step, split and adapter references, case counts, unique IDs and matching order across archives. It publishes only fixed labels, validated commit IDs, digests, statuses and counts. It ignores paths embedded in documents when opening files. It reads no dataset exports, optimizer states or protected splits. Run against a quiescent archive.

This establishes internal consistency within the stated scope. Independent authenticity would require a trusted external digest. Full dataset rederivation, numerical replay, per-case model diagnostics and scientific validation fall outside this inventory. The command neither updates readiness nor issues an adoption verdict.

## Evidence priorities and cost

1. Reconcile the archive. Success requires one consistent receipt, four bound checkpoints, eight bound split artifacts and agreement of case ordering. Record missing items explicitly. No GPU compute is required. CPU time depends chiefly on bytes read and storage throughput.
2. Maintain a dated decision record. Keep owner-supplied figures, inferred counts and independently verified results distinguishable. Attach a dated stopping instruction if one exists. Record unavailable intervals and seed outcomes as missing. This is a documentation task.
3. Resolve the status of independent adjudication and rights review. Report denominators for reviewed, disputed, indeterminate and unreviewed items separately. Human effort is the cost driver. At an illustrative 10 minutes per package, a single pass over 147 packages takes 24.5 person-hours, before dispute resolution. Qualified reviewer availability remains open.

These activities require zero GPU hours. An already running EC2 instance still incurs its ordinary charges. At the project's historical planning rate of USD 1.861 per instance-hour, 10 minutes of additional uptime would cost about USD 0.31. Actual elapsed time and billing rate determine expenditure. Any claims about unobserved model behavior require additional evidence and separate authorization. The current record supports the G1 disposition but leaves the dominant cause of the plateau unresolved.
