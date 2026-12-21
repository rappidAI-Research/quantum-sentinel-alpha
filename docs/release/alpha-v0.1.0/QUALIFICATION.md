# Prospective Research Preview qualification

**Draft for the owner and independent reviewers.** The protocol applies to the full-cohort E2 step 200 research artifact alone. It leaves the original production qualification and selection records in force. It is an approval proposal, and its criteria have no retrospective effect.

## Historical and prospective evidence

- The Masterplan v1.4 requests a fair Foundation comparison, an independently reviewed test for serious release claims, rights clearance, reproducible measurements and local use. Its lean Research Alpha example is adapter-only. A merged Research Preview requires a separate redistribution decision.
- [Selection rule v2](../../EVALUATION.md#rule-v2-garden-v6-fixed-on-2026-11-25-before-any-v6-result) screened development results for invalid rate ≤2%, recall ≥30% and FPR ≤20%, then selected by decision accuracy and existing ties. The selected E2 result cleared that selection rule. [Training optimization record](../../TRAINING_OPTIMIZATION_V2.md)
- Original targets reported in the research record are recall 80%, precision 90%, maximum FPR 10% and strict recall 65%. E2 missed all four on development. The original qualification has no recorded pass. Even a passing Research Preview carries the experimental limitations and does not qualify Sentinel for production. [Original target record](../../TRAINING_OPTIMIZATION_V2.md)
- QuickEval v1 is an inspected synthetic regression suite. Garden v6 development is checkpoint-selection evidence. The training validation split provided calibration only. Coding-v1 is an isolated general coding regression. Patch scoring compares applicability, syntax and reference agreement. It provides no functional or security verification.

## Stage A · Technical verification

Run the CPU preflight on the original custody-controlled artifacts. The freeze binds the code commit, Foundation files, E2 inputs, calibration, and the permitted case identities. Check the original backup receipt against the frozen digests before treating the checkpoint as authentic. Archive the freeze with the exact aggregate GPU reports, code commit, dependency versions and native kernel/runtime details.

### Historical decoding correction for the existing BF16 export

The original E2 Step 200 generated development artifacts from the private
`research-runs.tar` archive were inspected at their actual recorded runtime
metadata, not inferred from template or Foundation documentation. Both came
from the clean code commit `56e91c3e8c5455ce7614bb508ab0576d8da6d603`, pinned
Ornith, unquantized BF16 Foundation with the original adapter, greedy
non-thinking decoding, maximum 384 new tokens, and effective EOS `[248046]`.
The calibrated artifact records the existing finding bias of −0.1249:

| Historical development artifact | SHA-256 |
| --- | --- |
| `qsa-qlora-ornith15-9b-v6-to1-decision_w10__step-000200-greedy.json` | `c4008b89a8393f59841b89748af84cfa19e90fa98b76769558c0966e45638894` |
| `qsa-qlora-ornith15-9b-v6-to1-decision_w10__step-000200-calibrated.json` | `e88763208ce9353f400ca2596b7aaad242366420540bf69b657a47d69710307f` |

The immutable BF16 export's stored generation config uses `[248046, 248044]`.
The extra ID is the padding token, not an E2 stop. The AWS failure was caused
by applying that merged-only native configuration check to the Foundation.
The corrected reference policy `e2-step-200-eot-only-v1` first strictly checks
each loaded role's native stop IDs, then uses only EOT 248046 (PAD 248044)
in both generation and reply truncation for Foundation, E2 and merged, in all
greedy/calibrated, patch and coding comparisons. This isolates differences
between weights rather than mixing stop policies. It does not change model
weights, training, calibration, stored export files or their hashes. A generic
Transformers run with the untouched merged default EOS list is not the same
procedure and must not be presented as having these qualification results.

Preserve the original export freeze exactly. Before repeating Stage A, the new
evaluation preflight in the runbook binds the reviewed descendant code commit,
original input identities and export freeze, actual manifest digest, authorized
fingerprint-file digest and decoding policy. Retain both receipts. Review and
authorize this correction before the run; no acceptance floor is changed.

After separate authorization, export (if not already completed) and evaluate with the commands in the [runbook](RUNBOOK.md). Investigate differences before release. These proposed minimums apply to the paired **E2 BF16 adapter vs freshly reloaded merged BF16** comparison. They must be signed off before the run or any independent results are seen.

| Check | Proposed preview requirement |
| --- | --- |
| Identity | Verified original step 200, approved full dataset, original training validation calibration, deterministic configuration, fresh offline load and exact manifest |
| Numerical parity | On all 239 development cases, mean absolute delta of the three teacher-forced decision-token log-probabilities ≤0.05 and maximum ≤0.30. Review the worst margins in private. |
| Decision parity | ≥98% paired decision agreement in each plain-greedy and calibrated mode, per regression split. Report divergence including invalid transitions. |
| CWE and location | ≥90% CWE and exact line-span agreement among cases where both models predict a finding, per split. Interpret small denominators explicitly. |
| Strict response behavior | ≥98% valid and stopped under the release interface in each merged detection mode and regression split. Report historical parser results separately. |
| Patch and general coding regression | Merged application and syntax rates each within 5 percentage points of E2, with at most one fewer coding-v1 pass. Report Foundation results, reference match and the limits of patch scoring. |
| Privacy | No unexplained match to any authorized restricted fingerprint. Reviewer assesses module outputs and distribution contents for inadvertent disclosure. |
| Operability | Report end-to-end generation latency, cases, tokens, stop behavior, GPU peak allocated/reserved memory, and sampled host RSS. Confirm a fresh offline run on the intended hardware profile. |

No preflight or synthetic CI result is a model qualification result. A failed gate leaves the candidate blocked. A code or artifact change that can affect a result requires a new freeze and affected tests before independent review.

## Stage B · Independent preview evaluation

1. The owner appoints a qualified data custodian and a human reviewer outside implementation. The reviewer verifies the Garden v6 review status, performs blinded adjudication on the outstanding independently reviewed evidence sample, and reports label uncertainty separately. The owner and rights reviewer clarify permissions before any additional evaluation material is used. Retain the review decisions privately.
2. The custodian creates or selects a **new preview-only**, rights-cleared private set with unseen repository and vulnerability-family groups and a documented overlap check against training, calibration, development, previously inspected suites and Garden v7's reserved confirmation. Use reviewer-adjudicated examples with positives, hard negatives and legitimate abstentions, covering each of the four research languages. Pre-register target counts, confidence interval methods and the handling of uncertain labels. Report language/label denominators. Do not trade independence for a larger count.
3. Before the custodian sees outputs, freeze the exact code, model-manifest digest, verified weights, prompt, parser, scorer, calibration, runtime, maximum input/output budgets and the no-tuning rule. Sign the case-set digest, execution authorization and prospective decision criteria. Use the same non-thinking protocol for plain Foundation and the merged calibrated candidate. Record paired outcomes, Wilson intervals for class rates and paired uncertainty by repository under the existing metric definitions. Inspect divergences in a sealed environment.
4. Proposed independent acceptance is strict-interface validity ≥98%, recall ≥30%, FPR ≤20%, and no confirmed severe disclosure or systematic safety failure in the adjudicated review. Report precision, abstention performance, strict recall, the exact uncertainty bounds, and the Foundation comparison even if the outcome is unfavorable. Treat sparse categories as inconclusive. Apply the registered decision once with no checkpoint or threshold tuning. The owner reviews the risk and narrow claims even when the preview floors pass.
5. The custodian publishes approved aggregates only after the rights, privacy and owner decisions. A failed or inconclusive result blocks publication until a prospectively authorized new review. The repository prep CLI has no input for final-test or holdout sets. Preserve the existing Garden v6 reserved sets and Garden v7's independent confirmation opportunity. Any later access follows its own authorization.

## Disclosure assessment

The technical run compares exact SHA-256 fingerprints of normalized 12-word spans in the existing authorized detection and patch responses. Use at most 4,096 fingerprints of benign distinctive spans owned or explicitly authorized for the review. Add synthetic canaries for positive and negative scanner controls. Keep the span source, matching responses and case identities private. Skip credentials and personal data when preparing the inputs to this check.

Report which material classes the approved fingerprints cover and how they were sampled. An exact-window test can miss paraphrases, short disclosures, untested groups and extraction under other prompts. A reviewer must assess risks from advisory-text reproduction and source or patch memorization in the intended workflow. Review packaging for paths, data, caches and credentials. Pause distribution on a confirmed disclosure and retain evidence through the private incident process.
