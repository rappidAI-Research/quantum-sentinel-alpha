# Garden v7: actual Stage A annotation pilot

2026-12-05. This record reports actual owner-authorized private training annotations,
not synthetic test outcomes. Source excerpts, case identities, claims and reviewer
records remain private. All judgments below are AI assessments awaiting qualified
human review; they are not established label-error rates or training results.

## Input and procedure

The received authorized packet contains **77 training cases**. Its envelope digest,
full inputs, numbered source and all **4,260** fact hashes, exact UTF-8 quote ranges
and line coordinates were checked. Original v6 data identity remains
`51ab4c9d54ea8139311877533a9aadf8b831ce4e70337279effa16cef7a12e9a`; the committed
manifest digest matches the packet. Full current AWS dataset/governance loading is
still performed by the existing import, not reconstructed from this subset.

Each first-pass author was a separate GPT-6 Astra High context with one case and
no supplied target, advisory or sibling mapping. Separate AI contexts then attempted
to falsify the explanations. Both requested first-pass corrections were independently
rechecked. All 77 first-pass objects were sealed before original-label exposure.
Only afterwards were exact full-input-hash matches used to reveal the corresponding
approved **training** manifest labels. There were 77 unique matches, no ambiguous
or missing matches. No validation/protected source export was opened.

The final first-pass records disclose one sibling exposure through review feedback
and one advisory recognition. Names/comments already in original inputs can also be
clues. Later reviewers and reconcilers handled batches and disclosed recognized
counterparts. Therefore this is procedural metadata blinding, not guaranteed model
ignorance or statistical independence. No conclusion borrows another case's source
or a security fix. Reconciliation records retain explicit changes/disagreements.

## Selection limits

| Observed composition | Count |
|---|---:|
| Go / Python / JavaScript / TypeScript | 77 / 0 / 0 / 0 |
| Repositories / largest repository contribution | 37 / 4 |
| Original finding / no_finding / abstain | 43 / 32 / 2 |
| GHSA/OSV / CodeQL tool tests / MoreFixes NVD | 72 / 4 / 1 |
| Available mechanical facts / unresolved parser cases | 77 / 0 |
| Complete vulnerable–corrected two-member pairs | 32 |
| Singleton pair groups / cases without a pair ID | 7 / 6 |
| Source lines: minimum / median / maximum | 5 / 42 / 147 |

The original 83-case package included six non-training entries which were not
exported. No cases were replaced to improve annotation yield. The historical sampler
starts from lexicographically ordered strata (`v7_review.build_review_package`);
with 430 strata and 48 starting slots it does not ensure language coverage. The
observed all-Go, parser-available sample is consistent with this limitation.
Preserve the frozen package. A separately approved future tranche must explicitly
cover the missing languages, source/context categories and parser failures.

## Actual annotation results

| Outcome | Cases |
|---|---:|
| Completed source-grounded first pass and reconciliation | 77 / 77 |
| Proposed semantic replacements | 28 |
| Original candidates kept, with explicit reasons | 49 |
| Reconciled sufficient / conditional | 14 / 20 |
| Reconciled insufficient context / disputed | 32 / 11 |
| Historical label supported / unverifiable / disputed by AI | 14 / 52 / 11 |
| Independently human-approved semantic records produced | **0** |

The **112 pending claims** cover 12 negative, 14 finding and two abstention drafts.
Four of the 32 complete pairs have drafts for both members. No complete pair has
both labels marked supported by the AI reconciliation. Neither fact is a human
acceptance estimate; conditional drafts still require their explicit premises to
be examined. Keep records remain in every denominator and are not silently removed
from the original dataset or turned into training targets.

Primary reasons across the 77 reconciliations are missing context (18), unproven
callee behavior (17), unsupported CWE (10), label conflict (8), unproven reachability
(7), unproven attacker control (3), and no primary objection (14). These are author
dispositions, not independently established causes of model failures.

All 77 first passes and all 77 final reconciliation/proposal sets received separate
adversarial AI checks. The first stage required two corrections: an omitted local
failure mechanism and an overly speculative security disposition. The final stage
required one source-reference expansion and one correction to an error-propagation
summary. All four revisions preserve their earlier versions and were independently
rechecked; changed candidates receive new exact hashes. These are checks at different
stages, not four independent errors or a calibrated estimate of semantic accuracy.
The 28 final semantic candidates have checks bound to their actual rendered content,
roles, premises and source references. Keep-rationale checks are recorded privately
and are not misrepresented as checks of newly authored semantic candidates.

## Interpretation and strongest alternatives

- **Measured:** many AI assessments cannot establish the historical decision/CWE
  from the visible excerpt alone. **Alternative:** conservative AI may demand more
  environmental proof than the task's intended conditional vulnerability contract.
  Qualified adjudication must distinguish missing indispensable semantics from
  unnecessary requests for a complete exploit demonstration.
- **Measured:** 11 reconciliations retain a conflict. **Not established:** 11 wrong
  labels. Some disagreements concern CWE granularity, scope of a negative or static
  rule expectations versus visible security use. An intentionally positive tool test
  can flag an insecure API choice even when its output is discarded. Do not silently
  change the learning objective or historical labels to resolve that disagreement.
- **Measured:** concrete bounded protections and some local failure mechanisms can
  be explained with exact references. **Unknown:** whether these explanations improve
  E2, generalize beyond Go, or avoid post-hoc rationalization after label exposure.
  Same-family AI agreement is correlated evidence, not independent human truth.
- **Measured:** four complete pairs have two pending drafts. **Unknown:** qualified
  pair-closed yield, training viability and general population acceptance. No
  extrapolation from this purposive sample or retrospective resampling is justified.

## Practical review and scale decision

Import the private return with the [existing annotation workflow](GARDEN_V7_ANNOTATION.md#completed-private-annotation-return).
Reviewers receive numbered source, explicit assumptions, unchanged original labels,
source-bound claims and blank qualified-review forms. No identity or attestation is
pre-filled. Start qualified review on the actual 28 pending drafts and adjudicate
the 11 conflicts; keep the other missing-context dispositions visible. No AI check
or owner signature should be substituted for an independent qualified reviewer.

No human time, human rejection rate or inter-human agreement has been measured.
The prior **10–25 minutes per case per pass** is only a planning assumption: 77 cases
would require about **13–32 hours per pass**, before additional adjudication. Measure
real time, defer/reject reasons, category coverage and complete-pair yield before
budgeting expansion. Do not multiply this sample's apparent yield by 2,024.

For a subsequent owner-approved tranche, freeze an outcome-independent training-only
selection with explicit language/source/context coverage and pair closure. Include
technical and ambiguous cases; do not replace them with easy accepted ones. Obtain
qualified second reviews across ordinary and difficult cases before adjudication.
If the indispensable information is unavailable within Stage A, defer that case;
the optional context extension's **four source-identity refusals remain unchanged**.

**Training is not ready.** The current output is real pending semantic material and
a working route to qualified review, not an authorized or representative training
cohort. Final semantic token lengths, qualified approvals, pair-closed cohort and
matched-control readiness still need the existing CPU gates. The earlier 2,962
original-task token passes do not certify new semantic targets. No weights, labels,
data splits, adoption criteria or training permissions have changed. No training,
GPU inference, Foundation download or merge occurred.
