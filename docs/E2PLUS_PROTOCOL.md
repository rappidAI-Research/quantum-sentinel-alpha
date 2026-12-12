# E2+ candidate data and matched E2 comparison

E2 step 200 with validation-only calibration remains the reference. DSO3 G0,
with one seed, recorded 29.20% development recall and 9.73% strict recall
versus E2's 41.59% and 14.16%, and lower FPR (10.10% versus 15.15%).
Development/validation cross-pair AUC fell from 0.7305/0.7184 to
0.7159/0.6742. G0 removed evidence **and** changed response length and hence
the normalized decision weight. It did not establish that advisory prose
helps. G1 did not pass its adoption gate. DSO2 found that Garden v6 evidence
was often a title rather than a description of visible behavior. These are
reasons to test better examples before another wholesale objective or
architecture change, not estimates of E2+ performance.

## Candidate inventory

`data/garden/e2plus/upstream-candidates.json` freezes 129 complete candidate
pairs, all previously pending and absent from the E2 cohort. Their source is
upstream, identified via GHSA/OSV (103 pairs) and MoreFixes/NVD (26 pairs).
These are existing source routes, not new license grants or new repository
downloads. Exact record, advisory/alias, revision, repository, code and patch
identities are checked against the six committed Garden manifests. No private
evaluation source is read. From 189 initially complete, permissive-looking
pairs, 60 intersect historical evaluation identities. The remaining 129 come
from 86 repositories. CodeQL rule-test negatives, unpaired records, rejected
quality records and nonpermissive/unknown license candidates are outside
this intake. A non-alert is not a benign example.

| Language | Upstream candidate tasks | Project-authored negative tasks | Total |
| --- | ---: | ---: | ---: |
| Python | 110 | 6 | 116 |
| JavaScript | 30 | 6 | 36 |
| TypeScript | 34 | 6 | 40 |
| Go | 84 | 6 | 90 |
| Total | 258 | 24 | 282 |

The first review tier is 117 pairs (234 records). Twelve more pairs are
reserve: one excerpt is over 2.5 times the other's length or the repository
would contribute more than three priority pairs. In the complete inventory
85 fixed excerpts are longer, 14 finding excerpts are longer, and 30 tie
by line count. The cap and length-matched replay reduce exposure imbalances;
they do not remove a length shortcut. Metadata alone establishes neither
standalone context nor correct scope. Before supplementary reviews, 226
priority records lack repository approvals and 8 have mismatched license
hashes. No additional records have been approved for training.

The 24 authored candidates in `cleanroom.json` are independent, standalone
policy functions, with explicit behavioral vectors and evidence, not
translations of paired examples. Tests exercise authorized inputs, rejection
and boundary behavior. They do not prove global safety, concurrent changes,
truth of supplied state, or safety elsewhere in an application. Only these
repository-authored fixtures are executed; never execute upstream snippets
or their tests in this workflow. The Python tests also run in the existing
pinned offline container in CI. Node checks TypeScript's runnable type-stripped
logic, not static types. Cleanroom contributes only negatives, so the freeze
requires reviewed upstream pairs in all four languages and caps authored
standalone examples at 10% of the additions. This limits a source shortcut;
it does not prove that the model cannot recognize authored examples.

## Source and semantic review

1. Run the offline CPU preflight and write a private review package. The
   package includes a rights/cache queue for unavailable priority pairs. The
   term "permissive" in a manifest is a screening signal. For each repository
   reviewed for intake, verify terms, license file bytes at both revisions,
   applicability to the specific file (including headers, vendoring and
   exceptions), and nonredistribution. Only a genuinely reviewed entry in the
   existing [Garden approvals schema](../data/schemas/garden_approvals.schema.json)
   can clear that gate. An optional private supplement adds reviewed entries
   for this workflow without modifying v6/v7 or overriding a current block.
2. Open each side separately in the private package. Code comes only from the
   exact regular Git blob in the existing offline cache after source/rights
   checks, with committed excerpt coordinates and hash verified. A missing
   blob or mismatched historical crop, including noise deletion, is a refusal.
   Do not substitute HEAD or fetch automatically. No protected files, patches
   or advisory text are provided to the model.
3. Review the label using the excerpt alone. For findings identify the visible
   input, relevant behavior and broken invariant; reject missing callers/types
   or unsupported assumptions. For fixed code identify the actual visible
   protection and its scope, without reading the label as proof. Evidence is
   one or two concrete sentences, anchored to visible lines. If the correct
   label remains disputed or context insufficient, leave it out with a reason.
   No one-sided pair can enter training; disagreeing outcomes need a separate
   resolution, not a label edit. A test failure rejects the candidate; missing
   tests do not provide evidence of safety.

The package's `ledger` starts with all reviews pending. Copy the object to a
separate private JSON file. For a qualified human decision, retain
`record_id` and `binding_sha256` and set `status` to `accepted` only after
review. Include actual `actor: {"id": "...", "type": "human"}`, ISO timestamp
with offset, `scope: "visible_excerpt_only"`, `decision` matching the frozen
record, `anchors` as inclusive line ranges, `evidence` and
`attestation: "reviewed_visible_code_and_frozen_label"`. Other statuses are
`rejected`, `insufficient_context`, and `disputed`, with a reason. Keep the
candidate package and receipts on AWS. Neither the tests nor the tool act as
human reviewers.

## Experiment order

1. Freeze the accepted cohort before looking at E2+ outputs. Retransform it
   from exact source identity and human review. Reject code/near-duplicates
   (exact normalized sequence or 5-token shingle Jaccard ≥ 0.90 outside the
   intended pair), suspicious fix markers, mismatched labels, and overflow.
   Use the pinned tokenizer, E2 response contract, unmodified CWE/span, and
   grounded evidence. New input uses a language-specific neutral file name and
   no metadata-derived context. Original examples are byte-identical.
2. Compare **control** with **data**, fresh LoRA, same seed 1234 and E2
   decision weight 10. Let `N` be the count of accepted additions. Both arms
   have all 2,024 original detection and 734 patch tasks plus `N` detection
   slots per epoch. The data arm gets additions. The control replays distinct
   original E2 examples in those slots, selected by pair completeness,
   language, decision, length direction and pinned prompt token lengths. Replay
   exposures are not new candidates and do not inflate corpus size. Both arms
   use the same slot IDs, deterministic epoch order, patch placements, global
   batch 16 and cosine schedule capped at 346 optimizer updates (10 warmup).
   No truncation. Step 200 is primary; step 346 can be reported separately as
   exploratory. Total tokens can differ; the receipt reports matching gaps,
   lengths and the exact schedule. Against historical E2 the sampling has
   changed; use the **new** matched E2 replay control for causal comparison.
3. The **objective** config uses the exact data arm cohort/order with
   `decision-share-v1`: 20% decision token loss plus 80% mean loss of the other tokens
   for each detection example. The other supervised tokens retain equal
   relative weight, including response delimiters. Patch, prompt masks,
   tokenizer, and example accumulation are unchanged. Legacy E2 decision
   share is `10 / (reply_tokens + 9)`, so the change can increase or decrease the
   actual coefficient depending on the example. It is not V7 field mean.
   Compare against the data arm only, after the data pilot and separate approval.

## Evaluation and decision

Evaluate both matched step-200 checkpoints on the same archived v6
development cases (239) and calibration validation (146), with verified
artifacts and identical native BF16, pinned tokenizer and stops, E2 prompt,
greedy non-thinking, and the same generation and patch limits. Derive a
separate finding bias for each adapter on validation only under the existing
E2 calibration policy. Do not copy E2's historical numeric bias, fit on
development, use protected data or select a checkpoint after seeing metrics.

Use the existing `sentinel.eval.decision_scores` scoring/calibration/analysis,
`run_model`/comparison, `patch`, and coding suite. Preserve uncalibrated
scores separately from calibrated parsed generation. Report both splits'
cross-pair AUC, pair ordering with ties and coverage, and paired uncertainty;
on comparable generated responses report recall, strict recall, precision,
FPR, abstentions, invalids, CWE/localization, and patch/coding controls. Patch
application is not proof of semantic correctness. Incomplete or incompatible
results cannot advance the trial. A single seed is a pilot; confirm any
practical gain against both a repeat seed and independent authorized evidence
before proposing a release change. No historical thresholds are changed.

See the [AWS runbook](GPU_RUNBOOK.md#e2---targeted-training-data-pilot).
The [authored-v2 protocol](E2PLUS_AUTHORED_V2.md) describes the separate
family qualification, authorization and matched data arm. The
[controlled endpoint](GPU_RUNBOOK.md#e2-authored-v2-qualification-and-matched-training)
supports pausing either trial at Step 200 with the 346-step schedule.

The separate [Step-346 exploratory evaluation](GPU_RUNBOOK.md#e2-authored-v2-step-346-exploratory-evaluation)
evaluates the final checkpoints of the completed matched runs with the same
cohorts, settings and validation-only calibration. It compares them with
the Step-200 checkpoints and historical E2. It copies the primary gate
result unchanged, cannot replace it, and cannot authorize the objective arm.
Its Development diagnostics are exploratory. The frozen readiness commit
stays the training provenance. A later evaluation commit must descend from
it cleanly, and every other receipt field must reproduce exactly.
