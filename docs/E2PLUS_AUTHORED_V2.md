# E2+ authored v2

The authored-v2 pilot compares a reviewed mix of static detection examples with
a replay control under the original E2 objective. It uses the original
Garden v6 detection and patch cohort. The v1 intake keeps its own source,
review and standalone-negative rules. E2 Step 200 calibrated remains the
historical reference.

## Candidate corpus

The [manifest](../data/garden/e2plus/authored-v2/manifest.json) binds the
[records](../data/garden/e2plus/authored-v2/records.jsonl) and
[property vectors](../data/garden/e2plus/authored-v2/properties.json). All
examples are project-authored pure policy functions. Each family has one
visible finding, its corrected counterpart, an independently implemented hard
negative, and an insufficient-context case. Their inputs are local fixture
values. Properties concern the program's visible scope.

| Partition | Families | Finding | No finding | Abstain | Records |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training candidates | 32 | 32 | 64 | 32 | 128 |
| Authored evaluation only | 8 | 8 | 16 | 8 | 32 |
| Total | 40 | 40 | 80 | 40 | 160 |

The training candidate revision rewrites 24 families, six per language.
Candidate median length rose from 4 to 11 physical lines. The whole corpus
median rose from 4 to 10. Training findings, corrected twins, independent
hard negatives and abstentions now have medians of 12, 12, 10.5 and 10
lines, respectively. The changes exercise data flowing through several
checks, including aggregate capacity, ordered workflow transitions,
session expiration, type validation and integrity comparisons. The
training candidates cover 15 CWE categories, up from 10. CWE-863 accounts
for 2 of 32 candidate families, down from 8. The eight evaluation families
retain their original records and properties, including six CWE-863
families. The loader independently pins their digest.

The verifier runs 704 property assertions, 176 per language. The revised
families each have six ordinary, rejection and boundary vectors plus two
completions of an omitted policy. Finding and corrected examples share a
policy and input contract. The hard negative implements the same property
independently. The missing policy can change the decision for the same
visible input, which supports the abstention label. These finite checks
verify the represented behavior. A qualified review determines whether every
label remains justified by the visible code and stated property.

CI runs the checked-in fixtures in the existing digest-pinned container,
with a read-only source mount and no network. TypeScript probes exercise
type-stripped behavior. The verification report binds complete driver hashes,
assertions per language, verifier bytes, runtimes and corpus bytes. A
trusted-process run also helps local debugging. Qualification requires the
isolated report from the current revision.

The pinned Ornith tokenizer audit checked all 128 proposed responses.
Median prompt length was 505 tokens and median response length was 32
tokens. The source remains identifiable. All authored inputs include a
policy context and only eight families still use a missing dependency
parameter. The original E2 manifest's finding and negative medians are 20
and 31 lines. The lexical screen found zero exact or at least 0.90 shingle
matches across the authored split, and no identical or normalized identities
against the six committed Garden manifests. The verified private v6 exports
are still required to measure actual replay length gaps and near-duplicates
against the original source.

## Family review and authorization

Run `authored-verify`, then `authored-prepare` with that exact isolated
report. The package includes only the 32 candidate families and their
fixture evidence. Its `ledger` starts with all reviews pending. Copy the
ledger to a private file and keep its version, bindings and entries.

A qualified independent human reviewer can mark a family `accepted` after
reviewing all four variants. Retain the family and binding identities. Add
`actor` with `type: "human"` and the real reviewer ID, a timezone-aware ISO
`timestamp`, and `attestation: "reviewed_all_four_visible_cases_and_property_scope"`.
Under `assessment` give one entry each for `finding`, `corrected`,
`hard_negative` and `abstain`. Each assessment has the frozen `decision`,
concrete `evidence` grounded in 1-based inclusive `anchors` as pairs
`[[start, end]]`. The finding assessment also confirms the frozen `cwe`
and anchors that overlap its finding span. A family can stay `pending`.
Use `rejected`, `disputed` or `insufficient_context` with the actual actor,
timestamp and reason to exclude a resolved family. A disagreement excludes
the entire family.

The owner authorization is a separate private JSON object with the
following fields.

| Field | Required value |
| --- | --- |
| `version` | `e2plus-authored-v2-qualification` |
| `bindings` | The package's `manifest_sha256` and `verification_sha256`, plus `reviews_sha256` from the exact final ledger file |
| `actor` | `{"type":"human","id":"<actual owner ID>"}` |
| `timestamp` | The actual authorization time in ISO 8601 with timezone |
| `decision` | `authorize_authored_v2_matched_data` |

The isolated report, family assessments and owner authorization establish
different prerequisites. The application never fills in the human fields.
With an empty ledger, zero authored records qualify.

## Matched comparison

`authored-freeze` loads exact governed v6 exports and the pinned tokenizer.
It revalidates the private inputs and renders approved families with the E2
response and review evidence. Family identities, verification results and
reviewer identities stay outside model inputs. The authored evaluation split
stays outside training, replay, calibration and primary evaluation. Freeze
rejects stale approvals, collisions, incomplete families, missing replay
matches and sequence overflow.

Both arms start with the 2,758 original detection and patch tasks and add the
same detection slots in the same order. Replay uses distinct E2 examples of
the same language and decision. The finding and corrected variants match
an original complete pair. The two remaining variants match same-label
originals by prompt length. The frozen receipt reports the matching gaps
and exposure at Steps 200 and 346. The authored paths have separate run
directories and support the data-only comparison. The E2 seed, tokenizer,
patch task, 10× decision weight, learning-rate schedule and evaluation
contract carry over from the [matched protocol](E2PLUS_PROTOCOL.md).

Use the [AWS runbook](GPU_RUNBOOK.md#e2-authored-v2-qualification-and-matched-training)
for CPU preparation, the separate GPU approvals, the Step-200 endpoint and
continuation. Actual private-cohort validation requires the AWS-side v6
exports and genuine reviewer and owner inputs.
