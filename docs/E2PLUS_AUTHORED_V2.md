# E2+ authored v2: paired, test-backed candidates

This is a candidate protocol for a separate experiment, not a new Garden
version or a change to the active Garden v6/v7 datasets. The v1 qualification
path and 10% cap on its 24 standalone negatives remain unchanged. The v1
freeze cannot accept any v2 record. Before an authored-mix intervention, the
owner must explicitly choose the qualification method and independently
review data quality. Tests do not act as human reviewers or rights approvals.

The starting point is E2 Step 200 calibrated. G0 lowered development recall
from 41.59% to 29.20% and strict recall from 14.16% to 9.73%; removal of
evidence also changed response lengths and relative Decision weights. G1
missed its primary gate. Neither result supports repeating the run or
combining a supervision change with the first data comparison.

## Corpus and evidence

[The immutable manifest](../data/garden/e2plus/authored-v2/manifest.json) binds
the authored [candidate records](../data/garden/e2plus/authored-v2/records.jsonl)
and [property vectors](../data/garden/e2plus/authored-v2/properties.json). There
are 40 independent, scoped program families, ten per language. Each has a
visible policy defect, a corrected twin, a separately implemented protected
example and an insufficient-context case. All scenarios are first-party pure
policy functions. They make eligibility, routing, projection, containment or
capacity decisions over fixture values; there is no real service, runnable
target, external dependency, delivery action or upstream code execution.
Differences are checks on bounded security properties, not proofs of universal
security or evidence of attackability in a deployment.

| Partition | Families | Finding | No finding | Abstain | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate train | 32 | 32 | 64 | 32 | 128 |
| Authored evaluation only | 8 | 8 | 16 | 8 | 32 |
| Total | 40 | 40 | 80 | 40 | 160 |

The split keeps all variants of each family together (eight candidate and
two evaluation families per language). It was set before the tests ran. The
evaluation examples cannot be approved by the v1 intake and are not used in
the primary comparison or to look for training improvements. If later used,
report their results separately as authored generalization within this fixture
design. It is not evidence of real-world generalization.

The verifier runs 563 deterministic assertions for the checked-in manifest:
140 Python, 143 JavaScript, 140 TypeScript and 140 Go. It checks ordinary
behavior, rejection and boundaries, and witnesses a regression in the finding
variant that is absent from both protected variants. For abstention the same
visible inputs are exercised with two possible implementations of an omitted
dependency; the answer changes. The test vectors, outcomes, provenance, roles
and suite identifiers never enter the prompt. The CLI has no input for
arbitrary executable cases. CI uses the existing digest-pinned Debian/Python
image, read-only authored probes, no Docker network, bounded memory, CPU and
process count, and read-only mounts of the pinned CI Node and Go toolchains.
The proof logs bind the corpus, verifier, check drivers, runtimes and image
hashes. TypeScript tests execute type-stripped code, not a whole-program type
check. Local trusted-process verification is logged as such and does not
replace the container result.

## Real-world intake and shortcut findings

The existing authority and protected-split exclusions remain unchanged.
There are 129 upstream pairs (103 GHSA/OSV and 26 MoreFixes/NVD, 86 repos);
117 pairs are priority and 12 are in reserve. The first 234 records still
need independent review; without additional rights entries, 226 lack
repository approval and eight have license-hash mismatches. The consolidated
package groups them by repository and shows exact revisions, recorded
license files and hashes, existing approval conflicts, and, where available
in the AWS cache, actual license Git blobs and hashes at both revisions.
Root license evidence cannot establish terms or applicability to each file.
Vendored paths are flagged and the proposed per-file scope stays unapproved
until genuinely reviewed. Upstream code is read only after the existing
governance gate; exact excerpt hashes are mandatory and no upstream tests or
build scripts run. The local workspace has no upstream cache or v6 exports,
so upstream source bytes and full v6 token/context distributions were not
verified here. The package is private. Aggregate stdout contains no source.

The code-free original E2 manifest has 1,047 finding, 755 negative and 222
abstention training records. The priority upstream cohort is 117/117/0.
Among the authored additions the major class falls from 100% negatives in v1
to 50% in v2. A source indicator can still be useful: the v1 upstream
renderer uses `snippet.<ext>` and an empty context, while E2 uses original
paths and often context. V2 uses identical filename/context within each
family and the same E2 renderer. All v2 snippets are notably shorter
(median around 4–5 lines) than original E2 findings and negatives (20 and
31 lines in the manifest). Their omission patterns can be identifiable.
The code-free audit measures category and lexical cue frequencies, code and
reply lengths, Decision token shares, duplication against authorized
available records, and exact exclusion hashes against all six committed
manifests. Report format/source differences as confounds. Do not blanket
normalize legacy E2 inputs; an input formatting experiment would have to
be a separately matched intervention. Do not make stronger source or
generalization claims until real-source review is finished.

The local pinned-tokenizer audit observed these concrete differences:

| Quantity | Observed |
| --- | --- |
| `snippet.<ext>` origin cue | 0/2,024 original E2 paths vs 234/234 planned priority upstream inputs |
| V2 candidate prompt tokens | median 414.5; max 475 |
| V2 candidate response tokens | median 32; max 60 |
| V2 legacy E2 Decision fraction, median | 15.75% finding, 25.64% negative, 24.10% abstain |
| Historical manifest overlap | zero identical content/normalized hashes; six metadata-only manifests |
| Authored lexical duplicate screen | zero exact or ≥ 0.90 shingle matches outside authored families in the available corpus |

These are static and token measurements, not outcomes or a learned shortcut
probe. Actual E2 prompt/response token lengths, context frequency and
near-duplicates with original source remain AWS checks.

## Qualification decision still needed

1. **Upstream:** verify rights for the exact file/revisions, including the
   eight hash conflicts, then both sides' visible label, CWE, scope and
   evidence with the existing qualified-human ledger. Treat uncertainty as
   unresolved; do not make a new negative out of an unverified fix.
2. **Authored v2:** decide whether bounded execution, followed by qualified
   family-level semantic scrutiny, is acceptable as a separate experiment.
   Inspect ordinary, protected, misclassified and missing-context cases
   side-by-side. Require family exclusion on disagreement, hold out the
   eight frozen groups, and check length/format balance against an
   independently reviewed replay control. This proposal grants no permission
   to extend the v1 cap or add these cases to its training run.
3. **Training:** first freeze and dry-run the original matched data-only
   E2+ protocol with genuinely approved inputs. Maintain the fixed seed,
   346 updates, shared slot placement and unchanged patch task. Record exact
   original/replayed exposure and tokens at Step 200 and Step 346. Run the
   objective variant on the identical data only after the completed primary
   evaluation clears its prospective gates and the owner separately approves.

See the [AWS runbook](GPU_RUNBOOK.md) for executable CPU and separately
authorized training/evaluation steps.
