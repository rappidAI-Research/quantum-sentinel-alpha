# Garden v7: targeted quality and compatibility review

2026-12-05. Baseline: `d5c2abc983645204344c5d469028acb27e6782ad`, draft PR #27.
This follow-up fixes reproduced defects and integrates a corrected future annotation
tranche into the existing workflow. It does not claim improved model performance
or manufacture an approved semantic training cohort.

## Confirmed defects and corrections

| Severity | Reproduction / consequence | Correction and regression evidence |
|---|---|---|
| High | The legacy sampler visits lexically sorted fine-grained strata; 48 slots can be consumed by Go. The real first training packet is all Go. | Explicit `training-balanced-v2` alternates training languages, balances original decision classes and seeks uncovered source/parser/context/length categories. An adversarial 440-Go-stratum fixture reproduces starvation and verifies the correction. Legacy selection has a frozen golden hash and is unchanged. |
| High | `verify_readiness` accepted changed runtime training parameters with the original stored YAML digest. | Compare actual configuration contents with the freshly loaded frozen configuration as well as its digest. Changed epochs, learning rate, step cap, seed and accumulation reproduced the defect and are now refused. Equivalent copies remain valid. |
| High | A disputed review could move through `defer` or `reject` and later become approved without recording how the dispute was resolved. | Clearing a disputed state requires explicit adjudication. Deferral/rejection can retain `label_status=disputed`; historical snapshots remain untouched. Tests cover the indirect sequence. |
| Medium | Python dictionary equality treats `1`, `1.0` and `true` as equal in some original-label bindings. | Canonical original-binding equality prevents silently altered JSON representations from passing as immutable originals, even with a recomputed enclosing draft digest. |
| Medium | AST traversal emitted keyword-only JavaScript definitions, missed Go function literals, and missed TypeScript abstract classes and some enclosing definitions. | Explicit `garden-v7-visible-ast-v2` filters unnamed keywords and recognizes those definitions. V1 extraction and IDs remain exact; v2 IDs, source checks, parser proofs, unresolved packets and sandbox probes bind the new version. |
| Medium | Same-code annotation comparison ignored changed assumptions and semantic roles when claim text was identical. | The variation diagnostic includes text, role, assumptions, status and evidence domain. It reports a review flag, never automatically changes a label. Its method is explicitly versioned. |
| Low | New sampling length buckets initially counted a final LF as an extra code line. | LF-based counting excludes the trailing empty line and does not treat Unicode separators in literals as code-line boundaries. Tests cover both sides of the 60-line threshold. |

Implementations: `garden/v7_review.py`, `train/semantic.py`, `garden/v7_semantics.py`,
`garden/_v7_fact_worker.py`, `garden/v7_grounding.py`, `garden/v7_quality.py` and the
dedicated `test_garden_v7_*_audit.py` regressions.

## Compatibility, not migration

The original 77-case selection, returned drafts, first-pass seal and source data
remain unchanged. A read-only check of the actual authorized packet confirmed its
original digests, all 4,260 legacy fact IDs and exact source/UTF-8/line bindings,
28 replacements, 112 claims and 49 keep dispositions. This is not a replay of the
complete private AWS governance/import path, which remains unavailable here.

Legacy extraction and sampling remain defaults for historical reproduction. Supplied
sidecars select their recorded extractor automatically. An explicitly different
extractor, unknown/mixed versions or retagged IDs are refused. Existing claims and
reviews are never carried to changed facts automatically. Original labels, coordinates,
dataset identity and output contract do not change.

Future packages use `garden-v7-review-package-v2` and a separate annotation manifest
with the expected clean producer commit. Existing preparation, sealed first pass,
reconciliation, draft import and qualified review are reused. Unknown policy/producer
versions, changed displays, mismatched source bindings and existing output directories
fail closed. A recorded commit pins provenance; it is not a cryptographic signature.

## One local CPU preparation command

From a clean checkout of this reviewed revision, with the original governed AWS
exports and existing pinned offline tokenizer/container:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -B -m sentinel.garden.v7 preflight \
  --fact-version garden-v7-visible-ast-v2 \
  --review-policy training-balanced-v2 \
  --annotation-output runs/garden/v7-semantic-v1/annotations/balanced-stage-a-v2
```

This runs the existing full CPU checks and prepares new private local worksheets.
It does not replace `initial-stage-a`, transplant the old return into a new selection,
transfer source, run a teacher model or authorize training. For another preparation,
choose a fresh output directory. Exit status 2 while qualified review/training gates
remain pending is expected. Successful preflight and worksheet outputs remain
available and separately marked complete. Earlier technical refusals retain their
aggregate blockers; do not bypass them.

V2 freezes 48 initial **records**, then adds required conflicts and approved same-split
pair members. Mandatory conflicting-code additions use training alone; validation
labels cannot influence them. All four available languages receive turns when the
budget permits; rare-language exhaustion redistributes remaining turns. Each pair
member needs separate review. Initial draw flags, additions, hashes and category
coverage make the exact choice auditable.

This is a purposive quality tranche, not a population sample. Original labels/CWEs
can stratify selection; model outcomes and annotation acceptability cannot. Source
coverage does not guarantee repository diversity. Inspect concentration, missing
categories, parser failures and complete-pair yield before scaling. Do not remove
difficult cases to improve acceptance. No new private packet is automatically
authorized for external transfer. The historical scientific protocol is unchanged;
this new preparation does not freeze or activate a training experiment.

## What remains deliberately unchanged

The foundation, decision-first prompt, original labels/CWEs/spans/patches, v6 hashes,
validation, calibration policy, matched arms and scientific criteria remain intact.
Field normalization and final accumulation windows were inspected without another
demonstrated defect; no coefficients were tuned. Better evidence can still become
post-hoc explanation without improving detection, so the matched control is essential.

The four optional-context identity refusals remain outside Stage A. No source match
is loosened. Parser corrections do not prove that the 217 real unresolved records
will become extractable or semantically sufficient. Syntax remains distinct from
attacker control, reachability, data flow and safety. Owner approval is recorded
separately from candidate-bound qualified assessments; no qualifications, per-claim
justifications or human timing are invented. The 11 AI disagreements are not 11
established label errors.

## Useful data before more data

First priority is the **already governed Python, JavaScript and TypeScript training
material** missing from the first Go-only pilot. The corrected preparation exposes
existing material without another acquisition pipeline. Actual semantic yield,
review burden and complete-pair yield must be measured locally. Do not extrapolate
the first pilot's acceptance rate or treat the original 2,962 token checks as
validation of new explanations.

Two external sources merit later metadata/rights/overlap assessment, not immediate
ingestion. Primary repositories and license files were opened on 2026-12-05:

| Candidate | Verified publisher description | Limitation / proposed use |
|---|---|---|
| [Vul4Py](https://github.com/tabudz/vul4py) | 100 Python cases, vulnerable/fixed revisions, exploit and functional tests; project [MIT license](https://github.com/tabudz/vul4py/blob/main/LICENSE). | Potential behavioral checks for selected claims. The plausible-patch rule permits functional return code 999, which alone is not proof of passed functional tests. Reproduction and upstream rights remain unverified. |
| [PatchEval-Verified](https://github.com/bytedance/PatchEval) | Updated 230-case Go/JavaScript/Python repair set with Docker evaluation environments; project [Apache-2.0 license](https://github.com/bytedance/PatchEval/blob/main/LICENSE). | Authors warn that original reference fixes may fail strengthened tests. Full-repository repair differs from excerpt classification. No verified TypeScript yield; no reason to download all images or treat fixes as safe negatives. |

Harness licenses do not establish rights to every incorporated upstream source.
Before acquisition/execution, freeze source revisions, check advisory aliases,
repository/fork groups, revisions and patch/code overlap against historical metadata
and protected reservations, and resolve per-source permissions. Protected source
exports remain unopened. Candidates may be more valuable as independent confirmation
than training data; freeze their role before examining model outcomes. No net-new
eligible count, oracle pass rate or Sentinel improvement has been measured.

Dynamic checks would require separate authorization and isolation; Stage A never
executes scanned code. One exploit/fix test supports a bounded claim, not general
safety. Neither corpus was downloaded/integrated and no new labels were generated.

## Verification and strongest alternative interpretation

Regressions cover legacy golden hashes, typed-label tampering, direct/indirect dispute
clearing, runtime-config changes, adversarial stratum counts, training-only conflict
additions, version mismatch, private atomic output, incomplete artifacts and the
composed preparation/reopen path. Linux jobs exercise actual sandbox isolation and
the SHA-pinned tokenizer. See exact PR-head CI for final counts/skips; synthetic
fixtures alone are not AWS validation.

Final local v7 regression run: 538 passed, five skipped for the unavailable real
sandbox or pinned tokenizer. A full local run found ten macOS-specific failures
in older sandbox/resource-limit, GNU-shell and `zcat` paths; the exact same ten
were reproduced in a detached unchanged baseline worktree. They were not hidden,
weakened or attributed to v7. Supported Linux CI remains the full-suite authority.

Independent review found the trailing-LF issue, which was corrected and retested.
The authorized real packet passed byte/reference checks without executing or
host-parsing private code. Full AWS import, new-tranche counts, qualified review
yield, new-target token budgets and GPU behavior remain unmeasured.

These fixes improve faithful preparation and integrity. Insufficient visible context
or a misaligned task remain alternatives to the semantic-supervision hypothesis;
better wording cannot repair them. If a diverse local tranche still yields too few
supported complete pairs, stop expansion and assess the missing information instead
of manufacturing explanations or launching another training run.
