# Sentinel Garden v8 — verified semantic dataset

Garden v8 replaces "a label per function" with families whose security property is backed by evidence
tiers. It also reconstructs the program context the decision depends on and supervises the model with facts
it can actually see. The counts below come from `data/garden/v8/stats.json` and `audit.json`. Every number
is produced by the factory; nothing is estimated or hand-entered.

## Sources

| Source | What it contributes | Verification | Rights |
| --- | --- | --- | --- |
| Garden v6 approved fixes (Go, npm, PyPI; 823 fix commits in 598+ repositories) | real CVE/GHSA fixes from owner-approved repositories | upstream regression tests the fix added (Go and npm executed so far), else deterministic mechanism evidence, else contextual | `approved` when the approved license file is unchanged at the used revision |
| PatchEval-Verified (142 eligible cases after the screens) | real CVEs with PatchEval's own PoCs in pinned images | executable PoC (ESS-0 isolation and rules) | `approved` only for owner-approved repositories; everything else `rights_pending` |
| ESS-0 pilot | — | — | excluded everywhere (families, repositories, fix commits, near-duplicate code) |

**Investigated, not yet integrated:**

- PyPI regression tests: they need pure-Python dependency wheels without running `setup.py` on the host.
- SecBench.js and CVE-Bench-style environments.
- OSV advisories newer than the Garden snapshot.

Each needs the same rights and isolation gates first (see Continuation).

## Rules that keep the data clean

- **Splits:** the frozen Garden repository split. Training families come only from train-bucket
  repositories. Validation-bucket families form the frozen v8 evaluation set (`eval_families.json`),
  fixed before any training. Holdout-bucket and post-cutoff fixes are never touched.
- **Garden evaluation roles:** identifiers only (CVE, GHSA). A training family must not share an advisory
  with any Garden evaluation record. A v8 validation family may share one only with the validation bucket's
  own cohorts.
- **One family per advisory:** the strongest tier wins. Near-duplicate vulnerable functions (token-shingle
  Jaccard ≥ 0.85) are dropped, across sources and against the ESS-0 pilot.
- **Code stays out of the repository:** the export is rebuilt on the host. `data/garden/v8` holds
  identifiers, hashes, statistics and audits only.

## Evidence tiers

| Tier | Requirement |
| --- | --- |
| A — executable | A PoC or the fix's own regression test fails at test level on the vulnerable tree (with only the fix's tests overlaid) and passes on the fixed tree. The run uses a disposable container without network, capabilities or writable host mounts. Build, import or network failures, crashes and failures that are only an API error (a test calling a function the fix added) are not Tier A |
| B — deterministic mechanism | The verified fix changes the function under analysis. The corrected version adds a guard, early exit or catalogued safeguard, or removes a catalogued sink. The CWE is consistent: injection, path, query, redirect, request, deserialization and markup weaknesses need an input-derived argument reaching a sink of that class; other weaknesses need a new guard. This is reproducible static evidence (catalog matching by name), not proof of exploitability |
| C — contextual | The fix is localized to the function and the advisory label and CWE are present, but there is neither A nor B evidence |
| Rejected | Not acquirable, no CWE, the change is not in a function (commit-level annotation), the function is too long, or (PatchEval) the PoC contradicts the label |

## Records

Each family yields a vulnerable/corrected pair and, where an unchanged caller exists, an
insufficient-context item (`abstain`). The abstention guarantee: identical visible input in both trees
while the verified outcome differs.

- **Conditions:** A (function only) and B (reconstructed context). B is used only when both pair sides have
  context.
- **Detection target:** the frozen quickeval-review-v2 contract, so evaluation parsing and decision scoring
  are unchanged. The evidence sentence names only identifiers and lines visible in that input. Sentences
  that fail the check are replaced (`evidence_regrounded`).
- **Semantic target (auxiliary):** a structured analysis covering:
  - property, inputs, data flow, conditions
  - observed and missing safeguards
  - decision, CWE, locations, uncertainty

  Every claim cites a visible line.
- **Control target:** the same decision, CWE and lines with minimal evidence, for the matched control.
- **Leakage remediation:**
  - comment-only lines that differ between the versions (they narrate the fix) are blanked, keeping line
    numbers
  - advisory identifiers are redacted

## Current yield (this production pass)

Executed under isolation:

| Source | Processed | Tier A verified | No regression test | Incomplete | Disputed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Go regression tests (approved) | 176 / 223 | 40 | 113 | 17 | 6 |
| npm regression tests (approved) | 293 / 352 | 30 | 147 | 102 | 14 |
| PyPI regression tests (approved) | 174 / 248 | 7 | 81 | 82 | 4 |
| PatchEval PoCs (eligible) | 105 / 142 | 86 | — | 10 | 9 |

The pass stopped when the disk guard tripped, so the remaining fixes are pending, not failed. npm and PyPI
incompletes are mostly dependency installation, unsupported test runners, collection or import failures
and API-only failures. Only test-level failures count.

Corpus (`stats.json`):

| | Families | Tier A | Tier B | Tier C |
| --- | ---: | ---: | ---: | ---: |
| Built (965 attempted, 69 rejected) | 896 | 155 | 305 | 436 |
| **Approved training export** | **801** | **103** | **282** | **416** |
| Rights pending (kept apart) | 73 | 44 | 15 | 14 |

- **Approved pool:** 598 repositories and 146 primary CWEs; Go 225, Python 242, JavaScript 219,
  TypeScript 115 families. 733 train families and 68 frozen evaluation families.
- **Training records:** 3,625 detection (1,445 finding, 1,445 no_finding, 735 abstain) plus 3,625 semantic.
- **Evaluation records:** 336 detection plus 336 semantic.
- **Audit (approved train):**
  - **Length and lexical:** cross-pair length AUC 0.54 (lines) and 0.52 (characters); the
    leave-one-family-out lexical baseline reaches 0.55. Within ranking pairs the length signal is 0.50:
    591 length-neutral pairs, and the other 854 pairs stay unpaired SFT examples.
  - **Fix-revealing text:** fix vocabulary in comments is equal across classes after 1,025 changed
    comment lines were blanked, and no advisory identifier remains in any input.
  - **Evidence:** 132 evidence sentences were re-grounded.
  - **Concentration:** at most 12 families per repository.
- **Training plan (both arms):** 903 optimizer steps, no overlength drops.
  - Primary: 7,250 examples, 9.93 M tokens, 1.39 M supervised; about 3.8 GPU hours, about 7.0 USD.
  - Control: 7,232 examples, about 3.6 GPU hours, about 6.7 USD.
- **No code committed:** a verbatim scan of 438,973 upstream code lines found none in `data/garden/v8`.

**Honest reading.** Approved Tier A + B is 385 families, inside the 200–400 milestone. But only 103 of
them are executable (Tier A); 282 rest on static mechanism evidence (Tier B), which is reproducible but
catalog-based. Tier C (416) is the advisory label localized to the changed function, with grounded
context. It carries a lower exposure weight (0.4) and is not verified evidence.

## Continuation

Every stage resumes where it stopped:

```bash
python -m sentinel.garden.v8.regress run --ecosystem Go
```

```bash
python -m sentinel.garden.v8.regress run --ecosystem npm
```

```bash
python -m sentinel.garden.v8.regress run --ecosystem PyPI
```

```bash
python -m sentinel.garden.v8.patcheval_source run --workers 2
```

Then rebuild and re-assemble:

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json python -m sentinel.garden.v8.factory build
```

```bash
python -m sentinel.garden.v8.assemble build
```

Plan the scale-up with [GARDEN_V8_SOURCES.md](GARDEN_V8_SOURCES.md).

**Not produced yet:** mutation-verified variants (ineffective safeguard, alternative secure mechanism).
They need re-execution per mutant and are the next step for Tier A families.

## Factory (resumable, content-addressed)

```bash
python -m sentinel.garden.v8.patcheval_source run --workers 2
```

```bash
python -m sentinel.garden.v8.regress run --ecosystem Go
```

```bash
python -m sentinel.garden.v8.regress run --ecosystem npm
```

```bash
python -m sentinel.garden.v8.acquire run --workers 4
```

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json python -m sentinel.garden.v8.factory build --workers 3
```

```bash
python -m sentinel.garden.v8.assemble build
```

Isolation and caches:

- PoCs and regression tests run under the ESS-0 container isolation, re-probed before use.
- Dependencies are fetched on the host without running repository code: `go mod download`, and npm with
  `--ignore-scripts`.
- Git objects, Go modules and npm packages are cached by content. A family is rebuilt only when its
  specification or the builder version changes.

Another host rebuilds the same export from the committed metadata and must reproduce
`export_manifest.json` byte for byte:

```bash
bash scripts/garden_v8_aws.sh materialize
```

## Teacher distillation (prepared, not sent)

`python -m sentinel.garden.v8.teacher prepare` writes one request per approved training detection record, a
provider-neutral configuration and a cost estimate. Answers are accepted only if `validate` finds:

- the verified decision and the advisory's CWE
- only visible lines
- only identifiers present in the input

Sending needs `GARDEN_V8_TEACHER_APPROVED=1` and a separately approved provider.

## Training

See [GARDEN_V8_TRAINING.md](GARDEN_V8_TRAINING.md): the detection-first primary arm and the matched control
on Qwen3.5-9B with QLoRA.
