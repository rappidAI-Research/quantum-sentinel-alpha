# Garden expansion candidate X1 (2026-12-17)

X1 adds new external data and evidence beside Garden v8.2 without changing it. The curated v8.2 export, its r2 candidate, the ledger and both SFT configurations reproduce byte for byte. **Nothing in X1 is training data.** Every new record sits in a review area, and `sentinel.sft.gates` counts their line hashes as Garden content, so no ungoverned configuration can train on them.

Code: `sentinel/garden/x1/`. Committed records (identifiers, hashes, statuses; no code): `data/garden/x1/`. Private review area: `runs/garden_x1/review/`.

```bash
python -m sentinel.garden.x1 acquire
```

```bash
python -m sentinel.garden.x1 build
```

```bash
python -m sentinel.garden.x1 verify
```

`acquire` fetches the pinned sources. `build` also fetches each SVEN pair's upstream commit (train and validation buckets only). `verify` recomputes everything and compares it byte for byte.

## 1. Source survey

Survey date: 2026-12-17. It extends the 36 sources of [GARDEN_V8_SOURCES.md](GARDEN_V8_SOURCES.md) and the v6 checks ([GARDEN_V6.md](GARDEN_V6.md) § 1); their decisions stand. The machine-readable registry is `data/garden/x1/sources.json`, 26 entries with pin, license, annotation method, verification, size, duplication and decision.

**Method.**
- Licenses were read from the LICENSE file at a pinned commit (`git ls-remote` + raw file).
- Annotation methods come from the papers. SVEN and SafeCoder were read in full text.
- Counts were measured locally at the pins.
- "unverified" means the primary source did not confirm the fact.

**Accepted:**

| Source | Pin | License | Evidence it adds | Use |
| --- | --- | --- | --- | --- |
| Go vulndb, REVIEWED reports | `f764e30` | data CC-BY-4.0, code BSD-3 | The Go security team names the vulnerable functions. Human-reviewed, function level | Supporting evidence for curated v8.2 Go families (§ 2) |
| SVEN Python pairs (CCS 2023) | `e8449a0` | MIT for the compilation; upstream per repository | The authors manually inspected each commit and kept true security fixes. Record level | Review-area records (§ 3) |

**Deferred or next candidates:**
- **SafeCoder** (`1bf9d57`, MIT): commit-level CodeQL confirmation, with every changed function labelled.
- **CodeQL query-help examples** (`7ead81f`, MIT; `github/codeql` is already owner-approved): expert-written good/bad pairs, rule-scoped.
- **SAP Project KB** (`3f7ce8c`, Apache-2.0): manual fix-commit statements; languages not measured.
- **Pysa taint tests** (`d5614e0`, MIT): rule-scoped fixtures.
- **JsVul**: re-review recommended. A newer paper describes targeted manual verification, which v6 did not see.

**Rejected, with the reason:**
- PySecDB: non-commercial, request-only terms.
- PyVul: no license.
- CrossVul: about 51 % label accuracy; license unconfirmed.
- VUDENC: keyword labels; SVEN's curated subset is used instead.
- VulnCode-DB: archived, no data snapshot found.
- MITRE CWE examples: Python 36 bad / 16 good, JavaScript 12 / 10, Go 5 / 2; mostly fragments.
- OWASP Cheat Sheets: CC-BY-SA, prose.
- Sonar RSPEC: terms not reachable.
- eslint-plugin-security: API-pattern tests.
- DVNA / DVPWA: single apps with attack walkthroughs.
- BaxBench: exploit-based.
- CyberSecEval: Llama license.
- SecLLMHolmes: GPL-3.0.
- CyberNative DPO: LLM-generated.

**Evaluation-only:** Juice Shop coding challenges, SecurityEval, CWEval and the OpenSSF CVE Benchmark (unchanged).

**Blocked:** GitHub's curated `vulnerable_functions`.
- The field exists only in the REST API, and this environment refuses that path.
- None of the 38,632 reviewed advisory files at `f047bf4` carries it.

**Excluded by rule:** exploit collections (SecBench.js, CVE-Genie, CVE-Bench, BountyBench) and offensive material.

## 2. Go vulndb: supporting evidence for curated v8.2 families

A family is matched through its GHSA or CVE aliases. For each family, the strongest report is kept.

| Class (157 curated Go families) | Families | `finding` records |
| --- | ---: | ---: |
| Reviewed symbols name the target function, and the report lists the family's fix commit | 41 | 75 |
| … same, with a different fix link | 6 | 11 |
| Reviewed symbols name other functions | 7 | 14 |
| Reviewed, no symbols | 8 | 16 |
| Unreviewed | 86 | 151 |
| No report | 9 | 16 |

**Level.** This is supporting evidence per family. It supports the `finding` record of the vulnerable version, not the abstention items. It is not verification:
- `vulnreport symbols` may propose the functions changed by the fix (vulndb `doc/triage.md`). Garden localizes with the same rule, so the human review is the only independent part.
- No tier and no record changes.

**Mismatches.** The 7 families whose reviewed symbols name other functions are not contradictions. Reports often name an exported entry point instead of the changed helper, for example `create` versus Garden's `createInDir`, or `Decode` versus `doPBMAC1`. They are listed for review.

**Discovery pool** (measured, not built). These are REVIEWED reports with symbols in owner-approved train-bucket repositories, before the cutoff:
- 107 are Garden v6 candidates that never became families. Most failed extraction; the reviewed symbols could resolve which function is meant.
- 37 are new to Garden.

Building them needs a symbol-guided localization in the factory. That is not done here.

## 3. SVEN: review-area records

`sentinel/garden/x1/sven.py` has the rules in order. The code of every record is re-read from the upstream commit, and it must equal SVEN's copy.

| | Pairs |
| --- | ---: |
| SVEN Python pairs (CWE-89 204, CWE-78 102, CWE-79 41, CWE-22 33) | 380 |
| Holdout-bucket repository (never fetched) | −33 |
| Upstream repository or commit unavailable | −11 |
| Repository or commit reserved for evaluation (v8 evaluation families, ESS pilot, v8.1 cohort pools, reservation) | −10 |
| Upstream function differs from SVEN's copy | −5 |
| Function length outside 3–150 lines | −3 |
| Duplicate / near-duplicate within SVEN | −3 / −3 |
| Near-duplicate of a curated v8.2 record; fix commit already a Garden family; repository blocked by the owner | 0 (checked) |
| **In the review area** | **312 pairs = 624 records (train 576, validation 48)** |

The 312 review pairs come from 107 repositories. No repository is in both splits. Counts are by the first rule that applies.

**Rights.** These are detected at the fix commit; detection is not approval.

| License at the commit | Pairs |
| --- | ---: |
| No license file | 140 |
| Permissive | 131 |
| Strong copyleft (AGPL-3.0) | 28 |
| Weak copyleft | 2 |
| Unknown | 1 |
| Approved repository, but the approved license file differs at this commit | 3 |
| Approved repository with a bound license | 7 (2 of them are also Garden v6 candidates) |

**Records.**
- Each pair yields two records in the v8 export contract (`validate_records`), function only (`A_isolated`):
  - the vulnerable version: `finding`, SVEN's CWE, the lines the fix replaces;
  - the corrected version: `no_finding`.
- The evidence sentences are Garden's localization templates. No semantic analysis is generated.
- Tier C as Garden defines it (no execution or mechanism evidence was computed). The evidence level is recorded separately: record-level manual curation by a third party, re-traced upstream, not re-checked by a person here.

**Limitations seen in samples:**
- Many repositories are coursework or hobby projects; 140 pairs have no license.
- At least one repository is an offensive tool: a function that builds a backdoor command.
- Some labels are debatable, for example `"... %i" % ID`, where integer formatting blocks injection.

The owner's per-repository review must judge purpose and label, not only the license.

## 4. What did not change, and how it is protected

- Garden v8.2:
  - The baseline and r2 manifests, the ledger and both readiness records reproduce byte for byte.
  - No v8.1 or v8.2 file was touched.
- Gate:
  - `data/garden/x1/review_manifest.json` is in `OPTIONAL_GARDEN_MANIFESTS`, so its line hashes are Garden content.
  - Without a governed manifest and its approvals, training on them is refused.
  - No approval was set.
- Protected data:
  - No cohort, holdout or sealed file was read.
  - Separation rests on the frozen salted repository buckets: holdout repositories are never fetched, and validation-bucket pairs stay validation records.
  - Repositories and commits reserved for evaluation are excluded: the frozen v8 evaluation families, the ESS pilot, both v8.1 cohort pools and the owner's evaluation reservation (the identifiers `sentinel.garden.v81.intake.discover` keeps out of training). They are read only to exclude, and only counts are committed.
- Repositories the owner blocked are excluded.

## 5. Tests

`tests/test_garden_x1.py` builds local git repositories as upstreams, with no network. It covers:
- a pair becoming two contract-valid records with exact line hashes;
- rights blockers, including an approval bound to the license file and a mismatching one;
- an upstream copy that differs from SVEN's;
- holdout repositories never fetched, and validation pairs staying validation;
- Garden-family, evaluation-repository and near-duplicate exclusions;
- duplicates within SVEN;
- a comment-only change;
- determinism and the CLI lifecycle;
- vulndb classification (derived symbols never count) and evidence counting;
- the gate.

**Defects found and fixed.** Each one now has a regression test.
1. *(own tests)* A fix that only adds a comment line counted as a code change. Comparisons now ignore blank lines after comment blanking.
2. *(independent review)* Evaluation-reserved repositories and commits reached the review area. The v8.1 cohort pools and the reservation were not consulted, and 10 pairs were affected. They are now excluded first.
3. *(independent review)* Abbreviated fix SHAs in the Garden registers were not matched. Matching is now by prefix.
4. *(independent review)* An owner's `blocked` decision was dropped, so such a pair looked like an open rights case. A block now excludes the pair and overrides any approval.
5. *(independent review)* vulndb matching was not exact:
   - A bare symbol matched a method of the same name, and the reverse.
   - Withdrawn reports counted as evidence.
   - CVEs assigned by the Go CNA (`cve_metadata.id`) were not indexed.

   None of this changed a current family's class. It would have mattered for standard-library or x/ families.
6. *(independent review)* `verify` ignored the private review area. It now fails when the area differs from the manifest.
7. *(independent review)* An interrupted `acquire` could not be retried.
