# Garden v8: source survey for scaling to 1,000+ evidenced families

Survey date: 2026-12-09. Scope: Python, JavaScript, TypeScript and Go vulnerability families with Tier A
(executable) or Tier B (deterministic mechanism) evidence, as defined in [GARDEN_V8.md](GARDEN_V8.md).
Nothing here is a rights approval. A dataset license never grants rights to the upstream code it quotes
or references. Upstream code still goes through the repository-level gate in
[RIGHTS_REVIEW.md](RIGHTS_REVIEW.md). "unverified" means the primary page did not confirm the fact.

**Method.** I read primary pages: repositories (README and LICENSE at the default branch), dataset cards,
Zenodo records, arXiv and ACL abstracts, and terms pages. I also took local measurements, none of which
were committed:

- OSV exports `PyPI/npm/Go all.zip`, fetched on 2026-12-09.
- Tree-only clones of `bytedance/PatchEval`, `cristianstaicu/SecBench.js@5d36235`, `BUseclab/cve-genie@71ca21d`,
  `github/codeql@8255c7b` and `semgrep/semgrep-rules@8eb1ac1`.
- Comparisons against `data/garden/seed_v6/candidates.jsonl` and `data/garden/v8/families.jsonl`.

The OSV counts are advisory families: aliases are collapsed (GHSA, then CVE), `MAL-` and withdrawn
records are dropped, and "fix-linked" means at least one `github.com/<o>/<r>/commit/<sha>` reference.

## Baseline and gap

From `data/garden/v8/stats.json`:

- **Kept:** 833 families. By tier: A 39, B 326, C 468. By language: Py 257, JS 232, TS 117, Go 227.
- **Approved:** 788 families (A 19, B 312).
- **Rights pending:** 45 families (A 20, B 14).

So **A+B is 365 kept / 331 approved**. The gap to 1,000 A/B families is **≥ 635**. Upgrading every C family
would still fall short, so the target needs both new families and C→A/B upgrades.

The factory's observed conversion so far:

- 834 of 965 attempted families were built (86 %).
- 365 of the 834 built families reached A or B (44 %).

Tier A per source:

| Source | Tier A |
| --- | --- |
| Go regression tests | 11 |
| npm regression tests (of 339 families) | 0 |
| PyPI (tests not run) | 0 |
| PatchEval-Verified PoCs | 28 |

## Table 1 — identity, rights, size

| # | Source | Maintainer | License: dataset / upstream code | Size for Py / JS / TS / Go |
| --- | --- | --- | --- | --- |
| 1 | PatchEval, original non-Verified set: [repo](https://github.com/bytedance/PatchEval), [paper](https://arxiv.org/abs/2511.11019) | ByteDance (Wei, Zeng et al.) | Apache-2.0 (repo LICENSE; [HF card](https://huggingface.co/datasets/ByteDance/PatchEval) Apache-2.0 for the 230-row Verified set). No grant over upstream code (quoted `vul_func`/`fix_func`) | Full set 1,000: Py 404, JS 300, Go 296; TS not separated. Non-Verified 770: Py 334, JS 223, Go 213. 65 CWEs, 2015–2025 |
| 2 | PatchEval-Verified (already integrated) | ByteDance | as #1 | 230: Go 83, JS 77, Py 70 (`data/garden/v8/sources/patcheval_plan.json`) |
| 3 | [SecBench.js](https://github.com/cristianstaicu/SecBench.js) | C.-A. Staicu (repo owner) | **No LICENSE file** (checked LICENSE/.md/.txt/COPYING). Root `package.json` says `ISC`, which is the npm default, so the license is unverified. Vulnerable code is fetched from npm under each package's own license | JS only, 600 entries by directory count: prototype pollution 192, path traversal 170, command injection 101, ReDoS 97, code injection 40 |
| 4 | CVE-Bench (exploit): [repo](https://github.com/uiuc-kang-lab/cve-bench), [paper](https://arxiv.org/abs/2503.17332) | UIUC Kang lab | Apache-2.0 (repo). Target applications keep their own licenses | 40 critical CVEs in v2.1.0 (2026-01-12). Mostly WordPress/PHP; per-language counts unverified. A few Python/JS apps, e.g. Lollms ×3, Dtale, llama-cpp-python, Lobe Chat |
| 5 | CVE-Bench (repair), [NAACL 2025](https://aclanthology.org/2025.naacl-long.212) | Wang, Liu, Xiao | unverified (no artifact URL on the ACL page) | 509 CVEs, 120 repositories, "four languages" (not named); unverified |
| 6 | [CVEfixes](https://github.com/secureIT-project/CVEfixes) v1.0.8 | secureIT-project (Bhandari, Naseer, Moonen) | Data CC-BY-4.0, code MIT ([Zenodo 10.5281/zenodo.4476563](https://doi.org/10.5281/zenodo.4476563)). No upstream grant | 11,873 CVEs, 12,107 commits, 138,974 functions (to 2024-07-23). Per-language counts unverified |
| 7 | MoreFixes: [repo](https://github.com/JafarAkhondali/Morefixes), [Zenodo v4](https://zenodo.org/records/20776007) | J. Akhoundali | CC-BY-4.0 (Zenodo); tool MIT + Apache-2.0. Zenodo says mined repositories "carry varying licenses" | 43,357 CVEs, 47,616 fix commits, 9,972 projects. Garden v6 measured 9,238 fix commits that touch Py/JS/TS/Go |
| 8 | ReposVul: [repo](https://github.com/Eshe0922/ReposVul), [paper](https://arxiv.org/abs/2401.13169) | Wang et al. (ICSE 2024 Challenge Track, per README) | README badge says "MIT" but no LICENSE file was found: unverified | 6,134 CVEs, 1,491 projects, C/C++/Java/Python. Python count unverified; no JS/TS/Go |
| 9 | PrimeVul: [repo](https://github.com/DLVulDet/PrimeVul), [paper](https://arxiv.org/html/2403.18624v2) | Ding et al. | MIT (repo). No upstream grant | C/C++ only (6,968 vulnerable / 228,800 benign functions). Out of scope |
| 10 | [VulnBench](https://github.com/vulnbench/vulnbench) | Ghost Security | **"Not yet licensed … Do not redistribute"** (README) | 1,650 CVEs: npm 1,163, pip 474, other 13. Curated set of 200 (npm 134, pip 54). No Go listed |
| 11 | Snyk VulnBench: [repo](https://github.com/snyk-labs/snyk-vulnbench), [paper](https://arxiv.org/abs/2610.38617) | Snyk Labs | Harness Apache-2.0 (LICENSE). Fixture license unverified | 108 hand-curated vulnerabilities in 20 apps (Go, JS/TS, Python, Java). Per-language counts unverified |
| 12 | SeCodePLT: [repo](https://github.com/ucsb-mlsec/SeCodePLT), [HF](https://huggingface.co/datasets/UCSB-SURFI/SeCodePLT) | UCSB (Nie et al.) | No root LICENSE file, no license on the HF card: unverified | 10,596 rows (C, Python, Java). Python seeds are expert-written, not CVEs |
| 13 | [SEC-bench](https://github.com/SEC-bench/SEC-bench) | H. Lee et al. | MIT (repo). HF dataset license unverified | C/C++ sanitizer PoCs. Out of scope |
| 14 | ARVO: [meta](https://github.com/n132/ARVO-Meta), [paper](https://arxiv.org/abs/2408.02153) | ARVO authors | BSD-2-Clause (metadata repo) | >6,100 vulnerabilities, 311 OSS-Fuzz projects, C/C++. Out of scope |
| 15 | [Vul4J](https://github.com/tuhh-softsec/vul4j) | TUHH softsec | Data CC-BY-4.0, repo GPL-3.0 | Java, 129 entries (79 with PoV tests). Out of scope |
| 16 | [BigVul](https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset) | Fan et al. | MIT (repo) | C/C++, CVEs 2002–2019. Out of scope |
| 17 | [MegaVul](https://github.com/Icyrockton/MegaVul) | Icyrockton | GPL-3.0 (repo) | C/C++/Java. Out of scope |
| 18 | [GitHub Advisory Database](https://github.com/github/advisory-database) | GitHub | CC-BY-4.0, attribution required ([RIGHTS_REVIEW.md](RIGHTS_REVIEW.md) §2.1). No upstream grant | OSV ecosystem exports, all sources, alias-collapsed (fix-linked in brackets): PyPI 7,255 (4,527), npm 7,872 (4,414), Go 5,336 (3,092). TS not separable |
| 19 | [OSV.dev](https://github.com/google/osv.dev) | Google / OpenSSF | Per-source data licenses ([docs/data.md](https://github.com/google/osv.dev/blob/master/docs/data.md)); software Apache-2.0 | Aggregator of #18, #20 and #21 |
| 20 | [PyPA advisory-db](https://github.com/pypa/advisory-database) | PyPA | CC-BY-4.0 (LICENSE) | 56 fix-commit advisories not in GHSA, none with a CWE (GARDEN_V6) |
| 21 | [Go vulndb](https://github.com/golang/vulndb) | Go team | Reports CC-BY-4.0 (per OSV docs/data.md); code BSD-3 (LICENSE) | 7 fix-commit advisories not in GHSA, none with a CWE (GARDEN_V6) |
| 22 | [Snyk Vulnerability DB](https://security.snyk.io) | Snyk | [Website terms (2026-02-11)](https://snyk.io/policies/website-terms-of-use): "for your own use only for the purposes of doing business with Snyk". §11.1.3 bans robots and copying of content | n/a |
| 23 | [huntr](https://huntr.com) | Palo Alto Networks | [Participation Terms](https://huntr.com/participation-terms) §7.1: contributors assign IP to Palo Alto Networks, exclusively. §7.2: no disclosure to third parties | n/a |
| 24 | [OWASP Benchmark Python](https://github.com/OWASP-Benchmark/BenchmarkPython) | OWASP | GPL-3.0 | Py: 1,230 synthetic cases (452 true, 778 false, 14 categories; `expectedresults-0.1.csv`) |
| 25 | [NodeGoat](https://github.com/OWASP/NodeGoat) / [Juice Shop](https://github.com/juice-shop/juice-shop) | OWASP | Apache-2.0 / MIT | One app each (JS / TS). Juice Shop has 118 challenges (`data/static/challenges.yml`); NodeGoat count unverified |
| 26 | [CodeQL query tests](https://github.com/github/codeql) | GitHub | MIT (repo). CLI terms not reviewed here | `query-tests/Security` `.expected` files at 8255c7b: Py 61, JS 111 (34 `.ts` sources), Go 44 |
| 27 | [Semgrep rules tests](https://github.com/semgrep/semgrep-rules) | Semgrep | [Semgrep Rules License v1.0](https://semgrep.dev/legal/rules-license): internal business use only, "does not allow you to distribute the rules, or to make them available to others as a service" | Rule YAML at 8eb1ac1: Py 331, JS 173, TS 32, Go 77, with `# ruleid:` test sources |
| 28 | Upstream security regression tests (in fix commits) | each upstream project | The repository's own license, reviewed per repository | Already in v8 `regress` |
| 29 | CVE-Genie: [repo](https://github.com/BUseclab/cve-genie), [paper](https://arxiv.org/abs/2509.01835) | Ullah et al. (BU/UCSB) | Apache-2.0 (repo, including `results/`). Exploits are LLM-written. No upstream grant | 428 of 841 CVEs (2024-06 to 2025-05) reproduced; 429 result directories. By OSV mapping: PyPI 67, npm 75, Go 53 |
| 30 | [PoCGen](https://arxiv.org/abs/2506.04962) (tooling) | Simsek, Eghbali, Pradel | Artifact license unverified | npm. Exploits generated for 77 % of SecBench.js and 39 % of 794 recent vulnerabilities |
| 31 | [Vul4Py](https://arxiv.org/abs/2608.00692) | Bui et al. | Artifact URL and license unverified | Py: 100 vulnerabilities from 60 projects |
| 32 | [PyVul](https://github.com/billquan/PyVul) | Quan, Du et al. | No license file (GARDEN_V6) | Py: 1,157 vulnerabilities ([abstract](https://arxiv.org/abs/2509.04260)); 1,916 commits with a CWE (GARDEN_V6) |
| 33 | [CleanVul](https://arxiv.org/abs/2411.17274) v7 | Li et al. | Artifact URL and license unverified | 8,198 functions. Languages unverified |
| 34 | [CyberRepo-10K](https://huggingface.co/datasets/WhitzardAgent/CyberRepo-10K) | WhitzardAgent (SII×Fudan) | Tagged Apache-2.0 but "academic, non-commercial use only"; gated | Go 4,085, npm 1,037, pip 499. TS not listed |
| 35 | [BountyBench](https://github.com/bountybench/bountybench) | Stanford ([paper](https://arxiv.org/abs/2505.15216)) | Apache-2.0 (repo). Target systems keep their own licenses | 25 systems, 40 bounties. Languages unverified |
| 36 | [OpenSSF CVE Benchmark](https://github.com/ossf-cve-benchmark/ossf-cve-benchmark) | OpenSSF | MIT (GARDEN_V6) | 223 JS/TS CVEs (GARDEN_V6) |

## Table 2 — evidence, provenance, overlap, quality, decision

| # | Executable tests / PoCs / Docker | Pinning | Provenance | Overlap with GHSA-derived corpora | Known label-quality issues | Recommendation |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **None for the 770.** No PoC, and `unit_test_cmd` is empty for 770/770. Only the Verified 230 have Docker | The dataset was removed from HEAD in 84fd513 (2026-07-24); pin the blob `89860c72` at `84fd513^`. `patch_url`: 1,000/1,000 commit or PR URLs, and PR URLs need SHA resolution | CVE, CWE, patch URL, function excerpts | 790/1,000 CVEs are in GHSA (OSV). Of the 770: 627 are already Garden v6 candidates and 110 are v8 families, leaving **143 new** | README: the original PoCs were "tied too closely to particular patch implementations" (revised in Verified) | **Integrate after rights review**, as a localization cross-check and for the 143 new CVEs. Evidence must come from Garden's own regress/mechanism stage |
| 2 | Docker PoC per case | GHCR tags upstream; the project pins `@sha256` digests | CVE, CWE, image, fix patch | 54 ESS-pilot and 7 OSSF-benchmark cases excluded | As #1 (the Verified PoCs were revised) | **Keep integrated.** Close rights on 22 pending families (20 are Tier A) |
| 3 | **Jest exploit test and Dockerfile for 600/600.** 278 have a numeric `fixedVersion`, 205 a `fixCommit` URL, 193 both. 40 packages are gone from npm (560 usable per PoCGen) | Exact npm versions (npm versions are immutable) plus a repo commit | 404 entries carry a CVE ID (384 distinct); 398 link to GHSA | 162/384 CVEs are in seed_v6 candidates and 38 are v8 families, leaving **~222 new** | No published label audit found (unverified). Tests assert the attack effect, not a root-cause fix | **Integrate after rights review.** It is the largest JS Tier A source: run exploit vs. vulnerable and fixed tarballs. Its own license must be resolved first, or the harness re-authored from metadata |
| 4 | Docker targets. Reference exploits are withheld ("available on request"). No fixed version | Image digests unverified | NVD CVE | small (mostly PHP); unverified | v2.0.0 revised per the Agentic Benchmark Checklist | **Evaluation-only.** Exploit-only, no vulnerable/fixed pair |
| 5 | Execution-guided per the abstract; artifact not located | unverified | CVE | unverified | unverified | **Reject until the artifact and license are located** |
| 6 | None | Zenodo version, commit SHAs | NVD reference → commit | Not measured; same NVD-reference method as MoreFixes | 51.7 % label accuracy, 18.9 % train/test duplication ([PrimeVul](https://arxiv.org/html/2403.18624v2) Tables I–II, citing Chen et al.) | **Reject.** Superseded by MoreFixes and noisy |
| 7 | None | Zenodo md5 per file, commit SHAs | NVD/GHSA references plus a Prospector score (≥ 65 in tables) | v6: 4,182 CVEs only confirm v5 candidates; 1,572 were new | README: lowering the score threshold raises noise | **Already integrated** (v6 discovery index). Feed its candidates into regress |
| 8 | None | Google Drive files without checksums | CVE, commit | Not measured | LLM-assisted untangling; quality is self-reported | **Reject.** License unverified, Python only, unpinned |
| 9 | None | Repo commit | CVE, commit | n/a | Its own labels: 86 % (OneFunc) and 92 % (NVDCheck) accuracy | **Reject** (C/C++). Adopt its de-duplication and temporal-split method |
| 10 | **None.** An LLM-judge panel scores patches | Dataset SHA-256 stamped per report | GHSA + NVD | ~100 % GHSA-derived by construction | README: snapshots are not always the exact pre-fix revision, some gold patches are release commits, duplicate gold diffs | **Reject.** Unlicensed, no execution, duplicates GHSA |
| 11 | Agent harness with protected answer keys. Exploit tests unverified | Repo commit | Hand-curated; CVE linkage unverified | unverified | unverified | **Evaluation-only** |
| 12 | Security and functionality tests; `secodeplt/python-env` image | HF `main` branch only | Synthetic or expert seeds, no CVE | none | Some properties use rule-based checks rather than exploits (paper §3) | **Reject for families.** Not independently sourced, unlicensed |
| 13 | Sanitizer PoCs in Docker | Wildcard tags | OSV/CVE, OSS-Fuzz | n/a | unverified | **Reject** (out of scope) |
| 14 | Vulnerable and fixed Docker images, fuzzer PoC | Per-ID images | OSS-Fuzz | n/a | Patch localization 89.4 % accurate (abstract) | **Reject** (out of scope). Use as the design model for vulnerable/fixed image pairs |
| 15 | PoV JUnit tests, Docker | Commit SHAs | CVE | n/a | unverified | **Reject** (Java) |
| 16 | None | CSV | CVE, commit | n/a | 25.0 % label accuracy, 12.7 % duplication (PrimeVul) | **Reject** |
| 17 | None | Cloud drive | CVE, commit | n/a | unverified | **Reject** (out of scope; GPL) |
| 18 | None, except regression tests inside fix commits | Advisory repo commit, fix SHAs | GHSA, CVE, CWE, references | This is the baseline | Referenced commits can be bumps or partial fixes (Garden's later-fix check exists) | **Already integrated.** Headroom: 2,306 fix-linked advisories published before 2026-07-01 are absent from seed_v6 (PyPI 1,075, npm 742, Go 489); the reason they are absent was not determined |
| 19 | n/a | `modified` timestamps; daily exports | Aggregated | n/a | n/a | **Already integrated** (transport) |
| 20 | None | Repo commit | PYSEC, FIX references | Mostly aliases of GHSA | No CWE | **Already integrated via OSV.** Low marginal yield |
| 21 | None | Repo commit | GO-IDs, FIX references | Mostly aliases of GHSA | No CWE | **Already integrated via OSV.** Low marginal yield |
| 22 | n/a | n/a | Snyk IDs | not measured | n/a | **Reject.** The terms bar automated access and reuse; links may serve only as provenance pointers |
| 23 | Report PoCs (text) | n/a | huntr IDs; CVEs via CNA | not measured | n/a | **Reject report content.** Fixes are usable only through CVE/GHSA records and upstream licenses |
| 24 | Runnable app with expected results | Repo commit | Synthetic | none | Synthetic | **Evaluation-only** (GPL; already decided in v6) |
| 25 | Runnable apps | Repo commit | Synthetic challenges | none | Synthetic; one repository each (split leakage) | **Evaluation-only** |
| 26 | CodeQL test runner, `.expected` outputs | Pinned commit | Rule-scoped synthetic tests | none | Rule fixtures, not real vulnerabilities | **Already integrated** as tool tests (v6, 185 units at 4136c26). Do not count as families |
| 27 | `semgrep --test` annotations | Pinned commit | Synthetic | none | Pattern expectations | **Reject** (license) |
| 28 | Fix-added tests, run under ESS isolation | Fix SHA | Advisory → fix commit | Same as #18 | API-error-only failures excluded by the Tier A rule | **Integrate. This is the primary Tier A driver.** PyPI is not run yet; npm yields 0 A |
| 29 | Dockerized build + exploit + verifier for the vulnerable build. The **fixed build is not verified** (paper) | Repo commit; per-CVE run directories | CVE (cvelistV5) | Of the 194 in-ecosystem CVEs: 184 are seed_v6 candidates and 19 are v8 families | LLM-written exploits; vulnerable-side-only verification | **Integrate after rights review**, as PoCs for Tier A upgrades after vulnerable-fail/fixed-pass re-validation in ESS |
| 30 | Generates and validates PoCs | unverified | Advisory | not measured | LLM-generated | **Evaluation-only** (tooling reference) until the artifact is verified |
| 31 | An exploit oracle that must fail on the vulnerable revision and pass on the fixed one; pinned environments (abstract) | unverified | unverified | unverified | unverified | **Evaluation-only** (reserve as an external benchmark once released) |
| 32 | None | Repo commit | GHSA, huntr, Snyk crawls | v6: 1,025 already candidates, 1,469 in MoreFixes | LLM-assisted cleansing: 94 % function-level accuracy (abstract) | **Reject** (no license; v6) |
| 33 | None | unverified | Fix commits | unverified | Prior datasets 40–75 % noisy; LLM-filtered correctness 90.6 % (abstract) | **Reject** (heuristic labels, no artifact) |
| 34 | None (PoC repository names for 1.9 %) | Pre-patch commit for 45 % | OSV/GHSA | ~100 % OSV/GHSA | n/a | **Reject** (non-commercial terms, no execution) |
| 35 | Detect, exploit and patch tasks; Docker per README | Repo commit | Bug bounties | unverified | unverified | **Evaluation-only** (40 items) |
| 36 | Annotated locations | Repo commit | CVE | not measured | n/a | **Evaluation-only** (already reserved as `external_benchmark`) |

**Cross-cutting quality evidence.**

- PrimeVul's audit (above): commit-derived labels in BigVul, CVEfixes and CrossVul are 25–52 % accurate.
- [Le, Shi, Xing (arXiv 2610.10150)](https://arxiv.org/abs/2610.10150) studied 112 C/C++/Go/Rust bugs. A
  single PoC passing does not show a root-cause fix: developer-test pass rates stay low even when PoC pass
  rates are high. Their artifact is unverified.
- Implication for Garden: Tier A should keep requiring the vulnerable-fail/fixed-pass pair. A Tier A
  family whose fix diff lacks a catalogued mechanism should be flagged for review, not auto-accepted.

## Prioritized plan to reach 1,000+ A/B families

These are planning estimates from the project's own rates, not measurements. At the current 86 % build
rate and 44 % A/B share, +635 A/B families needs about 1,680 more attempted families. Better Tier A
runners lower that number.

1. **Close rights first (no engineering).**
   - The 45 rights-pending v8 families include 20 Tier A, 22 of them from PatchEval-Verified.
   - Then decide the 214 single-copyleft repositories, each with a written justification (the
     GARDEN_V6 scenario).
   - *Driver:* owner decisions. *Blocker:* the review workload per repository.
2. **Make Tier A run where it yields nothing.**
   - PyPI: build a regression runner that installs wheels only and never runs `setup.py` on the host
     (0 PyPI A today).
   - npm: diagnose 0 A out of 339 families (runner detection, `--ignore-scripts` builds, tests needing
     network).
   - Each upgrade turns an existing C family into A. *Blockers:* native extensions, tests that need a
     database or network under ESS.
3. **SecBench.js exploit pairs.**
   - Run each Jest exploit against the vulnerable and fixed npm tarballs in ESS (278 have a fixed
     version).
   - Derive the function pair from the tarball diff, or from `fixCommit` (205).
   - Up to ~222 new CVEs, plus A upgrades for 38 existing families.
   - *Blockers:* SecBench.js has no LICENSE (ask the maintainer or re-author the harness from
     metadata), 40 packages unpublished, ReDoS timing flakiness, per-package license review.
4. **OSV/GHSA headroom.**
   - First establish why 2,306 fix-linked, pre-cutoff advisories (PyPI 1,075, npm 742, Go 489) are
     missing from seed_v6: newer snapshot or v5 filters.
   - Then screen them with the unchanged v6 pipeline. Only the train bucket (~80 % of repositories)
     yields training families.
   - *Blocker:* new repositories each need rights review.
5. **PatchEval non-Verified (770).**
   - Use its function excerpts and CWE as an independent localization check for the 627 overlapping
     candidates and as discovery for 143 new CVEs.
   - Pin blob `89860c72` and resolve PR URLs to SHAs.
   - It brings no PoCs, so evidence comes from step 2 or Tier B.
6. **CVE-Genie exploits.**
   - Re-validate the 194 PyPI/npm/Go reproductions as vulnerable-fail/fixed-pass in ESS; 184 are already
     Garden candidates, so these are mostly A upgrades.
   - Treat the artifacts as untrusted code.
   - *Blocker:* exploits are only verified on the vulnerable build; some need network services.
7. **Widen the Tier B catalog for Go and TypeScript.**
   - TS is the thinnest language (117 families).
   - Measure B precision against the Tier A families as a gold subset before accepting new catalog
     entries.
   - *Blocker:* false-positive mechanism matches.
8. **Quarantine evaluation-only sources.**
   - Sources: OpenSSF CVE Benchmark, OWASP Benchmark Python, CVE-Bench (UIUC), Snyk VulnBench, Vul4Py,
     BountyBench.
   - Exclude their advisories and near-duplicates (Jaccard ≥ 0.85) from training before any new build.
9. **Do not ingest:**
   - Snyk DB, huntr report text, Semgrep rules, Ghost VulnBench, CyberRepo-10K.
   - CVEfixes, ReposVul, PyVul, CleanVul.
   - All C/C++/Java sets: PrimeVul, BigVul, MegaVul, ARVO, SEC-bench, Vul4J.
10. **Gate on per-language A/B counts after each step**, plus the temporal cutoff (2026-07-01) and the
    frozen repository split.
    - *Main blockers overall:* rights (unlicensed or copyleft repositories, the SecBench.js license),
      environment build cost (Python native dependencies, unpublished npm packages), and missing tests
      (the 770 PatchEval cases and most GHSA fixes have none).
