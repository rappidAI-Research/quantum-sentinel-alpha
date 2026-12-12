# Garden v8.1 — dataset design, build and quality assurance (Phases B and C)

Status 2026-12-12. Beta-2 remains the reference. See § 3c for the export, § 3d for supplemental evidence and § 5b for the corrected v2 projection. Earlier estimates below are historical.

## 1. Design decisions and their evidence (docs/GARDEN_V81_RCA.md)

| Change | Root cause | Decision |
| --- | --- | --- |
| Independent, property-scoped hard negatives | R4: every v8 negative is a corrected twin | **built**: structurally verified negatives from the approved fix trees (§ 2) |
| CWE refinement of Class/Pillar labels | R7 | **built, minimal**: only where mechanism evidence fixes a MITRE descendant (4 families); hierarchy-aware CWE scoring is a declared new evaluation metric instead |
| More independent families | R8 | **designed, sized, rights decided** (§ 4): 516 new advisories in previously approved repositories, plus 748 in 179 repositories approved by the owner on 2026-12-11 (`approvals_v81.yaml`); 10 advisories in 9 repositories without a root license file stay pending |
| Minimal (control) targets for the first v8.1 experiment | R5, R6 | **decided** (pre-registration D1); grounded targets return only through D3 |
| Tier C | O4 | **kept as in v8** (weight 0.4 in the primary recipe, uniform in the control recipe): no evidence for or against; removing 51 % of families would confound D1 |
| Abstention share (21 % of detection records) | over-abstention 0.08–0.36 of v8 arms | **kept**; flagged as a β option, not changed without a test |
| Semantic auxiliary records | R6 | kept in the export, unused by the D1 recipe |
| New evaluation cohorts | R1 | **sealed** C1/C2 commitments (§ 5) |

## 2. Property-scoped hard negatives (B2)

**Rule** (`sentinel/garden/v81/negatives.py`, version `-6`). A function U of a family's FIXED tree is a negative for the family's property only when every one of these holds:

1. U is not the analysed function. It lies in a file the fix did not change, has identical text in the vulnerable tree, has 4–150 lines and is no Garden target.
2. U calls an **access** sink of the family's sink class (opening/writing files, executing commands, running queries, redirecting, fetching, emitting markup, deserializing). Path construction alone (`join`) is not a sink here.
3. The sink argument derives from U's parameters.
4. A class-appropriate safeguard protects that argument **structurally**:
   - **nested:** the sink is nested under a condition calling the safeguard;
   - **inline:** the safeguard is called inside the sink's arguments;
   - **assigned:** the argument is assigned from the safeguard's result;
   - **exit:** an early exit before the sink tests a condition calling the safeguard on the argument.
5. **Containment, not normalization.** Path containment requires a non-literal prefix base and a normalized operand. Normalization alone (`abspath`, `realpath`, `Clean`) is no safeguard.

**Labels and records.** The label is `no_finding` *for the family's property*, the same scope as the corrected twins. The evidence is static, never executable proof, so the negatives get Tier B weight. Security-vocabulary comment lines are blanked (line numbers kept), so a comment cue cannot separate them from positives.

**Iterations.** The rules were tightened five times, each time after reviewing a random sample of the mined functions (run 5: every mined function). The review is AI-assisted, not human.

| Run | Negatives | Sampled evidence actually valid | Defect found and removed |
| --- | ---: | --- | --- |
| 1 (fix-matched safeguard, any shared identifier) | 5 of 15 families | — | yield only |
| 2 (+ class catalogue) | 95 | about 6/10 | literal prefix tests (`startswith("http")`), validators that are not redirect checks |
| 3 (literal tests excluded) | 87 | about 6/10 | a merely shared identifier (`basename(x)` for a display name, `open(x)` on the raw value) |
| 4 (structural relations only) | 50 → 24 | about 8.5/12 | normalization treated as a safeguard; unnormalized prefix checks (bypassable with `..`) |
| 5 (containment only, normalized operands) | 20 | about 15/20 (full census); 1 possibly vulnerable | `hasOwnProperty` treated as a prototype-pollution guard; an unrelated outer condition accepted as "nested"; keyword arguments read as assignments |
| 6 (final: the safeguard's own condition must test the sink's value) | **15** | 15/15 (full census, AI-assisted) | — |

Reading: statically verifiable hard negatives with a real safeguard are **rare**. Across 363 eligible families and about 160,000 scanned functions, strict rules yield **15 functions from 9 repositories**:
- path traversal: 9;
- markup/XSS: 6;
- Python 9, Go 6;
- largest contributors: gitea 4, salt 3, agixt 2.

They are a precise but tiny addition: 1.1 % of the 1,331 twin negatives. Independent negatives at scale need a different source (§ 6).

### 2.1 Semantic verification v2 and the training contract (second review, 2026-12-11)

Structural rules are proposals, not proof. `sentinel.garden.v81.verify_negative` decides whether the safeguard governs the exact value the sink receives:
- **Python (AST).** The safeguard must be one of:
  - inline in the sink argument;
  - assigned, with no rebinding before the sink (assignment, loop, with, walrus, del);
  - a terminating early exit on that value;
  - an enclosing `if` body on that value.
- **Path containment** additionally needs a normalized operand and a non-literal base.
- **Go/JS.** Only a whole-argument `sink(safeguard(x))` is accepted; anything else is rejected as unverifiable without language dataflow.
- **Tests.** 22 regression tests include 12 misleading safeguards:
  - discarded result;
  - a different value checked;
  - rebinding after the check;
  - a non-terminating failure branch;
  - an unnormalized prefix check;
  - a literal base;
  - the raw value used after escaping;
  - the sink in the else branch;
  - a boolean used as value;
  - a loop rebinding;
  - a derived argument;
  - a nested function.

**Result.** 10 of the 15 mined negatives verify (5 path, 5 markup). The rejections are:
- `protected_value_rebound_before_sink` (2): one of them is the salt `write`, which recomputes `dest` after the check;
- `no_governing_safeguard` (1): the safeguard protects the copy target, the checked argument is the source;
- `containment_without_normalization` (1): a walrus-normalized value, a conservative false rejection;
- `unverifiable_without_language_dataflow` (1).

**Training contract.** The detection prompt asks for *any* vulnerability, while these labels cover one property. They are therefore **excluded from the global detection SFT** of the Beta export and kept as a verified, property-scoped set for a future property-scoped objective. The negative-only comment blanking of α is removed with them: it was label-dependent normalization.

**Bottleneck.** About 160,000 functions were scanned for 10 verified negatives, so static mining does not scale. What does scale are the corrected twins of every newly verified family (§ 3b): each is a negative for its own advisory property, backed by the fix and, where executed, by its regression test. Two further sources were investigated and not used:
- **Semantics-preserving transformations:** they produce no independent negatives.
- **Authored fixtures:** without independent review they would be AI-authored labels.

## 3. The v8.1-α export

Superseded by the Beta (§ 3b); `python -m sentinel.garden.v81.build --alpha` reproduces it and refuses to overwrite the frozen Beta. It derived the export from the verified v8 export:
- the 4 CWE refinements in targets only (CWE-77 → CWE-78 where every consistent sink is an OS-command call);
- the accepted hard negatives in conditions A and B;
- v8's validation split unchanged.

| v8.1-α (train) | v8 | v8.1-α |
| --- | ---: | ---: |
| Families (vulnerability families) | 721 | 721 |
| Hard-negative units (property-scoped) | 0 | 15 |
| Detection records: finding / no_finding / abstain | 1,330 / 1,331 / 717 | 1,330 / **1,361** / 717 |
| Semantic records | 3,378 | 3,378 (unchanged) |
| Families with a refined CWE (targets only) | — | 4 (CWE-77 → CWE-78) |
| Validation records | 616 | 616 (unchanged) |
| Export manifest SHA-256 | `35c10bc7…` | `690f4562…` (two builds byte-identical) |

Gate results:
- all leakage and near-duplicate gates passed (0 rejections);
- 0 security-comment lines needed blanking;
- the surface-shortcut ROC AUCs moved by ≤ 0.006, and none is flagged.

**Gates.**
- Train families are disjoint from:
  - the frozen v8 evaluation families and their repositories,
  - the ESS pilot (families, repositories, advisories),
  - the sealed v8.1 confirmation commitments.
- No negative is identical to a training positive or a near-duplicate (5-shingle Jaccard ≥ 0.7) of any evaluation function.
- The v8 record contract (`sentinel.train.garden_v8.validate_records`) holds for every record.
- Committed artifacts:
  - `export_manifest.json` (file and per-record SHA-256)
  - `families.json`
  - `sources.json` (source and rights register)
  - `stats.json`
  - `quality.json` (gates, refinements, surface-shortcut ROC AUC before/after)

**Honest reading.** v8.1-α differs from v8 in about 1 % of the training records. It validates the pipeline end to end, but it is **not** a training candidate. D1 waits for v8.1-β (pre-registration, gate G2).

## 3b. Garden v8.1 Beta (measured, 2026-12-11)

`sentinel.garden.v81.intake` processed the 516 new advisories in repositories approved in `data/garden/approvals.yaml`:
OSV → fix commit → vulnerable and fixed trees → localized function → rights → frozen v8 family builder → qualification.
The second wave (188 owner-approved repositories, 758 advisories) waits for the review package
(`data/garden/v81/rights/REVIEW_PACKAGE.md`).

**First full run.** 142 accepted. Two problems surfaced:
- **Concentration.** 413 of the 516 candidates (and 94 accepted families) come from one repository, `openclaw/openclaw`.
- **Cache defect.** 255 attempts failed because that repository's shared shallow cache crossed the 1.5 GB cap. This was a cumulative-cache defect, not missing sources.

**Fixes.**
- A fresh cache per commit when the cap is crossed.
- Diversity caps: at most 40 candidates processed and 12 families accepted per repository. v8's largest repository has 12. Selection is deterministic and label-blind.

The first run's measured yields stay in `data/garden/v81/intake/run1_uncapped/`.

| Stage (capped run) | Candidates |
| --- | ---: |
| Discovered | 516 |
| Not processed: repository candidate cap | 373 |
| Source unavailable | 5 |
| Root commit without parent / fix after the cutoff | 4 / 1 |
| No function-level change in the family language | 21 |
| Localized and built | 112 |
| Build: decisive change outside the visible input | 22 |
| Build: corrected target over 150 lines / target region not changed by the fix | 4 / 3 |
| Rights: license file differs at the used revision | 10 |
| Near duplicate of an existing family | 5 |
| Repository family cap | 7 |
| **Accepted** | **61** (Tier B 25, Tier C 36; no Tier A: the intake never executes tests. Correction 2026-12-12: Docker *is* available in this container, so the earlier remark "Docker unavailable" was wrong; see § 3d) |

**Yield.** 61/143 processed = 43 %. Without the cap, about 60 % of the localized candidates are accepted.

| Train split | v8 | v8.1 Beta |
| --- | ---: | ---: |
| Independent vulnerability families | 721 | **782** (+61, +8.5 %) |
| Repositories | 536 | **539** (+3) |
| Detection records: finding / no_finding / abstain | 1,330 / 1,331 / 717 | 1,430 / 1,431 / 781 |
| Tier A / B / C families | 106 / 249 / 366 | 106 / 274 / 402 |
| Languages (families): Go / Python / JavaScript / TypeScript | 197 / 225 / 193 / 106 | 224 / 243 / 194 / 121 (new: +27 / +18 / +1 / +15) |
| Property-scoped verified negatives in the SFT | 0 | 0 (10 kept apart) |
| Plan, control recipe: steps / examples per epoch / total tokens / supervised tokens | 842 / 6,736 / 8.97 M / 0.19 M | 842 / 6,736 / 9.07 M / 0.19 M |
| Distinct detection records seen per epoch | 3,378 (+3,358 repeats) | 3,642 (+3,094 repeats) |

**Quality.**
- 0 contradiction quarantines and 0 regrounded evidence sentences among the new records.
- The guaranteed quality defects are 0.
- Surface-shortcut ROC AUC moved by at most 0.002 against v8, and none is flagged.

**Reproducibility.**
- `build --verify` reproduced the manifest `f8ff6880…` byte for byte in three fresh processes with different `PYTHONHASHSEED` (7, 99, 31).
- **Replay.** `intake run --osv-dir` records the discovered candidate list with the OSV snapshot digests in `data/garden/v81/intake/discovered.json`. It holds public advisory metadata only, and its digests equal those of the cohort seal. `intake run --replay` rebuilds from that list without a snapshot.
- **Replay on this host:** unchanged candidate rows and summary, Beta manifest identical.
- **Partial fresh-host test:** the acquisition and build caches of 12 accepted candidates from 12 repositories were removed, so their fix commits had to be fetched from GitHub again. All 12 acquisition records came out identical, and the manifest stayed identical.
- A full fresh-host replay is the AWS step `v81-build`. It writes the export only on a byte-identical match (`build --materialize`). A plain `build` refuses to replace a differing frozen manifest.

**Training plans for Beta-1** (CPU, pinned tokenizers; archived in `data/garden/v81/beta1/plans/` since Beta-2 is current, § 3c):

| Arm | Steps | Examples | Overlength | Tokens | Supervised tokens | Est. hours | Est. USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d1_qwen_v8_control_s2` | 842 | 6,736 | 0 | 8,979,135 | 193,885 | 3.43 | 6.37 |
| `d1_qwen_v81_control_s1234` | 842 | 6,736 | 0 | 9,070,309 | 193,732 | 3.46 | 6.44 |
| `d1_qwen_v81_control_s2` | 842 | 6,736 | 0 | 9,130,927 | 194,224 | 3.48 | 6.48 |
| `d2_ornith_v81_control_s1234` | 842 | 6,736 | 0 | 9,070,309 | 193,732 | 3.46 | 6.44 |
| `d3_qwen_v81_grounded_s1234` | 842 | 6,736 | 0 | 9,199,322 | 322,745 | 3.51 | 6.53 |

Estimates use the Q1 runtime basis at 1.861 USD/h; they are not measurements.

**Honest reading.** The Beta is better than v8 only modestly: 8.5 % more independent families, almost no new repositories, no new Tier A, and new CWE labels again often abstract (13 of 61 are CWE-284). It is not a strong D1 candidate. The material lever is the second wave from 188 new repositories.

## 3c. Garden v8.1 Beta-2: the second wave (measured, 2026-12-11)

**Owner decision** (docs/TRAINING_AUTHORIZATION.md, decision of 2026-12-11, later):
- The second wave is confirmed: 163 repositories with 233 advisories.
- Excluded: the 7 repositories with an unrecognized license and the 10 whose license file differs between fix commits. That is 16 repositories (pillow is in both groups) with 515 advisories, now `blocked`.

**Run.** `intake run --second-wave` covers both waves. Its record, candidates and summary are in `data/garden/v81/intake/second_wave/`.
- Every one of the 516 first-wave verdicts is reproduced unchanged.
- Earlier waves are qualified first, so no second-wave family can displace a Beta-1 family (tested).
- Second-wave families are checked against their v8.1 approval; the license file must be unchanged at the used revision.

| Stage (the 748 second-wave advisories) | Candidates |
| --- | ---: |
| Owner-excluded repository (never fetched) | 515 |
| Processed | 233 |
| Source unavailable: OSV gives an abbreviated commit SHA that `git fetch` cannot resolve | 16 |
| Root commit without parent | 3 |
| No function-level change in the family language | 53 |
| Localized and built | 161 |
| Build: decisive change outside the visible input / target over 150 lines / target region not changed | 42 / 3 / 3 |
| Rights: license file differs at the used revision | 4 |
| Near duplicate of an existing family | 4 |
| **Accepted** | **105** from 82 repositories (at most 8 per repository) |

**Yield.**
- 45 % of the processed candidates (105 of 233) and 65 % of the localized ones (105 of 161).
- The diversity caps did not bind: no second-wave repository has more than 11 advisories.

| Train split | v8 | Beta-1 | **Beta-2** |
| --- | ---: | ---: | ---: |
| Independent vulnerability families | 721 | 782 | **887** (+166, +23 %) |
| Repositories | 536 | 539 | **621** (+85) |
| Detection records: finding / no_finding / abstain | 1,330 / 1,331 / 717 | 1,430 / 1,431 / 781 | 1,603 / 1,604 / 897 |
| Tier A / B / C families | 106 / 249 / 366 | 106 / 274 / 402 | 106 / 329 / 452 |
| Go / Python / JavaScript / TypeScript (families) | 197 / 225 / 193 / 106 | 224 / 243 / 194 / 121 | 273 / 279 / 207 / 128 |
| Distinct detection records per epoch (842 steps, 6,736 examples) | 3,378 | 3,642 | 4,104 |
| Export manifest | v8 | `f8ff6880…` (archived) | `d6ac478a…` |

**Quality.**
- 0 contradiction quarantines and 0 guaranteed quality defects.
- 6 evidence sentences were re-grounded by the v8 rule.
- Surface-shortcut ROC AUC moved by at most 0.005 against v8, and none is flagged.
- Property-scoped negatives stay out of the SFT.

**CWE labels of the 166 new families.** Still often abstract: CWE-284 27, CWE-200 10, CWE-20 8, CWE-703 6. The concrete classes are led by CWE-22 (11).

**Reproducibility and lifecycle.**
- `build --verify` reproduces Beta-2 (`d6ac478a…`) byte for byte in a fresh process with another hash seed.
- `build --verify --wave 1` still reproduces Beta-1 (`f8ff6880…`) from its archive `data/garden/v81/beta1/`. That archive holds the manifest, stats, quality report, family register and plans.
- A plain `build` refused to replace the frozen Beta-1 manifest. Beta-2 was written with `--replace-frozen`, as a new export version; no study plan had been frozen.
- On another host, `v81-build` replays the recorded second-wave list and writes the export only on a byte-identical match.

**Training plans for Beta-2** (CPU, pinned tokenizers; `data/garden/v81/plans/`, compared by the preflight):

| Arm | Steps | Examples | Overlength | Tokens | Supervised tokens | Est. hours | Est. USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d1_qwen_v8_control_s2` (v8 export, unchanged) | 842 | 6,736 | 0 | 8,979,135 | 193,885 | 3.43 | 6.37 |
| `d1_qwen_v81_control_s1234` | 842 | 6,736 | 0 | 9,203,990 | 192,845 | 3.51 | 6.53 |
| `d1_qwen_v81_control_s2` | 842 | 6,736 | 0 | 9,218,858 | 193,688 | 3.52 | 6.54 |
| `d2_ornith_v81_control_s1234` | 842 | 6,736 | 0 | 9,203,990 | 192,845 | 3.51 | 6.53 |
| `d3_qwen_v81_grounded_s1234` | 842 | 6,736 | 0 | 9,331,859 | 320,714 | 3.56 | 6.62 |

**Honest reading.**
- Beta-2 is the first v8.1 export with a material change in breadth: 23 % more independent families and 85 more repositories.
- It is still far from the 1,500–2,500 families once hoped for, with no new Tier A and many abstract CWE labels.
- Whether this data effect is measurable is decided by D1 on the C1/C2 confirmation cohort, which is not built yet.

**Open defect.** The 16 abbreviated commit SHAs could be resolved to full SHAs through the GitHub API and recorded in the candidate list. That is a new intake version; it is not done.

## 3d. Tier A and execution-verified negatives for the new Beta-2 families (measured, 2026-12-12)

`python -m sentinel.garden.v81.tier_a run` ran the reviewed v8 regression verifier (`sentinel.garden.v8.regress`) on 151 of the 166 families new in v8.1 according to the committed summary. Isolation is unchanged from v8:
- tests run in disposable containers without network, with all capabilities dropped, user-namespace remapping and CPU, memory, PID and file-size limits;
- dependencies are fetched on the host without running repository code (`go mod download`, `npm --ignore-scripts`, binary wheels only).

| Ecosystem | Families | Verified (Tier A) | No regression test in the fix | Incomplete | Unprocessed | Disputed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Go | 76 | 14 | 38 | 16 | 6 | 2 |
| npm | 36 | 2 | 5 | 19 | 9 | 1 |
| PyPI | 54 | 0 | 21 | 31 | 0 | 2 |
| **Total** | **166** | **16** | **64** | **66** | **15** | **5** |

**Verified.** 16 families: a test the fix added fails on the vulnerable tree and passes after the original fix. Their corrected twins are therefore 16 **execution-verified negatives** for their properties. The yield matches v8's verifier history (Go 23 %, npm 9 %, PyPI 3 %).

**Incomplete.** Of 66 incomplete outcomes, 22 are environment failures, 14 unsupported runners, 13 missing wheels, 11 non-test-level failures and six other failures. Another 15 have no outcome. The extra four claimed verifications cannot be reconstructed from this file. The Vitest JSON and Go vendor tests in this revision cover the verifier only. A matching assertion is evidence of a behavior change. It requires review against the intended property before a promotion. No evidence status was changed.

**Use.** Evidence only; the frozen Beta-2 export is not rebuilt. Both v8.1 recipes (control, grounded) train detection records with weight 1.0 and minimal or grounded targets that do not read the tier. Folding the outcomes in would change metadata, not one training token. It is a new export version and belongs to D3. Outcomes: `data/garden/v81/tier_a.json` (identifiers, statuses and reasons; test output stays under runs/).

**Scale.** Independently verified negatives grow with Tier-A families: +16 here, against 10 from about 160,000 statically mined functions. Further feasible levers, none of which weakens quality or licensing:
- a host with Python wheels for source-only packages (13 incomplete);
- npm projects with their own test runners (14 incomplete);
- the 16 abbreviated commit SHAs of § 3c.

## 4. Achievable data size (B1)

OSV snapshots of 2026-12-09 (Go, npm, PyPI): 20,482 advisories, 11,688 with a GitHub fix commit and a CWE. Of these, 9,155 were already Garden or ESS candidates (`data/garden/v81/cohorts/pools.json`).

| Pool | Advisories | Use |
| --- | ---: | --- |
| New, train-bucket repositories, before the cutoff | 1,274 (516 previously approved; 748 approved 2026-12-11; 10 pending) | v8.1-β training |
| New, validation-bucket repositories | 263 (174 before, 89 after the cutoff) | C1 evaluation (never trainable) |
| Post-cutoff, train-bucket repositories (temporal quarantine) | 743 | C2 evaluation (never trainable) |
| Holdout bucket | 253 | excluded, never listed |

**Expected size.** The build yield of these pools is not measured; planning assumes 30–60 %. v8.1-β can therefore reach about **880–1,480** training families: 721 plus 155–310 from approved repositories, plus 230–455 if the remaining rights are granted. That is short of the 1,500–2,500 proposed in the brief.

**Two ways to go further.** Neither has the verification standard yet, so both need a separate design:
- new source types: language test suites, SecBench.js, CodeQL/Semgrep query tests beyond Garden v6's;
- verified synthetic variants.

## 5. Independent evaluation cohorts (C)

**Sizing** (`python -m sentinel.garden.v81.cohorts power` → `cohorts/power.json`). This uses the paired SEs the completed v8 evaluations produced:
- +0.03 cross-pair AUC needs 439 families at 80 % power (588 at 90 %);
- +0.05 needs 158;
- +0.08 recall at 10 % FPR needs 509;
- an FPR of 0.10 ± 0.03 needs 461 negatives.

**Sealing** (`cohorts seal`, `cohorts/sealed_commitments.json`). Done before any v8.1 training and before any item is built:
- C1 `repo_disjoint`: 87 calibration and 176 confirmation advisories.
- C2 `temporal`: 214 calibration and 529 confirmation advisories.
- The calibration members are listed. The 705 confirmation members are committed only as SHA-256.
- Development uses the historical cohorts, which are diagnostic after repeated use.

**Guarantees and limits.**
- The salt is public, so the seal is a **pre-commitment**: it makes any later change of membership detectable, not secret.
- Tooling materializes confirmation items only through `unseal` (owner approval, after training).
- Both cohorts lie in buckets the frozen split policy never admits to training.
- C2 shares repositories with training and is always reported separately.

**Built (2026-12-12, `python -m sentinel.garden.v81.cohort_build build`; amendment A2 in force).**

The builder:
- records the pool of both roles unmarked (`cohorts/pool.json`, 1,006 advisories);
- fetches only repositories with a recorded owner approval;
- applies the intake's acquisition with the cohort date rule;
- runs the frozen v8 builder;
- excludes near duplicates of every training family, of the development cohorts and of each other;
- keeps at most 12 families per repository, cohort and role (A2).

Calibration is materialized. Confirmation is counted and committed by SHA-256 only, never written (`cohorts/build.json`).

| | C1 calibration | C1 confirmation | C2 calibration | C2 confirmation |
| --- | ---: | ---: | ---: | ---: |
| Pool advisories | 87 | 176 | 214 | 529 |
| No owner approval for the repository (never fetched) | 85 | 166 | 136 | 307 |
| Owner-blocked repository | 0 | 0 | 12 | 47 |
| Fix committed before the cutoff (C2 temporal rule) | – | – | 18 | 41 |
| **Built families** | **2** | **2** | **20** | **60** (24 repositories, largest 11) |

The remaining rejections are build gates, license-file changes and deduplication; details are in `build.json` `stages`. The overall yield of processed candidates is 37 %. It is lower than the training intake's, mainly through the C2 temporal rule.

**Audit finding.** Three GHSA advisories appear in the pool under two ecosystems (PyPI and npm), with different partition roles. The builder's one-family-per-advisory rule keeps exactly one family, so no advisory appears in both roles.

**Power** (`cohorts power-d1` → `cohorts/power_d1.json`). The basis is the SE of the six v8 contrasts, with the design effect computed from the actual repository cluster sizes.

| Confirmation cohort | Families | Repositories | MDE (ICC 0) | MDE (ICC 0.1) | Families needed for +0.03 (ICC 0.1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Built now (approved repositories) | 62 | 26 | 0.080 | 0.093 | 598 |
| Projected: plus the clean repositories of the cohort package | ~122 | ~70 | 0.057 | 0.064 | ~550 |
| Projected: plus clean and copyleft | ~130 | ~75 | 0.055 | 0.062 | ~550 |
| Projected: every repository with a license file | ~170 | ~86 | 0.048 | 0.056 | ~580 |

The projections apply the measured 37 % yield and the A2 cap. They are calibrated by the first row: the projection for today's approvals is 59, and 62 were built.

**Consequence.** The G2 precondition of at least 300 confirmation families is not reachable with the sealed pools under any rights decision. The pre-registered +0.03 needs about 550–600 families under realistic clustering. The study plan is therefore not frozen. The options are in docs/HANDOFF_V2_11.md.

**Rights for the cohorts.** `data/garden/v81/rights/COHORT_REVIEW_PACKAGE.md` covers 247 undecided repositories with 694 advisories:

| Flag | Repositories | Advisories |
| --- | ---: | ---: |
| Clean | 186 | 378 |
| Copyleft | 28 | 151 |
| License file differs between fix commits | 15 | 185 |
| Unrecognized license | 12 | 41 |
| No license file | 10 | 42 |

A decision is recorded as `approved_for_evaluation` (`rights approve-cohorts`), which never admits training.

## 5b. Keyed cohort v2

**Sources investigated** (the external datasets and benchmarks are covered by the survey in docs/GARDEN_V8_SOURCES.md, with license, overlap and recommendation per source; measured here where possible):

| Source | Independent evaluation potential | Verdict |
| --- | --- | --- |
| Unused fix-linked OSV advisories of the sealed snapshots (`cohorts headroom`) | 193 independent: 22 validation-bucket, 19 after the cutoff, 152 in train-bucket repositories without a training family. About 72 families at 37 % | Small; folded into v2 |
| **Garden v6 candidates never used by a D1 arm** (`cohorts_v2 pool`) | **3,554 advisories in 1,916 repositories:** c3_reserved 2,398 (1,511 repositories), c2_ext 654, c1_ext 502 | Raw pool before deduplication and additional exclusions |
| OpenSSF CVE Benchmark, CVE-Genie, PatchEval non-Verified | GHSA-derived, so they overlap the pools and Garden by construction | No independent gain |
| SecBench.js | About 222 new npm CVEs | Its own license is unresolved (survey row 3) |
| OWASP Benchmark Python, Juice Shop, NodeGoat, CodeQL tests | Synthetic, one repository each | Useless under repository clustering (A2); at most a secondary external check |
| CVEfixes, ReposVul, PyVul, CleanVul, VulnBench, CyberRepo-10K | Noisy labels or unlicensed | Rejected (survey) |
| Waiting for later OSV snapshots | The C2 temporal pool grows by about 100–150 advisories per month | Supplementary only |

**v2 pool.** Never used by any D1 arm:
- excluded are every v8 family, every Garden v6 manifest record (training and every model-selection cohort), the v1 pools and the v8.1 intake;
- the protected holdout bucket is never read;
- repositories with a training family are excluded.

**Measured yield before any seal** (`cohorts_v2 measure`). Role-free and label-free; nothing persisted:
- On the repositories with a recorded approval, 59 of 226 processed candidates were accepted (26 %): c3 33 of 136, c2 21 of 79, c1 5 of 11.
- The yield is lower than for fresh advisories, because Garden v6 had already rejected many of these candidates.
- Main rejections: no function-level change (65), decisive change outside the visible input (44), fix committed before the cutoff (21, c2).

**Rights.** `data/garden/v81/rights/COHORT_REVIEW_PACKAGE_V2.md` covers 1,841 undecided repositories with 3,124 advisories:

| Flag | Repositories | Advisories |
| --- | ---: | ---: |
| Clean | 1,359 | 2,006 |
| Copyleft | 213 | 432 |
| License file differs between fix commits | 89 | 490 |
| No license file | 148 | 183 |
| Unrecognized license | 46 | 107 |

**Corrected projection.** Run `python -m sentinel.garden.v81.cohorts_v2 projection`. The unmodified 3,554-row discovery pool and pilot are the historical inputs. Connected components of aliases and fixes retain the first salted-rank representative, giving 3,543 rows. Excluding historical training, validation, development, benchmark, ESS and accepted v1 calibration repositories leaves 3,212 candidates across 1,863 repositories before rights. Reservation still covers the full raw scope.

For each of 2,000 draws (seed 20261212), draw separate acquisition probabilities from Beta(accepted + 0.5, processed − accepted + 0.5) for c1, c2 and c3. Their observations are 5/11, 21/79 and 33/136. Randomly allocate each advisory 30/70, then process at most 40 and retain at most 12 for each repository, source and role. Within each draw, merge occupied confirmation repositories across sources. The variance multiplier is 1 + ICC × Σ m(m−1)/Σ m for integer occupancies m. The effective count is the actual count divided by this multiplier. Compute MDE at each draw before averaging, conditional on a nonempty role. Each qualified B_context pair contributes one negative. No owner key is used.

| Evaluation scope | Calibration negatives | Confirmation pairs | Occupied repos | Effective pairs at ICC .10 | Mean MDE | MDE p05–p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 13.1 | 30.7 | 17.7 | 26.6 | .12341 | .10735–.14533 |
| Plus clean | 169.6 | 395.6 | 341.1 | 378.8 | .03245 | .02951–.03576 |
| Plus clean and copyleft | 195.0 | 454.6 | 391.3 | 435.5 | .03026 | .02753–.03330 |
| All with license files | 230.6 | 538.5 | 445.0 | 509.7 | .02797 | .02549–.03075 |
| Every unblocked repo | 244.9 | 571.8 | 476.5 | 542.4 | .02711 | .02470–.02979 |

These are planning distributions under conditional independence of acquisition outcomes. Approval selection, correlated failures, the tighter two-revision license check and changes in yield after the exclusions could shift them. The 11 processed c1 candidates are particularly weak evidence. No scenario qualifies a study. The last two scenarios are sensitivity checks only. The actual build must meet every unrounded gate, including language diversity and both negative counts. The owner decisions and order of operations are in [handoff v2.13](HANDOFF_V2_13.md).

## 6. Independent negatives

A practical next audit is to sample independently maintained safe examples that already have explicit property tests and a clear license. Blind reviewers to the proposed label, check scope and test isolation and deduplicate by origin before counting. Transformed copies and corrected twins are dependent. Neither a passing property test nor a static check establishes global safety. No extra task or global negative has been added.
