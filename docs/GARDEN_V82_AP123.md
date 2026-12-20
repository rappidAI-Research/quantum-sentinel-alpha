# Garden v8.2: evaluation, Tier B audit, Tier A reserves and the three-state harness (AP-1 to AP-3)

Status 2026-12-18. Reference HEAD `d1e2086`. The running AWS candidate (`configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml`, binding `4395655…`, config `6f1855f0…`) and every locked record are untouched: `git diff d1e2086..HEAD` is empty for the configuration, its readiness record, `execution.json`, `execution_v2.json`, `r5/selection.json`, `dr/selection.json`, `dr/rights.json`, the approval files, the cohort files and `tier_b_audit.json`. No GPU run was started, no export v5 was built, and `sentinel/sft/dataset.py` is unchanged.

## AP-1: two-arm Q stage, validation sweep, CPU diagnostics

- **Q stage `sft-ornith-v82-detection-repair-vs-e2`** (`sentinel/eval/q.py`), added beside the unchanged four-arm stage:
  - arms `ornith_e2_step200` and `ornith_sft_v82_detection_repair`, so no semantic multi-task adapter is needed;
  - approval `SENTINEL_SFT_EVAL_APPROVED`, 4.5 h default, 6.0 h ceiling;
  - the plan reads the SFT adapter's binding and checks it, read only, against `data/sft/<run_name>.json` (config SHA-256 and data binding).
  - The report contains:
    - candidate minus E2 (threshold-free score intervals per split and paired generated decisions);
    - E2 re-evaluation consistency and the targets;
    - the 92 static patch cases with `security_verified: false`;
    - a note on the reused development data and the small validation negative set.
  - The stage also writes `q_results.json`: per case and arm the scores, the calibrated decision and the generated reply, with each case's repository, language and CWE.
- **`python -m sentinel.sft sweep-validation CONFIG`:**
  - Every local `step-*` checkpoint is verified against the run's binding.
  - Each is scored on the validation split only (any other split is refused).
  - Output: `validation_sweep.json` with cross-pair AUC, recall at FPR 0.15 and 0.10, and the validation loss. It is deterministic.
  - It is observation only: the endpoint stays the final step.
- **`python -m sentinel.eval.q_diagnostics Q_RESULTS --train-selection data/garden/v82/r5/selection.json --out OUT`:**
  - Primary uncertainty: a paired repository-cluster bootstrap (2,000 replicates, fixed seed) of delta cross-pair AUC, delta recall at FPR 0.15 and delta calibrated recall.
  - Sensitivity checks, labelled i.i.d.: exact McNemar on positives and negatives, and DeLong.
  - Five-way diagnosis:
    1. training dynamics from the sweep;
    2. discordances by CWE seen in r5 and by language;
    3. the Tier B audit hook;
    4. abstention and invalid replies against E2;
    5. bias sensitivity with a one-sided Clopper-Pearson bound on the validation FPR.
  - The fixed decision classification follows the brief's thresholds: preliminary success, abort or undecided.

## AP-2: Tier B audit v2 and the blind stratified audit

- **`tier_b_audit --v2`** reads `execution_v2.json` and writes `data/garden/v82/tier_b_audit_v2.json`; v1 reproduces byte for byte.
  - Main table:

    | Tier | Agreement | 95 % interval |
    | --- | ---: | --- |
    | B | 17 / 30 | 39–73 % |
    | C | 16 / 34 | 32–63 % |

  - Kept apart from the main table:
    - three owner-accepted Vitest outcomes (Tier C), shown in a sensitivity table only;
    - pending reviews (B 1, C 2).
  - Sample design: the gold set is a convenience sample. For Tier B only 30 of 349 families can be gold (8.6 %).
- **Master identity index** (`sentinel/garden/v82/identity_index.py`, 16 buckets).
  - Buckets:
    - the six non-training Garden v6 roles;
    - v8 validation and frozen evaluation families;
    - v8.1 validation;
    - the sealed C1 (repository-disjoint) and C2 (temporal) pools;
    - the v2 cohort pool with its reserved repositories;
    - the ESS pilot;
    - the OSSF CVE benchmark;
    - PatchEval holdout/validation;
    - Vul4Py and CWEval, listed as absent: no identity list is committed.
  - Repository matches are hard only in repository-partitioned buckets, soft elsewhere.
  - The v2 pool is marked non-binding until the owner adopts the reservation (`cohorts_v2 reserve`).
  - All 428 training families of the candidate have 0 hard matches.
- **`human_audit sample`:** 120 of the 280 r5 training families whose evidence is static only (1,271 of 1,965 detection rows).
  - Drawn with a fixed seed, proportional over origin × language, including `no_regression_test` (66) and unfinished runs (54).
  - Strata: v8 Python 44/102, Go 24/55, JavaScript 21/49, TypeScript 12/29; v8.1 Python 8/18, Go 7/17, JavaScript 2/4, TypeScript 2/6.
  - The blind packet and the private key are under `runs/garden_v82/human_audit/` (code, never committed). `data/garden/v82/human_audit/sample_manifest.json` holds only counts and hashes and reproduces with `--verify`.
  - Three items show only one side of the fix (the corrected twin left curation); reviewers judge them from the commit.
- **`human_audit score`:** two disjoint reviewers, an optional third-person adjudication, raw agreement, Cohen's kappa, label correctness per stratum (Wilson, Clopper-Pearson) and Horvitz-Thompson weighting per family and per r5 row.
  - A run on the real key with two synthetic test reviews completes. The synthetic reviews are not committed and say nothing about the data.

## AP-3: rights backlog, vulndb candidates, runner revision 5, executable repair evaluation

- **`rights_backlog`** (`data/garden/v82/rights_backlog_v1.json`, template `owner_decision_template_rights_backlog_v1.json`). The 43 PatchEval Tier A `rights_pending` families:

  | Class | Families | Note |
  | --- | ---: | --- |
  | License-SHA repin | 3 | celery, mathjs, notebook |
  | New repository for owner review | 26 | in 23 repositories |
  | Validation only | 4 | `training_allowed: false` |
  | Blocked and C1-locked | 10 | |

  - **Licenses** at the fix commits of the 26 new-repository families (detection, not approval):
    - 11 permissive;
    - 9 strong copyleft (AGPL-3.0);
    - 1 weak copyleft;
    - 5 without a license file.
  - **Why 10 are blocked.** It is a soft repository overlap, never an advisory or commit match:
    - 7 with the sealed temporal cohort;
    - 3 with the temporal quarantine.

    The same rule applied to existing training would flag 64 training families that share a repository with the sealed temporal cohort and 13 with the temporal quarantine. That cohort is temporal by design, so those families were legitimately admitted; the stricter rule governs new intake only.
  - **Secondary list:** 11 Tier B license-SHA repins, 7 decidable and 4 blocked by the same soft overlap.
- **`x1/vulndb_candidates`** (`data/garden/x1/vulndb_candidates.json`, vulndb `f764e30`).
  - Candidates: 483 unbuilt REVIEWED reports with symbols and a GitHub fix commit. Not candidates: 3,618 unreviewed, 302 without symbols, 408 without a fix commit, 165 already Garden families or v6 records.
  - Routes by the repository bucket and the fix commit's date (cutoff 2026-07-01):

    | Route | Reports |
    | --- | ---: |
    | Train candidate, pending rights | 96 (74 in approved repositories, 49 repositories) |
    | After the cutoff, evaluation/quarantine only | 74 |
    | Holdout or validation bucket, never fetched | 117 |
    | Blocked | 59 |
    | Pending the owner's reservation decision | 136 |
    | Commit unavailable | 1 |

  - Brief examples: `GO-2026-7150` (gobwas/ws) is post-cutoff. `GO-2026-7125` (spicedb, fix committed 2026-06-19) is pre-cutoff, but its repository is in the proposed v2 reservation, so the owner decides.
- **Runner revision 5** (`regress.verify_family_v5`, `garden-v8-regress-runners-5`; contract in `sentinel/garden/v8/three_state.py`).
  - **Three states:**
    - Base: the parent as it is;
    - Base+Tests: the parent with the fix's tests;
    - Gold+Tests: the fix with the same tests.
  - **Reports:** each state is read from the runner's machine-readable report (JUnit, `go test -json`, Jest/Vitest JSON, Mocha JSON), never from an output tail.
  - **Never `verified_property_difference`:**
    - an import, syntax, module or API failure, or a collection crash;
    - zero collected tests, or a skipped target;
    - stale build output;
    - an unparseable report.
  - **Profiles:**
    - Python 3.9–3.12 pinned by digest, chosen by `requires-python`;
    - Go toolchain selected offline from the prefetched module cache;
    - cgo run with `CGO_ENABLED=1`, or `incomplete:cgo_required`;
    - npm/pnpm/yarn by lock file with scripts disabled;
    - a stale `dist/`/`lib/` entry point built in the isolated container (phase 2) and bound by a SHA-256 manifest.
  - The two-state path keeps `runners-4` for reproducing earlier records.
  - **Not implemented:**
    - building Python source distributions in phase 2: without binary wheels the case stays `wheel_download_failed`;
    - builds with pnpm/yarn scripts.
  - **Not reachable here:** pnpm git dependencies served by `codeload.github.com` (blocked by this environment's network policy).
  - **Out of scope:** the 41 PatchEval-verified families, which run in PatchEval's own images.
- **Pilot** (`execution_v3`, `data/garden/v82/execution_v3_pilot.json`): 117 regress-verified reference families and 42 negative controls. The results are in § Pilot below.
- **`sentinel/eval/patch_exec.py`:**
  - modes `oracle_localized` and `end_to_end` (headline `resolved / N_admitted`, `resolved | detected` as a diagnostic);
  - anti-tampering before anything runs: tests, fixtures, build, lock, CI and runner files;
  - statuses `resolved`, `patch_not_applicable`, `syntax_or_compile_error`, `vulnerability_persists`, `functional_regression`, `timeout`, `environment_error`, `rejected_test_tampering`.
  - Tested end to end on a Go, Python, JavaScript and TypeScript fixture set. Each fixture is admitted by the three-state contract; the candidate patches reach every status.

## Pilot

47 of 159 families ran in the time available (the run is resumable: finished families are skipped).

| | Ran | Result |
| --- | ---: | --- |
| Reference families (verified in v2) | 36 of 117 | **29 reproduced** (Go 13/15, npm 12/17, PyPI 4/4), 7 not reproduced |
| Negative controls (refused by v2) | 11 of 42 | 10 held back, 1 promoted pending review, **0 false promotions** |

**The 7 references not reproduced:**
- `dependency_install_failed` (3, npm): among them a pnpm git dependency from `codeload.github.com`, which this environment's network blocks.
- `unstructured_report` (3):
  - `tape` and `node --test`, which have no structured reporter in revision 5;
  - one Go case without a JSON stream.
- `gold_tests_collection_failure` (1, Go).

The two Go cases are open follow-ups. Revision 5 records them as `incomplete`, never as a contradiction of the label.

**The promoted negative control.** `gv8-rt-20c8ece201c074a0` is algoliasearch-helper-js, CVE-2021-23433, prototype pollution.
- The test the fix adds, `does not pollute the prototype`, fails at an assertion on the parent and passes on the fix.
- Every other test passes in all three states, and the base starts.
- v2 had refused the case from its output-tail heuristic (`vulnerable_failure_not_test_level`).

It is listed as `promoted_pending_review`: re-checked against the contract from the stored reports, and entering no data.

## Owner stop point

No new GPU run, no export v5 and no change to `sentinel/sft/dataset.py` until the owner has all four of:
1. the two-arm Q evaluation, `q_diagnostics` and `validation_sweep.json` of the running candidate (on the AWS host, with `SENTINEL_SFT_EVAL_APPROVED=1`);
2. the blind Tier B audit scored by two reviewers;
3. a signed rights decision on `rights_backlog_v1.json` (and the vulndb candidates), plus the pilot's measured net yield;
4. a preregistered single hypothesis for the next experiment.
