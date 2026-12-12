# Garden v8.1 — engineering qualification (training, evaluation and data lifecycle)

Status on 2026-12-12. Local CPU tests cover the recovery changes. Private exports, the real GPU runtime and owner-controlled cohort v2 remain unverified. Follow [handoff v2.13](HANDOFF_V2_13.md) for the current operator sequence.

The clean-checkout membership check uses the pinned Beta-2 join in `membership.py`. The scratch-only preflight requires both foundations by default and no confirmation plan. It cannot authorize D1. A successful GPU preflight can create one exclusive runtime reference. The smoke supervisors share the two-hour ledger, including reproduction. A failed comparison must stop the sequence.

## 1. Trainer support for the v8.1 arms (replaces the drafts)

| Arm | Foundation | Export | Recipe | Seed | Purpose |
| --- | --- | --- | --- | --- | --- |
| `d1_qwen_v8_control_s2` | Qwen3.5-9B@c202236 | v8 | control | 2 | seed replicate of the completed v8 control |
| `d1_qwen_v81_control_s1234` | Qwen3.5-9B@c202236 | v8.1 Beta | control | 1234 | D1 data effect |
| `d1_qwen_v81_control_s2` | Qwen3.5-9B@c202236 | v8.1 Beta | control | 2 | D1, second seed |
| `d2_ornith_v81_control_s1234` | Ornith-1.5-9B@489cb97 | v8.1 Beta | control | 1234 | D2 foundation (conditional) |
| `d3_qwen_v81_grounded_s1234` | Qwen3.5-9B@c202236 | v8.1 Beta | grounded | 1234 | D3 target variant (conditional) |

**Configuration.**
- Committed configurations: `configs/train/qlora_*_garden_v81_*.yaml`. The registry is `sentinel.train.config.GARDEN_V81_CONFIGS`.
- `check_v81_config` refuses any difference from the completed v8 control except run name, output directory, manifest, `data.garden_v8` (export, recipe), seed and (D2) the foundation.
- The objective stays the v8 control's: decision weight 10, per-example mean, no ranking, no patch task.

**Loading (`load_v81_arm`).**
- Fails closed on a missing or tampered seal. A v8.1 export must carry the current seal's SHA-256.
- Builds detection-only examples with uniform weights.
- Runs exactly **842 optimizer steps**. This is read from the committed v8 training plan, so it is matched compute with the v8 control.
- Binds arm, recipe, export, seal and step count into the readiness digest.

**Approval and resume.**
- Separate approval: `GARDEN_V81_TRAIN_APPROVED=1`. `GARDEN_V8_TRAIN_APPROVED` does not unlock v8.1.
- Checkpoint provenance includes the binding, so a checkpoint never resumes with another seed, recipe or export (tested).

**Entry points** (`scripts/garden_v8_aws.sh`):
- `v81-preflight [--arm A] [--gpu]`
- `v81-plan --arm A`
- `v81-train --arm A`: budgeted supervisor and worker, resumable.
- Evaluation arms `v81_<arm>` and `v81_<arm>_step200` in `garden_v8_eval run`.

**Committed CPU plans** (`data/garden/v81/plans/<arm>.json`, for Beta-2; Beta-1's are archived):
- all five arms have 842 steps, 6,736 examples and 0 overlength drops;
- 3.43–3.56 estimated GPU hours per arm (table: docs/GARDEN_V81_DATASET.md § 3c);
- the preflight fails if a host's readiness or encoding digests differ from them.

**D4 scope.** The separate repair index and outcome review are implemented. The private export has not been materialized here. Joint training, token balance, checkpoint recovery and model evaluation remain unverified for D4. See the [pre-registration addendum](GARDEN_V81_PREREGISTRATION.md).

## 2. Preflight (`python -m sentinel.train.v81_preflight`)

The preflight runs these checks and reports each one separately. A critical failure gives exit code 1.

| Check | Scope | Critical |
| --- | --- | --- |
| git | HEAD, no modified tracked files | yes |
| seal | seal and lock verify | yes |
| `<arm>:config` | committed configuration and allowed differences | yes |
| `<arm>:export` | export files and per-record hashes | yes |
| `<arm>:foundation` | pinned revision and tokenizer offline; decision and stop token ids | yes |
| `<arm>:plan` | bound arm on CPU: 842 steps, examples, overlength, seal; readiness and encoding digests identical to the committed plan `data/garden/v81/plans/<arm>.json` | yes |
| `<arm>:resume` | fresh directory, or resumable with the same configuration | yes |
| `<arm>:budget` | no active ledger reservation | yes |
| disk | at least 25 GB for training, 5 GB on CPU | yes |
| RAM | at least 32 GB recommended | no |
| packages | drift from a frozen host reference | yes, once a reference is frozen |
| `--gpu`: GPU and VRAM | at least 40 GB | yes |
| `--gpu`: CUDA, bf16 and kernels | fla gated delta, causal-conv1d | yes |
| cohorts | C1/C2 built | no |

A crashing check counts as a failure. `--freeze-reference` records the qualified host's package versions, GPU and kernels once; later runs report any drift from it.

**Local run (this container).** git, seal, export, configuration, resume and budget are ok. Foundation and plan fail as expected, because no model snapshot exists here. RAM shows 16.5 GB.

## 3. Cohort seal (`sentinel.garden.v81.cohorts`)

**Fail closed.**
- `load_seal` verifies the seal against `seal_lock.json` (SHA-256), its schema, sorted unique commitments, and that no calibration member is committed as confirmation.
- Any defect raises `SealError`.
- `is_sealed` no longer returns False on a missing file.

**Unsealing** requires all of:
- `GARDEN_V81_UNSEAL_APPROVED=1`;
- every arm of the frozen study plan completed: run status, the planned 842 steps, config digest and export digest;
- an unused cohort version. The cohort is unsealed once per version: a second unsealing for another plan is refused, because a cohort inspected for one decision is not untouched for the next.

**The study plan** is frozen by `cohorts freeze-plan` after the Beta export, before training.

It now refuses unless every pre-registered precondition holds:
- cohort build present and under A2;
- at least 300 confirmation families;
- Beta-2 current;
- committed plans for all arms.

It then binds the cohort build, the confirmation commitment, the calibration manifest, the export and the plans.

A D1 arm trains only under a plan bound to exactly its configuration, its export and the committed cohort build. The trainer CLI and the critical preflight check `<arm>:study_plan` enforce this.

It is deliberately **not frozen yet**:
- the C1/C2 confirmation items are not built;
- G2's precondition of at least 300 built confirmation families is open;
- whether D1 uses the current Beta or waits for the second wave is an owner decision.

Freezing binds the D1 arms and the cohort version for good.

**Integrity versus confidentiality.**
- The v1 seal uses a public salt. It gives **integrity**: any change of membership after the fact is detectable.
- It gives **no confidentiality**: membership is derivable from public data. Access control is procedural plus tooling.
- A keyed v2 seal (HMAC with an owner-held key) is implemented for confidentiality. Adopting it replaces the cohort version and must happen before training.
- Real access separation needs an owner-managed environment for the confirmation items. That is the remaining operational requirement.

## 3b. Cohort version 2, access separation and freeze gates (2026-12-12)

**Keyed v2 cohort** (`sentinel.garden.v81.cohorts_v2`):
- The pool is committed unmarked (`data/garden/v81/cohorts_v2/pool.json`).
- Calibration and confirmation roles come from an HMAC with an owner-held key, so membership cannot be derived from the repository. That is the difference to v1, whose public salt gives integrity but no confidentiality.
- `keygen` writes the key outside the repository, readable by its owner only. `load_key` refuses a key inside the repository, a key readable by others, and a key shorter than 32 bytes.
- `seal` commits keyed commitments of both roles, the key fingerprint and the pool digest, but no member of either role. Listing the calibration role would reveal the confirmation role as its complement.
- The builder (`cohort_build.Context`, version v2) keys the item identifiers as well (`gv81k-…`). The calibration manifest stays on the evaluation host, bound by its digest in the committed build. No verdict row with an identifier is committed.
- `unseal` (approval, completed training, single use per seal) rebuilds and writes the confirmation items only on an identical rebuild.

**Access separation.**
- Training hosts need no key: once the owner adopts `reserve`, the training intakes refuse every v2 pool advisory and reserved repository, whatever their role.
- Agents and CI never see the key. Only the evaluation host builds, calibrates and unseals.
- The v1 seal stays as it is and is documented as integrity-only.

**Freeze gates** (`cohorts.power_gates`, `cohorts gates`): preconditions on the build's label-free aggregates. They are enforced by `freeze-plan` (v1 or `--cohort v2`) next to the ≥ 300-family minimum:

| Gate | Threshold |
| --- | --- |
| MDE (effective sample size) | ≤ 0.03 at ICC 0.10 |
| Largest repository share | ≤ 5 % |
| Design effect | ≤ 1.5 |
| Repositories | ≥ 150 |
| Calibration negatives | ≥ 200 |
| Confirmation negatives | ≥ 300 |
| Languages | ≥ 3, each ≥ 10 % |

The v1 build fails six of them.

**Exploratory screening** (`garden_v8_eval screening`, `v81-screening`):
- one candidate minus one reference, pooled over the v8 validation families, ESS and the C1/C2 calibration role;
- the pre-specified go/no-go rule;
- it refuses to read any confirmation cohort.

## 4. Scoring contract (`sentinel.eval.v81_metrics`)

**Score.** One decision score, s = logprob(finding) − logprob(no_finding), for every threshold-free and fixed-FPR metric. This removes the historical inconsistency R3.

**Distinguished operating points:**
- **recall at an empirical FPR:** threshold-free on one set, no interpolation, realized FPR ≤ target;
- **recall at a frozen calibration threshold:** set on calibration, applied to confirmation, observed FPR reported;
- **three-way decisions:** argmax or generated;
- **CWE:** exact and MITRE-hierarchy CWE matching.

**Bootstrap.**
- Copies `f#k` of one family never form a cross pair.
- The bootstrap is paired, over original families, optionally stratified (C1/C2).
- **Repository clusters** (`clusters=`) resample whole repositories when families are not independent. Identity clusters reproduce the family bootstrap exactly; missing units and units spanning strata fail closed (tests).
- Reason: the public C1 calibration members come 44 % from one repository (pre-registration, proposed amendment A2).

**Verification.** 249 tests against independent O(n²) implementations with heavy ties and copies. The repository-cluster interval endpoints are checked against brute-force enumeration of all resamples. The historical metrics in `sentinel.ess.ess1` are unchanged.

## 5. Foundation compatibility (CPU, `data/garden/v81/compatibility.json`)

These properties were checked from the pinned tokenizer and config files and the safetensors headers; no weights were loaded.

| Property | Ornith-1.5-9B | Qwen3.5-9B | Same |
| --- | --- | --- | --- |
| Pinned files (tokenizer, config, template) | all match pins | all match pins | — |
| Architecture / layers / hidden | Qwen3_5ForConditionalGeneration / 32 / 4096 | same | yes |
| Layer layout (24 linear, 8 full attention) and tensor shapes (775) | — | — | yes |
| Tokenizer, end-of-turn id 248046, decision ids (finding 64919, no_finding 2083, abstain 365) | — | — | yes |
| LoRA targets selected by the committed regex | 200 | 200 | yes (expected 200) |
| Rendered detection prompt (3 thinking modes) and training conversation | — | — | **byte-identical** |
| Chat-template file | — | — | no |
| Weight dtypes | 775 BF16 | 727 BF16, **48 F32** | no |

**The two differences.**
- **Chat template.** The files differ only in how earlier assistant turns with reasoning content are rendered. The project's prompts never contain such turns, and every rendered prompt matches.
- **Weight dtypes.** Qwen stores the 24 Gated-DeltaNet layers' `A_log` and gated-norm weights in F32; Ornith stores them in BF16. Shapes are identical and none is a LoRA target. Whether the loader keeps them in F32 is a GPU smoke-test item (§ 7). It is an inherent foundation difference that D2 includes.

## 6. Data lifecycle

| Step | Command | Writes |
| --- | --- | --- |
| Discovery | `intake discover --osv-dir …` | nothing |
| Acquisition, localization, build, qualification | `intake run --osv-dir …` | runs/ caches; `data/garden/v81/intake/` (ids, reasons, counts) and `discovered.json` (the candidate list with the OSV snapshot digests) |
| Replay on another host | `intake run --replay` | the same, from the recorded list: no OSV snapshot needed |
| Second wave | `intake run --osv-dir … --second-wave` | its own directory `data/garden/v81/intake/second_wave/`: never overwrites the frozen Beta's intake record. Owner-excluded repositories are recorded, never fetched; earlier waves qualify first |
| Export versions | `build` builds the current wave (2); `build --verify --wave 1` checks the archived Beta-1 (`data/garden/v81/beta1/`) | an archived wave can only be verified |
| Negatives | `negatives mine`, then `negatives verify` | candidates and verdicts |
| Build | `build` (Beta) | export, manifest, stats, quality, family register; **refuses** to replace a differing frozen manifest (`--replace-frozen` = new export version) |
| Verify-only | `build --verify` | **nothing**: recomputes and compares byte for byte |
| Materialize (AWS) | `build --materialize` | only the export files under `runs/`, only on a byte-identical match; never `data/` |
| Superseded α | `build --alpha` | refused while the frozen manifest is the Beta |
| Freeze | `cohorts freeze-plan` | the study plan, refused if it would change |
| Training consumption | `load_v81_arm` | nothing; verifies manifest, record hashes and seal |

**Guarantees.**
- Intake stage files and Beta artifacts are written atomically (temp file and rename).
- Persisted near-duplicate fingerprints use a process-independent hash instead of Python's randomized `hash()`. Identity across `PYTHONHASHSEED` values is tested in subprocesses.
- Two v8.1-α builds were byte-identical.
- The Beta reproduced byte for byte:
  - in three processes with different hash seeds;
  - after a replay;
  - after re-fetching 12 candidates from GitHub with their caches removed.

  Details: docs/GARDEN_V81_DATASET.md § 3b.

## 7. GPU scratch smoke test (`sentinel.train.v81_smoke`; separate approval; about 0.5 GPU-hour per foundation)

Implemented 2026-12-12. Run it on the AWS L40S host after the preflight passes with `--gpu`. Per foundation it uses the real arm's configuration, trainer code path, kernels and data:
- `--foundation qwen` → `d1_qwen_v81_control_s1234`
- `--foundation ornith` → `d2_ornith_v81_control_s1234`

1. **Scratch binding.** The arm's first 32 matched examples (2 optimizer steps) and 8 validation examples, with their own readiness and encoding digests, `smoke: true` and their own configuration digest. All output goes to `runs/garden_v81/smoke/<arm>/`.
   - The trainer accepts a smoke binding only with `GARDEN_V81_SMOKE_APPROVED=1` and only in that directory.
   - A real arm is never trained there, and the smoke approval never trains a real arm.
2. **Run A.** 2 steps uninterrupted, a checkpoint per step.
3. **Run B.** The worker is killed with SIGKILL as soon as step 2 is logged (after its update, before its checkpoint); a new worker resumes from step 1 to step 2.
4. **Report** (`smoke_report.json`):
   - the adapter of B against A: maximum absolute difference, exact match;
   - step-2 loss, `resumed_from`, placement, versions;
   - the loaded dtype of the gated-DeltaNet `A_log`/norm parameters.
5. **`eval-repro`.** The completed `qwen_v8_control` scores 10 recorded ESS items again on the host; the maximum |Δ logprob| must be ≤ 0.05.

**Review (2026-12-12).**
- **One budget.** One combined ledger covers every smoke stage: both foundations and the evaluation reproduction share a cap of 2 h, however often they are started or resumed. A worker runs only under its reservation.
- **Stop on failure.** The sequence stops at the first failure: no crash stage without a successful run A, and no resume without a clean kill.
- **Real states.** The report checks real states, not just completion:
  - the loaded revision equals the pin for both runs;
  - resumed from step 1;
  - the step-1 adapters of A and B are equal;
  - training changed the adapter between steps 1 and 2;
  - the resumed final adapter and the step-2 optimizer state match A within 1e-3;
  - the package versions match the qualified host's frozen preflight reference.
- **Isolation.** Earlier smoke artifacts are never overwritten. Scratch runs cannot touch a real arm: the trainer enforces the separate directory and approval.

**CPU tests:** approvals, isolation, binding, the crash point, the adapter comparison, the reproduction verdict and the budget refusal. GPU validation is pending.

## 8. Deliverable status

| # | Deliverable | Status |
| --- | --- | --- |
| 1 | Historical audit | VERIFIED (16/16 central numbers). The final-results check is BLOCKED: `Garden-V8-Final-Results.json` was not supplied; `v81_audit --final-results` is ready |
| 2 | Case-level error analysis | IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING (exporter for v8, ESS, Q stages and patches; the artifacts are on AWS) |
| 3 | Beta-1 from the 516 advisories | VERIFIED on CPU: 61 new families with measured stage yields and a reason per rejection. Archived and reproducible (manifest `f8ff6880…`) |
| 4 | Second wave, Beta-2 | VERIFIED on CPU. The owner confirmed 163 repositories and excluded 16. Result: 105 new families from 82 repositories. Beta-2 has 887 families from 621 repositories (manifest `d6ac478a…`) |
| 5 | Scalable verified hard negatives, Tier A | PARTIALLY IMPLEMENTED: 10 statically verified negatives plus 16 execution-verified ones (the Tier-A run over the 166 new families, docs/GARDEN_V81_DATASET.md § 3d); evidence only, the export is unchanged |
| 6–7 | Quality, leakage and shortcut audit; freeze and verify | VERIFIED on CPU |
| 8–9 | Trainer integration, executable configurations, committed plans | IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING |
| 10, 12 | Evaluation infrastructure, statistics | VERIFIED on CPU (scoring contract, repository-cluster bootstrap) |
| 11 | Cohort management, C1/C2 builder | VERIFIED on CPU: builder with rights gate, A2 and count-only confirmation, run on the approved subset (62 confirmation, 22 calibration families); end-to-end and corruption tests. BLOCKED for G2: at most about 170 families are reachable with the sealed pools, against 300 pre-registered |
| 13 | Foundation compatibility | VERIFIED on CPU properties; the GPU items are pending |
| 14 | AWS preflight; smoke test | Preflight (now with the study-plan check): IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING. Smoke test (scratch mode, crash and resume, dtype record, eval reproduction): IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING |
| 15 | Checkpoint and resume | VERIFIED on CPU (provenance refusal); GPU resume equivalence pending |
| 16 | Data lifecycle (replay, materialize, verify-only, frozen guard) | VERIFIED on CPU, including the partial fresh-fetch test. The full fresh-host replay is pending |
| 17 | D4 repair arm | index and exploratory review only, no joint trainer |
| 18 | Evaluation entry for the cohorts, D1 analysis | IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING: `--cases c_calibration / c_confirmation` and `report --cases d1`. Confirmation is only for the frozen plan's arms and is checked against the bound build and commitment. The A2 estimator is tested end to end on CPU |
| 19 | D1 study plan | NOT FROZEN: the 300-family precondition and the statistical gates are unmet (§ 3, § 3b) |
| 20 | Final results integration and error analysis | VERIFIED: checksum, 14/14 claims, `v81_final_analysis` |
| 21 | Evaluation bottleneck: alternative sources, keyed cohort v2 | IMPLEMENTED and measured on CPU: pool, role-free yield measurement, rights package, projection. BLOCKED for sealing on owner decisions (rights, reservation, key) |
| 22 | Statistical freeze gates, access separation | VERIFIED on CPU (tests). The v1 seal is documented as integrity-only |
| 23 | Exploratory screening protocol | IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING (no screening training approved) |
| 24 | Smoke review (combined budget, stop on failure, state checks, revisions, runtime reference) | IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING |
| 25 | Repair-retention screening arm | NOT IMPLEMENTED: it needs governed patch supervision for Beta-2 families; it is the default screen after G1 |
