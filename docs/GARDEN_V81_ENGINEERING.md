# Garden v8.1 — engineering qualification (training, evaluation and data lifecycle)

Status: **CPU-verified; GPU validation pending (separate approval).** Every component below has CPU tests; nothing
here has run on the AWS GPU host yet.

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

**Not implemented.** D4 (repair retention) has no arm. Its design waits for the D1 outcome (pre-registration § 3).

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

**The study plan** is frozen by `cohorts freeze-plan` after the Beta export, before training. It is deliberately **not frozen yet**:
- the C1/C2 confirmation items are not built;
- G2's precondition of at least 300 built confirmation families is open;
- whether D1 uses the current Beta or waits for the second wave is an owner decision.

Freezing binds the D1 arms and the cohort version for good.

**Integrity versus confidentiality.**
- The v1 seal uses a public salt. It gives **integrity**: any change of membership after the fact is detectable.
- It gives **no confidentiality**: membership is derivable from public data. Access control is procedural plus tooling.
- A keyed v2 seal (HMAC with an owner-held key) is implemented for confidentiality. Adopting it replaces the cohort version and must happen before training.
- Real access separation needs an owner-managed environment for the confirmation items. That is the remaining operational requirement.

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

## 7. Minimal GPU smoke test (separate approval; about 0.5 GPU-hour, about 1 USD)

Run on the AWS L40S host after the preflight passes with `--gpu`. Per foundation:
1. Load NF4 with the pinned revision and record the loaded dtype of the 48 linear-attention tensors.
2. Attach the 200 LoRA targets.
3. Train 2 optimizer steps (32 examples) of `d1_qwen_v81_control_s1234`, or of the D2 configuration for Ornith, into a scratch directory.
4. Save, kill the worker, resume, and compare the adapter and optimizer state with an uninterrupted 2-step run (exact match where deterministic kernels allow; the maximum absolute difference reported otherwise).
5. Score 10 ESS items teacher-forced and compare with the recorded A/B scores of the same arm.

This needs a scratch-mode switch in the trainer that is not implemented. The plan is therefore **not executable yet**.

## 8. Deliverable status

| # | Deliverable | Status |
| --- | --- | --- |
| 1 | Historical audit | VERIFIED (16/16 central numbers). The final-results check is BLOCKED: `Garden-V8-Final-Results.json` was not supplied; `v81_audit --final-results` is ready |
| 2 | Case-level error analysis | IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING (exporter for v8, ESS, Q stages and patches; the artifacts are on AWS) |
| 3 | Beta-1 from the 516 advisories | VERIFIED on CPU: 61 new families with measured stage yields and a reason per rejection. Archived and reproducible (manifest `f8ff6880…`) |
| 4 | Second wave, Beta-2 | VERIFIED on CPU. The owner confirmed 163 repositories and excluded 16. Result: 105 new families from 82 repositories. Beta-2 has 887 families from 621 repositories (manifest `d6ac478a…`) |
| 5 | Scalable verified hard negatives | PARTIALLY IMPLEMENTED: 10 of about 160,000 scanned functions verified, property-scoped and excluded from the global SFT |
| 6–7 | Quality, leakage and shortcut audit; freeze and verify | VERIFIED on CPU |
| 8–9 | Trainer integration, executable configurations, committed plans | IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING |
| 10, 12 | Evaluation infrastructure, statistics | VERIFIED on CPU (scoring contract, repository-cluster bootstrap) |
| 11 | Cohort management | PARTIALLY IMPLEMENTED: hardened seal and study-plan freezing. The C1/C2 item builder is not implemented, and A2 is proposed |
| 13 | Foundation compatibility | VERIFIED on CPU properties; the GPU items are pending |
| 14 | AWS preflight; smoke test | Preflight: IMPLEMENTED — REAL ENVIRONMENT VALIDATION PENDING. Smoke test: PARTIALLY IMPLEMENTED, plan only, because the scratch mode is missing |
| 15 | Checkpoint and resume | VERIFIED on CPU (provenance refusal); GPU resume equivalence pending |
| 16 | Data lifecycle (replay, materialize, verify-only, frozen guard) | VERIFIED on CPU, including the partial fresh-fetch test. The full fresh-host replay is pending |
| 17 | D4 repair arm | not implemented, by design: waits for D1 |
