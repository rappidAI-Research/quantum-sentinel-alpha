# Garden v8.1 — controlled training study and pre-registration (Phases D and E)

Status: **frozen design, nothing run.** Version `garden-v81-prereg-1`, committed before any v8.1 training and before any
member of the sealed confirmation cohort was built. The v8 criterion (docs/GARDEN_V8_QA.md, `garden-v8-eval-v1`) stays
historical and unchanged; it was not met.

## 1. What the evidence allows (docs/GARDEN_V81_RCA.md)

- **Arm differences.** No arm difference observed so far survives multiplicity control, and arm orderings do not replicate across cohorts.
- **Resolution.** The existing cohorts resolve about 0.08 cross-pair AUC at best. A study aimed at +0.03 needs about 440 independent families in its confirmation cohort.
- **Data change available today** (v8.1-α: v8 plus mined hard negatives plus 4 CWE refinements): too small to justify a training run on its own.

Therefore the study is gated. GPU work starts only when the evaluation and the data can carry it.

## 2. Gates (each needs a separate owner decision)

| Gate | Work | GPU | Estimate | Starts when |
| --- | --- | --- | --- | --- |
| G0 | Case export (`v81-cases`), C1/C2 cohort build, data expansion from approved repositories (rights decided 2026-12-11: 179 of 188 repositories bound) | none (CPU, network for pinned public sources) | CPU hours; disk about 20–40 GB transient | **approved 2026-12-11** |
| G1 | ESS C/D diagnostic for the 7 evaluated arms (`eval-cases --cases ess_cd`) | about 1–2 h | ≤ 4 USD (ledger cap 1.5 h per arm) | **approved 2026-12-11** |
| G2 | D1 (data effect): 3 trainings + evaluation of 4 arms on calibration and confirmation | about 10.3 h training + about 2 h evaluation | ≈ 23 USD (cap 12 h per training) | **approved 2026-12-11 subject to:** G0 done, ≥ 300 confirmation families built, v8.1-β export frozen, trainer integration reviewed |
| G3 | D2 (foundation) | about 3.5–7 h | ≈ 7–13 USD | D1 analysed |
| G4 | D3 (objective) and/or D4 (repair) | about 7 h each | ≈ 13 USD each | only if justified by D1/D2 |

Costs at 1.861 USD/h with the Q1 runtime basis (45 s per optimizer step of 16 examples at 4,096 tokens, scaled by mean tokens). These are estimates, not measurements.

## 3. Experiments

Shared settings:
- Every training starts a fresh LoRA. No warm start from any earlier adapter.
- NF4 QLoRA, rank 16, alpha 32, dropout 0.05, the 200 verified target modules
- LR 1e-4, warm-up 3 %, effective batch 16, max length 4,096
- **842 optimizer steps**: the v8 control's schedule, matched compute
- checkpoints every 50 steps, all kept
- The pre-registered endpoints are the final step (primary) and Step 200 (secondary), with no checkpoint selection.

### D1 — data effect (primary experiment)

Arms (committed configurations `configs/train/qlora_qwen35_9b_garden_v81_d1_*.yaml`, registered in `sentinel.train.config.GARDEN_V81_CONFIGS`, differing from the completed v8 control only in run name, output directory, manifest/export and seed — enforced by `check_v81_config` and tests; they replaced the earlier drafts):

| Arm | Foundation | Data | Objective | Seed |
| --- | --- | --- | --- | --- |
| `qwen_v8_control` (exists, reused) | Qwen3.5-9B@c202236… | v8 export | v8 control: E2 objective (decision weight 10, per-example mean), uniform weights, minimal targets, detection only | 1234 |
| `d1_qwen_v8_control_s2` | same | v8 export | same | 2 |
| `d1_qwen_v81_control_s1234` | same | v8.1-β export | same | 1234 |
| `d1_qwen_v81_control_s2` | same | v8.1-β export | same | 2 |

- **Why the control recipe.** It matched or beat the primary on ESS, is the simplest objective, and isolates data. Semantic records and pair ranking carry no demonstrated benefit (R6, P1).
- **Matching.** Identical optimizer steps and examples per step (matched compute). Unique families, repeats and supervised tokens are reported per arm. They are not forced equal, because more independent data is the treatment.
- **The existing v8 control is reused** as seed 1234 of the reference. Its configuration is identical except the seed (test-enforced).

### D2 — foundation effect (conditional)

- `d2_ornith_v81_control_s1234` is D1's v8.1 arm with the foundation Ornith-1.5-9B@489cb97… (E2's foundation): same LoRA modules, data, objective, schedule and seed.
- Run only after D1. Its comparison partner is `d1_qwen_v81_control_s1234`.
- A second seed only if the first contrast exceeds 0.03.

### D3 — objective effect (conditional, one component)

- Only if D1 shows a data gain. Same foundation and data as the winning D1 arm.
- Exactly one change, chosen beforehand in this order of evidence:
  1. grounded detection targets (v8 primary's detection target) instead of minimal targets;
  2. hard-negative ranking pairs against cross-family hard negatives.
- Semantic auxiliary records are not re-tested without new evidence (R6).

### D4 — repair retention (conditional)

- Only if repair is part of the release scope.
- A separate repair adapter on the frozen detection adapter's foundation, compared with E2-style joint training at matched steps.
- Reported separately: applicability, syntax, functional tests, security tests. Applicability alone is never sufficient.

**Abort criteria.** Applied to every training:
- the ledger cap is reached;
- the training loss goes non-finite;
- validation decision invalid rate > 5 % at two consecutive evaluations;
- the bound export, configuration or foundation revision differs from the plan.

An aborted run is reported, not rerun with changed settings.

## 4. Evaluation sets

| Set | Role | Families (advisories sealed / expected after build) |
| --- | --- | --- |
| C1 `repo_disjoint` calibration + confirmation | validation-bucket repositories, new advisories (before and after the cutoff) | 87 / 176 advisories (≈ 26–52 / 53–106 families at an assumed 30–60 % build yield) |
| C2 `temporal` calibration + confirmation | post-cutoff advisories of train-bucket repositories (temporal quarantine; repository-overlapping, reported separately) | 214 / 529 advisories (≈ 64–128 / 159–317 families at 30–60 %) |
| Development / diagnostics | frozen v8 validation families, ESS, Garden v6 cohorts | historical; never confirmatory |

- Calibration and confirmation membership is fixed by `sentinel.garden.v81.cohorts` (salted hash, 30/70) over the OSV snapshots of 2026-12-09.
- `data/garden/v81/cohorts/sealed_commitments.json` holds the calibration members and SHA-256 commitments of the confirmation members.
- Confirmation items are materialized only by `unseal` (`GARDEN_V81_UNSEAL_APPROVED=1`, after all G2 trainings finished).
- Families that fail the label-blind build gate drop out identically for every arm.

## 5. Primary hypothesis and criterion (D1)

**H1:** v8.1-β data improves threshold-free discrimination over v8 data under the identical control recipe.

- **Metric.** Cross-pair AUC of the two-way score logprob(finding) − logprob(no_finding), condition B_context.
- **Pairs.** Vulnerable and corrected items of different families, with resampled copies of one family never paired.
- **Set.** The pooled confirmation cohort (C1 ∪ C2), stratified by cohort.
- **Estimate.** The mean over the two seeds of each data arm: (v81_s1234 + v81_s2)/2 − (v8_s1234 + v8_s2)/2.
- **Interval.** Paired **repository**-cluster percentile bootstrap (amendment A2, in force), 2,000 resamples, seed 20261211, stratified by cohort. The family-cluster interval is reported beside it.
- **Success:** estimate ≥ **+0.03**, the 95 % interval excludes 0, and both per-seed contrasts (v81_sX − v8_sX) are positive.
  - A gain whose interval includes 0 is "inconclusive".
  - A single-seed gain is never reported as a general improvement.
- **Power.** The build yield of new advisories is an assumption (30–60 %; not measured for these pools). It gives 210–420 confirmation families and an MDE at 80 % power of 0.043–0.031. The threshold of 0.03 is detectable only at the upper end.
  - Seed averaging reduces training noise but not item-sampling noise.
  - Below 280 built families (MDE > 0.037), H1 is declared underpowered before unsealing. The decision to run G2 is then the owner's, with that power stated.

## 6. Secondary criteria (reported, Holm-adjusted across the D1 family of tests)

| Metric | Definition | Material change |
| --- | --- | --- |
| Recall at 10 % FPR | two-way score; threshold chosen on the **calibration** cohort at FPR 0.10 and applied unchanged to confirmation, where actual FPR and recall are reported with intervals | +0.08 (power about 0.45–0.7 at 210–420 families — stated in advance) |
| Cross-pair AUC, A_isolated | as primary | +0.03 |
| C1 and C2 separately | as primary | reported, not tested |
| Generated decisions | precision, FPR, recall, strict recall (localization overlap AND CWE equal or a MITRE parent/child of the label — a new metric, the historical exact-match metric reported beside it), invalid rate | no regression > 0.05 (invalid: none > 0.01) |
| Abstention | abstention recall and over-abstention on insufficient-context items | no regression > 0.05 |
| Grounding | identifiers per item and unsupported-identifier rate | reported together, never the rate alone |
| Matched-pair AUC, strict ordering | diagnostics only (length-confounded, R2) | not tested |

## 7. Ambitious absolute targets (not success criteria)

These are research targets, evaluated on the confirmation cohort at the calibration-chosen threshold. They are reported, never claimed as reached unless measured:
- accuracy ≥ 70 %
- precision ≥ 85 %
- recall ≥ 55 %
- FPR ≤ 12 %
- strict recall ≥ 25 %
- cross-pair AUC ≥ 0.78
- invalid ≤ 1 %
- patch applicability ≥ E2 (only if repair is in scope)

Reporting an FPR of 12 % with ± 3 pp needs about 540 confirmation negatives; the expected cohort has 210–420. The FPR interval will therefore be about ± 3.5–5 pp.

## 8. Analysis rules

- **Order.** Candidate selection uses only development, calibration and validation loss. The confirmation cohort is evaluated once, for all arms together, after G2 training finished.
- **One decision per cohort version (amendment 2026-12-11, before any v8.1 training).**
  - The confirmation cohort is unsealed exactly once, for the D1 study plan frozen with `cohorts freeze-plan`. This is enforced by the unseal ledger.
  - D2, D3 and D4 decisions use development and calibration data only and are reported as exploratory, unless a new, versioned confirmation cohort is sealed before their training.
  - Scores follow the v8.1 scoring contract (`sentinel.eval.v81_metrics`): one two-way score, the corrected cluster bootstrap, and recall at a frozen calibration threshold reported separately from recall at an empirical FPR.
- **Advancement versus qualification.**
  - **Research advancement** requires the D1 criterion (§ 5) *and* a recall gain at the frozen calibration threshold with the observed confirmation FPR ≤ 0.12.
  - **Product qualification** additionally requires the absolute targets of § 7 on the confirmation cohort.
  - An AUC gain alone is reported as a research signal, never as a qualified security model.
- **Amendment A2 (in force: owner approval of 2026-12-11, before any cohort item was built).**
  - **Finding.** The public calibration members show strong repository concentration:
    - C1: 87 advisories from 27 repositories, 38 of them (44 %) from `mattermost/mattermost`. The 30/70 partition is a salted hash, so the confirmation part is expected to be concentrated alike.
    - C2: 214 advisories from 118 repositories, at most 9 per repository.
  - **Consequence.** Families of one repository share code style, maintainers and vulnerability classes, so they are not independent. With an intra-repository correlation of 0.1, C1's design effect is about 2.9 (effective size ≈ 30 of 87). The family-level bootstrap of § 5 would then understate the interval, and a C1 result would largely be one repository's result.
  - **Rule**, applied label-blind before any item is built:
    - (a) the cohort build applies the training intake's per-repository cap: at most 12 built families per repository and cohort, chosen by the same deterministic salted rank;
    - (b) the primary interval of § 5 becomes the paired **repository**-cluster bootstrap (`v81_metrics.paired_bootstrap(..., clusters=repository)`). The family-cluster interval is reported beside it.
  - **Effect.** Both make the test stricter, never easier.
  - **Implementation** (`sentinel.garden.v81.cohort_build`, `sentinel.eval.garden_v8_eval report --cases d1`):
    - the cap applies per cohort and per partition role, in the salted label-blind order `sha256("gv81-cohort-rank:" + advisory)`;
    - clusters are repositories within a cohort.
- **Measured build yield (information, 2026-12-11).** The yields of § 5 were assumptions; on train-bucket advisories they are now measured (docs/GARDEN_V81_DATASET.md § 3b):
  - 54 % of reachable candidates were accepted (first run: 142 of 261);
  - 43 % of processed candidates with the diversity caps (61 of 143).
  - Applied to the 705 sealed confirmation advisories, this gives about 300–380 families, before cap (a). Validation-bucket and post-cutoff advisories may yield differently. The ≥ 300-family precondition of G2 is therefore plausible, but not assured.
- **Measured confirmation size and power (information, 2026-12-12; § 5's power rule applied, no criterion changed).**
  - The builder with A2, on the repositories with a recorded approval, gives 62 confirmation families: C1 2, C2 60 from 24 repositories.
  - The MDE is 0.080 (ICC 0) and 0.093 (intra-repository correlation 0.1).
  - Approving every C1/C2 repository with a license file would give about 170 families (MDE about 0.048–0.056). That projection uses the measured 37 % yield and is calibrated by the built cohort.
  - The pre-registered +0.03 needs about 550–600 families under that clustering.
  - By § 5 ("below 280 built families … declared underpowered before unsealing"), **H1 is declared underpowered**. G2's ≥ 300-family precondition is unmet, and the study plan is not frozen. Running G2 anyway, enlarging the confirmation cohort with a new versioned seal, or redefining the decision are owner decisions that need a new pre-registration entry before any D1 training.
- **Freeze gates (2026-12-12; preconditions, stricter than before, no criterion changed).** `cohorts freeze-plan` now also requires the statistical gates of `cohorts.power_gates`, evaluated on the build's label-free aggregates:
  - MDE ≤ 0.03 at an intra-repository correlation of 0.10 (effective sample size);
  - largest repository ≤ 5 % of the confirmation families, design effect ≤ 1.5, at least 150 repositories;
  - at least 200 calibration and 300 confirmation negatives (B_context);
  - at least 3 languages with ≥ 10 % each.

  The ≥ 300-family minimum stays. The D1 success criterion (§ 5) is unchanged.
- **Proposed amendment A3 (NOT in force; owner decision): a separately versioned, keyed confirmation cohort v2.**
  - **Why.** The sealed v1 pools reach at most about 230–260 families under every rights decision. Waiting for new OSV advisories is not the only remedy.
  - **Source** (`sentinel.garden.v81.cohorts_v2`). Garden v6 discovered 10,299 fix-linked advisories. Most never became a Garden record, and none of the following was trained on by a D1 arm:
    - c3_reserved: train-bucket repositories without any v8 or Beta-2 training family, repository-disjoint like C1;
    - c2_ext: such repositories after the cutoff;
    - c1_ext: validation-bucket repositories.

    The pool has 3,554 advisories in 1,916 repositories. The protected holdout, repositories with training families, and advisories used for training or model selection are excluded.
  - **Partition.** An HMAC with an owner-held key, which gives real confidentiality: the committed pool alone does not reveal roles. Calibration items and identifiers stay on the evaluation host.
  - **Reservation.** Once adopted (`cohorts_v2 reserve`), the training intakes refuse every v2 pool advisory and reserved repository.
  - **Use.** Any confirmatory D1 uses v2 instead of v1, with identical analysis (§ 5 with A2) and gates. v1 stays sealed and unused.
  - **Measured before the seal.** The yield on the already-approved part is measured role-free and label-free (`cohorts_v2 measure`). The projections are in docs/GARDEN_V81_DATASET.md § 5b.
- **Exploratory screening protocol (2026-12-12; consumes no confirmation cohort).** `garden_v8_eval screening --candidate A --reference B` pools the frozen v8 validation families, ESS and the C1/C2 calibration role, stratified by set, with a family-cluster bootstrap. The rule is fixed in advance (`SCREENING_RULE`): advance to a confirmatory study only if:
  - the pooled cross-pair AUC difference is ≥ +0.03;
  - its 90 % lower bound is > −0.01;
  - no set is below −0.03.

  A screen is a go/no-go for GPU investment and is never reported as an improvement.
- **How the confirmation cohort is built before training (implementation of § 4, 2026-12-11; no criterion changes).** The ≥ 300-family precondition of G2 needs the number of built confirmation families before training. The builder therefore runs the label-blind pipeline over both roles, but for the confirmation role it writes nothing except:
  - label-free aggregates: families, repositories, cluster sizes, languages and item counts;
  - a SHA-256 commitment over the items and labels.

  In detail:
  - Confirmation candidates keep no acquisition cache and no source tree.
  - No member identifier is written.
  - Every rebuild with the materialization step (`unseal`: owner approval, completed training, single use) must reproduce the committed build exactly, or nothing is written.
  - The pool of both roles is recorded unmarked (`data/garden/v81/cohorts/pool.json`), because the OSV snapshots cannot be downloaded again in identical form. This adds no information beyond the public salt (v1 seal: integrity, not confidentiality).
  - Rights: cohort items come only from repositories with a recorded owner approval, as v8's evaluation families did. A training approval qualifies, and so does an evaluation-only approval (`approved_for_evaluation` in `data/garden/v81/approvals_cohorts.yaml`, which never admits training). Unapproved repositories are never fetched.
- **Status.** Any candidate chosen on development data is "exploratory" until confirmed.
- **No changes after unsealing.** Data, hyperparameters, thresholds or criteria are not changed after unsealing. A new hypothesis needs a new pre-registration and a new cohort.
- **Excluded.** The protected holdout bucket is never read.
- **Reporting.** Failed criteria are reported as failed.

## Recovery addendum, 2026-12-12 — before any D4 outcomes

### A3 remains a proposal

The 3,554 original entries define the reservation boundary. Before allocating roles, collapse transitive advisory aliases and shared repository/fix identities. Exclude historical training and evaluation overlaps at repository level as detailed in [Dataset § 5b](GARDEN_V81_DATASET.md#5b-keyed-cohort-v2). For v2 only, resample whole repositories within strata defined by the set of sources represented in each repository. A mixed repository must stay together in each bootstrap replicate. These changes require explicit A3 approval. The projected means cannot satisfy a gate. Use the actual build, the unrounded MDE and all existing A2 thresholds.

### Exploratory D4 repair retention

This rule supersedes the earlier two-arm D4 proposal for screening only. It fixes a single comparison before any candidate run. It neither authorizes training nor amends the D1 study. Require a separate owner-approved protocol binding the candidate, data, runtime, budget, calibration cutoffs, case identities and evidence hashes. Use no confirmation data. Without those bindings, the analysis is a consistency check only.

1. Match the same 92 historical cases for Q1 step 346, v8 Control and the candidate. Verify IDs and test evidence against the private archive. Record application, syntax, functional regression and the targeted property separately as booleans. A failed prerequisite makes downstream success false. A missing test or ambiguous outcome blocks review. A property success requires discriminating evidence on the known original and corrected controls under the same isolated test conditions.
2. Require at least 61 applicable patches, within four of Q1's 65. Control has 34. Count a repair only when both functional and property checks pass. Require at least ten net additional matched successes versus Control (over ten percentage points on 92 cases), one-sided exact paired sign test p ≤ 0.05 on discordant pairs, and no more than four fewer combined successes than Q1 (under five points of tolerated loss). These are practical screening margins. Related cases limit interpretation of the nominal p-value.
3. On both frozen v8 validation and ESS B_context, compare with **each** reference. Require AUC loss ≤ 0.03 and losses in recall, strict recall and abstention recall ≤ 0.05 each. Use a fixed per-arm threshold targeting 10% FPR on a disjoint, previously designated development calibration set. Require observed FPR ≤ 12% in each set. Report denominators, threshold ties and uncertainty. Small calibration samples make this check noisy.
4. Evaluate complete code-free evidence with `sentinel.eval.v81_repair`. All gates are conjunctive. Applicability by itself cannot advance. The program checks outcome consistency and counts, while the independent reviewer must verify identities, cutoffs and underlying test logs. A pass permits review for a new confirmation proposal only. No fallback to D1 confirmation, repeated tuning on the screen, or claim of improved security follows.

Historical Q aggregates do not contain the required joint functional and property results. The screen is unevaluated.
