# DSO2 independent technical review and diagnostic handoff

Starting revision: `1091602ed8cb78592f6dba96a17b5e7116312909`, PR #27; main `4832de8b2ef114852b3258b86c77a4fee2aec451`. Review date: 2026-12-03. No AWS source data or real model weights were available locally. No GPU work, protected evaluation, training, data changes or merging was performed.

## Findings ranked by severity

| Severity / finding | Evidence and source reference | Correction / scientific implication |
|---|---|---|
| **High: archive consistency was insufficient to validate results** | [dso2_archive.inventory/evaluation](../sentinel/eval/dso2_archive.py) and [its fixtures](../tests/test_dso2_archive.py) accept ID-only score rows because the tool intentionally inventories lineage. It does not recompute metrics or replay parsing. | Retain that inventory. New [dso2.matched](../sentinel/eval/dso2.py) calls `g1_compare.reduced_reference/model_run/read_cohort/check_receipt`, governed loaders, exact score summaries and parser/metric replay. Inventory success is never scientific verification. |
| **High: duplicate predictions silently overwrote earlier predictions** | [metrics.score](../sentinel/eval/metrics.py) built an ID dictionary before rejecting duplicates. A duplicate could change a case's prediction without a denominator change. | Reject duplicate prediction IDs and duplicate input case IDs. Valid historical metrics and scorer version are unchanged; no historical artifact is rewritten. Regression exercises the actual scorer. |
| **High: oracle/autonomous contrast confounds several variables** | [trainer.evaluate_validation](../sentinel/train/trainer.py), [g1_backend](../sentinel/eval/g1_backend.py), [g1_compare.generated_rows](../sentinel/eval/g1_compare.py): target prefix/NF4/three-token argmax versus generated region/BF16/full response. | Report procedures separately and reconcile training aggregates at both steps with checksummed checkpoint logs. The proposed matched-BF16 intervention is required for causal interpretation. No historical measurement is “corrected” into a different procedure. |
| **High: potentially strong label-correlated oracle geometry** | [g1_regions.region_candidate/fixed_region](../sentinel/garden/g1_regions.py); supplied validation multiplicities are class-dependent. | Full and reduced target geometry, generated geometry, class-conditional overlap, margin/count summaries, grouped train-only shortcut probes. Geometry is privileged supervision, never an ordinary inference input. |
| **Medium: extra region tokens alter effective objective weighting** | [data.encode_target/region_weight_report](../sentinel/train/data.py), [trainer.example_losses](../sentinel/train/trainer.py): weighted token loss normalized per example. | Read original frozen token receipts; report E2/G1 normalized decision coefficients by class. A nominal weight 10 is not a constant fraction of loss. For N supervised tokens the fraction is 10/(N+9); this is not a measured gradient share. No weight change. |
| **Medium: historical score metadata is not complete semantic validation** | [g1_compare._legacy_rows/_read_reference](../sentinel/eval/g1_compare.py) establishes identity, cases and labels but does not independently check the stored score summary or that the declared decision agrees with its logits. | Diagnostic supplement verifies exactly three finite log-probabilities, source identity, prefix/greedy evidence, chosen decision allowing six-decimal rounding, and recomputed summary. Valid artifacts remain compatible. |
| **Medium: full checkpoint hashing read optimizer files into RAM** | [trainer._file_digests](../sentinel/train/trainer.py) used `read_bytes()` for every checkpoint member. | Stream SHA256 with `hashlib.file_digest`; same digest contract, lower peak memory. No pickle deserialization or tensor loading. |
| **Medium: reused development selection and repository dependence** | [DSO1_ANALYSIS](DSO1_ANALYSIS.md) documents extensive checkpoint selection and source shift. | All available frozen-schedule score checkpoints retained; plateau mean only if schedule coverage is complete. Pair-block and repository-cluster sensitivity reported. New diagnostics do not create an independent confirmation set. |
| **Medium: existing tests did not represent the deployment boundary** | Prior AWS failures involved calibration source-kind schema, data-dependent target lengths, and loaded generation-config EOS versus frozen tokenizer assumptions. Isolated mocks omitted these interactions. | New integration fixtures construct real governed exports, exclusion manifest, readiness receipt, checksummed checkpoints and all eight expected artifacts. Negative cases exercise schema, seeds, steps, stop IDs, score keys, predictions and metrics. Tokenizer/model execution remains explicitly synthetic. |

Review also inspected the current model-loading/cache/stop path, original E2 and region-first rendering/parsing, governance, reduced-cohort closure, checkpoint comparison and calibration. The completed cache/kernel infrastructure is not reopened without new evidence. No additional off-by-one decision-index or matched G1 token-boundary defect was demonstrated. Existing dedicated encoding tests remain necessary. Accuracy, pair ordering, strict recall and AUC are deliberately kept separate.

## CPU execution path

`python -B -m sentinel.eval.dso2` uses existing approved local files and writes a new diagnostic directory. It does not install dependencies, reconstruct data, fetch models, initialize CUDA or read readiness paths from arbitrary artifact strings. Source text is processed as data by the existing parsers and lexical analysis; it is never imported, built or executed.

1. Refuse protected paths and symlinks before reads. Revalidate original governance and hashes, then reproduce the frozen reduced cohort.
2. Independently validate the existing readiness receipt for both arms and exact development/validation cohorts.
3. Preserve dataset and region findings even if evaluation/reference checks fail.
4. Verify E2/G1, steps 200/340, both splits using the original trusted comparison functions. Recompute score summaries, decisions, parsing and generated metrics.
5. Read checksummed training validation logs for oracle aggregates; reject inconsistent final-run versus checkpoint entries. Missing case-level oracle predictions remain unavailable.
6. Analyze historical fixed-checkpoint scores and generated responses from exact allowlisted development directories when present. Verify their own adapter, data, prompt and calibration provenance. Historical generation requires re-parsable stored output; truncated archives cannot be certified.
7. Save deterministic aggregates plus private detailed diagnostics atomically into a new directory, without overwriting existing results.

Historical coverage includes Foundation X-F, original V3 fixed scores/calibrated generations, V6/E0, E2/E3, F1/F2, X-S/X-L, dev-v6 V3/V6/Foundation generated responses and F0's four NF4 checkpoints. Unknown or absent artifacts are recorded. F0 averaged adapters have a separate lineage contract and are explicitly not certified by the fixed-checkpoint path. V3 has no newly invented plateau policy; only its available fixed checkpoints are analyzed. Old generations with unsupported parser/scorer versions remain contextual documented evidence; this workflow does not pretend to emulate unimplemented historical parsers.

## What the outputs contain

`shareable.json` contains code-free counts and distributions: full confusion including abstentions/invalids, scores/coverage/ties, global/cross/matched AUC and strict ordering, empirical recall at 1/5/10/15/20% FPR, average precision, conditional three-token confidence/Brier/ECE, margins, subgroup support, paired transitions/intervals, region geometry/overlap, recorded runtime/tokens and token-weight coefficients. IDs, paths, source, repository, advisory and record-kind strings are not forwarded from inputs; grouping identities are ordinal pseudonyms. Language/CWE names are constrained. Raw errors, source code and model responses are not exported.

`private.json` retains case-level score/decision errors and disagreement records, subgroup keys, detailed ROC/PR points, complete aggregate tables and private error details. Both files are mode 0600 in a new mode-0700 directory under `runs/eval/dso2/diagnostic-*`. An interruption before publication leaves only a private hidden temporary directory; rerunning creates a new report. No original archive is changed.

Three-token softmax is conditional on those tokens; its ECE/Brier is not calibrated exploit probability. Missing binary scores make the full-cohort AUC unavailable; a clearly labeled scored-subset statistic is diagnostic only. Tiny subgroup counts are exposed and flagged, not ranked as reliable winners. Bootstrap intervals use a fixed seed and 2,000 replicates for exploratory diagnostics; original adoption uses its unchanged implementation. Grouped sensitivity is not a cure for selection bias.

Three-token diagnostics use the archived rounded log-probabilities and a fixed tie order. Near-tied exports cannot recover the unrounded logits; recorded generated decisions remain a separate measurement. Historical score files may lack newer runtime fingerprints; their result explicitly retains the narrower historical-runtime-declaration status.

Cheap shortcut probes use Laplace-smoothed presence Naive Bayes, fixed features and five connected repository/advisory folds. Fitting is training-only. External overlapping groups are excluded **only from the shortcut probe** with denominators reported, never from scientific model evaluation. Geometry is oracle-only. Lexical hash features and fitted vocabularies remain private. Near-duplicate search is approximate (same-language five-token shingles, four bottom-hash candidates, Jaccard >=0.85); absence of a match does not prove semantic uniqueness.

## Readiness and one owner action

After deployment of the reviewed PR commit, from the AWS checkout with the existing environment:

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2
```

This is the single comprehensive diagnostic command. It accepts no data-path override and does not launch subsequent stages. Exit 0 means the eight matched artifacts and legacy lineage inventory passed the implemented checks with no rejected evidence. Optional missing history is still listed. Exit 2 means incomplete/rejected evidence; the independent results already gathered are still published. Inspect `private.json` locally for details, and share only `shareable.json`. Source data and raw responses remain on AWS. CWE subgroups include a separately named paired-CWE view for corrected twins; it does not change their original labels. Generated CWE confusion, localization offsets and individual region-span lengths are also reported.

Use a quiescent archive. Hashes establish internal consistency with the receipts, not an independent external attestation or a guarantee against concurrent malicious modification. Reading/checksumming many historical checkpoints can be I/O-heavy; weights are hashed, not loaded as models. No numerical GPU replay is performed. If existing data are absent, do not materialize protected data to satisfy this command.

The owner next runs this CPU command and has the resulting aggregate independently assessed. Only then choose the [proposed pilot](DSO2_ROADMAP.md). No training resume is recommended.

## Test status and limitations

The complete supported Linux CI passed on implementation commit `403e3f0d0953114a4c8aeb5ba436ca1bce4fb0d6`: [run 47118902232](https://github.com/rappidAI-Research/quantum-sentinel-alpha/actions/runs/47118902232). The base job passed 872 tests with 45 skips and the foundation configuration check. The model-library CPU job passed 200 tests with one skip and two existing PEFT warnings. These job counts overlap and must not be added as unique tests.

The base job intentionally lacks model extras: its skips cover optional torch/Hugging Face tests, pinned foundation assets and the private Garden workdir. The CPU model job uses Python 3.12, PyTorch 2.15.0+cpu and Transformers 5.24.1; its one skip requires the locally cached pinned tokenizer. No Linux test failed. Neither job validates CUDA kernels, real weights or the private AWS exports.

Earlier local pre-disconnection run: 903 passed, 16 skipped and 10 macOS/platform failures (coding sandbox, shell pipeline and resource-limited extraction), also present on the starting baseline. The first 23 new integration/negative tests passed locally. After the environment disconnected, the actual pushed source, historical calibration path, privacy checks and additional negative tests were verified by the Linux jobs above. The first CI iterations exposed incomplete test-backend revision/calibration provenance; the fixtures were completed without weakening production schema or identity checks.

Skipped GPU/tokenizer/data integration paths require local pinned assets or real AWS artifacts. Passing synthetic fixtures does not establish real AWS compatibility. No claim is made to have measured AWS metrics, independently adjudicated labels or tested proposed GPU interventions.

## Adversarial self-review and deliverable status

| Requested deliverable | Status at implementation handoff | Strongest remaining objection |
|---|---|---|
| Expanded evidence record | Completed as a sourced/documented register; numerical AWS reconciliation pending | Owner percentages may conceal different checkpoint/metric definitions |
| Independent technical audit | Completed, references and narrow fixes above | Static review cannot establish runtime numerical equivalence |
| CPU failure diagnostic | Completed implementation and Linux CI; real AWS execution pending | Real private artifact variants may reveal additional supported/unsupported structures |
| Regression tests / CI | Completed supported Linux suite; skips and local platform failures recorded | Mock model/tokenizer results are not GPU tests |
| Literature review | Completed with primary sources, contrary findings and license gaps | Most evidence is C/C++/Java and may not transfer |
| Dataset / oracle-gap investigation | CPU implementation and controlled causal design completed; actual findings partially blocked by AWS | Geometry association does not establish exploitation; semantics needs qualified review |
| Foundation / architecture assessment | Completed as an evidence-qualified assessment | No matched alternative-foundation measurements yet |
| Ranked competing strategies | Completed, six distinct directions and counterarguments | Ranking is a reasoned judgment, not measured success likelihood |
| Roadmap / controls / budgets | Completed proposal, requires owner decision | Small reused-set pilots cannot support adoption |
| Exact AWS command | Provided above; deploy the final verified commit first | Source archives must be present and quiescent |
| Owner handoff | One action: execute CPU diagnostics, share code-free report | Final research conclusion remains blocked until that evidence is assessed |

This assignment delivers executable evidence gathering and a decision strategy, not a confirmed dominant root cause. It must not be described as a completed empirical investigation while AWS results and independent semantic adjudication are unavailable.


## DSO2-P1 independent implementation review (2026-12-03)

| Severity | Finding and source | Resolution / remaining limit |
|---|---|---|
| High | `dso2.history_scores` called `archive.commit` on every score file. `decision_scores.main` v1 never wrote `git`; matched E2 fixtures included it and masked the defect. | Version-aware v1 handling preserves absent evaluation commit as unknown; present git and matched wrappers still require clean commit evidence. Existing data/model/checkpoint/metric checks remain. Unknown/malformed contracts still fail. |
| High | `dso2_history.generated` compared a CLI calibration artifact with the helper's smaller dictionary. The CLI adds `scores.path/sha256`. | Validate and retain this link against the known approved score file, then compare the complete calibration. A missing optional link is not fabricated. Unknown extras fail. Both writer shapes have regression tests. |
| Medium | Optional historical rejections determined the whole DSO2 exit status. | Keep every rejection in public/private reports, contain optional history collection exceptions, and decide matched readiness independently. Mandatory governance/receipt/cohort/archive failures still block. |
| High, prevented | Treating three random draws as three independent cases or averaging recall only over available outputs would inflate evidence. | Within-case decision indicators and margins, all-case denominators/missing bounds, complete-pair primary intervals, repository sensitivity; explicit regression counterexample. |
| High, prevented | A per-checkpoint/per-resume time cap could exceed the owner's three-hour ceiling. | Reuse the persistent whole-experiment budget ledger, lock, supervisor and orphan watchdog; reserve before loading; checkpoints and aggregate recovery survive termination. |
| High, prevented | Untrusted scanned source could be imported or executed by an analyzer. | Existing offline read-only container runs only committed analyzer code; JSON stdin source, fixed output contract. Missing isolation has no host fallback. Real container coverage is included in Linux CI where available. |
| Medium, remaining | Independent proposals are a small visible-call heuristic, not verified taint/data-flow reasoning. JS/TS/Go use lexical recognition; dynamic dispatch/aliases/template expressions may be missed. | Report static-only screening and complete coverage. Failure of this particular heuristic does not disprove independent localization generally. No claimed vulnerability correctness from a sink name. |
| Medium, remaining | Autonomous prefixes may use a different serialization from canonical forced prefixes. | Keep actual private prefix token traces/digests. Primary oracle-versus-randomized-geometry contrast uses identical serialization; autonomous contrasts retain this limitation. |
| Medium, remaining | CPU p90 runtime proxy cannot measure new forced-prefix GPU latency or guarantee the three-hour estimate. | Per-case token audit, explicit conservative estimate/stress scenario, first-eight-case runtime gate and enforced hard total deadline. Actual AWS preflight/inference remains necessary. |

Initial P1 implementation `ca409eab1343ef3099a9c4f3d6bfde953b9ca4f1` passed the full supported Linux jobs: **906 passed / 47 skipped** in the base suite and **237 passed / zero skipped** in the model-library CPU suite, including the actual SHA-pinned Ornith tokenizer. Counts overlap. [CI run](https://github.com/rappidAI-Research/quantum-sentinel-alpha/actions/runs/47138598013). Additional interruption, budget and static-container tests were then added and must pass on the final PR head. No synthetic/CPU test is presented as GPU validation. The local workspace lacks test dependencies; automatic approval review rejected local dependency installation under the earlier no-reinstallation instruction, so the existing Linux CI executes the full suites.

### Adversarial conclusion and deliverable accounting

The AWS aggregate supports a failed primary G1 adoption and a substantial **procedure-confounded** oracle signal. It does not show that G1 exploits target geometry or that localization alone can recover recall. Title-like evidence, withheld definitions and effective loss dilution are credible hypotheses, not established causes. Historical F1's recall improvement must be retained together with its higher FPR.

Engineering deliverables: version-aware historical readers, controlled six-condition score pilot, immutable selection/provenance, gated/resumable inference, total budget, CPU preflight, tests and protocol/runbook are implemented. The exact final CI outcome is recorded in the PR handoff. Empirical deliverables: real historical revalidation, private-data P1 token/timing preflight, and causal P1 results remain **blocked on owner-run AWS CPU preflight and subsequent separate GPU approval**. No request for source-code upload is needed. G0, G2, G1 seed 2 and merging remain suspended.

Single next action: execute the consolidated CPU command in [DSO2_P1_PROTOCOL.md](DSO2_P1_PROTOCOL.md), review/share only its aggregate, and decide on the separately bounded GPU pilot. If no useful nonprivileged capability survives the controls, prefer E2 semantic-context P2; do not extend G1 by repeatedly tuning region policies.
