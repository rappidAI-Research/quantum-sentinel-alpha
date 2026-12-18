# DSO2-P1: controlled region mechanism pilot

Status: implementation for owner review, **GPU execution not authorized by implementation**. Protocol `dso2-p1-region-mechanism-v1` is separate from historical G1. G1 step 200 failed adoption; original E2 step 200 calibrated remains the standalone reference. G0, G2 and G1 seed 2 stay suspended. No training, data changes, new rights, weights publication or merge.

## Question and limits

Does the existing G1 adapter have useful region-conditioned decisions that an independent visible-code proposal can access? The old oracle result mixes target information, NF4 training representation and three-token teacher forcing; autonomous evaluation used BF16 and parsed generation. P1 holds representation and the score calculation fixed. It cannot certify security reasoning, label correctness, model adoption or independent generalization.

## Frozen design

The CPU preflight writes a new private `runs/eval/dso2/p1-region-mechanism-v1/plan.json`. It binds the original readiness receipt, exclusion manifest, both G1 checkpoint digests, all eight matched evaluation hashes, tokenizer, packages, clean code commit, policy, selected cases and every forced region. An existing different plan is refused, never replaced. It does not update G1 readiness.

Selection uses only governed **validation** cases, at most 24 complete vulnerable/corrected pairs and 16 abstentions (64 cases). Sort identities by SHA256 with seed 20261203. Allocate one pair/abstention slot per language in alphabetically sorted cycles, redistributing exhausted quotas. Sort selected pair/case blocks by a separate hash. Report available/selected counts; unmatched positives are outside this mechanistic subset. No outcomes, margins, previous generated regions or error categories enter selection. This already-used validation split is not an independent confirmation set.

Both checkpoints have exactly the same selected cases and interventions: step **200 primary**, step **340 exploratory**. Never select the better checkpoint. Every source excerpt and context string is unchanged. Prompt `quickeval-review-region-v1`, pinned Ornith revision, BF16 unquantized loaded foundation and verified adapter, no thinking, greedy region generation, no calibration/logit bias. CPU budgets come from the original readiness receipt. No truncation or silent exclusion is allowed.

| Condition | Region construction | Privileged? |
|---|---|---|
| Autonomous | Generate up to the actual region/decision token boundary with the existing G1 stopper | No |
| Oracle | Existing governance-verified target ranges | Yes: contains target/fix information and geometry |
| Label-blind random | One span of `ceil(visible_lines/5)` lines; uniform feasible start | No |
| Geometry random | Preserve ordered oracle span lengths/count; uniformly distribute unused lines among gaps, without overlap | Yes: intentionally retains target-derived geometry |
| Independent visible-code proposal | Fixed `visible-calls-v1` candidate rules, below | No |
| Whole excerpt | One span, line 1 through last visible line | No; excerpt length can still correlate with label |

There are **three fixed draws** for each random condition. SHA256 binds case ID, condition and draw to the random seed. Draws are shared across checkpoints. Geometry is never shortened or merged; impossible geometry is an integrity failure. Adjacent spans remain separate. Randomization may reproduce the oracle when geometry occupies all lines; this is a real limitation, not grounds for replacement. Conditions are hash-counterbalanced within each case, identically across checkpoints.

After each region, all six conditions run the **same G1 `DecisionStep` through a single-token `generate` call**, with the same generation configuration. It captures full-vocabulary log-softmax values at the same three decision-token IDs. Autonomous prefixes retain their generated token IDs, saved privately with a digest. Forced prefixes use one canonical JSON serialization. Autonomous-versus-forced contrasts can still include a serialization effect; the primary oracle-versus-geometry-random contrast uses the same canonical serialization on both sides. Forced prefixes must round-trip and preserve both prompt/region and region/decision token boundaries. Unexpected stop IDs, nonfinite scores, malformed/unfinished regions and out-of-bounds coordinates are not repaired. Non-decision global argmax is recorded separately from the explicitly restricted three-way token decision. No complete answer, CWE, localization finding or evidence is reconstructed.

This version freezes **score-only** analysis. The roadmap's optional 16-case complete-answer check is not enabled. Full response metrics remain unmeasured, so the pilot cannot claim improved generated strict recall. This avoids spending the fixed budget on an optional second measurement protocol.

## Independent proposal and isolation

The existing `ContainerExecutor` verifies a digest-pinned, unprivileged container with no network, read-only filesystem/mount, dropped capabilities, no new privileges and resource limits. Only the trusted analyzer is mounted. Source is a JSON string on stdin, never a Python module, command, test, build script or imported dependency. No credentials, repository, advisory, CWE, target regions, fixes or siblings enter the analyzer.

Python uses AST call nodes, with tokenization fallback for incomplete excerpts. JavaScript, TypeScript and Go use a fixed lexical call-site recognizer after masking comments and literals. It is **not** data-flow/taint analysis and does not resolve dispatch, aliases or template interpolation. Prefer calls from the committed sink-name list; otherwise use call sites as neutral candidates. Select the first three distinct candidate lines with one adjacent line of context, merging overlaps. The heuristic alone flags a known sink name, otherwise abstains; flags are not verified findings or safety judgments.

Unavailable isolation, unsupported/unparseable code, input limits and no candidates remain explicit missing proposals. There is no host-analysis fallback or automatic image/dependency installation. CPU preflight records this coverage before approval. The static condition retains a missing row for every unavailable case. This is the roadmap's “where feasible” qualification, **not an inference failure**: known unavailable proposals are not scheduled for GPU scoring and do not enter the unexpected-inference-failure gate. Total coverage and all-case metric bounds still include them. If static coverage is absent or selective, production accessibility remains unanswered; do not infer that the model lacks it.

## Analysis, denominators and uncertainty

All scheduled cases/draws/checkpoints remain in private observations. The shareable report contains aggregates only. Three-way decisions are restricted token argmax, never parsed response decisions. Confusion matrices include abstention and missing/invalid outputs. For random conditions, average decision indicators within each case; the matrix therefore has expected fractional counts over draws, with the original number of cases as denominator. Report recall, FPR, abstention recall, missing-score bounds, global-argmax coverage, latency and generated/prefix token counts.

The original protocol text specified `finding - max(no_finding, abstain)`. **Post-run implementation audit, 2026-12-03:** the frozen implementation actually called `decision_scores.finding_score`, which computes `finding - no_finding`, after rounding each log probability to six decimals, and averaged the three draw margins **within case**. The supplied P1 results use this executed procedure. This is a protocol/implementation discrepancy, not evidence that the two definitions are interchangeable. No historical scores, success criteria or results are rewritten. A sensitivity calculation for the originally written formula would require the private per-observation score archive, but no new GPU inference. See [the final record](DSO2_P1_RESULTS.md).

A strict win requires the positive mean margin to exceed its matched negative's. Ties are not wins. A missing draw makes that case's mean score unavailable; no complete-case deletion. Report scored-pair counts and worst/best missing-score bounds. The primary ordering estimate and its interval are unavailable unless all required pairs have scores.

Primary contrast: **oracle minus geometry-random strict ordering at step 200**. Secondary descriptive contrasts: geometry-random minus label-blind random, static minus autonomous, oracle minus autonomous. Step 340 repeats all contrasts as exploratory. Use 2,000 paired bootstrap resamples (seed 1234) and repository-cluster sensitivity. Recall/FPR/abstention contrasts average within case before paired intervals. No claims of multiplicity-adjusted secondary significance are made; an inferential follow-up must predeclare Holm-adjusted tests. This small, previously examined validation set cannot establish a broadly reliable effect.

## Budget, stopping and recovery

The **single three-hour ceiling** covers both checkpoints, all conditions/draws, model loading, live smoke checks and resumed attempts. At 64 cases this is 1,280 scheduled observations, fewer actual GPU calls where a static proposal is known unavailable. The persistent existing `ExperimentBudget`, exclusive lock, supervisor timeout and independent worker alarm enforce the ceiling. `EvalCheckpoint` saves each completed observation with a checksum. A torn last append is recoverable; other corruption, code/package/environment mismatch or changed provenance fails closed.

CPU feasibility uses verified historical per-checkpoint p90 full-response latency, the measured mean extra-prefix prefill ratio, a 25% margin, and a total 20-minute load reserve. It also reports a slower observed-maximum stress scenario. Historical validation p90 is 5.069/5.024 seconds; full-response mean is 4.377/4.359 seconds. This is a conservative planning proxy for shorter score calls, **not a measured P1 runtime guarantee**. The first eight outcome-independent complete case blocks at each checkpoint update the projection. No shrinking of the subset or dropping of a costly condition is permitted after results are seen.

Stop on integrity/technical failure, more than 5% unexpected missing scores after 20 attempted inference outputs, projected remaining runtime exceeding remaining total budget, operator interruption or hard deadline. Known static noncoverage is separately frozen and reported as described above. An operational stop is an incomplete/inconclusive pilot, not a negative scientific result. Never reset/delete the budget ledger to continue. A stopped poor-quality run requires owner review, not repeated retries to select better outputs. Ordinary recoverable interruption can resume with the same command, commit, environment and remaining ledger budget. EC2 billing does **not** stop when this program stops.

Planning cost at the historical default USD 1.861/hour is at most **USD 5.583** of scheduled GPU instance time. Supply the actual rate with `--hourly-usd` at preflight. Storage, taxes and idle instance uptime are additional; this is not a current AWS price quotation.

## Owner commands

Deploy the final reviewed PR commit with `git fetch origin research/dso1-g1-preflight` and `git switch --detach <reviewed-commit-sha>`. Keep the existing `.venv`, cached foundation, adapters, exports and receipts. From that clean checkout run **one consolidated CPU command**:

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2_p1 preflight
```

It also reruns the corrected optional historical diagnostics. Share only `runs/eval/dso2/p1-region-mechanism-v1/preflight-shareable.json` and the newly printed DSO2 `shareable.json`. Source code, raw replies, case identities and checkpoint contents stay on AWS.

Only after explicit separate owner approval of that plan and feasibility report:

```bash
DSO2_P1_GPU_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2_p1 run
```

The same command resumes safely without extending the total ceiling. The aggregate is `runs/eval/dso2/p1-region-mechanism-v1/shareable.json`. The optional CPU `report` stage can reconstruct aggregates after interruption; it loads no model weights.

## Decision after P1 and strongest alternatives

If the BF16 oracle gap disappears, the older representation/measurement difference is a leading explanation. If oracle and randomized geometry behave similarly, geometry/information shortcuts are a leading explanation; low power remains an alternative. If oracle beats geometry random but independent proposals fail, privileged localization may be useful without a production-accessible proposal. Static improvement over autonomous and random controls is a reason for independent confirmation, never automatic G1 adoption.

If no useful nonprivileged signal survives these controls, recommend the bounded **E2 semantic-context P2** from the roadmap. Do not iterate G1 region policies or train another variant in response to this pilot. Missing static coverage or broad intervals mean uncertainty, not disproved capability. Original G1 thresholds and its failed outcome are unchanged.
