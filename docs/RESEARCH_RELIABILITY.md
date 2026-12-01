# DSO1 research reliability and controlled reasoning

## Status and scope

The original X2′ protocol stays available. A and C completed on the AWS L40S. At the reported interruption, B had 37/200 training probes complete, with 7 invalid replies (18.92%). Each invalid reply consumed 4,096 generated tokens and had an empty parsed visible answer. This is consistent with exhaustion before a usable answer. It does not establish a repetitive reasoning loop. The original B checkpoint, controls, logs, weights, data and training authorization remain the record for that experiment.

Keep the original B run paused. With 7 invalids, its rate is still mathematically recoverable under the original 5% rule across 316 cases (at most 15 invalids, so at most 8 more); the 37-case observation is incomplete, and early stopping under a new rule would not complete that experiment. Resume the original protocol only if the question warrants the cost, using the commit and environment recorded in its checkpoint.

PR #25's 70 targeted regressions and five L40S preflight profiles passed according to the owner. Non-thinking measured 24.81 tok/s, thinking 26.39 tok/s. Those measurements apply to the existing native protocol. The new pilot checks current placement, kernels and effective incremental cache cheaply. Heavy numerical checks remain in the existing x2-preflight command and should be repeated when the environment changes or numerical evidence requires it.

## Controlled protocol proposed for approval

`dso1-x2-controlled-v1` evaluates the pinned zero-shot Ornith foundation with the QuickEval v2 prompt. Phase 1 uses the native thinking template and samples up to **1,536** tokens, keeping the original temperature 0.6, top-p 0.95, top-k 20 and per-case seed 0. The cap allows materially more reasoning than the earlier ~877-token planning observation while sharply reducing exposure to 4,096-token replies. This is one candidate allocation, not an empirically optimized setting.

The tokenizer must render the pinned native opening and empty-thinking form, and encode the opening and closing markers as distinct single tokens. The reasoning phase stops at the verified closing token or ends at the reasoning cap. A turn stop before the closer produces an invalid case. At a reasoning cap with no closer, append the verified native closing suffix. Phase 2 starts from the same prompt and reasoning prefix and reserves **384** sampled tokens for the final object and end-of-turn marker. It re-prefills this prefix with the existing HF backend and cache. No model decision or finding is injected. The stored per-case counts include generated boundary tokens in their phases and track inserted tokens separately. Raw reasoning is not scored or added to artifacts.

The answer must be a complete JSON object, pass the existing decision, CWE, localization and evidence checks, and stop on the native end-of-turn token. Preamble, truncated JSON, an unexpected turn token or a second thinking block are invalid. A forced reasoning closure can lead to a valid answer, and is still recorded and counted in the forced-rate gate. A software-interrupted partial answer is discarded and that case is generated again with its deterministic seed. Native thinking and its older parser remain available under the original protocol.

## Pilot and gates

Run **24 or 32** training-probe cases, three or four complete vulnerable/corrected pairs per language. Use the same pair count in Python, JavaScript, TypeScript and Go. Sort pairs by combined code and context length, partition each language into length strata, and choose one pair per stratum by a stable hash of the experiment, language and pair ID. No prior outcome enters selection. If there are fewer than three pairs in any language, stop before GPU work. The workflow consumes existing authorized probe JSONL exports. It opens no final-test or reserved-holdout files.

| Gate | Proposed operational acceptance under `operational-v1` |
| --- | --- |
| Technical | Accessible CUDA, both optimized extensions import, ≥22 GiB free before BF16 load, matching pinned revision and BF16 dtype, GPU-only parameters, all four optimized kernels resolved, observed incremental cache, valid native template |
| Pilot completion | Every case checkpointed and validated within a default cumulative 45-minute worker limit and the supplied spend limit |
| Output reliability | ≤5% invalid and ≤5% final-answer budget exhaustion (for 24 or 32 cases, at most one each) |
| Reasoning budget | ≤25% reasoning-cap exhaustion and ≤25% forced closures during the pilot. A natural close on the last allowed token is counted as natural |
| Response quality | At least one true positive and one true negative on the pilot to screen for degenerate output. Recall, false-positive rate and Wilson intervals are exploratory; the small pilot is only an operational screen |
| Time and cost | Positive measured throughput and latency. Full evaluation requires an explicit owner decision and the remaining estimate must fit both the wall-time and spend limits |

The pilot report includes throughput including second-prefill time, mean, median, nearest-rank P90 and maximum latency, the token totals for each phase, natural and forced exits, unclosed blocks, final-budget exhaustion, valid output, recall and false-positive rate. It estimates the bounded variant from observed mean latency and all three variants conservatively from 115% of the larger of mean and P90, plus control allowances of 384 tokens at 20 tok/s and model-load overhead. It is labelled non-reportable. A passing pilot does not establish quality on unseen datasets.

The full run uses 200 train probes and 116 validation probes per variant, starts bounded B first and generates the minimum two matched controls only if both B splits satisfy the operational gates. It stops B before the next case once invalids reach 16 or forced closures reach 80 across the planned 316 cases, since the 5% and 25% caps are then unreachable. Checkpoint rows, including the case that crossed the limit, remain. No scientific comparison is produced from a stopped run. The forecast is checked again before each new worker against the budget left after actual prior runtime. Progress prints experiment-wide counts, invalid rate, token-budget exhaustion, elapsed worker time and estimated remaining cost. The separate comparison reuses the established paired reporting and labels the intervention. It does not authorize G2 or substitute for the original X2′ evidence.

The cumulative ledger covers all GPU workers across repeats, including load, preflight, pilot, controls, discarded partial generations and resumed work. A hard wall-time watchdog bounds each worker to its remaining allowance. If a supervisor dies, the child retains the directory lock until exit, and the next invocation conservatively books the interrupted interval up to its reserved limit. The cost estimate uses the supplied hourly rate. AWS billing is separate. The deadline does not stop or terminate the EC2 instance.

## Failure modes and recovery

| Failure | Detection and response | Preserved work and recovery |
| --- | --- | --- |
| Missing packages, kernels or CUDA | Check imports, resolved kernel callables and CUDA before the first case | Stop before generation. Restore the documented GPU environment without unnecessary package changes. |
| Wrong revision, dtype, device or offloading | Compare verified identity, named CUDA placement and dtype after load | Refuse generation. Resolve the correct HF cache snapshot and free the GPU. |
| VRAM exhaustion or stale competing job | Free-memory check, short prefill and cache exercise. A load or generation OOM exits the worker | Prior fsynced rows remain. Free competing allocations, then resume on the same recorded environment. |
| Cache misconfiguration | Three-token warm-up checks one-token forwards with real cache state. Optional existing v2 cache equivalence suite diagnoses drift | Refuse the new session. Check installed kernels and cache before resuming; rerun v2 if the environment changed. |
| Missing or incompatible native template | Test actual on/off renders and token encoding before generation | Stop before scored work. Verify the pinned tokenizer snapshot. |
| Long reasoning, abandoned reasoning or empty answer | Separate budgets and native stop/marker checks | Persist forced or invalid case and keep its diagnostic cause. Review pilot counts before approving more work. |
| Malformed JSON, unsupported content or wrong stop | Strict final parse and native end-of-turn check | Persist invalid, do not synthesize a replacement. Review visible output and phase accounting in the pilot. |
| Invalid or forced responses accumulate | Pilot gates; full B futility from final planned denominator | Preserve completed rows. An unreachable gate is an operational stop, not a negative scientific result. Changing the protocol requires a new intervention. |
| Ctrl+C, SIGTERM, watchdog or runtime error | Existing graceful or token-boundary signal handling, backed by a process watchdog | Last incomplete case is retried using its per-case seed. Use the same command, checkout and environment. |
| Torn, corrupt or duplicated checkpoint row | Checkpoint checksums, case ordering and compatibility manifest | Repair an interrupted tail on resume only. Other corruption refuses the checkpoint. Preserve it for diagnosis. |
| Sampling drifts or variants mismatch | Per-case seeds; artifact, package, case, prompt, parser, model, kernel and code provenance checks | Resume the original compatible environment. Do not mix artifacts or force code-change resume for this workflow. |
| Time or estimate exceeds budget | Pilot and cumulative worker allowance; full budget estimate checked before a new worker | No additional generation starts when the gate is over budget. Review cost, then explicitly raise the allowance if desired. |
| Protected, missing or insufficient probe export | Reject protected paths before read, require zero-shot probes and balanced eligible pairs | Resolve the existing train/validation probe exports. No protected files or training datasets are needed. |

## Artifact reuse and later research

Original A/C retain value for original X2′ at their recorded code and runtime. They cannot be combined directly with the new controlled candidate: the current comparison intentionally requires identical clean code and environment, and managed artifacts carry a separate protocol and fingerprint. The minimum matched rerun for the controlled comparison is A and C on both splits, after B succeeds. The existing controls and B checkpoint stay in `runs/eval/dso1/x2/`; the new ledger, cases, checkpoints and reports live under `runs/eval/dso1/dso1-x2-controlled-v1/`.

| Later stage | Reuse before executing an owner-approved experiment |
| --- | --- |
| X-S | Same E2 data/config hashes and tokenizer, seed-specific run identity, short reproducibility and resume smoke |
| X-L | Whole-advisory subset integrity, unchanged validation fingerprint, fixed tokenization and a measured step-time/memory budget at planned context and batch |
| G0 | Verify evidence-field removal and target schema with a tokenizer and output smoke; use the established authorizations |
| G1 | Validate the region schema, source-line bounds and visible-only annotations; check target length and known context memory before long training |
| G2 | Retain the existing scientific gate and explicit training approval; only then validate visible-grounded rationale format, length and phase health with a bounded smoke |

For later training, first verify serialized dataset and split hashes, label contract, tokenized sequence lengths, observed peak VRAM, checkpoint identity and successful restart of a short approved smoke. Compare ETA against the whole experiment budget before committing a multi-hour run. The pilot and comparison here launch no training. E2 step 200 remains the reference, with X1 human review still deferred.

See [GPU Runbook § 20](GPU_RUNBOOK.md#20-controlled-reasoning-pilot-and-approval-gate) for the operator commands.
