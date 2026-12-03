# DSO2-P2 implementation review and execution boundary

This review covers the new P2 path, not a claim that private AWS context is available or that GPU execution has passed. P1 measurements and their limitations are in [DSO2_P1_RESULTS.md](DSO2_P1_RESULTS.md). The single next owner action is [GPU_RUNBOOK.md section 26](GPU_RUNBOOK.md#26-dso2-p2-original-e2-semantic-context-feasibility).

## Findings resolved before inference

Follow-up after the real AWS score-source failure: [historical writer reconstruction and complete preflight compatibility audit](DSO2_P2_COMPATIBILITY.md). The exact pre-source TO1 v1 layout is now tested using a literal historical-writer fixture. Independent CPU gates produce a consolidated, code-free diagnostic even when one fails. The actual AWS discrepancy must be classified from that report; the traceback alone does not distinguish absent from contradictory metadata.

| Severity | Finding and correction | Regression evidence |
|---|---|---|
| High | P1 prose used a different ranking formula from its frozen implementation. Retain the original formula as a disclosed discrepancy; report the actual executed `finding - no_finding` result. Do not select a more favorable statistic after results. | P1 source/report inspection; P2 test explicitly distinguishes both formulas. No historical artifacts rewritten. |
| High | A valid reduced E2 checkpoint is not the requested full-cohort E2 reference. P2 verifies original config, seed 1234, step 200, complete v6 identity, checkpoint checksums and original score/calibration provenance. | Realistic original-E2 fixtures exercise the actual governed loader and historical v1 file structures; mutated seed, step, adapter, optimizer, data, score and calibration fail. |
| High | Recomputing a self-consistent calibration alone could accept a retuned policy. Require the original maximum calibration FPR 0.15 and verify linkage to the historical calibrated E2 artifact used for timing. No P2 recalibration occurs. | A coherently recomputed 0.20 calibration is refused; helper and CLI source-linked v1 formats remain supported. |
| High | The existing upstream helper can initialize or lazy-fetch a repository. P2 uses an isolated Git metadata directory over existing objects, disables network protocols, lazy fetch, hooks, replacements and inherited configuration, and checks exact revision/license/source identity. | Real local Git fixtures; missing blobs, altered identities, external alternates and symlinks are refused without cache changes. |
| High | A provisional comment lexer could change JavaScript regex semantics. Production extraction must use the existing pinned language parsers inside the read-only container and verify emitted text against original source bytes. | Regex/string/comment, ambiguous binding, unsupported syntax and source reconstruction tests; actual container check in Linux CI. |
| High | The private process umask also made trusted parser directories unreadable to the unprivileged container. Explicitly set read/traverse permissions only on the trusted worker mount and parser packages; preserve the private parent, source and output permissions. | Reproduced under umask 077; real Linux container regression exercises that same production umask. No dependency, image or isolation-policy change. |
| High | Runtime reconstruction must not trust stored timing claims after the historical source changes. Revalidate timing evidence, source availability, exact token arrays and all provenance at resume. | Changed timing/source/token/calibration/plan fixtures fail; no silent receipt replacement. |
| High | A resumed worker must not receive a fresh two-hour allocation. One existing persistent budget ledger covers verification, loading, readiness smoke, all scores and restarts; supervisor and child watchdogs enforce it. | Interruption/torn-tail resume, unchanged completed observations, cumulative reservation and invalid-ledger tests. |
| Medium | `token_rows` would silently replace calibrated decisions with raw argmax. P2 applies the original bias explicitly, retains all cases, and separates ranking from three-way decisions and complete generated responses. | Calibrated decision, tie, missing-score bounds, both-control gates and discrete FPR tests. |
| Medium | Token count equality for raw snippets does not ensure equal full prompts. Freeze both added-payload and complete-prompt lengths; verify all decision boundaries, original input preservation and native control IDs. | Synthetic and real SHA-pinned Ornith tokenizer fixtures. No original-input truncation or padding. |

## Remaining limitations and counterarguments

* Context retrieval is a bounded same-file standalone-callee policy, not a complete semantic index. A failure to reach coverage means this policy/scope is infeasible; it does not establish that no authorized context could ever be recovered. The report names unsupported relationships and local availability gaps. Expansion to other files or acquisition requires a separately reviewed scope decision.
* Independent source text can still contain incidental correlations. No fix, advisory, CWE target, sibling or model outcome selects relevant context. Extra bodies are stripped of comment/docstring prose. Irrelevant controls use existing approved code prefixes and can retain ordinary comments; this representation difference and syntactically incomplete donor prefixes limit attribution to semantics alone. Matching language, length and separate repository/advisory groups does not prove perfect irrelevance.
* Source-to-callee name resolution is conservative and incomplete; dynamic dispatch, methods, aliases and external definitions can be unavailable. Correctly copied source does not prove exploitability, safety or that its definition executes on the evaluated path.
* The validation pool was used for original calibration and previous research. P2 preserves outcome-independent selection but is not independent confirmation. Added definitions can change historical abstention answerability without making the original label erroneous.
* The 24-negative sample permits no additional observed FP under the two-point gate, but cannot establish a two-point population noninferiority bound. Positive advancement needs both controls, paired recall intervals above zero and full score coverage; it is not model adoption.
* The timing estimate is a conservative proxy from validated historical E2 generation, adjusted for prompt size. It is not measured P2 throughput. Frozen tensor-size arithmetic excludes allocator/kernel/activation uncertainty. Actual L40S execution remains untested until separately approved.
* The P1 written alternative margin remains an unresolved protocol sensitivity analysis. Computing it from the private score archive would be CPU-only, but aggregate rates alone do not reconstruct it. The disclosed executed result remains inconclusive, and no new G1 tuning is justified by this task.

## Validation and handoff status

The new tests cover realistic original-E2 formats, governance, calibration, source access, tokenization, CPU statistics, persistent budgets and checkpoint replay. The full local macOS suite was run; ten failures also reproduce on unchanged baseline `b6600ba6005927a688e630af84c46f384ce25291` (existing process limits and GNU/Linux shell/tool assumptions). They were not hidden by weakening tests. Local Docker and pinned tokenizer assets can be absent, so those checks must run in the existing Linux CI jobs. Exact final CI counts and the checked commit are recorded on PR #27.

| Deliverable | Status |
|---|---|
| P1 final evidence, intervals and disposition | Implemented from the supplied aggregate, with source hash and protocol discrepancy disclosed. |
| P2 three-condition CPU freeze, scoring and paired report | Implemented; score-only, no generated strict-recall claim. |
| Authorized context feasibility and source isolation | Implemented; actual AWS coverage remains unmeasured. |
| Frozen protocol and conditional Garden v7 strategy | Documented; no labels or training targets created. |
| Regression tests and Linux checks | Tests implemented; verify the exact final commit's CI on PR #27. |
| One consolidated AWS command | GPU runbook section 26; owner runs CPU preflight next. |
| GPU pilot, new training, merge | Not executed; outside current authorization. |

The preflight is allowed to return **blocked**. That is a useful outcome when genuine authorized context, a valid control, model provenance or a defensible runtime estimate is missing. It must not be repaired by fabrication, silent exclusions, weaker checks or another unbounded experiment.

## Disposition after the real CPU preflight — 2026-12-03

The owner reports 21/22 verified gates and 14/64 joint relevant/control coverage
(5/24 findings, 5/24 negatives, 4/16 abstentions), with 49 missing independent
definitions and one parser failure. Source-schema compatibility is no longer the
blocker: 146 legacy rows omit source, with zero conflicts. The original P2 protocol
is suspended without GPU execution. Do not silently relax retrieval or coverage.
Garden v7's optional same-file fact availability audit is a separately versioned,
train-only CPU extension, not a resumption or successful result of P2.
