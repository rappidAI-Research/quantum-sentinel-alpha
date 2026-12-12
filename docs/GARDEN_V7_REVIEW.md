# Garden v7 independent engineering and scientific review

Scope: new work after `6ab87c7aebe142e780daab469f62db8b9680613f` in draft PR #27.
2026-12-03. No historical experiment is rerun, no GPU work or source acquisition is
performed, and no scientific adoption criterion is changed. Review was split across
independent history, literature, grounding, semantic governance, objective and quality
audits, followed by composition testing. Independent agent review is software/research
review, **not independent human semantic adjudication**.

## Severity-ranked findings and disposition

| Severity | Finding and source reference | Consequence / correction |
|---|---|---|
| High | An explanation can quote exact code while inventing its security meaning (`v7_semantics.validate_sidecar`, `v7_review.validate_ledger`) | Fresh mechanical grounding, separate evidence domains, pending semantic claims, required per-claim qualified review and explicit uncertainty. Default AST inventory cannot activate training. Automated semantic truth remains unverified. |
| High | Legacy weighted-token mean dilutes decision loss as evidence/region targets grow (`train.trainer.token_loss`, `train.data.encode_target`) | Explicit field-normalized objective in both new matched arms; exact masks and per-class audit. Historical objectives remain unchanged. Actual gradient contributions are not inferred from coefficients. |
| High | A valid sidecar plus an owner-looking JSON receipt alone did not establish completed CPU validation (new integration review) | Training requires a separately hash-bound successful CPU receipt, exact clean code/protocol/configs, original v6/manifest, sidecar/review/cohort identities and recomputed pinned-token masks before loading weights. Approval is separate. |
| High | Two semantic invocations could race on the same fresh output; completed runs could be resumed (new integration review) | Semantic single-writer lock and explicit completed-run refusal; checkpoint recovery retains the existing provenance checks. Historical output paths are never used by the new configs. |
| High | Validation decision IDs inferred only from classes present in a small reviewed training subset (`train.trainer.decision_token_ids`) | Semantic validation must use all three proven tokenizer decision IDs, even if a reviewed subset lacks a class. A missing class must not silently disappear from the unchanged validation denominator. |
| High | Candidate digests bound rendered text but omitted changes to assumptions, claim roles and references (`v7_semantics._candidate`) | Explicit v2 sidecars bind every structured claim and the renderer version. Changed semantics invalidate old human forms; no automatic attestation migration. |
| High | Rendering only claim text discarded its assumptions (`v7_semantics._candidate`) | Render each assumption list with its own claim, preserving conditional meaning. Qualification is not a fabricated program fact. |
| High | A valid 4,096-token training sequence could exceed the declared 1,024-token evaluation response cap (`train.semantic`, `v7.token_audit`) | Separate exact response/EOT and total-sequence checks, hash-bound limits and per-class/task affected counts; refuse readiness without truncation or exclusions. |
| High | New semantic adapters could reach generic evaluation with incompatible decoding, precision or calibration identities (`eval.v7_contract`) | Version-scoped contract enforcement, immutable adapter/endpoint/calibration binding and a matched CPU comparison. Legacy evaluation behavior stays unchanged. |
| High | Initial new comparison/calibration checks trusted incomplete score metadata and did not reject nonfinite probabilities (`eval.v7_contract`, `eval.v7_compare`) | Cross-bind actual adapter/base/runtime/source identities and reuse scientific row/summary validation. Explicit missing scores remain in coverage; they cannot produce a complete AUC or calibration. These were synthetic integration findings, not evidence that historical AWS scores were wrong. |
| High | Renaming a new semantic checkpoint adapter could evade the parent-directory checksum branch (`eval.backends.describe_adapter`) | Require actual verified checksum coverage or the final adapter's own checksum set; merely finding a parent checksum file is insufficient. |
| Medium | A future semantic configuration could change the decision share while retaining the same protocol (`train.config`) | Require the proposed .2 share before readiness/training; the shipped values and historical objectives are unchanged. |
| Medium | Exact/normalized conflicting code was reported after review selection and missed mandatory review (`v7.preflight`) | Compute quality first and include those known records plus same-split pair mates in the review package. A code match is a review flag, not proof of an incorrect label. |
| Medium | P2 token comparison strips blank lines, including inside multiline literals (`dso2_p2_context._tokens`) | New v7 context uses exact original-line bytes and rejects nonexact/comment-cleaned bindings as unresolved. Historical P2 behavior/artifacts are preserved and suspended, not silently migrated. |
| Medium | Optional full-file source cap exceeded worker cap; cache traversal had no whole-stage deadline | v7 caps blobs before allocation at 128 KB, uses a POSIX stage deadline and bounded cleanup, retains completed evidence and labels the remainder unavailable. No unbounded cache investigation. |
| Medium | Decorator spans and Unicode literal line separators could invalidate a whole fact batch | Correct byte/LF coordinate handling and decorator scope; malformed individual results remain unresolved without discarding valid neighbors. Parser/environment probes still fail strictly. Numbered review excerpts use the same LF domain. |
| Medium | A timed-out Docker preflight client could leave its probe container alive | v7 tracks and cleans the named probe on failure/interruption with a two-second cleanup limit; original P2 execution is unchanged. |
| Medium | Interrupting a fact/context subprocess could leave the daemon-side parser alive after its client exited | Bounded cleanup of the exact tracked container on interruption and stage exit, with signal propagation and timer restoration. Successful batches retain normal automatic removal. |
| Medium | Literal native control markers inside an otherwise valid target could terminate or corrupt generation | New normalized targets require exact tokenizer round-trip and reject embedded special token IDs. Historical targets are not rewritten; the CPU report surfaces any affected original examples. |
| Medium | File-only symlink checks do not reject symlinked parent directories | v7 preflight checks supplied files and configured workdir/committed directory ancestry before original source reads. Regression covers protected paths and parent/file symlinks. |
| Medium | Training diagnostics could ignore a derived G1 configuration and inspect the base data | Explicit dispatch for semantic/full G1; reduced G1 diagnostics refuse without their frozen-readiness workflow. Existing original-E2 diagnostics are unchanged. |
| Medium | Evaluation previously omitted semantic metadata from its execution fingerprint | Version-scoped training metadata digest and contract checks; E2/G1 historical fingerprints remain exact. Actual historical checkpoint writers were inspected: metadata, when present, was included before recursive checkpoint checksums were written. |
| Medium | Earlier literature record attributed PrimeVul's 68.26→3.09 F1 transfer to the wrong model and described unsuccessful DPO as part of successful VulnLLM-R | Dated correction: the transfer is StarCoder2; VulnLLM-R's successful recipe is SFT plus summary SFT. No historical result is rewritten. |
| Scientific | E3 changed more than patch exposure; X0 later bound did not meet its gate; supplied “calibrated E2” counts also appear in an uncalibrated artifact | Evidence register separates artifact-verified, supplied, inferred and unresolved claims. Do not defend the earlier stronger interpretations. |

## Why earlier green CI missed AWS failures

Synthetic fixtures often resembled current writers rather than literal historical
artifacts; toy tokenizers did not reproduce the pinned model's boundaries; local
success did not exercise private export schemas, actual target lengths or cached
source availability. Small kernel probes measured numerical execution, not generation
quality or semantic supervision. Missing metadata, incompatible EOS assumptions and
insufficient context coverage are different failure classes and need different gates.

V7's tests therefore compose the real governance loader, versioned schema, fresh
grounding checks, review eligibility, pair closure, legacy render/parser, token groups
and immutable output publication. Small SHA-pinned tokenizer assets are tested in the
Linux model-CPU job; no model weights are required. Malformed/source-mismatched paths,
simultaneous independent failures and private-report recursion are negative tests.
The supported Linux job executes real offline sandbox tests. Actual AWS source and
all real v7 target lengths still require the one local preflight; CI is not that proof.

## Adversarial scientific self-review

| Main claim or design | Strongest alternative interpretation / unresolved test |
|---|---|
| Weak evidence text is a plausible bottleneck | Title-like evidence may still carry useful knowledge; replacing it could remove a useful prior. Only the matched intervention can distinguish this. |
| Grounded evidence is preferable supervision | A reviewer can produce plausible post-hoc explanations while the decision model remains unchanged. Decision-first teacher forcing makes this a serious risk. |
| Normalize decision contribution | The new objective changes task balance and optimization; any comparison only with historical E2 would be confounded. Both new arms need identical normalization. |
| Reviewed cohort improves reliability | Reviewable code may be shorter, easier, language-skewed or context-independent. Pair closure and a matched control do not eliminate external-validity bias. Report exclusions and coverage. |
| Available extra file facts could help later | Availability is not relevance; whole-file AST facts can be noise, and the original P2 low coverage is not repaired by renaming retrieval. Stage A adds no context. |
| Clean schema and exact hashes protect integrity | They establish consistency, not truth or authentic human qualifications. Qualified review remains a real-world requirement. |
| Better strict recall would show useful improvement | Reused development selection, calibration and cluster dependence can overstate gain; independent confirmation and ordinary-code alert burden are still missing. |
| Ornith is adequate for the first test | Existing hardware feasibility does not establish optimal security capability. A matched inexpensive foundation probe is a fallback after the current information gap is addressed. |

There is no causal conclusion that v6 evidence quality explains the plateau. G1's
oracle geometry is label-correlated, but the executed P1 contrast is inconclusive.
P2's retrieval policy failed its coverage gate; semantic context as a general method
was not tested on GPU. No proposed v7 coefficient or target structure has demonstrated
an accuracy gain. Negative and abstention explanations need the same scrutiny as
positive claims; “no finding” never certifies universal safety.

Exact/normalized code with different labels is now mandatory in the review package.
This is a potential conflict, not an automatic claim that a label is false: original
context can differ. The reviewer must reconcile the context/label relationship in
their justification or defer/dispute the case. Software requires supported labels,
sufficient input and all review checks, but cannot prove that reconciliation is
correct. Semantic claims already marked contradicted require a separate explicit
dispute-resolution statement before approval.

## Required deliverable accounting

“Implemented” below means code/documents and tests exist. It does not mean real data
have passed, annotations are approved or research improvement is established.

| # | Deliverable | Status and remaining evidence |
|---|---|---|
| 1 | Consolidated history/evidence audit | Completed as an evidence register; unavailable original artifacts and contradictory historical descriptions remain explicitly unresolved. |
| 2 | Primary literature/source-to-design | Completed with full-text/access/version limits and contrary findings; inaccessible methods and unverified licenses are marked, never treated as approval. |
| 3 | Versioned architecture/schema | Implemented; source/label/fact/claim/context/review/eligibility separated. |
| 4 | Candidate generation/evidence validation | Implemented for mechanical visible facts and local semantic drafts. Automated causal/security verification is intentionally not claimed. |
| 5 | Authorized context | Implemented bounded same-file feasibility extension; actual availability unknown, cross-file retrieval not authorized or implemented. |
| 6 | Qualified review workflow | Implemented private packages/forms/immutable ledgers. **Blocked operationally** until a qualified independent reviewer participates. |
| 7 | Deterministic private export | Implemented content-addressed atomic outputs and preservation tests. |
| 8 | Quality/leakage diagnostics | Implemented, including grouped train-only probes; real v7 aggregate results await AWS. Bounded near-duplicate analysis is not exhaustive. |
| 9 | Target-structure probes | Implemented as privileged annotation diagnostics; no causal shortcut claim follows. |
| 10 | Loss/token-objective audit | Implemented exact masks, coefficients and invariance tests. Real targets and parameter-gradient behavior await CPU / separately approved GPU checks. |
| 11 | Disabled trainer integration | Implemented matched configs, explicit versioning, readiness/activation and resume checks. No authorized cohort or training run exists. |
| 12 | Controlled experiment | Prospective protocol written; **partial pending owner freeze**, reviewed cohort, power justification and named patch/coding checks. |
| 13 | Coverage/workload/cost | Planning estimates and formulas provided; **partial pending actual reviewer and token/runtime measurements**. No invented exact semantic-cohort size. |
| 14 | Tests and Linux CI | Regression implementation complete; exact final commit/job outcomes are recorded in the PR handoff. Skips/platform limitations must be disclosed. |
| 15 | One CPU preflight | Implemented, independent gate reporting; actual AWS execution pending. |
| 16 | Handoff and next action | Provided in PR/runbook with one CPU command. Scientific readiness remains blocked. |

## Verification boundaries

Local development is macOS. Historical process `RLIMIT_AS`/GNU command tests have
known platform failures there; they are not weakened. Real Linux container and pinned
tokenizer jobs are the supported checks. Optional model/private-data tests may skip in
one job and run in the dedicated job. No mock result is described as GPU validation.
The final PR handoff records exact test counts, skipped categories and CI URLs because
these depend on the pushed final commit.

At this review's original date, the next owner action was the consolidated AWS **CPU**
preflight. It has since completed; see the dated update below. Inspect/share only
aggregate reports. Once engineering gates pass, recruit
qualified review for the bounded package and assess actual eligibility before deciding
whether to freeze a training experiment. Until then, Garden v7 is a working candidate
and audit system, not an approved dataset or a completed model improvement.

## Annotation procedure review, 2026-12-05

The owner supplied the real aggregate from `42f18eda`. A focused second review of
`v7_drafts`, `v7_review`, `v7_semantics` and the new `v7_annotation` helper found:

| Severity | Finding | Correction / remaining limit |
|---|---|---|
| High | Existing package samples train and validation; draft import could replace validation claims. | Pilot retains only original selected training IDs; direct draft replacements reject validation. Original validation artifacts stay unchanged. |
| High | Case bindings alone do not authenticate displayed source/metadata or selection. | Reconstruct the original package from currently governed records with frozen 48/1234/None policy and original mandatory/pair rules; compare contents and aggregate sample identity. |
| High | Existing role prompts expose historical labels before independent assessment. | Uniform single-case worksheets without label/advisory/sibling metadata; seal first-pass assessment before reconciliation. Original input names/comments and prior knowledge can still reveal clues; exposure is recorded. |
| Medium | Sufficient/conditional declarations could lack bound references. | Require valid nonempty references for those declarations; AST reference validity still cannot prove security meaning. No-fact cases remain explicit technical barriers. |
| Medium | An independent checker could have the author's ID; no-objection could retain concerns. | Refuse those contradictions, bind checks to exact candidate digests and distinguish human/local-AI observations. Independence remains a declared process property. |
| Medium | Reconciliation lacked attribution; time and actor kinds could be conflated. | Explicit author/time and separate author, reconciliation, adversarial and digest-bound human-review durations; unmeasured values remain null. |
| Scientific | Sorted 430-stratum initial selection is not a representative probability sample. | Preserve selection; report composition and pair yield, no naive corpus-yield extrapolation. Next tranche requires a prospective decision. |

An independent GPT-6 Astra High reviewer inspected the procedure/code, not private
AWS source. This is adversarial engineering review, not semantic annotation approval.
Regression coverage includes artifact-shaped round trips, genuinely altered source
or policy, governance revocation, protected/symlink paths, first-pass sealing, omitted
cases, malformed evidence, unqualified/absent review, stale checks and pair closure.
Actual source annotation correctness, qualified reviewer capacity and measured yield
remain unavailable. The [next local command](GARDEN_V7_ANNOTATION.md#start-locally-on-aws)
prepares existing authorized training cases; no new model experiment is started.
