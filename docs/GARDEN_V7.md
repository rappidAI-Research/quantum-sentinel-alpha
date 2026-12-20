# Sentinel Garden v7 — grounded semantic supervision

2026-12-03. CPU candidate preparation is implemented; training is **not ready or
authorized**. This is a separate sidecar version over v6, not a replacement dataset
or a claim that semantic supervision improves the model.

Read the [evidence reconstruction](GARDEN_V7_EVIDENCE.md),
[verified literature and source-to-design review](GARDEN_V7_LITERATURE.md),
[prospective experiment](GARDEN_V7_PROTOCOL.md) and
[independent technical review / delivery accounting](GARDEN_V7_REVIEW.md).

The [targeted quality follow-up](GARDEN_V7_HARDENING.md) documents reproduced fixes,
exact legacy compatibility and a new explicit training-only balanced annotation
preparation. It reuses this workflow and preserves the original 77-case pilot.

## Decision from the existing evidence

Keep original E2 full-cohort seed-1234 step-200 calibrated as the standalone reference.
G1 missed its original adoption gate. P1 did not establish a viable independent
region policy. P2's real CPU run verified 21/22 gates but produced jointly usable
context and controls for only 14/64 cases (5/24 finding, 5/24 negative, 4/16 abstain).
49 lacked an independent definition and one failed parsing. It never ran on GPU.
The original same-file-callee P2 protocol is suspended. This narrow retrieval failure
does not disprove semantic context, and its successful historical compatibility
checks do not establish training-data semantic correctness.

Title-like evidence, withheld definitions and G1 loss dilution justify investigation;
they do not prove the cause of the plateau. The first proposed v7 intervention is
**reviewed visible-code semantic evidence in the existing decision-first task**,
compared with a fresh matched control on exactly the same reviewed cohort and
normalized objective. Additional context is a separately identified extension.

## Versioned architecture

| Layer | Content and authority | Implementation |
|---|---|---|
| Original identity | v6 record/input/source/target hashes, approved revision, immutable label and historical evidence | Existing governance loader, `v7.load_base` |
| Mechanical facts | Bound AST nodes, literal source spans, calls, definitions, imports, syntactic guards | `_v7_fact_worker`, `v7_grounding` |
| Semantic claims | Program behavior, assumptions, security preconditions, protection, CWE rationale; each claim has refs/status | `garden_semantic.schema.json`, `v7_semantics` |
| Context sufficiency | Explicit unreviewed/unknown state; optional verified source extension kept separate | `v7_context` |
| Independent review | Per-claim checks, label support, negative scope, disputes and actual human attestation | `v7_review` |
| Training view | Original decision/CWE/span and patches; only approved evidence changes | `train.semantic` |
| Eligibility/activation | Pair-closed reviewed cohort plus separate owner protocol/GPU approval | Immutable ledger, cohort and activation bindings |

Schema version `garden-v7-semantic-v2` and training layer
`garden-v7-semantic-evidence-v1` deliberately differ from the earlier G1 region layer.
The original inference contract remains `quickeval-review-v2`. Source, label, syntax,
semantic assertions and review status are not collapsed into a confidence score.

The fact worker accepts only visible code, language and excerpt-local line origin.
It never receives the expected label, CWE, vulnerable sibling, advisory or fix.
Python AST and pinned Tree-sitter grammars run in the existing offline read-only
sandbox for Python, JavaScript, TypeScript and Go. A call node proves a call is
written; it does not prove execution, data flow, attacker control or vulnerability.
The current worker emits **no verified interprocedural or data-flow edges**. Unsupported
syntax, limits and missing runtime remain explicit unknowns. No host-source execution
or unisolated parser fallback is allowed.

Garden excerpts can be discontiguous or comment-cleaned, so visible fact coordinates
are explicitly relative to the exact model-visible excerpt (line 1 onward). Original
file coordinates are a separate domain. Mechanical facts are recomputed and compared
when a supplied sidecar is revalidated. Quoted bytes alone cannot authenticate a
fabricated AST fact. Both schema and semantic validators reject stale hashes,
protected/missing records, incorrect bounds, unsupported provenance and silent labels.

## Candidate production and review

The default candidate is a small **mechanical fact inventory**, visibly pending. It
cannot be approved as a semantic explanation. This deliberately prevents a list of
function names from becoming invented security reasoning. Meaningful semantic claims
can be drafted locally through `--claims` or a complete sidecar, but require evidence
and qualified independent review. There is no paid teacher call or external annotation
service. External AI drafting needs separate permission before private data is sent.

The CPU package includes `candidate-drafts.json`: unchanged entries use `keep`;
an author explicitly selects `replace` and fills the required semantic roles with
visible-code facts. Empty role prompts are not annotations. The local draft importer
derives exact source references and digests, preserves untouched records and writes
a new pending sidecar. It cannot create an approval. Rerunning preflight verifies
fresh mechanical grounding and produces review forms bound to those exact drafts.

Each claim records text, role, assumptions, fact/source references, evidence domain
and status. Finding approval requires program behavior, decision justification,
security precondition, missing/ineffective protection and CWE justification. Negative
approval requires a concrete protection and a limited scope statement; absence of a
warning is not proof of safety. Abstention requires a specific uncertainty connected
to the missing information. Original labels are not changed. Unsupported or disputed
claims remain ineligible rather than being rewritten into a valid-looking target.

The private review package contains numbered visible excerpts, original labels and
evidence, source identities, mechanical facts, candidate claims, contradictions and
blank review forms. It never includes model predictions. The reviewer supplies their
own identity, qualifications, independence, timestamp, checks and per-claim reasoning.
Software validates a recorded attestation, not a person's real-world qualifications.
Historical 147 review packages remain unresolved; this workflow does not complete them.

Start with 48 deterministic stratified draws; add approved same-split pair mates and
mandatory contradictory-code cases. Ordinary pair closure can raise this to 96 cases;
mandatory cases can exceed that. At an explicitly assumed 10–25 minutes per case,
48 cases take 8–20 reviewer-hours and 96 take 16–40. Difficult context-dependent cases
may take longer. These are workload assumptions, not measured annotation speeds.
Use the first tranche to estimate semantic eligibility, agreement and actual time
before committing to hundreds of records. A second independent reviewer should assess
all disputes and a blinded random audit of approvals; agreement is not proof of truth.

The local review CLI accepts one human-completed form and creates a **new** ledger
version linked to the previous digest. It does not overwrite the old ledger or create
attestations. Passing review is still not training approval. The consolidated preflight
can then consume `--sidecar` and `--reviews` for a new immutable audit. If new claims
change the sidecar, old review bindings become stale and require explicit re-review.
The v2 candidate digest binds the complete structured claims, including assumptions,
roles and references. Assumptions are explicitly rendered beside their own claim in
the proposed evidence target; conditional statements cannot silently become
unconditional supervision. Existing v1 sidecars and review files are preserved but
not silently migrated or accepted as v2 reviews.

## Context and future data composition

Stage A needs no additional source material. The optional feasibility audit selects
up to eight training records per language by a fixed label-blind hash (32 total).
Before opening Git objects it verifies current source approval, exact original
repository/revision/path, provenance, source identity and license bytes. It uses only
already cached same-file objects, never fetches a missing object, and checks exact
original-line bytes. A normalized excerpt that cannot be reconstructed exactly is
`unresolved_requires_review`, not silently repaired.

The extension uses separate `original_file` coordinates, the 128 KB source bound,
offline Git with dangerous configuration disabled, isolated parsers and a bounded
wall-clock stage. It records facts outside the original visible range and unavailable
dependencies. This is **availability evidence**, not a relevance or completeness claim.
It does not insert context into Stage A, label a callee safe, recover another file,
or infer a flow across functions. Missing approved context is a blocker for that
extension, not a reason to block useful visible-code candidate preparation.

Future composition should distinguish (A) verified original vulnerable/fixed pairs,
(B) ordinary defensive negatives with qualified label/context review, and (C) semantic
variations with independently verified behavior. Only A is currently authorized and
implemented. B needs permission and sampling beyond patch-derived negatives. C needs
bounded isolated validation and independent held-out transformation families; do not
claim robustness from the same transformations used for training. No new corpus,
synthetic label, fix-based inference hint or protected data is introduced here.

## Quality, objective and coverage reports

`v7_quality` reports label/source/language/repository concentration, exact and normalized
duplicates, contradictory code, bounded near-duplicate candidates, train/validation
group overlap, evidence heuristics, pair length/edit asymmetries and available context.
Code/token/target-shape probes fit only on training, with repository/advisory grouping
and group-disjoint validation where possible. Tiny groups and constant targets are
explicitly not estimable. Target-shape probes are privileged annotation diagnostics,
not inference metrics. A lexical baseline measures predictability, not label validity.
Near-duplicate search is bounded and labels incomplete coverage honestly.

The original dataset remains 2,170 records, 2,758 training tasks and 204 validation
tasks when the supplied identity is verified. **Actual semantic-eligible counts are
unknown until local review**. Initially there are zero approved records. The preview
lists all exclusions and all pair-closure exclusions without changing v6. Both arms
retain the same associated patches; validation remains exactly 204 tasks. Optimizer
steps are reported as `2 * ceil(selected_training_tasks / 16)`; the full v6 upper
example would be 346, not an asserted v7 schedule.

The objective audit maps the real pinned tokenizer's exact boundaries and offsets
to decision/CWE/localization/evidence/format/patch groups. It quantifies legacy E2's
decision coefficient `10/(N_supervised - 1 + 10)` and proposed field coefficients by
class. More evidence tokens must not silently dilute the decision coefficient.
Targets are also checked separately against the declared 1,024-token response budget
(including the final EOT) and 4,096-token total training limit. Reports give maxima
and affected counts by task and class. Overlength or embedded native control tokens
block readiness; they never trigger truncation or silent exclusion. These coefficients
are not measured parameter-gradient contributions. The new objective
and its matched-control requirements are detailed in the prospective protocol.

Prospective power is weak when many examples change in both directions. The new
CPU helper computes exact positive-direction rejection power for a two-sided
McNemar test at .05 under an **assumed** true recall gain .10:

| Hypothetical fraction of discordant positive cases | 113 development positives | 70 validation positives |
|---|---:|---:|
| .10 | 97.45% | 71.28% |
| .20 | 60.36% | 37.36% |
| .40 | 34.05% | 19.78% |

These are mathematical scenarios, not probabilities that v7 will succeed. They assume
independent cases, ignore repository clustering and do not estimate the joint
recall/FPR/strict-recall gate or its bootstrap test. Real clustering can reduce power.
The audit reports discrete threshold counts from the actual authorized denominators.
Failure to distinguish a meaningful effect from noise is inconclusive, not success.

Before any expensive run, a separately authorized bounded gradient diagnostic should
use the same frozen minibatch in both arms, record each unweighted field loss, the
norm of its adapter-parameter gradient and pairwise gradient cosine, then discard the
gradients without an optimizer update. Use no more than one batch per present label
and one patch batch, at most ten minutes within the total smoke budget. This is a
prospective design, not an implemented or executed GPU diagnostic. It can expose
objective conflict; it cannot establish that a different coefficient would improve
security decisions.

## Evaluation integration

New semantic adapters carry a versioned evaluation contract: exact arm/configuration,
protocol, predeclared two-epoch endpoint, original validation identity, decision-token
IDs and CPU/activation receipts. Checkpoint and final-adapter checksums cover this
metadata. The ordinary E2 prompt/parser remains unchanged. Semantic runtime checks
require non-thinking greedy BF16, no quantization and exactly 1,024 new tokens; they
refuse input overflow and unbound calibration. Historical E2/G1 paths retain their
own formats and settings.

Calibration remains validation-only at maximum observed FPR .15 and binds its own
adapter, prompt, complete validation cases and decision IDs. It is not transferable
between the control and candidate. Generated outputs preserve stop provenance and
the complete bounded answer for later reparsing. Budget exhaustion remains visible;
incomplete or malformed answers are invalid and retain their denominators. A complete
valid answer at the cap is not silently relabeled as invalid merely for missing EOS.

The CPU module `sentinel.eval.v7_compare` compares the two predeclared endpoints on
the original governed development or validation cases. It reconstructs predictions
and metrics, reports paired and repository-cluster uncertainty, and accepts separately
verified decision-score files for AUC/ordering. Missing scores cannot be replaced by
generated-response metrics. It does not declare adoption automatically: evidence
correctness, approved patch/general-coding checks and owner scientific review remain
separate requirements. This code has synthetic integration coverage, not results from
trained v7 adapters; none exist yet.

Once separately authorized experiments have produced verified artifacts, the CPU
comparison command is:

```bash
.venv/bin/python -B -m sentinel.eval.v7_compare --control private/control-dev.json --candidate private/candidate-dev.json --split development --control-scores private/control-dev-scores.json --candidate-scores private/candidate-dev-scores.json --output private/v7-dev-comparison.json
```

Use `--split validation` with its own original-validation artifacts. Omitting both
score options reports AUC as missing; supplying only one arm is refused. Output must
be a new private filename. These are future comparison inputs, not files claimed to
exist, and this command never runs inference.

## Operation and recovery

The single CPU command is in the GPU runbook's Garden v7 section. It verifies clean
code identity, original data governance, isolated syntax extraction, sidecar/review
integrity, quality/probe diagnostics, the cached pinned tokenizer, joint boundaries,
all original target parsers/masks, matched views and proposed protocol identity.
Independent gates continue after another gate fails. No CUDA/model weights are loaded.

Outputs are private, content-addressed, atomic and never replace existing files under
`runs/garden/v7-semantic-v1/preflights/<digest>/`. Only `shareable.json` is suitable for
sharing; it contains aggregate counts, stable error codes and public code/data hashes.
`candidates.json`, `candidate-drafts.json`, `review-package.json`, `quality-private.json`, token diagnostics and
other private files stay on AWS. A nonzero exit code while independent review or
authorization is pending is expected. It does not erase successfully produced reports.
Rerun the same command after repairing an identified dependency; it creates/reuses an
immutable result and never silently replaces a readiness receipt.

The owner has now supplied the real AWS preflight at `42f18eda`: 1,953/2,170 records
have facts, all 2,962 original tasks pass token checks, and zero semantic training
records are independently approved. See [the dated evidence update](GARDEN_V7_EVIDENCE.md#14-real-aws-stage-a-preflight-and-annotation-handoff-2026-12-05).
Subsequently, the owner authorized and supplied the selected 77 training cases for
ChatGPT analysis: [actual annotation results](GARDEN_V7_ANNOTATION_RESULTS.md).
The complete AWS exports remain unavailable here. The
[training-only annotation procedure](GARDEN_V7_ANNOTATION.md) operates locally on the
existing package; pending drafts are not established semantic correctness. Linux synthetic
integration tests and small pinned tokenizer tests cannot alone establish AWS compatibility.
There is no GPU command in this handoff. Qualified review, owner freeze, activation
identity, a separately authorized GPU smoke test and a feasible cumulative budget are
still required. The source-pinned fact parser is not a vulnerability verifier.

## Fallbacks and practical usefulness

If reviewed evidence does not improve the matched control, prefer a cheap blinded
hidden-state/linear-probe diagnostic or a separately approved context-feasibility
study over repeated coefficient searches. A classification head separates detection
from JSON formatting but cannot supply missing code context. Auxiliary program-fact
prediction can avoid teacher-forcing the answer in its prefix; it needs trustworthy
facts and a separate matched objective. A line head or candidate ranker should only
follow evidence that localization is the limiting mechanism. Do not rebrand F1 pair
ranking as a new independent intervention. Foundation replacement remains a licensed,
matched zero-shot/probe fallback, not an assumption that Ornith is responsible.

Release goals remain unchanged. Deployment precision depends on prevalence:
`precision = prevalence*recall / (prevalence*recall + (1-prevalence)*FPR)`.
For a hypothetical 1% prevalence, 80% recall and 10% FPR yield only 7.48% precision,
about 990 false alerts and 80 true alerts per 10,000 examples. Achieving 90% precision
at that prevalence/recall requires FPR about .0898%. These are arithmetic scenarios,
not measured production rates. Independent ordinary-code evaluation is indispensable.
