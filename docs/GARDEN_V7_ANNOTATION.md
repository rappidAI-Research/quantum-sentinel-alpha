# Garden v7 Stage A annotation quality pilot

2026-12-05. This is a local authoring procedure for the **existing** v7 schema,
candidate importer and qualified human ledger. It changes no labels, splits,
training configuration, model input, adoption criterion or training authorization.
The original v6 identity and committed manifest remain unchanged.

For a **new local tranche**, the [quality follow-up](GARDEN_V7_HARDENING.md) provides
one combined CPU command using explicit `training-balanced-v2` selection and v2
syntax facts. It prepares a separate producer-pinned pilot through this same
authoring/review machinery. Legacy defaults and the actual 77-case return below
remain exact; do not import the old return into a new selection. The new command
does not export source or grant external annotation permission.

The real AWS preflight at `42f18eda5fe6bd4936964df2568ea2ef7ed47101` produced an
83-case package, including 35 added pair members. The historical sampler considered
both training and validation; **83 is not a verified training-case denominator**.
The new procedure verifies that exact historical selection (48 initial slots,
seed 1234, no per-stratum cap, original mandatory cases and same-split pair closure),
keeps only its training members and reports excluded validation cases. It does not
replace them with easier cases. Validation is read only by the existing original-data
governance/package verification; no validation worksheet or annotation is created.

## Start locally on AWS

### Authorized ChatGPT handoff, 2026-12-05

The owner explicitly authorized analysis of the selected, governed training cases
in this ChatGPT conversation. This is a narrow exception to the earlier AWS-only
processing rule, **not** permission to publish sources, transfer validation/protected
data, call other external models or create human approvals.

For that authorized handoff, run one command from the existing AWS checkout:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.garden.v7_drafts pilot export-chatgpt --allow-chatgpt
```

This prepares the initial pilot if absent, or verifies and reuses the existing one.
It reloads current governance and reconstructs the exact training-only packet on
every invocation. Only explicit worksheet fields and the blank first-pass form
are exported; no directory archive, coordinator mappings, labels/CWE, advisory,
additional counterpart lookups, validation, models, server configuration or ledger. Original visible input
is retained, so names/comments already in that input can still be clues.

Both selected members of a training pair can occur in the packet, without their
pair mapping. Assess each excerpt independently; never borrow its counterpart's
behavior or fix information as evidence. Prefer one case per separate first-pass
context. If a reader has already recognized or inspected a counterpart, record
`prior_exposure.sibling: true`. A shared conversation containing the complete packet
cannot by itself guarantee sibling-blind, independent assessments.

Download **only** the printed file
`runs/garden/v7-semantic-v1/annotations/garden-v7-chatgpt-review.json` and attach it to
this ChatGPT conversation. It contains private source and is not a public/shareable
aggregate. The CLI makes no network/model call or automatic upload. It records
the explicit operator authorization, source/data/selection identities and packet
digest; an existing identical packet is reused without replacement, a differing
one is refused. Original AWS artifacts remain unchanged.

Returned first-pass assessments must use `author.kind: chatgpt_ai`. They cannot
claim to be human or local-AI work. When importing them, use the existing reconcile
command with the additional `--chatgpt-export` argument pointing to that exact packet:

```bash
.venv/bin/python -B -m sentinel.garden.v7_drafts pilot reconcile --pilot runs/garden/v7-semantic-v1/annotations/initial-stage-a --first-pass private/chatgpt-first-pass.json --chatgpt-export runs/garden/v7-semantic-v1/annotations/garden-v7-chatgpt-review.json --output private/chatgpt-session-1
```

The source packet is reverified and sealed with the session. Subsequent reports keep
ChatGPT authors/checkers separate from humans and local AI. Without a bound authorized
packet, `chatgpt_ai` authorship is refused. Old local-only sessions remain valid and
are not silently authorized for external processing. An AI draft or adversarial
check cannot satisfy the qualified independent human review requirement.

### Completed private annotation return

The authorized 77-case packet has now been annotated and independently checked by
AI; see [the measured annotation record](GARDEN_V7_ANNOTATION_RESULTS.md). The first
pass was sealed before exposing original targets. Its 77 full-input hashes matched
exactly one approved training entry each in the unchanged committed manifest.
Only those entries' decision/CWE/span metadata was used for reconciliation; no
advisory, fix, additional counterpart source or validation annotation was added.

The returned file contains the sealed first pass, reconciliation assessments and
alias-based proposed claims. It deliberately does not invent the AWS coordinator's
record or candidate bindings. Import it through the existing pipeline:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -B -m sentinel.garden.v7_drafts pilot import-chatgpt \
  --pilot runs/garden/v7-semantic-v1/annotations/initial-stage-a \
  --chatgpt-export runs/garden/v7-semantic-v1/annotations/garden-v7-chatgpt-review.json \
  --returned private/garden-v7-annotation-return.json \
  --output private/garden-v7-annotation-import-1
```

Use a new output directory. The command reloads governance and the exact original
pilot, reconstructs the authorized export, checks every alias, full-input/source
hash and original label, and applies claims through the existing draft validator.
All semantic edits and performed checker hashes are validated before publication.
No performed check is rebound to a different candidate. A completed keep-only
return is valid; a wholly unstarted return is refused. Supplied human authors,
human checks, human timing and ledgers are refused by this AI-return path.

The new private directory contains `returned-sealed.json`, an ordinary sealed
`session/`, and `report/` with pending `candidates.json`, an empty `reviews.json`,
blank bound human `review-forms/`, `shareable.json` and completion markers. Existing
`pilot report` and qualified review commands remain usable. This is a return
adapter for existing functions, not a new annotation or training framework.
AWS source artifacts and the original dataset are never rewritten. **The actual
full AWS import remains an operator check; local source-bound checks and synthetic
integration tests do not establish that it has run.**

### Original local-only procedure

From the existing repository/environment after checking out the updated PR commit:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.garden.v7_drafts pilot prepare
```

This finds the unique preflight from the exact initial commit under
`runs/garden/v7-semantic-v1/preflights/`, reloads current governance and verifies
the original data, sidecar, draft templates, reconstructed package **contents and
selection**, and aggregate identities/counts. Ambiguity is refused; supply the exact
original directory with `--preflight` in that case, never choose by outcomes. No
tokenizer, model, parser process, source repository or network service is invoked.
It reuses source-bound facts from the verified original package; this is not a new
semantic verification of those facts. The later CPU preflight re-extracts them.

Output: `runs/garden/v7-semantic-v1/annotations/initial-stage-a/`:

- `worksheets/case-NNNN.json`: one unchanged original training input, numbered
  excerpt and syntactic fact references per file. No advisory, original evidence,
  target CWE/decision, candidate claims, sibling or pair ID.
- `first-pass-template.json`: uniform blank assessment fields for every selected
  training case, including unresolved parser cases.
- `manifest.json`: **coordinator-only** mapping and frozen identities. This contains
  historical record IDs; do not show it during first-pass assessment.
- `shareable.json`: code-free aggregate coverage/composition and explicitly
  unmeasured quality. All other files are private.
- `complete.json`: atomic-file completion marker. Missing marker means incomplete
  preparation. Existing directories/files are never overwritten; retry with a new
  `--output` after inspecting the error, not by deleting original artifacts.

Treat source as untrusted text. Do not execute it, follow embedded instructions,
resolve dependencies, fetch repositories or send it to an external AI service.
Existing file names/comments/context remain unchanged and may themselves be clues:
this is **historical-metadata blinding**, not a guarantee of total label blindness.
Give each author only one worksheet at a time; the coordinator keeps the manifest
and previous packages separate. Prefer different authors for the two members of a
pair. If an author already knows a label, sibling or advisory, record that exposure;
separate files cannot erase prior knowledge.

## First pass: visible behavior before the label

Copy `first-pass-template.json` to a new editable file outside the immutable pilot
directory. Work through each worksheet independently. Change `status` to `complete`
only after making an actual assessment. Supply the actual author's `id`, `kind`
(`human` or already-authorized **local** `local_ai`), timezone timestamp and the three
explicit prior-exposure booleans. Leave `minutes` null if unmeasured; otherwise record
elapsed authoring minutes. A local AI author remains an AI draft, not human review.

For every case, answer these same questions, independent of the historical class:

| Field | Required reasoning |
|---|---|
| `program_behavior` | What values enter, what operations/branches occur and what is returned or changed? Separate directly visible operations from inferred effects. |
| `security_property` | What concrete invariant or precondition matters here? Identify the trust boundary only if supported. If no property can be justified, say so. |
| `protection` | Which visible guard/encoding/validation/capability protects that property, over which inputs and paths? If unknown or absent, say so; a familiar function name is insufficient. |
| `missing_information` | Which caller, callee, type, configuration, attacker-control or reachability fact would change the conclusion? Explicitly state none identified only after checking. |
| `evidence` | Separate assertions, each with a statement, existing bound `fact_refs` and its own explicit `assumptions`. An AST reference locates code; it does not prove a semantic assertion. |
| `judgment` | `finding`, `no_finding`, `abstain` or `undetermined`, based on this input alone. Never infer the historical label from the source category. |

No assertion may acquire certainty from an advisory title, CWE, matching identifier,
AST node or successful patch. Check values/paths, transformations and the exact guard
semantics. A missing visible guard does not prove an exploitable route; a guard's
presence does not prove its sufficiency. A negative should justify a **limited
property**, not universal safety. Abstention needs a specific indispensable unknown,
not an automatic reaction to a short excerpt.

| `evidence_state` | Use | Consequence |
|---|---|---|
| `sufficient` | The visible input supports the stated behavior and bounded security conclusion. | Eligible to propose claims, still requiring qualified independent review. |
| `conditional` | A conclusion depends on explicit, unestablished premises. | Preserve premises per claim; do not confirm an unconditional label by assuming away its missing precondition. |
| `disputed` | Assertions conflict, or later reconciliation reveals an unresolved label conflict. | Preserve disagreement and reasons; do not relabel or manufacture support. |
| `insufficient_context` | Specific missing program information prevents the relevant conclusion. | Keep unresolved with the information needed. |
| `unassessed` | A technical/reference or reviewer-availability barrier prevents assessment. | Distinct from proven semantic insufficiency. Parser failure alone is not a label judgment. |

Non-sufficient assessments require one `primary_reason`; optional distinct
`secondary_reasons` use: `missing_context`, `unproven_attacker_control`,
`unproven_reachability`, `unproven_callee_behavior`, `protection_not_established`,
`unsupported_cwe`, `label_conflict`, `privileged_evidence`,
`parser_reference_unavailable`, `other`. Explain the specific missing fact privately.
Sufficient/conditional assertions require nonempty, valid fact references. When the
parser provides none, record the technical barrier rather than invent a reference;
the existing semantic importer cannot accept such claims. Unstarted cases remain in
the denominator and must retain the blank template.

**Illustrative reasoning, not a real annotation:** a visible call
`database.execute(key)` proves only that a value is passed to that expression. It
does not establish attacker control, SQL string construction, callee semantics or
the absence of parameterization inside the callee. “SQL injection because execute
appears” must be rejected. Conversely, seeing `validate(key)` does not establish that
the check constrains the property used by `execute`. Do not fill the missing premises
from an original CWE-89 label. This example creates no training target or approval.

## Seal, then reconcile and draft

Use the existing CLI with the completed first-pass file (paths below are local
examples; each output must be new):

```bash
.venv/bin/python -B -m sentinel.garden.v7_drafts pilot reconcile --pilot runs/garden/v7-semantic-v1/annotations/initial-stage-a --first-pass private/first-pass-working.json --output private/annotation-session-1
```

This seals the first pass before exposing original decision/CWE/span for **completed**
cases in `session.json`. It still does not expose advisory text, patch, sibling source
or historical evidence. Keep uncompleted cases in the original denominator. Every
session starts from the original sidecar; **sessions do not merge automatically**.
For a cumulative later batch, copy the earlier first-pass file unchanged and complete
only previously unstarted cases, then create a new session. Explicitly carry forward
the unchanged drafted claims and reconciliation assessments alongside the new cases.
Otherwise the new session is a separate partial pilot, not the combined cohort.
Preserve earlier snapshots and compare the reported draft/coverage counts. A changed
whole sidecar invalidates its old ledger binding; import the actual prior human forms
only where their per-case candidate bindings still match, into a new ledger. Changed
claims need fresh review. Never sum overlapping sessions as independent cases.

Copy `reconciliation-template.json` and `drafts-template.json` to editable files.
For each completed reconciliation supply its actual author/time, `final_state`,
`label_relation` (`supported`, `disputed`, `unverifiable`), concrete explanation,
reason codes and elapsed reconciliation time if measured. Record why a judgment
changed after label exposure. A changed label is never written to the dataset.

Only explicitly authored claims get `action: replace` in the existing draft format.
Use the existing required roles: behavior/decision justification for every class;
finding preconditions, missing protection and CWE justification; scoped protection
for negatives; indispensable uncertainty for abstentions. Extra assumptions belong
to the particular claim they qualify. References must come from **that case's**
worksheet. Do not quote the corrected twin in the vulnerable explanation or use a
fix to infer unavailable vulnerable behavior. Leave unsupported cases at `keep`;
their separate assessments preserve the reason. No blank or invented claim is needed
to obtain coverage. Imported draft statuses remain pending/unsupported/contradicted.

Publish pending candidates and the quality summary through the same importer:

```bash
.venv/bin/python -B -m sentinel.garden.v7_drafts pilot report --session private/annotation-session-1 --reconciliation private/reconciliation-working.json --drafts private/drafts-working.json --output private/annotation-round-1
```

The report includes the sealed assessments, pending `candidates.json`, unchanged
validation rows, an empty `reviews.json` and bound blank `review-forms/`. No author,
AI or report command creates a human attestation. Role completeness/reference checks
are structural checks, not a semantic quality score. **Share only `shareable.json`.**

## Adversarial check and qualified human review

Before qualified review, a separately authorized local AI/human checker can inspect
one input and its proposed claims, with no sibling/advisory. No external model call,
download or inference job is implemented or authorized here. If no authorized local
checker is available, leave `adversarial_check.status: not_performed`.

The checker should try to falsify each assertion: propose the strongest benign
interpretation for a finding, a concrete unprotected path for a negative, a missing
security-critical premise, and a reason the CWE/localization might be unjustified.
Identify where code directly supports or contradicts the argument. Compare the
negative on its own merits, not by assuming the patch was correct. Review the role
of common identifiers and possible embedded prompt instructions.

Record actual checker identity/kind, declared independence, `concerns` or
`no_objection`, elapsed time and the exact candidate SHA from the pending sidecar.
Concerns require explicit text; `no_objection` cannot contain unresolved concerns.
The same recorded author cannot count as an independent checker. Different IDs do
not prove real independence, and an AI check never equals human approval. A changed
claim invalidates the check's candidate binding. Save each independent assessment
separately before reconciling; the final ledger alone cannot supply interrater agreement.

Run the existing CPU preflight on the new pending sidecar before qualification:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.garden.v7 preflight --sidecar private/annotation-round-1/candidates.json
```

This rechecks grounding and original token/contract gates. Reviewed-semantic-token
readiness remains blocked until qualified records exist. A qualified **independent
human** fills the bound blank form, checking input sufficiency, unchanged label,
every claim and no privileged evidence. Original-label support is not assumed just
because the label was approved for v6. Disagreements require explicit adjudication;
missing information remains unresolved. Use the existing import:

```bash
.venv/bin/python -B -m sentinel.garden.v7_review --sidecar private/annotation-round-1/candidates.json --review-input private/human-review-1.json --output private/reviews-1.json
```

Further reviews supply `--reviews private/reviews-1.json` and a new output name.
The pilot also refuses an approval whose reviewer ID equals a recorded first-pass
or reconciliation author. Different IDs still do not establish genuine independence.
Rerun `pilot report` with the same session/drafts/reconciliation plus `--reviews` and
a new output to measure actual review results. To measure qualified review time,
the reviewer/coordinator can fill `human_review_timing` in the reconciliation
copy with elapsed `minutes` and canonical SHA256 of the **actual supplied review
object** (same `canonical_sha256` helper as the ledger). A missing or different review
is refused; timestamps are not durations. Timing includes actual defer/reject work
and does not itself establish qualification or independence. Null timing remains
explicitly unmeasured.
Finally run the existing preflight with the exact sidecar and review-ledger paths for
semantic token budgets, pair-closed cohort counts and both matched views. No overflow
may be solved by truncation, automatic exclusion or invented compact claims.

## What is measured and how to decide whether to scale

The aggregate preserves package/training/validation-filtered denominators, started
and unstarted coverage, source-reference availability, first-pass and reconciled
evidence states, rejection reasons, structural draft completeness, actual human
review decisions and approved pair-closed yield. Authors/checkers are separated into
human, local AI and explicitly authorized ChatGPT AI. First-pass vs post-label changes measure reconciliation/anchoring,
**not** independent agreement. Timing reports include observed sample counts, median,
range, mean and P90 for authoring/reconciliation/checking/qualified review. Missing
times remain missing. The old 10–25 minutes per case is an unmeasured planning range
**per pass**, not a measured total review budget.

Compare full training, selected, approved and pair-closed cohorts by language,
label, CWE, source, code length, context/fact availability and repository/advisory
concentration. No private repository names or free annotation text enter the
aggregate. Review unrepresented/low-count categories locally; tiny strata do not
establish general performance. The lexicographically ordered 430 original strata,
48 starting slots, mandatory cases and pair closure give a **purposive feasibility
sample**, not random population-yield inference. Do not multiply its raw acceptance
rate by 2,024 to claim an expected usable dataset.

Predeclared operational advancement rule for this annotation procedure, **not a
replacement scientific adoption gate**: do not expand beyond the existing selected
training members until their dispositions (including technical barriers and lack of
review capacity) are recorded, first-pass snapshots are preserved, every proposed
training record has qualified independent support, and actual pair yield, category
coverage and elapsed work have been examined. Stop a case at an indispensable
unknown; stop import at governance/source/identity failure. Do not replace difficult
cases to increase yield. No universal minimum cohort size or invented success-rate
threshold is justified by the present evidence.

For a next tranche, the owner should approve a prospective training-only selection
and review-capacity budget. Rotate across undercovered languages/sources/CWE/context
strata, preserve pairs, include parser failures and ambiguous cases explicitly, and
select before looking at model outcomes or annotation acceptability. Sample qualified
second reviews across ordinary and difficult cases; record disagreements before
adjudication. Scale only when observed **complete-pair** yield and measured time make
the intended exposure feasible. Report singletons and ambiguous pair groups separately
when interpreting yield; original groups are not necessarily two-member twins.

## Current viability and scope boundary

Infrastructure feasibility has real AWS evidence, and the authorized 77-case packet
now has actual private first-pass assessments, reconciliations and pending drafts.
The [annotation results](GARDEN_V7_ANNOTATION_RESULTS.md) separate those AI assessments
from established semantic correctness. **No independently human-approved semantic
training cohort has been produced.** A training experiment is not presently viable
to start. It remains a conditional research proposal requiring demonstrated defensible
annotations, independent qualified capacity, a representative pair-closed cohort,
fresh token checks and separate owner decisions. Even excellent annotations could
be post-hoc rationalizations or preferentially easy cases rather than a training
improvement. The matched control and unchanged adoption criteria remain necessary.

The four optional-context source-identity refusals remain preserved in the original
AWS report. They are **outside Stage A** and are neither bypassed nor a reason to
inject new context here. No new training, GPU inference, Foundation download, source
acquisition, automatic label revision or merge is part of this procedure.
