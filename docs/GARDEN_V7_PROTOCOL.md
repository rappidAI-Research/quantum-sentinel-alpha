# Garden v7 Stage A — prospective matched semantic-supervision protocol

Status: **proposal requiring owner freeze and separate GPU authorization**. Version
`garden-v7-semantic-evidence-v1`, 2026-12-03. No results exist. Hashing this proposal
provides identity, not approval. The CPU workflow cannot authorize training.

## Question and strongest alternative explanation

Does independently reviewed, source-grounded security evidence improve the existing
decision-first task compared with original v6 evidence, holding examples, labels,
inputs, patch supervision, objective normalization and training exposure fixed?
Evidence appears after the teacher-forced decision. Better explanations can therefore
be post-hoc rationalization without improving detection. More tokens, reviewer
selection of easier cases, changed loss normalization and extra exposure can also
explain apparent improvement. The matched control addresses the first three training
confounds only within the reviewed cohort; it does not establish external validity.

No region-first target, extra inference context, new negative class, synthetic label,
pair-ranking loss or foundation change is included. Original E2 step 200 calibrated
remains the standalone reference. G0, G2, G1 seed 2 and original P2 remain suspended.

## Data, review and intervention

Use only the original governed Garden v6 identity
`51ab4c9d54ea8139311877533a9aadf8b831ce4e70337279effa16cef7a12e9a`
and its committed manifest. Derive sidecars only after the existing approval,
registry, split, record, input, target and export checks pass. No protected final-test,
reserved holdout or quarantine export may be opened. Keep original files unchanged.

Stage A inputs are the exact original visible excerpts. Mechanically extracted AST
facts establish syntax and source coordinates, not attacker control, reachability,
exploitability or safety. Qualified independent reviewers must establish visible
input sufficiency, label support, each semantic assertion and absence of privileged
evidence. The original security label, CWE and span cannot be revised in this pilot.
Contradictions remain disputed and ineligible until explicitly resolved; unresolved
cases remain in the candidate inventory with an exclusion reason.

Review sampling is deterministic and model-outcome blind: 48 initial records
stratified across available language, decision, CWE, context and evidence categories;
add original same-split pair members and mandatory contradictory-code cases. All
pair members need their own review. The final cohort consists of approved **training**
records with complete original pair closure. Associated patch tasks are kept exactly
when their record is included. Export every exclusion and hash the frozen cohort.
There is no silent drop on token overflow. The complete original validation set
(146 detection + 58 patch tasks) and historical development remain unchanged.

Arm C uses the original evidence; arm S replaces only detection `evidence` with
approved semantic evidence. Same cohort, prompt, source, decision, CWE, localization,
patch examples, batch order and RNG seed in both arms. No approval is implied by
schema validity. No claim may use vulnerable siblings, fix-derived clues, target CWE
or advisory text as evidence of behavior absent from the model's visible input.

## Objective and training exposure

Fresh LoRA adapters on pinned `ornith-ai/Ornith-1.5-9B`, revision
`489cb97981b8654bcfcf30ce1f94ed1b62e07b53`. NF4/double quantization, BF16 compute,
rank 16, alpha 32, dropout .05, the original 200 projection targets, learning rate
1e-4, warmup .03, weight decay 0, gradient clipping 1, microbatch 1, accumulation 16,
sequence limit 4096, seed 1234, two epochs. No warm start from E2 or G1.

Both arms use proposed `field-mean-v1`:

`L_detection = 0.2 * CE(first distinguishing decision token)
               + 0.8 * mean(mean CE of each present auxiliary field)`.

Auxiliary groups are CWE, localization, evidence and format. The final EOT and
cross-field tokens belong to format. Findings have four auxiliary groups; other
decisions have evidence and format. Every supervised token belongs to exactly one
group. Patch loss is its token mean. Both task/example weights are 1; each optimizer
window averages examples, including its shorter final window. Exact joint token
boundaries, offsets and decision IDs are verified; no heuristic token indexing.

The .2/.8 allocation is a simple **proposed** decomposition, not an empirically
optimized coefficient. It removes target-length dilution of the decision coefficient
and gives comparable per-example task mass; it does not equalize parameter gradients,
label frequency or auxiliary shares across classes. Audit these shares explicitly.
Compared with legacy E2's weighted token mean, normalization is another intervention:
using it in **both** arms isolates the evidence difference conditional on this
objective. Historical E2 alone is not an adequate causal control. No search over
coefficients is authorized. If the owner rejects this normalization, revise and
re-freeze the protocol before any run; do not silently revert one arm.

Primary checkpoint: fixed two-epoch endpoint in both arms, determined before training
as `2 * ceil(N_training_tasks / 16)`. Save/evaluate every 10 steps and the endpoint.
Do not select the best validation checkpoint. The largest saved checkpoint at or
below one epoch may be reported separately as exploratory (only if at least step
10 exists). Historical E2 step 200 is a contextual reference, not a v7 optimum.
Equal optimizer steps do not imply equal FLOPs: report prompt, supervised and total
tokens, wall time and peak memory by arm. Actual counts are determined by the
reviewed manifest; an empty review ledger is zero eligible tasks, not 2,758.

## Evaluation and calibration

Keep `quickeval-review-v2`, thinking disabled, the existing strict decision-first
parser and ordinary security-output contract. No semantic target or oracle label is
given at inference. Use identical BF16 representation, original inputs, decoding
and decision-score implementation for both arms. Report token decisions separately
from parsed generated answers. A score artifact cannot supply generated CWE,
localization, evidence correctness, strict recall or patch correctness.

Freeze generation at greedy decoding, 1,024 new tokens per case, same stop policy
resolved by the verified model/tokenizer generation contract. Refuse original-input
overflow; never truncate it. Incomplete/malformed answers count as invalid and remain
in denominators. A target that cannot fit 1,024 tokens requires prospective protocol
review before authorization, not a cap increase after results. The CPU target audit
is necessary but cannot predict all generated lengths or GPU numerical behavior.

Use the existing authorized validation-only calibration procedure with maximum
observed FPR .15, independently for each new adapter and bound to its exact
checkpoint, prompt, data and token identities. Do not copy E2's numerical bias.
Report uncalibrated and calibrated results. Development is reused research evidence,
not an independent confirmation set. Calibrated validation metrics are in-sample
calibration diagnostics, not unbiased evidence of advancement. No calibration on
development, final-test, reserved holdout or quarantine.

On development, report all 239 cases; binary recall denominator 113 findings, FPR
denominator 99 negatives, plus 27 abstention cases. Validation has 70 findings,
58 negatives and 18 abstentions. Report confusion matrices including invalids,
abstention recall/false alarms, precision, recall, FPR, F1, strict recall, conditional
strict recall, CWE accuracy, localization and evidence correctness. Evaluate patch
functionality only through approved existing isolated tests; unavailable tests are
missing evidence. Decision scores additionally provide global/cross-pair AUC,
matched-pair AUC, strict ordering, ties and score coverage on the frozen 92/58 pairs.
Never substitute these metrics for generated pair correctness.

Use 10,000 deterministic paired bootstrap draws (seed 1234), matching cases or pairs
as appropriate; add repository-cluster sensitivity and split-specific results. Keep
all missing/invalid cases explicit; do not drop them to make a score comparison pass.
Report denominator changes and abstention separately. A paired interval is not a
guarantee of generalization to unseen repositories.

## Proposed advancement gates, power and stopping

These are **new v7 proposals**, not changes to any DSO1, G1 or release criteria:

- Development generated recall improves at least 10 percentage points over C, with
  a paired 95% interval excluding zero and repository-cluster sensitivity reported.
- Observed FPR increases by at most 2 percentage points; prefer lower FPR. Report its
  interval; passing the observed limit does not establish a population safety bound.
- Strict recall improves at least 5 percentage points, with uncertainty. This defines
  “material” prospectively and requires owner approval.
- Cross-pair AUC decreases by no more than .01; report paired uncertainty. Invalid
  response rate must not increase; observed validity is not future reliability.
- No accepted regression in abstention handling, approved patch correctness or general
  coding checks. Exact available checks and acceptable margins must be bound in the
  activation review; absent checks prevent a general capability claim.

Discrete resolution matters: development needs at least 12 additional true positives
(12/113 = 10.62 pp), at most one extra false positive (2/99 = 2.02 pp already fails),
and six additional strict hits for the proposed 5 pp gain. Validation needs seven
extra true positives and allows at most one extra false positive. Small correlated
groups can leave uncertainty too wide even when point estimates pass. Before freeze,
calculate paired power scenarios over plausible discordant counts, without claiming
a measured effect or tuning to model outcomes. No minimum reviewed sample is currently
established: a 48-case review is a feasibility study, not adequate evidence for training
a useful adapter. Freeze the final reviewed cohort and power justification first.

Stop before GPU if rights, source/label support, pair closure, tokenization, mask
coverage, parser, provenance, independent review or budget gates fail. After a
separately approved smoke test, stop on nonfinite loss, unapproved offload, OOM,
irreproducible resume, artifact mismatch or cumulative budget exhaustion. Preserve
checkpoints and distinguish operational failure from a completed scientific result.
No optional stopping based on favorable validation checkpoints. If S fails to improve
the matched control, investigate the diagnostic evidence once; do not launch an
automatic coefficient, seed, prompt or checkpoint search.

## Budgets, authorization and confirmation

CPU candidate work is authorized now. No model weights, training or inference are
loaded by this preflight. Existing L40S planning observations suggest 3–3.5 hours for
a near-full-cohort training arm; two matched arms plus roughly 1–2 hours of evaluation
suggest 7–9 GPU hours before retries. Longer evidence can increase this materially.
A **proposed maximum of 10 total GPU hours** including smoke, both loads, training,
evaluation and resumed attempts requires a revised estimate from actual reviewed
token counts and separate owner approval. If it does not fit, stop and replan.
At the historical planning rate USD 1.861/hour, 7–9 hours is USD 13.03–16.75 and
the proposed 10-hour ceiling USD 18.61. This is not a current AWS price quotation.
EC2 idle/storage billing is additional; software time limits do not stop billing.

Stage B (new context, ordinary benign code, semantic variations) is a separately
controlled future experiment requiring rights and review. Stage C requires an
independent confirmation set from distinct repositories/advisories and a later
time window, with qualified blinded adjudication, realistic ordinary-code prevalence,
hard security negatives and insufficient-context examples. Design and permission
must precede collection. Existing protected data cannot be used to develop it.
Seed replication and any alternative foundation remain separately authorized.
