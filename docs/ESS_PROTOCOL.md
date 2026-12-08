# ESS-0/ESS-1 — Executable Semantic Supervision

ESS asks whether vulnerability labels are inferable from the code a detector sees, and whether realistically
obtainable program context improves detection without leaking the answer. ESS-0 builds a frozen, verified
pilot corpus of real vulnerability families. ESS-1 is the matched context-utility experiment on it. No
conventional fine-tuning is part of ESS-0/ESS-1.

## Sources and rights

| Item | Pin |
| --- | --- |
| Dataset | `ByteDance/PatchEval@edb26a207545fcc416c03151f90464670bfc906e`, `patcheval_verified.json` sha256 `3def4303…` (230 cases: Go 83, JavaScript 77, Python 70) |
| Harness | `bytedance/PatchEval@b43285cd…`; its dataset copy differs from the Hugging Face revision in one case (CVE-2025-43859, older h11 fix); the Hugging Face revision is used |
| Environments | 230 images, `ghcr.io/patcheval-cve/patcheval-cve`, pinned by registry digest in `data/ess/patcheval_images.json` (134 GB compressed in total) |
| License | Apache-2.0 for the benchmark metadata, PoC tests and harness. **This grants no rights to the upstream repositories.** Each family's repository license is detected from the root license files inside the pinned image (`rights` in `families.jsonl`; automated detection, not a legal review) |
| Registry | `patcheval-verified`, `eval_only`, `production_approved: false`, `not_redistributed` (`data/registry.yaml`) |

The repository is public. Following `docs/DATA_GOVERNANCE.md`, **no upstream code, snippet, PoC, patch or CVE
text is committed.** The committed corpus holds:

- identifiers, image digests and line maps
- content and tree hashes
- verification outcomes and labels
- supervision as references to lines, without the claim text

Code is rebuilt from the digest-pinned images and checked against those hashes.

TypeScript: PatchEval-Verified contains no TypeScript family; one JavaScript case touches a `.ts` file. The
context extractor supports TypeScript, but the pilot does not represent it.

## ESS-0 pilot construction

### Frozen plan before any execution (`data/ess/pilot_v1/plan.json`, digest-checked)

- **Garden leakage screen** (`sentinel/ess/overlap.py`):
  - Reads only non-content identifiers from every committed Garden dataset record (manifests v1–v6, the E2+
    authored records, the external benchmark list). Protected splits contribute identifiers and hashes only.
  - A case is excluded when its CVE, a fix or excerpt commit, a snippet hash (exact or Garden-normalized), or
    a same-named repository under another owner appears in a record.
  - Candidate lists and review queues are scanned as well, but a hit there is only a flag: those advisories
    never became records.
- **Tiers:**
  1. The repository is in no Garden record.
  2. The repository appears only in untrained records.
  3. Other advisories of the repository were in the approved E2/Q1 training data.
- **Order:** tier, then `sha256("ess-pilot-v1:20261208:<CVE>")`.
- **Quotas and caps:** Go 14, JavaScript 13, Python 13; one family per repository; at most 5 per primary
  CWE. Open slots of an exhausted language move to languages with verified surplus.
- **Selection inputs:** no model output, score, context length or prior error enters selection.

### Executable verification (`sentinel/ess/verify.py`)

Every case runs twice from its digest-pinned image:

- `vul-run.sh` runs the PoC against the vulnerable tree;
- `fix-run.sh` applies the image's original fix and runs the same PoC.

Isolation (fail closed: a probe container must observe exactly this before any case runs):

- `--network none`, empty proxy variables, no host mounts, no Docker socket
- all capabilities dropped except four file-ownership capabilities (CHOWN, DAC_OVERRIDE, FOWNER, FSETID),
  which the scripts need for `cp -p`
- `no-new-privileges`, the default seccomp profile and daemon user-namespace remapping (container root is
  an unprivileged host uid)
- limits: 2 CPUs, 6 GiB memory, 2,048 processes, a file-size limit and a 900 s timeout
- image pinned by digest with `--pull never`

Nothing from an image runs on the host. Run scripts are statically reviewed and hashed before execution.
Images are pulled incrementally under a 30 GB budget and removed after each case.

Statuses (conservative; never promoted):

| Status | Meaning |
| --- | --- |
| `verified_property_difference` | Framework PoC: a test-level failure on the vulnerable tree, the same PoC passing after the original fix and no failing test left. Script PoC: a controlled non-zero exit (an assertion, not a crash) and exit 0 after the fix |
| `unsupported_or_disputed` | The PoC passes on the vulnerable tree, or the original fix fails the strengthened PoC |
| `incomplete` | Build or import failure, external-network need, timeout, crash, an unapplicable patch, or a failure that is not test-level |

Static-analysis evidence is recorded as facts, never as verification. Classification is a pure function of
the recorded outputs (`pilot reclassify`). Two parser fixes were made during the run (AVA reporter output
with ANSI codes; loopback `connection refused` lines wrongly marked as network), and all outcomes were
re-derived from the recorded outputs without re-execution.

### Corpus (`sentinel/ess/corpus.py`)

The pilot is frozen as a diagnostic corpus, so the families are excluded from ESS training and final
evaluation (`exclusions.json`).

Target choice:

- The **function under analysis** is the function containing the vulnerable region that the verified fix
  changes most. PatchEval's own unit is function-level, so this is the same unit of analysis as Garden.
- Regions over 150 lines are narrowed to the nested function with the most changed lines.
- Non-function regions (an expression-bodied arrow, class-level patterns) are used as regions.

Variants:

| Variant | Label | Content |
| --- | --- | --- |
| vulnerable | `finding`, primary CWE, changed lines as localization | The function in the vulnerable tree |
| corrected | `no_finding` **relative to the family's property and scope only**: the PoC passes after the original fix | The same function after the original fix |
| insufficient | `abstain` | The first caller whose rendered input (code and context, in every condition) is **byte-identical** in both trees while the PoC outcome differs. The decisive definition is withheld, so the decision is unsupported by construction. Families without such a caller have no third variant |

Conditions (model-visible: only the frozen detection prompt's language, file, context and code):

| Condition | Context |
| --- | --- |
| A isolated | none |
| B context | deterministic, label-blind reconstruction with one procedure for both trees: imports, enclosing class header, referenced module constants, resolved direct callees, and callers (resolved by scope rules, else name-matched and marked so) |
| C context + facts | B plus deterministic program facts (parameters, calls with resolution status, enclosing conditions, early exits, syntactic def-use), heuristic catalog matches (sinks, sanitizers, authorization, input sources, each marked heuristic) and declared dependencies |
| D oracle (diagnostic) | the units touched by the fix plus B |

Rendering rules:

- Every prompt fits 3,584 tokens with the pinned foundation tokenizer. E2/Q1 trained at 4,096 tokens, so
  512 remain for the response.
- Over-long context loses blocks from the end deterministically (dependencies, then callers, callees,
  constants), together with the facts that cite them.
- Advisory identifiers are redacted from visible text.
- Item identifiers are salted hashes.

Supervision (`supervision.jsonl`): one record per item.

- **Contents:**
  - decision and security property (statement, PoC operationalization and scope)
  - input and trust-boundary, control-flow and data-flow facts
  - security conditions and observed safeguards
  - missing safeguards (named in the verified corrected tree)
  - unresolved calls and evidence-linked conclusions
  - CWE, locations and explicit uncertainty
- **Evidence:** every fact cites a visible line by file, line and SHA-256 of the line text, with a basis of
  deterministic syntax, heuristic catalog or unresolved. Conclusions cite verified execution.
- **Committed form:** references only, because fact text can quote code. The full text is rendered locally
  (`runs/ess/pilot_v1/supervision_full.jsonl`).
- **Review:** no human reviewed the properties or labels.

## Results so far (ESS-0)

The exact counts are in `data/ess/pilot_v1/summary.json`; the aggregate audit is in `audit.json`.

RESULTS_PLACEHOLDER

## ESS-1 — frozen context-utility protocol (`sentinel/ess/ess1.py`, `PREREGISTRATION`)

The design is frozen before any inference.

**Arms:**

- Ornith E2 Step 200 (primary)
- Qwen Q1 Step 200 and Q1 Step 346
- a teacher model, prepared but needing separate approval of provider, cost and data

**Conditions:** A, B and C as above. D is diagnostic only.

**Primary contrast:** C − A on teacher-forced decision scores (threshold-free). B − A and C − B are secondary.

**Reported per arm and condition:**

- scores: ROC-AUC, cross-pair AUC (own twin excluded), matched-pair AUC, strict pair ordering, PR-AUC,
  recall at 5/10/15 % FPR, and the abstention AUC of the insufficient items
- generated decisions, kept separate from scores: accuracy, precision, recall, F1, FPR, strict recall
  (decision, CWE and localization), CWE and localization accuracy, abstention recall, over-abstention, invalid
  rate, and the unsupported-claim rate (identifiers in the evidence that the visible input does not contain)
- per-family pair-margin changes (gains and losses), per-language changes, and paired family-cluster
  bootstrap 95 % intervals (2,000 resamples, seed 20261208)
- baselines: code length, prompt length and leave-one-family-out lexical naive Bayes

**Advancement signal** (all on the primary arm):

- cross-pair AUC +0.05
- recall at a matched 10 % FPR +10 percentage points
- unsupported-claim rate up by at most 5 percentage points
- at least 60 % of families with a non-negative pair-margin change, and a positive change in every language
  with at least 5 families
- a positive cross-pair AUC change on Q1 Step 200 as replication

The pilot is small and exploratory. A missed signal is reported as such and does **not** trigger more
training.

**Contamination:** PatchEval cases and their fixes are public, and foundation pretraining may include them.
Garden overlap was removed for the E2/Q1 fine-tuning data only.

## Commands

The runbook is [GPU_RUNBOOK.md](GPU_RUNBOOK.md#ess-0ess-1--executable-semantic-supervision-pilot-and-context-utility).
To rebuild the pilot here (Docker with user-namespace remapping):

```bash
python -m sentinel.ess.pilot download
```

```bash
python -m sentinel.ess.pilot plan
```

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json python -m sentinel.ess.pilot verify --workers 3 --budget-gb 30
```

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json python -m sentinel.ess.pilot build
```
