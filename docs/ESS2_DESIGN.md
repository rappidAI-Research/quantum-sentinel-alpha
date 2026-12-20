# ESS-2/ESS-3 — Design for semantic-supervision training (not started)

Status: **design only.** No GPU training, no new objective and no teacher inference starts before the ESS-1
result has been reviewed. Nothing in this document is an automatic consequence of an ESS-1 outcome: a missed
ESS-1 signal does not trigger more training.

## What the ESS-0 pilot shows about the data supply

The pilot numbers are in `data/ess/pilot_v1/summary.json` and the narrative in
[ESS_PROTOCOL.md](ESS_PROTOCOL.md). Facts that drive this design:

- **Garden overlap is the binding constraint on PatchEval.** 103 of the 230 PatchEval-Verified cases share
  a CVE, a fix or excerpt commit, a snippet hash or a same-named repository with Garden records. The rest
  are 127 eligible cases in about 100 repositories, and about 40 of them form the frozen pilot. PatchEval
  alone **cannot** supply 600–1,200 disjoint training records: after the pilot is excluded, roughly 80
  eligible families remain, and some will fail verification.
- **Verification costs.** About 0.6 GB is pulled and about 3 minutes are spent per case (two isolated
  runs). Some families are disputed because the reference fix fails the strengthened PoC; others are
  incomplete because a framework failure was not test-level or the environment failed.
- **Abstention items are scarce under the strict identity rule.** An identical caller exists in both trees
  for only a minority of families.
- **Length is a strong within-pair shortcut** (the corrected version is usually longer), so pair-level
  metrics must be read together with the length baselines.

## Target and units

- **Unique security families:** 300–600 verified families, reported separately from derived records. A
  family is one upstream security fix with an executable property check.
- **Derived records:** 600–1,200, with at most three per family (vulnerable, corrected, insufficient
  context) and balanced variant counts. No paraphrases, renamings or trivial code variations are added to
  inflate the count.
- **Disjointness:** families are disjoint by repository from every Garden evaluation split and from the
  ESS-0 pilot (`data/ess/pilot_v1/exclusions.json`). Near-duplicate code against the permitted Garden splits
  is checked on the host that holds Garden code (token-shingle Jaccard ≥ 0.8 means excluded). Protected
  splits are compared by identifiers and hashes only.

## Additional executable sources (to investigate, rights first)

Each needs a pinned revision, a license and terms review, a per-repository rights check, digest-pinned
environments, and the same isolation and classification as ESS-0 before any case counts:

| Source | Why | Main risk |
| --- | --- | --- |
| Remaining eligible PatchEval-Verified families | Same harness, already pinned | Small supply (about 80); Garden overlap screen already applied |
| Original PatchEval (non-Verified cases) | More CVEs | PoCs tied to particular fixes; weaker validation |
| SecBench.js | JavaScript exploits with npm packages | Package-level, often no repository context |
| CVE-Bench-style web-application environments | Realistic trust boundaries | Heavy environments; mostly not function-level |
| Upstream regression tests added by fix commits (OSV/GHSA) | Large supply in Python and Go | Needs per-repository build recipes; not all tests check the security property |

TypeScript coverage has to come from these sources: PatchEval-Verified has no TypeScript family.

## Controlled detection-only experiment (ESS-3)

| Arm | Supervision | Data |
| --- | --- | --- |
| Control | Original Garden v6 detection supervision (decision, CWE and lines) | Garden detection examples |
| ESS | The same decision targets plus the structured, evidence-linked fields of `supervision.jsonl` (property, trust-boundary facts, control-flow and data-flow facts, observed and missing safeguards, uncertainty), rendered compactly | Verified ESS families |

- **Matching:** the same foundation, adapter rank, optimizer, schedule, seed protocol and maximum length;
  equal optimizer steps and equal training tokens. The control is subsampled or repeated to the ESS token
  count, so compute is matched and the difference is the supervision, not the amount.
- **Detection only:** no patch targets in either arm. Patch generation is measured as a regression.
- **Starting points:** the Qwen foundation, and the frozen Q1 Step 200 adapter as a separate,
  continued-training variant. The Q1 checkpoints themselves stay untouched, which preserves their
  patch-generation capability.
- **Evaluation:**
  - Garden v6 Validation (calibration) and Development (exploratory)
  - the ESS-0 pilot, diagnostic only
  - a new held-out ESS family set that neither arm saw
  - the ESS-1 conditions A–C on the held-out ESS set
- **Advancement:** pre-registered before training, in the form of ESS-1, with family-cluster intervals.
- **Seeds:** at least 3 per arm before claiming an effect.

## Explicitly out of scope until ESS-1 is reviewed

New loss terms, reasoning generation by a teacher, synthetic variants, Garden v7 semantic variants, and any
use of the pilot families for training.
