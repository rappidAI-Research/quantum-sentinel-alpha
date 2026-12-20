# P2 historical E2 compatibility audit

## Evidence and actual scope

The owner reported `ValueError: score source differs from verified cases` from the real AWS P2 preflight at `ec5b3d6`. That traceback identifies the failed predicate; it does **not** reveal whether `source` is absent, null, or contradictory. Private AWS score files are unavailable to this implementation review. The new consolidated CPU report distinguishes these cases without exporting values or identifiers.

The repository proves a specific historical format change:

| Source | Verified writer behavior |
|---|---|
| `be9d6d228b6e90e9f757189deab238f9f94499a3`, `sentinel/eval/decision_scores.py` | TO1 `score_rows` emits no `source` field; `summarize` emits no `by_source`. `scores_version` is `"1"`. The CLI binds the exact input-file SHA256, cases/count/kind, model/precision, verified adapter and decision IDs. |
| `874e815137ec586a931b19ed865875908bb27129`, same file | Adds **both** `rows[].source` and `summary.by_source`, without incrementing `scores_version`. The added source comes from `case.provenance.upstream.source_id`. |
| `sentinel/garden/render.py`, both revisions and current | `to_eval_case` consistently projects `record.provenance.code_source_id` to `case.provenance.upstream.source_id`. No evidence supports treating different non-null source identifiers as aliases. |
| Historical calibration and generated writers | Calibration v1 retains the original model/precision/adapter/case binding, selected bias and cross-fitted calculation. CLI output can add its checked `scores` path/hash. Pre-cache generated v1 artifacts have no `execution` envelope or `seed_protocol`; the schema already permits their absence. |

`tests/fixtures/decision_scores_to1_pre_source_v1.json` contains public synthetic values emitted by the inspected **historical** TO1 writer, with its commit and file SHA256. It is not an AWS measurement. The literal golden summary prevents current-writer fixtures from concealing another schema change.

## Narrow compatibility rule

`dso2.verify_score_semantics` recognizes the old `to1-v1-pre-source` layout only when:

* `scores_version == "1"`, every row has exactly the historical nine fields, and **every** row omits `source`;
* the summary omits `by_source`, and the document has neither the later `matched` wrapper nor a `git` envelope the original writer never emitted;
* the exact verified export hash, split/kind, count, order, unique membership, labels, language, pair/CWE identities, finite logits, decision consistency and coverage flags all pass;
* every recorded historical summary value equals recomputation by the trusted metric functions, projecting out only the field that did not exist in that writer.

Source-aware artifacts retain exact per-row source equality and full summary checks. Explicit null sources, contradictory values, mixed present/absent fields, undeclared aliases, missing fields in a matched artifact, or a hybrid summary are rejected. No source values are backfilled, and the historical document is never modified. The report says that source metadata was **not recorded**, not that it was verified from the old rows. Current verified case provenance remains independently available for new diagnostics.

This is shape-aware compatibility within an unchanged v1 label, not proof of the old evaluation's exact code commit. That commit remains unknown when the original writer did not record it. Full input hashes, adapter/checkpoint verification, unchanged calibration and the frozen E2 reference measurements remain mandatory. No score, dataset, threshold, checkpoint, original metric or scientific criterion changes.

## Audit of subsequent gates

| Gate | Result and response |
|---|---|
| Governed full cohort | Existing approved loader, frozen Garden identity and manifest checks retained. Failure blocks source/context reads. Committed accepted/approved metadata has 2,024 training records with role `training` and 146 validation records with role `retired_development`; these match existing P2 scope checks. No split relabeling. |
| Original E2 checkpoint | Full-cohort seed 1234 step 200, config/data/run/checkpoint checksums and adapter identity retained. Reduced E2 and step 340 are not substitutes. |
| Score semantics and lineage | Both historical layouts tested through the actual P2 `verified_inputs -> history_scores` route. Contradictions remain failures. Format counts are available even if semantic verification fails. |
| Frozen reference comparison | Existing registered E2 strict wins, matched-pair AUC and cross-pair AUC assertions unchanged. They run independently of optional source-summary diagnostics. |
| Calibration | Existing v1 helper and CLI source-linked forms accepted only through exact recomputation and source hash binding. Original maximum FPR 0.15 and bias retained. Internal consistency is reported separately from the required validity of its source scores. |
| Historical generation/timing | Realistic pre-source scores plus CLI calibration and pre-cache generated artifact pass schema, parser, metrics and timing lookup. Altered generated metrics fail. All candidate rejections are counted, with code-free categories; no valid latency evidence still blocks the two-hour estimate. |
| Pinned tokenizer and scoring boundaries | Small cached assets only; original decision IDs compared with the pinned tokenizer. Every selected original input is audited, with aggregate failure counts. No truncation. Source/calibration failure does not hide an independent tokenizer problem. |
| Context and controls | Existing exact-revision license/source binding and isolated parser retained. Missing context remains missing; no acquisition, execution of source, fix-derived substitution or replacement case. Coverage and token matching are diagnosed even if historical scores fail, provided governance passed. |
| Runtime feasibility | Existing conservative timing calculation and two-hour cap unchanged. Both missing timing and insufficient context are reported in one invocation. Actual L40S memory/latency remain untested. |
| Existing plan/checkpoint/budget | An incompatible plan or orphaned outputs block activation. Existing observations are replay-validated on CPU. Ledger inspection shares the runtime validator and never recovers, closes, resets or rewrites an active reservation. A depleted budget remains depleted. |

Gate failures do not suppress independent checks. A dependent gate explicitly reports `blocked` and names its failed dependencies; it is never counted as verified. This is not a promise to execute downstream operations whose required provenance is invalid. No plan is activated unless all necessary checks pass.

## One AWS diagnostic command

From the reviewed clean checkout, using the existing environment:

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2_p2 diagnose
```

This runs the same CPU gate collection as `preflight` but **never activates or replaces an inference plan**. Historical files remain read-only. New atomic reports are written under `runs/eval/dso2/p2-semantic-context-v1/diagnostics/<digest>/`; repeated identical reports are reused without rewriting their bytes. Share only the printed `shareable.json`. Private source/context, case IDs, paths and detailed exceptions remain in `private.json` on AWS. Neither stage loads weights, initializes CUDA, performs inference or changes approvals.

In the shareable report, inspect `evidence.historical_score_source` and `checks.score_semantics`. A verified `to1-v1-pre-source` layout establishes that this particular AWS file has the documented legacy omission. Nonzero `null`, `conflicting`, or mixed `absent` counts require investigation of the existing source artifact; do not edit it into a passing format. Independent context/timing failures remain actionable even if the historical issue is resolved.

After the owner has reviewed a passing diagnostic, normal `preflight` can freeze the plan using exactly the same checks. It is still not GPU authorization. G0, G2, G1 seed 2, training, GPU inference and PR merging remain suspended.

## Adversarial review and limits

The previous tests constructed their supposed historical rows with today's writer. They exercised missing `git` and CLI calibration links but inadvertently supplied the newer `source`/`by_source` fields. The golden historical fixture and downstream pre-cache generation regression address this test-design failure. Real AWS evidence is still needed to classify the owner's specific artifact; a passing synthetic test is not that evidence.

A corrupted modern artifact stripped of all later metadata can resemble an unversioned older format. An absent evaluation commit cannot resolve that ambiguity. The remaining exact input hashes, source-linked calibration, physical checkpoint/adapter checks and frozen numerical reference are therefore retained, and missing metadata is disclosed. Mixed or explicit contradictory claims are never treated as legacy omissions. A current compatibility correction must not be used to rewrite or retroactively improve historical scientific evidence.
