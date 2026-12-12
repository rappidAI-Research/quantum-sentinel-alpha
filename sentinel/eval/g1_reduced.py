"""Freeze the matched G1 cohort, score the two E2 controls and report adoption."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
from typing import Any

from sentinel.eval import g1_compare as compare, g1_compatibility
from sentinel.eval.checkpoint import atomic_write_text
from sentinel.eval.g1_preflight import load_frozen_audit_data
from sentinel.eval.preflight import refuse_protected
from sentinel.train import reduced
from sentinel.train.data import TrainingData


def write_once(path: Path, value: dict[str, Any]) -> None:
    refuse_protected(path, [])
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=compare.contract.unique_fields) != value:
            raise ValueError(f"{path} already holds a different frozen artifact")
        return
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def preflight(tokenizer_dir: Path | None) -> None:
    from sentinel.train.data import _apply_regions

    base, _ = load_frozen_audit_data()
    control, exclusions = reduced.build_cohort(base)
    candidate = _apply_regions(control, control.verified_records, None)
    write_once(reduced.MANIFEST, exclusions)
    cohorts, blockers = {}, []
    for name in compare.SPLIT_COUNTS:
        try:
            cohorts[name] = compare.read_cohort(control.verified_records, name)
        except compare._REFERENCE_ERRORS as exc:
            blockers.append(f"{name} case export: {exc}")
    audit = g1_compatibility.audit(control, candidate, cohorts, tokenizer_dir)
    audit["blockers"].extend(blockers)
    diagnostic_path = reduced.ROOT / "compatibility.json"
    atomic_write_text(diagnostic_path, json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"compatibility_report": str(diagnostic_path), "generation_budget": audit["generation_budget"],
                      "tokenizer": audit["tokenizer"], "host": audit["host"],
                      "arms": {arm: {split: {**summary, "issues": {key: item["count"] for key, item in summary["issues"].items()}}
                                     for split, summary in splits.items()} for arm, splits in audit["arms"].items()},
                      "evaluation": audit["evaluation"], "blockers": audit["blockers"]}, indent=2), flush=True)
    g1_compatibility.verify_report(audit, control.cohort, cohorts)
    receipt = compare.reduced_receipt_for(control, cohorts, {"e2": control.sha256, "g1": candidate.sha256}, audit)
    write_once(reduced.READINESS, receipt)
    print(json.dumps({"exclusions": str(reduced.MANIFEST), "readiness": str(reduced.READINESS),
                      "sample_counts": exclusions["sample_counts"], "optimizer_schedule": reduced.SCHEDULE,
                      "exclusion_manifest_sha256": control.cohort["exclusion_manifest_sha256"]}, indent=2))


def score_control(seed: int, cohort: compare.Cohort, control: TrainingData, receipt: dict[str, Any],
                  step: int = compare.STEP) -> None:
    from sentinel.eval.backends import GenerationSettings, RuntimeSettings
    from sentinel.eval.decision_scores import HFDecisionScorer, SCORES_VERSION, score_rows, summarize
    from sentinel.eval.g1_backend import MatchedHFBackend
    from sentinel.eval.research import host_ready, live_readiness
    from sentinel.eval.runner import git_state

    path = compare.reduced_reference_path(seed, cohort.name, step)
    if path.exists():
        compare.reduced_reference(seed, cohort, control, receipt, step)
        print(f"{path} is complete and verified")
        return
    git = git_state()
    if not git["commit"] or git["dirty"] is not False:
        raise ValueError("matched scoring needs a clean, committed checkout")
    cfg = reduced.config_for("e2", seed)
    adapter, identity = compare._pinned_checkpoint(seed, control, legacy=True, step=step)
    host_ready()
    backend = MatchedHFBackend(cfg.model_id, cfg.revision, RuntimeSettings(), GenerationSettings(), adapter=adapter)
    tokenizer_proof = receipt["token_audit"]["tokenizer"]
    backend.expected_stop_ids = tokenizer_proof["stop_ids"]
    backend.load()
    scorer = HFDecisionScorer(backend)
    backend.verify_decision_ids("E2", scorer.ids, tokenizer_proof["e2_decision_token_ids"])
    live_readiness(backend, None)
    runtime = backend.describe()
    verified = runtime.get("adapter_verification") or {}
    if not verified.get("ok"):
        raise ValueError(f"loaded E2 adapter differs from its verified step-{step} checkpoint")
    rows = score_rows(cohort.cases, scorer)
    document = {
        "scores_version": SCORES_VERSION, "git": git, "backend": runtime,
        "matched": compare.reduced_reference_provenance(seed, cohort, control, receipt, step),
        "model": {"id": cfg.model_id, "revision": cfg.revision, "quantization": "none", "dtype": "bfloat16",
                  "adapter": {"path": str(adapter), "base_revision": identity["base_revision"],
                              "adapter_model_sha256": identity["weights_sha256"], "verification": verified}},
        "cases": {"path": str(cohort.path), "sha256": cohort.source_sha256, "count": len(cohort.cases),
                  "kind": "calibration" if cohort.name == "validation" else "development"},
        "decision_token_ids": scorer.ids, "rows": rows, "summary": summarize(rows),
    }
    compare._legacy_rows(document, cohort)
    write_once(path, document)
    print(f"{path}: {len(rows)} matched E2 scores")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    prepare = sub.add_parser("preflight", help="CPU-only manifest freeze and token checks")
    prepare.add_argument("--tokenizer-dir", type=Path)
    score = sub.add_parser("score", help="score one E2 control split")
    score.add_argument("seed", type=int, choices=reduced.SEEDS)
    score.add_argument("split", choices=compare.SPLIT_COUNTS)
    score.add_argument("--step", type=int, choices=compare.REDUCED_STEPS, default=compare.STEP,
                       help="checkpoint step (200 primary, 340 exploratory)")
    sub.add_parser("report", help="report primary step-200 adoption for both seeds")
    exploratory = sub.add_parser("exploratory-report", help="summarize the matched step-340 scores for one seed")
    exploratory.add_argument("seed", type=int, choices=reduced.SEEDS)
    args = parser.parse_args(argv)
    if args.stage == "score" and os.environ.get("G1_GPU_APPROVED") != "1":
        parser.error("G1 GPU stages require separate owner approval (G1_GPU_APPROVED=1)")

    # A single writer for manifests, control score files and the final comparison.
    reduced.ROOT.mkdir(parents=True, exist_ok=True)
    try:
        with (reduced.ROOT / "workflow.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == "preflight":
                preflight(args.tokenizer_dir)
                return
            control, candidate = reduced.load_matched_views(reduced.MANIFEST)
            receipt = compare.check_receipt(reduced.READINESS, control)
            control = compare.bind_readiness(control, receipt)
            if args.stage == "score":
                score_control(args.seed, compare.read_cohort(control.verified_records, args.split), control, receipt, args.step)
                return
            compare.check_receipt(reduced.READINESS, candidate)
            candidate = compare.bind_readiness(candidate, receipt)
            cohorts = {name: compare.read_cohort(control.verified_records, name) for name in compare.SPLIT_COUNTS}
            if args.stage == "exploratory-report":
                step = compare.EXPLORATORY_STEP
                refs = {name: compare.reduced_reference(args.seed, cohort, control, receipt, step)
                        for name, cohort in cohorts.items()}
                result = compare.exploratory_report(args.seed, candidate, cohorts, refs, receipt)
                path = compare.evaluation_output(True, step) / f"seed{args.seed}-summary.json"
                write_once(path, result)
                print(f"{path}: exploratory step-{step} summary")
                return
            refs = {seed: {name: compare.reduced_reference(seed, cohort, control, receipt)
                           for name, cohort in cohorts.items()} for seed in reduced.SEEDS}
            result = compare.report(candidate, cohorts, refs, receipt, reviews=None)
            path = reduced.ROOT / "adoption.json"
            write_once(path, result)
            print(f"{path}: both seeds pass = {result['both_seeds_meet_preregistered_thresholds']}")
    except compare._REFERENCE_ERRORS as exc:
        parser.exit(2, f"G1 reduced workflow refused: {exc}\n")


if __name__ == "__main__":
    main()
