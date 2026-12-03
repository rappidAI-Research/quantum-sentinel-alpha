"""Resumable generated G1 evaluation and frozen validation-only calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from sentinel.eval import g1_contract as contract, g1_compare as compare
from sentinel.eval.backends import RuntimeSettings
from sentinel.eval.checkpoint import CheckpointError, EvalCheckpoint, atomic_write_text, canonical_sha256
from sentinel.eval.decision_scores import best_bias
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE, EvaluationIncomplete, RunLimits, StopController
from sentinel.eval.g1_backend import G1Backend
from sentinel.eval.io import case_set_sha256
from sentinel.eval.progress import ProgressReporter
from sentinel.eval.runner import git_state, run_quickeval, write_artifact
from sentinel.train import reduced

CALIBRATION = "g1-validation-bias-v1"
MAX_VALIDATION_FPR = 0.15


def choose_calibration(run: dict[str, Any], cohort: compare.Cohort) -> dict[str, Any]:
    if cohort.name != "validation" or run.get("calibration") is not None:
        raise ValueError("G1 calibration requires the unadjusted training-validation run")
    rows = compare.generated_rows(run, cohort.cases, round_for_ranking=False)
    if any(row["logprob"] is None for row in rows):
        raise ValueError("validation is missing region-conditioned scores; no calibrated run can be produced")
    if any(not row["region_first"]["greedy_in_decisions"] for row in run["predictions"]):
        raise ValueError("validation includes non-decision tokens at the scoring boundary; calibration is inconclusive")
    selected = best_bias(rows, MAX_VALIDATION_FPR)
    if selected is None:
        raise ValueError("no calibrated G1 decision policy meets the prespecified validation FPR ceiling")
    return {
        "calibration_version": CALIBRATION,
        "max_fpr": MAX_VALIDATION_FPR, "bias": selected["bias"], "validation_operating_point": selected,
        "adapter_sha256": run["model"]["adapter"]["weights_sha256"],
        "contract": run["contract"], "validation_run_sha256": canonical_sha256(run),
        "cases": {"path": str(cohort.path), "sha256": case_set_sha256(cohort.cases), "count": len(rows), "kind": "calibration"},
    }


def calibration_provenance(path: Path, raw: bytes, chosen: dict[str, Any]) -> dict[str, Any]:
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
            **{key: chosen[key] for key in ("calibration_version", "bias", "max_fpr", "cases")}}


def _verified_greedy_validation(seed: int, data: Any, receipt: dict[str, Any]) -> tuple[dict[str, Any], compare.Cohort]:
    cohort = compare.read_cohort(data.verified_records, "validation")
    output = reduced.ROOT if data.cohort else compare.OUTPUT
    run = compare.model_run(output / f"seed{seed}-validation.json", cohort, seed, data, receipt)
    return run, cohort


def _positive(value: str) -> float:
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=compare.SEEDS)
    parser.add_argument("stage", choices=("development", "validation", "calibrate", "calibrated"))
    parser.add_argument("--region-reviews", type=Path)
    parser.add_argument("--cohort-manifest", type=Path)
    parser.add_argument("--readiness", type=Path)
    parser.add_argument("--step", type=int, choices=compare.REDUCED_STEPS, default=compare.STEP,
                        help="checkpoint step (200 primary, 340 exploratory and reduced-only)")
    parser.add_argument("--max-wall-hours", type=_positive, default=1.0, help="per GPU invocation including model load")
    parser.add_argument("--max-generated-tokens", type=int, help="per GPU invocation before the next case")
    parser.add_argument("--gpu-hourly-usd", type=_positive, default=1.861)
    args = parser.parse_args()
    seed, stage, step = args.seed, args.stage, args.step
    if step != compare.STEP and (args.cohort_manifest is None or stage not in compare.SPLIT_COUNTS):
        parser.error("step 340 requires reduced development or validation evaluation")
    if stage != "calibrate" and os.environ.get("G1_GPU_APPROVED") != "1":
        parser.error("G1 GPU stages require separate owner approval (G1_GPU_APPROVED=1)")
    try:
        data = compare.load_data(args.region_reviews, cohort_manifest=args.cohort_manifest)
        output = compare.evaluation_output(bool(data.cohort), step)
        receipt_root = compare.evaluation_output(bool(data.cohort), compare.STEP)
        receipt = compare.check_receipt(args.readiness or receipt_root / "readiness.json", data)
        data = compare.bind_readiness(data, receipt)
        calibration = None
        bias = 0.0
        if stage in ("calibrate", "calibrated"):
            run, validation = _verified_greedy_validation(seed, data, receipt)
            chosen = choose_calibration(run, validation)
            calibration_file = output / f"seed{seed}-calibration.json"
            if stage == "calibrate":
                if calibration_file.exists() and json.loads(calibration_file.read_text(encoding="utf-8")) != chosen:
                    raise ValueError("a different calibration file exists; it is preserved")
                atomic_write_text(calibration_file, json.dumps(chosen, indent=2, sort_keys=True) + "\n")
                print(f"{calibration_file}: validation-only finding bias {chosen['bias']}")
                return 0
            raw = calibration_file.read_bytes()
            if json.loads(raw) != chosen:
                raise ValueError("calibration does not match the current verified validation artifact")
            bias = chosen["bias"]
            calibration = calibration_provenance(calibration_file, raw, chosen)

        split = "development" if stage == "calibrated" else stage
        mode = "calibrated" if stage == "calibrated" else "greedy"
        cohort = compare.read_cohort(data.verified_records, split)
        expected = receipt["cohorts"][split]
        if expected != {"source_sha256": cohort.source_sha256, "cases_sha256": case_set_sha256(cohort.cases)}:
            raise ValueError("evaluation cohort differs from the frozen readiness receipt")
        path = output / f"seed{seed}-{stage}.json"
        if path.exists():
            existing = compare.model_run(path, cohort, seed, data, receipt, mode, step=step)
            if existing.get("calibration") != calibration:
                raise ValueError("the completed artifact used a different calibration")
            print(f"{path} is complete and verified")
            return 0

        git = git_state()
        if not git["commit"] or git["dirty"] is not False:
            raise ValueError("G1 evaluation needs a clean, committed checkout")
        config = compare.config_for(seed, matched=bool(data.cohort))
        adapter, _ = compare._pinned_checkpoint(seed, data, step=step)
        settings = compare.generation_for(receipt, bias)
        runtime = RuntimeSettings()
        backend = G1Backend(config.model_id, config.revision, runtime, settings, adapter=adapter)
        if data.cohort:
            audit = receipt["token_audit"]
            backend.expected_stop_ids = audit["tokenizer"]["stop_ids"]
            backend.expected_decision_ids = audit["arms"]["g1"]["train"]["decision_token_ids"]
        backend.g1_provenance = compare.generated_provenance(seed, cohort, data, receipt, mode, step)
        limits = RunLimits(max_wall_seconds=args.max_wall_hours * 3600, max_generated_tokens=args.max_generated_tokens)
        checkpoint = EvalCheckpoint(path.with_suffix(".json.checkpoint"))
        progress = ProgressReporter("DSO1 G1", f"step {step} / seed {seed} / {stage}", len(cohort.cases), hourly_usd=args.gpu_hourly_usd)
        # Match the existing single-writer runner with an experiment-level lock for this artifact.
        import fcntl

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if path.exists():
                raise ValueError("another invocation already saved this artifact")
            result = run_quickeval(cohort.cases, backend, model_id=config.model_id, revision=config.revision,
                                   generation=settings, runtime=runtime, cases_path=str(cohort.path),
                                   prompt_version=contract.PROMPT_VERSION, calibration=calibration,
                                   checkpoint=checkpoint, progress=progress, stop=StopController(), limits=limits)
            write_artifact(path, result)
        print(f"{path}: {len(cohort.cases)} generated cases, invalid rate {result['metrics']['invalid_rate']:.1%}; checkpoint retained")
        return 0
    except EvaluationIncomplete as exc:
        print(f"{exc}. Rerun the same stage on the original environment.", file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except (OSError, ValueError, CheckpointError, RuntimeError, KeyError, TypeError) as exc:
        print(f"G1 evaluation refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
