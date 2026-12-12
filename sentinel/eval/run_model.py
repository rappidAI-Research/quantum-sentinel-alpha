"""Run QuickEval against one model and write a machine-readable run artifact.

Direct:   python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision <sha> \\
              --cases eval/sentinelbench/quickeval_v1.jsonl --output runs/eval/ornith15-9b.json
Baseline: python -m sentinel.eval.run_model --bakeoff configs/model/baseline_ornith15.yaml \\
              --candidate ornith15-9b --output runs/eval/ornith15-9b-baseline.json
Adapter:  add --adapter runs/train/<run>/adapter to evaluate a QLoRA adapter on the same base revision.
Calibrated decoding: add --calibration <calibration.json> (python -m sentinel.eval.decision_scores calibrate).
No GPU:   add --backend baseline to exercise the full path with the regex baseline.

The coding-regression suite executes model-generated code, only inside the container sandbox
(configs/eval/coding_sandbox.yaml, docs/CODING_SANDBOX.md). When the sandbox is unavailable the run
stops before the model is loaded. --skip-coding-regression evaluates security only and records the
coding regression as not_run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from sentinel.eval.backends import (
    DTYPES,
    KV_CACHE_MODES,
    QUANTIZATION_MODES,
    BaselineBackend,
    GenerationSettings,
    HFBackend,
    ModelBackend,
    RuntimeSettings,
)
from sentinel.eval.bakeoff import load_bakeoff
from sentinel.eval.coding_regression import SUITES, not_run
from sentinel.eval.io import PROJECT_ROOT, load_jsonl
from sentinel.eval.prompt import G0_PROMPT_VERSION, PROMPT_VERSION, PROMPTS
from sentinel.eval.checkpoint import CheckpointError, EvalCheckpoint, canonical_sha256
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE, EvaluationIncomplete, RunLimits, StopController
from sentinel.eval.progress import PROGRESS_MODES, ProgressReporter
from sentinel.eval.runner import check_adapter_prompt, evaluation_fingerprint, git_state, is_immutable_revision, run_quickeval, write_artifact
from sentinel.eval.sandbox import IsolationUnavailable

# Flags that would change the shared bake-off setup; rejected together with --bakeoff.
SHARED_SETUP_FLAGS = (
    "model", "cases", "device", "dtype", "quantization", "max_new_tokens", "coding_suite", "prompt_version", "finding_logit_bias", "calibration",
    "enable_thinking", "do_sample", "temperature", "top_p", "top_k", "generation_seed", "kv_cache",
)
# DSO1 zero-shot probe cases (decision_scores probe-cases) include training records: foundation only
PROBE_SOURCE_KIND = "zero_shot_probe"


def load_calibration(path: Path, model_id: str, revision: str | None, runtime: RuntimeSettings, adapter: Path | None) -> tuple[dict[str, Any], float]:
    """The calibrated finding bias for this exact model setup, and the provenance the artifact records."""
    from sentinel.eval.decision_scores import adapter_digest, check_calibration

    identity = None
    if adapter is not None and (adapter / "training_run.json").is_file():
        from sentinel.eval.backends import describe_adapter
        from sentinel.eval.v7_contract import semantic
        identity = describe_adapter(adapter, model_id, revision)
        if semantic(identity.get("training_run")):
            from sentinel.garden.v7_semantics import safe_local_path
            safe_local_path(path)
    raw = path.read_bytes()
    document = json.loads(raw)
    bias = check_calibration(
        document,
        model_id=model_id,
        revision=revision,
        quantization=runtime.quantization,
        dtype=runtime.dtype,
        adapter_weights_sha256=adapter_digest(adapter) if adapter else None,
    )
    if identity is not None:
        from sentinel.eval.v7_contract import check_calibration as check_semantic_calibration
        check_semantic_calibration(document, identity)
    provenance = {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "calibration_version": document["calibration_version"],
        "bias": bias,
        "max_fpr": document["max_fpr"],
        "cases": {k: document["cases"][k] for k in ("path", "sha256", "count", "kind")},
        **({"semantic_contract": document["semantic_contract"]} if "semantic_contract" in document else {}),
    }
    return provenance, bias


def current_gpu_name() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def reuse_problem(existing: dict[str, Any], fingerprint_sha256: str, git: dict[str, Any], backend_name: str) -> str | None:
    """Why an existing artifact does NOT stand for the requested run (None: it does). Besides the settings
    fingerprint it must come from the same, clean evaluation code in every session, and from the same GPU, so a
    rerun of an experiment never mixes finished variants of older code or hardware with new ones."""
    execution = existing.get("execution") or {}
    if execution.get("fingerprint_sha256") != fingerprint_sha256:
        return "it was made with other settings"
    states = execution.get("code_states") or [existing.get("git") or {}]
    if {s.get("commit") for s in states} != {git.get("commit")} or any(s.get("dirty") is not False for s in states):
        return f"it was made by other or uncommitted evaluation code (sessions at {sorted({str(s.get('commit'))[:12] for s in states})}, now {str(git.get('commit'))[:12]})"
    if git.get("dirty") is not False:
        return "the evaluation code now has uncommitted changes, so a reused result could not be combined with new ones"
    if backend_name == "hf" and (existing.get("runtime") or {}).get("gpu_name") != current_gpu_name():
        return f"it was made on {existing.get('runtime', {}).get('gpu_name')!r}, this machine has {current_gpu_name()!r}"
    return None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Quantum Sentinel QuickEval against a model.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bakeoff", type=Path, help="bake-off config; fixes cases, prompt and generation settings")
    parser.add_argument("--candidate", help="candidate name inside the bake-off config")
    parser.add_argument("--model", help="Hugging Face model ID (without --bakeoff)")
    parser.add_argument("--revision", help="immutable 40-character model commit SHA")
    parser.add_argument("--cases", type=Path, help="QuickEval case JSONL (without --bakeoff)")
    parser.add_argument("--backend", choices=("hf", "baseline"), default="hf")
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument("--quantization", choices=QUANTIZATION_MODES)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument(
        "--finding-logit-bias",
        type=float,
        help="diagnostic only: bias added to the finding decision token; such a run is not reportable (use --calibration)",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        help="calibrated decoding (Training Optimization v1): the file of `decision_scores calibrate --output`, made on the "
        "training validation split for exactly this model; its bias is applied and its provenance recorded",
    )
    # DSO1 X2' (docs/DSO1_AUDIT.md § 8): the foundation's reasoning mode and the vendor's sampling settings
    parser.add_argument("--enable-thinking", action="store_true", default=None, help="let the model reason in a <think> block before the JSON reply")
    parser.add_argument("--do-sample", action="store_true", default=None, help="sample instead of greedy decoding (with --temperature/--top-p/--top-k)")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--generation-seed", type=int, help="torch seed for sampled decoding (default 0)")
    parser.add_argument(
        "--kv-cache",
        choices=KV_CACHE_MODES,
        help="inference cache for generation (default auto: the model's own cache; off: slow exact reference, e.g. to "
        "reproduce artifacts made before the cache was enabled). Recorded in runtime.inference_cache",
    )
    # Execution (docs/EVAL_INFRASTRUCTURE.md): checkpoint/resume, progress, limits
    parser.add_argument("--checkpoint-dir", type=Path, help="where completed cases are persisted (default: <output>.checkpoint)")
    parser.add_argument("--no-checkpoint", action="store_true", help="do not persist cases (an interruption then loses the run)")
    parser.add_argument("--keep-checkpoint", action="store_true", help="keep the checkpoint after the artifact is written")
    parser.add_argument(
        "--allow-code-change-on-resume",
        action="store_true",
        help="resume a checkpoint started at another git commit (recorded; the artifact is then not reportable)",
    )
    parser.add_argument("--replace-existing", action="store_true", help="overwrite an existing --output that does not match this run")
    parser.add_argument("--progress", choices=PROGRESS_MODES, default="auto", help="live progress: tty block, one line per case, or off")
    parser.add_argument("--progress-title", default="QuickEval", help="experiment name shown in the progress display")
    parser.add_argument("--progress-variant", help="variant shown in the progress display (default: derived from the settings)")
    parser.add_argument("--heartbeat-seconds", type=float, default=60.0, help="line mode: a heartbeat line during long generations")
    parser.add_argument("--max-wall-hours", type=float, help="stop between cases after this many hours (resumable)")
    parser.add_argument("--max-generated-tokens", type=int, help="stop between cases after this many generated tokens in this session (resumable)")
    parser.add_argument("--gpu-hourly-usd", type=float, help="show elapsed and estimated cost at this GPU price")
    parser.add_argument("--limit", type=int, help="smoke test on the first N cases; never reportable")
    parser.add_argument("--allow-unpinned", action="store_true", help="permit a non-reportable run without a pinned revision")
    parser.add_argument(
        "--prompt-version",
        choices=sorted(PROMPTS),
        help=f"review prompt (default {PROMPT_VERSION}; quickeval-review-v1 only to reproduce older runs)",
    )
    parser.add_argument("--adapter", type=Path, help="evaluate a LoRA adapter (trained for exactly this model and revision)")
    parser.add_argument(
        "--coding-suite",
        choices=sorted(SUITES),
        help="also run a coding-regression suite (executes model-generated code in the container sandbox)",
    )
    parser.add_argument(
        "--skip-coding-regression",
        action="store_true",
        help="do not execute generated code (security evaluation only; coding regression is recorded as not_run)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    bakeoff_meta = None
    calibration = None
    if args.bakeoff:
        conflicting = [f"--{name.replace('_', '-')}" for name in SHARED_SETUP_FLAGS if getattr(args, name) is not None]
        if conflicting:
            parser.error(f"{', '.join(conflicting)} cannot be combined with --bakeoff; edit the shared config instead")
        if not args.candidate:
            parser.error("--candidate is required with --bakeoff")
        config = load_bakeoff(args.bakeoff)
        if args.candidate not in config.candidates:
            parser.error(f"unknown candidate {args.candidate!r}; choose from {sorted(config.candidates)}")
        candidate = config.candidates[args.candidate]
        if args.revision and candidate.revision and args.revision != candidate.revision:
            parser.error(f"--revision {args.revision} contradicts the pinned config revision {candidate.revision}")
        model_id, revision = candidate.model_id, args.revision or candidate.revision
        cases_path, generation, runtime = config.cases, config.generation, candidate.runtime
        coding_suite_name = config.coding_suite
        prompt_version = config.prompt_version
        bakeoff_meta = {
            "id": config.bakeoff_id,
            "candidate": candidate.name,
            "config_sha256": config.sha256,
            "runtime_override_reason": candidate.override_reason,
        }
    else:
        if args.backend == "hf" and not args.model:
            parser.error("--model is required")
        if not args.cases:
            parser.error("--cases is required")
        model_id = args.model or "baseline/regex"
        revision = args.revision
        cases_path = args.cases
        coding_suite_name = args.coding_suite
        prompt_version = args.prompt_version or PROMPT_VERSION
        runtime = RuntimeSettings(
            **{key: value for key in ("device", "dtype", "quantization", "kv_cache") if (value := getattr(args, key)) is not None}
        )
        bias = args.finding_logit_bias
        if args.calibration:
            if bias is not None:
                parser.error("--finding-logit-bias contradicts --calibration (the calibration file carries the bias)")
            try:
                calibration, bias = load_calibration(args.calibration, model_id, revision, runtime, args.adapter)
            except (OSError, ValueError, KeyError) as exc:
                parser.error(f"--calibration: {exc}")
        sampling = {
            key: value
            for key, value in (
                ("enable_thinking", args.enable_thinking),
                ("do_sample", args.do_sample),
                ("temperature", args.temperature),
                ("top_p", args.top_p),
                ("top_k", args.top_k),
                ("seed", args.generation_seed),
            )
            if value is not None
        }
        try:
            generation = GenerationSettings(
                **({"max_new_tokens": args.max_new_tokens} if args.max_new_tokens else {}),
                **({"finding_logit_bias": bias} if bias else {}),
                **sampling,
            )
        except ValueError as exc:
            parser.error(str(exc))

    if args.adapter and args.backend != "hf":
        parser.error("--adapter needs the hf backend")
    if prompt_version == G0_PROMPT_VERSION:
        parser.error("use the provenance-bound G0 evaluator for the evidence-ablation contract")
    if args.backend == "baseline":
        model_id, revision = "baseline/regex", None
    elif not is_immutable_revision(revision) and not args.allow_unpinned:
        parser.error("a real model run requires --revision <40-char commit SHA> (or --allow-unpinned for a non-reportable smoke run)")

    semantic_identity = None
    from sentinel.eval.v7_contract import semantic_adapter_hint
    semantic_hint = semantic_adapter_hint(args.adapter)
    if semantic_hint:
        from sentinel.garden.v7_semantics import safe_local_path
        safe_local_path(cases_path)
        safe_local_path(args.output)
        if args.checkpoint_dir:
            safe_local_path(args.checkpoint_dir)
        if args.replace_existing:
            parser.error("semantic evaluation artifacts cannot be replaced")
    cases = load_jsonl(cases_path)
    if args.adapter and any(case.get("source_kind") == PROBE_SOURCE_KIND for case in cases):
        parser.error("zero-shot probe cases include training records: evaluate the foundation on them, never an adapter")
    if semantic_hint:
        from sentinel.eval.backends import describe_adapter
        from sentinel.eval.v7_contract import verify_score_inputs
        from sentinel.eval.decision_scores import refuse_protected_cases
        refuse_protected_cases(cases)
        try:
            semantic_identity = describe_adapter(args.adapter, model_id, revision)
        except ValueError as exc:
            parser.error(str(exc))
        verify_score_inputs([semantic_identity], cases, None, validation=all(c.get("source_kind") == "calibration" for c in cases))
    full_case_set = args.limit is None or args.limit >= len(cases)
    if args.limit is not None:
        cases = cases[: args.limit]

    if args.skip_coding_regression and args.coding_suite:
        parser.error("--skip-coding-regression contradicts --coding-suite")
    backend: ModelBackend
    if args.backend == "baseline":
        backend = BaselineBackend()
    else:
        try:
            backend = HFBackend(model_id, revision, runtime, generation, adapter=args.adapter)
        except ValueError as exc:
            parser.error(str(exc))
    # Cheap identity checks first (adapter base model, revision and prompt; no model is loaded), so a
    # wrong adapter gets its precise error whether or not the sandbox is available. Then the sandbox
    # preflight, still before the model is loaded.
    try:
        check_adapter_prompt(backend, prompt_version)
    except ValueError as exc:
        parser.error(str(exc))

    coding_suite = None
    coding_skipped = None
    if coding_suite_name and args.skip_coding_regression:
        coding_skipped = not_run(f"{coding_suite_name} skipped with --skip-coding-regression (no generated code executed)")
    elif coding_suite_name:
        coding_suite = SUITES[coding_suite_name]()
        try:
            coding_suite.preflight()  # fail closed before the model is loaded
        except IsolationUnavailable as exc:
            print(
                f"error: coding regression needs the container sandbox and it is unavailable: {exc}\n"
                "Prepare the host (docs/CODING_SANDBOX.md) or rerun with --skip-coding-regression.",
                file=sys.stderr,
            )
            return 3

    try:
        display_path = str(cases_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        display_path = str(cases_path)

    # An existing artifact either IS this run (then nothing is generated again) or is refused: results made with
    # other settings, code or kernels are never silently reused or overwritten.
    fingerprint = evaluation_fingerprint(
        cases, backend, model_id=model_id, revision=revision, generation=generation, runtime=runtime,
        prompt_version=prompt_version, calibration=calibration, coding_suite=getattr(coding_suite, "name", None),  # as run_quickeval
    )
    if args.output.exists() and not args.replace_existing:
        try:
            existing = json.loads(args.output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
        recorded = (existing.get("execution") or {}).get("fingerprint_sha256")
        mismatch = reuse_problem(existing, canonical_sha256(fingerprint), git_state(), backend.name)
        if mismatch is None:
            print(f"{args.output} is already complete for exactly these settings, code and GPU; nothing to do")
            return 0
        why = "it was written before checkpointed execution (no fingerprint)" if recorded is None else mismatch
        print(
            f"error: {args.output} exists and {why}. It is kept as it is. Move it to a history folder to run again, e.g.\n"
            f"  mkdir -p {args.output.parent}/history && mv {args.output} {args.output.parent}/history/\n"
            "or pass --replace-existing.",
            file=sys.stderr,
        )
        return 4

    checkpoint = None if args.no_checkpoint else EvalCheckpoint(args.checkpoint_dir or args.output.with_name(args.output.name + ".checkpoint"))
    variant = args.progress_variant or " | ".join(
        (
            "adapter " + args.adapter.name if args.adapter else "foundation",
            ("thinking" if generation.enable_thinking else "non-thinking") + " / " + ("sampled" if generation.do_sample else "greedy"),
        )
    )
    progress = None if args.progress == "off" else ProgressReporter(
        args.progress_title, variant, len(cases), mode=args.progress, heartbeat_seconds=args.heartbeat_seconds, hourly_usd=args.gpu_hourly_usd
    )
    try:
        limits = RunLimits(
            max_wall_seconds=args.max_wall_hours * 3600 if args.max_wall_hours is not None else None,
            max_generated_tokens=args.max_generated_tokens,
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        artifact = run_quickeval(
            cases,
            backend,
            model_id=model_id,
            revision=revision,
            generation=generation,
            runtime=runtime,
            cases_path=display_path,
            full_case_set=full_case_set,
            bakeoff=bakeoff_meta,
            coding_suite=coding_suite,
            coding_not_run=coding_skipped,
            prompt_version=prompt_version,
            calibration=calibration,
            checkpoint=checkpoint,
            progress=progress,
            stop=StopController(),
            limits=limits,
            allow_code_change=args.allow_code_change_on_resume,
        )
    except CheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    except EvaluationIncomplete as exc:
        print(f"{exc}\nNo artifact was written. Run the same command again to resume.", file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    if semantic_identity:
        from sentinel.garden.v7_review import publish_private_json
        args.output.parent.mkdir(parents=True, exist_ok=True)
        publish_private_json(artifact, args.output)
    else:
        write_artifact(args.output, artifact)
    if checkpoint is not None and not args.keep_checkpoint:
        checkpoint.remove()

    metrics = artifact["metrics"]
    print(f"wrote {args.output} ({artifact['cases']['count']} cases, reportable={artifact['reportable']})")
    for blocker in artifact["reportable_blockers"]:
        print(f"  not reportable: {blocker}", file=sys.stderr)
    print(
        f"precision={metrics['precision']:.3f} fpr={metrics['false_positive_rate']:.3f} "
        f"recall={metrics['recall']:.3f} invalid_rate={metrics['invalid_rate']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
