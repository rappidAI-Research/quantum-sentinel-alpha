"""Shared QuickEval run path: identical prompt, parser and scorer for every backend."""

from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from sentinel.eval import g1_contract
from sentinel.eval.backends import GenerationSettings, ModelBackend, RuntimeSettings
from sentinel.eval.coding_regression import CodingRegressionSuite, not_run
from sentinel.eval.io import PROJECT_ROOT, case_set_sha256, case_set_summary, validate_cases, validate_predictions
from sentinel.eval.metrics import SCORER_VERSION, score
from sentinel.eval.parse import G0_PARSER_VERSION, PARSER_VERSION, parse_model_output, parse_region_output
from sentinel.eval.prompt import G0_PROMPT_VERSION, PROMPT_VERSION, build_messages, prompt_sha256, system_prompt

ARTIFACT_VERSION = "1.0"
ARTIFACT_KIND = "quantum-sentinel-alpha.quickeval-run"
RUN_SCHEMA_PATH = PROJECT_ROOT / "data" / "schemas" / "eval_run.schema.json"
IMMUTABLE_REVISION = re.compile(r"^[0-9a-f]{40}$")
MAX_STORED_OUTPUT_CHARS = 4000


def _is_floating_dtype(name: str) -> bool:
    return name == "bfloat16" or name.startswith("float")


def is_immutable_revision(revision: str | None) -> bool:
    return bool(revision and IMMUTABLE_REVISION.match(revision))


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def calibration_problem(artifact: dict[str, Any]) -> str | None:
    """None for plain greedy decoding, or for a finding bias that comes with matching calibration provenance
    (chosen on the training validation split, `run_model --calibration`); otherwise what is wrong. A
    calibration whose bias is 0.0 is valid: it is greedy decoding, recorded as calibrated."""
    bias = artifact["generation"].get("finding_logit_bias", 0.0)
    calibration = artifact.get("calibration")
    from sentinel.eval.v7_contract import check_calibration, semantic
    adapter = (artifact.get("model") or {}).get("adapter") or {}
    if calibration and semantic(adapter.get("training_run")):
        try:
            check_calibration(calibration, adapter)
        except ValueError as exc:
            return str(exc)
    if not bias and not calibration:
        return None
    if not calibration or calibration.get("bias") != bias or (calibration.get("cases") or {}).get("kind") != "calibration":
        # a hand-picked bias could have been tuned on the evaluated set itself
        return f"finding_logit_bias {bias} without a matching calibration on the training validation split"
    return None


def decoding_policy(generation: dict[str, Any]) -> dict[str, Any]:
    """Generation settings without the calibrated finding bias, which is checked through its provenance."""
    return {key: value for key, value in generation.items() if key != "finding_logit_bias"}


def reportability_blockers(artifact: dict[str, Any], full_case_set: bool) -> list[str]:
    blockers: list[str] = []
    model = artifact["model"]
    problem = calibration_problem(artifact)
    if problem:
        blockers.append(f"{problem} (diagnostic run)")
    if model["backend"] != "hf":
        blockers.append(f"backend {model['backend']!r} is not a real model")
    if not is_immutable_revision(model["revision"]):
        blockers.append("model revision is not an immutable 40-character commit SHA")
    resolved = artifact["runtime"].get("resolved_revision")
    if model["backend"] == "hf" and not resolved:
        blockers.append("the loaded model revision could not be confirmed")
    elif resolved and model["revision"] and resolved != model["revision"]:
        blockers.append(f"loaded revision {resolved} differs from requested {model['revision']}")
    if model["backend"] == "hf":
        runtime = artifact["runtime"]
        requested, loaded = runtime["dtype"], runtime.get("loaded_dtype")
        if loaded != requested:
            blockers.append(f"loaded model dtype {loaded} differs from requested {requested}")
        has_adapter = bool(model.get("adapter"))
        if has_adapter:
            # The adapter's own parameters are checked by identity against the adapter file; they never
            # relax the foundation check below.
            verification = runtime.get("adapter_verification")
            if not isinstance(verification, dict):
                blockers.append("adapter parameters were not verified against the adapter file")
            elif not verification.get("ok"):
                details = {
                    key: verification.get(key)
                    for key in ("missing", "unexpected", "shape_mismatches", "dtype_mismatches", "expected_parameters", "loaded_parameters")
                    if verification.get(key)
                }
                blockers.append(f"loaded adapter parameters do not match the adapter file: {details}")
        if runtime.get("quantization") == "none":
            # Foundation parameters only: with an adapter, the combined `parameter_dtypes` is not used.
            parameter_dtypes = runtime.get("foundation_parameter_dtypes")
            if parameter_dtypes is None and not has_adapter:
                parameter_dtypes = runtime.get("parameter_dtypes")  # artifacts written before the split
            if not isinstance(parameter_dtypes, dict) or not parameter_dtypes:
                blockers.append("loaded foundation parameter dtypes could not be confirmed")
            else:
                unexpected = sorted(
                    dtype
                    for dtype, count in parameter_dtypes.items()
                    if count and _is_floating_dtype(dtype) and dtype != requested
                )
                if unexpected:
                    blockers.append(
                        f"loaded foundation has unexpected floating parameter dtypes {unexpected}; requested {requested}"
                    )
    if not full_case_set:
        blockers.append("run used a subset of the case file (--limit)")
    if (artifact.get("research") or {}).get("stage") == "pilot":
        blockers.append("representative pilot for generation reliability, not a full research result")
    if (artifact.get("execution") or {}).get("resumed_across_code_commits"):
        blockers.append("run was resumed across different code commits (--allow-code-change-on-resume)")
    if (artifact.get("execution") or {}).get("earlier_session_with_uncommitted_code"):
        blockers.append("an earlier session of this run used uncommitted (or unknown) evaluation code")
    git = artifact["git"]
    if not git["commit"]:
        blockers.append("git commit of the evaluation code is unknown")
    elif git["dirty"]:
        blockers.append("evaluation code has uncommitted changes")
    return blockers


def validate_run_artifact(artifact: dict[str, Any]) -> None:
    with RUN_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    Draft202012Validator(schema).validate(artifact)
    budget = artifact["generation"].get("region_first_budget")
    if budget:
        settings = g1_contract.GenerationBudget(**budget)
        if (settings.total != artifact["generation"]["max_new_tokens"]
                or artifact["contract"]["prompt_version"] != g1_contract.PROMPT_VERSION
                or artifact["generation"]["do_sample"] or artifact["generation"]["enable_thinking"]
                or artifact["generation"].get("controlled_reasoning")):
            raise ValueError("artifact generation does not match its G1 phase budget")
    for row in artifact["predictions"]:
        trace = row.get("region_first")
        if trace is None:
            if budget:
                raise ValueError("G1 budgeted prediction lacks phase counts")
            continue
        region_limit = budget["region_tokens"] if budget else g1_contract.REGION_TOKEN_LIMIT
        answer_limit = budget["answer_tokens"] if budget else g1_contract.ANSWER_TOKEN_LIMIT
        if trace["region_tokens"] > region_limit or trace["answer_tokens"] > answer_limit:
            raise ValueError("prediction exceeds its recorded G1 phase budget")
        if budget and (row["prompt_tokens"] is None or row["prompt_tokens"] + settings.total > settings.context_tokens
                       or row["generated_tokens"] != trace["region_tokens"] + trace["answer_tokens"]):
            raise ValueError("prediction has inconsistent G1 token accounting")


def check_adapter_prompt(backend: ModelBackend, prompt_version: str) -> None:
    """An unknown prompt or an adapter trained with another prompt fails before any model work."""
    system_prompt(prompt_version)
    adapter_prompt = (getattr(backend, "adapter_info", None) or {}).get("training_run") or {}
    if prompt_version == g1_contract.PROMPT_VERSION:
        if not getattr(backend, "region_first", False) or adapter_prompt.get("prompt_version") != prompt_version:
            raise ValueError("G1 needs the dedicated region-first backend and a verified G1 adapter")
    if prompt_version == G0_PROMPT_VERSION:
        from sentinel.train.config import G0_LAYER
        if (adapter_prompt.get("prompt_version") != prompt_version
                or (adapter_prompt.get("supervision_layer") or {}).get("layer") != G0_LAYER):
            raise ValueError("G0 needs a verified evidence-ablation adapter")
    if adapter_prompt.get("prompt_version") not in (None, prompt_version):
        raise ValueError(
            f"adapter was trained with prompt {adapter_prompt['prompt_version']!r}; evaluate it with the same prompt, not {prompt_version!r}"
        )


def _parser_version(prompt_version: str) -> str:
    if prompt_version == G0_PROMPT_VERSION:
        return G0_PARSER_VERSION
    return g1_contract.PARSER_VERSION if prompt_version == g1_contract.PROMPT_VERSION else PARSER_VERSION


EXECUTION_PROTOCOL_VERSION = "1"


def evaluation_fingerprint(
    cases: list[dict[str, Any]],
    backend: ModelBackend,
    *,
    model_id: str,
    revision: str | None,
    generation: GenerationSettings,
    runtime: RuntimeSettings,
    prompt_version: str,
    calibration: dict[str, Any] | None,
    coding_suite: str | None,
    research: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything that must be identical for cases of two sessions to belong to one run (checkpoint resume) or for
    an existing artifact to stand for the requested run. The case file's path is not part of it (its content is)."""
    from sentinel.eval.backends import package_versions
    from sentinel.eval.checkpoint import CHECKPOINT_VERSION
    from sentinel.train.config import SEMANTIC_LAYER

    adapter = getattr(backend, "adapter_info", None) or {}
    semantic = ((adapter.get("training_run") or {}).get("supervision_layer") or {}).get("layer") == SEMANTIC_LAYER
    return {
        "execution_protocol_version": EXECUTION_PROTOCOL_VERSION,
        "checkpoint_version": CHECKPOINT_VERSION,
        "artifact_version": ARTIFACT_VERSION,
        "model": {
            "id": model_id,
            "revision": revision,
            "backend": backend.name,
            "adapter_weights_sha256": adapter.get("weights_sha256"),
            "adapter_config_sha256": adapter.get("config_sha256"),
            # Version-scoped addition: historical E2/G1 fingerprints stay exact.
            **({"adapter_training_run_sha256": adapter["training_run_sha256"]}
               if (semantic or prompt_version == G0_PROMPT_VERSION) and adapter.get("training_run_sha256") else {}),
        },
        "cases": {"sha256": case_set_sha256(cases), "count": len(cases)},
        "contract": {"prompt_version": prompt_version, "prompt_sha256": prompt_sha256(prompt_version), "parser_version": _parser_version(prompt_version), "scorer_version": SCORER_VERSION},
        "generation": generation.as_dict(),
        "runtime": runtime.as_dict(),
        "calibration": calibration,
        "coding_suite": coding_suite,
        "packages": package_versions() if backend.name == "hf" else None,
        **({"research": research} if research is not None else {}),
        **({"g1": backend.g1_provenance} if prompt_version == g1_contract.PROMPT_VERSION else {}),
    }


def execution_environment(backend: ModelBackend) -> dict[str, Any]:
    """What only the loaded backend knows and a resumed session must reproduce: GPU, CUDA, kernels, cache, and the
    verified identity of the loaded model (revision proven from the files, adapter parameters, loaded dtype). A
    session whose verification failed and a later one whose verification passed are different environments, so
    cases of an unverified model never end up in a reportable artifact."""
    described = backend.describe()
    cache = described.get("inference_cache") or {}
    adapter = described.get("adapter_verification")
    return {
        "verified_revision": described.get("resolved_revision"),
        "loaded_dtype": described.get("loaded_dtype"),
        "adapter_verified": adapter.get("ok") if isinstance(adapter, dict) else None,
        "gpu_name": described.get("gpu_name"),
        "cuda_version": described.get("cuda_version"),
        "kernel_implementations": described.get("kernel_implementations"),
        "inference_cache_enabled": cache.get("enabled"),
        "cache_implementation": cache.get("cache_implementation"),
    }


class _GuardedBackend:
    """The backend as the coding-regression suite sees it: `before()` runs before every generation (it raises to
    stop the run between tasks) and `after(result, seconds)` after it (accounting; it raises on an interrupted
    generation, so a partial answer is never scored). Everything else is the wrapped backend."""

    def __init__(self, backend: ModelBackend, before: Any, after: Any) -> None:
        self._backend, self._before, self._after = backend, before, after

    def generate(self, messages: list[dict[str, str]]) -> Any:
        self._before()
        start = time.perf_counter()
        result = self._backend.generate(messages)
        self._after(result, time.perf_counter() - start)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)


def run_quickeval(
    cases: list[dict[str, Any]],
    backend: ModelBackend,
    *,
    model_id: str,
    revision: str | None,
    generation: GenerationSettings,
    runtime: RuntimeSettings,
    cases_path: str,
    full_case_set: bool = True,
    bakeoff: dict[str, Any] | None = None,
    coding_suite: CodingRegressionSuite | None = None,
    coding_not_run: dict[str, Any] | None = None,
    prompt_version: str = PROMPT_VERSION,
    calibration: dict[str, Any] | None = None,
    checkpoint: Any = None,
    progress: Any = None,
    stop: Any = None,
    limits: Any = None,
    allow_code_change: bool = False,
    research: Any = None,
) -> dict[str, Any]:
    """Generate, parse and score every case; return the validated run artifact.

    With `checkpoint` (sentinel.eval.checkpoint.EvalCheckpoint) every completed case is persisted before the next
    one starts, and the cases of earlier sessions with the same fingerprint are reused instead of generated again.
    `stop` (execution.StopController) and `limits` (execution.RunLimits) end a run between cases; such a run raises
    execution.EvaluationIncomplete and produces no artifact. Sampled decoding reseeds before every case
    (generation.seed_protocol), so a resumed run draws the same random numbers as an uninterrupted one."""
    from sentinel.eval.backends import case_seed
    from sentinel.eval.execution import EvaluationIncomplete, RunLimits, StopController

    validate_cases(cases)
    ids = [case["case_id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("the case set contains duplicate case_ids")
    check_adapter_prompt(backend, prompt_version)
    from sentinel.eval.v7_contract import settings, semantic, check_calibration
    adapter = getattr(backend, "adapter_info", None) or {}
    is_semantic = semantic(adapter.get("training_run"))
    g0 = prompt_version == G0_PROMPT_VERSION
    settings(adapter.get("training_run"), generation, runtime)
    if is_semantic:
        if calibration is not None:
            check_calibration(calibration, adapter)
        elif generation.finding_logit_bias:
            raise ValueError("semantic finding bias requires its bound validation calibration")
    if coding_suite is not None:
        coding_suite.preflight()  # fail closed before any generation when isolation is missing
    if generation.do_sample and not hasattr(backend, "reseed"):
        raise ValueError(f"backend {backend.name!r} cannot be reseeded per case; sampled decoding needs it")
    stop = stop or StopController()
    limits = limits or RunLimits()
    git = git_state()
    fingerprint = evaluation_fingerprint(
        cases, backend, model_id=model_id, revision=revision, generation=generation, runtime=runtime,
        prompt_version=prompt_version, calibration=calibration, coding_suite=getattr(coding_suite, "name", None),
        research=research.metadata if research is not None else None,
    )
    completed: dict[str, dict[str, Any]] = {}
    if checkpoint is not None:
        completed = checkpoint.open(fingerprint, cases, git, allow_code_change)  # before the model loads
    if research is not None:
        research.restore(list(completed.values()))
        if (reason := research.futility()) and len(completed) < len(cases):
            raise EvaluationIncomplete(reason, len(completed), len(cases), str(checkpoint.directory) if checkpoint else None)
    started_at = datetime.now(timezone.utc)
    session_start = time.perf_counter()

    load_start = time.perf_counter()
    backend.load()
    if research is not None:
        research.ready(backend)
    load_seconds = time.perf_counter() - load_start
    environment = execution_environment(backend)
    if checkpoint is not None:
        checkpoint.check_environment(environment)
    if hasattr(backend, "set_abort_check"):
        backend.set_abort_check(stop.abort_requested)
    if progress is not None and hasattr(backend, "set_token_callback"):
        backend.set_token_callback(progress.heartbeat)

    records: list[dict[str, Any] | None] = [completed.get(case_id) for case_id in ids]
    resumed = sum(1 for record in records if record is not None)
    session = {
        "started_at": started_at.isoformat(),
        "git_commit": git["commit"],
        "model_load_seconds": load_seconds,
        "resumed_cases": resumed,
        "cases_generated": 0,
        "generated_tokens": 0,
        "generation_seconds": 0.0,
        "coding_tasks_generated": 0,
        "coding_generated_tokens": 0,
        "coding_seconds": 0.0,
        "limits": limits.as_dict(),
        "stopped": None,
    }
    if progress is not None:
        progress.start(resumed, sum(1 for r in records if r is not None and r["prediction"]["decision"] == "invalid"), checkpoint is not None)

    def finish_session(reason: str | None) -> None:
        session["stopped"] = reason
        session["wall_seconds"] = time.perf_counter() - session_start
        session["peak_vram_gib"] = backend.peak_vram_gib()
        if checkpoint is not None:
            checkpoint.append_session(session)

    def notify(message: str) -> None:
        if progress is not None:
            progress.note(message)

    def close_progress(status: str) -> None:
        if progress is not None:
            progress.finish(status)
            if checkpoint is not None:
                checkpoint.write_progress(progress.snapshot())  # the last state stays readable after a stop

    with stop.signals(notify):
        for index, case in enumerate(cases):
            if records[index] is not None:
                continue
            mean = session["generation_seconds"] / session["cases_generated"] if session["cases_generated"] else None
            reason = stop.reason or limits.exceeded(time.perf_counter() - session_start, session["generated_tokens"], mean)
            if not reason and research is not None:
                reason = research.futility()
            if reason:
                done = sum(1 for r in records if r is not None)
                finish_session(reason)
                close_progress(f"stopped: {reason}")
                raise EvaluationIncomplete(reason, done, len(cases), str(checkpoint.directory) if checkpoint is not None else None)
            if generation.do_sample:
                backend.reseed(case_seed(generation.seed, case["case_id"], generation.seed_protocol))
            if progress is not None:
                progress.case_started(index + 1)
            case_start = time.perf_counter()
            result = backend.generate(build_messages(case, prompt_version))
            latency = time.perf_counter() - case_start
            if result.interrupted or stop.abort:  # a partial reply is never recorded
                done = sum(1 for r in records if r is not None)
                finish_session(stop.reason or "interrupted")
                close_progress(f"stopped: {stop.reason or 'interrupted'} (the unfinished case is generated again on resume)")
                raise EvaluationIncomplete(stop.reason or "interrupted", done, len(cases), str(checkpoint.directory) if checkpoint is not None else None)
            outcome = getattr(result, "reasoning", None)
            region_trace = getattr(result, "region_generation", None)
            if prompt_version == g1_contract.PROMPT_VERSION:
                if region_trace is None:
                    raise RuntimeError("region-first backend did not record generation provenance")
                parsed = parse_region_output(result.text, case, generation_error=region_trace["failure"])
                if region_trace["logprob"] is not None:
                    try:
                        g1_contract.checked_regions(region_trace["ranges"], len(case["code"].splitlines()))
                    except ValueError as exc:
                        region_trace = {**region_trace, "logprob": None, "missing_score_reason": str(exc)}
            elif outcome is not None:
                parsed = parse_model_output(result.text, case, final_only=True, generation_error=outcome["failure"])
            else:
                parsed = parse_model_output(result.text, case, evidence_ablated=g0)
            record = {
                "case_id": case["case_id"],
                "expected_decision": case["expected_decision"],
                "prediction": parsed.prediction,
                "evidence": parsed.evidence,
                "output": (result.text if is_semantic or g0 else parsed.visible_output if generation.region_first_budget
                           else parsed.visible_output[:MAX_STORED_OUTPUT_CHARS]),
                "latency_seconds": latency,
                "generated_tokens": result.generated_tokens,
                "prompt_tokens": result.prompt_tokens,
            }
            if outcome is not None:
                record["reasoning"] = outcome
            if region_trace is not None:
                record["region_first"] = {
                    **region_trace,
                    "parsed_region": g1_contract.region_objects(parsed.region) if parsed.region else None,
                }
            if research is not None or is_semantic or g0:
                record["generation_status"] = {
                    "stopped": result.stopped is True,
                    "budget_exhausted": (outcome["reasoning_budget_exhausted"] or outcome["final_budget_exhausted"]
                                         if outcome is not None else
                                         result.stopped is False and result.generated_tokens == generation.max_new_tokens),
                }
            if checkpoint is not None:
                checkpoint.append(index, record)
            records[index] = record
            if research is not None:
                research.record(record)
            session["cases_generated"] += 1
            session["generation_seconds"] += latency
            session["generated_tokens"] += result.generated_tokens or 0
            if progress is not None:
                progress.case_finished(latency, result.generated_tokens, parsed.prediction["decision"] == "invalid", checkpoint is not None)
                if checkpoint is not None:
                    checkpoint.write_progress(progress.snapshot())

        final: list[dict[str, Any]] = [r for r in records if r is not None]
        assert len(final) == len(cases)
        predictions = [record["prediction"] for record in final]
        validate_predictions(predictions)
        metrics = score(cases, predictions).as_dict()

        if coding_suite is not None:
            # The session stays open through the coding regression: stop requests and the invocation's limits are
            # checked before every coding task and its generation counts toward the token budget. Coding answers
            # are not checkpointed; a run stopped here resumes with every security case restored and runs the
            # coding regression again in full (same seed, so the same draws).
            def coding_stopped(reason: str) -> EvaluationIncomplete:
                finish_session(f"{reason} (during the coding regression)")
                close_progress(f"stopped: {reason} during the coding regression (it runs again in full on resume; all security cases are kept)")
                return EvaluationIncomplete(f"{reason} during the coding regression", len(cases), len(cases), str(checkpoint.directory) if checkpoint is not None else None)

            def before_coding_task() -> None:
                done = session["coding_tasks_generated"]
                mean = session["coding_seconds"] / done if done else None
                reason = stop.reason or limits.exceeded(time.perf_counter() - session_start, session["generated_tokens"], mean)
                if reason:
                    raise coding_stopped(reason)

            def after_coding_task(result: Any, seconds: float) -> None:
                if result.interrupted or stop.abort:  # a partial answer is never scored
                    raise coding_stopped(stop.reason or "interrupted")
                session["coding_tasks_generated"] += 1
                session["coding_seconds"] += seconds
                session["coding_generated_tokens"] += result.generated_tokens or 0
                session["generated_tokens"] += result.generated_tokens or 0

            if generation.do_sample:
                # its own seed: coding answers must not depend on whether the security cases were generated or restored
                backend.reseed(case_seed(generation.seed, f"coding-regression:{getattr(coding_suite, 'name', '')}", generation.seed_protocol))
            notify(f"coding regression {getattr(coding_suite, 'name', '')}: all security cases are complete")
            coding = coding_suite.run(_GuardedBackend(backend, before_coding_task, after_coding_task)).as_dict()
        else:
            coding = coding_not_run or not_run()
    finish_session(None)
    close_progress("complete")

    sessions = (checkpoint.sessions() if checkpoint is not None else []) or [session]
    generation_seconds = sum(float(r["latency_seconds"]) for r in final)
    token_counts = [r["generated_tokens"] for r in final]
    generated_tokens = None if any(t is None for t in token_counts) else sum(token_counts)
    peaks = [s.get("peak_vram_gib") for s in sessions if s.get("peak_vram_gib") is not None]
    # code provenance of every session, recorded when it opened the checkpoint (so a crashed session counts too)
    code_states = checkpoint.code_states() if checkpoint is not None else [{"commit": git["commit"], "dirty": git["dirty"]}]
    commits = {state.get("commit") for state in code_states}
    created_at = (checkpoint.manifest or {}).get("created_at") if checkpoint is not None else None
    artifact: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "kind": ARTIFACT_KIND,
        "created_at": created_at or started_at.isoformat(),
        "reportable": False,
        "reportable_blockers": [],
        "git": git,
        "model": {
            "id": model_id,
            "revision": revision,
            "backend": backend.name,
            **({"adapter": backend.adapter_info} if getattr(backend, "adapter_info", None) else {}),
        },
        "runtime": {**runtime.as_dict(), **backend.describe()},
        "generation": generation.as_dict(),
        "contract": {
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_sha256(prompt_version),
            "parser_version": _parser_version(prompt_version),
            "scorer_version": SCORER_VERSION,
        },
        "cases": {"path": cases_path, "sha256": case_set_sha256(cases), **case_set_summary(cases)},
        "bakeoff": bakeoff,
        "metrics": metrics,
        "efficiency": {
            "model_load_seconds": sum(float(s.get("model_load_seconds") or 0.0) for s in sessions),
            "total_eval_seconds": generation_seconds,
            "mean_case_latency_seconds": generation_seconds / len(cases) if cases else None,
            "generated_tokens": generated_tokens,
            "tokens_per_second": (
                generated_tokens / generation_seconds if generated_tokens and generation_seconds > 0 else None
            ),
            "peak_vram_gib": max(peaks) if peaks else backend.peak_vram_gib(),
        },
        "coding_regression": coding,
        "predictions": final,
        "execution": {
            "protocol_version": EXECUTION_PROTOCOL_VERSION,
            "fingerprint_sha256": _fingerprint_sha256(fingerprint),
            "fingerprint": fingerprint,
            "environment": environment,
            "sessions": sessions,
            "resumed_cases": resumed,  # cases of earlier sessions reused by the session that completed the run
            "resumed_across_code_commits": len(commits) > 1,
            "code_states": code_states,
            "earlier_session_with_uncommitted_code": any(state.get("dirty") is not False for state in code_states[:-1]),
        },
    }
    if calibration is not None:
        artifact["calibration"] = calibration
    if research is not None:
        artifact["research"] = research.metadata
    blockers = reportability_blockers(artifact, full_case_set)
    artifact["reportable"] = not blockers
    artifact["reportable_blockers"] = blockers
    validate_run_artifact(artifact)
    return artifact


def _fingerprint_sha256(fingerprint: dict[str, Any]) -> str:
    from sentinel.eval.checkpoint import canonical_sha256

    return canonical_sha256(fingerprint)


def write_artifact(path: Path, artifact: dict[str, Any]) -> None:
    """Atomic: the artifact exists completely or not at all (a run is complete exactly when it exists)."""
    from sentinel.eval.checkpoint import atomic_write_text

    atomic_write_text(path, json.dumps(artifact, indent=2, sort_keys=True) + "\n")


def load_artifact(path: Path) -> dict[str, Any]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    validate_run_artifact(artifact)
    return artifact
