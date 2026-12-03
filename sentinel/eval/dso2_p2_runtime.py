"""Separately approved P2 scoring: one immutable plan, one two-hour budget.

This module imports no tensor library at import time. CPU replay never constructs
a model. Inference reuses the original E2 teacher-forced scorer unchanged.
"""
from __future__ import annotations

import math
import os
import signal
import sys
import time

from sentinel.eval import dso2, dso2_analysis as analysis, g1_compatibility
from sentinel.eval.backends import GenerationSettings, RuntimeSettings
from sentinel.eval.checkpoint import EvalCheckpoint, canonical_sha256
from sentinel.eval.decision_scores import DECISIONS, HFDecisionScorer
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE, StopController
from sentinel.eval.g1_backend import MatchedHFBackend
from sentinel.eval.research_budget import locked_budget
from sentinel.eval.runner import execution_environment

CEILING_SECONDS = 7200
PLANNED_MISSING = {"context_unavailable", "irrelevant_match_unavailable"}


def require_approval():
    if os.environ.get("DSO2_P2_GPU_APPROVED") != "1":
        raise ValueError("separate owner GPU approval required: DSO2_P2_GPU_APPROVED=1")


def checked_hourly(plan):
    hourly = plan.get("hourly_usd")
    if type(hourly) not in (int, float) or not math.isfinite(hourly) or hourly <= 0:
        raise ValueError("frozen P2 hourly rate must be finite and positive")
    return hourly


def budget_state(ledger, hourly):
    """Validate an existing ledger without recovering or rewriting it."""
    from sentinel.eval.dso2_p2_protocol import VERSION
    if (type(hourly) not in (int, float) or not math.isfinite(hourly) or hourly <= 0
            or ledger.get("version") != 1 or ledger.get("hourly_usd") != hourly
            or not isinstance(ledger.get("attempts"), list)
            or any(not isinstance(attempt, dict) or type(attempt.get("seconds")) not in (int, float)
                   or not math.isfinite(attempt["seconds"]) or not 0 <= attempt["seconds"] <= CEILING_SECONDS
                   for attempt in ledger["attempts"])):
        raise ValueError("invalid P2 persistent runtime ledger")
    active = ledger.get("active")
    if active is not None:
        if (not isinstance(active, dict) or active.get("stage") != "pilot"
                or active.get("name") != VERSION
                or any(type(active.get(k)) not in (int, float) or not math.isfinite(active[k])
                       for k in ("limit_seconds", "started_unix"))
                or not 0 < active["limit_seconds"] <= CEILING_SECONDS or active["started_unix"] < 0):
            raise ValueError("invalid P2 active supervisor runtime reservation")
    elapsed = sum(attempt["seconds"] for attempt in ledger["attempts"])
    return {"recorded_seconds": elapsed, "remaining_seconds_upper_bound": max(0., CEILING_SECONDS - elapsed),
            "reservation_pending_recovery": active is not None,
            "recovery_performed": False}


def validate_observation(row, job, plan):
    """Reject identity, coverage, token, or numerical inconsistencies on replay."""
    required = {"missing", "logprob", "input_sha256", "prompt_tokens", "prefix_tokens", "generated_tokens",
                "prefix_greedy", "greedy_in_decisions", "greedy_token", "latency_seconds"}
    if not required <= row.keys():
        raise ValueError("incomplete P2 observation")
    if any(row.get(key) != value for key, value in job.items()):
        raise ValueError("P2 observation differs from its frozen scheduled identity")
    missing = row.get("missing")
    if (row.get("logprob") is None) != bool(missing):
        raise ValueError("P2 score coverage contradicts missing reason")
    if missing and missing not in PLANNED_MISSING | {"nonfinite_decision"}:
        raise ValueError("unknown P2 missing-score reason")
    if job["planned_missing"]:
        if missing != job["planned_missing"] or row["logprob"] is not None:
            raise ValueError("unavailable P2 condition has a fabricated score")
        expected = {"input_sha256": canonical_sha256([]), "prompt_tokens": 0, "prefix_tokens": 0}
    else:
        if missing in PLANNED_MISSING:
            raise ValueError("P2 planned coverage changed after freeze")
        encoding = plan["encodings"][job["case_id"]]
        expected = {key: encoding[key] for key in ("input_sha256", "prompt_tokens", "prefix_tokens")}
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError("P2 token accounting differs from frozen encoding")
    if any(type(row.get(key)) is not int or row[key] < 0 for key in ("prompt_tokens", "prefix_tokens", "generated_tokens")):
        raise ValueError("invalid P2 token counts")
    if row["generated_tokens"] != 0:
        raise ValueError("P2 score-only row claims generated answer tokens")
    if any(type(row.get(key)) is not bool for key in ("prefix_greedy", "greedy_in_decisions")):
        raise ValueError("P2 lacks prefix/global-argmax evidence")
    greedy = row.get("greedy_token")
    if greedy not in (*DECISIONS, None) or row["greedy_in_decisions"] != (greedy in DECISIONS):
        raise ValueError("inconsistent P2 global argmax")
    if row["logprob"] is not None:
        analysis.validate_logits(row["logprob"])
        if greedy is not None and max(row["logprob"].values()) - row["logprob"][greedy] > 1e-6:
            raise ValueError("P2 global argmax contradicts decision logits")
    elif row["prefix_greedy"] or row["greedy_in_decisions"]:
        raise ValueError("missing P2 score claims decision coverage")
    elapsed = row.get("latency_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid P2 response latency")
    if job["planned_missing"] and elapsed != 0:
        raise ValueError("unavailable P2 condition claims inference time")


def missing_observation(job):
    if job["planned_missing"] not in PLANNED_MISSING:
        raise ValueError("invalid frozen P2 missing reason")
    return {**job, "missing": job["planned_missing"], "logprob": None,
            "input_sha256": canonical_sha256([]), "prompt_tokens": 0, "prefix_tokens": 0,
            "generated_tokens": 0, "prefix_greedy": False, "greedy_in_decisions": False,
            "greedy_token": None, "latency_seconds": 0.}


def score_observation(backend, scorer, case, job, plan):
    from sentinel.eval import dso2_p2 as p2

    encoding = p2.encode_job(backend._tokenizer, case, job, plan)
    if encoding != plan["encodings"][job["case_id"]]:
        raise ValueError("loaded tokenizer differs from the frozen P2 input tokens")
    started = time.monotonic()
    scored = scorer(p2.case_for_job(case, job, plan))
    logprob = scored["logprob"]
    # Numerical failure remains missing, never a reconstructed prediction. Other
    # exceptions (OOM, adapter errors, malformed scorer output) stop the worker.
    if (isinstance(logprob, dict) and set(logprob) == set(DECISIONS)
            and all(type(value) in (int, float) for value in logprob.values())
            and any(not math.isfinite(value) for value in logprob.values())):
        logprob, missing, greedy, prefix = None, "nonfinite_decision", None, False
    else:
        analysis.validate_logits(logprob)
        missing, greedy, prefix = None, scored["greedy_token"], scored["prefix_greedy"]
    row = {**job, **{key: encoding[key] for key in ("input_sha256", "prompt_tokens", "prefix_tokens")},
           "logprob": logprob, "missing": missing, "greedy_token": greedy,
           "prefix_greedy": prefix, "greedy_in_decisions": greedy in DECISIONS,
           "generated_tokens": 0, "latency_seconds": time.monotonic() - started}
    validate_observation(row, job, plan)
    return row


def stop_reason(rows, jobs, elapsed, seconds):
    """Operational checks only; no adaptive scientific success/futility rule."""
    if elapsed >= seconds:
        return "total_budget_exhausted"
    by_id = {job["case_id"]: job for job in jobs}
    attempted = [row for row in rows if not by_id[row["case_id"]]["planned_missing"]]
    if len(attempted) >= 20 and sum(row["logprob"] is None for row in attempted) / len(attempted) > .05:
        return "unexpected_missing_score_ceiling"
    first_cases = list(dict.fromkeys(job["source_case_id"] for job in jobs))[:8]
    probe = {job["case_id"] for job in jobs if job["source_case_id"] in first_cases and not job["planned_missing"]}
    completed = {row["case_id"] for row in rows}
    if attempted and probe <= completed:
        average = sum(row["latency_seconds"] for row in attempted) / len(attempted)
        remaining = sum(not job["planned_missing"] and job["case_id"] not in completed for job in jobs)
        if elapsed + remaining * average * 1.25 > seconds:
            return "measured_runtime_infeasible"
    return None


def read_observations(plan, cases):
    """CPU-only, nonrepairing replay; normal resume repairs only a torn tail."""
    from sentinel.eval import dso2_p2 as p2

    checkpoint = EvalCheckpoint(p2.private_root() / "observations.checkpoint")
    if not checkpoint.exists():
        if checkpoint.directory.exists() and any(checkpoint.directory.iterdir()):
            raise ValueError("P2 observations exist without their manifest")
        return []
    manifest = dso2.archive.read(checkpoint.manifest_path)
    fingerprint = {"p2_plan_sha256": canonical_sha256(plan)}
    if (manifest["checkpoint_version"] != "1" or manifest["fingerprint"] != fingerprint
            or manifest["fingerprint_sha256"] != canonical_sha256(fingerprint)
            or manifest["git_commit"] != plan["git"]["commit"]
            or any(state["commit"] != plan["git"]["commit"] or state["dirty"] is not False for state in manifest["code_states"])):
        raise ValueError("P2 observation checkpoint differs from the frozen plan")
    records = checkpoint.inspect_cases(plan["jobs"])
    indexed = {case["case_id"]: case for case in cases}
    tokenizer, identity = g1_compatibility.load_tokenizer(None, offline=True)
    if identity != plan["tokens"]["identity"]:
        raise ValueError("P2 replay tokenizer identity changed")
    for job in plan["jobs"]:
        row = records.get(job["case_id"])
        if row is None:
            continue
        validate_observation(row, job, plan)
        if not job["planned_missing"]:
            if p2.encode_job(tokenizer, indexed[job["source_case_id"]], job, plan) != plan["encodings"][job["case_id"]]:
                raise ValueError("P2 stored input encoding cannot be reproduced")
            environment = manifest["environment"] or {}
            if (environment.get("verified_revision") != plan["binding"]["model"]["revision"]
                    or environment.get("loaded_dtype") != "bfloat16" or environment.get("adapter_verified") is not True
                    or environment.get("inference_cache_enabled") is not True):
                raise ValueError("P2 stored observations lack a verified loaded environment")
    return list(records.values())


def load_backend(inputs, plan, stop, started, seconds):
    from sentinel.eval import dso2_p2 as p2
    from sentinel.eval.research import host_ready, live_readiness

    cfg, adapter = p2.backend_spec(inputs)
    host_ready()
    backend = MatchedHFBackend(cfg.model_id, cfg.revision, RuntimeSettings(), GenerationSettings(), adapter=adapter)
    backend.expected_stop_ids = plan["tokens"]["identity"]["stop_ids"]
    backend.set_abort_check(lambda: stop.abort_requested() or time.monotonic() - started >= seconds - 2)
    print("P2: loading original full-cohort E2 step 200 in BF16; load and technical smoke count toward two hours", flush=True)
    backend.load()
    scorer = HFDecisionScorer(backend)
    backend.verify_decision_ids("P2 E2", scorer.ids, plan["tokens"]["decision_token_ids"])
    live_readiness(backend, None)
    if not (backend.describe().get("adapter_verification") or {}).get("ok"):
        raise ValueError("P2 loaded adapter does not match the verified original E2 checkpoint")
    return backend, scorer


def release_backend(backend):
    import gc
    import torch

    backend._model = None
    gc.collect()
    torch.cuda.empty_cache()


def worker(args):
    require_approval()
    os.umask(0o077)
    from sentinel.eval import dso2_p2 as p2
    from sentinel.eval import dso2_p2_protocol as protocol

    if (type(args.seconds) not in (int, float) or type(args.elapsed_before) not in (int, float)
            or not math.isfinite(args.seconds) or not math.isfinite(args.elapsed_before)
            or not 0 < args.seconds <= CEILING_SECONDS or not 0 <= args.elapsed_before < CEILING_SECONDS
            or args.seconds + args.elapsed_before > CEILING_SECONDS + .01):
        raise ValueError("P2 worker exceeds the cumulative two-hour ceiling")
    ledger = dso2.archive.read(p2.private_root() / "budget.json")
    active = ledger.get("active") or {}
    budget_state(ledger, ledger.get("hourly_usd"))
    if (active.get("stage") != "pilot" or active.get("name") != protocol.VERSION
            or active.get("limit_seconds") != args.seconds
            or abs(sum(attempt["seconds"] for attempt in ledger["attempts"]) - args.elapsed_before) > .01):
        raise ValueError("P2 worker needs the active supervisor budget reservation")
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    started, backend = time.monotonic(), None
    try:
        plan = dso2.archive.read(p2.private_root() / "plan.json")
        if ledger.get("hourly_usd") != checked_hourly(plan):
            raise ValueError("P2 budget pricing differs from frozen plan")
        inputs = p2.verified_inputs()
        cases = p2.verify_plan(plan, inputs)
        indexed = {case["case_id"]: case for case in cases}
        checkpoint = EvalCheckpoint(p2.private_root() / "observations.checkpoint")
        read_observations(plan, cases)
        completed = checkpoint.open({"p2_plan_sha256": canonical_sha256(plan)}, plan["jobs"], plan["git"])
        stop, scorer = StopController(), None
        reason = stop_reason(list(completed.values()), plan["jobs"], time.monotonic() - started, args.seconds)
        with stop.signals(print):
            try:
                for index, job in enumerate(plan["jobs"]):
                    if job["case_id"] in completed:
                        continue
                    reason = reason or stop.reason or stop_reason(list(completed.values()), plan["jobs"], time.monotonic() - started, args.seconds)
                    if reason:
                        break
                    if job["planned_missing"]:
                        row = missing_observation(job)
                    else:
                        if backend is None:
                            backend, scorer = load_backend(inputs, plan, stop, started, args.seconds)
                            checkpoint.check_environment(execution_environment(backend))
                        if stop.reason or time.monotonic() - started >= args.seconds:
                            reason = stop.reason or "total_budget_exhausted"
                            break
                        row = score_observation(backend, scorer, indexed[job["source_case_id"]], job, plan)
                    validate_observation(row, job, plan)
                    checkpoint.append(index, row)
                    completed[job["case_id"]] = row
                    if len(completed) % 12 == 0:
                        print(f"P2: {len(completed)}/{len(plan['jobs'])} scores saved; {(args.seconds-time.monotonic()+started)/60:.1f} min left", flush=True)
            except InterruptedError:
                reason = stop.reason or "interrupted"
            except dso2.ERRORS:
                reason = "execution_failure"
                raise
            finally:
                reason = reason or stop_reason(list(completed.values()), plan["jobs"], time.monotonic() - started, args.seconds)
                p2.save_report(plan, list(completed.values()), cases, inputs, reason)
        if len(completed) != len(plan["jobs"]) or reason:
            print(f"P2 stopped: {reason}; completed outputs preserved. Resume requires the same plan and remaining budget.")
            return INCOMPLETE_EXIT_CODE
        print(f"P2 score pilot complete: {p2.root() / 'shareable.json'}; no generated-response metrics measured")
        return 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if backend is not None:
            release_backend(backend)


def run():
    require_approval()
    os.umask(0o077)
    from sentinel.eval import dso2_p2 as p2
    from sentinel.eval import dso2_p2_protocol as protocol

    plan = dso2.archive.read(p2.private_root() / "plan.json")
    # Expensive source/checkpoint/token verification belongs inside the worker's
    # timed reservation. It runs before model loading, on every resume.
    if (plan.get("blockers") or not plan["timing"]["feasible_estimate"] or plan["protocol"] != protocol.POLICY):
        raise ValueError("P2 CPU feasibility/policy gate did not pass")
    hourly = checked_hourly(plan)
    with locked_budget(p2.root(), 2 * hourly, hourly, 2, 120) as budget:
        code = budget.run([sys.executable, "-m", "sentinel.eval.dso2_p2", "_worker"], "pilot", protocol.VERSION)
        # A hard watchdog cannot execute worker finally blocks. Reconstruct only
        # committed, verified observations, without a second model load.
        inputs = p2.verified_inputs()
        cases = p2.verify_plan(plan, inputs)
        rows = read_observations(plan, cases)
        p2.save_report(plan, rows, cases, inputs, None if code == 0 else f"supervisor_exit_{code}")
        print(f"P2 cumulative runtime {budget.elapsed()/3600:.2f}/2 h; estimated USD {budget.usd(budget.elapsed()):.2f}. EC2 billing continues independently.")
        return code


def report():
    """Regenerate aggregates from verified committed rows, never start inference."""
    import fcntl
    from sentinel.eval import dso2_p2 as p2

    os.umask(0o077)
    with (p2.private_root() / "workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = dso2.archive.read(p2.private_root() / "plan.json")
        checked_hourly(plan)
        inputs = p2.verified_inputs()
        cases = p2.verify_plan(plan, inputs)
        rows = read_observations(plan, cases)
        complete = len(rows) == len(plan["jobs"])
        p2.save_report(plan, rows, cases, inputs, None if complete else "incomplete_cpu_replay")
        print(f"P2 CPU report: {len(rows)}/{len(plan['jobs'])} committed observations; no model loaded. "
              f"{p2.root() / 'shareable.json'}")
        return 0 if complete else INCOMPLETE_EXIT_CODE
