"""CPU freeze and separately authorized, bounded, resumable DSO2-P1 inference."""
from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path

from sentinel.eval import dso2, dso2_p1_protocol as protocol, g1_compare as compare, g1_compatibility
from sentinel.eval import dso2_analysis as analysis, dso2_p1_static as static
from sentinel.eval.backends import RuntimeSettings, package_versions
from sentinel.eval.checkpoint import EvalCheckpoint, canonical_sha256
from sentinel.eval.dso2_p1_backend import PilotBackend, forced_tokens, prompt_text
from sentinel.eval.execution import StopController, INCOMPLETE_EXIT_CODE
from sentinel.eval.io import case_set_sha256
from sentinel.eval.prompt import build_messages, prompt_sha256
from sentinel.eval.research_budget import BudgetExhausted, locked_budget, write_json
from sentinel.eval.runner import execution_environment, git_state
from sentinel.train import reduced


def root():
    return compare.PROJECT_ROOT / "runs/eval/dso2/p1-region-mechanism-v1"


def private_root():
    path = dso2.archive.safe_path(root())
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    dso2.guard_tree(path)
    return path


def verified_inputs():
    """The trusted matched validators, not the weaker lineage inventory alone."""
    dso2.guard_data()
    control, candidate = reduced.load_matched_views(reduced.MANIFEST)
    receipt = compare.check_receipt(reduced.READINESS, control)
    if receipt != compare.check_receipt(reduced.READINESS, candidate):
        raise ValueError("matched readiness receipts differ")
    control, candidate = (compare.bind_readiness(d, receipt) for d in (control, candidate))
    cohorts = {split: compare.read_cohort(control.verified_records, split) for split in compare.SPLIT_COUNTS}
    evaluations = {}
    for arm in ("e2", "g1"):
        for step in (200, 340):
            for split, cohort in cohorts.items():
                evaluations[f"{arm}/{step}/{split}"] = dso2.matched(arm, step, cohort, control, candidate, receipt)
    cohort = cohorts["validation"]
    targets = compare._verified_targets(cohort, candidate.verified_records, None, dso2.g1_regions.BASE_DATA_SHA256)
    return candidate, receipt, cohort, targets, evaluations


def binding(data, receipt, cohort, evaluations):
    adapters = {}
    for step in (200, 340):
        _, identity = compare._pinned_checkpoint(1234, data, step=step)
        adapters[str(step)] = {k: identity[k] for k in ("weights_sha256", "config_sha256", "base_revision")}
    cfg = reduced.config_for("g1", 1234)
    return {"readiness_sha256": canonical_sha256(receipt), "data_sha256": data.sha256,
            "cohort_sha256": data.cohort["exclusion_manifest_sha256"], "validation_sha256": cohort.source_sha256,
            "cases_sha256": case_set_sha256(cohort.cases), "evaluations": {k: v["sha256"] for k, v in evaluations.items()},
            "model": {"id": cfg.model_id, "revision": cfg.revision, "dtype": "bfloat16", "quantization": "none", "seed": 1234},
            "adapters": adapters, "prompt_sha256": prompt_sha256(compare.contract.PROMPT_VERSION)}


def token_audit(cases, interventions, receipt, tokenizer=None):
    tokenizer, identity = g1_compatibility.load_tokenizer(None, offline=True) if tokenizer is None else tokenizer
    audit = receipt["token_audit"]
    if identity != audit["tokenizer"]:
        raise ValueError("cached tokenizer identity differs from original readiness")
    expected = audit["arms"]["g1"]["train"]["decision_token_ids"]
    budget = compare.generation_for(receipt).region_first_budget
    sizes, inflation, by_id = [], [], {c["case_id"]: c for c in cases}
    for item in interventions:
        case = by_id[item["source_case_id"]]
        rendered = prompt_text(tokenizer, build_messages(case, compare.contract.PROMPT_VERSION))
        prompt = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        if prompt + budget.region_tokens + 1 > budget.context_tokens:
            raise ValueError("complete original prompt exceeds the P1 context reserve")
        if item["ranges"] is None:
            if not item["planned_missing"]:
                inflation.append(1.)
            continue
        ranges = compare.contract.checked_regions(item["ranges"], len(case["code"].splitlines()))
        full, prompt, region = forced_tokens(tokenizer, rendered, ranges, expected)
        if region > budget.region_tokens or len(full) + 1 > budget.context_tokens:
            raise ValueError("P1 region exceeds frozen budget; do not truncate or drop it")
        sizes.append({"condition": item["condition"], "prompt_tokens": prompt, "prefix_tokens": region,
                      "input_sha256": canonical_sha256(full)})
        inflation.append((prompt + region) / prompt)
    return {"identity": identity, "decision_token_ids": expected, "budget": audit["generation_budget"],
            "encodings_sha256": canonical_sha256(sizes), "prefix_tokens": analysis.distribution([r["prefix_tokens"] for r in sizes]),
            "prompt_tokens": analysis.distribution([r["prompt_tokens"] for r in sizes]),
            "mean_prefill_inflation": sum(inflation) / len(inflation)}


def timing_estimate(evaluations, jobs, tokens):
    """Observed p90 full-response latency is a conservative proxy, not a guarantee."""
    estimates, maxima = [], []
    for step in (200, 340):
        rows = evaluations[f"g1/{step}/validation"]["document"]["predictions"]
        latency = [r["latency_seconds"] for r in rows]
        if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in latency):
            raise ValueError("historical latency measurements unavailable")
        measured = analysis.distribution(latency)
        # Account for longer forced multi-region prefixes in the prefill proxy.
        old_prompt = min(r["prompt_tokens"] for r in rows)
        if old_prompt <= 0:
            raise ValueError("historical prompt token measurements unavailable")
        inflation = tokens["mean_prefill_inflation"]
        scheduled = sum(j["step"] == step and not j["planned_missing"] for j in jobs)
        estimates.append(scheduled * measured["p90"] * inflation * protocol.POLICY["timing_safety_factor"])
        maxima.append(scheduled * measured["max"] * inflation)
    estimated = sum(estimates) + protocol.POLICY["load_reserve_seconds"]
    return {"estimated_seconds": estimated, "slow_case_stress_seconds": sum(maxima) + 1200,
            "ceiling_seconds": 10800, "feasible_estimate": estimated <= 10800,
            "method": "per-checkpoint historical p90 full-response latency, prefix inflation, 25% margin, 20 min total load reserve",
            "limitation": "proxy only; first eight pilot cases per checkpoint must confirm feasibility; hard watchdog enforces ceiling"}


def make_plan(inputs, proposals, isolation, git, hourly, tokenizer=None):
    data, receipt, cohort, targets, evaluations = inputs
    cases = protocol.select(cohort.cases)
    if not cases or not compare.complete_pairs(cases):
        raise ValueError("pilot has no complete validation pairs")
    items = protocol.interventions(cases, targets, proposals)
    jobs = protocol.schedule(items)
    tokens = token_audit(cases, items, receipt, tokenizer)
    return {"protocol": protocol.POLICY, "git": git, "binding": binding(data, receipt, cohort, evaluations),
            "packages": package_versions(), "case_ids": [c["case_id"] for c in cases],
            "selection_sha256": case_set_sha256(cases), "labels": dict(Counter(c["expected_decision"] for c in cases)),
            "languages": dict(Counter(c["language"] for c in cases)), "available_cases": len(cohort.cases),
            "available_pairs": len(compare.complete_pairs(cohort.cases)), "selected_pairs": len(compare.complete_pairs(cases)),
            "proposals": proposals, "static_isolation": isolation, "jobs": jobs, "tokens": tokens,
            "timing": timing_estimate(evaluations, jobs, tokens), "hourly_usd": hourly,
            "static_analyzer_sha256": dso2.archive.digest(Path(static.__file__).with_name("_p1_static_worker.py"))}


def preflight(hourly):
    os.umask(0o077)
    git = git_state()
    dso2.archive.commit({"git": git})
    # Optional historical failures are recorded independently of P1 readiness.
    print("CPU: governance, eight matched evaluations and optional historical compatibility", flush=True)
    diagnostics = dso2.collect()
    destination = dso2.publish(diagnostics)
    print(f"Historical/DSO2 report: {destination / 'shareable.json'}", flush=True)
    inputs = verified_inputs()
    cases = protocol.select(inputs[2].cases)
    proposals, isolation = static.proposals(cases)
    plan = make_plan(inputs, proposals, isolation, git, hourly)
    path = private_root() / "plan.json"
    if path.exists():
        if canonical_sha256(dso2.archive.read(path)) != canonical_sha256(plan):
            raise ValueError("existing P1 plan differs; preserved, no silent refreeze")
    else:
        write_json(path, plan)
    missing = Counter(j["planned_missing"] for j in plan["jobs"] if j["planned_missing"])
    report = {"protocol": protocol.VERSION, "plan_sha256": canonical_sha256(plan),
              "labels": plan["labels"], "languages": plan["languages"], "selected_pairs": plan["selected_pairs"],
              "planned_outputs": len(plan["jobs"]), "planned_unavailable": dict(missing),
              "static_proposals": sum(p["ranges"] is not None for p in proposals.values()),
              "tokens": plan["tokens"], "timing": plan["timing"], "gpu_ceiling_usd": 3 * hourly,
              "matched_evaluations_verified": len(inputs[-1]), "gpu_approved": False,
              "next": "owner reviews frozen scope/estimate and separately authorizes GPU run"}
    write_json(private_root() / "preflight-shareable.json", report)
    print(f"P1 frozen: {len(cases)} cases, {len(plan['jobs'])} scheduled outputs; plan {canonical_sha256(plan)}", flush=True)
    print(f"Estimate {plan['timing']['estimated_seconds']/3600:.2f} h; ceiling 3 h / USD {3*hourly:.2f}. Planned missing: {dict(missing)}", flush=True)
    print(f"Review {root() / 'preflight-shareable.json'}. GPU approval is still required; no GPU work started.")
    return 0 if plan["timing"]["feasible_estimate"] else 2


def verify_plan(plan, inputs):
    data, receipt, cohort, targets, evaluations = inputs
    if (type(plan.get("hourly_usd")) not in (int, float) or not math.isfinite(plan["hourly_usd"])
            or plan["hourly_usd"] <= 0):
        raise ValueError("invalid frozen hourly rate")
    if plan["protocol"] != protocol.POLICY or plan["git"] != git_state() or plan["packages"] != package_versions():
        raise ValueError("P1 code, package or policy fingerprint differs")
    dso2.archive.commit({"git": plan["git"]})
    if plan["binding"] != binding(data, receipt, cohort, evaluations):
        raise ValueError("P1 adapters, receipts or source evaluations changed")
    cases = protocol.select(cohort.cases)
    if plan["case_ids"] != [c["case_id"] for c in cases] or plan["selection_sha256"] != case_set_sha256(cases):
        raise ValueError("frozen validation selection changed")
    items = protocol.interventions(cases, targets, plan["proposals"])
    if plan["jobs"] != protocol.schedule(items) or plan["tokens"] != token_audit(cases, items, receipt):
        raise ValueError("frozen interventions or tokenizer changed")
    if (plan["static_analyzer_sha256"] != dso2.archive.digest(Path(static.__file__).with_name("_p1_static_worker.py"))
            or plan["timing"] != timing_estimate(evaluations, plan["jobs"], plan["tokens"])):
        raise ValueError("analyzer or runtime estimate changed")
    if not plan["timing"]["feasible_estimate"]:
        raise ValueError("three-hour feasibility gate failed")
    return cases


def validate_observation(row, job, case, plan):
    if any(row.get(k) != job[k] for k in ("case_id", "step", "source_case_id", "condition", "draw", "privileged")):
        raise ValueError("pilot observation does not match scheduled identity")
    if (row.get("logprob") is None) != bool(row.get("missing")):
        raise ValueError("inconsistent score coverage")
    reasons = {"static_isolation_unavailable", "static_no_candidate", "static_input_limit", "static_timeout", "static_parse_failure",
               "invalid_or_incomplete_region", "out_of_bounds_region", "nonfinite_decision", "missing_decision_logits"}
    if row.get("missing") and row["missing"] not in reasons:
        raise ValueError("unknown missing-score reason")
    if job["planned_missing"] and (row["missing"] != job["planned_missing"] or row["logprob"] is not None):
        raise ValueError("unavailable condition was filled with fabricated scores")
    if row["logprob"] is not None:
        analysis.validate_logits(row["logprob"])
        compare.contract.checked_regions(row["ranges"], len(case["code"].splitlines()))
    if job["condition"] != "autonomous" and row.get("ranges") != job["ranges"]:
        raise ValueError("forced region differs from frozen intervention")
    for name in ("prompt_tokens", "region_prefix_tokens", "generated_tokens"):
        if type(row.get(name)) is not int or row[name] < 0:
            raise ValueError("invalid pilot token accounting")
    ids = row.get("region_prefix_token_ids")
    if (not isinstance(ids, list) or len(ids) != row["region_prefix_tokens"]
            or any(type(i) is not int or i < 0 for i in ids)
            or row.get("region_prefix_sha256") != canonical_sha256(ids)
            or (row["logprob"] is not None and set(ids).intersection(plan["tokens"]["identity"]["stop_ids"]))):
        raise ValueError("invalid private region token trace")
    budget = plan["tokens"]["budget"]
    if (row["region_prefix_tokens"] > budget["region_tokens"]
            or row["prompt_tokens"] + row["region_prefix_tokens"] + 1 > budget["context_tokens"]
            or row["generated_tokens"] > (budget["region_tokens"] + 1 if job["condition"] == "autonomous" else 1)
            or type(row.get("greedy_in_decisions")) is not bool):
        raise ValueError("observation violates the frozen generation contract")
    if job["planned_missing"]:
        if any(row[k] for k in ("generated_tokens", "region_prefix_tokens", "prompt_tokens")):
            raise ValueError("unavailable condition claims model execution")
    elif row["logprob"] is not None:
        expected_tokens = row["region_prefix_tokens"] + 1 if job["condition"] == "autonomous" else 1
        if row["generated_tokens"] != expected_tokens or row["prompt_tokens"] == 0 or row["region_prefix_tokens"] == 0:
            raise ValueError("successful score has inconsistent token accounting")
    t = row.get("latency_seconds")
    if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
        raise ValueError("invalid pilot latency")


def stop_reason(rows, jobs, elapsed, seconds, load_seconds):
    expected = {j["case_id"]: j for j in jobs}
    attempted = [r for r in rows if not expected[r["case_id"]]["planned_missing"]]
    if len(attempted) >= 20 and sum(r["logprob"] is None for r in attempted) / len(attempted) > .05:
        return "unexpected_missing_score_ceiling"
    if elapsed >= seconds:
        return "total_budget_exhausted"
    # Confirm the CPU proxy after the first eight complete case blocks of EACH checkpoint.
    for step in (200, 340):
        subset = [r for r in attempted if r["step"] == step]
        case_ids = list(dict.fromkeys(j["source_case_id"] for j in jobs if j["step"] == step))[:8]
        expected_probe = {j["case_id"] for j in jobs if j["step"] == step and j["source_case_id"] in case_ids and not j["planned_missing"]}
        if not expected_probe <= {r["case_id"] for r in subset} or not subset:
            continue
        average = sum(r["latency_seconds"] for r in subset) / len(subset)
        remaining = sum(not j["planned_missing"] and j["case_id"] not in {r["case_id"] for r in rows} for j in jobs)
        unseen_steps = {j["step"] for j in jobs if j["case_id"] not in {r["case_id"] for r in rows}} - {r["step"] for r in rows}
        projected = remaining * average * 1.25 + len(unseen_steps) * max(600, load_seconds)
        if elapsed + projected > seconds:
            return "measured_runtime_infeasible"
    return None


def save_report(plan, rows, cases, data, stopped=None):
    metadata = analysis.features(cases, data.verified_records.manifest)
    result = protocol.summarize(rows, plan["jobs"], cases, metadata)
    result.update(plan_sha256=canonical_sha256(plan), stopped=stopped, resumable=not result["complete"],
                  static_coverage=sum(p["ranges"] is not None for p in plan["proposals"].values()),
                  unexpected_missing_ceiling=.05, planned_missing=sum(bool(j["planned_missing"]) for j in plan["jobs"]))
    static_rows = [{"case_id": c["case_id"], "expected": c["expected_decision"],
                    "decision": plan["proposals"][c["case_id"]]["screen"]} for c in cases]
    result["static_only"] = {"heuristic_screen_not_verified_findings": True, **analysis.confusion(static_rows)}
    write_json(private_root() / "shareable.json", result)
    return result


def read_observations(plan, cases):
    checkpoint = EvalCheckpoint(private_root() / "observations.checkpoint")
    if not checkpoint.exists():
        if checkpoint.directory.exists() and any(checkpoint.directory.iterdir()):
            raise ValueError("pilot observations have no manifest")
        return []
    manifest = dso2.archive.read(checkpoint.manifest_path)
    fingerprint = {"p1_plan_sha256": canonical_sha256(plan)}
    if (manifest["checkpoint_version"] != "1" or manifest["fingerprint"] != fingerprint
            or manifest["fingerprint_sha256"] != canonical_sha256(fingerprint)
            or manifest["git_commit"] != plan["git"]["commit"]
            or any(s["commit"] != plan["git"]["commit"] or s["dirty"] is not False for s in manifest["code_states"])):
        raise ValueError("pilot observation manifest differs from frozen plan")
    records = checkpoint.inspect_cases(plan["jobs"])
    indexed = {c["case_id"]: c for c in cases}
    tokenizer, identity = g1_compatibility.load_tokenizer(None, offline=True)
    if identity != plan["tokens"]["identity"]:
        raise ValueError("observation replay tokenizer differs")
    prompt_lengths = {}
    for job in plan["jobs"]:
        if job["case_id"] in records:
            row = records[job["case_id"]]
            validate_observation(row, job, indexed[job["source_case_id"]], plan)
            if not job["planned_missing"]:
                rid = job["source_case_id"]
                if rid not in prompt_lengths:
                    rendered = prompt_text(tokenizer, build_messages(indexed[rid], compare.contract.PROMPT_VERSION))
                    prompt_lengths[rid] = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
                if row["prompt_tokens"] != prompt_lengths[rid]:
                    raise ValueError("pilot original prompt token count differs")
                if row["logprob"] is not None:
                    ids = row["region_prefix_token_ids"]
                    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    boundary = compare.contract.decision_boundary(text)
                    if (not boundary or boundary[0] != text or compare.contract.region_objects(boundary[1]) != row["ranges"]
                            or compare.contract.decision_tokens(tokenizer, text, ids) != plan["tokens"]["decision_token_ids"]):
                        raise ValueError("stored decision boundary cannot be replayed")
                env = manifest["environment"] or {}
                if (env.get("verified_revision") != plan["binding"]["model"]["revision"]
                        or env.get("loaded_dtype") != "bfloat16" or env.get("adapter_verified") is not True
                        or env.get("inference_cache_enabled") is not True):
                    raise ValueError("pilot observations lack a verified loaded environment")
    return list(records.values())


def release_backend(backend):
    import gc
    import torch
    backend._model = None
    gc.collect()
    torch.cuda.empty_cache()


def worker(args):
    if os.environ.get("DSO2_P1_GPU_APPROVED") != "1":
        raise ValueError("separate owner GPU approval required")
    if not 0 < args.seconds <= 10800 or not 0 <= args.elapsed_before < 10800 or args.seconds + args.elapsed_before > 10800.01:
        raise ValueError("worker exceeds the experiment ceiling")
    ledger = dso2.archive.read(private_root() / "budget.json")
    active = ledger.get("active") or {}
    if (active.get("stage") != "pilot" or active.get("name") != protocol.VERSION
            or active.get("limit_seconds") != args.seconds
            or abs(sum(a["seconds"] for a in ledger["attempts"]) - args.elapsed_before) > .01):
        raise ValueError("worker requires the active supervisor budget reservation")
    signal.setitimer(signal.ITIMER_REAL, args.seconds)  # independent orphan watchdog, includes loading
    started = time.monotonic()
    plan = dso2.archive.read(private_root() / "plan.json")
    inputs = verified_inputs()
    cases = verify_plan(plan, inputs)
    data, receipt = inputs[:2]
    by_id = {c["case_id"]: c for c in cases}
    checkpoint = EvalCheckpoint(private_root() / "observations.checkpoint")
    read_observations(plan, cases)  # validates the stored environment before any reload
    completed = checkpoint.open({"p1_plan_sha256": canonical_sha256(plan)}, plan["jobs"], plan["git"])
    for job in plan["jobs"]:
        if job["case_id"] in completed:
            validate_observation(completed[job["case_id"]], job, by_id[job["source_case_id"]], plan)
    stop, backend, current_step, load_seconds = StopController(), None, None, 600
    reason = stop_reason(list(completed.values()), plan["jobs"], time.monotonic() - started, args.seconds, load_seconds)
    with stop.signals(print):
        try:
            for index, job in enumerate(plan["jobs"]):
                if job["case_id"] in completed:
                    continue
                reason = reason or stop.reason or stop_reason(list(completed.values()), plan["jobs"], time.monotonic() - started, args.seconds, load_seconds)
                if reason:
                    break
                case = by_id[job["source_case_id"]]
                if job["planned_missing"]:
                    observed = {"ranges": None, "logprob": None, "missing": job["planned_missing"], "greedy_in_decisions": False,
                                "prompt_tokens": 0, "region_prefix_tokens": 0, "generated_tokens": 0, "latency_seconds": 0.,
                                "region_prefix_token_ids": [], "region_prefix_sha256": canonical_sha256([])}
                else:
                    if current_step != job["step"]:
                        if backend is not None:
                            release_backend(backend)
                            del backend
                        cfg = reduced.config_for("g1", 1234)
                        adapter, _ = compare._pinned_checkpoint(1234, data, step=job["step"])
                        backend = PilotBackend(cfg.model_id, cfg.revision, RuntimeSettings(), compare.generation_for(receipt), adapter=adapter)
                        backend.expected_stop_ids = plan["tokens"]["identity"]["stop_ids"]
                        backend.expected_decision_ids = plan["tokens"]["decision_token_ids"]
                        backend.set_abort_check(lambda: stop.abort_requested() or time.monotonic() - started >= args.seconds - 2)
                        loaded = time.monotonic()
                        print(f"P1: loading verified BF16 G1 step {job['step']}; total budget includes this load", flush=True)
                        backend.load()
                        load_seconds = max(load_seconds, time.monotonic() - loaded)
                        checkpoint.check_environment(execution_environment(backend))
                        current_step = job["step"]
                    ranges = compare.contract.checked_regions(job["ranges"], len(case["code"].splitlines())) if job["ranges"] else None
                    observed = backend.score_region(build_messages(case, compare.contract.PROMPT_VERSION), len(case["code"].splitlines()), ranges)
                row = {**job, **observed}
                validate_observation(row, job, case, plan)
                checkpoint.append(index, row)
                completed[job["case_id"]] = row
                if len(completed) % 10 == 0:
                    print(f"P1 step {job['step']}: {len(completed)}/{len(plan['jobs'])} outputs saved; {(args.seconds-time.monotonic()+started)/60:.1f} min left", flush=True)
        except InterruptedError:
            reason = stop.reason or "interrupted"
        except dso2.ERRORS:
            reason = "execution_failure"
            raise
        finally:
            reason = reason or stop_reason(list(completed.values()), plan["jobs"], time.monotonic() - started, args.seconds, load_seconds)
            save_report(plan, list(completed.values()), cases, data, reason)
            signal.setitimer(signal.ITIMER_REAL, 0)
    signal.setitimer(signal.ITIMER_REAL, 0)
    if len(completed) != len(plan["jobs"]) or reason:
        print(f"P1 stopped: {reason}; completed outputs preserved. Resume uses the SAME plan and remaining budget.")
        return INCOMPLETE_EXIT_CODE
    print(f"P1 complete: {root() / 'shareable.json'}; step 340 remains exploratory")
    return 0


def run():
    if os.environ.get("DSO2_P1_GPU_APPROVED") != "1":
        raise ValueError("separate owner approval required: DSO2_P1_GPU_APPROVED=1")
    plan = dso2.archive.read(private_root() / "plan.json")
    if not plan["timing"]["feasible_estimate"] or plan["protocol"] != protocol.POLICY:
        raise ValueError("CPU preflight/policy did not pass")
    hourly = plan["hourly_usd"]
    with locked_budget(root(), 3 * hourly, hourly, 3, 180) as budget:
        command = [sys.executable, "-m", "sentinel.eval.dso2_p1", "_worker"]
        code = budget.run(command, "pilot", protocol.VERSION)
        # A hard watchdog cannot run worker finally blocks. Reconstruct only from
        # verified, committed observations; never reload a GPU for reporting.
        inputs = verified_inputs()
        cases = verify_plan(plan, inputs)
        rows = read_observations(plan, cases)
        save_report(plan, rows, cases, inputs[0], None if code == 0 else f"supervisor_exit_{code}")
        print(f"Cumulative reserved-work runtime: {budget.elapsed()/3600:.2f}/3 h; estimated USD {budget.usd(budget.elapsed()):.2f}. EC2 billing continues independently.")
        return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "report", "_worker"))
    parser.add_argument("--hourly-usd", type=float, default=1.861, help="planning rate only; supply your actual GPU instance rate")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not math.isfinite(args.hourly_usd) or args.hourly_usd <= 0:
        parser.error("hourly rate must be finite and positive")
    try:
        if args.stage == "preflight":
            return preflight(args.hourly_usd)
        if args.stage == "run":
            return run()
        if args.stage == "_worker":
            return worker(args)
        plan = dso2.archive.read(private_root() / "plan.json")
        inputs = verified_inputs()
        cases = verify_plan(plan, inputs)
        import fcntl
        with (private_root() / "workflow.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            records = read_observations(plan, cases)
            save_report(plan, records, cases, inputs[0], "cpu_report_only")
        return 0
    except (BudgetExhausted, *dso2.ERRORS) as exc:
        write_json(private_root() / "private-error.json", {"stage": args.stage, "error": type(exc).__name__, "detail": str(exc)})
        print(f"P1 refused ({type(exc).__name__}); private details in {root() / 'private-error.json'}. Existing artifacts preserved.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
