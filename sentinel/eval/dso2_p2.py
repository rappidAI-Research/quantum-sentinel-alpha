"""CPU freeze and separately approved E2 semantic-context mechanism pilot.

No cache reconstruction, source acquisition, model loading or CUDA in preflight.
Only new, private P2 outputs are written. Historical inputs stay read-only.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import Counter
from pathlib import Path

from sentinel.eval import dso2, dso2_analysis as analysis, dso2_history
from sentinel.eval import dso2_p2_context as context, dso2_p2_protocol as protocol, dso2_p2_tokens as tokens
from sentinel.eval import g1_compare as compare, decision_scores as scores
from sentinel.eval.backends import package_versions
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.io import case_set_sha256
from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
from sentinel.eval.research_budget import BudgetExhausted, write_json
from sentinel.eval.runner import git_state


def root():
    return compare.PROJECT_ROOT / "runs/eval/dso2/p2-semantic-context-v1"


def private_root():
    path = dso2.archive.safe_path(root())
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    dso2.guard_tree(path)
    return path


def governed_inputs():
    """Original FULL-cohort E2, never the reduced control or a G1 adapter."""
    dso2.guard_data()
    data = compare.load_data(None, legacy=True)
    cfg = compare.config_for(1234, legacy=True)
    if data.cohort or data.supervision_layer or cfg.training.seed != 1234:
        raise ValueError("P2 requires the original full-cohort E2 seed 1234")
    return data, cfg


def checkpoint_inputs(data, cfg):
    checkpoint = cfg.output_dir / "checkpoints/step-000200"
    dso2.guard_tree(checkpoint)
    dso2.archive.read(cfg.output_dir / "run.json")
    adapter, identity = compare._pinned_checkpoint(1234, data, legacy=True, step=200)
    return adapter, identity


def calibration_inputs(cfg, identity, raw_path):
    """Reproduce the unchanged historical calibration; no artifact writes.

    This verifies internal consistency. Usability additionally requires the
    independently verified source scores/cohort/checkpoint in verified_inputs.
    """
    reference_sha256 = dso2.archive.digest(raw_path)
    cal_path = raw_path.parent.parent / "calibration" / raw_path.name
    calibration = dso2.archive.read(cal_path)
    if calibration["max_fpr"] != .15:
        raise ValueError("P2 requires the unchanged original E2 calibration maximum FPR 0.15")
    raw = dso2.archive.read(raw_path)
    expected = scores.calibration_document(raw, calibration["max_fpr"])
    if "scores" in calibration:
        source = calibration["scores"]
        if (set(source) != {"path", "sha256"} or source["sha256"] != reference_sha256
                or Path(source["path"]).parts[-2:] != raw_path.parts[-2:]):
            raise ValueError("original calibration source link differs")
        expected["scores"] = source
    if calibration != expected:
        raise ValueError("original calibration cannot be reproduced from verified validation scores")
    bias = scores.check_calibration(calibration, model_id=cfg.model_id, revision=cfg.revision,
        quantization="none", dtype="bfloat16", adapter_weights_sha256=identity["weights_sha256"])
    if not math.isfinite(bias):
        raise ValueError("original calibration bias is nonfinite")
    return {"calibration": calibration, "bias": bias,
            "calibration_sha256": dso2.archive.digest(cal_path), "reference_sha256": reference_sha256,
            "reference_decision_ids": raw["decision_token_ids"]}


def verified_inputs():
    data, cfg = governed_inputs()
    adapter, identity = checkpoint_inputs(data, cfg)
    validation = compare.read_cohort(data.verified_records, "validation")
    raw_path = compare.reference_file(1234, "validation", cfg.run_name)
    verified = dso2.history_scores(raw_path, validation, cfg, data)
    # Also retain the original registered E2 pair-reference compatibility check.
    compare._read_reference(1234, validation, adapter, identity, raw_path)
    # Original TO1 calibration policy, scripts/to1_gpu.sh and TO1 protocol §6.
    # A self-consistent newly retuned file must not replace the historical policy.
    calibration = calibration_inputs(cfg, identity, raw_path)
    if calibration["reference_sha256"] != verified["sha256"]:
        raise ValueError("reference score bytes changed during verification")
    return {"data": data, "cfg": cfg, "adapter": adapter, "identity": identity,
            "cohort": validation, **calibration,
            "historical_score_provenance": verified["historical_provenance"]}


def backend_spec(inputs):
    return inputs["cfg"], inputs["adapter"]


def binding(inputs):
    data, cfg, identity = (inputs[k] for k in ("data", "cfg", "identity"))
    return {"data_sha256": data.sha256, "manifest_sha256": data.verified_records.manifest_sha256,
            "validation_sha256": inputs["cohort"].source_sha256,
            "cases_sha256": case_set_sha256(inputs["cohort"].cases),
            "model": {"id": cfg.model_id, "revision": cfg.revision, "dtype": "bfloat16", "quantization": "none", "seed": 1234},
            "checkpoint_step": 200, "training_config_sha256": cfg.sha256,
            "adapter": {k: identity[k] for k in ("weights_sha256", "config_sha256", "base_revision")},
            "calibration_sha256": inputs["calibration_sha256"], "bias": inputs["bias"],
            "reference_sha256": inputs["reference_sha256"], "prompt_sha256": prompt_sha256(PROMPT_VERSION)}


def historical_timing(inputs):
    """Use a verified original E2 generated artifact as a conservative scoring proxy."""
    cfg, data = inputs["cfg"], inputs["data"]
    folder = compare.PROJECT_ROOT / "runs/eval/to1/decision_w10"
    candidates, rejected = [], []
    development = None
    for path in sorted(dso2.archive.safe_path(folder / "runs").glob("*.json")):
        try:
            doc = dso2.archive.read(path)
            parts = Path((doc.get("model", {}).get("adapter") or {}).get("path", "")).parts
            if parts[-4:] != (cfg.run_name, "checkpoints", "step-000200", "adapter"):
                continue
            if not doc.get("calibration"):
                continue
            if development is None:
                development = compare.read_cohort(data.verified_records, "development")
            value = dso2_history.generated(path, development, cfg, data, inputs["cohort"], folder)
            rows = value["document"]["predictions"]
            latencies, prompts = [r["latency_seconds"] for r in rows], [r["prompt_tokens"] for r in rows]
            if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in latencies + prompts):
                raise ValueError("historical runtime measurements incomplete")
            candidates.append({"sha256": value["sha256"], "p90_seconds": analysis.distribution(latencies)["p90"],
                               "max_seconds": max(latencies), "median_prompt_tokens": analysis.distribution(prompts)["median"]})
        except dso2.ERRORS as exc:
            from sentinel.eval.dso2_p2_preflight import public_error
            rejected.append({"path": str(path), "type": type(exc).__name__, "detail": str(exc),
                             "diagnostic": public_error(exc)})
    # Deterministic conservative choice; never choose the fastest artifact after outcomes.
    chosen = max(candidates, key=lambda x: (x["p90_seconds"], x["sha256"])) if candidates else None
    return {"measurement": chosen, "rejected": rejected}


def timing_estimate(measurement, prepared):
    if measurement is None:
        return {"feasible_estimate": False, "reason": "verified_original_e2_latency_missing",
                "estimated_seconds": None, "ceiling_seconds": 7200}
    # Full-response p90 includes generation. Square the prompt-length increase as
    # a conservative prefill proxy; it is not a measured P2 throughput guarantee.
    encodings = list(prepared["encodings"].values())
    seconds = sum(measurement["p90_seconds"] * max(1., e["prompt_tokens"] / measurement["median_prompt_tokens"]) ** 2
                  for e in encodings) * protocol.POLICY["timing_safety_factor"] + protocol.POLICY["load_reserve_seconds"]
    return {"feasible_estimate": seconds <= 7200, "estimated_seconds": seconds, "ceiling_seconds": 7200,
            "load_reserve_seconds": protocol.POLICY["load_reserve_seconds"], "source_sha256": measurement["sha256"],
            "method": "verified E2 full-response p90; squared prompt inflation; 25% margin; 20-min load reserve",
            "limitation": "proxy only; first eight complete case blocks must confirm remaining feasibility"}


def make_plan(inputs, retrieved, retrieval_audit, git, hourly, timing, tokenizer=None, *, prepared=None):
    cases = protocol.select(inputs["cohort"].cases)
    bundle = inputs["data"].verified_records
    if prepared is None:
        prepared = tokens.plan_inputs(cases, retrieved, bundle.train, bundle.manifest, tokenizer)
    if prepared["tokens"]["decision_token_ids"] != inputs["reference_decision_ids"]:
        raise ValueError("original E2 score-token contract differs from pinned tokenizer")
    labels = Counter(c["expected_decision"] for c in cases)
    ready = {c["case_id"] for c in cases
             if all(not j["planned_missing"] for j in prepared["jobs"] if j["source_case_id"] == c["case_id"])}
    coverage = protocol.context_coverage(cases, ready)
    estimate = timing_estimate(timing["measurement"], prepared)
    blockers = []
    if not coverage["passed"]:
        blockers.append("insufficient_genuine_context_and_exact_matched_control_coverage")
    if not estimate["feasible_estimate"]:
        blockers.append(estimate.get("reason", "two_hour_estimate_exceeded"))
    return {"protocol": protocol.POLICY, "git": git, "packages": package_versions(), "binding": binding(inputs),
            "historical_score_provenance": inputs["historical_score_provenance"],
            "case_ids": [c["case_id"] for c in cases], "selection_sha256": case_set_sha256(cases),
            "labels": dict(labels), "languages": dict(Counter(c["language"] for c in cases)),
            **prepared, "retrieval": retrieved, "retrieval_audit": retrieval_audit,
            "coverage": coverage, "timing": estimate, "historical_timing": timing,
            "blockers": blockers, "hourly_usd": hourly}


def shareable_preflight(plan):
    return {"protocol": protocol.VERSION, "plan_sha256": canonical_sha256(plan),
            "historical_score_provenance": plan["historical_score_provenance"],
            "labels": plan["labels"], "languages": plan["languages"], "coverage": plan["coverage"],
            "planned_outputs": len(plan["jobs"]), "planned_missing": dict(Counter(j["planned_missing"] for j in plan["jobs"] if j["planned_missing"])),
            "retrieval": plan["retrieval_audit"], "timing": plan["timing"],
            "token_audit": {k: plan["tokens"][k] for k in ("identity", "decision_token_ids", "max_input_tokens",
                "max_added_tokens", "encoding_sha256", "scoring_workspace")},
            "blockers": plan["blockers"], "gpu_approved": False, "gpu_ceiling_usd": 2 * plan["hourly_usd"],
            "model": "original full-cohort E2 seed 1234 step 200; BF16; original calibration",
            "generated_response_metrics": "not measured: score-only pilot",
            "next": "resolve listed context/provenance/feasibility blockers without replacing sources" if plan["blockers"]
                    else "owner reviews frozen report and separately approves at most two GPU hours"}


def case_for_job(case, job, plan):
    return tokens.case_for_job(case, job, plan)


def encode_job(tokenizer, case, job, plan):
    return tokens.encode_case(tokenizer, case_for_job(case, job, plan))


def verify_plan(plan, inputs):
    if type(plan.get("hourly_usd")) not in (int, float) or not math.isfinite(plan["hourly_usd"]) or plan["hourly_usd"] <= 0:
        raise ValueError("P2 frozen hourly rate must be finite and positive")
    if (plan["protocol"] != protocol.POLICY or plan["git"] != git_state() or plan["packages"] != package_versions()
            or plan["binding"] != binding(inputs) or plan["blockers"] or not plan["timing"]["feasible_estimate"]):
        raise ValueError("P2 frozen code, inputs, calibration or feasibility differs")
    cases = protocol.select(inputs["cohort"].cases)
    if plan["case_ids"] != [c["case_id"] for c in cases] or plan["selection_sha256"] != case_set_sha256(cases):
        raise ValueError("P2 validation membership changed")
    # Revalidate bytes and approvals, without rerunning outcome-dependent selection.
    selected = {c["case_id"] for c in cases}
    bundle = inputs["data"].verified_records
    records = [r for r in bundle.validation if r["record_id"] in selected]
    retrieved, audit = context.retrieve_context(records, bundle.manifest, compare.WORK / "cache/git")
    rebuilt = make_plan(inputs, retrieved, audit, plan["git"], plan["hourly_usd"], historical_timing(inputs))
    if rebuilt != plan:
        raise ValueError("P2 context, tokenizer, donor selection or frozen plan changed")
    return cases


def save_report(plan, rows, cases, inputs, reason=None):
    metadata = analysis.features(cases, inputs["data"].verified_records.manifest)
    report = protocol.summarize(rows, cases, metadata, inputs["bias"])
    report.update(plan_sha256=canonical_sha256(plan), stopped=reason, resumable=not report["complete"])
    write_json(private_root() / "shareable.json", report)
    return report


def preflight(hourly, *, diagnostic_only=False):
    from sentinel.eval.dso2_p2_preflight import collect, publish, write_once

    print("P2 CPU: checking all independent provenance, context, tokenizer and budget gates", flush=True)
    plan, diagnostic, private = collect(hourly)
    publish(diagnostic, private)
    if diagnostic_only or plan is None:
        print("P2 diagnostic only: no inference plan activated or changed.", flush=True)
        return 0 if diagnostic["ready"] else 2
    destination = private_root() / "preflights" / canonical_sha256(plan)
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = shareable_preflight(plan)
    write_once(destination / "private-plan.json", plan)
    write_once(destination / "shareable.json", report)
    print(f"P2 context coverage: {plan['coverage']}; blockers: {plan['blockers']}", flush=True)
    print(f"Code-free report: {destination / 'shareable.json'}")
    if plan["blockers"] or not diagnostic["ready"]:
        print("P2 BLOCKED. No inference plan activated; no missing context fabricated. See DSO2_P2_PROTOCOL.md remediation.")
        return 2
    path = private_root() / "plan.json"
    if path.exists():
        if dso2.archive.read(path) != plan:
            raise ValueError("existing P2 plan differs; preserved, no silent refreeze")
    else:
        write_json(path, plan)
    print("P2 CPU passed. Plan frozen; GPU approval still required. No model loaded.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "diagnose", "run", "report", "_worker"))
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not math.isfinite(args.hourly_usd) or args.hourly_usd <= 0:
        parser.error("hourly rate must be finite and positive")
    try:
        if args.stage in ("preflight", "diagnose"):
            import fcntl
            with (private_root() / "workflow.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return preflight(args.hourly_usd, diagnostic_only=args.stage == "diagnose")
        from sentinel.eval import dso2_p2_runtime as runtime
        if args.stage == "run":
            return runtime.run()
        if args.stage == "_worker":
            return runtime.worker(args)
        return runtime.report()
    except (BudgetExhausted, *dso2.ERRORS) as exc:
        if args.stage in ("preflight", "diagnose"):
            from sentinel.eval.dso2_p2_preflight import VERSION, public_error, publish
            try:
                publish({"format": VERSION, "ready": False, "gpu_approved": False,
                         "checks": {"preflight_setup": {"status": "rejected", **public_error(exc)}},
                         "blockers": ["preflight_setup"]},
                        {"format": VERSION, "errors": {"preflight_setup": {"type": type(exc).__name__, "detail": str(exc)}}})
            except dso2.ERRORS:
                print("P2 refused; cannot safely write the private diagnostic. No plan changed.", file=sys.stderr)
            return 2
        write_json(private_root() / "private-error.json", {"stage": args.stage, "error": type(exc).__name__, "detail": str(exc)})
        print(f"P2 refused ({type(exc).__name__}); details only in {root() / 'private-error.json'}. Historical artifacts preserved.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
