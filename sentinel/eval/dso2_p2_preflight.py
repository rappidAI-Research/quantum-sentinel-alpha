"""Dependency-aware CPU diagnostics for the existing P2 preflight.

Historical inputs are read-only. Independent gates still run after a failure;
dependent gates are explicitly blocked, never treated as passed. No model loads.
"""
from __future__ import annotations

from collections import Counter

from sentinel.eval import dso2, dso2_p2 as p2, g1_compatibility
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.research_budget import write_json

VERSION = "dso2-p2-preflight-diagnostics-v1"


def public_error(exc):
    # Never echo exception text, paths, unknown keys, rows or schema instances.
    known = {
        "recorded score summary differs": "score_summary_mismatch",
        "score source differs from verified cases or uses an unsupported historical layout": "score_source_layout_or_identity_mismatch",
        "original calibration source link differs": "calibration_source_mismatch",
        "original calibration cannot be reproduced from verified validation scores": "calibration_values_mismatch",
        "P2 requires the unchanged original E2 calibration maximum FPR 0.15": "calibration_policy_mismatch",
        "historical generated contract differs": "generated_contract_mismatch",
        "historical runtime or reportability proof incomplete": "generated_runtime_unverified",
        "historical calibration binding differs": "generated_calibration_mismatch",
        "historical output cannot reproduce prediction (including truncated archives)": "generated_output_mismatch",
        "historical recorded metrics differ": "generated_metrics_mismatch",
        "historical adapter digest or prompt differs": "generated_adapter_mismatch",
        "historical training identity differs": "training_identity_mismatch",
        "historical adapter differs": "adapter_identity_mismatch",
        "P2 original input exceeds context limit; truncation is forbidden": "original_input_overflow",
        "insufficient_genuine_context_and_exact_matched_control_coverage": "context_coverage_insufficient",
        "verified_original_e2_latency_missing": "verified_timing_missing",
        "two_hour_estimate_exceeded": "two_hour_estimate_exceeded",
        "original E2 score-token contract differs from pinned tokenizer": "historical_token_ids_mismatch",
        "existing P2 plan differs; preserved, no silent refreeze": "existing_plan_incompatible",
        "P2 context isolation or parser probe unavailable": "isolated_parser_unavailable",
    }
    category = ("missing_dependency" if isinstance(exc, ImportError) else "missing_file" if isinstance(exc, FileNotFoundError)
                else "missing_field" if isinstance(exc, KeyError) else "validation_failure")
    result = {"error_type": type(exc).__name__, "code": known.get(str(exc), category)}
    fields = {"source", "by_source", "git", "cases", "rows", "summary", "model", "adapter", "backend", "verification",
              "predictions", "latency_seconds", "prompt_tokens", "generated_tokens", "calibration", "scores",
              "decision_token_ids", "base_revision", "adapter_model_sha256", "weights_sha256", "config_sha256"}
    if isinstance(exc, KeyError) and len(exc.args) == 1 and isinstance(exc.args[0], str) and exc.args[0] in fields:
        result["field"] = exc.args[0]
    return result


def collect(hourly):
    public = {"format": VERSION, "checks": {}, "evidence": {}, "gpu_approved": False,
              "scope": "read-only CPU verification; no inference or source acquisition"}
    private = {"format": VERSION, "errors": {}}
    values = {}

    def attempt(name, function, dependencies=()):
        blocked = [key for key in dependencies if public["checks"][key]["status"] != "verified"]
        if blocked:
            public["checks"][name] = {"status": "blocked", "dependencies": blocked}
            return None
        try:
            value = function()
        except (ImportError, *dso2.ERRORS) as exc:
            public["checks"][name] = {"status": "missing" if isinstance(exc, FileNotFoundError) else "rejected", **public_error(exc)}
            private["errors"][name] = {"type": type(exc).__name__, "detail": str(exc)}
            return None
        public["checks"][name] = {"status": "verified"}
        values[name] = value
        return value

    def clean_git():
        state = p2.git_state()
        dso2.archive.commit({"git": state})
        return state

    attempt("clean_code", clean_git)
    governed = attempt("governed_full_cohort", p2.governed_inputs)
    # Small cached tokenizer files only, independently diagnosable even if a
    # historical score or checkpoint fails. No CUDA/model construction.
    tokenizer = attempt("pinned_tokenizer", lambda: g1_compatibility.load_tokenizer(None, offline=True))
    data, cfg = governed if governed is not None else (None, None)
    cohort = attempt("validation_cohort", lambda: p2.compare.read_cohort(data.verified_records, "validation"), ("governed_full_cohort",))
    checkpoint = attempt("original_checkpoint", lambda: p2.checkpoint_inputs(data, cfg), ("governed_full_cohort",))
    path = p2.compare.reference_file(1234, "validation", cfg.run_name) if cfg else None
    raw = attempt("reference_document", lambda: dso2.archive.read(path), ("governed_full_cohort",))
    source = attempt("source_layout_diagnostic", lambda: dso2.score_source_diagnostics(raw, cohort), ("reference_document", "validation_cohort"))
    if source is not None:
        public["evidence"]["historical_score_source"] = source
    attempt("score_semantics", lambda: dso2.verify_score_semantics(raw, cohort), ("reference_document", "validation_cohort"))
    history = attempt("score_lineage", lambda: dso2.history_scores(path, cohort, cfg, data),
                      ("reference_document", "validation_cohort", "original_checkpoint"))
    if history is not None:
        public["evidence"]["historical_provenance"] = history["historical_provenance"]
    attempt("frozen_e2_reference", lambda: p2.compare._read_reference(1234, cohort, *checkpoint, path),
            ("reference_document", "validation_cohort", "original_checkpoint"))
    calibration = attempt("calibration_consistency", lambda: p2.calibration_inputs(cfg, checkpoint[1], path),
                          ("reference_document", "original_checkpoint"))

    def token_contract():
        if raw["decision_token_ids"] != tokenizer[1]["e2_decision_token_ids"]:
            raise ValueError("original E2 score-token contract differs from pinned tokenizer")
        return {"decision_ids_match": True, "stop_ids": tokenizer[1]["stop_ids"]}

    contract = attempt("historical_token_contract", token_contract, ("reference_document", "pinned_tokenizer"))
    if contract is not None:
        public["evidence"]["token_contract"] = contract
    cases = attempt("frozen_selection", lambda: p2.protocol.select(cohort.cases), ("validation_cohort",))

    def retrieve():
        selected = {c["case_id"] for c in cases}
        bundle = data.verified_records
        records = [r for r in bundle.validation if r["record_id"] in selected]
        return p2.context.retrieve_context(records, bundle.manifest, p2.compare.WORK / "cache/git")

    context = attempt("authorized_context", retrieve, ("governed_full_cohort", "frozen_selection"))
    if context is not None:
        public["evidence"]["retrieval"] = context[1]
        private["context"] = context[0]

    def isolation():
        if not context[1].get("isolation_available") or not context[1].get("parser_probe_passed"):
            raise ValueError("P2 context isolation or parser probe unavailable")
        return True

    attempt("context_isolation", isolation, ("authorized_context",))

    def original_tokens():
        errors, lengths = {}, []
        for case in cases:
            try:
                encoded = p2.tokens.encode_case(tokenizer[0], case)
                size = len(encoded["input_ids"]) + 1
                if size > min(p2.tokens.CONTEXT_LIMIT, tokenizer[1]["context_tokens"]):
                    raise ValueError("P2 original input exceeds context limit; truncation is forbidden")
                lengths.append(size)
            except dso2.ERRORS as exc:
                errors[case["case_id"]] = {**public_error(exc), "detail": str(exc)}
        private["original_token_errors"] = errors
        public["evidence"]["original_tokens"] = {"cases": len(cases), "valid": len(lengths), "failures": len(errors),
            "max_valid_sequence_with_decision": max(lengths, default=None),
            "failure_codes": dict(sorted(Counter(e["code"] for e in errors.values()).items()))}
        if errors:
            raise ValueError("original token audit failed; all affected cases recorded privately")
        return True

    attempt("original_token_boundaries", original_tokens, ("frozen_selection", "pinned_tokenizer"))
    prepared = attempt("context_token_matching", lambda: p2.tokens.plan_inputs(cases, context[0], data.verified_records.train,
                       data.verified_records.manifest, tokenizer),
                       ("authorized_context", "original_token_boundaries"))

    def coverage():
        ready = {c["case_id"] for c in cases if all(not j["planned_missing"] for j in prepared["jobs"] if j["source_case_id"] == c["case_id"])}
        result = p2.protocol.context_coverage(cases, ready)
        public["evidence"]["coverage"] = result
        public["evidence"]["token_audit"] = {key: prepared["tokens"][key] for key in (
            "max_input_tokens", "max_added_tokens", "missing_counts", "scoring_workspace")}
        private["context_details"] = prepared["context_details"]
        if not result["passed"]:
            raise ValueError("insufficient_genuine_context_and_exact_matched_control_coverage")
        return result

    attempt("context_coverage", coverage, ("context_token_matching",))
    timing = attempt("historical_timing", lambda: p2.historical_timing({"cfg": cfg, "data": data, "cohort": cohort}),
                     ("governed_full_cohort", "validation_cohort"))
    if timing is not None:
        private["historical_timing"] = timing
        # Rejections contain private paths and exception details; expose only
        # counts/types, never the raw strings supplied by historical artifacts.
        public["evidence"]["timing_sources"] = {"usable": timing["measurement"] is not None,
            "rejected_candidates": len(timing["rejected"]),
            "rejection_types": dict(sorted(Counter(r["type"] for r in timing["rejected"]).items())),
            "rejection_codes": dict(sorted(Counter(r.get("diagnostic", {}).get("code", "unclassified") for r in timing["rejected"]).items())),
            "missing_fields": dict(sorted(Counter(r["diagnostic"]["field"] for r in timing["rejected"] if "field" in r.get("diagnostic", {})).items()))}

    def feasible():
        estimate = p2.timing_estimate(timing["measurement"], prepared)
        public["evidence"]["timing"] = estimate
        if not estimate["feasible_estimate"]:
            raise ValueError(estimate.get("reason", "two_hour_estimate_exceeded"))
        return estimate

    attempt("two_hour_feasibility", feasible, ("historical_timing", "context_token_matching"))
    plan = None
    # Preserve the old detailed noncoverage plan when provenance is valid even
    # if coverage/time refuse execution. Never build one from rejected scores.
    required = ("clean_code", "score_lineage", "frozen_e2_reference", "calibration_consistency",
                "historical_token_contract", "context_token_matching", "historical_timing")

    def build_plan():
        if calibration["reference_sha256"] != history["sha256"]:
            raise ValueError("reference score bytes changed during preflight")
        inputs = {"data": data, "cfg": cfg, "cohort": cohort, "adapter": checkpoint[0], "identity": checkpoint[1],
                  **calibration, "historical_score_provenance": history["historical_provenance"]}
        return p2.make_plan(inputs, *context, values["clean_code"], hourly, timing, prepared=prepared)

    plan = attempt("bound_plan", build_plan, required)
    if plan is not None:
        public["evidence"]["plan"] = p2.shareable_preflight(plan)

    def state_compatibility():
        from sentinel.eval import dso2_p2_runtime as runtime
        root = p2.private_root()
        old = root / "plan.json"
        if old.exists():
            if dso2.archive.read(old) != plan:
                raise ValueError("existing P2 plan differs; preserved, no silent refreeze")
        elif (root / "observations.checkpoint").exists() or (root / "budget.json").exists():
            raise ValueError("P2 outputs exist without their immutable plan")
        rows = runtime.read_observations(plan, cases)
        public["evidence"]["completed_observations"] = len(rows)
        ledger = root / "budget.json"
        state = runtime.budget_state(dso2.archive.read(ledger), hourly) if ledger.exists() else {
            "recorded_seconds": 0., "remaining_seconds_upper_bound": 7200., "reservation_pending_recovery": False,
            "recovery_performed": False}
        public["evidence"]["existing_budget"] = state
        if state["remaining_seconds_upper_bound"] < 1:
            raise ValueError("P2 persistent budget is exhausted")
        return state

    attempt("existing_pilot_state", state_compatibility, ("bound_plan",))
    public["blockers"] = [key for key, check in public["checks"].items() if check["status"] != "verified"]
    public["ready"] = not public["blockers"] and plan is not None and not plan["blockers"]
    return plan, public, private


def write_once(path, value):
    if path.exists():
        if dso2.archive.read(path) != value:
            raise ValueError("existing P2 diagnostic differs; preserved")
    else:
        write_json(path, value)


def publish(public, private):
    """New content-addressed, atomic private outputs; existing bytes untouched."""
    destination = p2.private_root() / "diagnostics" / canonical_sha256({"public": public, "private": private})
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, value in (("shareable.json", public), ("private.json", private)):
        write_once(destination / name, value)
    print(f"P2 CPU diagnostics: {'READY' if public['ready'] else 'BLOCKED'}; gates {dict(Counter(c['status'] for c in public['checks'].values()))}")
    print(f"Code-free diagnostic report: {destination / 'shareable.json'}")
    return destination
