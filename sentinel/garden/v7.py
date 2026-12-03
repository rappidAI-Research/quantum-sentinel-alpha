"""One CPU-only Garden v7 candidate/preflight workflow; never training approval.

Existing governed exports are read-only. New private, content-addressed sidecars,
review packages and approval requests are published atomically without replacing
any previous file. No model is constructed and no source is acquired.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.garden import g1_regions, v7_context, v7_grounding, v7_quality, v7_review, v7_semantics
from sentinel.garden.pipeline import PROJECT_ROOT, load_config
from sentinel.garden.v7_semantics import safe_local_path as safe_path
from sentinel.train.config import load_train_config
from sentinel.train.data import IGNORE_INDEX, encode_target, load_training_data

VERSION = "garden-v7-cpu-preflight-v1"
ROOT = PROJECT_ROOT / "runs/garden/v7-semantic-v1"
CONFIG = PROJECT_ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml"
GARDEN = PROJECT_ROOT / "configs/garden/seed_v6.yaml"
PROTOCOL = PROJECT_ROOT / "docs/GARDEN_V7_PROTOCOL.md"
ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError, ImportError, RecursionError)


def read_json(path):
    path = safe_path(path)
    if path.stat().st_size > 256_000_000:
        raise ValueError("candidate_file_size_limit")
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    """Immutable atomic publication, including under private umask 077."""
    path = safe_path(path)
    payload = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("existing_candidate_artifact_differs")
        return
    fd, temporary = tempfile.mkstemp(prefix=".v7-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path, follow_symlinks=False)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_base():
    # The existing loader checks approval, registry, manifest, every original
    # target/input/chat/patch hash and exact split membership before derivation.
    cfg = load_train_config(safe_path(CONFIG))
    garden = load_config(safe_path(GARDEN))
    safe_path(garden.workdir)
    safe_path(garden.committed_dir)
    data = load_training_data(safe_path(GARDEN), tasks=("detection", "patch"), retain_records=True)
    if data.sha256 != g1_regions.BASE_DATA_SHA256 or data.verified_records.manifest_sha256 != g1_regions.BASE_MANIFEST_SHA256:
        raise ValueError("original_v6_identity_mismatch")
    if data.supervision_layer is not None or data.cohort is not None or cfg.training.seed != 1234:
        raise ValueError("original_e2_configuration_required")
    return cfg, data


def pinned_tokenizer():
    from sentinel.eval.g1_compatibility import load_tokenizer
    return load_tokenizer(None, offline=True)


def public_error(exc):
    # Unknown exception strings can contain source/schema instances/paths.
    known = {"original_v6_identity_mismatch", "protected_path_refused", "symlink_path_refused",
             "existing_candidate_artifact_differs", "original_e2_configuration_required",
             "no_qualified_semantic_training_cohort", "visible_fact_parser_unavailable",
             "semantic_token_or_boundary_failures", "original_token_or_boundary_failures"}
    code = str(exc) if str(exc) in known else (
        "missing_dependency" if isinstance(exc, ImportError) else "missing_file" if isinstance(exc, FileNotFoundError)
        else "missing_field" if isinstance(exc, KeyError) else "validation_failure")
    return {"error_type": type(exc).__name__, "code": code}


def token_audit(tokenizer, examples, records, limit=4096):
    from sentinel.train import field_objective
    from sentinel.eval.parse import parse_model_output
    from sentinel.eval.patch import parse_patch
    from sentinel.garden.render import to_eval_case

    originals = {r["record_id"]: r for r in records}
    encoded, errors = [], []
    for example in examples:
        try:
            target = example["messages"][-1]["content"]
            record = originals[example["record_id"]]
            if example["task"] == "detection":
                if parse_model_output(target, to_eval_case(record), final_only=True).prediction["decision"] == "invalid":
                    raise ValueError("rendered target rejected by existing parser")
            else:
                parse_patch(target, record["input"]["file"])
            item = encode_target(tokenizer, example, "<|im_end|>", verify_boundary=True, normalized=True)
            if len(item.input_ids) > limit:
                raise ValueError("sequence_budget_exceeded_no_truncation")
            encoded.append(item)
        except ERRORS as exc:
            errors.append({"record_id": example["record_id"], "task": example["task"], **public_error(exc), "detail": str(exc)})
    objective = field_objective.audit(encoded, .2)
    private = {"failures": errors, "objective_examples": objective.pop("examples")}
    lengths = [len(e.input_ids) for e in encoded]
    legacy = {}
    for label in ("finding", "no_finding", "abstain"):
        counts = [sum(t != IGNORE_INDEX for t in e.labels) for e in encoded if e.decision == label]
        legacy[label] = {"n": len(counts), "mean_decision_coefficient": sum(10 / (n - 1 + 10) for n in counts) / len(counts) if counts else None}
    public = {"total": len(examples), "verified": len(encoded), "failed": len(errors),
              "failure_types": dict(sorted(Counter(e["error_type"] for e in errors).items())),
              "max_sequence": max(lengths, default=None), "total_sequence_tokens": sum(lengths),
              "supervised_tokens": sum(sum(t != IGNORE_INDEX for t in e.labels) for e in encoded),
              "proposed_normalized_objective": objective, "legacy_e2_coefficients": legacy,
              "semantic_annotation_correctness": "not established by tokenization or parsing"}
    return public, private


def collect(*, sidecar_path=None, reviews_path=None, claims_path=None):
    public = {"version": VERSION, "checks": {}, "evidence": {}, "gpu_approved": False,
              "training_approved": False, "source_acquisition": False, "historical_artifacts_modified": False}
    private, artifacts, values = {"errors": {}}, {}, {}

    def attempt(name, function, dependencies=(), required=True):
        blocked = [key for key in dependencies if public["checks"][key]["status"] != "verified"]
        if blocked:
            public["checks"][name] = {"status": "blocked", "dependencies": blocked, "required": required}
            return None
        try:
            value = function()
        except ERRORS as exc:
            public["checks"][name] = {"status": "missing" if isinstance(exc, FileNotFoundError) else "rejected",
                                      **public_error(exc), "required": required}
            private["errors"][name] = {"type": type(exc).__name__, "detail": str(exc)}
            return None
        values[name] = value
        public["checks"][name] = {"status": "verified", "required": required}
        return value

    def code_identity():
        from sentinel.train.trainer import git_state
        from sentinel.eval.dso2_archive import commit
        state = git_state(PROJECT_ROOT)
        commit({"git": state})
        public["code"] = state
        return state

    attempt("clean_code_identity", code_identity)
    attempt("input_path_boundaries", lambda: [safe_path(path) for path in (sidecar_path, reviews_path, claims_path) if path is not None])
    base = attempt("governed_original_v6", load_base, ("input_path_boundaries",))
    tokenizer = attempt("pinned_tokenizer", pinned_tokenizer)
    if tokenizer:
        public["evidence"]["tokenizer"] = tokenizer[1]
    cfg, data = base if base else (None, None)
    bundle = data.verified_records if data else None
    if data:
        public["evidence"]["base"] = {"data_sha256": data.sha256, "manifest_sha256": bundle.manifest_sha256,
            "examples_by_task": data.examples_by_task, "records": len(data.record_ids), "repositories": data.repositories,
            "validation_unchanged": True, "protected_exports_opened": False}

    def extract():
        excerpts = [{"case_id": r["record_id"], "language": r["input"]["language"], "code": r["input"]["code"], "start_line": 1}
                    for r in sorted([*bundle.train, *bundle.validation], key=lambda x: x["record_id"])]
        result = v7_grounding.extract_visible_facts(excerpts, progress=lambda p: print(
            f"V7 visible facts: {p['completed']}/{p['total']}; available {p['available']}", flush=True))
        public["evidence"]["visible_facts"] = result[1]
        return result[0]

    packets = attempt("visible_fact_extraction", extract, ("governed_original_v6",))

    def parser_ready():
        evidence = public["evidence"]["visible_facts"]
        if not evidence["isolation_available"] or not evidence["parser_probe_passed"]:
            raise ValueError("visible_fact_parser_unavailable")

    attempt("isolated_parser_readiness", parser_ready, ("visible_fact_extraction",))

    def candidates():
        if sidecar_path and claims_path:
            raise ValueError("choose a bound sidecar or candidate claims, not both")
        claims = read_json(claims_path) if claims_path else None
        sidecar = read_json(sidecar_path) if sidecar_path else v7_semantics.build_sidecar(bundle, data.sha256, packets, claims_by_record=claims)
        v7_semantics.verify_grounding(sidecar, bundle, data.sha256, packets)
        artifacts["candidates.json"] = sidecar
        return sidecar

    sidecar = attempt("semantic_sidecar", candidates, ("visible_fact_extraction",))
    ledger = attempt("semantic_review_ledger", lambda: v7_review.load_ledger(safe_path(reviews_path) if reviews_path else None, sidecar), ("semantic_sidecar",))
    if ledger is not None:
        artifacts["reviews.json"] = ledger  # empty is visibly pending, never an attestation
        states = v7_review.reviewed_rows(sidecar, ledger)
        public["evidence"]["review"] = {"status_counts": dict(sorted(Counter(x["status"] for x in states.values()).items())),
            "qualified_review_eligible_train": sum(states[r["record_id"]]["eligibility"]["semantic_training"] for r in bundle.train),
            "historical_147_packages": "unchanged_unresolved"}

    def review_package():
        package = v7_review.build_review_package(sidecar, bundle, sample_size=48, seed=1234)
        artifacts["review-package.json"] = package
        public["evidence"]["review_sample"] = {"cases": len(package["cases"]), **package["policy"],
            "expected_hours": [len(package["cases"]) * m / 60 for m in (10, 25)]}
        return package

    attempt("private_review_package", review_package, ("semantic_sidecar",))

    def quality():
        report, details = v7_quality.audit_quality(bundle, sidecar)
        public["evidence"]["quality"] = report
        artifacts["quality-private.json"] = details

    attempt("dataset_and_shortcut_audit", quality, ("semantic_sidecar",))

    def context():
        from sentinel.garden.pipeline import load_config
        details, report = v7_context.audit_context(bundle, load_config(GARDEN).workdir / "cache/git")
        public["evidence"]["context_extension"] = report
        artifacts["context-private.json"] = details
        if report["status_counts"].get("integrity_refused"):
            raise ValueError("additional_context_provenance_refused")

    attempt("optional_context_extension", context, ("governed_original_v6",), required=False)

    def original_tokens():
        report, details = token_audit(tokenizer[0], data.train + data.validation, bundle.train + bundle.validation)
        public["evidence"]["original_token_objective_audit"] = report
        artifacts["original-token-private.json"] = details
        if report["failed"]:
            raise ValueError("original_token_or_boundary_failures")

    attempt("original_tokens_masks_and_parsers", original_tokens, ("governed_original_v6", "pinned_tokenizer"))

    def matched_views():
        from sentinel.train.semantic import apply_semantic_layer
        control = apply_semantic_layer(data, sidecar, ledger, "control")
        candidate = apply_semantic_layer(data, sidecar, ledger, "candidate")
        if (control.supervision_layer["cohort_manifest"] != candidate.supervision_layer["cohort_manifest"]
                or control.validation != data.validation or candidate.validation != data.validation):
            raise ValueError("matched_cohort_or_validation_differs")
        manifest = control.supervision_layer["cohort_manifest"]
        artifacts["cohort-preview.json"] = manifest
        n = len(control.train)
        public["evidence"]["matched_preview"] = {"examples_by_task": control.examples_by_task,
            "train_tasks": n, "excluded_train_records": len(manifest["excluded_train_records"]),
            "exclusion_reasons": dict(sorted(Counter(r["reason"] for r in manifest["excluded_train_records"]).items())),
            "selected_train_records": len(manifest["selected_train_record_ids"]),
            "cohort_sha256": control.supervision_layer["cohort_sha256"],
            "proposed_epochs": 2, "optimizer_steps_per_arm": 2 * ((n + 15) // 16),
            "validation_tasks": len(control.validation), "training_authorized": False,
            "selection_limit": "reviewed subset may be systematically easier; matched control does not remove external-validity bias"}
        return control, candidate

    views = attempt("matched_cohort_preview", matched_views, ("semantic_sidecar", "semantic_review_ledger"))

    def semantic_tokens():
        if not views[1].train:
            raise ValueError("no_qualified_semantic_training_cohort")
        failures = 0
        for arm, view in zip(("control", "candidate"), views):
            report, details = token_audit(tokenizer[0], view.train + view.validation, bundle.train + bundle.validation)
            public["evidence"][arm + "_token_objective_audit"] = report
            artifacts[arm + "-token-private.json"] = details
            failures += report["failed"]
        if failures:
            raise ValueError("semantic_token_or_boundary_failures")

    attempt("reviewed_semantic_tokens", semantic_tokens, ("matched_cohort_preview", "pinned_tokenizer"))

    def protocol_binding():
        raw = safe_path(PROTOCOL).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        public["evidence"]["prospective_protocol_sha256"] = digest
        artifacts["activation-request.json"] = {"status": "not_authorized", "protocol_sha256": digest,
            "required_owner_decisions": ["reviewed cohort and exclusions", "shared normalized objective", "primary matched exposure",
                                         "calibration and advancement gates", "GPU smoke/training/evaluation budgets"],
            "existing_authorization": "CPU candidate preparation only", "receipt": None}
        return digest

    attempt("prospective_protocol_binding", protocol_binding)
    public["technical_blockers"] = [name for name, check in public["checks"].items()
                                    if check["required"] and check["status"] != "verified"]
    public["scientific_blockers"] = ["prospective_protocol_requires_owner_freeze", "separate_GPU_training_authorization_absent",
        "independent_confirmation_data_not_authorized_or_adjudicated"]
    if views is None or not views[1].train:
        public["scientific_blockers"].insert(0, "qualified_semantic_review_and_matched_training_cohort_pending")
    public["candidate_artifacts_created"] = sidecar is not None
    public["ready_for_training"] = False
    public["next_action"] = "review aggregate blockers, then qualified local semantic review; no GPU command"
    # Technical evidence is a separate immutable receipt, never owner approval.
    # It binds the actual matched configurations and re-encoded masks; downstream
    # training cannot bypass this preflight with a schema-valid sidecar alone.
    if not public["technical_blockers"]:
        def readiness():
            from dataclasses import replace
            from sentinel.train.semantic import activation_bindings, build_readiness
            receipt = build_readiness(views, tokenizer[0], tokenizer[1], public)
            artifacts["training-readiness.json"] = receipt
            # A concrete, unsigned request; no actor, attestation or activate flag.
            artifacts["activation-request.json"]["proposed_bindings"] = {
                arm: activation_bindings(
                    load_train_config(PROJECT_ROOT / f"configs/train/qlora_ornith15_9b_v7_semantic_{arm}.yaml"),
                    replace(view, readiness_sha256=canonical_sha256(receipt),
                            encoding_digests=receipt["arms"][arm]["encoding_digests"]))
                for arm, view in zip(("control", "candidate"), views)
            }
        attempt("training_readiness_receipt", readiness)
        public["technical_blockers"] = [name for name, check in public["checks"].items()
                                        if check["required"] and check["status"] != "verified"]
    return public, private, artifacts


def publish(public, private, artifacts):
    root = safe_path(ROOT)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = canonical_sha256({"public": public, "private": private, "artifacts": artifacts})
    destination = root / "preflights" / identity
    safe_path(destination).mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, value in {**artifacts, "private.json": private, "shareable.json": public}.items():
        atomic_json(destination / name, value)
    print(f"Garden v7: candidate preparation {'completed' if public['candidate_artifacts_created'] else 'blocked'}; training NOT authorized")
    print(f"Shareable aggregate: {destination / 'shareable.json'}")
    print(f"Private candidate/review files remain in: {destination}")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight",))
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--claims", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        import fcntl
        root = safe_path(ROOT)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = safe_path(root / "preflight.lock")
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            public, private, artifacts = collect(sidecar_path=args.sidecar, reviews_path=args.reviews, claims_path=args.claims)
            publish(public, private, artifacts)
        return 2 if public["technical_blockers"] or public["scientific_blockers"] else 0
    except ERRORS as exc:
        # No raw exception/schema/source text in terminal. Preserve old outputs.
        print(f"Garden v7 refused ({public_error(exc)['code']}); no training or existing artifact modification.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
