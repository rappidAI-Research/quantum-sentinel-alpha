"""Composed CPU preflight using historical writer contracts and public-safe code.

Only parser extraction and environment identity are substituted: the real governed
loader, sidecar binding, review gates, quality audit, renderer and masks execute.
No test here obtains private source, model weights, or training authorization.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sentinel.train import trainer
from sentinel.eval.sandbox import IsolationUnavailable
from sentinel.garden import v7, v7_context, v7_semantics
from sentinel.garden._v7_fact_worker import analyze
from sentinel.train import data as train_data
from tests.test_garden_v7_training import OffsetTokenizer, synthetic_reviewed_sidecar
from tests.train_fixtures import GardenWorkdir, approved_registry


@pytest.fixture
def composed(monkeypatch, tmp_path):
    garden = GardenWorkdir().write()
    monkeypatch.setattr(train_data, "load_registry", approved_registry)
    monkeypatch.setattr(train_data, "load_approvals", lambda: garden.approvals)
    data = train_data.load_training_data(garden.config_path, tasks=("detection", "patch"), retain_records=True)
    # Synthetic cohort identity substitutes only frozen production hash constants.
    monkeypatch.setattr(v7.g1_regions, "BASE_DATA_SHA256", data.sha256)
    monkeypatch.setattr(v7.g1_regions, "BASE_MANIFEST_SHA256", data.verified_records.manifest_sha256)
    monkeypatch.setattr(v7, "GARDEN", garden.config_path)
    monkeypatch.setattr(v7, "ROOT", tmp_path / "candidates")
    protocol = tmp_path / "protocol.md"
    protocol.write_text("Synthetic prospective protocol fixture; no training approval.\n")
    monkeypatch.setattr(v7, "PROTOCOL", protocol)
    monkeypatch.setattr(trainer, "git_state", lambda root: {"commit": "a" * 40, "dirty": False})
    monkeypatch.setattr(v7, "pinned_tokenizer", lambda: (OffsetTokenizer(), {"fixture": "character-offsets-only"}))
    seen = []

    def extract(excerpts, **kwargs):
        expected = {r["record_id"]: r["input"]["code"] for r in data.verified_records.train + data.verified_records.validation}
        assert {r["case_id"] for r in excerpts} == set(expected)
        assert all(r["code"] == expected[r["case_id"]] for r in excerpts)
        seen.extend(r["case_id"] for r in excerpts)
        # Host parser invocation is exclusively synthetic fixture code.
        packets = {r["case_id"]: analyze({key: r[key] for key in ("code", "language", "start_line")}) for r in excerpts}
        return packets, {"isolation_available": True, "parser_probe_passed": True,
                         "fixture_only": True, "cases": len(packets), "facts_available_cases": len(packets)}

    monkeypatch.setattr(v7.v7_grounding, "extract_visible_facts", extract)
    monkeypatch.setattr(v7_context, "load_registry", approved_registry)
    monkeypatch.setattr(v7_context, "load_approvals", lambda: garden.approvals)

    def no_context_runtime():
        raise IsolationUnavailable("synthetic optional runtime unavailable")

    monkeypatch.setattr(v7_context, "ContainerExecutor", lambda: SimpleNamespace(preflight=no_context_runtime))
    try:
        yield SimpleNamespace(garden=garden, data=data, seen=seen, root=tmp_path)
    finally:
        garden.cleanup()


def snapshot_files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def nested_strings(value):
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in [str(k), *nested_strings(v)]]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in nested_strings(item)]
    return [value] if isinstance(value, str) else []


def reviewed_paths(composed):
    # These synthetic attestations exist only in the public-safe test fixture.
    sidecar, reviews = synthetic_reviewed_sidecar(composed.data)
    paths = composed.root / "synthetic-sidecar.json", composed.root / "synthetic-reviews.json"
    for path, value in zip(paths, (sidecar, reviews)):
        path.write_text(json.dumps(value))
    return {"sidecar_path": paths[0], "reviews_path": paths[1]}


def test_pending_composed_chain_keeps_all_candidates_and_validation(composed):
    before = snapshot_files(composed.garden.root)
    public, private, artifacts = v7.collect()
    for name in ("governed_original_v6", "pinned_tokenizer", "visible_fact_extraction", "isolated_parser_readiness",
                 "semantic_sidecar", "semantic_review_ledger", "private_review_package", "dataset_and_shortcut_audit",
                 "original_tokens_masks_and_parsers", "matched_cohort_preview", "prospective_protocol_binding"):
        assert public["checks"][name]["status"] == "verified", (name, private)
    records = composed.data.verified_records.train + composed.data.verified_records.validation
    assert set(composed.seen) == {r["record_id"] for r in records}
    assert len(artifacts["candidates.json"]["records"]) == len(records)
    assert artifacts["reviews.json"]["reviews"] == []
    assert public["evidence"]["review"]["qualified_review_eligible_train"] == 0
    assert public["evidence"]["matched_preview"]["train_tasks"] == 0
    assert public["evidence"]["matched_preview"]["validation_tasks"] == len(composed.data.validation)
    assert public["checks"]["reviewed_semantic_tokens"]["code"] == "no_qualified_semantic_training_cohort"
    assert not public["ready_for_training"] and not public["training_approved"] and not public["gpu_approved"]
    assert public["evidence"]["original_token_objective_audit"]["failed"] == 0
    assert before == snapshot_files(composed.garden.root)


def test_multiple_independent_failures_are_reported_without_source_access(composed, monkeypatch):
    def missing_tokenizer():
        raise FileNotFoundError("PRIVATE tokenizer location /private/raw-identifier")
    monkeypatch.setattr(v7, "pinned_tokenizer", missing_tokenizer)
    monkeypatch.setattr(train_data, "load_approvals", lambda: {})
    public, private, artifacts = v7.collect()
    assert public["checks"]["governed_original_v6"]["status"] == "rejected"
    assert public["checks"]["pinned_tokenizer"]["status"] == "missing"
    assert public["checks"]["prospective_protocol_binding"]["status"] == "verified"
    assert public["checks"]["visible_fact_extraction"]["status"] == "blocked"
    assert not composed.seen and "candidates.json" not in artifacts
    assert {"governed_original_v6", "pinned_tokenizer"} <= set(private["errors"])
    assert "PRIVATE" not in json.dumps(public)


def test_missing_parser_does_not_hide_independent_quality_and_token_results(composed, monkeypatch):
    def unavailable(excerpts, **kwargs):
        packets = {r["case_id"]: v7.v7_grounding._missing(
            {key: r[key] for key in ("code", "language", "start_line")}, "fact_isolation_unavailable") for r in excerpts}
        return packets, {"isolation_available": False, "parser_probe_passed": False, "cases": len(packets)}
    monkeypatch.setattr(v7.v7_grounding, "extract_visible_facts", unavailable)
    public, _, artifacts = v7.collect()
    assert public["checks"]["isolated_parser_readiness"]["code"] == "visible_fact_parser_unavailable"
    assert public["checks"]["semantic_sidecar"]["status"] == "verified"
    assert public["checks"]["dataset_and_shortcut_audit"]["status"] == "verified"
    assert public["checks"]["original_tokens_masks_and_parsers"]["status"] == "verified"
    assert all(not row["mechanical_facts"]["facts"] for row in artifacts["candidates.json"]["records"])
    assert public["evidence"]["quality"]["semantic_evidence"]["coordinate_bound_facts"] == 0
    assert not public["ready_for_training"]


def test_governed_writer_tampering_is_rejected_before_derivation(composed):
    forged = deepcopy(composed.garden.train)
    forged[0]["target"]["evidence"] = "forged private evidence"
    composed.garden.rewrite_export(forged)  # includes updated export sums, leaves immutable manifest intact
    public, _, artifacts = v7.collect()
    assert public["checks"]["governed_original_v6"]["status"] == "rejected"
    assert not composed.seen and "candidates.json" not in artifacts
    assert "forged private evidence" not in json.dumps(public)


@pytest.mark.parametrize("kind", ["file_symlink", "parent_symlink", "protected_directory"])
def test_original_export_boundaries_checked_before_reading_source(composed, monkeypatch, kind):
    garden = composed.garden
    if kind == "file_symlink":
        path = garden.workdir / "train.jsonl"
        original = garden.workdir / "original-train.jsonl"
        path.rename(original)
        path.symlink_to(original)
    elif kind == "parent_symlink":
        original = garden.root / "original-work"
        garden.workdir.rename(original)
        garden.workdir.symlink_to(original, target_is_directory=True)
    else:
        config = yaml.safe_load(garden.config_path.read_text())
        config["workdir"] = str(composed.root / "holdout_reserved")
        garden.config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(train_data, "_read_jsonl", lambda path: pytest.fail("original source opened before path refusal"))
    public, _, artifacts = v7.collect()
    assert public["checks"]["governed_original_v6"]["status"] == "rejected"
    assert not composed.seen and "candidates.json" not in artifacts


@pytest.mark.parametrize("argument", ["sidecar_path", "claims_path", "reviews_path"])
@pytest.mark.parametrize("kind", ["protected", "symlink"])
def test_private_input_path_rejected_before_loading_sources(composed, monkeypatch, argument, kind):
    if kind == "protected":
        path = composed.root / "holdout_reserved" / "payload.json"
    else:
        original = composed.root / "real.json"
        original.write_text("{}")
        path = composed.root / "alias.json"
        path.symlink_to(original)
    monkeypatch.setattr(v7, "load_base", lambda: pytest.fail("source loader invoked before argument refusal"))
    public, _, artifacts = v7.collect(**{argument: path})
    assert not composed.seen and "candidates.json" not in artifacts
    assert any(check.get("code") == ("protected_path_refused" if kind == "protected" else "symlink_path_refused")
               for check in public["checks"].values())


def test_public_aggregate_contains_no_source_or_local_identity(composed):
    public, _, artifacts = v7.collect()
    # Inspect recursively decoded keys and values: a raw multiline source check
    # against serialized JSON alone would miss escaped newlines and quotes.
    strings = nested_strings(public)
    for record in composed.data.verified_records.train + composed.data.verified_records.validation:
        for secret in (record["record_id"], record["pair_id"], record["provenance"]["repository_key"],
                       record["provenance"]["advisory_id"], record["input"]["code"], record["target"]["evidence"],
                       record["input"]["file"], record["input"]["context"]):
            if secret:
                assert not any(secret in string for string in strings)
    assert not any(str(composed.garden.root) in string for string in strings)
    assert not {"record_id", "case_id", "repository_key", "advisory_id", "quote", "detail", "source_refs", "fact_refs"} & set(strings)
    assert artifacts["review-package.json"]["cases"]  # raw review material remains private


def test_atomic_publication_is_immutable_and_repeatable(composed):
    public, private, artifacts = v7.collect()
    before = snapshot_files(composed.garden.root)
    first = v7.publish(public, private, artifacts)
    stored = snapshot_files(first)
    mtimes = {name: (first / name).stat().st_mtime_ns for name in stored}
    assert v7.publish(*v7.collect()) == first
    assert snapshot_files(first) == stored
    assert {name: (first / name).stat().st_mtime_ns for name in stored} == mtimes
    with pytest.raises(ValueError, match="existing_candidate_artifact_differs"):
        v7.atomic_json(first / "shareable.json", {"tampered": True})
    assert snapshot_files(first) == stored
    assert not list(first.glob(".v7-*"))
    assert before == snapshot_files(composed.garden.root)


def test_atomic_write_interruption_never_replaces_existing_artifacts(composed, monkeypatch):
    output = composed.root / "atomic.json"
    def unavailable(*args, **kwargs):
        raise OSError("synthetic publication interruption")
    monkeypatch.setattr(v7.os, "link", unavailable)
    with pytest.raises(OSError, match="interruption"):
        v7.atomic_json(output, {"value": 1})
    assert not output.exists()
    assert not list(composed.root.glob(".v7-*"))


def test_provided_consistent_but_fabricated_fact_inventory_fails_fresh_grounding(composed):
    _, _, artifacts = v7.collect()
    tampered = deepcopy(artifacts["candidates.json"])
    row = tampered["records"][0]
    # Removing a valid fact and its claims can retain all schema/hash bindings,
    # but must not match fresh independent parser output.
    removed = row["mechanical_facts"]["facts"].pop()
    row["semantic_claims"] = [c for c in row["semantic_claims"] if removed["fact_id"] not in c["fact_refs"]]
    row["candidate"] = v7_semantics._candidate(row["semantic_claims"])
    v7_semantics.validate_sidecar(tampered, composed.data.verified_records, composed.data.sha256)
    path = composed.root / "tampered.json"
    path.write_text(json.dumps(tampered))
    public, private, result = v7.collect(sidecar_path=path)
    assert public["checks"]["semantic_sidecar"]["status"] == "rejected"
    assert "fresh sandbox grounding" in private["errors"]["semantic_sidecar"]["detail"]
    assert "candidates.json" not in result
    assert row["original"]["record_id"] not in json.dumps(public)


def test_token_budget_and_parser_failures_are_simultaneously_counted(composed):
    examples = deepcopy(composed.data.train)
    examples[0]["messages"][-1]["content"] = "private malformed source payload"
    # Keep other targets valid; a deliberately tiny budget tests rejection rather
    # than producing an overlong evidence string rejected earlier by the parser.
    public, private = v7.token_audit(OffsetTokenizer(), examples, composed.data.verified_records.train, limit=1)
    assert public["failed"] >= 2
    assert len(private["failures"]) == public["failed"]
    assert public["verified"] + public["failed"] == public["total"]
    assert "private malformed" not in json.dumps(public)
    assert any("sequence_budget_exceeded_no_truncation" in f["detail"] for f in private["failures"])


def test_cli_exit_two_is_expected_pending_review_without_gpu(composed, monkeypatch, capsys):
    for key in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(key, "synthetic-before")
    previous = os.umask(0o077)
    try:
        assert v7.main(["preflight"]) == 2
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert os.environ["HF_HUB_OFFLINE"] == "1"
    finally:
        os.umask(previous)
    stdout = capsys.readouterr().out
    assert "training NOT authorized" in stdout
    reports = list(v7.ROOT.glob("preflights/*/shareable.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert report["candidate_artifacts_created"] and not report["ready_for_training"]
    assert "qualified_semantic_review_and_matched_training_cohort_pending" in report["scientific_blockers"]


def test_synthetic_reviewed_cohort_runs_both_token_arms_without_authorizing_training(composed):
    before = snapshot_files(composed.garden.root)
    public, private, _ = v7.collect(**reviewed_paths(composed))
    assert public["checks"]["reviewed_semantic_tokens"]["status"] == "verified", private
    assert public["evidence"]["matched_preview"]["train_tasks"] == len(composed.data.train)
    for arm in ("control", "candidate"):
        audit = public["evidence"][arm + "_token_objective_audit"]
        assert audit["failed"] == 0
        for label in ("finding", "no_finding", "abstain"):
            assert audit["proposed_normalized_objective"]["by_class"][label]["mean_coefficients"]["decision"] == pytest.approx(.2)
    assert not public["ready_for_training"] and not public["training_approved"]
    assert before == snapshot_files(composed.garden.root)


def test_complete_reviewed_chain_emits_readiness_but_no_activation(composed, monkeypatch):
    from sentinel.train.config import PROJECT_ROOT
    tokenizer = OffsetTokenizer()
    identity = {"fixture": "synthetic-only", "stop_ids": [tokenizer.convert_tokens_to_ids("<|im_end|>")]}
    monkeypatch.setattr(v7, "PROTOCOL", PROJECT_ROOT / "docs/GARDEN_V7_PROTOCOL.md")
    monkeypatch.setattr(v7, "pinned_tokenizer", lambda: (tokenizer, identity))
    public, private, artifacts = v7.collect(**reviewed_paths(composed))
    assert public["technical_blockers"] == [], private
    receipt = artifacts["training-readiness.json"]
    assert receipt["arms"]["control"]["cohort_sha256"] == receipt["arms"]["candidate"]["cohort_sha256"]
    assert receipt["arms"]["control"]["data_sha256"] != receipt["arms"]["candidate"]["data_sha256"]
    request = artifacts["activation-request.json"]
    assert request["status"] == "not_authorized" and request["receipt"] is None
    assert set(request["proposed_bindings"]) == {"control", "candidate"}
    assert "actor" not in request and "attestation" not in request
    assert public["scientific_blockers"] and not public["ready_for_training"]


def test_dirty_code_blocks_receipt_without_suppressing_data_report(composed, monkeypatch):
    monkeypatch.setattr(trainer, "git_state", lambda root: {"commit": "a" * 40, "dirty": True})
    public, _, artifacts = v7.collect(**reviewed_paths(composed))
    assert public["checks"]["clean_code_identity"]["status"] == "rejected"
    assert public["checks"]["governed_original_v6"]["status"] == "verified"
    assert "training-readiness.json" not in artifacts


def test_composed_original_tokens_with_real_pinned_tokenizer(composed, monkeypatch):
    snapshot = os.environ.get("SENTINEL_FOUNDATION_DIR")
    if not snapshot:
        pytest.skip("pinned tokenizer assets unavailable; required by the inference-cpu CI job")
    from sentinel.eval.g1_compatibility import load_tokenizer
    from sentinel.train.config import PROJECT_ROOT
    monkeypatch.setattr(v7, "PROTOCOL", PROJECT_ROOT / "docs/GARDEN_V7_PROTOCOL.md")
    # Assets are offline and SHA-verified. AutoModel is never constructed.
    tokenizer = load_tokenizer(Path(snapshot), offline=True)
    monkeypatch.setattr(v7, "pinned_tokenizer", lambda: tokenizer)
    public, private, _ = v7.collect()
    assert public["checks"]["original_tokens_masks_and_parsers"]["status"] == "verified", private
    assert public["evidence"]["original_token_objective_audit"]["failed"] == 0
    assert public["evidence"]["original_token_objective_audit"]["max_sequence"] <= 4096
    reviewed, details, artifacts = v7.collect(**reviewed_paths(composed))
    assert reviewed["checks"]["reviewed_semantic_tokens"]["status"] == "verified", details
    for arm in ("control", "candidate"):
        assert reviewed["evidence"][arm + "_token_objective_audit"]["failed"] == 0
        assert reviewed["evidence"][arm + "_token_objective_audit"]["max_sequence"] <= 4096
    assert not reviewed["training_approved"]
    assert reviewed["technical_blockers"] == [], details
    assert "training-readiness.json" in artifacts


@pytest.mark.parametrize("reply_tokens,passes", [(1023, True), (1024, True), (1025, False)])
def test_exact_generation_budget_includes_terminal_token(composed, reply_tokens, passes):
    row = deepcopy(next(e for e in composed.data.train if e["task"] == "detection"
                        and json.loads(e["messages"][-1]["content"])["decision"] == "no_finding"))
    target = json.loads(row["messages"][-1]["content"])
    target["evidence"] = "x"
    row["messages"][-1]["content"] = json.dumps(target)
    tokenizer = OffsetTokenizer()
    first = train_data.encode_target(tokenizer, row, "<|im_end|>", normalized=True)
    overhead = len(first.input_ids) - first.prompt_tokens - 1
    target["evidence"] = "x" * (reply_tokens - overhead)
    row["messages"][-1]["content"] = json.dumps(target)
    public, private = v7.token_audit(tokenizer, [row], composed.data.verified_records.train)
    assert public["verified"] == int(passes)
    assert public["failed"] == int(not passes)
    budgets = public["token_budgets"]
    assert budgets["limits"] == {"reply_tokens": 1024, "total_tokens": 4096}
    assert budgets["max_tokens"]["reply_tokens"] == reply_tokens
    assert budgets["max_tokens"]["total_tokens"] < 4096
    assert budgets["by_task_class"]["detection/no_finding"]["exceeded_counts"]["reply_tokens"] == int(not passes)
    if not passes:
        assert public["failure_codes"] == {"sequence_budget_exceeded_no_truncation": 1}
        assert private["failures"]  # Private identity retained; no truncation/drop.


def test_patch_reply_budget_is_audited_separately_from_full_sequence(composed):
    row = deepcopy(next(e for e in composed.data.train if e["task"] == "patch"))
    record = next(r for r in composed.data.verified_records.train if r["record_id"] == row["record_id"])
    row["messages"] = [{"role": "user", "content": "Synthetic source"},
                       {"role": "assistant", "content":
                        f"--- a/{record['input']['file']}\n+++ b/{record['input']['file']}\n@@ -1 +1 @@\n-a\n+{'b' * 1050}\n"}]
    public, _ = v7.token_audit(OffsetTokenizer(), [row], [record])
    assert public["failed"] == 1 and public["verified"] == 0
    budgets = public["token_budgets"]["by_task_class"]["patch/patch"]
    assert budgets["max_tokens"]["reply_tokens"] > 1024
    assert budgets["max_tokens"]["total_tokens"] < 4096
    assert budgets["exceeded_counts"] == {"reply_tokens": 1, "total_tokens": 0}


def test_quality_conflicts_reach_mandatory_review_and_private_draft_export(composed, monkeypatch):
    original = v7.v7_quality.audit_quality
    records = composed.data.verified_records.train
    ids = {records[0]["record_id"], records[1]["record_id"]}
    def conflicting_report(*args):
        report, private = original(*args)
        private["duplicates"]["normalized_groups"].append({"record_ids": sorted(ids), "different_labels": True})
        return report, private
    monkeypatch.setattr(v7.v7_quality, "audit_quality", conflicting_report)
    public, private, artifacts = v7.collect()
    assert public["checks"]["private_review_package"]["status"] == "verified", private
    cases = {case["binding"]["record_id"]: case for case in artifacts["review-package.json"]["cases"]}
    assert all(cases[rid]["mandatory"] for rid in ids)
    assert "candidate-drafts.json" in artifacts


def test_terminal_handoff_distinguishes_dependencies_and_pending_review(composed, monkeypatch, capsys):
    def unavailable():
        raise FileNotFoundError("PRIVATE tokenizer path")
    monkeypatch.setattr(v7, "pinned_tokenizer", unavailable)
    v7.publish(*v7.collect())
    output = capsys.readouterr().out
    assert "pinned_tokenizer: missing; missing_file" in output
    assert "original_tokens_masks_and_parsers: blocked; dependencies=pinned_tokenizer" in output
    assert "Technical blockers:" in output and "Scientific/authorization pending:" in output
    assert "offline cache" in output and "qualified independent review" in output
    assert "PRIVATE tokenizer path" not in output


def test_real_pinned_tokenizer_rejects_non_stop_chat_controls_in_targets(composed):
    snapshot = os.environ.get("SENTINEL_FOUNDATION_DIR")
    if not snapshot:
        pytest.skip("pinned tokenizer assets unavailable; required by the inference-cpu CI job")
    from sentinel.eval.g1_compatibility import load_tokenizer
    tokenizer, _ = load_tokenizer(Path(snapshot), offline=True)
    marker = "<|im_start|>"
    marker_id = tokenizer.convert_tokens_to_ids(marker)
    assert marker_id in tokenizer.all_special_ids
    assert tokenizer(marker, add_special_tokens=False)["input_ids"] == [marker_id]
    row = deepcopy(next(e for e in composed.data.train if e["task"] == "detection"))
    payload = json.loads(row["messages"][-1]["content"])
    payload["evidence"] = "Visible literal " + marker + " in candidate evidence."
    row["messages"][-1]["content"] = json.dumps(payload)
    # The marker round-trips exactly, so round-trip validation alone is insufficient.
    legacy = train_data.encode_target(tokenizer, row, "<|im_end|>")
    assert tokenizer.decode(legacy.input_ids[legacy.prompt_tokens:-1], skip_special_tokens=False,
                            clean_up_tokenization_spaces=False) == row["messages"][-1]["content"]
    public, _ = v7.token_audit(tokenizer, [row], composed.data.verified_records.train)
    assert public["verified"] == 0
    assert public["failure_codes"] == {"normalized_target_contains_control_special_token": 1}


@pytest.mark.parametrize("sequence_tokens,passes", [(4095, True), (4096, True), (4097, False)])
def test_exact_total_sequence_budget_preserves_overflow_measurement(composed, sequence_tokens, passes):
    row = deepcopy(next(e for e in composed.data.train if e["task"] == "detection"))
    tokenizer = OffsetTokenizer()
    encoded = train_data.encode_target(tokenizer, row, "<|im_end|>", normalized=True)
    padding = sequence_tokens - len(encoded.input_ids)
    assert padding > 0
    row["messages"][0]["content"] += " " * padding
    public, _ = v7.token_audit(tokenizer, [row], composed.data.verified_records.train)
    assert public["verified"] == int(passes) and public["failed"] == int(not passes)
    budgets = public["token_budgets"]
    assert budgets["max_tokens"]["total_tokens"] == sequence_tokens
    assert budgets["exceeded_counts"] == {"reply_tokens": 0, "total_tokens": int(not passes)}
