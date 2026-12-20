"""Regression checks for incomplete reports and the aggregate E2 comparison."""
from copy import deepcopy

import pytest

from sentinel.eval import patch_exec as pe, q
from sentinel.garden.v8 import three_state as ts


def case():
    return pe.Case("one", "python", "app.py", "echo", ["target"], ["target", "control"],
                   lambda _: None, lambda _: ts.Report(False))


PASS = {"status": "passed"}
FAIL = {"status": "failed", "kind": "assertion"}


@pytest.mark.parametrize("report, expected", [
    (ts.Report(False, timed_out=True), "timeout"),
    (ts.Report(True, {"target": PASS}), "environment_error"),
    (ts.Report(True, {"target": PASS, "control": {"status": "skipped"}}), "environment_error"),
    (ts.Report(True, {"target": PASS, "control": PASS}, exit_code=1), "environment_error"),
    (ts.Report(True, {"target": FAIL, "control": PASS}, exit_code=137), "environment_error"),
    (ts.Report(True, {"one::target": PASS, "two::target": FAIL, "control": PASS}), "environment_error"),
    (ts.Report(True, {"nottarget": PASS, "control": PASS}), "environment_error"),
    (ts.Report(True, {"suite::target": {"status": "failed", "kind": "environment"},
                      "control": PASS}), "environment_error"),
    (ts.Report(True, {"target": PASS, "control": {"status": "error", "kind": "import"}}), "environment_error"),
    (ts.Report(True, collection_errors=["ModuleNotFoundError"]), "environment_error"),
    (ts.Report(True, {"target": PASS, "control": PASS, "unexpected": FAIL}), "environment_error"),
    (ts.Report(True, {"suite::target": FAIL, "control": PASS}), "vulnerability_persists"),
    (ts.Report(True, {"target": PASS, "control": FAIL}), "functional_regression"),
    (ts.Report(True, {"target": PASS, "control": PASS}, exit_code=0), "resolved"),
])
def test_report(report, expected):
    assert pe.judge_report(case(), report)["status"] == expected


def test_empty_targets_and_duplicate_cases(tmp_path):
    item = case()
    item.target_tests = []
    assert pe.judge_report(item, ts.Report(True))["status"] == "environment_error"
    with pytest.raises(ValueError, match="duplicate case"):
        pe.evaluate([item, item], {}, tmp_path, mode="oracle_localized")


def test_junit_metadata_does_not_hide_failures_or_collisions():
    xml = '<testcase name="target"><system-out/><failure message="AssertionError"/></testcase>'
    assert ts.parse_junit(xml).tests["target"]["status"] == "failed"
    assert ts.parse_junit(f"<testsuite>{xml}{xml}</testsuite>").collection_errors


def comparison():
    metrics = dict.fromkeys(("decision_accuracy", "precision", "recall", "false_positive_rate", "strict_recall"), 0)
    rows = {split: [{"case_id": split, "logprob": dict.fromkeys(q.scores.DECISIONS, -1.0)}]
            for split in ("validation", "development")}
    return {"rows": rows, "generated": {"metrics": metrics}}


def test_no_false_archive_agreement():
    old = comparison()
    new = deepcopy(old)
    assert q.e2_consistency(old, new)["generated_minus_archive"]["recall"] == 0
    del new["generated"]["metrics"]["recall"]
    with pytest.raises(ValueError, match="recall"):
        q.e2_consistency(old, new)
    new = deepcopy(old)
    new["rows"]["development"][0]["case_id"] = "different"
    with pytest.raises(ValueError, match="identities"):
        q.e2_consistency(old, new)
    new = deepcopy(old)
    new["rows"]["validation"][0]["logprob"] = dict.fromkeys(q.scores.DECISIONS, float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        q.e2_consistency(old, new)


def test_public_pins_and_repair_lineage():
    from sentinel.eval import e2_recovery as audit
    result = audit.audit(public_only=True)
    assert result["TO1"]["evidence"]["matched_files"] == 6, result
    meta = result["DR_metadata"]["evidence"]
    assert meta["repair_rows"] == {"train": 741, "validation": 4}
    assert meta["detection_hashes"] == 2132
    assert meta["distinct"]["train"] == {"family": 408, "repository": 321, "fix": 410}
    assert meta["train_families_by_evidence"]["fix_execution_verified_whole_change"] == 69


def test_recovery_requires_external_binding_and_native_tokens(monkeypatch):
    from sentinel.eval import e2_recovery as audit
    from sentinel.eval.checkpoint import canonical_sha256
    history = {"binding": {"effective_stop_ids": [1]}, "cohorts": {}, "decision_ids": {"development": [5]}}
    plan = {"historical_e2": history["binding"], "cohorts": {}}
    digest = canonical_sha256(plan)
    result = {"plan_sha256": digest}
    saved = {"binding_sha256": digest, "result": result, "result_sha256": canonical_sha256(result)}
    with pytest.raises(ValueError, match="plan"):
        audit.compare_plan(plan, saved, history)
    monkeypatch.setattr(audit, "PLAN", digest)
    monkeypatch.setattr(audit, "RESULT", saved["result_sha256"])
    assert audit.compare_plan(plan, saved, history)["plan_sha256"] == digest
    with pytest.raises(ValueError, match="archive"):
        audit.compare_plan(plan, saved, {**history, "cohorts": {"development": {}}})
    proof = {"stop_ids": [1, 2], "e2_decision_token_ids": [5]}
    assert audit.check_tokens(history, proof)["matched"]
    with pytest.raises(ValueError, match="token"):
        audit.check_tokens(history, {**proof, "stop_ids": [2]})


def test_partial_inventory_never_reports_missing_as_verified(monkeypatch):
    from sentinel.eval import e2_recovery as audit

    def missing():
        raise FileNotFoundError(2, "missing", "/private/missing.json")

    monkeypatch.setattr(audit, "public_files", missing)
    monkeypatch.setattr(audit, "repair_metadata", lambda: {})
    result = audit.audit(public_only=True)
    assert result["TO1"] == {"status": "missing", "file": "missing.json"}
    assert result["DR_metadata"]["status"] == "verified"


def test_diagnostics_refuse_silent_subset_and_overwrite():
    from sentinel.eval import q_diagnostics as qd
    cases = {"a": {"split": "development"}, "b": {"split": "development"}}
    arm = {"rows": {"development": [{"case_id": "a"}]},
           "generated_development": {"metrics": {}, "decisions": [{"case_id": "a", "decision": "invalid"}]}}
    doc = {"cases": cases, "arms": {"r": arm, "c": deepcopy(arm)}, "reference": "r", "candidate": "c"}
    with pytest.raises(ValueError, match="incomplete"):
        qd.paired_rows(doc, "development")
    with pytest.raises(ValueError, match="incomplete"):
        qd.abstention_invalid(doc)
    del cases["b"]
    arm["rows"]["development"] *= 2
    arm["generated_development"]["decisions"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        qd.paired_rows(doc, "development")
    with pytest.raises(ValueError, match="duplicate"):
        qd.abstention_invalid(doc)


def test_private_export_rejects_repeated_prompts_and_raw_byte_drift(tmp_path, monkeypatch):
    import hashlib
    import json
    from sentinel.eval import e2_recovery as audit

    monkeypatch.setattr(audit, "PROJECT_ROOT", tmp_path)
    root = tmp_path / "runs/garden_v82/export_dr"
    root.mkdir(parents=True)
    metadata = tmp_path / "data/garden/v82/dr/export_manifest.json"
    metadata.parent.mkdir(parents=True)

    def write(repeated=False):
        manifest = {"records": {}, "files": {}}
        for split in ("train", "validation"):
            name = split + ".jsonl"
            prompt = "same" if repeated else split
            record = {"record_id": split, "family_id": split, "task": "detection", "split": split,
                      "decision": "abstain", "messages": [{"content": prompt},
                                                         {"content": json.dumps({"decision": "abstain"})}]}
            line = json.dumps(record).encode()
            manifest["records"][split] = hashlib.sha256(line).hexdigest()
            raw = line + b"\n"
            manifest["files"][name] = {"records": 1, "sha256": hashlib.sha256(raw).hexdigest()}
            (root / name).write_bytes(raw)
        metadata.write_text(json.dumps(manifest))

    write()
    assert audit.private_dr()["verified_rows"] == 2
    path = root / "train.jsonl"
    path.write_bytes(path.read_bytes().rstrip())
    with pytest.raises(ValueError, match="file mismatch"):
        audit.private_dr()
    write(repeated=True)
    with pytest.raises(ValueError, match="shared family or prompt"):
        audit.private_dr()


def test_e2_manifest_uses_disjoint_repository_denominators():
    from sentinel.eval import e2_recovery as audit
    groups = audit.public_files()["cohorts"]
    assert groups["train"] == {
        "repositories": 610, "detection": 2024, "repairs": 734, "unique_code": 2024,
        "unique_normalized": 2024, "labels": {"finding": 1047, "no_finding": 755, "abstain": 222},
    }
    assert groups["validation"]["repositories"] == 56
    assert groups["development"]["repairs"] == 92


def test_recovery_rejects_split_overlap_and_orphaned_repair():
    from sentinel.eval import e2_recovery as audit
    row = {"split": "train", "record_id": "r", "governance": {"approval_status": "training_approved"},
           "kind": "post_fix", "pair_id": "pair", "label": {"decision": "no_finding"},
           "provenance": {"repository_key": "owner/repo", "content_sha256": "h", "normalized_sha256": "n",
                          "advisory_id": "ref", "aliases": []},
           "supervision": {"patch_eligibility": "not_a_vulnerable_record", "patch_example_sha256": None}}
    with pytest.raises(ValueError, match="cross-split"):
        audit.cohort_summary([row, {**row, "split": "validation"}])
    with pytest.raises(ValueError, match="incomplete repair pair"):
        audit.cohort_summary([{**row, "kind": "vulnerable",
                               "supervision": {"patch_eligibility": "eligible", "patch_example_sha256": "p"}}])


def test_archive_digest_binds_source_bytes_and_history():
    from sentinel.eval import e2_recovery as audit
    report = {name: {"status": "verified", "evidence": {}}
              for name in ("TO1", "data", "checkpoint", "history", "tokenizer", "token_contract")}
    report["checkpoint"]["evidence"] = {"adapter_sha256": "same"}
    report["history"]["evidence"] = {"binding": {"adapter_sha256": "same"}}
    src = audit.archive_fingerprint(report)
    assert not src["source_compared"]
    assert audit.archive_fingerprint(report, src["sha256"])["source_compared"]
    report["data"]["evidence"]["observed_file_sha256"] = {"validation.jsonl": "changed"}
    with pytest.raises(ValueError, match="source receipt"):
        audit.archive_fingerprint(report, src["sha256"])
    report["checkpoint"]["evidence"]["adapter_sha256"] = "different"
    with pytest.raises(ValueError, match="disagree"):
        audit.archive_fingerprint(report)


def test_archive_does_not_depend_on_dr_and_cannot_pass_without_data(monkeypatch):
    from sentinel.eval import e2_recovery as audit
    from sentinel.eval import g1_compatibility

    def missing():
        raise FileNotFoundError(2, "missing", "/private/train.jsonl")

    monkeypatch.setattr(audit, "public_files", lambda: {})
    monkeypatch.setattr(audit, "private_data", missing)
    monkeypatch.setattr(audit, "checkpoint", lambda _: {})
    monkeypatch.setattr(g1_compatibility, "load_tokenizer", lambda *a, **k: (None, {}))
    report = audit.audit(e2_only=True)
    assert "DR_metadata" not in report and "case_coverage" not in report
    assert report["data"] == {"status": "missing", "file": "train.jsonl"}
    assert report["history"]["status"] == "blocked_by_data"
    assert report["archive"]["status"] == "incomplete"
