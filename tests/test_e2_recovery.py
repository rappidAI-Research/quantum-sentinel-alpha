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
