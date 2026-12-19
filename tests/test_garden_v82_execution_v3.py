"""The revision-5 pilot: references and negative controls, stored reports re-checked against the contract, a
promoted negative control is listed for review (never counted as evidence) and a stored verdict the contract does
not reproduce is a false promotion. Only the pilot's own files are written."""
import json

from sentinel.garden.v82 import execution_v3 as v3


def _state(tests, collection=()):
    return {"exit_code": 0, "timed_out": False, "output_sha256": "x",
            "report": {"parsed": True, "collected": len(tests), "exit_code": 0, "timed_out": False,
                       "collection_errors": list(collection), "tests": tests}}


GOOD = {"base": _state({"t::other": {"status": "passed"}}),
        "base_tests": _state({"t::other": {"status": "passed"}, "t::guard": {"status": "failed", "kind": "assertion"}}),
        "gold_tests": _state({"t::other": {"status": "passed"}, "t::guard": {"status": "passed"}})}
VERIFIED = {"status": "verified_property_difference", "reason": "three_state_target_tests"}


def test_install_records_of_both_shapes_and_the_contract_recheck():
    assert v3._public({"install": {"ok": True, "seconds": 1}})["install_ok"] == {"all": True}
    assert v3._public({"install": {"base": {"ok": True}, "gold": {"ok": False}}})["install_ok"] == {
        "base": True, "gold": False}
    assert v3.recheck({"states": GOOD})["status"] == "verified_property_difference"
    crashed = {**GOOD, "base_tests": _state({"t::guard": {"status": "failed", "kind": "import"}})}
    assert v3.recheck({"states": crashed})["status"] == "incomplete"
    assert v3.recheck({"states": {}}) is None


def test_collect_labels_references_and_negative_controls(tmp_path, monkeypatch):
    source = tmp_path / "execution_v2.json"
    source.write_text(json.dumps({"families": {
        "gv8-rt-a": {"status": "verified_property_difference"}, "gv8-rt-b": {"status": "verified_property_difference"},
        "gv8-rt-c": {"status": "incomplete", "reason": "vulnerable_failure_not_test_level"},
        "gv8-rt-d": {"status": "incomplete", "reason": "vulnerable_failure_is_api_error"},
        "gv8-rt-e": {"status": "incomplete", "reason": "vulnerable_failure_not_test_level"},
        "gv8-pe-f": {"status": "verified_property_difference"}}}))
    monkeypatch.setattr(v3, "SOURCE", source)
    monkeypatch.setattr(v3, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(v3, "SUMMARY", tmp_path / "summary.json")
    from sentinel.garden.v82 import execution

    monkeypatch.setattr(execution, "_families", lambda: {f: {} for f in ("gv8-rt-a", "gv8-rt-b", "gv8-rt-c",
                                                                         "gv8-rt-d", "gv8-rt-e", "gv8-pe-f")})
    assert v3.selection() == {"gv8-rt-a": "reference", "gv8-rt-b": "reference", "gv8-rt-c": "negative_control",
                              "gv8-rt-d": "negative_control", "gv8-rt-e": "negative_control"}  # PatchEval: out of scope
    (tmp_path / "out").mkdir()
    write = lambda fid, verdict, states=GOOD: (tmp_path / "out" / f"{fid}.json").write_text(  # noqa: E731
        json.dumps({"verification": verdict, "states": states}))
    write("gv8-rt-a", VERIFIED)
    write("gv8-rt-b", {"status": "incomplete", "reason": "unstructured_report"})
    write("gv8-rt-c", VERIFIED)  # consistent with its stored reports: listed for review
    write("gv8-rt-d", VERIFIED, {**GOOD, "base_tests": _state({"t::guard": {"status": "failed", "kind": "api"}})})
    summary = v3.collect()
    labels = {f: e["result"] for f, e in json.loads((tmp_path / "summary.json").read_text())["families"].items()}
    assert labels == {"gv8-rt-a": "reproduced", "gv8-rt-b": "not_reproduced", "gv8-rt-c": "promoted_pending_review",
                      "gv8-rt-d": "false_promotion"}
    assert summary["false_promotions"] == 1 and summary["counts"]["negative_control:not_run"] == 1
    assert summary["not_reproduced_by_reason"] == {"unstructured_report": 1}


def test_recheck_respects_stored_inputs_and_state_envelope():
    from sentinel.garden.v8 import three_state as ts
    outcome = {"states": GOOD, "verification": {**VERIFIED, "contract": ts.VERSION}}
    assert v3.recheck(outcome)["reason"] == "missing_admission_inputs"
    outcome["admission_inputs"] = {"fresh_artifacts": False, "target_names": None}
    assert v3.recheck(outcome)["reason"] == "stale_artifacts"
    outcome["admission_inputs"] = {"fresh_artifacts": True, "target_names": ["absent"]}
    assert v3.recheck(outcome)["reason"] == "target_not_collected"
    outcome["admission_inputs"]["target_names"] = ["t::guard"]
    assert v3.recheck(outcome)["status"] == "verified_property_difference"
    outcome["states"] = {**GOOD, "base": None}
    assert v3.recheck(outcome)["status"] == "incomplete"
    outcome["states"] = {**GOOD, "gold_tests": {**GOOD["gold_tests"], "timed_out": True}}
    assert v3.recheck(outcome)["status"] == "incomplete"


def test_reference_must_replay_before_counting_as_reproduced(tmp_path, monkeypatch):
    assert v3.SUMMARY.parent == v3.OUT_DIR
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"families": {"reference": VERIFIED}}))
    monkeypatch.setattr(v3, "SOURCE", source)
    monkeypatch.setattr(v3, "selection", lambda: {"reference": "reference"})
    monkeypatch.setattr(v3, "OUT_DIR", tmp_path)
    monkeypatch.setattr(v3, "SUMMARY", tmp_path / "reports" / "summary.json")
    (tmp_path / "reference.json").write_text(json.dumps({"verification": VERIFIED,
                                                        "states": {**GOOD, "gold_tests": None}}))
    summary = v3.collect()
    assert summary["counts"] == {"reference:not_reproduced": 1}
    assert summary["not_reproduced_by_reason"] == {"missing_state": 1}
