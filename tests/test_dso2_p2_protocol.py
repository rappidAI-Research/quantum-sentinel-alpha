"""P2 frozen selection, calibrated token decisions and conservative paired gates."""
import copy
import json

import pytest

from sentinel.eval import dso2_p2_protocol as p2


def pilot_cases(pairs=24, abstentions=16):
    result = []
    for i in range(pairs):
        for label in ("finding", "no_finding"):
            result.append({"case_id": f"private-{i}-{label}", "pair_id": f"pair-{i}",
                           "expected_decision": label, "source_kind": "calibration", "language": "python",
                           "code": "private_source()", "file": "example.py", "context": "original context"})
    result.extend({"case_id": f"private-abstain-{i}", "pair_id": None,
                   "expected_decision": "abstain", "source_kind": "calibration", "language": "go",
                   "code": "unknown()", "file": "example.go"} for i in range(abstentions))
    return result


def metadata(cases):
    return {c["case_id"]: {"repository": f"private-repository-{i % 5}"} for i, c in enumerate(cases)}


def records(cases, decisions=None):
    result = []
    for case in cases:
        for condition in p2.CONDITIONS:
            choice = decisions(case, condition) if decisions else case["expected_decision"]
            result.append({"source_case_id": case["case_id"], "condition": condition,
                           "logprob": {d: -1. if d == choice else -5. for d in ("finding", "no_finding", "abstain")},
                           "global_argmax_in_decisions": True, "latency_seconds": 1., "prompt_tokens": 30})
    return result


def test_selection_reuses_outcome_blind_frozen_cases_and_rejects_protected():
    cases = pilot_cases(30, 18)
    chosen = p2.select(cases)
    assert len(chosen) == 64
    assert p2.select(list(reversed(cases))) == chosen
    modified = copy.deepcopy(cases)
    for case in modified:
        case["previous_score"] = 999
    assert [c["case_id"] for c in p2.select(modified)] == [c["case_id"] for c in chosen]
    modified[0]["source_kind"] = "holdout"
    with pytest.raises(ValueError, match="validation"):
        p2.select(modified)


def test_coverage_requires_real_context_for_each_binary_class():
    cases = pilot_cases()
    assert p2.context_coverage(cases, [c["case_id"] for c in cases])["passed"]
    ready = [c["case_id"] for c in cases if c["expected_decision"] != "finding"]
    ready += [c["case_id"] for c in cases if c["expected_decision"] == "finding"][:19]
    report = p2.context_coverage(cases, ready)
    assert report["all"]["available"] == 59
    assert report["finding"]["required"] == 20
    assert not report["passed"]
    with pytest.raises(ValueError, match="foreign"):
        p2.context_coverage(cases, ["not-selected"])


def test_calibrated_decisions_do_not_silently_revert_to_raw_argmax():
    cases = pilot_cases(2, 1)
    rows = records(cases)
    for row in rows:
        row["logprob"] = {"finding": -2., "no_finding": -1., "abstain": -5.}
    report = p2.summarize(rows, cases, metadata(cases), 1.5)
    assert report["conditions"]["original"]["decisions"]["recall"] == 1.
    assert report["conditions"]["original"]["decisions"]["fpr"] == 1.
    assert report["conditions"]["original"]["ranking"]["ties"] == 2
    assert report["generated_response_metrics"]["strict_recall"] is None
    assert not report["advancement"]["passed"]
    public = json.dumps(report)
    assert "private_source" not in public and "private-repository" not in public and "private-0" not in public


def test_ranking_uses_finding_minus_no_finding_not_best_other_label():
    cases = pilot_cases(1, 0)
    rows = records(cases)
    for row in rows:
        positive = row["source_case_id"].endswith("-finding")
        row["logprob"] = ({"finding": -3., "no_finding": -6., "abstain": -1.} if positive else
                          {"finding": -2., "no_finding": -4., "abstain": -5.})
    result = p2.summarize(rows, cases, metadata(cases), 0.)
    assert result["conditions"]["original"]["ranking"]["strict_ordering"] == 1.
    assert result["conditions"]["original"]["global_auc"] == 1.


def test_missing_scores_keep_denominators_and_veto_advancement():
    cases = pilot_cases()
    rows = records(cases)
    removed = rows.pop(1)
    result = p2.summarize(rows, cases, metadata(cases), 0.)
    relevant = result["conditions"]["relevant"]
    assert relevant["decisions"]["n"] == 64 and relevant["decisions"]["invalid"] == 1
    assert relevant["global_auc"] is None
    assert result["contrasts"]["relevant_minus_original"]["recall"]["change"] is None
    assert not result["advancement"]["complete_scores"] and not result["advancement"]["passed"]
    assert removed["condition"] == "relevant"


def test_three_extra_tp_satisfy_discrete_point_gate_but_one_extra_fp_does_not():
    cases = pilot_cases()

    def choose(case, condition):
        label = case["expected_decision"]
        index = int(case["case_id"].split("-")[1]) if label != "abstain" else 99
        if label == "finding" and condition != "relevant" and index < 3:
            return "no_finding"
        return label

    rows = records(cases, choose)
    result = p2.summarize(rows, cases, metadata(cases), 0.)
    gate = result["advancement"]
    assert gate["recall_net_findings_required"] == 3 and gate["fpr_net_findings_allowed"] == 0
    assert all(v["point_estimates"] for v in gate["controls"].values())
    assert result["contrasts"]["relevant_minus_original"]["recall"]["change"] == .125
    row = next(r for r in rows if r["condition"] == "relevant" and r["source_case_id"].endswith("-no_finding"))
    row["logprob"] = {"finding": -1., "no_finding": -5., "abstain": -5.}
    result = p2.summarize(rows, cases, metadata(cases), 0.)
    assert not result["advancement"]["controls"]["original"]["point_estimates"]


def test_relevant_must_beat_both_controls_and_have_paired_support():
    cases = pilot_cases()

    def choose(case, condition):
        if case["expected_decision"] == "finding" and condition in ("original", "irrelevant"):
            return "no_finding"
        return case["expected_decision"]

    rows = records(cases, choose)
    result = p2.summarize(rows, cases, metadata(cases), 0.)
    assert result["advancement"]["passed"]
    for row in rows:
        if row["condition"] == "irrelevant" and row["source_case_id"].endswith("-finding"):
            row["logprob"] = {"finding": -1., "no_finding": -5., "abstain": -5.}
    result = p2.summarize(rows, cases, metadata(cases), 0.)
    assert not result["advancement"]["passed"]


def test_missing_pair_identity_cannot_pass_even_with_complete_case_counts():
    cases = pilot_cases()
    cases[0]["pair_id"] = None
    result = p2.summarize(records(cases), cases, metadata(cases), 0.)
    assert not result["advancement"]["complete_frozen_design"]
    assert not result["advancement"]["passed"]


def test_runtime_greedy_flag_is_reported_without_claiming_generated_answers():
    cases = pilot_cases(1, 0)
    rows = records(cases)
    for row in rows:
        row.pop("global_argmax_in_decisions")
        row["greedy_in_decisions"] = False
    result = p2.summarize(rows, cases, metadata(cases), 0.)
    assert result["conditions"]["original"]["global_argmax_in_decisions"] == {"False": 2}
    assert result["generated_response_metrics"]["status"] == "not measured"


@pytest.mark.parametrize("mutation", ["duplicate", "foreign", "condition", "nonfinite", "positive_logprob"])
def test_malformed_observations_rejected(mutation):
    cases = pilot_cases(2, 1)
    rows = records(cases)
    if mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "foreign":
        rows[0]["source_case_id"] = "foreign"
    elif mutation == "condition":
        rows[0]["condition"] = "oracle"
    else:
        rows[0]["logprob"]["finding"] = float("nan") if mutation == "nonfinite" else 1.
    with pytest.raises(ValueError):
        p2.summarize(rows, cases, metadata(cases), 0.)
