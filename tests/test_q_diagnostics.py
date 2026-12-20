"""CPU diagnostics of the two-arm Q stage on synthetic clustered data with exactly known values: the paired
repository-cluster bootstrap, McNemar, DeLong, Clopper-Pearson, the bias sensitivity and the decision rules."""
import json
import math
import random
from collections import Counter

import pytest

from sentinel.eval import e3_heads as heads
from sentinel.eval import q_diagnostics as qd


def _row(case_id, expected, repository, score, calibrated, pair=None, cwe="CWE-89", language="python"):
    return {"case_id": case_id, "expected": expected, "pair_id": pair, "repository": repository, "language": language,
            "cwe": cwe if expected == "finding" else None,
            "logprob": {"finding": score, "no_finding": 0.0, "abstain": -9.0}, "calibrated": calibrated}


def _clustered(seed=7, repositories=12):
    """Each repository holds one vulnerable/corrected pair and one single positive; the arms differ per case."""
    rng = random.Random(seed)
    reference, candidate = [], []
    for i in range(repositories):
        repo = f"org/repo-{i}"
        for kind, expected in (("v", "finding"), ("c", "no_finding"), ("s", "finding")):
            case = f"{repo}:{kind}"
            pair = f"pair-{i}" if kind in "vc" else None
            a, b = rng.uniform(-2, 2), rng.uniform(-2, 2)
            reference.append(_row(case, expected, repo, a, "finding" if a > 0.5 else "no_finding", pair))
            candidate.append(_row(case, expected, repo, b, "finding" if b > 0 else "no_finding", pair))
    return reference, candidate


def test_mcnemar_is_the_exact_two_sided_binomial_test():
    assert qd.mcnemar_exact(1, 9)["p_value"] == round(2 * 11 / 1024, 6)  # 2 * (C(10,0) + C(10,1)) / 2**10
    assert qd.mcnemar_exact(0, 0)["p_value"] == 1.0 and qd.mcnemar_exact(5, 5)["p_value"] == 1.0
    assert qd.mcnemar_exact(0, 6)["p_value"] == round(2 / 64, 6)
    reference, candidate = _clustered()

    def correct(row):
        return row["calibrated"] == "finding" if row["expected"] == "finding" else row["calibrated"] != "finding"

    result = qd.mcnemar_split(reference, candidate)
    for label, kind in (("positives", "finding"), ("negatives", "no_finding")):
        pairs = [(correct(a), correct(b)) for a, b in zip(reference, candidate) if a["expected"] == kind]
        b, c = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
        assert result[label] == qd.mcnemar_exact(b, c)


def test_the_cluster_bootstrap_resamples_whole_repositories_as_explicit_duplication_does():
    reference, candidate = _clustered()
    out = qd.cluster_bootstrap(reference, candidate, n_boot=300, seed=11)
    assert out["repositories"] == 12 and out["resampling_unit"] == "repository"
    # independent implementation: materialize each replicate by duplicating the drawn repositories' rows
    units = sorted({r["repository"] for r in reference})
    rng = random.Random(11)
    deltas = {"calibrated_recall": [], "recall_at_fpr_0.15": []}
    for _ in range(300):
        counts = Counter(rng.choice(units) for _ in units)
        a = [r for r in reference for _ in range(counts.get(r["repository"], 0))]
        b = [r for r in candidate for _ in range(counts.get(r["repository"], 0))]
        deltas["calibrated_recall"].append(qd.calibrated_recall(b) - qd.calibrated_recall(a))
        deltas["recall_at_fpr_0.15"].append(heads.recall_at_fpr(b, .15) - heads.recall_at_fpr(a, .15))
    for name, values in deltas.items():
        values.sort()
        expected = [qd.r4(heads._quantile(values, .025)), qd.r4(heads._quantile(values, .975))]
        assert out[name]["ci95"] == expected, name
    assert out["cross_pair_auc"]["delta"] == qd.r4(heads.cross_pair_auc(candidate) - heads.cross_pair_auc(reference))
    assert qd.cluster_bootstrap(reference, candidate, n_boot=300, seed=11) == out  # deterministic


def test_a_difference_that_is_the_same_in_every_repository_has_a_degenerate_interval():
    reference, candidate = [], []
    for i in range(8):
        repo = f"org/r{i}"
        reference += [_row(f"{repo}:v", "finding", repo, -1.0, "no_finding", f"p{i}"),
                      _row(f"{repo}:c", "no_finding", repo, 1.0, "no_finding", f"p{i}")]
        candidate += [_row(f"{repo}:v", "finding", repo, 1.0, "finding", f"p{i}"),
                      _row(f"{repo}:c", "no_finding", repo, -1.0, "no_finding", f"p{i}")]
    out = qd.cluster_bootstrap(reference, candidate, n_boot=200)
    assert out["calibrated_recall"]["ci95"] == [1.0, 1.0] and out["calibrated_recall"]["delta"] == 1.0
    assert out["cross_pair_auc"]["ci95"] == [1.0, 1.0] and out["cross_pair_auc"]["ci_excludes_zero"] is True


def test_delong_matches_the_hand_computed_example():
    # reference: positives 0.8, 0.4; negatives 0.6, 0.2 -> AUC 0.75, V10 = [1, .5], V01 = [.5, 1]
    # candidate: positives 0.9, 0.7; negatives 0.3, 0.1 -> AUC 1, all components 1
    # var = var([1, .5]) / 2 + var([.5, 1]) / 2 = .125; z = .25 / sqrt(.125); p = erfc(z / sqrt 2)
    ids = ["p1", "p2", "n1", "n2"]
    expected = ["finding", "finding", "no_finding", "no_finding"]
    reference = [_row(i, e, "r", s, "x") for i, e, s in zip(ids, expected, (0.8, 0.4, 0.6, 0.2))]
    candidate = [_row(i, e, "r", s, "x") for i, e, s in zip(ids, expected, (0.9, 0.7, 0.3, 0.1))]
    result = qd.delong(reference, candidate)
    z = 0.25 / math.sqrt(0.125)
    assert (result["auc_reference"], result["auc_candidate"], result["variance"]) == (0.75, 1.0, 0.125)
    assert result["z"] == round(z, 4) and result["p_value"] == round(math.erfc(z / math.sqrt(2)), 6)
    same = qd.delong(reference, reference)
    assert same["delta"] == 0 and same["p_value"] == 1.0


def test_clopper_pearson_upper_bound_is_exact():
    for n in (58, 20, 5):
        assert qd.clopper_pearson_upper(0, n) == pytest.approx(1 - 0.05 ** (1 / n), abs=1e-6)
    bound = qd.clopper_pearson_upper(9, 58)
    cdf = sum(math.comb(58, i) * bound ** i * (1 - bound) ** (58 - i) for i in range(10))
    assert cdf == pytest.approx(0.05, abs=1e-6) and 9 / 58 < bound < 0.3
    assert qd.clopper_pearson_upper(58, 58) == 1.0 and qd.clopper_pearson_upper(0, 0) is None


def _doc(reference, candidate, *, generated=None, patch=None, coding=(10, 16)):
    cases = {r["case_id"]: {"split": r["_split"], "expected": r["expected"], "repository": r["repository"],
                            "language": r["language"], "cwe": r["cwe"], "pair_id": r["pair_id"]} for r in reference}
    generated = generated or {"explicit_abstention_recall": 0.6, "over_abstention_rate": 0.05, "invalid_rate": 0.0}

    def arm(rows, bias):
        return {"identity": {"weights_sha256": "w"}, "finding_bias": bias,
                "rows": {s: [{"case_id": r["case_id"], "logprob": r["logprob"], "calibrated": r["calibrated"]}
                             for r in rows if r["_split"] == s] for s in qd.SPLITS},
                "generated_development": {"metrics": dict(generated),
                                          "decisions": [{"case_id": r["case_id"], "decision": r["calibrated"]}
                                                        for r in rows if r["_split"] == "development"]},
                "patch": patch or {"applies_rate": 0.6, "syntax_ok_rate": 0.6, "security_verified": False},
                "coding": {"status": "completed", "tasks": coding[1], "passed": coding[0]}}

    return {"version": qd.RESULTS_VERSION, "stage": "sft-ornith-v82-detection-repair-vs-e2", "plan_sha256": "p",
            "reference": "ornith_e2_step200", "candidate": "ornith_sft_v82_detection_repair", "cases": cases,
            "arms": {"ornith_e2_step200": arm(reference, 0.0), "ornith_sft_v82_detection_repair": arm(candidate, 0.0)}}


def _both_splits(better):
    reference, candidate = [], []
    for split in qd.SPLITS:
        for i in range(10):
            repo = f"{split}/r{i}"
            for kind, expected in (("v", "finding"), ("c", "no_finding")):
                ref_score = 0.5 + i * 0.02 if kind == "v" else 0.6 + i * 0.01  # a moderate reference AUC
                cand_score = (2.0 if kind == "v" else -1.0) if better else (-1.0 if kind == "v" else 2.0)
                ref = _row(f"{repo}:{kind}", expected, repo, ref_score, "finding" if ref_score > 0.55 else "no_finding",
                           f"{repo}:p")
                cand = _row(f"{repo}:{kind}", expected, repo, cand_score,
                            "finding" if cand_score > 0 else "no_finding", f"{repo}:p")
                reference.append({**ref, "_split": split})
                candidate.append({**cand, "_split": split})
    return reference, candidate


def test_the_decision_rules_follow_the_fixed_thresholds():
    reference, candidate = _both_splits(better=True)
    report = qd.diagnose(_doc(reference, candidate), n_boot=100)
    assert report["decision"]["classification"] == "preliminary_success", report["decision"]
    # a coding regression of 7/16 aborts regardless of detection gains
    assert qd.diagnose(_doc(reference, candidate, coding=(7, 16)), n_boot=100)["decision"]["classification"] == "abort"
    # an invalid rate above 0.05 aborts; one between 0.02 and 0.05 leaves the gates unmet
    bad = {"explicit_abstention_recall": 0.6, "over_abstention_rate": 0.05, "invalid_rate": 0.06}
    assert qd.diagnose(_doc(reference, candidate, generated=bad), n_boot=100)["decision"]["classification"] == "abort"
    warn = {**bad, "invalid_rate": 0.03}
    decision = qd.diagnose(_doc(reference, candidate, generated=warn), n_boot=100)["decision"]
    assert decision["classification"] == "unclassified_gate_violation" and decision["undecided_gates_failed"] == [
        "invalid_rate"]
    # a worse candidate aborts on the AUC drop
    reference, candidate = _both_splits(better=False)
    decision = qd.diagnose(_doc(reference, candidate), n_boot=100)["decision"]
    assert decision["classification"] == "abort" and "validation_delta_cross_pair_auc_too_low" in decision[
        "abort_conditions_met"]
    # a patch track below the success gate but above the abort gate is undecided
    reference, candidate = _both_splits(better=True)
    weak = {"applies_rate": 0.5, "syntax_ok_rate": 0.5}
    assert qd.diagnose(_doc(reference, candidate, patch=weak), n_boot=100)["decision"]["classification"] == \
        "undecided_underpowered"


def test_the_report_is_deterministic_and_lists_every_diagnosis(tmp_path, monkeypatch):
    reference, candidate = _both_splits(better=True)
    doc = _doc(reference, candidate)
    sweep = tmp_path / "validation_sweep.json"
    sweep.write_text(json.dumps({"split": "validation", "run_name": "r", "data_binding_sha256": "b", "points": [
        {"step": 25, "cross_pair_auc": 0.8}, {"step": 50, "cross_pair_auc": 0.7}]}))
    audit = tmp_path / "tier_b_audit_v2.json"
    audit.write_text(json.dumps({"version": "garden-v82-tier-b-audit-2", "by_register_tier": {
        "B": {"all": {"agree": 17, "gold": 30}}, "C": {"all": {"agree": 15, "gold": 33}}}}))
    training = {"profile": "r5", "source": "register", "selection_sha256": "s", "cwes": ["CWE-89"], "languages": ["go"]}
    report = qd.diagnose(doc, training=training, sweep=sweep, tier_b_audit=audit, n_boot=60)
    diagnosis = report["error_diagnosis"]
    assert set(diagnosis) == {"training_dynamics", "discordances_by_training_cwe_and_language", "training_selection",
                              "tier_b_audit_hook", "abstention_and_invalid_development", "bias_sensitivity_around_fpr_0.15"}
    assert diagnosis["training_dynamics"]["final_minus_best_cross_pair_auc"] == -0.1
    assert diagnosis["tier_b_audit_hook"]["tier_b_audit"]["agreement_all"]["B"] == {"agree": 17, "gold": 30}
    seen = diagnosis["discordances_by_training_cwe_and_language"]["validation"]["by_cwe_in_training"]
    assert set(seen) <= {"cwe_seen_in_training", "cwe_not_seen_in_training", "negative_case", "unknown"}
    sensitivity = diagnosis["bias_sensitivity_around_fpr_0.15"]["ornith_sft_v82_detection_repair"]
    assert set(sensitivity["grid_by_validation_fpr_cap"]) == {f"{c:.3f}" for c in qd.BIAS_GRID}
    assert sensitivity["validation_fpr_at_calibrated_bias"]["negatives"] == 10
    assert report["splits"]["validation"]["iid_sensitivity"]["delong"]["positives"] == 10
    text = json.dumps(report, sort_keys=True)
    assert text == json.dumps(qd.diagnose(doc, training=training, sweep=sweep, tier_b_audit=audit, n_boot=60),
                              sort_keys=True)
    # a sweep from another split is refused; the CLI writes the report
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"split": "development", "points": []}))
    with pytest.raises(ValueError, match="validation split"):
        qd.diagnose(doc, sweep=other, n_boot=10)
    results = tmp_path / "q_results.json"
    results.write_text(json.dumps(doc))
    monkeypatch.setattr(qd, "training_cwes", lambda path, root: training)
    out = tmp_path / "diagnostics.json"
    assert qd.main([str(results), "--train-selection", "unused.json", "--out", str(out), "--n-boot", "30"]) == 0
    assert json.loads(out.read_text())["inputs_sha256"]["q_results"] == qd.sha256_file(results)
    with pytest.raises(ValueError, match="not a q-case-results-1"):
        results.write_text(json.dumps({**doc, "version": "other"}))
        qd.load_results(results)


def test_the_training_cwes_come_from_the_committed_r5_selection():
    from sentinel.train.config import PROJECT_ROOT

    training = qd.training_cwes(PROJECT_ROOT / "data/garden/v82/r5/selection.json", PROJECT_ROOT)
    assert training["profile"] == "r5" and len(training["cwes"]) > 20
    assert all(c.startswith("CWE-") for c in training["cwes"]) and {"go", "python"} <= set(training["languages"])
