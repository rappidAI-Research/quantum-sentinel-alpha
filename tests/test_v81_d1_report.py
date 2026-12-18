"""Garden v8.1 D1 analysis and cohort evaluation entry: the pre-registered estimator with the A2 repository-cluster
interval, the success rule, incompleteness, and the confirmation cohort's restriction to the frozen study plan."""
import json
import random

import pytest

from sentinel.eval import garden_v8_eval as g
from sentinel.eval import v81_metrics as m


def _rows(shift, seed, families=60, repos=12):
    rng = random.Random(seed)
    out = []
    for f in range(families):
        repo = f"o/r{f % repos}"
        cohort = "temporal" if f % 3 else "repo_disjoint"
        base = rng.gauss(0, 1)
        for expected, mean in (("finding", 1.0 + shift), ("no_finding", 0.0)):
            out.append({"family": f"f{f}", "expected": expected, "cohort": cohort, "repository": f"{cohort}:{repo}"[len(cohort) + 1:],
                        "logprob": {"finding": base + mean + rng.gauss(0, 0.8), "no_finding": 0.0, "abstain": -5.0}})
    return out


def _rows_of(shifts):
    def rows_of(cases, arm, condition):
        return _rows(shifts[arm], 13 if cases == "c_calibration" else 7)
    return rows_of


def test_a_clear_data_effect_is_a_success_and_no_effect_is_not():
    up = {a: 0.0 for a in g.D1_REFERENCE} | {a: 2.5 for a in g.D1_TREATMENT}
    result = g.d1_report(reps=300, rows_of=_rows_of(up))
    assert result["result"] == "success" and result["primary"]["resampling_unit"] == "cluster"
    assert result["primary"]["estimate"] >= 0.03 and result["primary"]["ci95"][0] > 0
    assert all(v > 0 for v in result["per_seed_contrasts"].values())
    assert result["family_cluster_interval"]["resampling_unit"] == "family"
    assert result["primary"]["units"] < result["family_cluster_interval"]["units"]  # repositories, not families
    same = g.d1_report(reps=300, rows_of=_rows_of({a: 0.0 for a in g.D1_REFERENCE + g.D1_TREATMENT}))
    assert same["result"] == "not met" and same["primary"]["estimate"] == pytest.approx(0.0)


def test_one_seed_against_the_effect_blocks_success():
    shifts = {g.D1_REFERENCE[0]: 0.0, g.D1_REFERENCE[1]: 3.0, g.D1_TREATMENT[0]: 6.0, g.D1_TREATMENT[1]: 0.0}
    result = g.d1_report(reps=200, rows_of=_rows_of(shifts))
    assert result["per_seed_contrasts"]["seed 2"] < 0 and result["result"] != "success"


def test_a_missing_arm_makes_the_report_incomplete():
    def rows_of(cases, arm, condition):
        return None if arm == g.D1_TREATMENT[1] and cases == "c_confirmation" else _rows(0.0, 1)
    assert g.d1_report(reps=50, rows_of=rows_of) == {"status": "incomplete", "missing": [g.D1_TREATMENT[1]]}


def test_the_d1_estimator_is_the_mean_of_two_seeds_minus_the_mean_of_two():
    shifts = {g.D1_REFERENCE[0]: 0.0, g.D1_REFERENCE[1]: 0.3, g.D1_TREATMENT[0]: 0.6, g.D1_TREATMENT[1]: 1.2}
    rows = {a: _rows(s, 7) for a, s in shifts.items()}
    auc = {a: m.cross_pair_auc(r) for a, r in rows.items()}
    result = g.d1_report(reps=50, rows_of=lambda cases, arm, condition: rows[arm])
    expected = (auc[g.D1_TREATMENT[0]] + auc[g.D1_TREATMENT[1]]) / 2 - (auc[g.D1_REFERENCE[0]] + auc[g.D1_REFERENCE[1]]) / 2
    assert result["primary"]["estimate"] == pytest.approx(expected)


def test_paired_bootstrap_with_two_arms_equals_the_cluster_bootstrap():
    a, b = _rows(0.0, 3), _rows(0.7, 3)
    clusters = {f"f{f}": f"r{f % 12}" for f in range(60)}
    two = m.paired_bootstrap({"a": a, "b": b}, lambda v: v["b"] - v["a"], m.cross_pair_auc, reps=200, clusters=clusters)
    assert two == m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=200, clusters=clusters)


def test_the_confirmation_cohort_is_only_for_the_frozen_study_plan(tmp_path, monkeypatch):
    from sentinel.garden.v81 import cohorts
    monkeypatch.setattr(cohorts, "STUDY_PLAN", tmp_path / "study_plan.json")
    with pytest.raises(SystemExit, match="no frozen study plan"):
        g.confirmation_arms()
    (tmp_path / "study_plan.json").write_text(json.dumps({"arms": [{"name": "d1_qwen_v81_control_s1234"}]}))
    allowed = g.confirmation_arms()
    assert "v81_d1_qwen_v81_control_s1234" in allowed and "v81_d2_ornith_v81_control_s1234" not in allowed
    monkeypatch.setenv(g.APPROVAL, "1")
    with pytest.raises(SystemExit, match="not an arm of the frozen study plan"):
        g.run("v81_d2_ornith_v81_control_s1234", "c_confirmation")


def test_cohort_inputs_fail_closed_before_materialization_and_on_tampering(tmp_path, monkeypatch):
    from sentinel.garden.v81 import cohort_build as cb
    monkeypatch.setattr(cb, "RUNS", tmp_path)
    monkeypatch.setattr(cb, "CALIBRATION_MANIFEST", tmp_path / "calibration_manifest.json")
    with pytest.raises(SystemExit, match="not materialized"):
        g.load_cohort_inputs("confirmation", "B_context")
    item = {"item_id": "gv81c-1", "condition": "B_context", "language": "Python", "file": "x.py", "context": None, "code": "x"}
    label = {"item_id": "gv81c-1", "family_id": "f", "decision": "finding"}
    manifest = cb.write_items(tmp_path / "calibration", {"A_isolated": [], "B_context": [item]}, [label])
    (tmp_path / "calibration_manifest.json").write_text(json.dumps(manifest))
    assert g.load_cohort_inputs("calibration", "B_context") == [item]
    path = tmp_path / "calibration" / "inputs" / "B_context.jsonl"
    path.write_text(path.read_text().replace('"code": "x"', '"code": "y"'))
    with pytest.raises(ValueError, match="differ from their manifest"):
        g.load_cohort_inputs("calibration", "B_context")


def test_screening_pools_non_confirmation_sets_and_applies_the_go_rule():
    def rows_of(shift_candidate):
        def f(cases, arm, condition):
            # Hold the paired sample fixed so the injected shift is the sole arm difference.
            return _rows(shift_candidate if arm == "cand" else 0.0, g.SCREENING_SETS.index(cases) + 1, families=40)
        return f
    go = g.screening_report("cand", "ref", reps=200, rows_of=rows_of(3.0))
    assert go["decision"] == "advance to a confirmatory study" and set(go["per_set"]) == set(g.SCREENING_SETS)
    assert go["lower_90"] > 0 and go["kind"].startswith("exploratory")
    stop = g.screening_report("cand", "ref", reps=200, rows_of=rows_of(0.0))
    assert stop["decision"] == "do not advance"
    assert stop["pooled"]["estimate"] == 0


def test_screening_never_reads_a_confirmation_cohort():
    with pytest.raises(ValueError, match="never reads a confirmation"):
        g.screening_rows("c_confirmation", "a", "B_context")
    with pytest.raises(ValueError, match="never reads a confirmation"):
        g.screening_rows("v2_confirmation", "a", "B_context")


def test_screening_reports_missing_sets():
    def rows_of(cases, arm, condition):
        return None if cases == "ess" else _rows(0.0, 3, families=30)
    out = g.screening_report("cand", "ref", reps=50, rows_of=rows_of)
    assert out["decision"] == "do not advance"
    assert out["missing_sets"] == ["ess"] and set(out["per_set"]) == {"v8_validation", "c_calibration"}
