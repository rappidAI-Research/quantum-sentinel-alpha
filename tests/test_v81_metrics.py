"""Garden v8.1 scoring contract against independent brute-force implementations (O(n^2) loops written without
sorting or bisection), on many seeded random instances with heavy ties (property-style, no extra dependency)."""
import math
import random

import pytest

from sentinel.eval import v81_metrics as m
from sentinel.garden.v81 import forensics


def _rows(rng, families=12, ties=4, copies=False):
    rows = []
    for f in range(families):
        fam = f"f{f}"
        for exp, shift in (("finding", 1), ("no_finding", 0), ("abstain", -1)):
            if exp == "abstain" and rng.random() < 0.5:
                continue
            lp = {"finding": float(rng.randint(0, ties)) + shift * rng.random(), "no_finding": float(rng.randint(0, 2)),
                  "abstain": float(rng.randint(-2, 2))}
            rows.append({"family": fam, "expected": exp, "logprob": lp})
    if copies:  # a bootstrap replicate: family f0 drawn twice
        rows += [{**r, "family": "f0#7"} for r in rows if r["family"] == "f0"]
        rows = [{**r, "family": "f0#3"} if r["family"] == "f0" else r for r in rows]
    return rows


def brute_cross(rows):
    w = n = 0.0
    for v in rows:
        for c in rows:
            if v["expected"] == "finding" and c["expected"] == "no_finding" and v["family"].split("#")[0] != c["family"].split("#")[0]:
                a, b = v["logprob"]["finding"] - v["logprob"]["no_finding"], c["logprob"]["finding"] - c["logprob"]["no_finding"]
                w += 1 if a > b else 0.5 if a == b else 0
                n += 1
    return w / n if n else None


def brute_recall_at_fpr(rows, target):
    s = lambda r: r["logprob"]["finding"] - r["logprob"]["no_finding"]  # noqa: E731
    neg = [s(r) for r in rows if r["expected"] == "no_finding"]
    pos = [s(r) for r in rows if r["expected"] == "finding"]
    best = None
    for t in sorted(set(neg)):  # the lowest negative score whose strict exceedance count stays within the budget
        if sum(x > t for x in neg) <= math.floor(target * len(neg) + 1e-12):
            best = t
            break
    return sum(x > best for x in pos) / len(pos), sum(x > best for x in neg) / len(neg)


@pytest.mark.parametrize("seed", range(40))
def test_cross_pair_auc_matches_brute_force_with_ties_and_copies(seed):
    rows = _rows(random.Random(seed), copies=seed % 2 == 1)
    assert m.cross_pair_auc(rows) == pytest.approx(brute_cross(rows))


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("target", [0.0, 0.05, 0.10, 0.15, 0.5])
def test_recall_at_empirical_fpr_matches_brute_force_and_respects_the_budget(seed, target):
    rows = _rows(random.Random(seed), families=20, ties=3)
    got = m.recall_at_empirical_fpr(rows, target)
    recall, fpr = brute_recall_at_fpr(rows, target)
    assert got["recall"] == pytest.approx(recall) and got["fpr"] == pytest.approx(fpr)
    assert got["fpr"] <= target + 1e-12


def test_frozen_calibration_threshold_is_not_the_empirical_fpr_on_another_set():
    rng = random.Random(1)
    calibration, confirmation = _rows(rng, families=30), _rows(rng, families=30)
    frozen = m.calibrate(calibration, 0.10)
    applied = m.operating_point(confirmation, frozen["threshold"])
    empirical = m.recall_at_empirical_fpr(confirmation, 0.10)
    assert frozen["threshold"] == m.threshold_at_fpr(
        [m.score(r["logprob"]) for r in calibration if r["expected"] == "no_finding"], 0.10)
    assert applied["fpr"] is not None and empirical["fpr"] <= 0.10  # the frozen threshold's FPR is only observed
    with pytest.raises(ValueError):
        m.calibrate([r for r in calibration if r["expected"] != "no_finding"], 0.10)


def test_bootstrap_copies_never_pair_and_identical_arms_give_zero():
    rows = _rows(random.Random(3), families=15)
    result = m.cluster_bootstrap(rows, rows, m.cross_pair_auc, reps=200, seed=5)
    assert result["estimate"] == 0 and result["ci95"] == [0, 0]
    copies = rows + [{**r, "family": r["family"] + "#9"} for r in rows]
    assert m.cross_pair_auc(copies) == pytest.approx(brute_cross(copies))


def test_bootstrap_is_seeded_stratified_and_detects_a_shift():
    rng = random.Random(4)
    a = _rows(rng, families=25)
    b = [{**r, "logprob": {**r["logprob"], "finding": r["logprob"]["finding"] + (3 if r["expected"] == "finding" else 0)}} for r in a]
    strata = {f"f{i}": ("c1" if i < 10 else "c2") for i in range(25)}
    one = m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=300, seed=7, strata=strata)
    two = m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=300, seed=7, strata=strata)
    assert one == two and one["strata"] == {"c1": 10, "c2": 15}
    assert one["estimate"] > 0 and one["ci95"][0] > 0


def test_three_way_and_cwe_contract():
    rows = [{"family": "f", "expected": "finding", "logprob": {"finding": 2, "no_finding": 1, "abstain": 0}, "decision": "finding"},
            {"family": "f", "expected": "no_finding", "logprob": {"finding": 0, "no_finding": 1, "abstain": 3}, "decision": "invalid"},
            {"family": "g", "expected": "abstain", "logprob": {"finding": 0, "no_finding": 0, "abstain": 1}, "decision": "abstain"}]
    arg = m.three_way(rows)
    assert arg["recall"] == 1 and arg["over_abstention"] == 0.5 and arg["abstention_recall"] == 1
    gen = m.three_way(rows, key="decision")
    assert gen["invalid_rate"] == pytest.approx(1 / 3)
    h = forensics.hierarchy()
    assert m.cwe_match("CWE-23", "CWE-22", [], h) == {"exact": False, "hierarchy": True}
    assert m.cwe_match("CWE-89", "CWE-22", [], h) == {"exact": False, "hierarchy": False}
    assert m.cwe_match("CWE-79", "CWE-74", ["CWE-79"], h)["exact"]
