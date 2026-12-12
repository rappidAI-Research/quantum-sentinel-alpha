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


def _shifted(rows, shift_of):
    return [{**r, "logprob": {**r["logprob"], "finding": r["logprob"]["finding"]
                              + (shift_of(r["family"]) if r["expected"] == "finding" else 0)}} for r in rows]


def test_identity_clusters_reproduce_the_family_bootstrap():
    rng = random.Random(11)
    a = _rows(rng, families=20)
    b = _shifted(a, lambda f: 1.5)
    strata = {f"f{i}": ("c1" if i < 8 else "c2") for i in range(20)}
    plain = m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=300, seed=3, strata=strata)
    ident = m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=300, seed=3, strata=strata,
                                clusters={f"f{i}": f"f{i}" for i in range(20)})
    assert {k: v for k, v in ident.items() if k != "resampling_unit"} == \
           {k: v for k, v in plain.items() if k != "resampling_unit"}
    assert plain["resampling_unit"] == "family" and ident["resampling_unit"] == "cluster" and ident["units"] == 20


def test_one_cluster_per_stratum_has_no_resampling_variance():
    rng = random.Random(12)
    a = _rows(rng, families=12)
    b = _shifted(a, lambda f: rng.random())
    strata = {f"f{i}": ("c1" if i < 5 else "c2") for i in range(12)}
    clusters = {f"f{i}": ("r1" if i < 5 else "r2") for i in range(12)}
    result = m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=100, seed=1, strata=strata, clusters=clusters)
    assert result["ci95"] == [result["estimate"], result["estimate"]] and result["units"] == 2


def test_cluster_bootstrap_fails_closed():
    rows = _rows(random.Random(13), families=4)
    with pytest.raises(ValueError, match="no resampling unit"):
        m.cluster_bootstrap(rows, rows, m.cross_pair_auc, reps=10, clusters={"f0": "r", "f1": "r", "f2": "r"})
    with pytest.raises(ValueError, match="spans strata"):
        m.cluster_bootstrap(rows, rows, m.cross_pair_auc, reps=10, clusters={f"f{i}": "r" for i in range(4)},
                            strata={"f0": "c1", "f1": "c1", "f2": "c2", "f3": "c2"})


def test_cluster_interval_endpoints_are_brute_force_resamples():
    """Two repositories: every replicate is one of the 4 ordered draws; both endpoints must be among them."""
    rng = random.Random(14)
    a = _rows(rng, families=6)
    b = _shifted(a, lambda f: 2.0 if f in ("f0", "f1", "f2") else -1.0)
    clusters = {f"f{i}": ("r1" if i < 3 else "r2") for i in range(6)}
    members = {"r1": ["f0", "f1", "f2"], "r2": ["f3", "f4", "f5"]}

    def draw(units):
        sample = [f for u in units for f in members[u]]
        def value(rows):
            out = []
            for k, f in enumerate(sample):
                out += [{**r, "family": f"{f}#{k}"} for r in rows if r["family"] == f]
            return m.cross_pair_auc(out)
        return value(b) - value(a)
    possible = {draw(d) for d in (("r1", "r1"), ("r1", "r2"), ("r2", "r1"), ("r2", "r2"))}
    result = m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=400, seed=9, clusters=clusters)
    assert all(any(math.isclose(x, p) for p in possible) for x in result["ci95"])


def test_repository_clusters_widen_the_interval_when_effects_are_repository_specific():
    rng = random.Random(15)
    a = _rows(rng, families=40, ties=8)
    repo = {f"f{i}": f"r{i // 5}" for i in range(40)}
    effect = {f"r{j}": (2.5 if j % 2 else -2.0) for j in range(8)}
    b = _shifted(a, lambda f: effect[repo[f]])
    fam = m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=500, seed=2)
    rep = m.cluster_bootstrap(a, b, m.cross_pair_auc, reps=500, seed=2, clusters=repo)
    assert fam["estimate"] == rep["estimate"]
    assert rep["ci95"][1] - rep["ci95"][0] > fam["ci95"][1] - fam["ci95"][0]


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
