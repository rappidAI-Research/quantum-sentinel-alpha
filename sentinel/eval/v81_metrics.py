"""Garden v8.1 scoring contract (docs/GARDEN_V81_PREREGISTRATION.md). Historical metrics in sentinel.ess.ess1 stay unchanged.

One decision score for every threshold-free and fixed-FPR analysis:

    s = logprob(finding) - logprob(no_finding)

Definitions (all ties counted conservatively or as 0.5 where stated):

- **cross-pair AUC:** P(s_v > s_c) + 0.5 P(s_v = s_c) over vulnerable items v and corrected items c of *different
  original families*. Bootstrap copies `f#k` of one family are the same original family and never pair.
- **matched-pair AUC:** the same over v and c of the same family (diagnostic only; length-confounded).
- **recall at an empirical FPR (threshold-free on one set):** with n negatives and k = floor(target * n), the
  threshold is the (k+1)-th largest negative score; recall = share of positives with s strictly above it. No
  interpolation, so the realized FPR is <= target. Not interchangeable with:
- **recall at a frozen calibration threshold:** the same threshold rule on the *calibration* set, frozen, then
  applied to another set, where the observed FPR is reported with its own interval.
- **three-way decisions:** argmax over {finding, no_finding, abstain} or the parsed generated decision; reported
  separately from score metrics.
- **CWE:** exact, and hierarchy-aware (equal, or a MITRE view-1000 parent or child of the label); both reported.

`cluster_bootstrap` is a paired percentile bootstrap over original families, optionally stratified (e.g. by cohort)
and optionally over coarser units (e.g. repositories) when families are not independent.
"""
from __future__ import annotations

import bisect
import math
import random
from collections import defaultdict
from typing import Any, Callable, Iterable

VERSION = "garden-v81-metrics-1"


def origin(family: str) -> str:
    return family.split("#", 1)[0]


def score(lp: dict[str, float]) -> float:
    return lp["finding"] - lp["no_finding"]


def _wins(pos: list[float], neg_sorted: list[float]) -> float:
    total = 0.0
    for s in pos:
        lo, hi = bisect.bisect_left(neg_sorted, s), bisect.bisect_right(neg_sorted, s)
        total += lo + 0.5 * (hi - lo)
    return total


def roc_auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return _wins(pos, sorted(neg)) / (len(pos) * len(neg))


def _split(rows: Iterable[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    pos, neg = [], []
    for r in rows:
        (pos if r["expected"] == "finding" else neg if r["expected"] == "no_finding" else []).append(r)
    return pos, neg


def cross_pair_auc(rows: list[dict[str, Any]]) -> float | None:
    """Exact O(n log n): all pairs minus pairs of the same original family."""
    pos, neg = _split(rows)
    if not pos or not neg:
        return None
    all_wins = _wins([score(r["logprob"]) for r in pos], sorted(score(r["logprob"]) for r in neg))
    by_family: dict[str, list[float]] = defaultdict(list)
    for r in neg:
        by_family[origin(r["family"])].append(score(r["logprob"]))
    same_wins = same_pairs = 0.0
    for r in pos:
        others = by_family.get(origin(r["family"]), [])
        if others:
            same_wins += _wins([score(r["logprob"])], sorted(others))
            same_pairs += len(others)
    total = len(pos) * len(neg) - same_pairs
    return (all_wins - same_wins) / total if total else None


def matched_pair_auc(rows: list[dict[str, Any]]) -> float | None:
    pos, neg = _split(rows)
    by_family: dict[str, list[float]] = defaultdict(list)
    for r in neg:
        by_family[r["family"]].append(score(r["logprob"]))  # copies pair only with themselves
    wins = pairs = 0.0
    for r in pos:
        for c in by_family.get(r["family"], []):
            s = score(r["logprob"])
            wins += 1.0 if s > c else 0.5 if s == c else 0.0
            pairs += 1
    return wins / pairs if pairs else None


def threshold_at_fpr(negatives: list[float], target: float) -> float | None:
    """The (k+1)-th largest negative score, k = floor(target * n): positives strictly above it are flagged."""
    if not negatives or not 0 <= target < 1:
        return None
    ordered = sorted(negatives, reverse=True)
    k = math.floor(target * len(ordered) + 1e-12)
    return ordered[min(k, len(ordered) - 1)]


def recall_at_empirical_fpr(rows: list[dict[str, Any]], target: float) -> dict[str, Any] | None:
    pos, neg = _split(rows)
    t = threshold_at_fpr([score(r["logprob"]) for r in neg], target)
    if t is None or not pos:
        return None
    return {"threshold": t, **operating_point(rows, t)}


def operating_point(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Binary decision finding iff s > threshold, on finding/no_finding items (abstain items excluded)."""
    pos, neg = _split(rows)
    tp = sum(score(r["logprob"]) > threshold for r in pos)
    fp = sum(score(r["logprob"]) > threshold for r in neg)
    return {"recall": tp / len(pos) if pos else None, "fpr": fp / len(neg) if neg else None,
            "precision": tp / (tp + fp) if tp + fp else None, "positives": len(pos), "negatives": len(neg),
            "true_positives": tp, "false_positives": fp}


def calibrate(calibration_rows: list[dict[str, Any]], target: float) -> dict[str, Any]:
    """A frozen threshold from the calibration set (never from the set it is applied to)."""
    _, neg = _split(calibration_rows)
    t = threshold_at_fpr([score(r["logprob"]) for r in neg], target)
    if t is None:
        raise ValueError("the calibration set has no negatives")
    return {"version": VERSION, "target_fpr": target, "threshold": t, "calibration_negatives": len(neg)}


def three_way(rows: list[dict[str, Any]], key: str = "argmax") -> dict[str, Any]:
    """key 'argmax' (from logprob) or 'decision' (a parsed generated decision)."""
    decided = [r.get("decision") if key == "decision" else max(r["logprob"], key=r["logprob"].get) for r in rows]
    pos = [d for r, d in zip(rows, decided) if r["expected"] == "finding"]
    neg = [d for r, d in zip(rows, decided) if r["expected"] == "no_finding"]
    absn = [d for r, d in zip(rows, decided) if r["expected"] == "abstain"]
    tp, fp = pos.count("finding"), neg.count("finding")
    return {"accuracy": sum(d == r["expected"] for r, d in zip(rows, decided)) / len(rows) if rows else None,
            "recall": tp / len(pos) if pos else None, "fpr": fp / len(neg) if neg else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "abstention_recall": absn.count("abstain") / len(absn) if absn else None,
            "over_abstention": (pos + neg).count("abstain") / len(pos + neg) if pos + neg else None,
            "invalid_rate": decided.count("invalid") / len(decided) if decided else None}


def cwe_match(predicted: str | None, label: str | None, alternates: Iterable[str], hierarchy: dict[str, Any]) -> dict[str, bool]:
    accepted = {label, *alternates} - {None}
    exact = predicted in accepted
    related = exact
    if predicted and not exact:
        parents = set((hierarchy.get(predicted) or {}).get("parents_1000", []))
        for a in accepted:
            if a in parents or predicted in set((hierarchy.get(a) or {}).get("parents_1000", [])):
                related = True
    return {"exact": exact, "hierarchy": related}


def paired_bootstrap(rows_by_arm: dict[str, list[dict[str, Any]]], combine: Callable[[dict[str, float]], float],
                     statistic: Callable[[list[dict[str, Any]]], float | None], *, reps: int = 2000,
                     seed: int = 20261211, strata: dict[str, str] | None = None,
                     clusters: dict[str, str] | None = None) -> dict[str, Any]:
    """Paired percentile bootstrap of combine({arm: statistic(rows of arm)}) over original families (within strata):
    every replicate draws the same units for every arm, e.g. the D1 estimate (mean of two seeds minus mean of two).

    `clusters` maps every original family to a coarser resampling unit (e.g. its repository): whole units are drawn,
    so families that share a repository are not treated as independent. Every family needs a unit (fail closed), and
    a unit must lie in one stratum. Without `clusters` the unit is the family; identity clusters give the identical
    result. Only families present in every arm are used.
    """
    arms = sorted(rows_by_arm)
    index = {name: defaultdict(list) for name in arms}
    for name in arms:
        for r in rows_by_arm[name]:
            index[name][origin(r["family"])].append(r)
    families = sorted(set.intersection(*(set(index[name]) for name in arms)))
    if clusters is not None and (missing := [f for f in families if f not in clusters]):
        raise ValueError(f"no resampling unit for {len(missing)} families, e.g. {missing[0]}")
    members: dict[str, list[str]] = defaultdict(list)
    for f in families:
        members[clusters[f] if clusters is not None else f].append(f)
    groups: dict[str, list[str]] = defaultdict(list)
    for unit, fs in sorted(members.items()):
        stratum = {(strata or {}).get(f, "all") for f in fs}
        if len(stratum) != 1:
            raise ValueError(f"resampling unit {unit} spans strata {sorted(stratum)}")
        groups[stratum.pop()].append(unit)

    def value(name, sample):
        out = []
        for k, f in enumerate(sample):
            out += [{**r, "family": f"{f}#{k}"} for r in index[name][f]]
        return statistic(out)

    def estimate(sample):
        values = {name: value(name, sample) for name in arms}
        return None if any(v is None for v in values.values()) else combine(values)
    point = estimate(families)
    rng, values = random.Random(seed), []
    for _ in range(reps):
        sample = [f for key in sorted(groups) for g in [groups[key]] for _ in g for f in members[rng.choice(g)]]
        v = estimate(sample)
        if v is not None:
            values.append(v)
    values.sort()
    ci = ([values[int(0.025 * len(values))], values[int(math.ceil(0.975 * len(values))) - 1]]
          if len(values) >= 0.9 * reps else None)
    return {"estimate": point, "ci95": ci, "families": len(families), "replicates": len(values),
            "resampling_unit": "family" if clusters is None else "cluster", "units": len(members),
            "strata": {k: len(v) for k, v in sorted(groups.items())}}


def cluster_bootstrap(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]],
                      statistic: Callable[[list[dict[str, Any]]], float | None], *, reps: int = 2000,
                      seed: int = 20261211, strata: dict[str, str] | None = None,
                      clusters: dict[str, str] | None = None) -> dict[str, Any]:
    """Paired percentile bootstrap of statistic(b) - statistic(a) (see `paired_bootstrap`)."""
    return paired_bootstrap({"a": rows_a, "b": rows_b}, lambda v: v["b"] - v["a"], statistic, reps=reps, seed=seed,
                            strata=strata, clusters=clusters)
