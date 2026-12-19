"""CPU diagnostics of the two-arm Q stage (`sft-ornith-v82-detection-repair-vs-e2`): candidate minus E2 Step 200.

Reads the stage's per-case results (`q_results.json`, written by sentinel.eval.q; nothing is re-run) and writes one
deterministic JSON report:

1. **Paired repository-cluster bootstrap** (primary uncertainty): whole repositories are resampled with
   replacement, and both arms' rows of a drawn repository enter together (coupled predictions). Reported for
   delta cross-pair AUC, delta recall at FPR 0.15 (threshold-free, the Q report's definitions) and delta calibrated
   recall (each arm at its own validation-only threshold), with 95 % percentile intervals, per split.
2. **i.i.d. sensitivity checks**, labelled as such because they ignore repository clustering: the exact McNemar
   test of the calibrated decisions, separately on positives (hit: the decision is `finding`) and negatives (no
   false alarm: the decision is not `finding`), and DeLong's test of the paired ROC AUCs.
3. **Five-way error diagnosis**: training dynamics (the run's validation sweep, observation only), paired
   discordances by CWE seen or not seen in the training selection and by language, the hook to the Tier B audits,
   abstention and invalid replies against E2 Step 200, and the logit-bias sensitivity around FPR 0.15 with a
   one-sided 95 % Clopper-Pearson upper bound of the validation FPR.
4. **Decision classification** with the fixed thresholds of the implementation brief (`THRESHOLDS`).

Development has been evaluated repeatedly, so every development difference is exploratory; validation is small.
A classification is a summary of these numbers, never an approval: the owner decides.

    python -m sentinel.eval.q_diagnostics Q_RESULTS --train-selection data/garden/v82/r5/selection.json \\
        --out diagnostics.json [--validation-sweep PATH] [--tier-b-audit PATH] [--human-audit PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from sentinel.eval import e3_heads as heads

VERSION = "q-diagnostics-1"
RESULTS_VERSION = "q-case-results-1"
SEED = 20261218
N_BOOT = 2000
SPLITS = ("validation", "development")
FPR_CAP = 0.15
BIAS_GRID = (0.10, 0.125, 0.15, 0.175, 0.20)
THRESHOLDS = {
    "success": {"delta_cross_pair_auc_min": 0.03, "delta_recall_at_fpr_0.15_min": 0.08,
                "cluster_ci_low_delta_auc_above": 0.0, "dev_fpr_max": 0.18, "invalid_rate_max": 0.02,
                "patch_applies_min": 0.54, "patch_syntax_ok_min": 0.53, "coding_min": [9, 16]},
    "abort": {"delta_cross_pair_auc_at_most": -0.02, "cluster_ci_high_delta_auc_below": 0.0,
              "dev_fpr_above_with_worse_recall": 0.22, "invalid_rate_above": 0.05,
              "explicit_abstention_recall_below": 0.40, "over_abstention_rate_above": 0.20,
              "patch_applies_below": 0.45, "patch_syntax_ok_below": 0.45, "coding_at_most": [7, 16]},
    "undecided_gates": {"dev_fpr_max": 0.20, "invalid_rate_max": 0.02, "coding_min": [9, 16]},
}


def r4(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------------------------


def load_results(path: Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("version") != RESULTS_VERSION:
        raise ValueError(f"{path}: not a {RESULTS_VERSION} file")
    for arm in (doc["reference"], doc["candidate"]):
        if arm not in doc["arms"]:
            raise ValueError(f"{path}: arm {arm} is missing")
    return doc


def paired_rows(doc: dict[str, Any], split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reference and candidate rows of one split, in the same case order, each with the case's metadata."""
    cases = doc["cases"]
    out = []
    if doc["reference"] == doc["candidate"]:
        raise ValueError("the two arms must be distinct")
    expected = {key for key, case in cases.items() if case["split"] == split}
    for arm in (doc["reference"], doc["candidate"]):
        source = doc["arms"][arm]["rows"][split]
        rows = {r["case_id"]: r for r in source}
        if not expected or len(rows) != len(source) or set(rows) != expected:
            raise ValueError(f"{split}: incomplete or duplicate scores")
        out.append(rows)
    order = sorted(out[0])
    for case_id in order:
        if cases.get(case_id, {}).get("split") != split:
            raise ValueError(f"{case_id}: not a {split} case")

    def row(r: dict[str, Any]) -> dict[str, Any]:
        meta = cases[r["case_id"]]
        return {"case_id": r["case_id"], "expected": meta["expected"], "pair_id": meta.get("pair_id"),
                "repository": meta["repository"], "language": meta.get("language"), "cwe": meta.get("cwe"),
                "logprob": r["logprob"], "calibrated": r["calibrated"]}

    return [row(out[0][c]) for c in order], [row(out[1][c]) for c in order]


# ------------------------------------------------------------------------------------------------
# Metrics and the paired repository-cluster bootstrap
# ------------------------------------------------------------------------------------------------


def calibrated_recall(rows: list[dict[str, Any]], weight: Callable = heads._one) -> float | None:
    hits = total = 0.0
    for r in rows:
        if r["expected"] == "finding":
            w = weight(r)
            total += w
            hits += w * (r["calibrated"] == "finding")
    return hits / total if total else None


def calibrated_fpr(rows: list[dict[str, Any]], weight: Callable = heads._one) -> float | None:
    alarms = total = 0.0
    for r in rows:
        if r["expected"] == "no_finding":
            w = weight(r)
            total += w
            alarms += w * (r["calibrated"] == "finding")
    return alarms / total if total else None


METRICS: dict[str, Callable] = {
    "cross_pair_auc": heads.cross_pair_auc,
    "recall_at_fpr_0.15": lambda rows, weight=heads._one: heads.recall_at_fpr(rows, FPR_CAP, weight),
    "calibrated_recall": calibrated_recall,
}


def percentile(values: list[float], q: float) -> float:
    return heads._quantile(sorted(values), q)


def cluster_bootstrap(reference: list[dict[str, Any]], candidate: list[dict[str, Any]], *, n_boot: int = N_BOOT,
                      seed: int = SEED) -> dict[str, Any]:
    """Resample whole repositories with replacement; both arms' rows of a drawn repository enter together."""
    if [r["case_id"] for r in reference] != [r["case_id"] for r in candidate]:
        raise ValueError("the cluster bootstrap needs the same cases in the same order")
    units = sorted({r["repository"] for r in reference})
    rng = random.Random(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        counts = Counter(rng.choice(units) for _ in units)

        def weight(row: dict[str, Any]) -> int:
            return counts.get(row["repository"], 0)

        for name, metric in METRICS.items():
            a, b = metric(reference, weight), metric(candidate, weight)
            if a is not None and b is not None:
                draws[name].append(b - a)
    out = {}
    for name, metric in METRICS.items():
        a, b = metric(reference), metric(candidate)
        values = draws[name]
        low, high = (percentile(values, .025), percentile(values, .975)) if values else (None, None)
        out[name] = {"reference": r4(a), "candidate": r4(b), "delta": r4(None if a is None or b is None else b - a),
                     "ci95": [r4(low), r4(high)], "replicates": len(values),
                     "ci_excludes_zero": bool(values) and (low > 0 or high < 0)}
    return {"resampling_unit": "repository", "repositories": len(units), "n_boot": n_boot, "seed": seed, **out}


# ------------------------------------------------------------------------------------------------
# i.i.d. sensitivity checks
# ------------------------------------------------------------------------------------------------


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """Exact two-sided McNemar test: b = only the reference correct, c = only the candidate correct."""
    n = b + c
    if n == 0:
        return {"b_reference_only": b, "c_candidate_only": c, "discordant": 0, "p_value": 1.0}
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return {"b_reference_only": b, "c_candidate_only": c, "discordant": n, "p_value": round(min(1.0, 2 * tail), 6)}


def mcnemar_split(reference: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    def correct(row: dict[str, Any]) -> bool:
        return row["calibrated"] == "finding" if row["expected"] == "finding" else row["calibrated"] != "finding"

    out = {}
    for label, kind in (("positives", "finding"), ("negatives", "no_finding")):
        b = c = 0
        for ref, cand in zip(reference, candidate, strict=True):
            if ref["expected"] != kind:
                continue
            ok_ref, ok_cand = correct(ref), correct(cand)
            b += ok_ref and not ok_cand
            c += ok_cand and not ok_ref
        out[label] = mcnemar_exact(b, c)
    out["definition"] = ("calibrated decisions at each arm's validation threshold; positives: correct = finding; "
                         "negatives: correct = not finding (no false alarm)")
    return out


def _midrank_components(pos: list[float], neg: list[float]) -> tuple[list[float], list[float]]:
    v10 = [sum(1.0 if x > y else 0.5 if x == y else 0.0 for y in neg) / len(neg) for x in pos]
    v01 = [sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in pos) / len(pos) for y in neg]
    return v10, v01


def _cov(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return 0.0
    ma, mb = sum(a) / n, sum(b) / n
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (n - 1)


def delong(reference: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any] | None:
    """DeLong's test of two paired ROC AUCs (finding against no_finding on the finding score)."""
    pos_ids = [i for i, r in enumerate(reference) if r["expected"] == "finding"]
    neg_ids = [i for i, r in enumerate(reference) if r["expected"] == "no_finding"]
    if not pos_ids or not neg_ids:
        return None
    comps = []
    for rows in (reference, candidate):
        pos = [heads.finding_score(rows[i]) for i in pos_ids]
        neg = [heads.finding_score(rows[i]) for i in neg_ids]
        comps.append(_midrank_components(pos, neg))
    auc = [sum(v10) / len(v10) for v10, _ in comps]
    (a10, a01), (b10, b01) = comps
    m, n = len(pos_ids), len(neg_ids)
    var = (_cov(a10, a10) + _cov(b10, b10) - 2 * _cov(a10, b10)) / m + \
          (_cov(a01, a01) + _cov(b01, b01) - 2 * _cov(a01, b01)) / n
    delta = auc[1] - auc[0]
    if var <= 0:
        z, p = None, (1.0 if delta == 0 else 0.0)
    else:
        z = delta / math.sqrt(var)
        p = math.erfc(abs(z) / math.sqrt(2))
    return {"auc_reference": r4(auc[0]), "auc_candidate": r4(auc[1]), "delta": r4(delta),
            "variance": None if var <= 0 else round(var, 8), "z": None if z is None else round(z, 4),
            "p_value": round(p, 6), "positives": m, "negatives": n}


# ------------------------------------------------------------------------------------------------
# Five-way error diagnosis
# ------------------------------------------------------------------------------------------------


def training_cwes(selection_path: Path, root: Path) -> dict[str, Any]:
    """CWEs and languages of the training detection findings of a curated selection: from the materialized export
    rows when present, otherwise from the family register through the committed manifest's record ids."""
    from sentinel.garden.v82 import curate

    selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    profile = next((p for p, s in curate.PROFILES.items() if s["rules"] == selection.get("version")), None)
    if profile is None:
        raise ValueError(f"{selection_path}: unknown curation rules {selection.get('version')!r}")
    spec = curate.PROFILES[profile]
    rows_path = root / spec["export_dir"] / "train.jsonl"
    cwes, languages = Counter(), Counter()
    if rows_path.is_file():
        source = "export_rows"
        with open(rows_path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("task") == "detection" and record.get("decision") == "finding":
                    cwes[json.loads(record["control_target"]).get("cwe")] += 1
                    languages[record.get("language")] += 1
    else:
        from sentinel.garden.x1 import common

        source = "register"
        manifest = json.loads((root / spec["manifest"]).read_text(encoding="utf-8"))
        v8 = common.v8_families(root)
        for family in sorted({rid.split(":", 1)[0] for rid in manifest["records"]}):
            meta = common.family_meta(root, family, v8)
            if meta is None or meta.get("split") != "train":
                continue
            for cwe in meta.get("cwes") or [meta.get("primary_cwe")]:
                cwes[cwe] += 1
            languages[meta.get("language")] += 1
    return {"profile": profile, "source": source, "selection_sha256": sha256_file(selection_path),
            "cwes": sorted(c for c in cwes if c), "languages": sorted(l for l in languages if l)}


def discordances(reference: list[dict[str, Any]], candidate: list[dict[str, Any]],
                 seen_cwes: set[str] | None) -> dict[str, Any]:
    """Paired discordant cases (one arm correct, the other not) by CWE seen in training and by language."""
    def correct(row: dict[str, Any]) -> bool:
        return row["calibrated"] == "finding" if row["expected"] == "finding" else row["calibrated"] != "finding"

    by_cwe: dict[str, Counter] = defaultdict(Counter)
    by_language: dict[str, Counter] = defaultdict(Counter)
    for ref, cand in zip(reference, candidate, strict=True):
        if ref["expected"] not in ("finding", "no_finding") or correct(ref) == correct(cand):
            continue
        side = "candidate_better" if correct(cand) else "reference_better"
        if ref["expected"] == "no_finding":
            seen = "negative_case"  # a corrected twin has no CWE of its own
        elif seen_cwes is None or not ref.get("cwe"):
            seen = "unknown"
        else:
            seen = "cwe_seen_in_training" if ref["cwe"] in seen_cwes else "cwe_not_seen_in_training"
        by_cwe[seen][side] += 1
        by_language[ref.get("language") or "unknown"][side] += 1
    return {"by_cwe_in_training": {k: dict(sorted(v.items())) for k, v in sorted(by_cwe.items())},
            "by_language": {k: dict(sorted(v.items())) for k, v in sorted(by_language.items())}}


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float | None:
    """One-sided (1 - alpha) upper bound of a binomial proportion: the p with P(X <= k | n, p) = alpha."""
    if n == 0:
        return None
    if k >= n:
        return 1.0

    def cdf(p: float) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))

    low, high = k / n, 1.0
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if cdf(mid) > alpha else (low, mid)
    return round(high, 6)


def bias_sensitivity(arm: dict[str, Any], validation: list[dict[str, Any]],
                     development: list[dict[str, Any]]) -> dict[str, Any]:
    """Operating points when the finding bias is chosen on validation for FPR caps around 0.15 (development read
    only), and the upper bound of the validation FPR at the arm's own calibrated threshold."""
    from sentinel.eval import decision_scores as scores

    grid = {}
    for cap in BIAS_GRID:
        try:
            bias = heads.validation_bias(validation, cap)
        except ValueError:
            grid[f"{cap:.3f}"] = {"bias": None}
            continue
        point = {}
        for name, rows in (("validation", validation), ("development", development)):
            m = scores.decision_metrics([{**r, "decision": scores.with_bias(r, bias)} for r in rows])
            point[name] = {"recall": m["recall"], "false_positive_rate": m["false_positive_rate"]}
        grid[f"{cap:.3f}"] = {"bias": round(bias, 6), **point}
    negatives = [r for r in validation if r["expected"] == "no_finding"]
    alarms = sum(r["calibrated"] == "finding" for r in negatives)
    return {"calibrated_bias": arm["finding_bias"], "grid_by_validation_fpr_cap": grid,
            "validation_fpr_at_calibrated_bias": {
                "false_positives": alarms, "negatives": len(negatives),
                "estimate": r4(alarms / len(negatives)) if negatives else None,
                "clopper_pearson_upper_95_one_sided": clopper_pearson_upper(alarms, len(negatives))}}


def abstention_invalid(doc: dict[str, Any]) -> dict[str, Any]:
    keys = ("explicit_abstention_recall", "over_abstention_rate", "invalid_rate")
    ref, cand = (doc["arms"][a]["generated_development"] for a in (doc["reference"], doc["candidate"]))
    out = {"reference": {k: ref["metrics"].get(k) for k in keys}, "candidate": {k: cand["metrics"].get(k) for k in keys}}
    out["delta"] = {k: r4(None if out["reference"][k] is None or out["candidate"][k] is None
                          else out["candidate"][k] - out["reference"][k]) for k in keys}
    a = {d["case_id"]: d["decision"] for d in ref["decisions"]}
    b = {d["case_id"]: d["decision"] for d in cand["decisions"]}
    expected = {key for key, case in doc["cases"].items() if case["split"] == "development"}
    if (not expected or set(a) != expected or set(b) != expected
            or len(a) != len(ref["decisions"]) or len(b) != len(cand["decisions"])):
        raise ValueError("incomplete or duplicate development decisions")
    common = sorted(expected)
    out["invalid_mcnemar"] = mcnemar_exact(sum(a[c] != "invalid" and b[c] == "invalid" for c in common),
                                           sum(a[c] == "invalid" and b[c] != "invalid" for c in common))
    out["invalid_mcnemar"]["definition"] = "b: only the candidate invalid; c: only the reference invalid (i.i.d.)"
    return out


def tier_b_hook(tier_b_audit: Path | None, human_audit: Path | None) -> dict[str, Any]:
    """Link to AP-2: the Tier B audits that say how far the candidate's static-evidence training labels hold."""
    out: dict[str, Any] = {"reading": "the candidate's training data is mostly Tier B (static mechanism evidence); "
                                      "these audits bound how far its labels can be trusted"}
    if tier_b_audit is not None:
        audit = json.loads(Path(tier_b_audit).read_text(encoding="utf-8"))
        tiers = audit.get("by_register_tier") or {}
        out["tier_b_audit"] = {"file_sha256": sha256_file(tier_b_audit), "version": audit.get("version"),
                               "agreement_all": {t: (tiers.get(t) or {}).get("all") for t in ("B", "C")}}
    if human_audit is not None:
        scored = json.loads(Path(human_audit).read_text(encoding="utf-8"))
        out["human_audit"] = {"file_sha256": sha256_file(human_audit), "version": scored.get("version"),
                              "label_correctness": scored.get("weighted_correctness"), "kappa": scored.get("cohen_kappa")}
    if len(out) == 1:
        out["status"] = "no audit file provided"
    return out


def training_dynamics(sweep_path: Path | None) -> dict[str, Any]:
    if sweep_path is None:
        return {"status": "no validation sweep provided"}
    sweep = json.loads(Path(sweep_path).read_text(encoding="utf-8"))
    if sweep.get("split") != "validation":
        raise ValueError("a validation sweep must be computed on the validation split")
    points = [p for p in sweep["points"] if p.get("cross_pair_auc") is not None]
    final = max(sweep["points"], key=lambda p: p["step"]) if sweep["points"] else None
    best = max(points, key=lambda p: (p["cross_pair_auc"], -p["step"])) if points else None
    return {"file_sha256": sha256_file(sweep_path), "run_name": sweep.get("run_name"),
            "data_binding_sha256": sweep.get("data_binding_sha256"), "points": len(sweep["points"]),
            "final": final, "best_cross_pair_auc": best,
            "final_minus_best_cross_pair_auc": r4(None if not final or not best or final.get("cross_pair_auc") is None
                                                  else final["cross_pair_auc"] - best["cross_pair_auc"]),
            "note": "observation only: the endpoint stays the final step; no checkpoint is selected"}


# ------------------------------------------------------------------------------------------------
# Decision classification
# ------------------------------------------------------------------------------------------------


def classify(splits: dict[str, Any], doc: dict[str, Any], generated: dict[str, Any]) -> dict[str, Any]:
    s, a, g = THRESHOLDS["success"], THRESHOLDS["abort"], THRESHOLDS["undecided_gates"]
    candidate = doc["arms"][doc["candidate"]]
    dev_fpr = splits["development"]["calibrated"]["candidate_fpr"]
    dev_recall_delta = splits["development"]["cluster_bootstrap"]["calibrated_recall"]["delta"]
    invalid = generated["candidate"]["invalid_rate"]
    abstention = generated["candidate"]["explicit_abstention_recall"]
    over = generated["candidate"]["over_abstention_rate"]
    applies, syntax = candidate["patch"].get("applies_rate"), candidate["patch"].get("syntax_ok_rate")
    coding = candidate["coding"]
    passed, tasks = coding.get("passed"), coding.get("tasks")
    values = {"dev_fpr": dev_fpr, "dev_delta_calibrated_recall": dev_recall_delta, "invalid_rate": invalid,
              "explicit_abstention_recall": abstention, "over_abstention_rate": over, "patch_applies": applies,
              "patch_syntax_ok": syntax, "coding_passed": passed, "coding_tasks": tasks}
    for split in SPLITS:
        boot = splits[split]["cluster_bootstrap"]
        values[f"{split}_delta_cross_pair_auc"] = boot["cross_pair_auc"]["delta"]
        values[f"{split}_delta_auc_ci95"] = boot["cross_pair_auc"]["ci95"]
        values[f"{split}_delta_recall_at_fpr_0.15"] = boot["recall_at_fpr_0.15"]["delta"]
    required = [k for k, v in values.items() if v is None or (isinstance(v, list) and None in v)]
    if required:
        return {"classification": "incomplete_inputs", "missing": sorted(required), "values": values,
                "thresholds": THRESHOLDS}

    def coding_at_least(pair: list[int]) -> bool:
        return passed * pair[1] >= pair[0] * tasks

    def coding_at_most(pair: list[int]) -> bool:
        return passed * pair[1] <= pair[0] * tasks

    abort = {
        **{f"{split}_delta_cross_pair_auc_too_low": values[f"{split}_delta_cross_pair_auc"] <= a["delta_cross_pair_auc_at_most"]
           or values[f"{split}_delta_auc_ci95"][1] < a["cluster_ci_high_delta_auc_below"] for split in SPLITS},
        "dev_fpr_high_with_worse_recall": dev_fpr > a["dev_fpr_above_with_worse_recall"] and dev_recall_delta < 0,
        "invalid_rate_high": invalid > a["invalid_rate_above"],
        "explicit_abstention_recall_low": abstention < a["explicit_abstention_recall_below"],
        "over_abstention_high": over > a["over_abstention_rate_above"],
        "patch_applies_low": applies < a["patch_applies_below"], "patch_syntax_low": syntax < a["patch_syntax_ok_below"],
        "coding_regression": coding_at_most(a["coding_at_most"]),
    }
    success = {
        **{f"{split}_delta_cross_pair_auc": values[f"{split}_delta_cross_pair_auc"] >= s["delta_cross_pair_auc_min"]
           for split in SPLITS},
        **{f"{split}_delta_recall_at_fpr_0.15": values[f"{split}_delta_recall_at_fpr_0.15"] >= s["delta_recall_at_fpr_0.15_min"]
           for split in SPLITS},
        **{f"{split}_cluster_ci_low_delta_auc_positive": values[f"{split}_delta_auc_ci95"][0] > s["cluster_ci_low_delta_auc_above"]
           for split in SPLITS},
        "dev_fpr": dev_fpr <= s["dev_fpr_max"], "invalid_rate": invalid <= s["invalid_rate_max"],
        "patch_applies": applies >= s["patch_applies_min"], "patch_syntax_ok": syntax >= s["patch_syntax_ok_min"],
        "coding": coding_at_least(s["coding_min"]),
    }
    gates = {"dev_fpr": dev_fpr <= g["dev_fpr_max"], "invalid_rate": invalid <= g["invalid_rate_max"],
             "coding": coding_at_least(g["coding_min"])}
    if any(abort.values()):
        label = "abort"
    elif all(success.values()):
        label = "preliminary_success"
    elif all(gates.values()):
        label = "undecided_underpowered"
    else:
        label = "unclassified_gate_violation"
    return {"classification": label, "abort_conditions_met": sorted(k for k, v in abort.items() if v),
            "success_conditions_failed": sorted(k for k, v in success.items() if not v),
            "undecided_gates_failed": sorted(k for k, v in gates.items() if not v),
            "values": values, "thresholds": THRESHOLDS,
            "note": "a summary of fixed thresholds, not an approval; the owner decides the next experiment"}


# ------------------------------------------------------------------------------------------------
# Report
# ------------------------------------------------------------------------------------------------


def diagnose(doc: dict[str, Any], *, training: dict[str, Any] | None = None, sweep: Path | None = None,
             tier_b_audit: Path | None = None, human_audit: Path | None = None, n_boot: int = N_BOOT,
             seed: int = SEED) -> dict[str, Any]:
    seen = None if training is None else set(training["cwes"])
    rows = {split: paired_rows(doc, split) for split in SPLITS}
    splits = {}
    for split, (reference, candidate) in rows.items():
        splits[split] = {
            "cases": len(reference),
            "positives": sum(r["expected"] == "finding" for r in reference),
            "negatives": sum(r["expected"] == "no_finding" for r in reference),
            "cluster_bootstrap": cluster_bootstrap(reference, candidate, n_boot=n_boot, seed=seed),
            "calibrated": {"reference_fpr": r4(calibrated_fpr(reference)), "candidate_fpr": r4(calibrated_fpr(candidate))},
            "iid_sensitivity": {"mcnemar": mcnemar_split(reference, candidate), "delong": delong(reference, candidate),
                                "note": "assumes independent cases (ignores repository clustering): a sensitivity "
                                        "check, not the primary interval"},
            "discordances": discordances(reference, candidate, seen),
        }
    generated = abstention_invalid(doc)
    sensitivity = {arm: bias_sensitivity(doc["arms"][arm], *[paired_rows(doc, s)[i] for s in SPLITS])
                   for i, arm in enumerate((doc["reference"], doc["candidate"]))}
    return {
        "version": VERSION, "stage": doc["stage"], "plan_sha256": doc["plan_sha256"],
        "comparison": f"{doc['candidate']} minus {doc['reference']}",
        "arms": {arm: doc["arms"][arm]["identity"] for arm in (doc["reference"], doc["candidate"])},
        "splits": splits,
        "error_diagnosis": {
            "training_dynamics": training_dynamics(sweep),
            "discordances_by_training_cwe_and_language": {split: splits[split]["discordances"] for split in SPLITS},
            "training_selection": training and {k: v for k, v in training.items() if k != "cwes"} | {
                "cwe_count": len(training["cwes"])},
            "tier_b_audit_hook": tier_b_hook(tier_b_audit, human_audit),
            "abstention_and_invalid_development": generated,
            "bias_sensitivity_around_fpr_0.15": sensitivity,
        },
        "repair_and_coding": {arm: {"patch": doc["arms"][arm]["patch"], "coding": doc["arms"][arm]["coding"]}
                              for arm in (doc["reference"], doc["candidate"])},
        "decision": classify(splits, doc, generated),
        "notes": ["development has been evaluated repeatedly: every development difference is exploratory",
                  f"validation has {splits['validation']['negatives']} negatives: FPR estimates near the cap are wide",
                  "the patch track is static (applies, syntax, match with the upstream fix): never a verified fix"],
    }


def main(argv: list[str] | None = None) -> int:
    from sentinel.train.config import PROJECT_ROOT

    parser = argparse.ArgumentParser(prog="python -m sentinel.eval.q_diagnostics", description=__doc__.split("\n")[0])
    parser.add_argument("q_results", type=Path)
    parser.add_argument("--train-selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation-sweep", type=Path)
    parser.add_argument("--tier-b-audit", type=Path)
    parser.add_argument("--human-audit", type=Path)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    try:
        doc = load_results(args.q_results)
        training = training_cwes(args.train_selection, PROJECT_ROOT)
        report = diagnose(doc, training=training, sweep=args.validation_sweep, tier_b_audit=args.tier_b_audit,
                          human_audit=args.human_audit, n_boot=args.n_boot, seed=args.seed)
    except (ValueError, KeyError, OSError) as exc:
        print(f"diagnostics refused: {exc}", file=sys.stderr)
        return 2
    report["inputs_sha256"] = {"q_results": sha256_file(args.q_results)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(json.dumps(report["decision"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
