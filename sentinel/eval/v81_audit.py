"""Garden v8.1 Phase A1: integrity audit of the completed Garden v8 evaluations (CPU, read only).

Inputs are the aggregate result files of the AWS runs, committed byte for byte under
data/garden/v8/results/ (metrics only, no code, no model output). The audit:

- verifies every central number of the Garden v8.1 brief against those files (or marks it unverifiable);
- checks that the separately published subsets agree with the full comparison;
- measures how well arm orderings replicate across independent cohorts (rank agreement);
- derives the standard error of every paired family-cluster contrast from its 95 % interval and with it
  the minimum detectable effect (80 % power, two-sided 5 %) and the cohort size each threshold would need;
- counts intervals that exclude zero against the number expected by chance (multiplicity);
- records the score definitions behind each metric (read from the evaluation code, not restated by hand).

Nothing here changes a historical result, metric, threshold or criterion.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import statistics
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT

VERSION = "garden-v81-integrity-v1"
RESULTS = PROJECT_ROOT / "data" / "garden" / "v8" / "results"
OUT = PROJECT_ROOT / "data" / "garden" / "v81" / "audit" / "integrity.json"
FILES = {
    "validation": "validation_full.json",           # frozen v8 validation families, all seven arms
    "validation_v8_arms": "validation_v8_arms.json",  # subset published first (v8 arms only)
    "validation_historical": "validation_historical.json",  # subset with the historical arms
    "ess": "ess.json",                              # ESS pilot corpus, all seven arms
    "q_step200": "q_v8_step200.json",               # Q pipeline stage v8-step200 (Garden v6 cohorts)
}
NOT_PROVIDED = {
    "Garden-V8-Final-Results.json": "Q pipeline stage v8 (final-step arms on Garden v6 development/validation); "
                                    "not supplied, so the development numbers of the v8 final arms are unverifiable here",
    "Gesamtmasterplan v2.8, Ergebnisbericht v1.5, Handoff-Prompt v2.8": "owner documents, not in the repository and not uploaded",
    "per-item evaluation artifacts": "runs/garden_v8/eval/<cases>/<arm>/<condition>.jsonl and the Q stage case files stay "
                                     "on the AWS host; case-level analysis uses sentinel.eval.v81_cases (export there)",
}
Z = 1.959963984540054
Z_POWER = 0.8416212335729143  # 80 % power
CONDITIONS = ("A_isolated", "B_context")

# The brief's central numbers: (cohort, arm, condition, section, metric, stated value, decimals of the statement)
CLAIMS = [
    ("validation", "ornith_e2_step200", "B_context", "scores", "cross_pair_auc", 0.6960, 4),
    ("validation", "qwen_v8_control", "B_context", "scores", "cross_pair_auc", 0.6813, 4),
    ("validation", "qwen_v8_primary", "B_context", "scores", "cross_pair_auc", 0.7322, 4),
    ("validation", "qwen_v8_primary", "B_context", "generated", "recall", 0.5373, 4),
    ("validation", "qwen_v8_primary", "B_context", "generated", "false_positive_rate", 0.2687, 4),
    ("validation", "qwen_v8_primary", "B_context", "generated", "strict_recall", 0.1194, 4),
    ("validation", "qwen_v8_primary", "B_context", "scores", "recall_at_fpr_0.10", 0.2687, 4),
    ("validation", "qwen_v8_primary", "B_context", "generated", "abstention_recall", 0.8125, 4),
    ("ess", "ornith_e2_step200", "B_context", "scores", "cross_pair_auc", 0.7663, 4),
    ("ess", "qwen_q1_step346", "B_context", "scores", "cross_pair_auc", 0.7840, 4),
    ("ess", "qwen_v8_control", "B_context", "scores", "cross_pair_auc", 0.7426, 4),
    ("ess", "qwen_v8_primary", "B_context", "scores", "cross_pair_auc", 0.7192, 4),
    ("ess", "qwen_q1_step346", "B_context", "scores", "recall_at_fpr_0.10", 0.5250, 4),
    ("ess", "qwen_v8_primary", "B_context", "scores", "recall_at_fpr_0.10", 0.3500, 4),
    ("ess", "qwen_v8_primary", "B_context", "generated", "recall", 0.7000, 4),
    ("ess", "qwen_v8_primary", "B_context", "generated", "false_positive_rate", 0.3500, 4),
]
UNVERIFIABLE_CLAIMS = [
    "E2 on Garden v6 development: accuracy 60.25 %, precision 75.81 %, recall 41.59 %, FPR 15.15 %, strict recall 14.16 %, "
    "cross-pair AUC 0.7280, patch applicability 58.70 % (consistent with docs/STATUS.md: 60.3 / 41.6 / 15.2 / 14.2 %)",
    "v8 primary on Garden v6 development: accuracy 56.49 %, precision 80.77 %, recall 37.17 %, FPR 10.10 %, strict recall "
    "14.16 %, cross-pair AUC 0.7375, patch applicability 34.78 % (needs Garden-V8-Final-Results.json)",
]


def load(name: str, root: Path = RESULTS) -> dict[str, Any]:
    return json.loads((root / FILES[name]).read_text())


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def provenance(root: Path = RESULTS) -> dict[str, Any]:
    out: dict[str, Any] = {name: {"file": f, "sha256": hashlib.sha256((root / f).read_bytes()).hexdigest()}
                           for name, f in FILES.items()}
    q = load("q_step200", root)
    out["q_step200"]["result_sha256_verified"] = canonical_sha256(q["result"]) == q["result_sha256"]
    out["q_step200"]["git"] = q["result"].get("git")
    full = load("validation", root)
    for sub in ("validation_v8_arms", "validation_historical"):
        part = load(sub, root)
        out[sub]["identical_to_full_comparison"] = (
            all(full["arms"].get(a) == v for a, v in part["arms"].items())
            and all(full["comparisons"].get(k) == v for k, v in part["comparisons"].items()))
    return out


def verify_claims(root: Path = RESULTS) -> list[dict[str, Any]]:
    data = {"validation": load("validation", root), "ess": load("ess", root)}
    out = []
    for cohort, arm, condition, section, metric, stated, decimals in CLAIMS:
        actual = data[cohort]["arms"][arm][section][condition][metric]
        out.append({"cohort": cohort, "arm": arm, "condition": condition, "metric": f"{section}.{metric}",
                    "stated": stated, "actual": actual,
                    "verified": abs(actual - stated) <= 0.5 * 10 ** -decimals + 1e-12})
    return out


def _ranks(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=lambda k: -values[k])
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):  # average ranks for ties
        j = i
        while j + 1 < len(ordered) and values[ordered[j + 1]] == values[ordered[i]]:
            j += 1
        for k in ordered[i:j + 1]:
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: dict[str, float], b: dict[str, float]) -> float | None:
    keys = sorted(set(a) & set(b))
    if len(keys) < 3:
        return None
    ra, rb = _ranks({k: a[k] for k in keys}), _ranks({k: b[k] for k in keys})
    ma, mb = statistics.mean(ra.values()), statistics.mean(rb.values())
    cov = sum((ra[k] - ma) * (rb[k] - mb) for k in keys)
    var = math.sqrt(sum((ra[k] - ma) ** 2 for k in keys) * sum((rb[k] - mb) ** 2 for k in keys))
    return cov / var if var else None


def rank_agreement(root: Path = RESULTS) -> dict[str, Any]:
    """Do arm orderings on the frozen v8 validation families replicate on the ESS corpus?"""
    val, ess = load("validation", root), load("ess", root)
    out: dict[str, Any] = {}
    for metric in ("cross_pair_auc", "roc_auc", "pr_auc", "matched_pair_auc", "recall_at_fpr_0.10", "strict_pair_ordering"):
        for condition in CONDITIONS:
            a = {arm: e["scores"][condition][metric] for arm, e in val["arms"].items()}
            b = {arm: e["scores"][condition][metric] for arm, e in ess["arms"].items()}
            out[f"{metric}:{condition}"] = {
                "spearman": spearman(a, b), "arms": len(set(a) & set(b)),
                "order_validation": sorted(a, key=lambda k: -a[k]), "order_ess": sorted(b, key=lambda k: -b[k])}
    return out


def contrast_power(result: dict[str, Any], thresholds=(0.03, 0.05, 0.08)) -> dict[str, Any]:
    """Standard errors implied by the paired family-cluster bootstrap intervals (width / 2z), the minimum
    detectable effect at 80 % power and two-sided 5 %, and the families each threshold would need
    (SE scales with 1 / sqrt(families) for a cluster bootstrap)."""
    out: dict[str, Any] = {}
    for condition in CONDITIONS:
        families = next(iter(result["arms"].values()))["scores"][condition]["families"]
        by_metric: dict[str, list[float]] = {}
        for entries in result["comparisons"].values():
            for e in entries.get(condition, []):
                if e.get("ci95"):
                    by_metric.setdefault(e["metric"], []).append((e["ci95"][1] - e["ci95"][0]) / (2 * Z))
        for metric, ses in by_metric.items():
            se = statistics.median(ses)
            out[f"{metric}:{condition}"] = {
                "families": families, "contrasts": len(ses), "median_se": round(se, 4),
                "se_range": [round(min(ses), 4), round(max(ses), 4)],
                "mde_80": round((Z + Z_POWER) * se, 4),
                "families_needed": {f"{t:g}": math.ceil(families * ((Z + Z_POWER) * se / t) ** 2) for t in thresholds}}
    return out


def multiplicity(result: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for name, by_condition in result["comparisons"].items():
        for condition, entries in by_condition.items():
            for e in entries:
                lo, hi = e["ci95"]
                se = (hi - lo) / (2 * Z)
                rows.append({"contrast": name, "condition": condition, "metric": e["metric"], "estimate": e["estimate"],
                             "ci95": e["ci95"], "excludes_zero": lo > 0 or hi < 0,
                             "approx_z": e["estimate"] / se if se else None})
    m = len(rows)
    # Holm on the normal approximation of the percentile intervals (indicative only)
    ordered = sorted((r for r in rows if r["approx_z"] is not None), key=lambda r: -abs(r["approx_z"]))
    holm = []
    for k, r in enumerate(ordered):
        p = math.erfc(abs(r["approx_z"]) / math.sqrt(2))
        if p > 0.05 / (m - k):
            break
        holm.append({key: r[key] for key in ("contrast", "condition", "metric", "estimate")} | {"approx_p": p})
    return {"intervals": m, "excluding_zero": sum(r["excludes_zero"] for r in rows), "expected_by_chance": 0.05 * m,
            "excluding_zero_list": [r for r in rows if r["excludes_zero"]], "holm_survivors": holm}


def step_effects(root: Path = RESULTS) -> dict[str, Any]:
    """Final step minus Step 200 per v8 arm (no interval: this contrast was not pre-registered)."""
    out = {}
    for cohort in ("validation", "ess"):
        res = load(cohort, root)
        for arm in ("qwen_v8_primary", "qwen_v8_control"):
            for condition in CONDITIONS:
                final, early = res["arms"][arm]["scores"][condition], res["arms"][f"{arm}_step200"]["scores"][condition]
                out[f"{cohort}:{arm}:{condition}"] = {m: round(final[m] - early[m], 4) for m in
                                                       ("cross_pair_auc", "matched_pair_auc", "recall_at_fpr_0.10", "pr_auc")}
        for condition in CONDITIONS:
            a = res["arms"]
            out[f"{cohort}:primary_minus_control_same_step:{condition}"] = {
                "step200": round(a["qwen_v8_primary_step200"]["scores"][condition]["cross_pair_auc"]
                                 - a["qwen_v8_control_step200"]["scores"][condition]["cross_pair_auc"], 4),
                "final": round(a["qwen_v8_primary"]["scores"][condition]["cross_pair_auc"]
                               - a["qwen_v8_control"]["scores"][condition]["cross_pair_auc"], 4)}
    return out


def grounding_volume(root: Path = RESULTS) -> dict[str, Any]:
    """Unsupported-identifier rates are only meaningful together with how many identifiers were emitted."""
    out = {}
    for cohort in ("validation", "ess"):
        for arm, e in load(cohort, root)["arms"].items():
            for condition in CONDITIONS:
                g = e["generated"][condition]
                out[f"{cohort}:{arm}:{condition}"] = {
                    "identifiers_checked": g["evidence_identifiers_checked"],
                    "identifiers_per_item": round(g["evidence_identifiers_checked"] / g["items"], 3),
                    "unsupported_claim_rate": g["unsupported_claim_rate"]}
    return out


def decoding_consistency(root: Path = RESULTS) -> dict[str, Any]:
    """Generated decisions against the teacher-forced argmax of the same arm and items."""
    out = {}
    for cohort in ("validation", "ess"):
        for arm, e in load(cohort, root)["arms"].items():
            for condition in CONDITIONS:
                g, s = e["generated"][condition], e["scores"][condition]["argmax"]
                out[f"{cohort}:{arm}:{condition}"] = {m: round(g[m] - s[m], 4) for m in
                                                       ("recall", "false_positive_rate", "abstention_recall", "accuracy")}
    return out


def score_definitions() -> dict[str, Any]:
    """Read from sentinel.ess.ess1 so the record cannot drift from the code that produced the results."""
    from sentinel.ess import ess1

    src = inspect.getsource(ess1.score_metrics)
    return {
        "cross_pair_auc": {"score": "logprob(finding) - logprob(no_finding)", "pairs": "vulnerable x corrected of different families",
                           "uses_two_way_score": "finding_score(v[\"logprob\"])" in src},
        "matched_pair_auc": {"score": "logprob(finding) - logprob(no_finding)", "pairs": "vulnerable vs corrected of the same family"},
        "recall_at_fpr": {"score": "logprob(finding) - max(logprob(no_finding), logprob(abstain))",
                          "uses_three_way_margin": "recall_at_fpr([margin(r[\"logprob\"])" in src,
                          "consequence": "the two pre-registered primary metrics rank items by different scores: recall at a "
                                         "fixed FPR also moves with the abstain logit, which v8 training raised"},
        "bootstrap_duplicate_families": {
            "issue": "resampled copies of one family are renamed f#k, so a family drawn twice contributes vulnerable/corrected "
                     "pairs of the same family to the cross-pair statistic",
            "expected_share_of_cross_pairs": "about 1/families (1.5 % at 67 families, 2.5 % at 40)",
            "impact": "second order on paired differences; fixed only in the v8.1 evaluator (historical results unchanged)"},
        "generated_metrics": "parsed decoded replies at each arm's own decoding; not thresholded, not calibrated",
    }


def audit(root: Path = RESULTS) -> dict[str, Any]:
    val, ess = load("validation", root), load("ess", root)
    claims = verify_claims(root)
    return {"version": VERSION, "provenance": provenance(root), "not_provided": NOT_PROVIDED,
            "claims": {"verified": sum(c["verified"] for c in claims), "total": len(claims), "rows": claims,
                       "unverifiable": UNVERIFIABLE_CLAIMS},
            "rank_agreement": rank_agreement(root),
            "power": {"validation": contrast_power(val), "ess": contrast_power(ess),
                      "q_step200": q_power(load("q_step200", root))},
            "multiplicity": {"validation": multiplicity(val), "ess": multiplicity(ess)},
            "step_effects": step_effects(root), "grounding_volume": grounding_volume(root),
            "decoding_consistency": decoding_consistency(root), "score_definitions": score_definitions()}


def q_power(q: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for split, metrics in q["result"]["garden_v8"]["qwen_v8_primary_step200_minus_qwen_v8_control_step200"]["scores"].items():
        for metric, e in metrics.items():
            se = (e["ci95"][1] - e["ci95"][0]) / (2 * Z)
            out[f"{metric}:{split}"] = {"delta": e["delta"], "ci95": e["ci95"], "se": round(se, 4),
                                        "mde_80": round((Z + Z_POWER) * se, 4)}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.eval.v81_audit")
    parser.add_argument("--write", action="store_true", help=f"write {OUT.relative_to(PROJECT_ROOT)}")
    parser.add_argument("--final-results", type=Path, help="the owner's Garden-V8-Final-Results.json (Q stage v8)")
    args = parser.parse_args(argv)
    if args.final_results:
        print(json.dumps(verify_final_results(args.final_results), indent=1, sort_keys=True))
        return 0
    result = audit()
    text = json.dumps(result, indent=1, sort_keys=True) + "\n"
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text)
    print(text)
    return 0 if result["claims"]["verified"] == result["claims"]["total"] else 1



# ---------------------------------------------------------------------------------------------
# Garden-V8-Final-Results.json (Q stage v8, final-step arms): provenance, checksum and the development claims
# ---------------------------------------------------------------------------------------------
FINAL_CLAIMS = {  # the brief's development numbers (Garden v6 development, Q pipeline)
    "ornith_e2_step200": {"decision_accuracy": 0.6025, "precision": 0.7581, "recall": 0.4159, "false_positive_rate": 0.1515,
                          "strict_recall": 0.1416, "cross_pair_auc": 0.7280, "applies_rate": 0.5870},
    "qwen_v8_primary": {"decision_accuracy": 0.5649, "precision": 0.8077, "recall": 0.3717, "false_positive_rate": 0.1010,
                        "strict_recall": 0.1416, "cross_pair_auc": 0.7375, "applies_rate": 0.3478},
}


def _candidates(arm: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Every place a metric of the development cohort can live in a Q stage arm report (named by source)."""
    dev = (arm.get("scores") or {}).get("development") or {}
    gen = arm.get("generated_development") or {}
    out = {"scores.development (calibrated)": {**dev, "decision_accuracy": dev.get("accuracy")},
           "generated_development (parsed replies)": gen, "patch": arm.get("patch") or {}}
    return {k: {m: v for m, v in d.items() if isinstance(v, (int, float))} for k, d in out.items()}


def verify_final_results(path: Path) -> dict[str, Any]:
    """Provenance of an owner-supplied Q stage result: canonical result checksum, stage, commit; then the
    development claims, each matched against every metric source (to 4 decimals) and reported with its source."""
    raw = path.read_bytes()
    doc = json.loads(raw)
    result = doc.get("result") or {}
    out: dict[str, Any] = {"file_sha256": hashlib.sha256(raw).hexdigest(),
                           "result_sha256_verified": canonical_sha256(result) == doc.get("result_sha256"),
                           "stage": result.get("stage"), "status": result.get("status"), "git": result.get("git"),
                           "binding_sha256": doc.get("binding_sha256"), "claims": []}
    for arm, claims in FINAL_CLAIMS.items():
        report = (result.get("arms") or {}).get(arm)
        for metric, stated in claims.items():
            found = []
            if report is not None:
                for source, values in _candidates(report).items():
                    if metric in values and abs(values[metric] - stated) <= 5e-5 + 1e-12:
                        found.append(source)
            out["claims"].append({"arm": arm, "metric": metric, "stated": stated, "verified": bool(found),
                                  "sources": found, "arm_present": report is not None})
    out["verified"] = sum(c["verified"] for c in out["claims"])
    out["total"] = len(out["claims"])
    return out


if __name__ == "__main__":
    raise SystemExit(main())
