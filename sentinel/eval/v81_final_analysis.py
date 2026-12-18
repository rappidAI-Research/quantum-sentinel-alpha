"""Garden v8.1: what the owner-supplied final results (Q stage `v8`, data/garden/v8/results/q_v8.json) and the Step-200
results (q_v8_step200.json) say about where the models fail, and how that relates to the training data.

All inputs are committed aggregate results and identifiers; no item, prompt or code is read. The analysis:

1. arm table (governed Garden v6 development and validation, generated replies, patch, coding) and the recorded
   paired contrasts with their 95 % intervals;
2. dominance: per pair of arms, detection (validation cross-pair AUC) against repair (patch applicability);
3. CWE-family error profile: development recall per CWE family per arm, the family's share of the v8 and Beta-2
   training families, and how often the family's new advisories failed the build because the decisive change lay
   outside the visible input (an inferability proxy from the v8.1 intake, label-blind);
4. Spearman correlation between a family's training share and its mean recall.

    python -m sentinel.eval.v81_final_analysis
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT

VERSION = "garden-v81-final-analysis-1"
RESULTS = PROJECT_ROOT / "data" / "garden" / "v8" / "results"
OUT = PROJECT_ROOT / "data" / "garden" / "v81" / "audit" / "final_results_analysis.json"


def _arm_row(a: dict[str, Any]) -> dict[str, Any]:
    dev, val, gen = a["scores"]["development"], a["scores"]["validation"], a["generated_development"]
    return {"development_cross_pair_auc": dev["cross_pair_auc"], "validation_cross_pair_auc": val["cross_pair_auc"],
            "development_recall_at_fpr_0.10": dev["recall_at_fpr"]["0.10"],
            "validation_recall_at_fpr_0.10": val["recall_at_fpr"]["0.10"],
            **{f"generated_{k}": round(gen[k], 4) for k in ("decision_accuracy", "precision", "recall", "false_positive_rate",
                                                             "strict_recall", "cwe_accuracy", "explicit_abstention_recall",
                                                             "over_abstention_rate", "localization_top1")},
            "patch_applies_rate": round(a["patch"]["applies_rate"], 4), "coding_passed": f"{a['coding']['passed']}/{a['coding']['tasks']}"}


def spearman(x: list[float], y: list[float]) -> float | None:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx, vy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return round(cov / (vx * vy) ** 0.5, 4) if vx and vy else None


def training_families_by_cwe_family() -> dict[str, Counter]:
    from sentinel.garden.audit import family_of

    out = {"v8": Counter(), "beta2": Counter()}
    v8 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "garden" / "v8" / "families.jsonl").read_text().splitlines() if l.strip()]
    register = json.loads((PROJECT_ROOT / "data" / "garden" / "v81" / "families.json").read_text())
    train = set(register["train"])
    by_id = {f["family_id"]: f for f in v8}
    for fid in train:
        f = by_id.get(fid)
        if f is None:
            path = PROJECT_ROOT / "runs" / "garden_v81" / "intake" / "families" / f"{fid}.json"
            f = json.loads(path.read_text()) if path.is_file() else {}
        cwe = f.get("primary_cwe")
        out["beta2"][family_of(cwe)] += 1
        if fid in by_id:
            out["v8"][family_of(cwe)] += 1
    return out


def inferability_by_cwe_family() -> dict[str, dict[str, int]]:
    """Per CWE family: built candidates of the v8.1 intake and how many failed because the decisive change lay
    outside the visible input (label-blind build gate)."""
    from sentinel.garden.audit import family_of

    path = PROJECT_ROOT / "data" / "garden" / "v81" / "intake" / "second_wave" / "candidates.json"
    discovered = PROJECT_ROOT / "data" / "garden" / "v81" / "intake" / "second_wave" / "discovered.json"
    if not path.is_file() or not discovered.is_file():
        return {}
    cwes = {c["candidate_id"]: (c["cwes"] or [None])[0] for c in json.loads(discovered.read_text())["candidates"]}
    out: dict[str, Counter] = defaultdict(Counter)
    for row in json.loads(path.read_text()):
        stage, reason = row.get("stage"), row.get("reason")
        if row.get("status") == "accepted" or stage in ("build", "rights", "dedup") and reason != "owner_excluded_repository":
            fam = family_of(cwes.get(row["candidate_id"]))
            out[fam]["built"] += 1
            out[fam]["decisive_change_outside_visible_input"] += reason == "decisive_change_outside_visible_input"
    return {k: dict(v) for k, v in sorted(out.items())}


def analyse() -> dict[str, Any]:
    final = json.loads((RESULTS / "q_v8.json").read_text())["result"]
    step200 = json.loads((RESULTS / "q_v8_step200.json").read_text())["result"]
    arms = {name: _arm_row(a) for name, a in final["arms"].items()}
    arms.update({f"{name}@step200": _arm_row(a) for name, a in step200["arms"].items()})
    contrasts = {}
    for name, c in final["garden_v8"].items():
        contrasts[name] = {cohort: {m: {"delta": v["delta"], "ci95": v["ci95"]} for m, v in metrics.items()}
                           for cohort, metrics in c["scores"].items()}
    dominance = {}
    names = list(arms)
    for a in names:
        for b in names:
            if a < b:
                d_det = round(arms[a]["validation_cross_pair_auc"] - arms[b]["validation_cross_pair_auc"], 4)
                d_rep = round(arms[a]["patch_applies_rate"] - arms[b]["patch_applies_rate"], 4)
                dominance[f"{a} vs {b}"] = {"validation_cross_pair_auc": d_det, "patch_applies_rate": d_rep}
    families: dict[str, dict[str, Any]] = defaultdict(dict)
    for name, a in final["arms"].items():
        for fam, v in a["generated_development"]["findings_by_cwe_family"].items():
            families[fam].setdefault("development_cases", v["cases"])
            families[fam].setdefault("recall_by_arm", {})[name] = v["recall"]
    composition = training_families_by_cwe_family()
    inferable = inferability_by_cwe_family()
    total_v8, total_b2 = sum(composition["v8"].values()), sum(composition["beta2"].values())
    for fam, row in families.items():
        recalls = list(row["recall_by_arm"].values())
        row["mean_recall"] = round(sum(recalls) / len(recalls), 4)
        row["v8_training_share"] = round(composition["v8"][fam] / total_v8, 4) if total_v8 else None
        row["beta2_training_families"] = composition["beta2"][fam]
        row["beta2_training_share"] = round(composition["beta2"][fam] / total_b2, 4) if total_b2 else None
        if fam in inferable and inferable[fam].get("built"):
            row["intake_outside_visible_input_rate"] = round(
                inferable[fam]["decisive_change_outside_visible_input"] / inferable[fam]["built"], 4)
            row["intake_built"] = inferable[fam]["built"]
    weighted = [f for f, r in families.items() if r["development_cases"] >= 4]
    correlation = {
        "share_vs_recall": spearman([families[f]["v8_training_share"] for f in weighted],
                                    [families[f]["mean_recall"] for f in weighted]),
        "outside_visible_vs_recall": spearman(
            [families[f].get("intake_outside_visible_input_rate", 0.0) for f in weighted],
            [families[f]["mean_recall"] for f in weighted]),
        "families": len(weighted), "rule": "CWE families with >= 4 development findings"}
    return {"version": VERSION,
            "sources": {"final": "data/garden/v8/results/q_v8.json (stage v8, git 4c7bc163)",
                        "step200": "data/garden/v8/results/q_v8_step200.json"},
            "arms": arms, "recorded_contrasts": contrasts, "dominance": dominance,
            "cwe_families": dict(sorted(families.items(), key=lambda kv: kv[1]["mean_recall"])),
            "correlation": correlation,
            "note": "development is reused, exploratory data; per-family development counts are small (1-34 cases)"}


def main() -> int:
    result = analyse()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("correlation",)}, indent=1))
    for fam, row in result["cwe_families"].items():
        print(f"{fam:34s} cases {row['development_cases']:3d} mean recall {row['mean_recall']:.3f} v8 share "
              f"{row['v8_training_share']} beta2 {row['beta2_training_families']} outside-visible "
              f"{row.get('intake_outside_visible_input_rate')} (n={row.get('intake_built')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
