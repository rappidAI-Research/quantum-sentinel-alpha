"""Offline cross-check of the owner's code-free historical aggregate bundle."""
import hashlib
import json
import math
from pathlib import Path

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.io import PROJECT_ROOT
from sentinel.eval.v81_cases import CONDITIONS

RESULTS = PROJECT_ROOT / "data/garden/v8/results"


def require(ok, label):
    if not ok:
        raise ValueError(f"inconsistent diagnostics: {label}")


def check_contrast(rows, left, right, metrics):
    require(len(rows) == len(metrics) and {r["metric"] for r in rows} == metrics, "metrics")
    for row in rows:
        key = row["metric"]
        lo, hi = row["ci95"]
        require(-1 <= lo <= hi <= 1 and math.isclose(row["estimate"], left[key] - right[key],
                                                     abs_tol=1e-12), key)
    return len(rows)


def audit(path: Path):
    raw = path.read_bytes()
    doc = json.loads(raw)
    ess, cases = doc["ess_cd"], doc["case_analysis"]
    old = json.loads((RESULTS / "ess.json").read_bytes())
    arms = ess["arms"]
    require(ess["cases"] == "ess_cd" and set(arms) == set(old["arms"]) == set(ess["context_utility"])
            == set(cases["arms"]) and len(arms) == 7, "arm coverage")
    summary, checks = {}, 0
    metrics = {"cross_pair_auc", "recall_at_fpr_0.10", "matched_pair_auc"}
    for name, arm in arms.items():
        scores = arm["scores"]
        for field in ("scores", "generated"):
            require(set(arm[field]) == set(CONDITIONS), name)
            for condition in CONDITIONS[:2]:
                require(arm[field][condition] == old["arms"][name][field][condition], "A/B drift")
        for condition, s in scores.items():
            require([s[k] for k in ("families", "positives", "negatives", "abstain_items")] == [40, 40, 40, 18]
                    and s["argmax"]["items"] == arm["generated"][condition]["items"] == 98, "denominators")
            require(math.isclose(1600 * s["roc_auc"], 1560 * s["cross_pair_auc"] + 40 * s["matched_pair_auc"]),
                    "AUC decomposition")
        utility = ess["context_utility"][name]
        require(set(utility) == {f"{CONDITIONS[i]} - {CONDITIONS[j]}" for i, j in ((1, 0), (2, 1), (3, 1))},
                "context coverage")
        for contrast, rows in utility.items():
            left, right = contrast.split(" - ")
            checks += check_contrast(rows, scores[left], scores[right], metrics)
        summary[name] = {"auc_abcd": [scores[c]["cross_pair_auc"] for c in CONDITIONS],
                         "historical_recall_b": scores["B_context"]["recall_at_fpr_0.10"],
                         "old_matrix_rows": cases["arms"][name]["items"]}
    require(set(ess["comparisons"]) == set(old["comparisons"]), "arm contrasts")
    for contrast, conditions in ess["comparisons"].items():
        left, right = contrast.split(" - ")
        require(set(conditions) == set(CONDITIONS), "comparison conditions")
        for c, rows in conditions.items():
            checks += check_contrast(rows, arms[left]["scores"][c], arms[right]["scores"][c],
                                     metrics | {"strict_pair_ordering"})
    counts = doc["patch_counts"]
    require(len(counts) == 7 and set(counts) == set(doc["recovered_patch_taxonomy"]), "patch coverage")
    for stage, filename in (("v8", "q_v8"), ("v8-step200", "q_v8_step200")):
        saved = json.loads((RESULTS / f"{filename}.json").read_bytes())
        require(canonical_sha256(saved["result"]) == saved["result_sha256"], "stage checksum")
        for name, entry in saved["result"]["arms"].items():
            key = f"{stage}:{name}"
            bins = doc["recovered_patch_taxonomy"][key]
            ref = entry["patch"]
            require(set(bins) <= {"not_well_formed", "does_not_apply", "syntax_error", "misses_changed_span",
                                  "exact_or_normalized_match", "applies_differs_from_reference"}
                    and all(type(n) is int and n >= 0 for n in bins.values())
                    and sum(bins.values()) == counts[key] == ref["cases"] == 92, key)
            valid = 92 - bins.get("not_well_formed", 0)
            applied = valid - bins.get("does_not_apply", 0)
            syntax = applied - bins.get("syntax_error", 0)
            for field, n in zip(("well_formed_rate", "applies_rate", "syntax_ok_rate"), (valid, applied, syntax)):
                require(ref[field] == n / 92, key + field)
            summary[name].update(applies=applied, syntax=syntax)
    require(all("applies" in s for s in summary.values()), "missing patch results")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "contrasts_checked": checks, "arms": summary,
            "patch_counts_total": sum(counts.values()), "scope": "aggregate consistency only"}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    print(json.dumps(audit(parser.parse_args().bundle), indent=2))
