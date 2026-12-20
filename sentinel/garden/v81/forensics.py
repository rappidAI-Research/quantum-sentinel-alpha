"""Garden v8.1 Phase A3: dataset forensics of the actual Garden v8 training export and the evaluation cohorts.

CPU only and read only. It needs the materialized v8 export (runs/garden_v8/export, verified against the
committed manifest), the frozen v8 evaluation items (runs/garden_v8/eval) and the ESS pilot inputs
(runs/ess/pilot_v1/inputs). Output: data/garden/v81/audit/forensics.json (aggregates only, no code).

    python -m sentinel.garden.v81.forensics --write
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.v81 import surface

VERSION = "garden-v81-forensics-v1"
OUT = PROJECT_ROOT / "data" / "garden" / "v81" / "audit" / "forensics.json"
HIERARCHY = PROJECT_ROOT / "data" / "garden" / "v81" / "cwe_hierarchy.json"
CONDITIONS = ("A_isolated", "B_context")


# ---------------------------------------------------------------------------------------------
# Cohorts (items carry the model-visible fields plus their label; nothing else)
# ---------------------------------------------------------------------------------------------
def train_cohort(export: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    from sentinel.eval.garden_v8_eval import parse_user

    items, inputs = [], {}
    for r in export["splits"]["train"]:
        if r["task"] != "detection":
            continue
        case = parse_user(r["messages"][1]["content"])
        target = json.loads(r["messages"][-1]["content"])
        iid = r["record_id"]
        items.append({"item_id": iid, "family_id": r["family_id"], "decision": r["decision"], "condition": iid.split(":")[2],
                      "tier": r["tier"], "language": r["language"], "source": r["source"], "variant": r["variant"],
                      "cwe": target.get("cwe"), "start_line": target.get("start_line"), "end_line": target.get("end_line"),
                      "evidence": target.get("evidence", "")})
        inputs[iid] = case
    return items, inputs


def v8_validation_cohort() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    from sentinel.eval import garden_v8_eval as ev

    labels = ev.load_labels()
    items, inputs = [], {}
    for condition in CONDITIONS:
        for i in ev.load_inputs(condition):
            lab = labels[i["item_id"]]
            items.append({"item_id": i["item_id"], "family_id": lab["family_id"], "decision": lab["decision"],
                          "condition": condition, "tier": lab["tier"], "language": lab["language"], "cwe": lab["cwe"],
                          "localization": lab["localization"]})
            inputs[i["item_id"]] = i
    return items, inputs


def ess_cohort(conditions=CONDITIONS) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    from sentinel.ess import ess1

    labels = ess1.load_labels()
    items, inputs = [], {}
    for condition in conditions:
        for i in ess1.load_inputs(condition):
            lab = labels[i["item_id"]]
            items.append({"item_id": i["item_id"], "family_id": lab["family_id"], "decision": lab["decision"],
                          "condition": condition, "language": lab["language"], "cwe": lab["cwe"],
                          "localization": lab["localization"]})
            inputs[i["item_id"]] = i
    return items, inputs


# ---------------------------------------------------------------------------------------------
# Composition, CWE abstraction, targets
# ---------------------------------------------------------------------------------------------
def hierarchy() -> dict[str, dict[str, Any]]:
    return json.loads(HIERARCHY.read_text())["entries"]


def cwe_profile(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Primary CWE per family (from its finding items) by MITRE abstraction level (CWE 5.0, view 1000)."""
    h = hierarchy()
    fam = {}
    for i in items:
        if i["decision"] == "finding" and i.get("cwe"):
            fam.setdefault(i["family_id"], i["cwe"])
    levels = Counter((h.get(c) or {}).get("abstraction", "unknown") for c in fam.values())
    top = Counter(fam.values()).most_common(15)
    return {"families_with_cwe": len(fam), "by_abstraction": dict(levels),
            "class_or_pillar_share": round((levels["Class"] + levels["Pillar"]) / len(fam), 4) if fam else None,
            "distinct": len(set(fam.values())), "top": top,
            "with_known_children_in_cohort": sum(any(c in (h.get(o) or {}).get("parents_1000", []) for o in fam.values())
                                                 for c in set(fam.values()))}


def tvd(a: Counter, b: Counter) -> float:
    ta, tb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a[k] / ta - b[k] / tb) for k in set(a) | set(b)) if ta and tb else 1.0


def class_of(cwe: str | None, h: dict[str, dict[str, Any]], depth: int = 6) -> str:
    """Walk ChildOf (view 1000) up to the first Class or Pillar: a coarse mechanism family."""
    seen = cwe
    for _ in range(depth):
        entry = h.get(seen or "")
        if not entry:
            return "unknown"
        if entry["abstraction"] in ("Class", "Pillar") or not entry["parents_1000"]:
            return seen
        seen = entry["parents_1000"][0]
    return seen or "unknown"


_IDENT = re.compile(r"`[^`]*`")
_NUM = re.compile(r"\b\d+(?:\s*[-–]\s*\d+)?\b")


def evidence_templates(items: list[dict[str, Any]], names: dict[str, str]) -> dict[str, Any]:
    """Distinct evidence sentences after replacing quoted identifiers, numbers and CWE names by placeholders."""
    out = {}
    for decision in ("finding", "no_finding", "abstain"):
        texts = [i["evidence"] for i in items if i["decision"] == decision and i["condition"] == "B_context"]
        normed = []
        for t in texts:
            t = _IDENT.sub("<ID>", t)
            for n in sorted(names.values(), key=len, reverse=True):
                if n and n in t:
                    t = t.replace(n, "<CWE>")
            t = re.sub(r"CWE-\d+", "<CWE>", _NUM.sub("<N>", t))
            t = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\(\)", "<CALL>", t)
            normed.append(t)
        c = Counter(normed)
        out[decision] = {"items": len(texts), "distinct_templates": len(c),
                         "top5_share": round(sum(n for _, n in c.most_common(5)) / len(texts), 4) if texts else None,
                         "top1": c.most_common(1)[0][0][:160] if c else None}
    return out


def target_consistency(export: dict[str, Any]) -> dict[str, Any]:
    """Detection target against the semantic target of the same item: decision, CWE, line range."""
    det, sem = {}, {}
    for r in export["splits"]["train"]:
        reply = json.loads(r["messages"][-1]["content"])
        if r["task"] == "detection":
            det[r["record_id"]] = reply
        else:
            sem[r["record_id"].removesuffix(":semantic")] = reply
    rows = Counter()
    for rid, d in det.items():
        s = sem.get(rid)
        if s is None:
            rows["semantic_missing"] += 1
            continue
        rows["decision_equal"] += d["decision"] == s["decision"]
        if d["decision"] == "finding":
            rows["findings"] += 1
            rows["cwe_equal"] += d.get("cwe") == s.get("cwe")
            spans = [(int(loc[0]), int(loc[-1])) for loc in s.get("locations") or [] if isinstance(loc, list) and loc]
            rows["semantic_locations_overlap_target"] += any(a <= d["end_line"] and d["start_line"] <= b for a, b in spans)
    return {"pairs": len(det), **rows}


def localization(items: list[dict[str, Any]], inputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    widths, shares = [], []
    for i in items:
        if i["decision"] != "finding" or i["condition"] != "A_isolated":
            continue
        spans = i.get("localization") or ([[i["start_line"], i["end_line"]]] if i.get("start_line") else [])
        if not spans:
            continue
        lines = inputs[i["item_id"]]["code"].count("\n") + 1
        w = sum(b - a + 1 for a, b in spans)
        widths.append(w)
        shares.append(min(1.0, w / lines))
    if not widths:
        return {}
    return {"targets": len(widths), "median_width_lines": statistics.median(widths),
            "single_line_share": round(sum(w == 1 for w in widths) / len(widths), 4),
            "covers_half_or_more_share": round(sum(s >= 0.5 for s in shares) / len(shares), 4),
            "median_share_of_function": round(statistics.median(shares), 4)}


def composition(export: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, rows in export["splits"].items():
        det = [r for r in rows if r["task"] == "detection"]
        fam_tier = {r["family_id"]: r["tier"] for r in det}
        fam_source = {r["family_id"]: r["source"] for r in det}
        out[split] = {"records": Counter(r["task"] for r in rows), "detection_by_decision": Counter(r["decision"] for r in det),
                      "families": len(fam_tier), "families_by_tier": Counter(fam_tier.values()),
                      "families_by_source": Counter(fam_source.values()),
                      "detection_by_condition": Counter(r["record_id"].split(":")[2] for r in det),
                      "weight_by_tier": {t: sum(r["weight"] for r in rows if r["tier"] == t) for t in "ABC"},
                      "records_per_family": dict(Counter(Counter(r["family_id"] for r in det).values()))}
    return out


# ---------------------------------------------------------------------------------------------
# Baselines and leakage
# ---------------------------------------------------------------------------------------------
def baselines(cohorts: dict[str, tuple[list, dict]]) -> dict[str, Any]:
    feats = {name: {k: surface.features(v["code"], v.get("context")) for k, v in inputs.items()}
             for name, (_, inputs) in cohorts.items()}
    out: dict[str, Any] = {}
    for name, (items, inputs) in cohorts.items():
        for condition in CONDITIONS:
            sub = [i for i in items if i["condition"] == condition]
            ids = {i["item_id"] for i in sub}
            f = {k: v for k, v in feats[name].items() if k in ids}
            out[f"{name}:{condition}"] = {"scorers": surface.scorer_table(sub, f),
                                         "grouped_cv": surface.grouped_cv(sub, inputs, f)}
    train_items, train_inputs = cohorts["train"]
    for condition in CONDITIONS:
        tr = [i for i in train_items if i["condition"] == condition]
        tr_ids = {i["item_id"] for i in tr}
        targets = {}
        for name in cohorts:
            if name == "train":
                continue
            items, inputs = cohorts[name]
            sub = [i for i in items if i["condition"] == condition]
            ids = {i["item_id"] for i in sub}
            targets[name] = (sub, {k: v for k, v in inputs.items() if k in ids}, {k: v for k, v in feats[name].items() if k in ids})
        out[f"transfer_from_train:{condition}"] = surface.transfer(
            tr, {k: v for k, v in train_inputs.items() if k in tr_ids}, {k: v for k, v in feats["train"].items() if k in tr_ids},
            targets)
    return out


def _shingles(code: str, k: int = 5) -> set[int]:
    toks = surface.TOKEN.findall(code)
    from sentinel.garden.code import shingles
    return shingles(toks, k)  # process-independent hash (never Python's randomized hash())


def near_duplicates(cohorts: dict[str, tuple[list, dict]], threshold: float = 0.7) -> dict[str, Any]:
    """Token 5-shingle Jaccard of every evaluation function against every training function (unique code)."""
    train_codes = {v["code"] for v in cohorts["train"][1].values()}
    train_sh = [(_shingles(c), c) for c in train_codes]
    out = {}
    for name, (_, inputs) in cohorts.items():
        if name == "train":
            continue
        codes = {v["code"] for v in inputs.values()}
        worst, hits = [], 0
        for c in codes:
            s = _shingles(c)
            best = 0.0
            for t, _ in train_sh:
                inter = len(s & t)
                if inter:
                    best = max(best, inter / len(s | t))
            worst.append(best)
            hits += best >= threshold
        out[name] = {"unique_functions": len(codes), f"jaccard_ge_{threshold}": hits,
                     "max_jaccard": round(max(worst), 4) if worst else None,
                     "p95_jaccard": round(sorted(worst)[int(0.95 * (len(worst) - 1))], 4) if worst else None}
    return out


def distribution_shift(cohorts: dict[str, tuple[list, dict]]) -> dict[str, Any]:
    h = hierarchy()
    def fam_counter(items, key):
        fam = {}
        for i in items:
            if i["decision"] == "finding":
                fam.setdefault(i["family_id"], key(i))
        return Counter(fam.values())
    keys = {"language": lambda i: i["language"].lower(), "cwe_class": lambda i: class_of(i.get("cwe"), h)}
    out = {}
    base = cohorts["train"][0]
    for name, (items, _) in cohorts.items():
        if name == "train":
            continue
        out[name] = {k: round(tvd(fam_counter(base, f), fam_counter(items, f)), 4) for k, f in keys.items()}
    return out


def exposure(plan: dict[str, Any]) -> dict[str, Any]:
    """Example exposure and supervised-token accounting per arm (from the committed training plan)."""
    out = {}
    for arm in ("primary", "control"):
        p = plan[arm]
        slots = p["optimizer_steps"] * 16
        out[arm] = {"example_slots": slots, "train_examples": p["train_examples"],
                    "passes_over_examples": round(slots / p["train_examples"], 3),
                    "supervised_tokens": p["supervised_tokens"], "supervised_tokens_by_task": p["supervised_tokens_by"]["task"],
                    "supervised_tokens_by_decision": p["supervised_tokens_by"]["decision"],
                    "mean_supervised_tokens_per_example": round(p["supervised_tokens"] / p["train_examples"], 1),
                    "pairs_in_train": p["pairs_in_train"]}
    prim = out["primary"]["supervised_tokens_by_task"]
    out["primary"]["semantic_share_of_supervised_tokens"] = round(prim["semantic"] / sum(prim.values()), 4)
    return out


def run() -> dict[str, Any]:
    from sentinel.garden.v8.factory import mitre_cwe_names
    from sentinel.train import garden_v8

    export = garden_v8.load_export(PROJECT_ROOT / "runs" / "garden_v8" / "export")
    cohorts = {"train": train_cohort(export), "v8_validation": v8_validation_cohort(), "ess": ess_cohort()}
    plan = json.loads((PROJECT_ROOT / "data" / "garden" / "v8" / "training_plan.json").read_text())
    return {
        "version": VERSION, "export_manifest_sha256": export["manifest_sha256"],
        "composition": composition(export),
        "cwe": {name: cwe_profile(items) for name, (items, _) in cohorts.items()},
        "distribution_shift_tvd_vs_train": distribution_shift(cohorts),
        "evidence_templates_train": evidence_templates(cohorts["train"][0], mitre_cwe_names()),
        "target_consistency_train": target_consistency(export),
        "localization": {name: localization(items, inputs) for name, (items, inputs) in cohorts.items()},
        "exposure": exposure(plan),
        "baselines": baselines(cohorts),
        "near_duplicates": near_duplicates(cohorts),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.forensics")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    result = run()
    text = json.dumps(result, indent=1, sort_keys=True, default=lambda o: dict(o) if isinstance(o, Counter) else str(o)) + "\n"
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
