"""Data & Supervision Optimization v1: CPU diagnostics on the data and on saved decision scores.

    python -m sentinel.eval.dso1_audit data --workdir artifacts/garden/seed_v6 --output data.json
    python -m sentinel.eval.dso1_audit scores --workdir artifacts/garden/seed_v6 \
        --run E2=<scores.json> --run F1=<scores.json> ... --output scores.json

`data` measures what the supervision teaches and what separates a vulnerable function from its own fix:
- evidence: how many finding explanations are advisory titles, name the package, or name code at all;
- pairs: how many lines the fix changes, whether it only adds lines, whether the fixed half is longer
  (a length shortcut), whether the fix calls a project helper the excerpt withholds;
- context: findings whose context withholds code (the abstain cue), CWE coverage of development findings
  in train, publication dates relative to the foundation's release.

`scores` reads teacher-forced decision-score files (`decision_scores score`, rows without code) and asks
what the aggregate metrics hide:
- ROC operating points: the recall each model's ranking allows at fixed false-positive rates. These are
  development-set diagnostics, never a calibration (calibration stays on the training validation split);
- pairs: does a model rank a vulnerable function above its own fix, and does it still when the fixed half
  is not longer (the length shortcut cannot explain those); how much of the score is shared by both halves
  of a pair (a property of the function, not of the vulnerability);
- cases: findings no model detects, per-run recall and FPR by data property, pair transitions between runs.

Reads train.jsonl, validation.jsonl and development/records.jsonl only, never a final test or holdout, and
writes no code into its output (record ids, labels, numbers).
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from sentinel.eval.decision_scores import finding_score, roc_auc, rows_from_document

SETS = {"train": "train.jsonl", "validation": "validation.jsonl", "development": "development/records.jsonl"}
FOUNDATION_RELEASE = "2026-08-18"  # Ornith-1.5-9B publication date (docs/FOUNDATION.md)
FPR_POINTS = (0.05, 0.10, 0.15, 0.20)
RARE = 5
_KEYWORDS = set(
    "if else for while return func function def const let var true false null nil none self this new import from as in is "
    "not and or try except catch finally throw raise err error string int bool len range type struct class async await "
    "yield with pass break continue switch case default public private static void package lambda".split()
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_sets(workdir: Path) -> dict[str, list[dict[str, Any]]]:
    return {name: read_jsonl(workdir / path) for name, path in SETS.items()}


def decision(record: dict[str, Any]) -> str:
    return str(record["target"]["decision"])


def _identifiers(text: str) -> set[str]:
    return {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text) if t.lower() not in _KEYWORDS}


def _semantic(line: str) -> str:
    """A line without whitespace; comment-only lines count as empty (comments inside code are kept)."""
    s = line.strip()
    return "" if s.startswith(("//", "#", "/*", "*")) else re.sub(r"\s+", "", s)


def withheld_names(context: str) -> set[str]:
    """Names the context lists as 'Defined elsewhere ... and not shown' (only their signature is given)."""
    match = re.search(r"Defined elsewhere[^:]*not shown:(.*?)(?:File imports:|Called by|$)", context or "", re.S)
    if not match:
        return set()
    return set(re.findall(r"(?:func|def|function|class)\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)", match.group(1)))


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def complete_pairs(records: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    halves: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        if r.get("pair_id") and decision(r) in {"finding", "no_finding"}:
            halves[r["pair_id"]][decision(r)] = r
    return [(p["finding"], p["no_finding"]) for _, p in sorted(halves.items()) if len(p) == 2]


def pair_profile(vulnerable: dict[str, Any], fixed: dict[str, Any]) -> dict[str, Any]:
    a, b = vulnerable["input"]["code"].splitlines(), fixed["input"]["code"].splitlines()
    removed: list[str] = []
    added: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed += a[i1:i2]
        if tag in ("replace", "insert"):
            added += b[j1:j2]
    sem_removed = [x for x in map(_semantic, removed) if x]
    sem_added = [x for x in map(_semantic, added) if x]
    new_names = _identifiers("\n".join(added)) - _identifiers(vulnerable["input"]["code"])
    norm_a = [x for x in map(_semantic, a) if x]
    norm_b = [x for x in map(_semantic, b) if x]
    return {
        "semantic_lines_changed": len(sem_removed) + len(sem_added),
        "fix_only_adds_lines": not sem_removed and bool(sem_added),
        "fixed_longer": len(fixed["input"]["code"]) > len(vulnerable["input"]["code"]),
        "identical_after_normalization": norm_a == norm_b,
        "fix_calls_withheld_helper": bool(new_names & withheld_names(fixed["input"].get("context", ""))),
        "context_differs": vulnerable["input"].get("context") != fixed["input"].get("context"),
    }


def evidence_profile(record: dict[str, Any]) -> dict[str, bool]:
    """How an advisory-summary explanation relates to the code it explains."""
    text, code = record["target"].get("evidence") or "", record["input"]["code"]
    names = {p.split("/")[-1].lower() for p in record["provenance"].get("packages") or []}
    names.add(record["provenance"]["repository_key"].split("/")[-1].lower())
    code_names = {t for t in _identifiers(text) & _identifiers(code) if re.search(r"[a-z][A-Z]|_|\.", t)}
    code_names |= {t for t in re.findall(r"`([^`]+)`", text) if t in code}
    return {
        "title_like": len(text.split()) <= 12 and not text.rstrip().endswith("."),
        "names_package_or_repository": any(n and n in text.lower() for n in names),
        "names_a_code_identifier": bool(code_names),
    }


def _share(n: int, total: int) -> dict[str, Any]:
    return {"n": n, "share": round(n / total, 4) if total else None}


def data_report(sets: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    train_cwes = Counter(
        c for r in sets["train"] if decision(r) == "finding" for c in [r["target"].get("cwe"), *r["target"].get("alternate_cwes", [])] if c
    )
    result: dict[str, Any] = {"sets": {k: len(v) for k, v in sets.items()}, "per_set": {}}
    for name, records in sets.items():
        real = [r for r in records if r.get("kind") == "vulnerable" and decision(r) == "finding"]
        evidence = [evidence_profile(r) for r in real]
        pairs = [pair_profile(v, f) for v, f in complete_pairs(records)]
        changed = [p["semantic_lines_changed"] for p in pairs]
        result["per_set"][name] = {
            "kind_decision": dict(sorted(Counter(f"{r.get('kind')}/{decision(r)}" for r in records).items())),
            "evidence_source_by_decision": dict(sorted(Counter(f"{decision(r)}/{r['target'].get('evidence_source')}" for r in records).items())),
            "real_findings": len(real),
            "real_finding_evidence": {k: _share(sum(1 for e in evidence if e[k]), len(evidence)) for k in ("title_like", "names_package_or_repository", "names_a_code_identifier")},
            "median_evidence_words": median([len((r["target"].get("evidence") or "").split()) for r in real]) if real else None,
            "findings_per_advisory_max": max(Counter(r["provenance"].get("advisory_id") for r in real).values()) if real else None,
            "pairs": len(pairs),
            "pair_diff": {
                "median_semantic_lines_changed": median(changed) if changed else None,
                "at_most_2_semantic_lines": _share(sum(1 for c in changed if c <= 2), len(pairs)),
                **{k: _share(sum(1 for p in pairs if p[k]), len(pairs)) for k in ("fix_only_adds_lines", "fixed_longer", "identical_after_normalization", "fix_calls_withheld_helper", "context_differs")},
            },
            "findings_with_withheld_code_in_context": _share(sum(1 for r in real if withheld_names(r["input"].get("context", ""))), len(real)),
            "abstain_with_withheld_code_in_context": _share(
                sum(1 for r in records if decision(r) == "abstain" and withheld_names(r["input"].get("context", ""))), sum(1 for r in records if decision(r) == "abstain")
            ),
            "findings_published_after_foundation_release": _share(sum(1 for r in real if str(r["provenance"].get("published", "")) >= FOUNDATION_RELEASE), len(real)),
            "top_cwes": Counter(r["target"].get("cwe") for r in real).most_common(10),
        }
        if name != "train":
            result["per_set"][name]["cwe_trained"] = dict(Counter(_cwe_bucket(r, train_cwes) for r in real))
    return result


def _cwe_bucket(record: dict[str, Any], train_cwes: Counter[str]) -> str:
    cwes = {c for c in [record["target"].get("cwe"), *record["target"].get("alternate_cwes", [])] if c}
    count = max((train_cwes.get(c, 0) for c in cwes), default=0)
    return "never" if count == 0 else f"<{RARE}" if count < RARE else f">={RARE}"


def case_features(sets: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Per development case: the data properties the score analysis stratifies by."""
    train_cwes = Counter(
        c for r in sets["train"] if decision(r) == "finding" for c in [r["target"].get("cwe"), *r["target"].get("alternate_cwes", [])] if c
    )
    records = sets["development"]
    features: dict[str, dict[str, Any]] = {}
    for r in records:
        features[r["record_id"]] = {
            "kind": r.get("kind"),
            "source": r["provenance"]["code_source_id"],
            "language": r["input"]["language"],
            "withheld_context": bool(withheld_names(r["input"].get("context", ""))),
            "cwe_trained": _cwe_bucket(r, train_cwes) if decision(r) == "finding" else None,
            "paired": False,
        }
    for vulnerable, fixed in complete_pairs(records):
        profile = pair_profile(vulnerable, fixed)
        size = profile["semantic_lines_changed"]
        bucket = "<=2" if size <= 2 else "3-8" if size <= 8 else ">8"
        for r in (vulnerable, fixed):
            features[r["record_id"]].update(
                paired=True, diff_lines=bucket, fixed_longer=profile["fixed_longer"], fix_only_adds_lines=profile["fix_only_adds_lines"]
            )
    return features


# --------------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------------


def recall_at_fpr(rows: list[dict[str, Any]], max_fpr: float) -> float | None:
    """The highest recall any threshold on the finding score reaches with FPR <= max_fpr (diagnostic)."""
    positives = sorted((finding_score(r) for r in rows if r["expected"] == "finding"), reverse=True)
    negatives = sorted((finding_score(r) for r in rows if r["expected"] == "no_finding"), reverse=True)
    if not positives or not negatives:
        return None
    allowed = math.floor(max_fpr * len(negatives) + 1e-9)
    # flag every case scoring strictly above the (allowed + 1)-th highest negative
    cut = negatives[allowed] if allowed < len(negatives) else -math.inf
    return round(sum(1 for p in positives if p > cut) / len(positives), 4)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy), 4) if sx and sy else None


def pair_scores(rows: list[dict[str, Any]], features: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r.get("pair_id") and r["expected"] in {"finding", "no_finding"}:
            by_pair[r["pair_id"]][r["expected"]] = r
    complete = [p for p in by_pair.values() if len(p) == 2]
    vuln = [finding_score(p["finding"]) for p in complete]
    fixed = [finding_score(p["no_finding"]) for p in complete]

    def ordered(subset: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
        wins = sum(1 for p in subset if finding_score(p["finding"]) > finding_score(p["no_finding"]))
        return {"pairs": len(subset), "vulnerable_above_fix": round(wins / len(subset), 4) if subset else None}

    longer = [p for p in complete if features.get(p["finding"]["case_id"], {}).get("fixed_longer")]
    not_longer = [p for p in complete if not features.get(p["finding"]["case_id"], {}).get("fixed_longer")]
    # share of the paired scores' variance that both halves of a pair share (between-pair variance): about 0.5
    # when the two halves score independently, 1.0 when the score is a property of the function alone
    every = vuln + fixed
    total_var = sum((s - sum(every) / len(every)) ** 2 for s in every) / len(every) if every else 0.0
    means = [(v + f) / 2 for v, f in zip(vuln, fixed)]
    between = sum((m - sum(every) / len(every)) ** 2 for m in means) / len(means) if means else 0.0
    return {
        "pairs": len(complete),
        "ordering": ordered(complete),
        "ordering_fixed_half_longer": ordered(longer),
        "ordering_fixed_half_not_longer": ordered(not_longer),
        "correlation_vulnerable_fixed": _pearson(vuln, fixed),
        "share_of_score_variance_shared_by_the_pair": round(between / total_var, 4) if total_var else None,
        "median_gap_vulnerable_minus_fixed": round(median([v - f for v, f in zip(vuln, fixed)]), 4) if complete else None,
        "auc_within_pairs_only": roc_auc(vuln, fixed),
    }


def _rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in rows if r["expected"] == "finding"]
    neg = [r for r in rows if r["expected"] == "no_finding"]
    return {
        "findings": len(pos),
        "recall": round(sum(1 for r in pos if r["decision"] == "finding") / len(pos), 4) if pos else None,
        "negatives": len(neg),
        "false_positive_rate": round(sum(1 for r in neg if r["decision"] == "finding") / len(neg), 4) if neg else None,
    }


def stratified(rows: list[dict[str, Any]], features: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in ("source", "language", "withheld_context", "cwe_trained", "paired", "diff_lines", "fixed_longer", "fix_only_adds_lines"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            value = features.get(r["case_id"], {}).get(field)
            if value is not None:
                groups[str(value)].append(r)
        out[field] = {k: _rates(v) for k, v in sorted(groups.items())}
    return out


def run_report(rows: list[dict[str, Any]], features: dict[str, dict[str, Any]]) -> dict[str, Any]:
    positives = [finding_score(r) for r in rows if r["expected"] == "finding"]
    negatives = [finding_score(r) for r in rows if r["expected"] == "no_finding"]
    abstain = [r for r in rows if r["expected"] == "abstain"]
    return {
        "cases": len(rows),
        "auc_finding_vs_no_finding": roc_auc(positives, negatives),
        "decisions": _rates(rows),
        "diagnostic_recall_at_fpr": {f"{p:.2f}": recall_at_fpr(rows, p) for p in FPR_POINTS},
        "abstain": {
            "cases": len(abstain),
            "recall": round(sum(1 for r in abstain if r["decision"] == "abstain") / len(abstain), 4) if abstain else None,
            "findings_abstained": sum(1 for r in rows if r["expected"] == "finding" and r["decision"] == "abstain"),
            "negatives_abstained": sum(1 for r in rows if r["expected"] == "no_finding" and r["decision"] == "abstain"),
        },
        "pairs": pair_scores(rows, features),
        "by_property": stratified(rows, features),
    }


def cross_run(runs: dict[str, list[dict[str, Any]]], features: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for name, rows in runs.items():
        for r in rows:
            by_case[r["case_id"]][name] = r
    findings = {cid: v for cid, v in by_case.items() if next(iter(v.values()))["expected"] == "finding"}
    detected = {cid: sum(1 for r in v.values() if r["decision"] == "finding") for cid, v in findings.items()}
    never = [cid for cid, n in detected.items() if n == 0]
    always = [cid for cid, n in detected.items() if n == len(runs)]
    result: dict[str, Any] = {
        "runs": sorted(runs),
        "findings": len(findings),
        "detected_by_no_run": len(never),
        "detected_by_every_run": len(always),
        "never_detected_by_property": {
            field: dict(Counter(str(features.get(cid, {}).get(field)) for cid in never)) for field in ("source", "language", "cwe_trained", "withheld_context", "diff_lines")
        },
        "never_detected_case_ids": sorted(never),
        "pair_transitions": {},
    }
    names = sorted(runs)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            result["pair_transitions"][f"{a}->{b}"] = _transitions(runs[a], runs[b])
    return result


def _pair_outcomes(rows: list[dict[str, Any]]) -> dict[str, str]:
    by_pair: dict[str, dict[str, bool]] = defaultdict(dict)
    for r in rows:
        if r.get("pair_id") and r["expected"] in {"finding", "no_finding"}:
            by_pair[r["pair_id"]][r["expected"]] = r["decision"] == "finding"
    names = {(True, False): "discriminated", (True, True): "both_flagged", (False, False): "both_missed", (False, True): "inverted"}
    return {pid: names[(p["finding"], p["no_finding"])] for pid, p in by_pair.items() if len(p) == 2}


def _transitions(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, int]:
    oa, ob = _pair_outcomes(a), _pair_outcomes(b)
    return dict(sorted(Counter(f"{oa[p]}->{ob[p]}" for p in oa if p in ob and oa[p] != ob[p]).items()))


def load_run(path: Path, cases: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if "rows" not in document:
        raise ValueError(f"{path} is not a decision-score file (decision_scores score --output)")
    rows = rows_from_document(document, cases)
    unknown = {r["case_id"] for r in rows} - set(cases)
    if unknown or len(rows) != len(cases):
        raise ValueError(f"{path} was not scored on the development cases ({len(rows)} rows, {len(unknown)} unknown)")
    return rows


def scores_report(sets: dict[str, list[dict[str, Any]]], runs: dict[str, Path]) -> dict[str, Any]:
    features = case_features(sets)
    cases = {r["record_id"]: {"case_id": r["record_id"], "expected_decision": decision(r)} for r in sets["development"]}
    pair_of = {r["record_id"]: r.get("pair_id") for r in sets["development"]}
    loaded = {name: [{**row, "pair_id": row.get("pair_id") or pair_of.get(row["case_id"])} for row in load_run(path, cases)] for name, path in runs.items()}
    return {
        "note": "development-set diagnostics only: never used to calibrate, select or change a rule",
        "runs": {name: {"path": str(runs[name]), **run_report(rows, features)} for name, rows in loaded.items()},
        "cross_run": cross_run(loaded, features) if len(loaded) > 1 else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("data", help="supervision and pair properties of train, validation and development")
    d.add_argument("--workdir", type=Path, required=True)
    d.add_argument("--output", type=Path)
    s = sub.add_parser("scores", help="decision-score diagnostics on the development set")
    s.add_argument("--workdir", type=Path, required=True)
    s.add_argument("--run", action="append", required=True, help="NAME=<decision score file>, repeatable")
    s.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    sets = load_sets(args.workdir)
    if args.command == "data":
        result = data_report(sets)
    else:
        runs = {}
        for item in args.run:
            name, _, path = item.partition("=")
            if not path:
                parser.error(f"--run needs NAME=PATH, got {item!r}")
            runs[name] = Path(path)
        result = scores_report(sets, runs)
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
