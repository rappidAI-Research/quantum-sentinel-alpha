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


def semantic_lines(code: str, language: str) -> list[str]:
    """One entry per line of `code`: the line without whitespace, or "" for a blank or comment-only line.

    Comments are recognized per language: `#` lines in Python; `//` lines and `/* ... */` blocks that start a
    line in Go, JavaScript and TypeScript. A line that merely starts with `*` (a Go dereference, a generator
    method) or `#` (a JavaScript private field) is code. Comments after code on the same line are kept."""
    out: list[str] = []
    in_block = False
    for line in code.splitlines():
        s = line.strip()
        if language == "python":
            out.append("" if not s or s.startswith("#") else re.sub(r"\s+", "", s))
            continue
        if in_block:
            out.append("")
            in_block = "*/" not in s
            continue
        if s.startswith("/*"):
            out.append("")
            in_block = "*/" not in s[2:]
            continue
        out.append("" if not s or s.startswith("//") else re.sub(r"\s+", "", s))
    return out


_SIGNATURE_KEYWORDS = {"async", "static", "get", "set", "function", "func", "def", "class", "export", "default", "public", "private", "protected"}


def withheld_names(context: str) -> set[str]:
    """Names the context lists as 'Defined elsewhere ... and not shown' (only their signature is given).

    Each signature is one backticked item: `func (r *T) Name(...)`, `def name(...)`, `function name(...)`,
    `name(args)` (a JavaScript/TypeScript method), `var name = function (...)` or `Obj.prototype.name = function ()`."""
    match = re.search(r"Defined elsewhere[^:]*not shown:(.*?)(?:File imports:|Called (?:in this file )?by|$)", context or "", re.S)
    if not match:
        return set()
    names: set[str] = set()
    for item in re.findall(r"`([^`]+)`", match.group(1)):
        keyword = re.search(r"\b(?:func|def|function|class)\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)", item)
        assigned = re.search(r"([A-Za-z_$][\w$.]*)\s*=\s*(?:async\s+)?(?:function\b|\()", item)
        if assigned:
            names.add(assigned.group(1).split(".")[-1])
        elif keyword:
            names.add(keyword.group(1))
        else:
            called = [n for n in re.findall(r"([A-Za-z_$][\w$]*)\s*\(", item) if n not in _SIGNATURE_KEYWORDS]
            if called:
                names.add(called[0])
    return names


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
    language = vulnerable["input"]["language"]
    a, b = vulnerable["input"]["code"].splitlines(), fixed["input"]["code"].splitlines()
    sem_a, sem_b = semantic_lines(vulnerable["input"]["code"], language), semantic_lines(fixed["input"]["code"], language)
    sem_removed: list[str] = []
    sem_added: list[str] = []
    added: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            sem_removed += [x for x in sem_a[i1:i2] if x]
        if tag in ("replace", "insert"):
            sem_added += [x for x in sem_b[j1:j2] if x]
            added += b[j1:j2]
    new_names = _identifiers("\n".join(added)) - _identifiers(vulnerable["input"]["code"])
    norm_a = [x for x in sem_a if x]
    norm_b = [x for x in sem_b if x]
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
    shared = _identifiers(text) & _identifiers(code)
    # a code identifier: camelCase or snake_case shared with the code, or backticked text found in the code (a
    # plain lowercase word such as "render" is not counted: it cannot be told apart from English)
    code_names = {t for t in shared if re.search(r"[a-z][A-Z]|_", t)} | {t for t in re.findall(r"`([^`]+)`", text) if t in code}
    lowered = text.lower()
    return {
        "title_like": len(text.split()) <= 12 and not text.rstrip().endswith("."),
        "names_package_or_repository": any(n and re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", lowered) for n in names),
        "names_a_code_identifier": bool(code_names),
        "shares_any_word_with_the_code": bool(shared),  # upper bound: includes ordinary words that are also identifiers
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


def case_features(sets: dict[str, list[dict[str, Any]]], split: str = "development") -> dict[str, dict[str, Any]]:
    """Per case of `split` (development or validation): the data properties the score analysis stratifies by."""
    train_cwes = Counter(
        c for r in sets["train"] if decision(r) == "finding" for c in [r["target"].get("cwe"), *r["target"].get("alternate_cwes", [])] if c
    )
    records = sets[split]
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
    twins = {(id(p["finding"]), id(p["no_finding"])) for p in complete}
    positives = [r for r in rows if r["expected"] == "finding"]
    negatives = [r for r in rows if r["expected"] == "no_finding"]
    cross = [(finding_score(p), finding_score(n)) for p in positives for n in negatives if (id(p), id(n)) not in twins]
    cross_wins = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in cross)
    flagged = lambda r: r["decision"] == "finding"  # noqa: E731
    outcomes = Counter(_OUTCOME[(flagged(p["finding"]), flagged(p["no_finding"]))] for p in complete)
    return {
        "pairs": len(complete),
        # AUC compares every finding with every negative; only the twin comparisons test the fix itself
        "comparisons": len(positives) * len(negatives),
        "within_pair_share_of_comparisons": round(len(complete) / (len(positives) * len(negatives)), 5) if positives and negatives else None,
        "auc_cross_pairs": round(cross_wins / len(cross), 4) if cross else None,
        "at_decisions": {
            **{k: outcomes.get(k, 0) for k in ("discriminated", "both_flagged", "both_missed", "inverted")},
            "vulnerable_halves_flagged": sum(1 for p in complete if flagged(p["finding"])),
            "fixed_halves_flagged": sum(1 for p in complete if flagged(p["no_finding"])),
        },
        "ordering": ordered(complete),
        "ordering_fixed_half_longer": ordered(longer),
        "ordering_fixed_half_not_longer": ordered(not_longer),
        "correlation_vulnerable_fixed": _pearson(vuln, fixed),
        "share_of_score_variance_shared_by_the_pair": round(between / total_var, 4) if total_var else None,
        "median_gap_vulnerable_minus_fixed": round(median([v - f for v, f in zip(vuln, fixed)]), 4) if complete else None,
        # matched twins only: each vulnerable half against its own fix (ties count half); roc_auc(vuln, fixed)
        # would compare every vulnerable half with every fix, i.e. mostly across functions
        "auc_within_pairs_only": round(sum(1.0 if v > f else 0.5 if v == f else 0.0 for v, f in zip(vuln, fixed)) / len(vuln), 4) if vuln else None,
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
            result.setdefault("threshold_shift_check", {})[f"{a}->{b}"] = threshold_shift_check(runs[a], runs[b])
    return result


_OUTCOME = {(True, False): "discriminated", (True, True): "both_flagged", (False, False): "both_missed", (False, True): "inverted"}


def _pair_flags(rows: list[dict[str, Any]]) -> dict[str, dict[str, bool]]:
    by_pair: dict[str, dict[str, bool]] = defaultdict(dict)
    for r in rows:
        if r.get("pair_id") and r["expected"] in {"finding", "no_finding"}:
            by_pair[r["pair_id"]][r["expected"]] = r["decision"] == "finding"
    return {pid: p for pid, p in by_pair.items() if len(p) == 2}


def _pair_outcomes(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {pid: _OUTCOME[(p["finding"], p["no_finding"])] for pid, p in _pair_flags(rows).items()}


def threshold_shift_check(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    """Could B's pair decisions be A's ranking at another threshold? Then B's flagged halves are a superset
    (lower threshold) or a subset (higher threshold) of A's, case by case, and the number of discriminated pairs
    can grow by at most the number of additionally flagged vulnerable halves (lower) or of additionally cleared
    fixed halves (higher). `gain_exceeds_threshold_bound` is the magnitude test (a larger gain needs a different
    ranking); `flags_nested` is the case-level test. Approximate where abstain takes decisions."""
    fa, fb = _pair_flags(a), _pair_flags(b)
    common = [p for p in fa if p in fb]
    halves = [(p, h) for p in common for h in ("finding", "no_finding")]
    added = sum(1 for p, h in halves if fb[p][h] and not fa[p][h])
    removed = sum(1 for p, h in halves if fa[p][h] and not fb[p][h])
    disc = lambda f, p: f[p]["finding"] and not f[p]["no_finding"]  # noqa: E731
    delta_disc = sum(disc(fb, p) for p in common) - sum(disc(fa, p) for p in common)
    delta_v = sum(fb[p]["finding"] for p in common) - sum(fa[p]["finding"] for p in common)
    delta_f = sum(fb[p]["no_finding"] for p in common) - sum(fa[p]["no_finding"] for p in common)
    bound = max(delta_v, -delta_f, 0)
    nested = not (added and removed)
    return {
        "pairs": len(common),
        "delta_discriminated": delta_disc,
        "delta_vulnerable_halves_flagged": delta_v,
        "delta_fixed_halves_flagged": delta_f,
        "max_delta_from_a_threshold_shift": bound,
        "gain_exceeds_threshold_bound": delta_disc > bound,
        "halves_newly_flagged": added,
        "halves_newly_cleared": removed,
        "flags_nested": nested,
        "explainable_by_a_threshold_shift": nested and delta_disc <= bound,
    }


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
        raise ValueError(f"{path} was not scored on the cases of this split ({len(rows)} rows, {len(unknown)} unknown)")
    return rows


def scores_report(sets: dict[str, list[dict[str, Any]]], runs: dict[str, Path], split: str = "development") -> dict[str, Any]:
    """`split`: development (dev-bf16 score files) or validation (cal-bf16 score files, the calibration set;
    prefer it for case-level error analysis, because development has already been reused for selection)."""
    if split not in {"development", "validation"}:
        raise ValueError(f"split must be development or validation, got {split!r}")
    features = case_features(sets, split)
    cases = {r["record_id"]: {"case_id": r["record_id"], "expected_decision": decision(r)} for r in sets[split]}
    pair_of = {r["record_id"]: r.get("pair_id") for r in sets[split]}
    loaded = {name: [{**row, "pair_id": row.get("pair_id") or pair_of.get(row["case_id"])} for row in load_run(path, cases)] for name, path in runs.items()}
    return {
        "split": split,
        "note": f"{split}-set diagnostics only: never used to calibrate, select or change a rule",
        "runs": {name: {"path": str(runs[name]), **run_report(rows, features)} for name, rows in loaded.items()},
        "cross_run": cross_run(loaded, features) if len(loaded) > 1 else None,
    }


# --------------------------------------------------------------------------------------------
# Generated runs (DSO1 X2': decisions of run_model artifacts on the same cases, e.g. thinking vs non-thinking)
# --------------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _balanced(decisions: dict[str, str], expected: dict[str, str], ids: list[str]) -> float | None:
    """(recall + true-negative rate) / 2. As in sentinel.eval.metrics, only an explicit no_finding is a true
    negative: an invalid or abstained reply on a negative case earns nothing."""
    pos = [c for c in ids if expected[c] == "finding"]
    neg = [c for c in ids if expected[c] == "no_finding"]
    if not pos or not neg:
        return None
    return (sum(decisions[c] == "finding" for c in pos) / len(pos) + sum(decisions[c] == "no_finding" for c in neg) / len(neg)) / 2


def _answered_pair_outcomes(decisions: dict[str, str], expected: dict[str, str], pair_of: dict[str, str]) -> dict[str, str]:
    """Pair outcomes of generated runs. Discriminated needs finding on the vulnerable half and an explicit
    no_finding on its fix; a fix answered with abstain or invalid is its own outcome, never a success."""
    halves: dict[str, dict[str, str]] = defaultdict(dict)
    for c, d in decisions.items():
        if pair_of.get(c) and expected[c] in {"finding", "no_finding"}:
            halves[pair_of[c]][expected[c]] = d
    out = {}
    for pid, h in halves.items():
        if len(h) != 2:
            continue
        v, f = h["finding"] == "finding", h["no_finding"]
        if f not in {"finding", "no_finding"}:
            out[pid] = "fix_not_answered"
        else:
            out[pid] = _OUTCOME[(v, f == "finding")]
    return out


def run_decisions(artifact: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], dict[str, int | None]]:
    """case_id -> generated decision (finding / no_finding / abstain / invalid), -> expected, -> generated tokens."""
    decisions, expected, tokens = {}, {}, {}
    for record in artifact["predictions"]:
        decisions[record["case_id"]] = str(record["prediction"]["decision"])
        expected[record["case_id"]] = str(record["expected_decision"])
        tokens[record["case_id"]] = record.get("generated_tokens")
    return decisions, expected, tokens


def generated_run_report(decisions: dict[str, str], expected: dict[str, str], tokens: dict[str, int | None], pair_of: dict[str, str]) -> dict[str, Any]:
    pos = [c for c in decisions if expected[c] == "finding"]
    neg = [c for c in decisions if expected[c] == "no_finding"]
    tp = sum(decisions[c] == "finding" for c in pos)
    fp = sum(decisions[c] == "finding" for c in neg)
    outcomes = Counter(_answered_pair_outcomes(decisions, expected, pair_of).values())
    pairs = sum(outcomes.values())
    counted = [t for t in tokens.values() if isinstance(t, int)]
    return {
        "cases": len(decisions),
        "recall": {"value": round(tp / len(pos), 4) if pos else None, "wilson95": wilson(tp, len(pos))},
        "false_positive_rate": {"value": round(fp / len(neg), 4) if neg else None, "wilson95": wilson(fp, len(neg))},
        "balanced_accuracy": round(b, 4) if (b := _balanced(decisions, expected, list(decisions))) is not None else None,
        "invalid": sum(d == "invalid" for d in decisions.values()),
        "abstained": sum(d == "abstain" for d in decisions.values()),
        "pairs": {**{k: outcomes.get(k, 0) for k in ("discriminated", "both_flagged", "both_missed", "inverted", "fix_not_answered")}, "pairs": pairs,
                  "discriminated_wilson95": wilson(outcomes.get("discriminated", 0), pairs)},
        "median_generated_tokens": median(counted) if counted else None,
    }


def paired_bootstrap(a: dict[str, str], b: dict[str, str], expected: dict[str, str], pair_of: dict[str, str], reps: int = 2000, seed: int = 0) -> list[float] | None:
    """95 % interval of balanced accuracy (B - A), resampling pairs (a lone case is its own unit)."""
    import random

    units: dict[str, list[str]] = defaultdict(list)
    for c in a:
        if expected[c] in {"finding", "no_finding"}:
            units[pair_of.get(c) or c].append(c)
    keys = sorted(units)
    if not keys:
        return None
    rng = random.Random(seed)
    deltas = []
    for _ in range(reps):
        ids = [c for k in (rng.choice(keys) for _ in keys) for c in units[k]]
        ba, bb = _balanced(a, expected, ids), _balanced(b, expected, ids)
        if ba is not None and bb is not None:
            deltas.append(bb - ba)
    if not deltas:
        return None
    deltas.sort()
    return [round(deltas[int(0.025 * (len(deltas) - 1))], 4), round(deltas[int(0.975 * (len(deltas) - 1))], 4)]


def compare_generated(a: dict[str, str], b: dict[str, str], expected: dict[str, str], pair_of: dict[str, str]) -> dict[str, Any]:
    """B against A on the same cases: exact McNemar on finding/no_finding correctness and on discriminated pairs,
    and a paired bootstrap interval of the balanced-accuracy difference."""
    from sentinel.eval.compare import mcnemar_exact_p

    judged = [c for c in a if expected[c] in {"finding", "no_finding"}]
    right = lambda d, c: d[c] == expected[c]  # noqa: E731  (an invalid or abstained reply is never right here)
    a_only = sum(right(a, c) and not right(b, c) for c in judged)
    b_only = sum(right(b, c) and not right(a, c) for c in judged)
    oa, ob = _answered_pair_outcomes(a, expected, pair_of), _answered_pair_outcomes(b, expected, pair_of)
    pa_only = sum(oa[p] == "discriminated" and ob.get(p) != "discriminated" for p in oa)
    pb_only = sum(ob.get(p) == "discriminated" and oa[p] != "discriminated" for p in oa)
    ba, bb = _balanced(a, expected, judged), _balanced(b, expected, judged)
    return {
        "cases": {"a_only_correct": a_only, "b_only_correct": b_only, "mcnemar_exact_p": round(mcnemar_exact_p(a_only, b_only), 4)},
        "pairs": {"a_only_discriminated": pa_only, "b_only_discriminated": pb_only, "mcnemar_exact_p": round(mcnemar_exact_p(pa_only, pb_only), 4)},
        "balanced_accuracy_delta": round(bb - ba, 4) if ba is not None and bb is not None else None,
        "balanced_accuracy_delta_bootstrap95": paired_bootstrap(a, b, expected, pair_of),
    }


def environment_signature(artifact: dict[str, Any]) -> dict[str, Any] | None:
    """What must be equal for generated runs to be compared: the model, the precision, the libraries, the GPU,
    the kernels, the inference cache and the evaluation code (git commit and dirty state of every session). None
    for an artifact written before checkpointed execution, whose environment was not recorded completely."""
    execution = artifact.get("execution")
    if not execution:
        return None
    runtime = artifact.get("runtime") or {}
    git = artifact.get("git") or {}
    # the DISTINCT code states, not one entry per session: a variant resumed at the same clean commit is the same
    # code as one that ran uninterrupted; another commit or a dirty session still makes the signature differ
    states = {(s.get("commit"), s.get("dirty")) for s in execution.get("code_states") or []} or {(git.get("commit"), git.get("dirty"))}
    return {
        "model": [artifact["model"].get("id"), artifact["model"].get("revision"), (artifact["model"].get("adapter") or {}).get("weights_sha256")],
        "precision": [runtime.get("dtype"), runtime.get("quantization")],
        "kv_cache": runtime.get("kv_cache"),
        "packages": runtime.get("package_versions"),
        "environment": execution.get("environment"),
        "code": sorted([list(state) for state in states], key=lambda state: (str(state[0]), str(state[1]))),
    }


def runs_report(cases: list[dict[str, Any]], runs: dict[str, Path], allow_mixed_environments: bool = False) -> dict[str, Any]:
    """Generated runs (run_model artifacts) on one case file, compared pairwise: `X->Y` reports Y minus X for every
    X listed before Y (with A, C, B: B - A, C - A and B - C, so reasoning is separated from the decoding change)."""
    pair_of = {c["case_id"]: c["pair_id"] for c in cases if c.get("pair_id")}
    ids = {c["case_id"] for c in cases}
    loaded = {}
    signatures = {}
    for name, path in runs.items():
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if (artifact.get("research") or {}).get("stage") == "pilot":
            raise ValueError(f"{path} is an exploratory pilot, not a scientific evaluation")
        decisions, expected, tokens = run_decisions(artifact)
        if set(decisions) != ids:
            raise ValueError(f"{path} was not run on exactly these cases")
        loaded[name] = (decisions, expected, tokens)
        signatures[name] = environment_signature(artifact)
    if not allow_mixed_environments:
        legacy = [n for n, sig in signatures.items() if sig is None]
        if legacy:
            raise ValueError(f"runs {legacy} were written before checkpointed execution (no recorded environment); they are historical and are not compared with new runs")
        reference = next(iter(signatures.values()))
        mixed = [n for n, sig in signatures.items() if sig != reference]
        if mixed:
            raise ValueError(f"runs {mixed} come from another environment (model, precision, libraries, GPU, kernels or cache) than {next(iter(signatures))}; results of different environments are not combined")
    names = list(loaded)
    return {
        "environment": "identical" if not allow_mixed_environments else "not checked (--allow-mixed-environments)",
        "runs": {n: {"path": str(runs[n]), **generated_run_report(*loaded[n], pair_of)} for n in names},
        "comparisons": {
            f"{x}->{y}": compare_generated(loaded[x][0], loaded[y][0], loaded[x][1], pair_of) for i, x in enumerate(names) for y in names[i + 1 :]
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("data", help="supervision and pair properties of train, validation and development")
    d.add_argument("--workdir", type=Path, required=True)
    d.add_argument("--output", type=Path)
    s = sub.add_parser("scores", help="decision-score diagnostics on the development or validation set")
    s.add_argument("--workdir", type=Path, required=True)
    s.add_argument("--split", choices=("development", "validation"), default="development")
    s.add_argument("--run", action="append", required=True, help="NAME=<decision score file>, repeatable")
    s.add_argument("--output", type=Path)
    g = sub.add_parser("runs", help="generated runs (run_model artifacts) on one case file, compared pairwise")
    g.add_argument("--cases", type=Path, required=True)
    g.add_argument("--run", action="append", required=True, help="NAME=<run_model artifact>, repeatable; X->Y in the report is Y minus X for X listed first")
    g.add_argument("--allow-mixed-environments", action="store_true", help="historical comparisons only: compare runs of different environments")
    g.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "runs":
        named = {}
        for item in args.run:
            name, _, path = item.partition("=")
            if not path:
                parser.error(f"--run needs NAME=PATH, got {item!r}")
            named[name] = Path(path)
        result = runs_report(read_jsonl(args.cases), named, args.allow_mixed_environments)
        text = json.dumps(result, indent=1, sort_keys=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0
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
        result = scores_report(sets, runs, args.split)
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
