"""Leakage and shortcut audit of the frozen ESS-0 pilot (aggregates only; no code leaves the host).

- label inferability: where the verified fix changes code relative to what each condition shows;
- source/target leakage: advisory identifiers and fix vocabulary in model-visible inputs, by variant;
- length and lexical shortcuts: threshold-free baselines that must not explain any context effect;
- abstention items: the identity guarantee of the insufficient-context variant.
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel.ess import corpus, ess1

_ADVISORY = re.compile(r"\b(CVE-\d{4}-\d{4,}|GHSA-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4})\b", re.I)
_COMMENT = {"python": re.compile(r"#[^\n]*"), "go": re.compile(r"//[^\n]*|/\*.*?\*/", re.S),
            "javascript": re.compile(r"//[^\n]*|/\*.*?\*/", re.S), "typescript": re.compile(r"//[^\n]*|/\*.*?\*/", re.S)}
FIX_WORDS = re.compile(r"(?i)\b(vulnerab\w*|security|secure|exploit\w*|attack\w*|malicious|sanitiz\w*|escap\w*|"
                       r"inject\w*|travers\w*|prevent\w*|unsafe|safe(?:ly)?|cve|fix(?:ed|es)?|patch(?:ed)?)\b")


def _comments(language: str, text: str) -> str:
    return "\n".join(_COMMENT.get(language.lower(), _COMMENT["javascript"]).findall(text))


def audit(families: list[dict[str, Any]], labels: dict[str, dict[str, Any]], budget: corpus.Budget | None) -> dict[str, Any]:
    result: dict[str, Any] = {"version": "ess-pilot-audit-v1", "families": len(families)}
    # 1. inferability: is the verified difference inside the function under analysis?
    inside = [f["target"]["changed_lines_in_target"] for f in families]
    outside = [sum(f["target"]["changed_lines_outside_target"].values()) for f in families]
    result["inferability"] = {
        "families_with_changes_outside_target": sum(o > 0 for o in outside),
        "median_changed_lines_in_target": statistics.median(inside) if inside else None,
        "median_changed_lines_outside_target": statistics.median(outside) if outside else None,
        "fix_touched_units_visible_in_D_only": sum(bool(f["context"]["vulnerable"]["rendering"]["D_oracle_context"]["blocks"])
                                                    for f in families),
        "note": "a change outside the function means condition A cannot show the whole verified difference",
    }
    # 2. leakage and 3. shortcuts per condition and variant
    per_condition = {}
    for condition in corpus.CONDITIONS:
        items = ess1.load_inputs(condition)
        stats: dict[str, Any] = defaultdict(lambda: defaultdict(list))
        for item in items:
            label = labels[item["item_id"]]
            variant = label["variant"]
            text = item["code"] + "\n" + (item["context"] or "")
            comments = _comments(label["language"], text)
            stats[variant]["advisory_ids"].append(len(_ADVISORY.findall(text)))
            stats[variant]["fix_words_in_comments"].append(len(FIX_WORDS.findall(comments)))
            stats[variant]["code_lines"].append(len(item["code"].split("\n")))
            if budget is not None:
                stats[variant]["prompt_tokens"].append(budget.tokens(item))
        per_condition[condition] = {
            variant: {key: {"mean": round(statistics.mean(values), 2), "max": max(values)} for key, values in s.items()}
            for variant, s in stats.items()}
    result["visible_inputs"] = per_condition
    result["baselines"] = ess1.baselines(budget)
    # 4. abstention items
    variants = Counter(l["variant"] for l in labels.values())
    result["variants"] = dict(variants)
    result["insufficient_context"] = {
        "families_with_item": variants.get("insufficient", 0),
        "guarantee": "code and context identical in the vulnerable and corrected trees in every condition",
        "caller_basis": dict(Counter(f.get("insufficient_caller_basis") for f in families if f.get("insufficient_caller_basis"))),
    }
    result["redactions"] = sum(f.get("redactions", 0) for f in families)
    return result


def write(path: Path, budget: corpus.Budget | None) -> dict[str, Any]:
    families = [json.loads(l) for l in (ess1.DATA / "families.jsonl").read_text().splitlines() if l.strip()]
    report = audit(families, ess1.load_labels(), budget)
    path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report
