"""Deterministic supervision checks over the whole v8 export (docs/GARDEN_V8_QA.md).

Every check reads only the model-visible input and the target of each record, so it runs identically on
another host. `quarantine` removes records whose identical visible input carries different decisions (the
supervision would contradict itself); `check` measures the remaining defect classes and must report zero
for the classes the builder guarantees (`GUARANTEED`).
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Any

from sentinel.ess import ess1

_NUMBERED = re.compile(r"^\s*\d+ \| ?")
_CITED = re.compile(r"\blines? (\d+)(?:-(\d+))?")
_SELF_NESTED = re.compile(r"^line (\d+): the call to \S+ at line (\d+) is nested under the condition")
_CHECKED = re.compile(r"checked before use \(line (\d+)\)")
# defect classes the v8 builder must not produce (a nonzero count fails `assemble build`)
GUARANTEED = ("contradictory_identical_inputs", "corrected_evidence_cites_line_also_in_vulnerable",
              "cited_line_out_of_range", "finding_span_on_blank_line", "semantic_self_nested_condition",
              "withheld_marker_in_input", "semantic_decision_mismatch", "abstain_callee_not_called",
              "unsupported_evidence_identifier", "isolated_pair_with_outside_dependency")


@functools.lru_cache(maxsize=1)
def _weakness_names() -> tuple[str, ...]:
    from sentinel.ess.patcheval import SourceError
    from sentinel.garden.v8 import factory

    try:
        names = factory._cwe_names()
    except SourceError:  # no PatchEval source on this host (e.g. CI unit tests): the committed MITRE names
        names = factory.mitre_cwe_names()
    return tuple(sorted({n for n in names.values() if n}, key=len, reverse=True))


def without_weakness_names(text: str | None) -> str | None:
    """Evidence with the CWE names removed: a weakness name ("... (TOCTOU) Race Condition") is vocabulary, not a
    code identifier, so it never counts as an identifier missing from the input."""
    if not text:
        return text
    for name in _weakness_names():
        if name in text:
            text = text.replace(name, " ")
    return text


def unsupported(evidence: str | None, visible: str) -> int:
    return ess1.unsupported_claims(without_weakness_names(evidence), visible)["unsupported"]


def _code(record: dict[str, Any]) -> str:
    return record["messages"][1]["content"].split("\nCode:\n", 1)[-1]


def _rows(record: dict[str, Any]) -> list[str]:
    return [_NUMBERED.sub("", line) for line in _code(record).split("\n")]


def _condition(record: dict[str, Any]) -> str:
    return record["record_id"].split(":")[2]


def visible_sha(record: dict[str, Any]) -> str:
    return hashlib.sha256(record["messages"][1]["content"].encode("utf-8")).hexdigest()


def conflicts(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Detection records grouped by identical visible input whose decisions differ (any family, any split)."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["task"] == "detection":
            groups[visible_sha(r)].append(r)
    return {sha: sorted(r["record_id"] for r in rows) for sha, rows in groups.items()
            if len({r["decision"] for r in rows}) > 1}


def quarantine(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop every record (and its semantic twin) whose identical visible input carries different decisions; a
    pair partner of a dropped record stays as an unpaired example."""
    bad = {rid for ids in conflicts(records).values() for rid in ids}
    dropped = bad | {f"{rid}:semantic" for rid in bad}
    kept = [r for r in records if r["record_id"] not in dropped]
    broken = {r["pair_id"] for r in records if r["record_id"] in bad and r.get("pair_id")}
    for r in kept:
        if r.get("pair_id") in broken:
            r["pair_id"] = None
    return kept, {"records": sorted(r for r in dropped if any(x["record_id"] == r for x in records)),
                  "unpaired_partners": len([r for r in kept if r["task"] == "detection" and r["variant"] in
                                            ("vulnerable", "corrected") and f"{r['family_id']}:{_condition(r)}" in broken])}


_SECURITY_WORDS = re.compile(r"(?i)(sanitiz|escap|validat|saniti|auth|permission|allow|deny|forbid|secure|safe|"
                             r"trust|verify|check|clean|whitelist|allowlist|blacklist|blocklist|quote|encode)")
# a context block header; the first one follows "Context: " on the same line of the rendered prompt
_BLOCK = re.compile(r"(?:^|Context: )// (callee|caller|caller \(name match\)|constant|class|imports|withheld)\b", re.M)


def features(record: dict[str, Any]) -> dict[str, float]:
    """Surface properties of the model-visible input that should carry no label signal."""
    user = record["messages"][1]["content"]
    head, _, code = user.partition("\nCode:\n")
    rows = [_NUMBERED.sub("", line) for line in code.split("\n")]
    path = re.search(r"^File: (.+)$", head, re.M)
    blocks = Counter(m.group(1) for m in _BLOCK.finditer(head))
    nonblank = [r for r in rows if r.strip()]
    return {
        "code_lines": len(rows), "prompt_chars": len(user), "blank_lines": len(rows) - len(nonblank),
        "max_line_chars": max((len(r) for r in rows), default=0),
        "tab_indented_share": sum(r.startswith("\t") for r in nonblank) / max(1, len(nonblank)),
        "comment_lines": sum(r.lstrip().startswith(("#", "//", "/*", "*")) for r in nonblank),
        "security_words_in_code": len(_SECURITY_WORDS.findall(code)),
        "security_words_in_context": len(_SECURITY_WORDS.findall(head)),
        "has_context": float("Context: None provided." not in head),
        "context_chars": len(head), "context_blocks": sum(blocks.values()),
        **{f"blocks_{k.replace(' ', '_').replace('(', '').replace(')', '')}": float(v) for k, v in blocks.items()},
        "path_depth": float(path.group(1).count("/")) if path else 0.0,
        "path_test_or_example": float(bool(path and re.search(r"(?i)(test|spec|example|demo|fixture)", path.group(1)))),
    }


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    # Mann-Whitney U with midranks for ties
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2
        rank_sum += mid * sum(1 for k in range(i, j) if ranked[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def shortcuts(records: list[dict[str, Any]], threshold: float = 0.10) -> dict[str, Any]:
    """Single-feature AUCs of surface properties: finding vs no_finding (all, per condition and within
    pairs) and abstain vs the rest. |AUC - 0.5| > threshold is flagged."""
    det = [r for r in records if r["task"] == "detection"]
    feats = {r["record_id"]: features(r) for r in det}
    names = sorted({k for f in feats.values() for k in f})
    def value(r: dict[str, Any], k: str) -> float:
        return feats[r["record_id"]].get(k, 0.0)
    def table(pos: list[dict[str, Any]], neg: list[dict[str, Any]]) -> dict[str, float | None]:
        return {k: (round(a, 4) if (a := _auc([value(r, k) for r in pos], [value(r, k) for r in neg])) is not None else None)
                for k in names}
    out: dict[str, Any] = {}
    for label, subset in (("all", det), ("A_isolated", [r for r in det if _condition(r) == "A_isolated"]),
                          ("B_context", [r for r in det if _condition(r) == "B_context"])):
        out[f"finding_vs_no_finding:{label}"] = table([r for r in subset if r["decision"] == "finding"],
                                                      [r for r in subset if r["decision"] == "no_finding"])
        out[f"abstain_vs_rest:{label}"] = table([r for r in subset if r["decision"] == "abstain"],
                                                [r for r in subset if r["decision"] != "abstain"])
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in det:
        if r.get("pair_id"):
            pairs[r["pair_id"]][r["decision"]] = r
    matched = [p for p in pairs.values() if len(p) == 2]
    out["within_pair_vulnerable_greater"] = {
        k: round(sum((value(p["finding"], k) > value(p["no_finding"], k)) + 0.5 * (value(p["finding"], k) == value(p["no_finding"], k))
                     for p in matched) / len(matched), 4) if matched else None for k in names}
    flagged = sorted({f"{scope}:{k}={v}" for scope, row in out.items() for k, v in row.items()
                      if v is not None and abs(v - 0.5) > threshold})
    return {"threshold": threshold, "pairs_for_ranking": len(matched), "auc": out, "flagged": flagged}


def check(records: list[dict[str, Any]], outside: dict[str, bool] | None = None) -> dict[str, Any]:
    """Counts of each defect class (0 is the requirement for GUARANTEED) plus descriptive measurements.
    `outside`: family_id -> whether the fix changed a referenced definition outside the function."""
    det = [r for r in records if r["task"] == "detection"]
    sem = {r["record_id"].removesuffix(":semantic"): r for r in records if r["task"] == "semantic"}
    by_key = {(r["family_id"], _condition(r), r["variant"]): r for r in det}
    defects: Counter = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    def flag(kind: str, record: dict[str, Any]) -> None:
        defects[kind] += 1
        if len(examples[kind]) < 5:
            examples[kind].append(record["record_id"])
    defects["contradictory_identical_inputs"] = sum(len(v) for v in conflicts(records).values())
    for r in det:
        reply = json.loads(r["messages"][-1]["content"])
        rows = _rows(r)
        evidence = reply.get("evidence") or ""
        for m in _CITED.finditer(evidence):
            a, b = int(m.group(1)), int(m.group(2) or m.group(1))
            if not (1 <= a <= b <= len(rows)):
                flag("cited_line_out_of_range", r)
        if r["decision"] == "finding":
            a, b = reply["start_line"], reply["end_line"]
            if not 1 <= a <= b <= len(rows):
                flag("cited_line_out_of_range", r)
            elif not rows[a - 1].strip() or not rows[b - 1].strip():
                flag("finding_span_on_blank_line", r)
        if r["decision"] == "no_finding":
            m = _CHECKED.search(evidence)
            twin = by_key.get((r["family_id"], _condition(r), "vulnerable"))
            if m and twin is not None and 1 <= int(m.group(1)) <= len(rows):
                cited = rows[int(m.group(1)) - 1].strip()
                if cited and cited in {line.strip() for line in _rows(twin)}:
                    flag("corrected_evidence_cites_line_also_in_vulnerable", r)
        if r["decision"] == "abstain":
            m = re.search(r"depends on `(.+?)`", evidence)
            if m and not re.search(r"(?<![\w$])" + re.escape(m.group(1)) + r"\s*\(", _code(r)):
                flag("abstain_callee_not_called", r)
        if "<definition not provided>" in r["messages"][1]["content"]:
            flag("withheld_marker_in_input", r)
        if unsupported(evidence, r["messages"][1]["content"]):
            flag("unsupported_evidence_identifier", r)
        if outside and outside.get(r["family_id"]) and _condition(r) == "A_isolated" and r["variant"] in ("vulnerable", "corrected"):
            flag("isolated_pair_with_outside_dependency", r)
        twin = sem.get(r["record_id"])
        if twin is not None:
            body = json.loads(twin["messages"][-1]["content"])
            if body["decision"] != r["decision"] or (r["decision"] == "finding" and body["cwe"] != reply.get("cwe")):
                flag("semantic_decision_mismatch", twin)
            n = len(rows)
            for field in ("inputs", "data_flow", "conditions", "safeguards_observed"):
                for claim in body[field]:
                    m = re.match(r"line (\d+):", claim)
                    if m and not 1 <= int(m.group(1)) <= n:
                        flag("cited_line_out_of_range", twin)
                    nested = _SELF_NESTED.match(claim)
                    if nested and nested.group(1) == nested.group(2):
                        flag("semantic_self_nested_condition", twin)
    # descriptive (no requirement): how specific the supervision is
    evidence_kind = Counter()
    for r in det:
        text = json.loads(r["messages"][-1]["content"]).get("evidence") or ""
        evidence_kind[f"{r['decision']}:" + ("named_flow" if " reach" in text and "`" in text else
                                             "cited_check" if "checked before use" in text else
                                             "withheld_callee" if "depends on" in text else
                                             "localized" if re.search(r"\blines? \d", text) else "generic")] += 1
    return {"defects": {k: defects.get(k, 0) for k in GUARANTEED} | {k: v for k, v in defects.items() if k not in GUARANTEED},
            "examples": dict(examples), "evidence_kinds": dict(sorted(evidence_kind.items())),
            "records": len(records), "detection_records": len(det)}
