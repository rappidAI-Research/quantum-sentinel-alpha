"""Stratified, AI-assisted semantic review of the v8 export (docs/GARDEN_V8_QA.md).

This is NOT an independent human review: the verdicts in data/garden/v8/qa/review.jsonl were made by an AI
assistant reading compact renderings of the records, and say so in every row. The sample is drawn
deterministically (hash order) per tier x language stratum from the approved training families, so the same
export yields the same sample. Verdict rows hold identifiers, check outcomes and short notes; no code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from sentinel.garden.v8 import common

REVIEWER = "AI-assisted review (Claude); not an independent human review"
CHECKS = ("inferable", "cwe_plausible", "context_present", "corrected_satisfies_property", "evidence_supported",
          "localization_plausible", "abstention_justified", "no_unsupported_causal_claim", "no_contradiction")
VERDICTS = ("ok", "repaired", "quarantined", "uncertain")
REVIEW = common.DATA / "qa" / "review.jsonl"
_NUM = re.compile(r"^\s*\d+ \| ?")


def sample(records: list[dict[str, Any]], per_stratum: int = 10) -> list[str]:
    families: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in records:
        if r["split"] == "train":
            families[(r["tier"], r["language"])].add(r["family_id"])
    chosen = []
    for stratum in sorted(families):
        ordered = sorted(families[stratum], key=lambda f: hashlib.sha256(f"gv8-review:{f}".encode()).hexdigest())
        chosen += ordered[:per_stratum]
    return chosen


def _rows(record: dict[str, Any]) -> list[str]:
    return [_NUM.sub("", line) for line in record["messages"][1]["content"].split("\nCode:\n", 1)[-1].split("\n")]


def _excerpt(rows: list[str], a: int, b: int, pad: int = 1, limit: int = 8) -> str:
    lo, hi = max(1, a - pad), min(len(rows), b + pad)
    shown = [f"{n:>4}| {rows[n - 1][:110]}" for n in range(lo, hi + 1)]
    return "\n".join(shown[:limit] + (["    | ..."] if len(shown) > limit else []))


def render(family_id: str, records: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    """Compact view of one family for review (local only; never committed)."""
    mine = [r for r in records if r["family_id"] == family_id]
    det = {(r["variant"], r["record_id"].split(":")[2]): r for r in mine if r["task"] == "detection"}
    sem = {r["record_id"].removesuffix(":semantic"): r for r in mine if r["task"] == "semantic"}
    inf = meta.get("inferability") or {}
    head = (f"## {family_id} tier={meta.get('tier')} {meta.get('language')} src={meta.get('source')} "
            f"cwe={meta.get('primary_cwe')} basis={meta.get('basis')} outside={inf.get('outside_dependencies')} "
            f"conds={sorted({c for _, c in det})}")
    out = [head]
    for variant in ("vulnerable", "corrected", "insufficient"):
        record = det.get((variant, "B_context")) or det.get((variant, "A_isolated"))
        if record is None:
            continue
        rows = _rows(record)
        reply = json.loads(record["messages"][-1]["content"])
        ctx = record["messages"][1]["content"].split("\nCode:\n", 1)[0]
        blocks = re.findall(r"(?:^|Context: )// (\w[\w ()]*?): ([^ \n]+)", ctx, re.M)
        out.append(f"[{variant}] {record['record_id'].split(':')[2]} lines={len(rows)} ctx_blocks={blocks[:6]}")
        out.append(f"  target: {json.dumps(reply)[:260]}")
        cited = [int(x) for x in re.findall(r"\blines? (\d+)", reply.get("evidence") or "")]
        if variant == "vulnerable" and "start_line" in reply:
            out.append(_excerpt(rows, reply["start_line"], reply["end_line"]))
        elif cited:
            out.append(_excerpt(rows, cited[0], cited[-1]))
        elif variant == "insufficient":
            callee = re.search(r"`(.+?)`", reply.get("evidence") or "")
            hit = next((i for i, line in enumerate(rows, 1) if callee and callee.group(1) in line), None)
            if hit:
                out.append(_excerpt(rows, hit, hit, pad=1, limit=4))
        s = sem.get(record["record_id"])
        if s is not None:
            body = json.loads(s["messages"][-1]["content"])
            out.append(f"  semantic: cond={body['conditions'][:2]} safe={body['safeguards_observed'][:2]} "
                       f"missing={body['safeguards_missing'][:1]}"[:400])
    return "\n".join(out)


def load(export_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    export = Path(export_dir or common.RUNS / "export")
    records = [json.loads(l) for s in ("train", "validation") for l in (export / f"{s}.jsonl").read_text().splitlines() if l]
    meta = {}
    for line in (common.DATA / "families.jsonl").read_text().splitlines():
        f = json.loads(line)
        meta[f["family_id"]] = f
    return records, meta


def record_verdicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Append verdict rows (validated) to the committed review ledger; a family is reviewed once."""
    existing = {}
    if REVIEW.is_file():
        existing = {json.loads(l)["family_id"]: json.loads(l) for l in REVIEW.read_text().splitlines() if l.strip()}
    for row in rows:
        if set(row["checks"]) != set(CHECKS) or row["verdict"] not in VERDICTS:
            raise ValueError(f"{row['family_id']}: invalid review row")
        if re.search(r"[{}`]|\(\)|\bdef |\bfunc |=>|\breturn\b|==", row.get("note", "")):
            raise ValueError(f"{row['family_id']}: review notes must not quote code")
        existing[row["family_id"]] = {**row, "reviewer": REVIEWER}
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    REVIEW.write_text("".join(json.dumps(existing[k], sort_keys=True) + "\n" for k in sorted(existing)))
    return summary()


def summary() -> dict[str, Any]:
    rows = [json.loads(l) for l in REVIEW.read_text().splitlines() if l.strip()] if REVIEW.is_file() else []
    out: dict[str, Any] = {"reviewer": REVIEWER, "families": len(rows), "verdicts": {}, "failed_checks": {},
                           "by_tier": defaultdict(dict), "by_language": defaultdict(dict)}
    for r in rows:
        out["verdicts"][r["verdict"]] = out["verdicts"].get(r["verdict"], 0) + 1
        for check, value in r["checks"].items():
            if value is False:
                out["failed_checks"][check] = out["failed_checks"].get(check, 0) + 1
        out["by_tier"][r["tier"]][r["verdict"]] = out["by_tier"][r["tier"]].get(r["verdict"], 0) + 1
        out["by_language"][r["language"]][r["verdict"]] = out["by_language"][r["language"]].get(r["verdict"], 0) + 1
    out["by_tier"], out["by_language"] = dict(out["by_tier"]), dict(out["by_language"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v8.review")
    parser.add_argument("command", choices=["sample", "show", "summary"])
    parser.add_argument("--per-stratum", type=int, default=10)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args(argv)
    if args.command == "summary":
        print(json.dumps(summary(), indent=1, sort_keys=True))
        return 0
    records, meta = load()
    chosen = sample(records, args.per_stratum)
    if args.command == "sample":
        print(json.dumps({"families": len(chosen), "ids": chosen}, indent=1))
        return 0
    for fid in chosen[args.start:args.start + args.count]:
        print(render(fid, records, meta.get(fid, {})) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
