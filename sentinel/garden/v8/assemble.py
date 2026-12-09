"""v8 assembly: deduplication, leakage control, splits, frozen evaluation families, audits and export.

Only families from the `approved` rights pool enter the training export; `rights_pending` families are
exported separately for review and never mixed in. Validation-bucket families are frozen as the v8
evaluation set before any training and excluded from later production. Code-bearing exports stay under
runs/ (git-ignored); data/garden/v8/ receives identifiers, hashes, statistics and audits only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel.ess import ess1, overlap
from sentinel.garden import code as garden_code
from sentinel.garden.v8 import common, factory, quality, semantic

EXPORT = common.RUNS / "export"
EXPORT_VERSION = "sentinel-garden-v8-export-1"
# exactly the keys of the training loader's export contract (sentinel.train.garden_v8.RECORD_KEYS)
RECORD_KEYS = ("record_id", "family_id", "pair_id", "task", "tier", "split", "language", "variant", "decision",
               "weight", "source", "messages", "control_target")
NEAR_DUPLICATE = 0.85
TIER_ORDER = {"A": 0, "B": 1, "C": 2}
_ADVISORY = re.compile(r"\b(CVE-\d{4}-\d{4,}|GHSA-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4})\b", re.I)
_FIX_WORDS = re.compile(r"(?i)\b(vulnerab\w*|security|exploit\w*|attack\w*|malicious|cve|fix(?:ed|es)?|patch(?:ed)?)\b")


def canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, ensure_ascii=False)


def _code(record: dict[str, Any]) -> str:
    text = record["messages"][1]["content"]
    return text.split("\nCode:\n", 1)[-1]


def _shingles(language: str, code: str) -> set[int]:
    lines = [re.sub(r"^\s*\d+ \| ", "", line) for line in code.split("\n")]
    try:
        tokens = garden_code.normalized_tokens(language if language != "typescript" else "typescript", "\n".join(lines))
    except Exception:  # noqa: BLE001
        tokens = re.findall(r"\w+|\S", "\n".join(lines))
    return garden_code.shingles(tokens)


def load_families() -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(factory.FAMILIES.glob("*.json"))]


def _pilot_shingles() -> list[set[int]]:
    out = []
    for line in (common.PROJECT_ROOT / "data/ess/pilot_v1/families.jsonl").read_text().splitlines():
        f = json.loads(line)
        root = Path("runs/ess/cases") / f["cve"] / "vulnerable" / f["target"]["file"]
        if root.is_file():
            a, b = f["target"]["vulnerable_unit"]["lines"]
            text = "\n".join(root.read_text(errors="replace").split("\n")[a - 1:b])
            out.append(_shingles(f["language"], text))
    return out


def select(families: list[dict[str, Any]], log=print) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Leakage and duplicate control at family level; returns kept families and the decision log."""
    decisions: dict[str, str] = {}
    built = [f for f in families if f.get("status") == "built"]
    for f in families:
        if f.get("status") != "built":
            decisions[f["family_id"]] = "rejected:" + str(f.get("reason"))
    index = overlap.garden_index()
    pilot = _pilot_shingles()
    kept: list[dict[str, Any]] = []
    seen_advisories: dict[str, str] = {}
    signature: dict[str, set[int]] = {}
    for f in sorted(built, key=lambda f: (TIER_ORDER[f["tier"]], f["family_id"])):
        if f["split"] not in ("train", "validation"):
            decisions[f["family_id"]] = f"excluded:split_{f['split']}"
            continue
        roles = common.eval_role_overlap(index, {"advisories": set(f["advisories"]) | set(f["cves"])}, f["split"])
        if roles:
            decisions[f["family_id"]] = "excluded:garden_evaluation_role:" + ",".join(roles)
            continue
        dup = next((seen_advisories[a] for a in set(f["advisories"]) | set(f["cves"]) if a in seen_advisories), None)
        if dup:
            decisions[f["family_id"]] = f"excluded:same_advisory_as:{dup}"
            continue
        vul = next((r for r in sorted(f["records"], key=lambda r: r["condition"])  # A_isolated first, else B_context
                    if r["task"] == "detection" and r["variant"] == "vulnerable"), None)
        if vul is None:
            decisions[f["family_id"]] = "excluded:no_vulnerable_record"
            continue
        sh = _shingles(f["language"], _code(vul))
        if any(garden_code.jaccard(sh, p) >= NEAR_DUPLICATE for p in pilot):
            decisions[f["family_id"]] = "excluded:near_duplicate_of_ess_pilot"
            continue
        near = next((fid for fid, other in signature.items() if garden_code.jaccard(sh, other) >= NEAR_DUPLICATE), None)
        if near:
            decisions[f["family_id"]] = f"excluded:near_duplicate_of:{near}"
            continue
        signature[f["family_id"]] = sh
        for a in set(f["advisories"]) | set(f["cves"]):
            seen_advisories[a] = f["family_id"]
        decisions[f["family_id"]] = "kept"
        kept.append(f)
    return kept, decisions


def public_family(f: dict[str, Any]) -> dict[str, Any]:
    """Committed family metadata: mechanism claims can quote upstream conditions, so only names of catalogued
    calls, counts and hashes are kept."""
    out = {k: v for k, v in f.items() if k not in ("records", "mechanism")}
    m = f.get("mechanism") or {}
    out["mechanism"] = {"tier_b": m.get("tier_b"), "new_guards": len(m.get("new_guards", [])),
                        "new_guards_sha256": [hashlib.sha256(g.encode()).hexdigest() for g in m.get("new_guards", [])],
                        "new_safeguards": m.get("new_safeguards", []), "removed_sinks": m.get("removed_sinks", []),
                        "sink_classes": m.get("sink_classes", []), "consistent_sinks": m.get("consistent_sinks", [])}
    return out


def grounding_fix(record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """A detection evidence sentence naming an identifier absent from the input is replaced, not kept."""
    if record["task"] != "detection":
        return record, False
    reply = json.loads(record["messages"][-1]["content"])
    visible = record["messages"][1]["content"]
    if quality.unsupported(reply.get("evidence"), visible) == 0:
        return record, False
    reply["evidence"] = {"finding": "The changed lines lack an effective safeguard for the reported weakness.",
                         "no_finding": "The relevant input is handled safely within the supplied scope.",
                         "abstain": "The decisive code is not provided."}[reply["decision"]]
    record = {**record, "messages": record["messages"][:-1] + [{"role": "assistant", "content": json.dumps(reply)}]}
    return record, True


def _sign(a: int, b: int) -> int:
    return (a > b) - (a < b)


def balance_pairs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pairwise ranking must not reward "longer is safe" in any length the model sees. Within a split, pairs
    are grouped by the sign of (vulnerable - corrected) in prompt characters and in code lines; opposite
    cells are kept in equal numbers (hash-ordered) and pairs equal in both are all kept, so neither length
    orders the kept pairs (within-pair rate 0.5 for both). The others stay as unpaired detection examples
    (nothing is dropped)."""
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        if r["task"] == "detection" and r["pair_id"]:
            pairs[r["pair_id"]][r["decision"]] = r
    cells: dict[tuple[int, int], list[str]] = defaultdict(list)
    for pid, p in pairs.items():
        if len(p) != 2:
            continue
        chars = _sign(len(p["finding"]["messages"][1]["content"]), len(p["no_finding"]["messages"][1]["content"]))
        lines = _sign(len(_code(p["finding"]).split("\n")), len(_code(p["no_finding"]).split("\n")))
        cells[(chars, lines)].append(pid)
    order = lambda pid: hashlib.sha256(f"gv8-pair-balance:{pid}".encode()).hexdigest()  # noqa: E731
    keep = set(cells.get((0, 0), []))
    for cell in [(1, 1), (1, 0), (1, -1), (0, 1)]:
        mirror = (-cell[0], -cell[1])
        a, b = sorted(cells.get(cell, []), key=order), sorted(cells.get(mirror, []), key=order)
        n = min(len(a), len(b))
        keep |= set(a[:n]) | set(b[:n])
    for r in records:
        if r["task"] == "detection" and r["pair_id"] and r["pair_id"] not in keep:
            r["pair_id"] = None
    return {"pairs": sum(len(v) for v in cells.values()),
            "cells_chars_lines": {f"{c[0]:+d},{c[1]:+d}": len(v) for c, v in sorted(cells.items())},
            "kept_for_ranking": len(keep)}


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


def audit(records: list[dict[str, Any]], decisions: dict[str, str], families: list[dict[str, Any]]) -> dict[str, Any]:
    det = [r for r in records if r["task"] == "detection"]
    pos = [r for r in det if r["decision"] == "finding"]
    neg = [r for r in det if r["decision"] == "no_finding"]
    def lines(r): return len(_code(r).split("\n"))
    def chars(r): return len(r["messages"][1]["content"])
    pairs = defaultdict(dict)
    for r in det:
        if r["pair_id"]:
            pairs[r["pair_id"]][r["decision"]] = r
    matched = [p for p in pairs.values() if len(p) == 2]
    shorter = [(lines(p["finding"]) < lines(p["no_finding"])) + 0.5 * (lines(p["finding"]) == lines(p["no_finding"]))
               for p in matched]
    by_family = Counter(r["family_id"] for r in det)
    by_repo = Counter(f["repository_key"] for f in families)
    def comments(r: dict[str, Any]) -> str:  # comment lines, block-comment interiors and docstrings included
        rows = [re.sub(r"^\s*\d+ \| ?", "", line, count=1) for line in _code(r).split("\n")]
        return " ".join(line for line, flag in zip(rows, semantic.comment_lines(r["language"], "\n".join(rows))) if flag)
    words = {d: statistics.mean([len(_FIX_WORDS.findall(comments(r))) for r in det if r["decision"] == d] or [0])
             for d in ("finding", "no_finding")}
    advisory_ids = sum(len(_ADVISORY.findall(r["messages"][1]["content"])) for r in records)
    lex = ess1.lexical_scores([{"item_id": r["record_id"], "code": _code(r), "context": None} for r in pos + neg],
                              {r["record_id"]: {"family_id": r["family_id"], "decision": r["decision"]} for r in pos + neg}) \
        if pos and neg and len({r["family_id"] for r in pos + neg}) > 1 else {}
    return {
        "records": len(records), "detection_records": len(det),
        "decisions": dict(Counter(r["decision"] for r in det)),
        "tiers": dict(Counter(r["tier"] for r in det)), "languages": dict(Counter(r["language"] for r in det)),
        "cwes": dict(Counter(json.loads(r["messages"][-1]["content"]).get("cwe") for r in pos).most_common(25)),
        "length_bias": {"code_lines_auc_shorter_is_vulnerable": _auc([-lines(r) for r in pos], [-lines(r) for r in neg]),
                        "prompt_chars_auc_shorter_is_vulnerable": _auc([-chars(r) for r in pos], [-chars(r) for r in neg]),
                        "within_pair_shorter_is_vulnerable": statistics.mean(shorter) if shorter else None},
        "lexical_baseline_lofo_auc": _auc([lex[r["record_id"]] for r in pos if r["record_id"] in lex],
                                          [lex[r["record_id"]] for r in neg if r["record_id"] in lex]) if lex else None,
        "fix_vocabulary_in_comments_mean": words,
        "advisory_identifiers_in_inputs": advisory_ids,
        "comments_blanked": sum(r.get("comments_blanked", 0) for r in det),
        "evidence_regrounded": sum(r.get("evidence_regrounded", False) for r in det),
        # share of (family, variant) items without a B_context record (no context, or one-sided context)
        "missing_context_rate": round(1 - len({(r["family_id"], r["variant"]) for r in det if r["condition"] == "B_context"})
                                      / max(1, len({(r["family_id"], r["variant"]) for r in det})), 3),
        "isolated_condition_rate": round(len({(r["family_id"], r["variant"]) for r in det if r["condition"] == "A_isolated"})
                                         / max(1, len({(r["family_id"], r["variant"]) for r in det})), 3),
        "max_records_per_family": max(by_family.values()) if by_family else 0,
        "max_families_per_repository": max(by_repo.values()) if by_repo else 0,
        "repositories": len(by_repo),
        "selection": dict(Counter(d.split(":")[0] + ":" + (d.split(":")[1] if ":" in d else "") for d in decisions.values())),
    }


def build(log=print, check: bool = False) -> dict[str, Any]:
    families = load_families()
    if check:  # another host: only the committed families, and the export must reproduce byte-for-byte
        committed = {json.loads(l)["family_id"] for l in (common.DATA / "families.jsonl").read_text().splitlines()}
        families = [f for f in families if f["family_id"] in committed]
    kept, decisions = select(families, log)
    pools: dict[str, list[dict[str, Any]]] = {"approved": [], "rights_pending": []}
    regrounded = 0
    for f in kept:
        for r in f["records"]:
            r2, changed = grounding_fix(r)
            regrounded += changed
            r2 = {**r2, "split": f["split"], "evidence_regrounded": changed}
            pools[f["rights"]["pool"]].append(r2)
    quarantined = {}
    for pool in pools:  # identical visible input with different decisions: the supervision contradicts itself
        pools[pool], quarantined[pool] = quality.quarantine(pools[pool])
    pair_balance = {pool: {split: balance_pairs([r for r in recs if r["split"] == split]) for split in ("train", "validation")}
                    for pool, recs in pools.items()}
    outside = {f["family_id"]: not (f.get("inferability") or {}).get("A_isolated", True) for f in kept}
    checks = {pool: quality.check(recs, outside) for pool, recs in pools.items()}
    failing = {k: v for k, v in checks["approved"]["defects"].items() if k in quality.GUARANTEED and v}
    if failing:
        raise SystemExit(f"supervision defects in the approved export: {failing} (examples: "
                         f"{ {k: checks['approved']['examples'].get(k) for k in failing} })")
    EXPORT.mkdir(parents=True, exist_ok=True)
    manifests = {pool: {"version": EXPORT_VERSION, "files": {}, "records": {}} for pool in pools}
    for pool, recs in pools.items():
        for split in ("train", "validation"):
            rows = sorted(({k: r[k] for k in RECORD_KEYS} for r in recs if r["split"] == split),
                          key=lambda r: r["record_id"])
            name = f"{split}.jsonl"
            text = "".join(canonical(r) + "\n" for r in rows)
            target = EXPORT if pool == "approved" else EXPORT / "rights_pending"
            target.mkdir(parents=True, exist_ok=True)
            (target / name).write_text(text)
            manifests[pool]["files"][name] = {"sha256": hashlib.sha256(text.encode()).hexdigest(), "records": len(rows)}
            manifests[pool]["records"].update({r["record_id"]: hashlib.sha256(canonical(r).encode()).hexdigest() for r in rows})
    manifest = manifests["approved"]
    approved_fams = [f for f in kept if f["rights"]["pool"] == "approved"]
    if check:
        frozen = json.loads((common.DATA / "export_manifest.json").read_text())
        if frozen != manifest:
            missing = len(set(frozen["records"]) - set(manifest["records"]))
            changed = sum(1 for k, v in manifest["records"].items() if frozen["records"].get(k) not in (None, v))
            raise SystemExit(f"rebuilt export differs from the frozen manifest ({missing} missing, {changed} changed)")
        return {"check": "export matches the frozen manifest", "records": len(manifest["records"])}
    common.write_json(common.DATA / "export_manifest.json", manifest)
    common.write_json(common.DATA / "export_manifest_rights_pending.json", manifests["rights_pending"])
    public = [public_family(f) | {"selection": decisions[f["family_id"]], "records": len(f["records"])} for f in kept]
    common.DATA.mkdir(parents=True, exist_ok=True)
    (common.DATA / "families.jsonl").write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in public))
    common.write_json(common.DATA / "selection.json", decisions)
    common.write_json(common.DATA / "eval_families.json", {
        "version": common.VERSION, "rule": "validation-bucket families of the frozen split policy; never trained on",
        "frozen_before_training": True,
        "families": sorted(f["family_id"] for f in kept if f["split"] == "validation"),
        "advisories": sorted({a for f in kept if f["split"] == "validation" for a in f["advisories"]})})
    report = {
        "approved": audit([r for r in pools["approved"] if r["split"] == "train"], decisions, approved_fams),
        "approved_validation": audit([r for r in pools["approved"] if r["split"] == "validation"], decisions, approved_fams),
        "rights_pending": audit(pools["rights_pending"], decisions, [f for f in kept if f["rights"]["pool"] != "approved"]),
        "evidence_regrounded": regrounded,
        "pair_balance": pair_balance,
        "quarantine": quarantined,
        "quality": checks,
    }
    common.write_json(common.DATA / "audit.json", report)
    stats = statistics_report(families, kept, decisions, pools)
    common.write_json(common.DATA / "stats.json", stats)
    return stats


def statistics_report(families, kept, decisions, pools) -> dict[str, Any]:
    def fam_counts(fs):
        return {"families": len(fs), "tiers": dict(Counter(f["tier"] for f in fs)),
                "sources": dict(Counter(f["source"] for f in fs)), "languages": dict(Counter(f["language"] for f in fs)),
                "splits": dict(Counter(f["split"] for f in fs)), "repositories": len({f["repository_key"] for f in fs}),
                "primary_cwes": len({f["primary_cwe"] for f in fs}),
                "variants": dict(Counter(v for f in fs for v in f["variants"]))}
    built = [f for f in families if f.get("status") == "built"]
    return {
        "version": common.VERSION,
        "families_attempted": len(families),
        "families_built": len(built), "families_rejected": len(families) - len(built),
        "rejections": dict(Counter(f.get("reason") for f in families if f.get("status") != "built").most_common(20)),
        "built_by_tier": dict(Counter(f["tier"] for f in built)),
        "kept": fam_counts(kept),
        "approved": fam_counts([f for f in kept if f["rights"]["pool"] == "approved"]),
        "rights_pending": fam_counts([f for f in kept if f["rights"]["pool"] != "approved"]),
        "records": {pool: dict(Counter(f"{r['split']}:{r['task']}" for r in recs)) for pool, recs in pools.items()},
        "selection": dict(Counter(d.split(":")[0] for d in decisions.values())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v8.assemble")
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--check", action="store_true", help="verify a rebuild against the committed manifest")
    args = parser.parse_args(argv)
    print(json.dumps(build(check=args.check), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
