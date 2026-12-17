"""Supporting evidence for the curated v8.2 Go families from the Go vulnerability database (golang/vulndb).

A REVIEWED vulndb report is one for which the Go security team "made a good faith effort to determine correct
affected versions, packages, and symbols" (doc/format.md). Its `symbols` name the vulnerable functions; its
`derived_symbols` are computed by tooling from them and are not used here.

What a match does and does not show:
- It is per family: the report's symbols name the function the family's records are built from. It supports the
  `finding` record of the vulnerable version; it says nothing about the abstention item, and for the corrected
  version only that the advisory's property is fixed.
- It is not fully independent of Garden's own localization: `vulnreport symbols` may propose "functions that were
  present in the parent commit and were changed by the patch" (doc/triage.md), the same rule Garden uses. The
  human review is the independent part. So it is recorded as supporting evidence, never as verification, and no
  tier changes.
- A reviewed report whose symbols do not name the target is not a contradiction: reports often list an exported
  entry point instead of the changed helper. Such families are listed for review, nothing more.
"""

from __future__ import annotations

import glob
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from sentinel.garden.x1 import common

VERSION = "garden-x1-vulndb-evidence-1"
OUTPUT = f"{common.DATA}/vulndb_evidence.json"
CLASSES = ("reviewed_symbol_names_target", "reviewed_symbol_names_target_other_fix_link",
           "reviewed_symbols_name_other_functions", "reviewed_without_symbols", "unreviewed", "no_report")


def load_reports(vulndb: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    reports: dict[str, dict[str, Any]] = {}
    alias: dict[str, list[str]] = {}
    for path in sorted(glob.glob(str(vulndb / "data/reports/GO-*.yaml"))):
        with open(path, encoding="utf-8") as handle:
            d = yaml.safe_load(handle)
        if d.get("withdrawn"):  # retracted by the Go team: no evidence
            continue
        reports[d["id"]] = d
        cna = (d.get("cve_metadata") or {}).get("id")  # Go CNA-assigned CVEs live only here
        for a in sorted(set(d.get("cves") or []) | set(d.get("ghsas") or []) | ({cna} if cna else set())):
            alias.setdefault(a, []).append(d["id"])
    return reports, alias


def _symbols(report: dict[str, Any]) -> list[str]:
    return [s for m in report.get("modules") or [] for p in m.get("packages") or [] for s in (p.get("symbols") or [])]


def _fix_links(report: dict[str, Any]) -> list[str]:
    return ([r["fix"] for r in report.get("references") or [] if "fix" in r]
            + [u for m in report.get("modules") or [] for u in (m.get("fix_links") or [])])


def names_target(symbols: list[str], name: str | None, owner: str | None) -> bool:
    """vulndb's `F` (a function) or `T.F` (a method of T) against Garden's target: a function matches only `F`,
    a method of `owner` only `owner.F`; a shared name with another receiver is a different function."""
    if not name:
        return False
    want = [name] if owner is None else [str(owner).lstrip("*"), name]
    return any([part.lstrip("*") for part in symbol.split(".")] == want for symbol in symbols)


def classify(report: dict[str, Any] | None, family: dict[str, Any]) -> tuple[str, bool]:
    """The family's class against one report, and whether the report lists the family's fix commit."""
    if report is None:
        return "no_report", False
    commits = [c[:12] for c in family.get("fix_commits") or []]
    fix_listed = any(c in link for link in _fix_links(report) for c in commits)
    if report.get("review_status") != "REVIEWED":
        return "unreviewed", fix_listed
    symbols = _symbols(report)
    if not symbols:
        return "reviewed_without_symbols", fix_listed
    unit = (family.get("target") or {}).get("vulnerable_unit") or {}
    if names_target(symbols, unit.get("name"), unit.get("owner")):
        return ("reviewed_symbol_names_target" if fix_listed else "reviewed_symbol_names_target_other_fix_link"), fix_listed
    return "reviewed_symbols_name_other_functions", fix_listed


def evidence(root: Path) -> dict[str, Any]:
    vulndb = common.pinned_source(root, "vulndb")
    reports, alias = load_reports(vulndb)
    v8 = common.v8_families(root)
    rows = common.export_rows(root)
    findings = Counter(r["family_id"] for r in rows if r["task"] == "detection" and r["decision"] == "finding")
    families: dict[str, Any] = {}
    for fid in sorted({r["family_id"] for r in rows}):
        meta = common.family_meta(root, fid, v8)
        if meta is None:
            raise common.X1Error(f"{fid}: family metadata not found (v8 register or v8.1 intake)")
        if meta.get("language") != "go":
            continue
        ids = sorted({g for a in set(meta.get("advisories") or []) | set(meta.get("cves") or []) for g in alias.get(a, [])})
        rank = {c: i for i, c in enumerate(CLASSES)}
        best = min(((classify(reports[g], meta), g) for g in ids), key=lambda t: (rank[t[0][0]], t[1]),
                   default=(classify(None, meta), None))
        (cls, fix_listed), report = best
        families[fid] = {"class": cls, "report": report, "fix_commit_listed": fix_listed,
                         "finding_records": findings[fid]}
    by_class = Counter(e["class"] for e in families.values())
    records = Counter()
    for e in families.values():
        records[e["class"]] += e["finding_records"]
    manifest = root / common.V82_MANIFEST
    return {
        "version": VERSION, "vulndb_commit": common.PINS["vulndb"][1],
        "v82_export_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "families": families,
        "summary": {"go_families": len(families), "families_by_class": dict(sorted(by_class.items())),
                    "finding_records_by_class": dict(sorted(records.items()))},
        "evidence_level": ("supporting, per family: the reviewed symbols name the target function of the vulnerable "
                           "version. Not verification (the symbols may come from the same changed-function rule); "
                           "no tier or record changes."),
    }


SYMBOL_REVIEW = "data/garden/v82/symbol_review.json"


def symbol_review(root: Path) -> dict[str, Any]:
    """Every family of the frozen Beta-2 export whose Go vulndb REVIEWED report names its target function as a
    vulnerable symbol and lists its fix commit: the input of curation profile r3 (sentinel.garden.v82.curate)."""
    vulndb = common.pinned_source(root, "vulndb")
    reports, alias = load_reports(vulndb)
    v8 = common.v8_families(root)
    rank = {c: i for i, c in enumerate(CLASSES)}
    families: dict[str, Any] = {}
    for fid in sorted({r["family_id"] for r in common.export_rows(root, "runs/garden_v81/export")}):
        meta = common.family_meta(root, fid, v8)
        if meta is None:
            raise common.X1Error(f"{fid}: family metadata not found (v8 register or v8.1 intake)")
        if meta.get("language") != "go":
            continue
        ids = sorted({g for a in set(meta.get("advisories") or []) | set(meta.get("cves") or []) for g in alias.get(a, [])})
        if not ids:
            continue
        (cls, _), report = min(((classify(reports[g], meta), g) for g in ids), key=lambda t: (rank[t[0][0]], t[1]))
        if cls == "reviewed_symbol_names_target":
            families[fid] = {"report": report, "class": cls}
    return {"version": "garden-v82-symbol-review-1", "vulndb_commit": common.PINS["vulndb"][1],
            "rule": ("the Go security team's REVIEWED report names the family's target function among its vulnerable "
                     "symbols and lists its fix commit; derived symbols never count"),
            "families": families}
