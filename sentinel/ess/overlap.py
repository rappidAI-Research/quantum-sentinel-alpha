"""Leakage screen of pilot candidates against every committed Garden dataset.

Only non-content identifiers are read: repository keys, advisory and CVE identifiers, commit
hashes and content hashes, together with each record's split role and approval status. The
committed Garden files hold no upstream code (protected splits included), so this screen never
reads protected evaluation inputs.

Two levels:

- **Dataset records** (manifests v1-v6, the E2+ authored records and the external benchmark list)
  decide exclusion: a candidate whose CVE/advisory, fix or excerpt commit, or snippet hash appears
  in any record is excluded, whatever the record's split. The candidate's repository decides its
  tier: 1 never in a Garden record, 2 in Garden records none of which was trained on, 3 other
  advisories of the repository were in the approved E2/Q1 training data.
- **Everything else** under data/garden (candidate lists, review queues, reports) is pattern
  scanned. A hit there is a reported flag, not an exclusion: those advisories never became
  training or evaluation records.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from sentinel.eval.io import PROJECT_ROOT

GARDEN = PROJECT_ROOT / "data" / "garden"
TRAINED_STATUS = "training_approved"
_GITHUB = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
_CVE = re.compile(r"\bCVE-\d{4}-\d{4,}\b")
_GHSA = re.compile(r"\bGHSA-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4}\b")
_HEX40 = re.compile(r"\b[0-9a-f]{40}\b")
_HEX64 = re.compile(r"\b[0-9a-f]{64}\b")
SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".md"}
TIERS = {1: "repository_never_in_garden_records", 2: "repository_in_untrained_garden_records",
         3: "repository_in_approved_training_data"}


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, str):
        yield value


def _ids(text: str) -> dict[str, set[str]]:
    repos = {f"{o}/{re.sub(r'[.]git$', '', n)}".lower() for o, n in _GITHUB.findall(text)}
    return {"repositories": repos, "advisories": set(_CVE.findall(text)) | {g.upper() for g in _GHSA.findall(text)},
            "commits": set(_HEX40.findall(text)), "hashes": set(_HEX64.findall(text))}


def _record_files(root: Path) -> list[Path]:
    files = sorted(root.glob("seed_v*/manifest.jsonl"))
    files += sorted((root / "e2plus").rglob("records.jsonl")) + sorted((root / "benchmarks").glob("*.jsonl"))
    return files


def _record_identity(record: dict[str, Any]) -> dict[str, Any]:
    prov = record.get("provenance") or {}
    found = _ids(" ".join(_strings(record)))
    repos = found["repositories"]
    for key in (prov.get("repository_key"), record.get("repository_key")):
        if isinstance(key, str) and "/" in key:
            repos.add(key.lower())
    return {"repositories": repos, "advisories": found["advisories"], "commits": found["commits"],
            "hashes": found["hashes"],
            "role": record.get("evaluation_role") or record.get("split") or record.get("benchmark") or "unknown",
            "status": (record.get("governance") or {}).get("approval_status", "n/a")}


def garden_index(root: Path = GARDEN) -> dict[str, Any]:
    digest = hashlib.sha256()
    records = defaultdict(lambda: defaultdict(set))  # kind -> identifier -> {(role, status)}
    record_files = _record_files(root)
    for path in record_files:
        digest.update(b"R" + path.relative_to(root).as_posix().encode() + hashlib.sha256(path.read_bytes()).digest())
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ident = _record_identity(json.loads(line))
            tag = (ident["role"], ident["status"])
            for kind in ("repositories", "advisories", "commits", "hashes"):
                for value in ident[kind]:
                    records[kind][value].add(tag)
    other = defaultdict(set)
    other_files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in SUFFIXES and p not in record_files)
    for path in other_files:
        raw = path.read_bytes()
        digest.update(b"O" + path.relative_to(root).as_posix().encode() + hashlib.sha256(raw).digest())
        for kind, values in _ids(raw.decode("utf-8", errors="replace")).items():
            other[kind] |= values
    names = {key.split("/", 1)[1]: key for key in records["repositories"]}
    return {"record_files": len(record_files), "other_files": len(other_files), "files_sha256": digest.hexdigest(),
            "records": records, "other": other, "repository_names": names}


def screen(case: dict[str, Any], index: dict[str, Any], normalized: list[str] | None = None) -> dict[str, Any]:
    records, other = index["records"], index["other"]
    key = case["repository_key"]
    reasons, roles = set(), set()
    if case["cve"] in records["advisories"]:
        reasons.add("cve_in_garden_records")
        roles |= {role for role, _ in records["advisories"][case["cve"]]}
    commits = set(case["fix_commits"]) | {t["commit"] for t in case["targets"]}
    for commit in commits:
        if len(commit) == 40 and commit in records["commits"]:
            reasons.add("commit_in_garden_records")
        elif len(commit) < 40 and any(c.startswith(commit) for c in records["commits"]):
            # a short prefix is ambiguous across repositories; only same-repository records count
            if key in records["repositories"]:
                reasons.add("commit_prefix_in_garden_records")
    hashes = {t["snippet_sha256"] for t in case["targets"]} | set(normalized or [])
    if hashes & set(records["hashes"]):
        reasons.add("code_hash_in_garden_records")
    name = key.split("/", 1)[1]
    if key not in records["repositories"] and name in index["repository_names"]:
        reasons.add("same_repository_name_in_garden_records")
    tags = records["repositories"].get(key, set())
    tier = 3 if any(status == TRAINED_STATUS for _, status in tags) else 2 if tags else 1
    flags = sorted({"repository_in_other_garden_files" for _ in [0] if key in other["repositories"]}
                   | {"cve_in_other_garden_files" for _ in [0] if case["cve"] in other["advisories"]})
    return {"excluded": bool(reasons), "reasons": sorted(reasons), "garden_roles": sorted(roles),
            "tier": tier, "tier_name": TIERS[tier], "flags": flags}


def summary(index: dict[str, Any]) -> dict[str, Any]:
    return {"record_files": index["record_files"], "other_files": index["other_files"],
            "files_sha256": index["files_sha256"],
            "record_identifiers": {k: len(v) for k, v in index["records"].items()},
            "other_identifiers": {k: len(v) for k, v in index["other"].items()}}
