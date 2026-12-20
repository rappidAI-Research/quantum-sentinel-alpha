"""SVEN's manually curated Python security fixes as review-area detection records (never training-approved here).

Source: eth-sri/sven at its pin, `data_train_val/{train,val}/cwe-*.jsonl` (MIT; He & Vechev, CCS 2023, § 4: the
authors "perform manual inspection on the commits [of CrossVul, Big-Vul and VUDENC] ... our inspection extracts
code pairs that are true security fixes"). Only the Python pairs are read (CWE-22, -78, -79, -89). SVEN's
license covers its compilation, not the upstream code, so every repository still needs the owner's approval.

Per pair, in order (the first reason that applies excludes it; every reason is recorded):
1. the commit link names a GitHub repository and a full commit;
2. the repository's frozen split bucket is train or validation (holdout repositories are never fetched);
3. the owner has not blocked the repository, and neither the repository nor the commit is reserved for evaluation
   (frozen v8 evaluation families, the ESS pilot, the v8.1 cohort pools and the evaluation reservation);
4. the fix commit is not already a Garden v8/v8.1 family (registers may abbreviate SHAs: prefix match);
5. the upstream commit and its parent are fetched, the commit predates the temporal cutoff, and the file is
   changed by it;
6. the function SVEN names, read from the parent and from the commit, equals SVEN's copy (line endings and
   trailing spaces aside): the record's code comes from upstream, and SVEN's copy is only the check;
7. 3-150 lines; the versions differ after blanking comment-only lines that differ (they narrate the fix); no
   advisory identifier in the code;
8. no near-duplicate (token-shingle Jaccard >= 0.85) of a curated v8.2 record or of an earlier SVEN pair.

A pair that passes yields two detection records in the v8 export contract, function only (`A_isolated`): the
vulnerable version (`finding`, SVEN's CWE, the lines the fix replaces) and the corrected version (`no_finding`).
Tier: C, as Garden defines it (neither execution nor mechanism evidence was computed). The actual evidence level is
recorded separately: record-level manual curation by a third party, re-traced to the upstream commit, not re-checked
by a person here. No semantic analysis is generated.
"""

from __future__ import annotations

import difflib
import glob
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from sentinel.eval import prompt
from sentinel.garden import code as garden_code
from sentinel.garden import licenses, split
from sentinel.garden.gitsource import GitError, UpstreamRepo
from sentinel.garden.v8 import assemble, semantic
from sentinel.garden.x1 import common

VERSION = "garden-x1-sven-review-1"
DATASET = "sentinel-garden-x1-review"
REVIEW = f"{common.DATA}/sven_review.json"
MANIFEST = f"{common.DATA}/review_manifest.json"
REVIEW_DIR = f"{common.RUNS}/review"
MIN_LINES, MAX_LINES, NEAR = 3, 150, 0.85
SOURCE = "sven-python"
_LINK = re.compile(r"^(?:https?://)?github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/commit/([0-9a-f]{40})$")
_LANGUAGE = {"python": "Python"}


def _norm(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n")).strip("\n")


def pairs(sven: Path) -> list[dict[str, Any]]:
    out = []
    for split_name in ("train", "val"):
        for path in sorted(glob.glob(str(sven / "data_train_val" / split_name / "cwe-*.jsonl"))):
            with open(path, encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    row = json.loads(line)
                    if row["file_name"].endswith(".py"):
                        out.append({**row, "sven_id": f"{split_name}/{Path(path).name}#{index}"})
    return out


def _code_lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.split("\n") if line.strip()]


def _cwe(vul_type: str) -> str:
    return f"CWE-{int(vul_type.split('-')[1])}"


def _function_text(source: str, name: str, expected: str) -> str | None:
    """The function `name` in `source` whose text equals `expected` (with or without its decorators)."""
    lines = source.replace("\r\n", "\n").split("\n")
    for fn in garden_code.find_functions("python", source):
        if fn.name != name:
            continue
        body = lines[fn.start - 1:fn.end]
        starts = [0] + [i for i, line in enumerate(body) if line.lstrip().startswith(("def ", "async def "))][:1]
        for start in starts:
            text = "\n".join(body[start:])
            if _norm(text) == _norm(expected):
                return _norm(text)
    return None


def _spans(before: str, after: str) -> tuple[list[int], list[int]] | None:
    a, b = before.split("\n"), after.split("\n")
    old, new = set(), set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        old |= set(range(i1 + 1, i2 + 1)) if i2 > i1 else {min(max(i1 + 1, 1), len(a))}
        new |= set(range(j1 + 1, j2 + 1)) if j2 > j1 else {min(max(j1 + 1, 1), len(b))}
    if not old:
        return None
    return [min(old), max(old)], [min(new), max(new)]


def _where(span: list[int]) -> str:
    return f"line {span[0]}" if span[0] == span[1] else f"lines {span[0]}-{span[1]}"


def records(family_id: str, split_name: str, path: str, cwe: str, cwe_name: str | None,
            before: str, after: str, spans: tuple[list[int], list[int]]) -> list[dict[str, Any]]:
    weakness = cwe_name or "the weakness"
    out = []
    for variant, decision, code, span, text in (
            ("vulnerable", "finding", before, spans[0], f"The code in {_where(spans[0])} lacks an effective safeguard "
                                                        f"against {weakness}."),
            ("corrected", "no_finding", after, spans[1], f"The code in {_where(spans[1])} handles the relevant input "
                                                         "safely within the supplied scope.")):
        messages = prompt.build_messages({"language": _LANGUAGE["python"], "file": path, "context": None, "code": code})
        out.append({
            "record_id": f"{family_id}:{variant}:A_isolated", "family_id": family_id,
            "pair_id": f"{family_id}:A_isolated", "task": "detection", "tier": "C", "split": split_name,
            "language": "python", "variant": variant, "decision": decision,
            "weight": semantic.TIER_WEIGHTS["C"], "source": SOURCE,
            "messages": messages + [{"role": "assistant", "content": semantic.target(decision, cwe, span, text)}],
            "control_target": semantic.target(decision, cwe, span, semantic.control_evidence(decision))})
    return out


class Context:
    """Everything a pair is checked against, read once."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.settings = split.load_split_policy(root / "configs/garden/split_policy.yaml")
        self.approvals: dict[str, dict[str, Any]] = {}
        self.blocked: set[str] = set()  # an owner's block overrides any approval
        for name in ("data/garden/approvals.yaml", "data/garden/v81/approvals_v81.yaml"):
            with open(root / name, encoding="utf-8") as handle:
                for entry in yaml.safe_load(handle)["repositories"]:
                    if entry.get("decision") == "approved_for_training":
                        self.approvals[entry["repository_key"].lower()] = entry
                    elif entry.get("decision") == "blocked":
                        self.blocked.add(entry["repository_key"].lower())
        for key in self.blocked:
            self.approvals.pop(key, None)
        v8 = common.v8_families(root)
        self.garden_commits = {c for f in v8.values() for c in f.get("fix_commits") or []}
        for p in sorted(glob.glob(str(root / "runs/garden_v81/intake/families/*.json"))):
            with open(p, encoding="utf-8") as handle:
                self.garden_commits |= set(json.load(handle).get("fix_commits") or [])
        self.v6_commits = set()
        with open(root / "data/garden/seed_v6/candidates.jsonl", encoding="utf-8") as handle:
            for line in handle:
                fix = json.loads(line).get("fix_commit")
                sha = fix.get("sha") if isinstance(fix, dict) else fix
                if isinstance(sha, str):
                    self.v6_commits.add(sha)
        self.eval_repositories, self.eval_commits = evaluation_identifiers(root, v8)
        self.garden_shingles = [assemble._shingles("python", r["messages"][1]["content"].split("Code:\n", 1)[-1])
                                for r in common.export_rows(root) if r["task"] == "detection" and r["language"] == "python"]
        from sentinel.garden.v8 import factory

        self.cwe_names = factory.mitre_cwe_names()


def _known(sha: str, commits: set[str]) -> bool:
    """Registers keep abbreviated SHAs too (10+ hex digits): match by prefix."""
    return any(sha.startswith(c) for c in commits)


def _commit_ids(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    out = []
    for item in items:
        sha = item.get("sha") or item.get("commit") if isinstance(item, dict) else item
        if isinstance(item, (list, tuple)):
            sha = item[-1]
        if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{7,40}", sha):
            out.append(sha)
    return out


def evaluation_identifiers(root: Path, v8: dict[str, dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Repositories and fix commits reserved for evaluation; read only to exclude, never to select. The frozen v8
    evaluation families, the ESS pilot, both v8.1 cohort pools and the owner's evaluation reservation (the identifiers
    `sentinel.garden.v81.intake.discover` also keeps out of training). Missing files fail closed."""
    repos: set[str] = set()
    commits: set[str] = set()
    with open(root / "data/garden/v8/eval_families.json", encoding="utf-8") as handle:
        for fid in json.load(handle)["families"]:
            if fid in v8:
                repos.add(v8[fid]["repository_key"].lower())
                commits.update(v8[fid].get("fix_commits") or [])
    with open(root / "data/ess/pilot_v1/exclusions.json", encoding="utf-8") as handle:
        pilot = json.load(handle)
    repos.update(r.lower() for r in pilot.get("repositories", []))
    commits.update(_commit_ids(pilot.get("fix_commits", [])))
    for pool in ("data/garden/v81/cohorts/pool.json", "data/garden/v81/cohorts_v2/pool.json"):
        with open(root / pool, encoding="utf-8") as handle:
            for c in json.load(handle)["candidates"]:
                repos.add(c["repository_key"].lower())
                commits.update(_commit_ids(c.get("commits") or []))
    reservation = root / "data/garden/v81/cohorts_v2/reservation.json"
    if reservation.is_file():
        repos.update(r.lower() for r in json.loads(reservation.read_text(encoding="utf-8")).get("repositories", []))
    return repos, commits


def _rights(repo: UpstreamRepo, key: str, sha: str, approvals: dict[str, dict[str, Any]]) -> tuple[str, str]:
    files = repo.root_license_files(sha)
    detected = licenses.detect({f.path: f.text for f in files})
    entry = approvals.get(key)
    if entry is None:
        return f"rights_pending:{detected.category}", detected.spdx
    bound = any(f.path == entry["license_file"] and f.sha256 == entry["license_file_sha256"] for f in files)
    return ("approved_license_bound" if bound else "approval_license_mismatch"), detected.spdx


def check(item: dict[str, Any], ctx: Context, fetch) -> dict[str, Any]:
    """One pair -> its review entry (with the rendered code when it passes the checks before deduplication)."""
    entry: dict[str, Any] = {"sven_id": item["sven_id"], "function": item["func_name"], "path": item["file_name"],
                             "cwe": _cwe(item["vul_type"]), "status": "excluded", "reasons": [], "blockers": []}
    link = _LINK.match(item["commit_link"].strip())
    if not link:
        entry["reasons"].append("no_github_commit_link")
        return entry
    key, sha = link.group(1).lower(), link.group(2)
    entry.update(repository=key, commit=sha,
                 family_id="gx1-sven-" + hashlib.sha256(f"{key}|{sha}|{item['file_name']}|{item['func_name']}".encode()).hexdigest()[:16])
    bucket = split.repository_bucket(key, ctx.settings)
    entry["bucket"] = bucket
    if bucket not in ("train", "validation"):
        entry["reasons"].append(f"split_bucket:{bucket}")  # never fetched
        return entry
    if key in ctx.blocked:
        entry["reasons"].append("repository_blocked_by_owner")
        return entry
    if key in ctx.eval_repositories:
        entry["reasons"].append("evaluation_repository")
        return entry
    if _known(sha, ctx.eval_commits):
        entry["reasons"].append("evaluation_commit")
        return entry
    if _known(sha, ctx.garden_commits):
        entry["reasons"].append("fix_commit_already_garden_family")
        return entry
    try:
        repo = fetch(key)
        info = repo.ensure_commit(sha)
        if len(info.parents) != 1:
            entry["reasons"].append("not_a_single_parent_commit")
            return entry
        if split.parse_time(info.committed_at) >= split.parse_time(ctx.settings.temporal_cutoff):
            entry["reasons"].append("after_temporal_cutoff")
            return entry
        changed = {path for status, path in repo.changed_files(info.parents[0], sha) if status == "M"}
        if item["file_name"] not in changed:
            entry["reasons"].append("file_not_modified_by_commit")
            return entry
        before = _function_text(repo.text(info.parents[0], item["file_name"]), item["func_name"], item["func_src_before"])
        after = _function_text(repo.text(sha, item["file_name"]), item["func_name"], item["func_src_after"])
        rights, spdx = _rights(repo, key, sha, ctx.approvals)
    except GitError:
        entry["reasons"].append("upstream_unavailable")
        return entry
    if before is None or after is None:
        entry["reasons"].append("upstream_differs_from_source_copy")
        return entry
    entry["code_sha256"] = {"vulnerable": hashlib.sha256(before.encode()).hexdigest(),
                            "corrected": hashlib.sha256(after.encode()).hexdigest()}
    entry["license"] = spdx
    size = max(len(before.split("\n")), len(after.split("\n")))
    if not MIN_LINES <= size <= MAX_LINES:
        entry["reasons"].append("function_length")
        return entry
    before, _ = semantic.blank_changed_comments("python", before, after)
    after, _ = semantic.blank_changed_comments("python", after, before)
    spans = _spans(before, after)
    if spans is None or _code_lines(before) == _code_lines(after):  # e.g. a fix that only adds a comment
        entry["reasons"].append("no_code_change_after_blanking_comments")
        return entry
    if assemble._ADVISORY.search(before) or assemble._ADVISORY.search(after):
        entry["reasons"].append("advisory_identifier_in_code")
        return entry
    entry["blockers"] = ["source_not_owner_approved"] + ([] if rights == "approved_license_bound" else [rights])
    if _known(sha, ctx.v6_commits):
        entry["blockers"].append("garden_v6_candidate_overlap")
    entry["_code"] = (before, after, spans)
    return entry


def build(root: Path, fetch=None) -> dict[str, bytes]:
    """The review record, the review manifest and the review-area files, byte for byte."""
    sven = common.pinned_source(root, "sven")
    ctx = Context(root)
    cache = root / common.RUNS / "git"
    fetch = fetch or (lambda key: UpstreamRepo(cache, f"https://github.com/{key}.git", key))
    entries = [check(item, ctx, fetch) for item in pairs(sven)]
    kept_shingles: list[tuple[str, set[int]]] = []
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    seen_families: set[str] = set()
    for entry in sorted(entries, key=lambda e: e["sven_id"]):
        code = entry.pop("_code", None)
        if code is None:
            continue
        before, after, spans = code
        if entry["family_id"] in seen_families:
            entry["reasons"].append("duplicate_within_source")
            continue
        shingles = assemble._shingles("python", before)
        if any(garden_code.jaccard(shingles, g) >= NEAR for g in ctx.garden_shingles):
            entry["reasons"].append("near_duplicate_of_curated_v82")
            continue
        if any(garden_code.jaccard(shingles, s) >= NEAR for _, s in kept_shingles):
            entry["reasons"].append("near_duplicate_within_source")
            continue
        seen_families.add(entry["family_id"])
        kept_shingles.append((entry["family_id"], shingles))
        made = records(entry["family_id"], entry["bucket"], entry["path"], entry["cwe"], ctx.cwe_names.get(entry["cwe"]),
                       before, after, spans)
        rows[entry["bucket"]] += made
        entry["status"] = "review"
        entry["records"] = {r["record_id"]: None for r in made}
    from sentinel.train import garden_v8

    blobs: dict[str, bytes] = {}
    manifest: dict[str, Any] = {"version": VERSION, "dataset": DATASET, "status": "review_only_not_training_approved",
                                "sources": {name: pin for name, (_, pin) in common.PINS.items()}, "files": {},
                                "records": {}}
    line_of: dict[str, str] = {}
    for split_name in ("train", "validation"):
        ordered = sorted(rows[split_name], key=lambda r: r["record_id"])
        garden_v8.validate_records(ordered, split_name)
        lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in ordered]
        raw = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
        blobs[f"{split_name}.jsonl"] = raw
        manifest["files"][f"{split_name}.jsonl"] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(lines)}
        for r, line in zip(ordered, lines):
            line_of[r["record_id"]] = manifest["records"][r["record_id"]] = hashlib.sha256(line.encode("utf-8")).hexdigest()
    for entry in entries:
        if "records" in entry:
            entry["records"] = {rid: line_of[rid] for rid in entry["records"]}
    reasons = Counter(e["reasons"][0] for e in entries if e["status"] == "excluded")
    blockers = Counter(b for e in entries if e["status"] == "review" for b in e["blockers"])
    review = {
        "version": VERSION, "sven_commit": common.PINS["sven"][1], "pairs": sorted(entries, key=lambda e: e["sven_id"]),
        "summary": {"python_pairs": len(entries), "review_pairs": sum(e["status"] == "review" for e in entries),
                    "review_records": {s: len(rows[s]) for s in rows},
                    "excluded_by_first_reason": dict(sorted(reasons.items())),
                    "review_blockers": dict(sorted(blockers.items())),
                    "training_approved": 0},
        "evidence_level": ("record-level manual curation by the SVEN authors (third party, CCS 2023), re-traced to the "
                           "upstream commit; not re-checked by a person here. Tier C by Garden's definitions."),
    }
    blobs["sven_review.json"] = common.dump(review)
    blobs["review_manifest.json"] = common.dump(manifest)
    return blobs
