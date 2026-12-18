"""Unbuilt Go vulndb candidates: REVIEWED reports with symbols and an explicit fix commit, routed by the split rules.

From the pinned golang/vulndb (sentinel.garden.x1.common.PINS) every non-withdrawn report is a candidate when:
- `review_status` is REVIEWED (the Go security team reviewed versions, packages and symbols);
- its packages name `symbols` (never `derived_symbols`, which tooling computes from them);
- it links at least one GitHub fix *commit* (a pull request or release link is not a commit);
- none of its ids (GO, CVE, GHSA) is already a Garden family or a Garden v6 record.

Routing (configs/garden/split_policy.yaml, the same rules as every Garden split):
1. `excluded_holdout_or_validation_bucket`: the repository hashes into the holdout or validation bucket; it is never
   fetched.
2. `post_cutoff_eval_quarantine_only`: a fix commit is on or after the temporal cutoff (2026-07-01T00:00:00Z):
   usable only for post-cutoff evaluation or quarantine, never for training.
3. `blocked_eval_or_cohort_overlap`: any match in a binding bucket of the master identity index, including a soft
   repository overlap with the sealed temporal cohort or the temporal quarantine (new intake is held to the
   stricter rule). `reserved_for_evaluation_pending_owner`: matches only the proposed v2 evaluation pool or its
   reserved repositories, which bind once the owner adopts the reservation: the owner decides.
4. `train_candidate_pending_rights`: everything else; the repository's rights status is recorded (approved,
   pending the owner's review, or blocked by the owner). Nothing is built here: building needs symbol-guided
   localization and the owner's rights decision.
`commit_unavailable` marks a train-bucket candidate whose fix commit could not be fetched (its date is unknown).

    python -m sentinel.garden.x1.vulndb_candidates build | verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from sentinel.garden.x1 import common, vulndb

VERSION = "garden-x1-vulndb-candidates-1"
OUTPUT = f"{common.DATA}/vulndb_candidates.json"
GIT_CACHE = "runs/garden_x1/git"
SPLIT_POLICY = "configs/garden/split_policy.yaml"
ROUTES = ("train_candidate_pending_rights", "post_cutoff_eval_quarantine_only", "excluded_holdout_or_validation_bucket",
          "blocked_eval_or_cohort_overlap", "reserved_for_evaluation_pending_owner", "commit_unavailable")
_COMMIT = re.compile(r"^https://github\.com/([^/\s]+/[^/\s]+)/commit/([0-9a-f]{40})/?$")


def report_ids(report: dict[str, Any]) -> list[str]:
    cna = (report.get("cve_metadata") or {}).get("id")
    return sorted({report["id"], *(report.get("cves") or []), *(report.get("ghsas") or []), *([cna] if cna else [])})


def fix_commits(report: dict[str, Any]) -> tuple[str | None, list[str]]:
    """The repository of the first GitHub fix-commit link and every fix commit in that repository."""
    pairs = [m.groups() for u in vulndb._fix_links(report) if (m := _COMMIT.match(u.strip()))]
    if not pairs:
        return None, []
    repo = pairs[0][0].lower()
    return repo, sorted({sha for r, sha in pairs if r.lower() == repo})


def built_ids(root: Path) -> set[str]:
    """Advisory ids that are already Garden families (v8 register, v8.1 intake on this host) or Garden v6 records."""
    ids: set[str] = set()
    for f in common.v8_families(root).values():
        ids |= {a.upper() for a in (f.get("advisories") or []) + (f.get("cves") or [])}
    intake = root / "runs/garden_v81/intake/families"
    for path in sorted(intake.glob("*.json")) if intake.is_dir() else []:
        f = json.loads(path.read_text(encoding="utf-8"))
        ids |= {a.upper() for a in (f.get("advisories") or []) + (f.get("cves") or [])}
    with open(root / "data/garden/seed_v6/manifest.jsonl", encoding="utf-8") as handle:
        for line in handle:
            p = json.loads(line)["provenance"]
            ids |= {a.upper() for a in [p.get("advisory_id"), *(p.get("aliases") or [])] if a}
    return ids


def select(reports: dict[str, dict[str, Any]], built: set[str]) -> tuple[list[dict[str, Any]], Counter]:
    reasons, out = Counter(), []
    for rid in sorted(reports):
        report = reports[rid]
        if report.get("review_status") != "REVIEWED":
            reasons["not_reviewed"] += 1
            continue
        symbols = vulndb._symbols(report)
        if not symbols:
            reasons["no_symbols"] += 1
            continue
        repo, commits = fix_commits(report)
        if not commits:
            reasons["no_fix_commit_link"] += 1
            continue
        ids = report_ids(report)
        if {i.upper() for i in ids} & built:
            reasons["already_built"] += 1
            continue
        out.append({"report": rid, "ids": ids, "repository": repo, "fix_commits": commits, "symbols": sorted(set(symbols))})
    return out, reasons


def route(candidate: dict[str, Any], *, bucket: str, committed: dict[str, str] | None, cutoff: str,
          matches: dict[str, list[str]], rights: str, non_binding: frozenset[str] = frozenset()) -> str:
    from sentinel.garden import split

    if bucket != "train":
        return "excluded_holdout_or_validation_bucket"
    if committed is None:
        return "commit_unavailable"
    if any(split.parse_time(t) >= split.parse_time(cutoff) for t in committed.values()):
        return "post_cutoff_eval_quarantine_only"
    if matches and set(matches) <= non_binding:
        return "reserved_for_evaluation_pending_owner"
    if matches:
        return "blocked_eval_or_cohort_overlap"
    return "train_candidate_pending_rights"


def commit_dates(root: Path, candidates: list[dict[str, Any]], workers: int = 6,
                 fetch: Callable | None = None) -> dict[str, dict[str, str] | None]:
    """report -> {commit: committer date} for the train-bucket candidates (a shallow fetch of each fix commit)."""
    from sentinel.garden.gitsource import GitError, UpstreamRepo

    cache = root / GIT_CACHE
    fetch = fetch or (lambda key: UpstreamRepo(cache, f"https://github.com/{key}.git", key))

    def one(candidate: dict[str, Any]) -> tuple[str, dict[str, str] | None]:
        try:
            repo = fetch(candidate["repository"])
            return candidate["report"], {sha: repo.ensure_commit(sha).committed_at for sha in candidate["fix_commits"]}
        except (GitError, OSError, ValueError):
            return candidate["report"], None

    by_repo: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_repo.setdefault(c["repository"], []).append(c)
    out: dict[str, dict[str, str] | None] = {}

    def repo_batch(group: list[dict[str, Any]]) -> list[tuple[str, dict[str, str] | None]]:
        return [one(c) for c in group]  # one repository's commits in one worker (no concurrent use of a cache dir)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for results in pool.map(repo_batch, [by_repo[k] for k in sorted(by_repo)]):
            out.update(dict(results))
    return out


def build(root: Path, fetch: Callable | None = None, workers: int = 6) -> dict[str, Any]:
    from sentinel.garden import split
    from sentinel.garden.v82 import detection_repair, identity_index

    source = common.pinned_source(root, "vulndb")
    reports, _ = vulndb.load_reports(source)
    settings = split.load_split_policy(root / SPLIT_POLICY)
    candidates, reasons = select(reports, built_ids(root))
    index = identity_index.build(root)
    approvals = detection_repair.approvals(root)
    buckets = {c["report"]: split.repository_bucket(c["repository"], settings) for c in candidates}
    dates = commit_dates(root, [c for c in candidates if buckets[c["report"]] == "train"], workers, fetch)
    non_binding = frozenset(name for name, b in index.items() if not b["binding"])
    out = {}
    for c in candidates:
        approval = approvals.get(c["repository"])
        rights = ("blocked_by_owner" if (approval or {}).get("decision") == "blocked" else
                  "approved_repository" if approval else "pending_owner_review")
        matches = identity_index.hits(index, repository=c["repository"], advisories=c["ids"], commits=c["fix_commits"],
                                      soft=True)
        committed = dates.get(c["report"])
        out[c["report"]] = {**{k: c[k] for k in ("ids", "repository", "fix_commits", "symbols")},
                            "bucket": buckets[c["report"]], "fix_committed_at": committed, "rights": rights,
                            "bucket_matches": matches,
                            "route": route(c, bucket=buckets[c["report"]], committed=committed,
                                           cutoff=settings.temporal_cutoff, matches=matches, rights=rights,
                                           non_binding=non_binding)}
    routes = Counter(e["route"] for e in out.values())
    train = [e for e in out.values() if e["route"] == "train_candidate_pending_rights"]
    return {
        "version": VERSION, "vulndb_commit": common.PINS["vulndb"][1], "temporal_cutoff": settings.temporal_cutoff,
        "identity_index": identity_index.VERSION,
        "inputs_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                          for p in (SPLIT_POLICY, "data/garden/v8/families.jsonl", "data/garden/seed_v6/manifest.jsonl",
                                    *detection_repair.APPROVALS)},
        "summary": {"reports": len(reports), "not_candidates": dict(sorted(reasons.items())), "candidates": len(out),
                    "by_route": {r: routes.get(r, 0) for r in ROUTES},
                    "train_candidates_by_rights": dict(sorted(Counter(e["rights"] for e in train).items())),
                    "train_candidate_repositories": len({e["repository"] for e in train})},
        "candidates": out,
        "note": "candidates only: nothing is built or trained; a train candidate still needs symbol-guided "
                "localization, the isolated verifier and the owner's rights decision",
    }


def main(argv: list[str] | None = None) -> int:
    from sentinel.train.config import PROJECT_ROOT

    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.x1.vulndb_candidates")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    blob = (json.dumps(build(PROJECT_ROOT, workers=args.workers), indent=1, sort_keys=True) + "\n").encode("utf-8")
    path = PROJECT_ROOT / OUTPUT
    if args.command == "verify":
        same = path.is_file() and path.read_bytes() == blob
        print("vulndb candidates reproduced" if same else "vulndb candidates differ", file=sys.stdout if same else sys.stderr)
        return 0 if same else 1
    path.write_bytes(blob)
    print(json.dumps(json.loads(blob)["summary"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
