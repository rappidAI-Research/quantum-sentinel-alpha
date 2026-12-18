"""The master identity index of every evaluation and cohort bucket in this repository, used only to exclude.

Each bucket holds identities, never content: repository keys, advisory ids (CVE, GHSA, GO, PYSEC and their
aliases), fix/vulnerable commit SHAs and, where the bucket is a set of Garden families, family ids. Sealed cohort
contents are never read: the cohort pools hold the candidates' identities in the clear (they exist to be excluded),
and the sealed commitments are salted hashes that this module does not open.

A repository match counts only in buckets partitioned by repository (the repository *is* the unit that must not
reach training: holdout and validation repository buckets, the repository-disjoint cohorts, reserved
repositories). In time-partitioned or item-level buckets (temporal quarantine, benchmarks, development items) a
repository may legitimately also hold older training fixes, so there only an advisory, commit or family match counts.

Buckets whose identity list is not committed in this repository (Vul4Py, CWEval) are listed as absent: nothing can
match them, and nothing from them is ever ingested (docs: hard exclusion list).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

VERSION = "garden-v82-identity-index-1"
V6_ROLES = {"development": True, "retired_development": True, "final_test": True, "previous_holdout": True,
            "temporal_quarantine": False, "external_benchmark": False}
ABSENT = {"vul4py": "no identity list is committed in this repository; never ingested",
          "cweval": "no identity list is committed in this repository; never ingested"}


def _empty(partitioned: bool, source: str) -> dict[str, Any]:
    return {"repositories": set(), "advisories": set(), "commits": set(), "families": set(),
            "repository_partitioned": partitioned, "source": source, "available": True}


def _add(bucket: dict[str, Any], *, repository: str | None = None, advisories: Iterable[str] = (),
         commits: Iterable[str] = (), family: str | None = None) -> None:
    if repository:
        bucket["repositories"].add(repository.lower())
    bucket["advisories"] |= {a.upper() for a in advisories if a}
    bucket["commits"] |= {c.lower() for c in commits if c}
    if family:
        bucket["families"].add(family)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build(root: Path) -> dict[str, dict[str, Any]]:
    """Every bucket with its identity sets (sets, for matching; `describe` gives a JSON summary)."""
    index: dict[str, dict[str, Any]] = {}
    v6 = root / "data/garden/seed_v6/manifest.jsonl"
    for role, partitioned in V6_ROLES.items():
        index[role] = _empty(partitioned, str(v6.relative_to(root)))
    for r in _jsonl(v6):
        if r["evaluation_role"] not in V6_ROLES:
            continue
        p = r["provenance"]
        _add(index[r["evaluation_role"]], repository=p.get("repository_key"),
             advisories=[p.get("advisory_id"), *(p.get("aliases") or [])],
             commits=[p.get("fixed_revision"), p.get("vulnerable_revision")])
    # Garden v8: the validation families and the frozen evaluation families (repository-bucketed)
    v8 = index["v8_validation"] = _empty(True, "data/garden/v8/families.jsonl split validation + eval_families.json")
    for f in _jsonl(root / "data/garden/v8/families.jsonl"):
        if f.get("split") == "validation":
            _add(v8, repository=f.get("repository_key"), advisories=[*(f.get("advisories") or []), *(f.get("cves") or [])],
                 commits=f.get("fix_commits") or [], family=f["family_id"])
    frozen = json.loads((root / "data/garden/v8/eval_families.json").read_text(encoding="utf-8"))
    _add(v8, advisories=frozen.get("advisories") or [])
    v8["families"] |= set(frozen.get("families") or [])
    # Garden v8.1: Beta-2 validation family ids (identities of v8.1 intake families live on the build host)
    v81 = index["v81_validation"] = _empty(True, "data/garden/v81/families.json validation")
    v81["families"] |= set(json.loads((root / "data/garden/v81/families.json").read_text(encoding="utf-8"))
                           .get("validation") or [])
    # sealed C1/C2 pools (identities in the clear; the commitments stay sealed) and the v2 cohort pool + reservation
    sealed = index["v81_sealed_cohorts"] = _empty(True, "data/garden/v81/cohorts/pool.json")
    for c in json.loads((root / "data/garden/v81/cohorts/pool.json").read_text(encoding="utf-8"))["candidates"]:
        _add(sealed, repository=c.get("repository_key") if c.get("cohort") == "repo_disjoint" else None,
             advisories=[c.get("advisory"), *(c.get("aliases") or [])], commits=c.get("commits") or [])
    pool_v2 = json.loads((root / "data/garden/v81/cohorts_v2/pool.json").read_text(encoding="utf-8"))
    cohorts_v2 = index["v81_cohorts_v2"] = _empty(True, "data/garden/v81/cohorts_v2/pool.json (+ reserved repositories)")
    for c in pool_v2["candidates"]:
        _add(cohorts_v2, advisories=[c.get("advisory"), *(c.get("aliases") or [])], commits=c.get("commits") or [])
    cohorts_v2["repositories"] |= {r.lower() for r in pool_v2.get("reserved_repositories") or []}
    # ESS pilot evaluation corpus and the OSSF CVE benchmark (item-level)
    ess = index["ess_pilot"] = _empty(False, "data/ess/pilot_v1/families.jsonl")
    for f in _jsonl(root / "data/ess/pilot_v1/families.jsonl"):
        _add(ess, advisories=[f.get("cve")], commits=f.get("fix_commits") or [], family=f.get("family_id"))
    ossf = index["eval_ossf_cve_benchmark"] = _empty(False, "data/garden/benchmarks/ossf_cve_benchmark.jsonl")
    for b in _jsonl(root / "data/garden/benchmarks/ossf_cve_benchmark.jsonl"):
        _add(ossf, advisories=[b.get("id"), *(b.get("aliases") or [])], commits=b.get("commits") or [])
    # the PatchEval source's own repository buckets outside train
    patcheval = index["patcheval_holdout_or_validation"] = _empty(True, "data/garden/v8/sources/patcheval_plan.json")
    for row in json.loads((root / "data/garden/v8/sources/patcheval_plan.json").read_text(encoding="utf-8"))["rows"]:
        if row.get("bucket") != "train":
            _add(patcheval, repository=row.get("repository_key"), advisories=[row.get("cve")], family=row.get("family_id"))
    for name, reason in ABSENT.items():
        index[name] = {**_empty(False, reason), "available": False}
    return index


def hits(index: dict[str, dict[str, Any]], *, repository: str | None = None, advisories: Iterable[str] = (),
         commits: Iterable[str] = (), family: str | None = None) -> dict[str, list[str]]:
    """bucket -> the kinds of identity that match (repository only where the bucket is partitioned by it)."""
    repository = (repository or "").lower()
    advisories = {a.upper() for a in advisories if a}
    commits = {c.lower() for c in commits if c}
    out = {}
    for name, bucket in sorted(index.items()):
        kinds = []
        if family and family in bucket["families"]:
            kinds.append("family")
        if advisories & bucket["advisories"]:
            kinds.append("advisory")
        if commits & bucket["commits"]:
            kinds.append("commit")
        if repository and bucket["repository_partitioned"] and repository in bucket["repositories"]:
            kinds.append("repository")
        if kinds:
            out[name] = kinds
    return out


def describe(index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Counts per bucket (no identities): for reports."""
    return {name: {"available": b["available"], "repository_partitioned": b["repository_partitioned"],
                   "source": b["source"], **{k: len(b[k]) for k in ("repositories", "advisories", "commits", "families")}}
            for name, b in sorted(index.items())}
