"""D4 defensive repair audit. No training, confirmation items, keys or source acquisition."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict

from sentinel.data.registry import REGISTRY_PATH, load_registry, validate_registry
from sentinel.eval.checkpoint import atomic_write_text
from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden import governance, supervision
from sentinel.garden.v8 import common
from sentinel.garden.v81 import build, cohort_build, cohorts, cohorts_v2, membership

VERSION = "garden-v81-repair-1"
V6 = "ca7b9cd43c4c99515ecf269d842cb99d4a5f1ab39de3a436eb38febc41ffee54"
INDEX = cohorts.DATA / "repair_v1.json"
CONFIG = PROJECT_ROOT / "configs/garden/seed_v6.yaml"
PRIVATE = PROJECT_ROOT / "runs/garden_v81/repair_v1"


def identifiers(row):
    p = row["provenance"]
    return {p["advisory_id"], *p["aliases"]}


def eligibility():
    """Only existing approved pairs inside Beta-2 repositories. Exclude both entire pools."""
    train_repos = cohorts_v2.training_repositories()
    exclusions = build.evaluation_identifiers()
    repos, ids = exclusions["repositories"], exclusions["advisories"]
    ids.update(json.loads((cohorts.DATA.parent / "v8/eval_families.json").read_bytes())["advisories"])
    commits = set(common.pilot()["fix_commits"])
    for pool in (cohort_build.POOL, cohorts_v2.POOL):
        for c in json.loads(pool.read_bytes())["candidates"]:
            repos.add(c["repository_key"].lower())
            ids.update([c["advisory"], *c["aliases"]])
            commits.update(c["commits"])
    registry = load_registry()
    validate_registry(registry)
    sources = {s["source_id"]: s for s in registry["sources"]}
    approvals = governance.load_approvals()
    raw = membership.checked(cohorts_v2.SEED / "manifest.jsonl", V6)
    paired = defaultdict(list)
    candidates = []
    for line in raw.splitlines():
        r = json.loads(line)
        if r["evaluation_role"] != "training" or r["split"] != "train":
            if r["evaluation_role"] in {"development", "validation", "external_benchmark", "retired_development"}:
                repos.add(r["provenance"]["repository_key"].lower())
                ids.update(identifiers(r))
                commits.add(r["provenance"]["fixed_revision"])
            continue
        if r["governance"]["approval_status"] != "training_approved":
            continue
        if r["kind"] == "post_fix":
            paired[r["pair_id"]].append(r)
        if (r.get("supervision") or {}).get("patch_eligibility") == "eligible":
            candidates.append(r)
    accepted, reasons = {}, Counter()
    for row in candidates:
        p = row["provenance"]
        repo = p["repository_key"].lower()
        fixed = paired[row["pair_id"]]
        if len(fixed) != 1 or row["kind"] != "vulnerable" or not row["pair_id"]:
            raise ValueError("ambiguous repair pair")
        for member in (row, fixed[0]):
            q = member["provenance"]
            if (governance.gate(member, sources, approvals)[0] != "training_approved"
                    or common.split_for(q["repository_key"], q["fix_committed_at"]) != "train"
                    or any(q[k] != p[k] for k in ("repository_key", "advisory_id", "fixed_revision", "vulnerable_revision"))):
                raise ValueError("revoked approval, split or provenance mismatch")
        if repo in repos or ids.intersection(identifiers(row) | identifiers(fixed[0])) or commits.intersection(
                (p["fixed_revision"], p["vulnerable_revision"])):
            reasons["evaluation_or_reserved"] += 1
        elif repo not in train_repos:
            reasons["outside_beta2_training_repositories"] += 1
        else:
            accepted[row["record_id"]] = row["supervision"]["patch_example_sha256"]
    if not accepted or len(accepted) + sum(reasons.values()) != len(candidates):
        raise ValueError("empty or inconsistent repair index")
    paths = (CONFIG, REGISTRY_PATH, governance.APPROVALS_PATH, cohort_build.POOL, cohorts_v2.POOL)
    return {"version": VERSION, "beta2_sha256": membership.BETA2, "v6_sha256": V6,
            "dependencies": {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "considered": len(candidates), "exclusions": dict(reasons), "eligible": len(accepted),
            "patch_example_sha256": accepted}


def verify_index():
    index = eligibility()
    if index != json.loads(INDEX.read_bytes()):
        raise ValueError("repair index drift")
    return index


def materialize():
    from sentinel.train.data import load_training_data

    index = verify_index()
    data = load_training_data(CONFIG, tasks=("detection", "patch"), retain_records=True)
    expected = index["patch_example_sha256"]
    rows = sorted((r for r in data.train if r["task"] == "patch" and r["record_id"] in expected),
                  key=lambda r: r["record_id"])
    if (len(rows) != len(expected) or data.verified_records.manifest_sha256 != V6
            or {r["record_id"]: supervision.canonical_sha256(r) for r in rows} != expected):
        raise ValueError("repair export differs from verified pairs")
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    path = PRIVATE / "patches.jsonl"
    if path.exists() and path.read_bytes() != text.encode():
        raise ValueError("existing repair export differs")
    atomic_write_text(path, text)
    return {"version": VERSION, "records": len(rows), "sha256": hashlib.sha256(text.encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "materialize"))
    args = parser.parse_args()
    result = verify_index() if args.command == "verify" else materialize()
    print(json.dumps({k: v for k, v in result.items() if k != "patch_example_sha256"}, indent=2))


if __name__ == "__main__":
    main()
