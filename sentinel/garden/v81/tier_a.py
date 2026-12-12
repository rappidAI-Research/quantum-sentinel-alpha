"""Garden v8.1 Tier-A investigation: upstream security regression tests of the Beta-2 families new in v8.1.

For each new family (data/garden/v81/families.json `train_new`), the reviewed v8 verifier
(`sentinel.garden.v8.regress.verify_family`) fetches the fix commit and its parent, overlays only the tests the fix
added or changed onto the vulnerable tree, fetches dependencies on the host without running repository code, and
runs the tests in a disposable container (no network, all capabilities dropped, user-namespace remapped, CPU,
memory, PID and file-size limits). Only a test-level failure on the vulnerable tree that passes on the fixed tree is
`verified`: the family is then Tier A, and its corrected twin is an execution-verified negative for that property.

The outcomes are evidence only. The frozen Beta-2 export is not rebuilt: the D1 control recipe trains detection
records with uniform weights and does not read the tier, so folding the outcomes in is a new export version (for
D3), not a change of D1. Committed: identifiers, statuses and reasons (data/garden/v81/tier_a.json); test output
stays under runs/.

    python -m sentinel.garden.v81.tier_a run [--workers 2] [--limit N]
    python -m sentinel.garden.v81.tier_a summary
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT

VERSION = "garden-v81-tier-a-1"
DATA = PROJECT_ROOT / "data" / "garden" / "v81"
SUMMARY = DATA / "tier_a.json"
INTAKE = PROJECT_ROOT / "runs" / "garden_v81" / "intake"
CACHE_LIMIT_GB = 5.0  # per dependency cache in this container; the v8 default (12 GB) is for the AWS host


def families() -> list[dict[str, Any]]:
    """The new Beta-2 families in the verifier's input format (identifiers and revisions only)."""
    register = json.loads((DATA / "families.json").read_text())
    out = []
    for family_id in register["train_new"]:
        family = json.loads((INTAKE / "families" / f"{family_id}.json").read_text())
        acquired = json.loads((INTAKE / "acquired" / (family["candidate_id"].replace(":", "__") + ".json")).read_text())
        out.append({"family_id": family_id, "repository_key": family["repository_key"],
                    "ecosystem": family["candidate_id"].split(":", 1)[0], "language": family["language"],
                    "fixed_revision": acquired["fix"], "vulnerable_revision": acquired["parent"], "excluded": None})
    return sorted(out, key=lambda f: f["family_id"])


def summarize(fams: list[dict[str, Any]], outcomes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for f in fams:
        o = outcomes.get(f["family_id"])
        v = (o or {}).get("verification") or {}
        rows.append({"family_id": f["family_id"], "ecosystem": f["ecosystem"],
                     "status": v.get("status", "not_processed"), "reason": (v.get("reason") or "").split(":")[0] or None})
    verified = [r for r in rows if r["status"] == "verified_property_difference"]
    return {"version": VERSION, "families": len(rows), "processed": sum(r["status"] != "not_processed" for r in rows),
            "by_status": dict(Counter(f"{r['status']}:{r['reason']}" for r in rows)),
            "by_ecosystem": {eco: dict(Counter(r["status"] for r in rows if r["ecosystem"] == eco))
                             for eco in sorted({r["ecosystem"] for r in rows})},
            "tier_a_families": len(verified),
            "execution_verified_negatives": len(verified),
            "note": ("a verified family's corrected twin passes the upstream security regression test that fails on the "
                     "vulnerable tree: an execution-verified negative for that property; evidence only, the frozen "
                     "Beta-2 export is unchanged"),
            "rows": rows}


def run(workers: int = 2, limit: int | None = None, log=print) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    from sentinel.garden.v8 import common, regress

    regress.CACHE_LIMIT_GB = CACHE_LIMIT_GB
    fams = families()
    todo = [f for f in fams if not regress.outcome_path(f).is_file()][:limit]
    log(f"[v81-tier-a] {len(todo)} of {len(fams)} families to verify")

    import shutil
    import subprocess
    import threading

    caches = (regress.GOMODCACHE, regress.NPM_CACHE, regress.WHEELS)
    gate = threading.Condition()
    active = 0

    def oversized() -> list[Path]:
        return [c for c in caches if c.is_dir() and regress._size_gb(c) > CACHE_LIMIT_GB]

    def one(f: dict[str, Any]) -> None:
        nonlocal active
        with gate:  # disk hygiene: a cache over the limit is cleared only while no family is running
            while active and oversized():
                gate.wait(timeout=30)
            for cache in oversized():
                subprocess.run(["chmod", "-R", "u+w", str(cache)], capture_output=True)
                shutil.rmtree(cache, ignore_errors=True)
                log(f"[v81-tier-a] cache {cache.name} exceeded {CACHE_LIMIT_GB} GB and was cleared")
            active += 1
        try:
            outcome = regress.verify_family(f, log)
            common.write_json(regress.ROOT / "private" / f"{f['fixed_revision']}.json", outcome)
            common.write_json(regress.outcome_path(f), regress.public(outcome))
        finally:
            with gate:
                active -= 1
                gate.notify_all()
        v = outcome.get("verification", {})
        log(f"[v81-tier-a] {f['repository_key']}@{f['fixed_revision'][:10]} {v.get('status')} ({v.get('reason')})")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return write_summary()


def write_summary() -> dict[str, Any]:
    from sentinel.garden.v8 import regress

    fams = families()
    outcomes = {}
    for f in fams:
        path = regress.outcome_path(f)
        if path.is_file():
            outcomes[f["family_id"]] = json.loads(path.read_text())
    result = summarize(fams, outcomes)
    tmp = SUMMARY.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    tmp.replace(SUMMARY)
    return {k: v for k, v in result.items() if k != "rows"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.tier_a")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--limit", type=int)
    sub.add_parser("summary")
    args = parser.parse_args(argv)
    result = run(args.workers, args.limit) if args.command == "run" else write_summary()
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
