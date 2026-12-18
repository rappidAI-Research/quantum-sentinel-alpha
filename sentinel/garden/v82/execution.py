"""Garden v8.2 execution evidence: the latest verifier outcome of every exported family, and re-runs of the
unfinished ones with the current runner.

Sources, per family (identifiers, statuses and reasons only are committed to data/garden/v82/execution.json):

1. the frozen v8 register (data/garden/v8/families.jsonl), whose status can be older than the verifier's own
   outcome files: 162 exported families are `not_executed` there but were executed on 2026-12-09;
2. the verifier's outcome files on this host (runs/garden_v8/regress/<ecosystem>/<fix>.json), for v8 and v8.1;
3. v8.2 re-runs (runs/garden_v82/execution/), only for families whose latest outcome is `incomplete`,
   `not_executed` or absent. They use the reviewed verifier unchanged (`sentinel.garden.v8.regress.verify_family`:
   disposable containers, no network, no capabilities, resource limits, isolation probe that fails closed);
   historical outcome files are never overwritten.

A definitive outcome (verified, unsupported_or_disputed, no_regression_test) is never replaced; an unfinished one is
replaced by a later one. `collect` never steps back from the committed file: an entry that is definitive there
stays, even on a host without the outcome files (it is a curated-export input, so losing evidence would silently
change the export). A re-run that ends unfinished is attempted again by the next `run`.

    python -m sentinel.garden.v82.execution run [--workers 2] [--limit N] [--families FILE] [--summary PATH]
    python -m sentinel.garden.v82.execution collect [--summary PATH]

`--summary` writes another evidence record than data/garden/v82/execution.json, which the committed curated
exports bind: newer evidence then reaches a new curation profile, never a committed one. Such a record still never
steps back from a definitive entry of data/garden/v82/execution.json. `--families` restricts a run to the family ids
listed in a JSON file.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sentinel.train.config import PROJECT_ROOT

VERSION = "garden-v82-execution-1"
CACHE_LIMIT_GB = 4.0  # per dependency cache: this container's disk is shared with the exports
RERUNS = PROJECT_ROOT / "runs" / "garden_v82" / "execution"
SUMMARY = PROJECT_ROOT / "data" / "garden" / "v82" / "execution.json"
DEFINITIVE = ("verified_property_difference", "unsupported_or_disputed", "no_regression_test")


def _families() -> dict[str, dict[str, Any]]:
    """The verifier's input for every family it can run: v6-derived v8 families and the new v8.1 families."""
    from sentinel.garden.v8 import regress
    from sentinel.garden.v81 import tier_a

    out = {f["family_id"]: f for eco in ("Go", "npm", "PyPI") for f in regress.families((eco,))}
    try:
        out.update({f["family_id"]: f for f in tier_a.families()})
    except OSError:  # the private v8.1 intake register is not materialized on this host
        pass
    return out


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def latest(exported: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Per exported family (id -> its register status): the latest outcome and where it comes from."""
    from sentinel.garden.v8 import regress

    runnable = _families()
    out = {}
    for fid, register_status in sorted(exported.items()):
        best = {"status": register_status, "reason": None, "origin": "register"}
        family = runnable.get(fid)
        for origin, path in ((("verifier outcome", regress.outcome_path(family)), ("v8.2 re-run", RERUNS / f"{fid}.json"))
                             if family else ()):
            outcome = _read(path)
            verification = (outcome or {}).get("verification") or {}
            status = verification.get("status")
            if status and best["status"] not in DEFINITIVE:  # a definitive outcome is never replaced
                best = {"status": status, "reason": (verification.get("reason") or "").split(":")[0] or None,
                        "origin": origin, "runner_revision": (outcome or {}).get("runner_revision")}
        out[fid] = best
    return out


# Re-runs worth their cost first: the failure classes the current runner revision addresses (vendored Go modules,
# npm peer-dependency resolution, more JS test runners). Python wheel failures recur without a source-build host.
PRIORITY = (("Go", None), ("npm", "dependency_install_failed"), ("npm", "unsupported_test_runner"))


def run(workers: int = 2, limit: int | None = None, log=print, *, max_hours: float | None = None,
        everything: bool = False, families: set[str] | None = None, summary: Path | None = None) -> dict[str, Any]:
    import shutil
    import subprocess
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from sentinel.garden.v8 import common, regress

    regress.CACHE_LIMIT_GB = CACHE_LIMIT_GB
    caches = (regress.GOMODCACHE, regress.NPM_CACHE, regress.WHEELS)
    gate, active = threading.Condition(), [0]
    exported = _exported()
    current = latest(exported)
    runnable = _families()
    def rerun_definitive(fid: str) -> bool:
        status = ((_read(RERUNS / f"{fid}.json") or {}).get("verification") or {}).get("status")
        return status in DEFINITIVE

    todo = [(runnable[f], o) for f, o in current.items() if o["status"] not in DEFINITIVE and f in runnable
            and not rerun_definitive(f)]
    if families is not None:
        todo = [(f, o) for f, o in todo if f["family_id"] in families]
    if not everything:
        todo = [(f, o) for f, o in todo if any(f["ecosystem"] == eco and reason in (None, o.get("reason"))
                                               for eco, reason in PRIORITY)]
    todo = [f for f, _ in sorted(todo, key=lambda t: (t[0]["ecosystem"] != "Go", t[0]["family_id"]))][:limit]
    import time

    deadline = None if max_hours is None else time.monotonic() + max_hours * 3600
    log(f"[v82-execution] {len(todo)} unfinished families to re-run with {regress.RUNNER_REVISION}")
    RERUNS.mkdir(parents=True, exist_ok=True)

    def oversized() -> list[Path]:
        return [c for c in caches if c.is_dir() and regress._size_gb(c) > CACHE_LIMIT_GB]

    def one(family: dict[str, Any]) -> None:
        if deadline is not None and time.monotonic() > deadline:
            return  # the budget is spent; the family stays unfinished and is re-run next time
        with gate:  # disk hygiene as in sentinel.garden.v81.tier_a: a cache is cleared only while nothing runs
            while active[0] and oversized():
                gate.wait(timeout=30)
            for cache in oversized():
                subprocess.run(["chmod", "-R", "u+w", str(cache)], capture_output=True)
                shutil.rmtree(cache, ignore_errors=True)
            active[0] += 1
        try:
            outcome = regress.verify_family(family, log)
        finally:
            with gate:
                active[0] -= 1
                gate.notify_all()
        common.write_json(RERUNS / "private" / f"{family['family_id']}.json", outcome)
        common.write_json(RERUNS / f"{family['family_id']}.json", regress.public(outcome))
        v = outcome.get("verification", {})
        log(f"[v82-execution] {family['family_id']} {v.get('status')} ({v.get('reason')})")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return collect(summary)


def _exported() -> dict[str, str]:
    """Exported family -> its register status (from the committed v8.2 ledger and registers)."""
    from sentinel.garden.v82 import inputs

    loaded = inputs.load()
    families = {r.record["family_id"] for r in loaded.rows if r.record}
    return {f: ((loaded.families.get(f) or {}).get("execution") or {}).get("status") or "none" for f in families}


def collect(summary: Path | None = None) -> dict[str, Any]:
    target = summary or SUMMARY
    outcomes = latest(_exported())

    def definitive(path: Path) -> dict[str, Any]:
        return {f: e for f, e in ((_read(path) or {}).get("families") or {}).items() if e.get("status") in DEFINITIVE}

    # the definitive entries of execution.json and, for another record, of that record's previous version
    committed = {**definitive(SUMMARY), **(definitive(target) if target != SUMMARY else {})}
    kept = 0
    for fid, entry in committed.items():
        if fid in outcomes and outcomes[fid]["status"] != entry["status"]:
            outcomes[fid] = dict(entry)  # never step back from committed evidence
            kept += 1
    record = {"version": VERSION,
              "by_status": dict(sorted(Counter(o["status"] for o in outcomes.values()).items())),
              "by_origin": dict(sorted(Counter(o["origin"] for o in outcomes.values()).items())),
              "committed_entries_kept_over_this_host": kept,
              "families": {f: {k: v for k, v in o.items() if v is not None} for f, o in outcomes.items()}}
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return {k: v for k, v in record.items() if k != "families"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v82.execution")
    parser.add_argument("command", choices=("run", "collect"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-hours", type=float, help="run: stop starting families after this wall time")
    parser.add_argument("--everything", action="store_true", help="run: also the low-yield failure classes")
    parser.add_argument("--families", type=Path, help="run: a JSON list of the family ids to consider")
    parser.add_argument("--summary", type=Path, help="write this evidence record instead of the committed one")
    args = parser.parse_args(argv)
    chosen = set(json.loads(args.families.read_text(encoding="utf-8"))) if args.families else None
    result = (run(args.workers, args.limit, max_hours=args.max_hours, everything=args.everything, families=chosen,
                  summary=args.summary) if args.command == "run" else collect(args.summary))
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
