"""v8 source 1: PatchEval-Verified families with executable PoCs (Tier A candidates).

Eligibility (identifier-only, before execution): the repository is in the train or validation bucket of the
frozen Garden split policy, no Garden record with a non-training role shares the CVE, a fix commit or a
snippet hash, and the family is neither an ESS-0 pilot family nor from a pilot repository. Cases already
executed for ESS-0 are reused, not re-run; the rest run through the same isolated verifier.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sentinel.ess import overlap, patcheval, pilot as ess_pilot, verify
from sentinel.garden.v8 import common

ROOT = common.RUNS / "patcheval"
ESS_RUNS = ess_pilot.RUNS


def candidates() -> list[dict[str, Any]]:
    index = overlap.garden_index()
    rows = []
    for row in patcheval.load():
        case = patcheval.normalize(row)
        ids = {"advisories": {case["cve"]}, "commits": set(case["fix_commits"]),
               "hashes": {t["snippet_sha256"] for t in case["targets"]}}
        b = common.bucket(case["repository_key"])
        roles = common.eval_role_overlap(index, ids, b)
        if common.pilot_excluded(case["cve"], case["repository_key"], set(case["fix_commits"])):
            status = "excluded:ess_pilot"
        elif b == "holdout_reserved":
            status = "excluded:holdout_bucket"
        elif roles:
            status = "excluded:garden_evaluation_role:" + ",".join(roles)
        elif not case["all_targets_are_source"]:
            status = "excluded:non_source_target"
        else:
            # PatchEval cases are CVEs up to 2025; fixes predate the 2026-07-01 cutoff
            status = "eligible:" + b
        rows.append({"cve": case["cve"], "family_id": "gv8-pe-" + case["cve"].lower(), "language": case["language"],
                     "repository_key": case["repository_key"], "bucket": b, "status": status,
                     "primary_cwe": case["cwes"][0] if case["cwes"] else None, "cwes": case["cwes"],
                     "image": patcheval.image_ref(case["cve"]), "targets": case["targets"],
                     "fix_commits": case["fix_commits"], "garden_roles": roles})
    return sorted(rows, key=lambda r: r["cve"])


def outcome_path(cve: str) -> Path:
    return ROOT / "verify" / f"{cve}.json"


def reuse_or_none(cve: str) -> dict[str, Any] | None:
    """An ESS-0 execution of the same case (same pinned image, same verifier) is reused as is."""
    public = ESS_RUNS / "verify" / f"{cve}.json"
    if public.is_file():
        out = json.loads(public.read_text())
        return {**out, "case_root": str(ESS_RUNS / "cases" / cve), "private_root": str(ESS_RUNS / "private" / cve),
                "reused_from": "ess-0"}
    return None


def run(workers: int = 2, limit: int | None = None, log=print) -> dict[str, Any]:
    rows = [r for r in candidates() if r["status"].startswith("eligible:")]
    data = {r["cve_id"]: r for r in patcheval.load()}
    runner = verify.Runner(log=log)
    lock = threading.Lock()
    todo = []
    for r in rows:
        if outcome_path(r["cve"]).is_file():
            continue
        reused = reuse_or_none(r["cve"])
        if reused is not None:
            common.write_json(outcome_path(r["cve"]), reused)
            continue
        todo.append(r)
    if limit is not None:
        todo = todo[:limit]
    log(f"[v8-patcheval] {len(rows)} eligible, {len(todo)} to execute")

    def one(r: dict[str, Any]) -> None:
        candidate = {**r, "family_id": r["family_id"]}
        started = time.time()
        outcome = ess_pilot.process_case(candidate, data[r["cve"]], runner, root=ROOT)
        outcome["build"] = {"status": "not_attempted"}
        common.write_json(ROOT / "private" / r["cve"] / "outcome.json", outcome)
        public = ess_pilot.public_outcome(outcome)
        public.update(case_root=str(ROOT / "cases" / r["cve"]), private_root=str(ROOT / "private" / r["cve"]))
        with lock:
            common.write_json(outcome_path(r["cve"]), public)
        log(f"[v8-patcheval] {r['cve']} {public['verification']['status']} ({public['verification']['reason']}) "
            f"{time.time() - started:.0f}s")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return summary()


def summary() -> dict[str, Any]:
    from collections import Counter
    rows = candidates()
    outcomes = {p.stem: json.loads(p.read_text()) for p in (ROOT / "verify").glob("CVE-*.json")}
    return {"candidates": len(rows), "by_status": dict(Counter(r["status"].split(":")[0] + ":" + r["status"].split(":")[1]
                                                               for r in rows)),
            "executed_or_reused": len(outcomes),
            "verification": dict(Counter(o["verification"]["status"] for o in outcomes.values()))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v8.patcheval_source")
    parser.add_argument("command", choices=["plan", "run", "summary"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.command == "plan":
        rows = candidates()
        common.write_json(common.DATA / "sources" / "patcheval_plan.json",
                          {"version": common.VERSION, "rows": [{k: r[k] for k in ("cve", "family_id", "language",
                           "repository_key", "bucket", "status", "primary_cwe", "image", "garden_roles")} for r in rows]})
        print(json.dumps(summary(), indent=1))
    elif args.command == "run":
        print(json.dumps(run(args.workers, args.limit), indent=1))
    else:
        print(json.dumps(summary(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
