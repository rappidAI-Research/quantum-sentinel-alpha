"""Pilot of runner revision 5 (three states, structured reports) on reference and negative-control families.

- Reference: every family that `execution_v2.json` records as `verified_property_difference` through the upstream
  regression-test verifier (sentinel.garden.v8.regress; the PatchEval families are verified by PatchEval's own
  images and are not part of this harness). Revision 5 should reproduce them; each one it does not is listed with
  its reason (a stricter contract can legitimately refuse an earlier verdict, which is then reported, not hidden).
- Negative controls: families that v2 refused because the vulnerable run failed outside a test-level assertion or
  through API the fix added. Revision 5 must not promote any of them (`false_promotions` must be 0).

New summaries stay under runs/garden_v82/execution_v3_pilot/. The committed pilot is historical.

    python -m sentinel.garden.v82.execution_v3 run [--workers 3] [--max-hours 2] [--limit N]
    python -m sentinel.garden.v82.execution_v3 collect
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sentinel.train.config import PROJECT_ROOT

VERSION = "garden-v82-execution-v3-pilot-2"
SOURCE = PROJECT_ROOT / "data/garden/v82/execution_v2.json"
OUT_DIR = PROJECT_ROOT / "runs/garden_v82/execution_v3_pilot"
SUMMARY = OUT_DIR / "summary.json"
NEGATIVE_REASONS = ("vulnerable_failure_is_api_error", "vulnerable_run_environment_failure:python_import_failure",
                    "vulnerable_failure_not_test_level")
MIN_FREE_GB = 6.0


def selection() -> dict[str, str]:
    """family id -> role (`reference` or `negative_control`), regress families only."""
    from sentinel.garden.v82 import execution

    v2 = json.loads(SOURCE.read_text(encoding="utf-8"))["families"]
    runnable = execution._families()
    out = {}
    for fid, entry in sorted(v2.items()):
        if fid not in runnable or not fid.split("-")[1] == "rt":
            continue
        if entry["status"] == "verified_property_difference":
            out[fid] = "reference"
        elif (entry.get("reason") or "").startswith(NEGATIVE_REASONS):
            out[fid] = "negative_control"
    return out


def _public(outcome: dict[str, Any]) -> dict[str, Any]:
    install = outcome.get("install") or {}
    ok = ({"all": install.get("ok")} if "ok" in install else  # one wheel set (Python)
          {k: v.get("ok") for k, v in install.items() if isinstance(v, dict)})  # one install per tree (npm)
    return {k: v for k, v in outcome.items() if k != "install"} | {"install_ok": ok}


def recheck(outcome: dict[str, Any]) -> dict[str, Any] | None:
    """The contract applied again to the stored reports (statuses and failure kinds): a consistency check."""
    from sentinel.garden.v8 import three_state

    states = outcome.get("states") or {}
    if not isinstance(states, dict) or set(states) != {"base", "base_tests", "gold_tests"}:
        return None

    if any(states[s] is None for s in ("base", "base_tests", "gold_tests")):
        return {"status": "incomplete", "reason": "missing_state"}

    def report(state: dict[str, Any]) -> three_state.Report:
        r = state["report"]
        if state["timed_out"] != r["timed_out"] or state["exit_code"] != r["exit_code"]:
            raise ValueError("state and report disagree")
        return three_state.Report(r["parsed"], {n: dict(t) for n, t in r["tests"].items()},
                                  [{"import": "ImportError", "syntax": "SyntaxError"}.get(k, k) for k in r["collection_errors"]],
                                  r["exit_code"], r["timed_out"])

    options = outcome.get("admission_inputs")
    stored = outcome.get("verification") or {}
    if options is None and stored.get("contract") == three_state.VERSION:
        return {"status": "incomplete", "reason": "missing_admission_inputs"}
    try:
        if options is None:  # Older reports can only corroborate their recorded target names.
            options = {"fresh_artifacts": True, "target_names": stored.get("target_tests")}
        targets = options["target_names"]
        if targets is not None and (not isinstance(targets, list) or not all(isinstance(t, str) for t in targets)):
            raise ValueError("invalid target names")
        verdict = three_state.admit(*(report(states[s]) for s in ("base", "base_tests", "gold_tests")),
                                    fresh_artifacts=options["fresh_artifacts"] is True,
                                    target_names=None if targets is None else set(targets))
    except (AttributeError, KeyError, TypeError, ValueError):
        return {"status": "incomplete", "reason": "invalid_state"}
    if verdict["status"] == "verified_property_difference" and any(
            k in stored and stored[k] != verdict[k] for k in ("targets", "target_tests")):
        return {"status": "incomplete", "reason": "target_mismatch"}
    return verdict


def run(workers: int = 3, max_hours: float = 2.0, limit: int | None = None, log=print) -> dict[str, Any]:
    from sentinel.garden.v8 import regress
    from sentinel.garden.v82 import execution

    runnable = execution._families()
    chosen = selection()
    todo = [f for f in chosen if not (OUT_DIR / f"{f}.json").is_file()][:limit]
    deadline = time.monotonic() + max_hours * 3600
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"[v3-pilot] {len(todo)} of {len(chosen)} families to run with {regress.RUNNER_REVISION_V5}")

    def one(fid: str) -> None:
        if time.monotonic() > deadline or shutil.disk_usage(PROJECT_ROOT).free / 1e9 < MIN_FREE_GB:
            return
        outcome = regress.verify_family_v5(runnable[fid], log=lambda *_: None)
        (OUT_DIR / f"{fid}.json").write_text(json.dumps(_public(outcome), indent=1, sort_keys=True) + "\n")
        v = outcome.get("verification") or {}
        log(f"[v3-pilot] {fid} ({chosen[fid]}) {v.get('status')} ({v.get('reason')})")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return collect()


def collect() -> dict[str, Any]:
    v2 = json.loads(SOURCE.read_text(encoding="utf-8"))["families"]
    chosen = selection()
    families, counts = {}, Counter()
    for fid, role in chosen.items():
        path = OUT_DIR / f"{fid}.json"
        if not path.is_file():
            counts[f"{role}:not_run"] += 1
            continue
        outcome = json.loads(path.read_text(encoding="utf-8"))
        v3 = outcome.get("verification") or {}
        verified = v3.get("status") == "verified_property_difference"
        replay = (recheck(outcome) or {}) if verified else {}
        consistent = replay.get("status") == "verified_property_difference"
        if role == "reference":
            label = "reproduced" if verified and consistent else "not_reproduced"
        elif not verified:
            label = "held_back"
        else:  # v2 refused it from its output-tail heuristic; the structured report shows a named assertion
            label = "promoted_pending_review" if consistent else "false_promotion"
        counts[f"{role}:{label}"] += 1
        families[fid] = {"role": role, "v2": {k: v2[fid].get(k) for k in ("status", "reason")},
                         "v3": {k: v3.get(k) for k in ("status", "reason")}, "result": label,
                         **({"recheck_reason": replay.get("reason", "missing_reports")} if verified and not consistent else {}),
                         **({"targets": v3.get("targets")} if verified and consistent else {})}
    not_reproduced = Counter((e.get("recheck_reason") or e["v3"]["reason"] or "").split(":")[0] for e in families.values()
                             if e["result"] == "not_reproduced")
    summary = {"version": VERSION, "source": "data/garden/v82/execution_v2.json", "runner_revision":
               "garden-v8-regress-runners-5", "selection": dict(sorted(Counter(chosen.values()).items())),
               "counts": dict(sorted(counts.items())), "false_promotions": counts.get("negative_control:false_promotion", 0),
               "promoted_negative_controls_note": "a negative control the contract verifies from its structured "
               "report (a named test fails at an assertion before the fix and passes after it, the base starts) is "
               "listed for review: v2 refused it from its output-tail heuristic. It enters no data.",
               "not_reproduced_by_reason": dict(sorted(not_reproduced.items())),
               "out_of_scope": "PatchEval-verified families run in PatchEval's own images, not in this harness",
               "families": families}
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    tmp = SUMMARY.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(SUMMARY)
    return {k: v for k, v in summary.items() if k != "families"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v82.execution_v3")
    parser.add_argument("command", choices=("run", "collect"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-hours", type=float, default=2.0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    result = run(args.workers, args.max_hours, args.limit) if args.command == "run" else collect()
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
