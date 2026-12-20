"""Context selection audit (docs/GARDEN_V8_QA.md): the label-blind context of the ESS-1 procedure versus the
Garden v8 options, on the same families.

Fix knowledge is used only to *measure*: the definitions a fix changed outside the target function and the
function references ("decisive outside definitions") must be visible in condition B for the label to be
inferable. Selection itself never sees the fix: both trees and every variant use one procedure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from sentinel.garden.v8 import common, factory, semantic

V8_CONTEXT = factory.V8_CONTEXT
_BLOCK = re.compile(r"^// (callee|caller|caller \(name match\)|constant|class|imports|withheld)\b", re.M)


def _built(spec: dict[str, Any], options: dict[str, Any] | None) -> dict[str, Any]:
    from sentinel.ess import corpus

    outcome = factory.outcome_for(spec)
    candidate = factory.candidate_for(spec)
    return corpus.build_family(candidate, outcome, Path(spec["case_root"]), factory._budget(), options)


def _measure(job: tuple[dict[str, Any], str]) -> dict[str, Any]:
    spec, profile = job
    try:
        built = _built(spec, None if profile == "ess1" else V8_CONTEXT)
    except Exception as exc:  # noqa: BLE001
        return {"family_id": spec["family_id"], "profile": profile, "error": type(exc).__name__}
    if built["record"]["status"] != "built":
        return {"family_id": spec["family_id"], "profile": profile, "status": built["record"]["status"]}
    budget = factory._budget()
    out = {"family_id": spec["family_id"], "profile": profile, "status": "built",
           "inferability": semantic.inferability(built), "sides": {}}
    for variant in ("vulnerable", "corrected"):
        item = built["inputs"]["B_context"][variant]
        context = item.get("context") or ""
        out["sides"][variant] = {"prompt_tokens": budget.tokens(item), "context_chars": len(context),
                                 "blocks": dict(Counter(m.group(1) for m in _BLOCK.finditer(context)))}
    return out


def run(sample: int = 60, workers: int = 2, log=print) -> dict[str, Any]:
    """All families with decisive outside definitions plus a hash-ordered sample of the others."""
    families = {p.stem: json.loads(p.read_text()) for p in factory.FAMILIES.glob("*.json")}
    specs = {s["family_id"]: s for s in factory.garden_specs() + factory.patcheval_specs()}
    with_deps = sorted(fid for fid, f in families.items()
                       if any(((f.get("inferability") or {}).get("outside_dependencies") or {}).values()) and fid in specs)
    others = sorted((fid for fid, f in families.items() if f.get("status") == "built" and fid not in with_deps and fid in specs),
                    key=lambda fid: hashlib.sha256(f"gv8-context-audit:{fid}".encode()).hexdigest())[:sample]
    jobs = [(specs[fid], profile) for fid in with_deps + others for profile in ("ess1", "v8")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_measure, jobs, chunksize=2))
    report: dict[str, Any] = {"families_with_outside_definitions": len(with_deps), "sample_without": len(others),
                              "options": V8_CONTEXT, "profiles": {}}
    for profile in ("ess1", "v8"):
        mine = [r for r in rows if r["profile"] == profile and r.get("status") == "built"]
        deps = [r for r in mine if r["family_id"] in set(with_deps)]
        tokens = [s["prompt_tokens"] for r in mine for s in r["sides"].values()]
        chars = [s["context_chars"] for r in mine for s in r["sides"].values()]
        blocks = Counter()
        for r in mine:
            for s in r["sides"].values():
                blocks.update(s["blocks"])
        report["profiles"][profile] = {
            "built": len(mine),
            "decisive_definitions_visible_in_B": sum(r["inferability"]["B_context"] for r in deps),
            "of_families_with_outside_definitions": len(deps),
            "mean_B_prompt_tokens": round(sum(tokens) / len(tokens), 1) if tokens else None,
            "mean_B_context_chars": round(sum(chars) / len(chars), 1) if chars else None,
            "blocks_by_role_per_item": {k: round(v / max(1, len(tokens)), 3) for k, v in sorted(blocks.items())},
        }
    report["changed_families"] = sorted({r["family_id"] for r in rows if r["profile"] == "v8"} -
                                        {r["family_id"] for r in rows if r["profile"] == "ess1"})
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v8.context_audit")
    parser.add_argument("--sample", type=int, default=60)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    report = run(args.sample, args.workers)
    common.write_json(common.DATA / "qa" / "context_audit.json", report)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
