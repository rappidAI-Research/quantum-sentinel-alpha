"""How reliable is Tier B? Static mechanism evidence measured against execution outcomes (a measurement only).

Gold: the families of the frozen Beta-2 export whose latest verifier outcome is definitive and says something about
the label: `verified_property_difference` (a test or PoC fails before and passes after the fix: agreement) or
`unsupported_or_disputed` (it does not: disagreement). `no_regression_test` and unfinished outcomes are not gold, and
neither is an outcome pending review against the property (a matched Vitest assertion difference), which the curated
exports do not accept as evidence either.

For each original register tier the agreement rate is reported with a Wilson 95 % interval, overall and by source,
origin (v8 register or v8.1 intake), language and mechanism kind, and once more without the disagreements whose test
or PoC also fails on the fixed tree (`reference_fix_fails_poc`, a harness rather than a label failure). Tier C, the advisory-only baseline, shows what
static mechanism evidence adds. Caveats, also written into the record:
- only families whose fix came with a test or a PoC can be gold, which is not a random sample;
- a disagreement can mean a wrong label or a test/PoC that does not exercise the property (PatchEval's own PoC
  failing on its reference fix is one such case);
- families with a disagreement are already excluded from every curated export (`execution_does_not_support_label`);
  the rate estimates the reliability of Tier B where no execution exists.

    python -m sentinel.garden.v82.tier_b_audit build    write data/garden/v82/tier_b_audit.json
    python -m sentinel.garden.v82.tier_b_audit verify   recompute and compare byte for byte

`--v2` (garden-v82-tier-b-audit-2) builds against the newer evidence record data/garden/v82/execution_v2.json and
writes data/garden/v82/tier_b_audit_v2.json; v1 and its file stay as they are. v2 keeps three kinds of verified
outcome apart: execution-verified (gold), matched Vitest differences the owner accepted against the property
(data/garden/v82/property_review_2026-12-18.json: reported, and once counted as agreement in a sensitivity table,
never in the main table) and those still pending review. It also states how the gold set was drawn: every family
whose fix came with a test or PoC and whose run finished, which is not a random sample of any tier.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

VERSION = "garden-v82-tier-b-audit-1"
OUTPUT = "data/garden/v82/tier_b_audit.json"
EXECUTION = "data/garden/v82/execution.json"
V2 = {"version": "garden-v82-tier-b-audit-2", "output": "data/garden/v82/tier_b_audit_v2.json",
      "execution": "data/garden/v82/execution_v2.json", "property_review": "data/garden/v82/property_review_2026-12-18.json"}
CANDIDATE_EXPORT = "runs/garden_v82/export_dr"
AGREE, DISAGREE = "verified_property_difference", "unsupported_or_disputed"
REFERENCE_FIX_FAILS = "reference_fix_fails_poc"


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def kinds(mechanism: dict[str, Any]) -> list[str]:
    return [k for k, key in (("guard", "new_guards"), ("safeguard", "new_safeguards"), ("removed_sink", "removed_sinks"),
                             ("consistent_sink", "consistent_sinks")) if mechanism.get(key)]


def _cell(k: int, n: int) -> dict[str, Any]:
    return {"agree": k, "gold": n, "rate": round(k / n, 3) if n else None, "wilson95": wilson(k, n)}


def audit(root: Path, families: dict[str, dict[str, Any]], execution: dict[str, dict[str, Any]],
          candidate: dict[str, int] | None = None, *, v2: bool = False,
          owner_accepted: frozenset[str] | set[str] = frozenset(), inputs: dict[str, str] | None = None) -> dict[str, Any]:
    """Pure: `families` maps family id -> register metadata (tier, source, language, mechanism, origin). With `v2`,
    `owner_accepted` names the matched Vitest outcomes the owner accepted against the property."""
    from sentinel.garden.v82.curate import PENDING_REVIEW_REASONS

    cells: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    sensitivity: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    pending: dict[str, int] = defaultdict(int)
    accepted: dict[str, int] = defaultdict(int)
    accepted_ids: dict[str, list[str]] = defaultdict(list)
    for fid, meta in sorted(families.items()):
        outcome = execution.get(fid) or {}
        status = outcome.get("status")
        if status not in (AGREE, DISAGREE):
            continue
        if outcome.get("reason") in PENDING_REVIEW_REASONS:  # the curated exports do not accept it either
            if v2 and fid in owner_accepted:
                accepted[meta.get("tier")] += 1
                accepted_ids[meta.get("tier")].append(fid)
            else:
                pending[meta.get("tier")] += 1
            continue
        tier, ok = meta.get("tier"), int(status == AGREE)
        keys = ["all", f"source:{meta.get('source')}", f"origin:{meta.get('origin')}", f"language:{meta.get('language')}"]
        if meta.get("source") != "patcheval-verified":
            keys.append("all_without_patcheval_poc")
        keys += [f"kind:{k}" for k in kinds(meta.get("mechanism") or {})]
        # an outcome taken over from the register carries its reason there
        reason = outcome.get("reason") or ((meta.get("verification") or {}).get("reason")
                                           if outcome.get("origin") == "register" else None)
        for key in keys:
            cells[tier][key][0] += ok
            cells[tier][key][1] += 1
            if reason != REFERENCE_FIX_FAILS:
                sensitivity[tier][key][0] += ok
                sensitivity[tier][key][1] += 1

    def table(by_tier: dict[str, dict[str, list[int]]]) -> dict[str, Any]:
        return {tier: {key: _cell(*v) for key, v in sorted(by.items())} for tier, by in sorted(by_tier.items())}

    out = table(cells)
    record = {
        "version": VERSION, "gold": "definitive verifier outcomes (agree: verified_property_difference; disagree: "
                                    "unsupported_or_disputed)",
        "by_register_tier": out,
        "sensitivity_without_reference_fix_failures": {
            "note": f"without the disagreements `{REFERENCE_FIX_FAILS}`: the test or PoC also fails on the fixed tree, "
                    "so the run shows a harness or environment failure rather than evidence against the label",
            "by_register_tier": table(sensitivity)},
        "pending_review_not_gold_by_register_tier": dict(sorted(pending.items())),
        "candidate_detection_records_by_family_tier": candidate,
        "caveats": [
            "only families with a test or PoC can be gold: not a random sample of Tier B",
            "a disagreement can be a wrong label or a test/PoC that does not exercise the property",
            "families with a disagreement are already excluded from every curated export",
            "small samples: read the Wilson intervals, not the point rates",
        ]}
    if not v2:
        return record
    with_accepted = {tier: {key: list(v) for key, v in by.items()} for tier, by in cells.items()}
    for tier, count in accepted.items():
        cell = with_accepted.setdefault(tier, {}).setdefault("all", [0, 0])
        cell[0] += count
        cell[1] += count
    eligible = defaultdict(int)
    for meta in families.values():
        eligible[meta.get("tier")] += 1
    gold = {tier: by["all"][1] for tier, by in cells.items() if "all" in by}
    record.update({
        "version": V2["version"],
        "gold": "definitive verifier outcomes of execution_v2.json (agree: verified_property_difference without a "
                "review reason; disagree: unsupported_or_disputed); matched Vitest differences are never gold here",
        "inputs_sha256": inputs or {},
        "owner_accepted_vitest_not_gold_by_register_tier": {
            tier: {"families": accepted[tier], "ids": sorted(accepted_ids[tier])} for tier in sorted(accepted)},
        "sensitivity_with_owner_accepted_vitest_as_agreement": {
            "note": "the owner's review against the property counted as agreement: an owner review, not execution "
                    "gold and not an independent label review",
            "by_register_tier": {tier: {"all": _cell(*by["all"])} for tier, by in sorted(with_accepted.items())
                                 if "all" in by}},
        "sample_design": {
            "random": False,
            "statement": "the gold set is every family whose fix came with a test or PoC and whose isolated run "
                         "finished definitively: a convenience sample, not a random draw from any tier. Families "
                         "without a regression test (most Tier B) cannot enter it, so its rates do not transfer to "
                         "them without that caveat; only a random sample with human labels would (human_audit).",
            "eligible_families_by_register_tier": dict(sorted(eligible.items())),
            "gold_families_by_register_tier": dict(sorted(gold.items())),
            "gold_fraction_by_register_tier": {tier: round(gold.get(tier, 0) / n, 4)
                                               for tier, n in sorted(eligible.items()) if n}},
    })
    return record


def build(root: Path, v2: bool = False) -> dict[str, Any]:
    import hashlib

    from sentinel.garden.x1 import common

    v8 = common.v8_families(root)
    execution_path = root / (V2["execution"] if v2 else EXECUTION)
    execution = json.loads(execution_path.read_text(encoding="utf-8"))["families"]
    owner_accepted: set[str] = set()
    inputs = None
    if v2:
        review_path = root / V2["property_review"]
        review = json.loads(review_path.read_text(encoding="utf-8"))
        owner_accepted = {f for f, d in review["families"].items() if d.get("decision") == "accepted"}
        inputs = {path: hashlib.sha256((root / path).read_bytes()).hexdigest()
                  for path in (V2["execution"], V2["property_review"])}
    families = {}
    for fid in sorted({r["family_id"] for r in common.export_rows(root, "runs/garden_v81/export")}):
        meta = common.family_meta(root, fid, v8)
        if meta is None:
            raise ValueError(f"{fid}: family metadata not found")
        families[fid] = {**meta, "origin": "v8" if fid in v8 else "v81"}
    candidate = None
    if (root / CANDIDATE_EXPORT / "train.jsonl").is_file():
        candidate = defaultdict(int)
        for r in common.export_rows(root, CANDIDATE_EXPORT):
            if r["task"] == "detection" and r["split"] == "train":
                candidate[(families.get(r["family_id"]) or {}).get("tier")] += 1
        candidate = dict(sorted(candidate.items()))
    if not v2:
        return audit(root, families, execution, candidate)
    return audit(root, families, execution, candidate, v2=True, owner_accepted=owner_accepted, inputs=inputs)


def main(argv: list[str] | None = None) -> int:
    from sentinel.train.config import PROJECT_ROOT

    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v82.tier_b_audit")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--v2", action="store_true", help="against execution_v2.json, into tier_b_audit_v2.json")
    args = parser.parse_args(argv)
    blob = (json.dumps(build(PROJECT_ROOT, v2=args.v2), indent=1, sort_keys=True) + "\n").encode("utf-8")
    path = PROJECT_ROOT / (V2["output"] if args.v2 else OUTPUT)
    label = "tier B audit v2" if args.v2 else "tier B audit"
    if args.command == "verify":
        same = path.is_file() and path.read_bytes() == blob
        print(f"{label} reproduced" if same else f"{label} differs", file=sys.stdout if same else sys.stderr)
        return 0 if same else 1
    path.write_bytes(blob)
    print(f"tier B audit written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
