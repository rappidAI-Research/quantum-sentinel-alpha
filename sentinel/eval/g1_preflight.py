"""Read-only, CPU-only readiness audit for DSO1 G1.

Run from the repository root: python -m sentinel.eval.g1_preflight
No training targets are emitted or changed. A geometrically valid region is
not evidence of semantic relevance or independent human adjudication.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
from typing import Any

from sentinel.garden import supervision
from sentinel.eval.dso1_audit import pair_profile
from sentinel.train.data import load_training_data

BASE_DATA_SHA256 = "51ab4c9d54ea8139311877533a9aadf8b831ce4e70337279effa16cef7a12e9a"


def valid_span(start: Any, end: Any, lines: int) -> bool:
    return type(start) is int and type(end) is int and 1 <= start <= end <= lines


def fixed_changed_ranges(before: str, after: str) -> list[tuple[int, int]]:
    """Provisional visible post-fix ranges, one-based and inclusive.

    Deletion-only changes deliberately yield no invented post-fix line.
    These are diagnostic candidates, not approved supervision.
    """
    return [(j1 + 1, j2) for tag, _, _, j1, j2 in SequenceMatcher(
        None, before.splitlines(), after.splitlines(), autojunk=False
    ).get_opcodes() if tag in {"replace", "insert"} and j1 < j2]


def inspect_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    pairs = supervision.pairs_by_id(records)
    for record in records:
        decision = record["target"]["decision"]
        counts[f"records_{decision}"] += 1
        lines = len(record["input"]["code"].splitlines())
        if decision == "finding":
            target = record["target"]
            key = "finding_span_valid" if valid_span(target.get("start_line"), target.get("end_line"), lines) else "finding_span_invalid"
            counts[key] += 1
        elif decision == "abstain":
            # Report locations rather than guessing which storage path is canonical.
            candidates = {}
            for name, parent in (("record", record), ("target", record["target"]), ("provenance", record["provenance"])):
                loc = parent.get("localization")
                if isinstance(loc, dict):
                    candidates[name] = loc.get("call_line")
                    counts[f"abstain_localization_in_{name}"] += 1
            valid = [v for v in candidates.values() if valid_span(v, v, lines)]
            if valid and len(set(valid)) == 1 and len(valid) == len(candidates):
                counts["abstain_call_line_valid"] += 1
            else:
                counts["abstain_call_line_missing_invalid_or_conflicting"] += 1
        elif decision == "no_finding":
            vulnerable = pairs.get(record.get("pair_id") or "", {}).get("vulnerable")
            if vulnerable is None:
                counts["negative_without_vulnerable_pair"] += 1
                continue
            if supervision.patch_eligibility(vulnerable, record) != "eligible":
                counts["negative_without_verified_patch_contract"] += 1
                continue
            counts["negative_with_verified_patch_contract"] += 1
            profile = pair_profile(vulnerable, record)
            if profile["identical_after_normalization"]:
                counts["negative_normalized_identical"] += 1
            ranges = fixed_changed_ranges(vulnerable["input"]["code"], record["input"]["code"])
            if not ranges:
                counts["negative_no_visible_changed_lines"] += 1
            elif len(ranges) == 1:
                counts["negative_single_changed_range"] += 1
            else:
                counts["negative_multiple_changed_ranges"] += 1
    return {"records": len(records), "counts": dict(sorted(counts.items()))}


def main() -> None:
    config = Path("configs/garden/seed_v6.yaml")
    data = load_training_data(config, tasks=("detection", "patch"))
    if data.sha256 != BASE_DATA_SHA256:
        raise SystemExit("STOP: Garden v6 identity differs from E2.")
    work = Path("artifacts/garden/seed_v6")
    splits = {split: [json.loads(line) for line in (work / f"{split}.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()] for split in ("train", "validation")}
    ids = [r["record_id"] for records in splits.values() for r in records]
    if len(ids) != len(set(ids)) or set(ids) != set(data.record_ids):
        raise SystemExit("STOP: audited records differ from the approved loader output.")
    for split, records in splits.items():
        if any(r["split"] != split for r in records):
            raise SystemExit("STOP: split mismatch.")
    print(json.dumps({
        "status": "diagnostic_only_not_training_authorization",
        "base_data_sha256": data.sha256,
        "examples_by_task": data.examples_by_task,
        "splits": {split: inspect_records(records) for split, records in splits.items()},
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
