"""G1 region candidates from already governance-verified Garden v6 records.

This module is not a training loader. The caller must first verify the original
records via the training governance gate and bind the local localization
metadata to the committed manifest. Missing/ambiguous targets fail closed.
No code or counterpart is added to the model's input.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sentinel.eval.g1_preflight import fixed_changed_ranges, valid_span
from sentinel.garden import supervision


@dataclass(frozen=True)
class RegionCandidate:
    ranges: tuple[tuple[int, int], ...]
    source: str


class RegionTargetError(ValueError):
    """No defensible automatic G1 region candidate."""


def region_candidate(
    record: dict[str, Any],
    manifest_row: dict[str, Any],
    vulnerable_sibling: dict[str, Any] | None = None,
) -> RegionCandidate:
    if record["record_id"] != manifest_row["record_id"]:
        raise RegionTargetError("manifest identity mismatch")
    if record.get("localization") != manifest_row.get("localization"):
        raise RegionTargetError("localization manifest mismatch")
    if record["split"] not in {"train", "validation"} or record["split"] != manifest_row["split"]:
        raise RegionTargetError("not a permitted split")
    lines = len(record["input"]["code"].splitlines())
    target = record["target"]
    decision = target["decision"]
    if decision == "finding":
        start, end = target.get("start_line"), target.get("end_line")
        ranges = ((start, end),)
        source = "finding_span"
    elif decision == "abstain":
        line = (record.get("localization") or {}).get("call_line")
        ranges = ((line, line),)
        source = "abstention_call_line"
    elif decision == "no_finding":
        if vulnerable_sibling is None:
            raise RegionTargetError("no approved vulnerable sibling")
        if not record.get("pair_id") or record["pair_id"] != vulnerable_sibling.get("pair_id"):
            raise RegionTargetError("sibling pair identity mismatch")
        if supervision.patch_eligibility(vulnerable_sibling, record) != "eligible":
            raise RegionTargetError("no verified patch contract")
        ranges = tuple(fixed_changed_ranges(vulnerable_sibling["input"]["code"], record["input"]["code"]))
        source = "visible_post_fix_changes"
    else:
        raise RegionTargetError("unknown decision")
    if not ranges or any(not valid_span(start, end, lines) for start, end in ranges):
        raise RegionTargetError("missing or out-of-bounds visible region")
    return RegionCandidate(ranges, source)
