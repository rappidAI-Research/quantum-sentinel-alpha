"""Region candidates from already governance-verified Garden records."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from sentinel.eval import g1_contract as contract
from sentinel.eval.parse import parse_region_output
from sentinel.eval.patch import parse_patch
from sentinel.eval.prompt import build_messages
from sentinel.garden import code, render, supervision

BASE_DATA_SHA256 = "51ab4c9d54ea8139311877533a9aadf8b831ce4e70337279effa16cef7a12e9a"
BASE_MANIFEST_SHA256 = "ca7b9cd43c4c99515ecf269d842cb99d4a5f1ab39de3a436eb38febc41ffee54"
REVIEW_BASES = {"visible_deletion_site", "visible_control", "visible_decision_context"}


@dataclass(frozen=True)
class RegionCandidate:
    ranges: contract.Region
    source: str


class RegionTargetError(ValueError):
    """No defensible automatic G1 region candidate."""


def fixed_changed_ranges(before: str, after: str) -> list[tuple[int, int]]:
    """One-based inclusive changed lines in the fixed *excerpt*, without deletion anchors."""
    return [
        (j1 + 1, j2) for tag, _, _, j1, j2 in SequenceMatcher(
            None, before.splitlines(), after.splitlines(), autojunk=False,
        ).get_opcodes() if tag in {"replace", "insert"} and j1 < j2
    ]


def _union(ranges: list[tuple[int, int]], lines: int) -> contract.Region:
    if not ranges or any(not contract.valid_span(a, b, lines) for a, b in ranges):
        raise RegionTargetError("missing or out-of-bounds visible region")
    merged: list[tuple[int, int]] = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return tuple(merged)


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
    text = record["input"]["code"]
    lines = len(text.splitlines())
    target = record["target"]
    location = manifest_row.get("localization") or {}
    decision = target["decision"]
    if decision == "finding":
        primary = (target.get("start_line"), target.get("end_line"))
        sites = location.get("sites", [])
        if not isinstance(sites, list) or any(not isinstance(s, (list, tuple)) or len(s) != 2 for s in sites):
            raise RegionTargetError("invalid verified finding sites")
        ranges = _union([primary, *(tuple(s) for s in sites)], lines)
        return RegionCandidate(ranges, "finding_span")
    if decision == "abstain":
        line = location.get("call_line")
        return RegionCandidate(_union([(line, line)], lines), "abstention_call_line")
    if decision != "no_finding" or record["kind"] != "post_fix":
        raise RegionTargetError("no verified region for record kind")
    if vulnerable_sibling is None:
        raise RegionTargetError("no approved vulnerable sibling")
    if not record.get("pair_id") or record["pair_id"] != vulnerable_sibling.get("pair_id"):
        raise RegionTargetError("sibling pair identity mismatch")
    if supervision.patch_eligibility(vulnerable_sibling, record) != "eligible":
        raise RegionTargetError("no verified patch contract")

    patch = vulnerable_sibling["target"]["patch"]
    _, hunks = parse_patch(patch, vulnerable_sibling["input"]["file"])
    changed = [(line, line) for hunk in hunks for line in hunk.added]
    return fixed_region(vulnerable_sibling["input"]["code"], text, record["input"]["language"], changed)


def fixed_region(before: str, text: str, language: str,
                 changed: list[tuple[int, int]] | None = None) -> RegionCandidate:
    """Compare two already verified snapshots of the same approved/eligible pair."""
    if before == text:
        raise RegionTargetError("visible excerpts are identical")
    if code.normalized_sha256(language, before) == code.normalized_sha256(language, text):
        raise RegionTargetError("visible excerpts are identical after normalization")
    if changed is None:
        changed = fixed_changed_ranges(before, text)
    if not changed:
        raise RegionTargetError("deletion-only or no visible changed lines")
    noise = code.noise_lines(language, text)
    ranges = [(line, line) for first, last in changed for line in range(first, last + 1) if line not in noise]
    if not ranges:
        raise RegionTargetError("no visible changed code lines after excluding noise")
    return RegionCandidate(_union(ranges, len(text.splitlines())), "visible_post_fix_changes")


def load_reviews(path: Path | None, base_sha: str, manifest_sha: str) -> dict[str, dict[str, Any]]:
    """Load a local, code-free reviewer attestation bound to the exact approved dataset."""
    if path is None:
        return {}
    from sentinel.eval.preflight import refuse_protected

    refuse_protected(path, [])
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=contract.unique_fields)
    if (not isinstance(raw, dict) or set(raw) != {"schema_version", "base_data_sha256", "manifest_sha256", "reviews"}
            or raw["schema_version"] != "g1-region-reviews-v1" or raw["base_data_sha256"] != base_sha
            or raw["manifest_sha256"] != manifest_sha or not isinstance(raw["reviews"], list)):
        raise RegionTargetError("region reviews must match the verified base-data and manifest digests")
    reviews = {}
    for row in raw["reviews"]:
        if not isinstance(row, dict) or set(row) != {"record_id", "input_sha256", "region", "basis", "reviewer", "date"}:
            raise RegionTargetError("unexpected region review fields")
        rid = row["record_id"]
        if (not isinstance(rid, str) or rid in reviews or not isinstance(row["basis"], str)
                or row["basis"] not in REVIEW_BASES or not isinstance(row["date"], str)
                or not isinstance(row["reviewer"], str) or not row["reviewer"].strip()
                or not isinstance(row["input_sha256"], str)
                or len(row["input_sha256"]) != 64):
            raise RegionTargetError("invalid or duplicate local region review")
        date.fromisoformat(row["date"])
        reviews[rid] = row
    return reviews


def derive_regions(records: list[dict[str, Any]], manifest: dict[str, Any], reviews: dict[str, dict[str, Any]],
                   *, diagnostic: bool = False) -> tuple[dict[str, RegionCandidate], dict[str, str], set[str]]:
    """Resolve the full verified cohort or return explicit failures (per split)."""
    siblings = supervision.pairs_by_id(records)
    regions, unresolved, used = {}, {}, set()
    for record in records:
        rid = record["record_id"]
        row = manifest[rid]
        if record.get("localization") != row.get("localization"):
            raise RegionTargetError("localization manifest mismatch")
        if record.get("pair_id"):
            pair = siblings[record["pair_id"]]
            sibling = pair.get("vulnerable")
        else:
            sibling = None
        try:
            candidate = region_candidate(record, row, sibling)
        except RegionTargetError as exc:
            review = reviews.get(rid)
            # Review can establish visible evidence in a fixed excerpt, not repair corruption
            # or contradict two literally indistinguishable labelled inputs.
            identical_input = sibling is not None and sibling["input"] == record["input"]
            reasons = {"no approved vulnerable sibling", "deletion-only or no visible changed lines",
                       "no visible changed code lines after excluding noise", "visible excerpts are identical",
                       "visible excerpts are identical after normalization"}
            if review and record["kind"] == "post_fix" and str(exc) in reasons and not identical_input:
                if review["input_sha256"] != row["supervision"]["input_sha256"]:
                    raise RegionTargetError("review input digest does not match the manifest")
                ranges = contract.checked_regions(review["region"], len(record["input"]["code"].splitlines()))
                candidate = RegionCandidate(ranges, "reviewed_visible_fixed_region")
                used.add(rid)
            else:
                unresolved[rid] = "identical model input with opposite labels" if identical_input else str(exc)
                continue
        regions[rid] = candidate
    if unresolved and not diagnostic:
        raise RegionTargetError(f"{len(unresolved)} unresolved regions: {dict(sorted(Counter(unresolved.values()).items()))}")
    return regions, unresolved, used


def to_region_example(record: dict[str, Any], candidate: RegionCandidate) -> dict[str, Any]:
    case = {"case_id": record["record_id"], **record["input"]}
    payload = {"region": contract.region_objects(candidate.ranges), **json.loads(render.assistant_reply(record))}
    reply = json.dumps(payload, ensure_ascii=False)
    messages = build_messages(case, contract.PROMPT_VERSION)
    parsed = parse_region_output(reply, case)
    if parsed.error or parsed.prediction["decision"] != record["target"]["decision"]:
        raise RegionTargetError(f"{record['record_id']}: rendered region-first target violates the output contract")
    return {"record_id": record["record_id"], "task": "detection", "prompt_version": contract.PROMPT_VERSION,
            "render_version": contract.RENDER_VERSION, "messages": [*messages, {"role": "assistant", "content": reply}]}
