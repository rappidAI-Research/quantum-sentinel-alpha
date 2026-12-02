"""Read-only, CPU-only readiness audit for DSO1 G1.

Run from the repository root: python -m sentinel.eval.g1_preflight
No training targets are emitted or changed. A geometrically valid region is
not evidence of semantic relevance or independent human adjudication.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from sentinel.eval.dso1_audit import pair_profile
from sentinel.eval.g1_contract import valid_span
from sentinel.garden import supervision
from sentinel.garden.g1_regions import BASE_DATA_SHA256, BASE_MANIFEST_SHA256, derive_regions, fixed_changed_ranges, load_reviews
from sentinel.train.data import TrainingData, VerifiedRecords, load_training_data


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


def load_frozen_audit_data() -> tuple[TrainingData, VerifiedRecords]:
    data = load_training_data(Path("configs/garden/seed_v6.yaml"), tasks=("detection", "patch"), retain_records=True)
    if data.sha256 != BASE_DATA_SHA256:
        raise SystemExit("STOP: Garden v6 identity differs from E2.")
    bundle = data.verified_records
    assert bundle is not None
    if bundle.manifest_sha256 != BASE_MANIFEST_SHA256:
        raise SystemExit("STOP: Garden v6 committed manifest differs from the frozen G1 baseline.")
    return data, bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region-reviews", type=Path)
    parser.add_argument("--review-queue", action="store_true", help="include local ID, reason and input digest; still no code")
    parser.add_argument("--references", action="store_true", help="also read existing E2/X-S step-200 scores")
    args = parser.parse_args()
    data, bundle = load_frozen_audit_data()
    reviews = load_reviews(args.region_reviews, data.sha256, bundle.manifest_sha256)
    report: dict[str, Any] = {
        "status": "diagnostic_only_not_training_authorization",
        "base_data_sha256": data.sha256,
        "manifest_sha256": bundle.manifest_sha256,
        "examples_by_task": data.examples_by_task,
        "splits": {},
    }
    for split, records in (("train", bundle.train), ("validation", bundle.validation)):
        candidates, unresolved, applied = derive_regions(records, bundle.manifest, reviews, diagnostic=True)
        distribution = {label: Counter(len(candidates[r["record_id"]].ranges) for r in records
                                       if r["target"]["decision"] == label and r["record_id"] in candidates)
                        for label in ("finding", "no_finding", "abstain")}
        profile = inspect_records(records)
        profile.update(resolved=len(candidates), reviewed=len(applied), remaining=len(unresolved),
                       unresolved_reasons=dict(Counter(unresolved.values())),
                       ranges_per_decision=distribution)
        if args.review_queue:
            profile["review_queue"] = [
                {"record_id": rid, "input_sha256": bundle.manifest[rid]["supervision"]["input_sha256"], "reason": reason}
                for rid, reason in sorted(unresolved.items())
            ]
        report["splits"][split] = profile
    if args.references:
        from sentinel.eval.g1_compare import reference_summary

        try:
            report["step_200_references"] = reference_summary(bundle)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            report["reference_blocker"] = str(exc)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
