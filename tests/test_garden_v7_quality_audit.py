"""Synthetic semantic qualifications must survive the duplicate-code audit."""
from copy import deepcopy
import json

import pytest

from sentinel.garden import v7_quality as quality
from sentinel.garden._v7_fact_worker import analyze
from sentinel.garden.v7_semantics import build_sidecar
from tests.test_garden_v7_quality import bundle_with


@pytest.mark.parametrize("change", [
    {"assumptions": ["Synthetic premise: the caller passes externally controlled input."]},
    {"role": "security_precondition"},
])
def test_same_code_different_semantic_qualification_is_reported(change):
    bundle, _ = bundle_with(2, 0)
    packets = {r["record_id"]: analyze({"code": r["input"]["code"],
               "language": r["input"]["language"], "start_line": 1}) for r in bundle.train}
    original = build_sidecar(bundle, "c" * 64, packets)
    claims = {}
    for row in original["records"]:
        claim = deepcopy(row["semantic_claims"][0])
        claim.update(text="Synthetic local behavior assertion.", role="program_behavior",
                     status="pending", evidence_domain="visible_semantics", assumptions=[])
        claims[row["original"]["record_id"]] = [claim]
    baseline = build_sidecar(bundle, "c" * 64, packets, claims_by_record=claims)
    before = quality.audit_quality(bundle, baseline)[0]
    assert before["semantic_evidence"]["same_code_annotation_variation_groups"] == 0

    # Same visible code in two repository groups; only the semantic qualification changes.
    a, b = bundle.train[0], bundle.train[3]
    assert a["input"]["code"] == b["input"]["code"]
    claims[b["record_id"]][0].update(change)
    revised = build_sidecar(bundle, "c" * 64, packets, claims_by_record=claims)
    snapshot = deepcopy((bundle, revised))
    public, private = quality.audit_quality(bundle, revised)
    assert public["semantic_evidence"]["same_code_annotation_variation_groups"] == 1
    assert {a["record_id"], b["record_id"]} in [
        set(ids) for ids in private["same_code_annotation_variation_ids"]]
    assert (bundle, revised) == snapshot
    assert "Synthetic premise" not in json.dumps(public)
    assert public["exclusions"]["records_removed"] == 0
