import pytest

from sentinel.garden import g1_regions


def example(decision, *, code="a\nb\nc", localization=None, **target):
    return {
        "record_id": "r", "split": "train", "pair_id": "p",
        "input": {"code": code}, "localization": localization,
        "target": {"decision": decision, **target},
    }


def manifest(record):
    return {k: record[k] for k in ("record_id", "split", "localization")}


def test_finding_uses_existing_target_span():
    record = example("finding", start_line=2, end_line=3)
    assert g1_regions.region_candidate(record, manifest(record)).ranges == ((2, 3),)


def test_abstain_uses_manifest_bound_call_line():
    record = example("abstain", localization={"call_line": 2})
    assert g1_regions.region_candidate(record, manifest(record)).ranges == ((2, 2),)
    with pytest.raises(g1_regions.RegionTargetError, match="localization manifest mismatch"):
        g1_regions.region_candidate(record, {**manifest(record), "localization": {"call_line": 1}})


def test_disjoint_fixed_ranges_preserve_visible_coordinates(monkeypatch):
    record = example("no_finding", code="x\nb\ny")
    sibling = example("finding")
    monkeypatch.setattr(g1_regions.supervision, "patch_eligibility", lambda *_: "eligible")
    assert g1_regions.region_candidate(record, manifest(record), sibling).ranges == ((1, 1), (3, 3))


def test_unresolved_negative_fails_closed(monkeypatch):
    record = example("no_finding", code="a\nc")
    sibling = example("finding")
    monkeypatch.setattr(g1_regions.supervision, "patch_eligibility", lambda *_: "eligible")
    with pytest.raises(g1_regions.RegionTargetError, match="no approved vulnerable sibling"):
        g1_regions.region_candidate(record, manifest(record))
    with pytest.raises(g1_regions.RegionTargetError, match="missing or out-of-bounds"):
        g1_regions.region_candidate(record, manifest(record), sibling)


def test_out_of_bounds_and_protected_splits_refused():
    record = example("finding", start_line=2, end_line=4)
    with pytest.raises(g1_regions.RegionTargetError, match="out-of-bounds"):
        g1_regions.region_candidate(record, manifest(record))
    record["split"] = "development"
    with pytest.raises(g1_regions.RegionTargetError, match="not a permitted split"):
        g1_regions.region_candidate(record, manifest(record))
