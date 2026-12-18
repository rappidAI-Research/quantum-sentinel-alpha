from sentinel.eval.g1_preflight import fixed_changed_ranges, inspect_records, valid_span


def test_span_requires_visible_inclusive_integer_coordinates():
    assert valid_span(1, 3, 3)
    assert valid_span(3, 3, 3)
    for start, end in [(0, 1), (2, 1), (1, 4), (True, 1), (None, 1), ("1", 1)]:
        assert not valid_span(start, end, 3)


def test_fixed_ranges_are_post_fix_coordinates():
    assert fixed_changed_ranges("a\nb\nc", "a\nx\ny\nc") == [(2, 3)]
    assert fixed_changed_ranges("a\nb", "a\nx\nb") == [(2, 2)]


def test_deletion_only_and_identical_code_have_no_invented_region():
    assert fixed_changed_ranges("a\nx\nb", "a\nb") == []
    assert fixed_changed_ranges("a\nb", "a\nb") == []


def test_disjoint_changes_remain_disjoint():
    assert fixed_changed_ranges("a\nb\nc\nd\ne", "x\nb\nc\ny\ne") == [(1, 1), (4, 4)]


def test_audit_reports_invalid_and_missing_regions_without_code():
    def record(decision, **target):
        return {
            "kind": decision, "pair_id": None,
            "input": {"code": "a\nb"}, "target": {"decision": decision, **target},
            "provenance": {},
        }

    result = inspect_records([
        record("finding", start_line=1, end_line=2),
        record("finding", start_line=0, end_line=1),
        record("abstain"),
        record("abstain", localization={"call_line": 2}),
        record("no_finding"),
    ])
    counts = result["counts"]
    assert result["records"] == 5
    assert counts["finding_span_valid"] == 1
    assert counts["finding_span_invalid"] == 1
    assert counts["abstain_call_line_valid"] == 1
    assert counts["abstain_call_line_missing_invalid_or_conflicting"] == 1
    assert counts["negative_without_vulnerable_pair"] == 1
