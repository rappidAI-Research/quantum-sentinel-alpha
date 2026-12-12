"""Synthetic review/selection regressions; no real records or human approvals."""
from copy import deepcopy

import pytest

from sentinel.garden import v7_review as review
from sentinel.garden import v7_semantics as sem
from sentinel.garden.supervision import canonical_sha256
from sentinel.garden.v7_semantics import SemanticError
from tests.test_garden_v7_review import _paired_review_fixture, approved_review
from tests.test_garden_v7_semantics import BASE, semantic_candidate, semantic_fixture
from sentinel.train.data import VerifiedRecords


def test_historical_review_package_stays_exactly_reproducible():
    bundle, facts, _ = _paired_review_fixture()
    sidecar = sem.build_sidecar(bundle, BASE, facts)
    package = review.build_review_package(sidecar, bundle, sample_size=48, seed=1234)
    # Frozen synthetic v1 package: future policy changes must use a new version.
    assert canonical_sha256(package) == "bd5a5e5042e07b2426dc7f0ecc841c871ecd79796196dea3684af4d3441bda2e"


@pytest.mark.parametrize("intermediate", ["defer", "reject"])
def test_unresolved_dispute_cannot_be_cleared_through_an_intermediate_snapshot(tmp_path, intermediate):
    _, _, sidecar = semantic_candidate()
    disputed = approved_review(sidecar["records"][0])
    disputed.update(decision="dispute", label_status="disputed")
    first_path = tmp_path / "disputed.json"
    first = review.append_review_version(review.empty_ledger(sidecar), disputed, sidecar, first_path)
    frozen_bytes = first_path.read_bytes()
    transition = deepcopy(disputed)
    transition.update(decision=intermediate, label_status="unverifiable")
    with pytest.raises(SemanticError, match="explicit adjudication"):
        review.append_review_version(first, transition, sidecar, tmp_path / "cleared.json")
    assert not (tmp_path / "cleared.json").exists()
    assert first_path.read_bytes() == frozen_bytes

    # A human can defer/reject while explicitly retaining the unresolved dispute.
    transition["label_status"] = "disputed"
    second = review.append_review_version(first, transition, sidecar, tmp_path / "pending.json")
    approved = approved_review(sidecar["records"][0])
    with pytest.raises(SemanticError, match="explicit adjudication"):
        review.append_review_version(second, approved, sidecar, tmp_path / "unresolved-approval.json")
    approved["dispute_resolution"] = "Synthetic explicit adjudication; no real review."
    third = review.append_review_version(second, approved, sidecar, tmp_path / "adjudicated.json")
    assert review.reviewed_rows(sidecar, third)["sample"]["eligibility"]["semantic_training"]


def test_explicit_adjudication_can_resolve_a_dispute_before_a_later_approval(tmp_path):
    _, _, sidecar = semantic_candidate()
    disputed = approved_review(sidecar["records"][0])
    disputed.update(decision="dispute", label_status="disputed")
    first = review.append_review_version(review.empty_ledger(sidecar), disputed, sidecar, tmp_path / "first.json")
    deferred = deepcopy(disputed)
    deferred.update(decision="defer", label_status="supported",
                    dispute_resolution="Synthetic resolved disagreement; other review work remains.")
    second = review.append_review_version(first, deferred, sidecar, tmp_path / "second.json")
    assert not review.reviewed_rows(sidecar, second)["sample"]["eligibility"]["semantic_training"]
    third = review.append_review_version(second, approved_review(sidecar["records"][0]), sidecar, tmp_path / "third.json")
    assert review.reviewed_rows(sidecar, third)["sample"]["eligibility"]["semantic_training"]


def _many_strata_fixture():
    template, packet, _ = semantic_fixture()
    records, manifest, facts = [], {}, {}
    for language, count in (("go", 440), ("python", 24), ("javascript", 24), ("typescript", 1)):
        for i in range(count):
            record = deepcopy(template.train[0])
            rid = f"synthetic-{language}-{i}"
            record["record_id"] = rid
            record["input"]["language"] = language
            record["input"]["context"] = "Synthetic context" if i % 2 else ""
            record["target"]["cwe"] = f"CWE-{100 + i}"
            if language != "go" and i % 3:
                record["target"].update(decision="no_finding" if i % 3 == 1 else "abstain",
                                        cwe=None, start_line=None, end_line=None)
            if i % 3 == 1:
                record["provenance"]["source_kind"] = "tool_test"
            elif i % 3 == 2:
                record["provenance"]["fix_evidence"] = "nvd_reference"
            # Only Python rows use actual Python mechanical observations. Other
            # languages deliberately have no parser packet; this is metadata sampling.
            if language == "python" and i % 2:
                facts[rid] = packet["sample"]
            records.append(record)
            manifest[rid] = {"supervision": {"input_sha256": canonical_sha256(record["input"])}}
    held = deepcopy(records[-1])
    held.update(record_id="synthetic-validation", split="validation")
    manifest[held["record_id"]] = {"supervision": {"input_sha256": canonical_sha256(held["input"])}}
    bundle = VerifiedRecords(records, [held], manifest, template.manifest_sha256, template.validation_export_sha256)
    return bundle, facts, sem.build_sidecar(bundle, BASE, facts)


def test_future_sampler_covers_rare_languages_and_categories_despite_430_plus_strata():
    bundle, _, sidecar = _many_strata_fixture()
    legacy = review.build_review_package(sidecar, bundle, sample_size=48, seed=1234)
    assert legacy["policy"]["strata"] > 430
    assert {c["visible_input"]["language"] for c in legacy["cases"]} == {"go"}
    future = review.build_review_package(sidecar, bundle, sample_size=48, seed=1234,
                                         selection_policy="training-balanced-v2")
    assert future["schema_version"] == "garden-v7-review-package-v2"
    assert future["policy"]["initial_stratified_count"] == 48
    assert future["policy"]["initial_coverage"]["language"]["selected"] == {
        "go": 16, "javascript": 16, "python": 15, "typescript": 1}
    for name in ("language", "label", "source", "parser", "context"):
        assert future["policy"]["initial_coverage"][name]["missing_categories"] == []
    assert all(c["review_metadata"]["original"]["split"] == "train" for c in future["cases"])
    assert all(c["review_form"]["attestation"] is None for c in future["cases"])
    assert future == review.build_review_package(sidecar, bundle, sample_size=48, seed=1234,
                                                 selection_policy="training-balanced-v2")
    bundle.train.reverse()
    sidecar["records"].reverse()
    reordered = review.build_review_package(sidecar, bundle, sample_size=48, seed=1234,
                                            selection_policy="training-balanced-v2")
    assert reordered["cases"] == future["cases"]
    assert reordered["policy"] == future["policy"]


def test_future_pair_closure_and_mandatory_additions_stay_train_only():
    bundle, facts, claims = _paired_review_fixture()
    sidecar = sem.build_sidecar(bundle, BASE, facts)
    future = review.build_review_package(sidecar, bundle, sample_size=1, selection_policy="training-balanced-v2")
    assert {c["binding"]["record_id"] for c in future["cases"]} == {"train-fixed", "train-vulnerable"}
    assert future["policy"]["initial_stratified_count"] == future["policy"]["added_pair_members"] == 1
    assert sum(c["sampled"] for c in future["cases"]) == 1
    claims[0]["status"] = "contradicted"
    disputed = sem.build_sidecar(bundle, BASE, facts, claims_by_record={"train-vulnerable": claims})
    added = review.build_review_package(disputed, bundle, sample_size=0, selection_policy="training-balanced-v2")
    assert added["policy"]["added_mandatory_records"] == added["policy"]["added_pair_members"] == 1
    assert added["policy"]["initial_coverage"]["language"]["missing_categories"] == ["python"]
    with pytest.raises(SemanticError, match="known governed"):
        review.build_review_package(sidecar, bundle, selection_policy="training-balanced-v2",
                                    mandatory_record_ids=["validation-unrelated"])
    validation_claims = deepcopy(next(r for r in sidecar["records"]
                                     if r["original"]["record_id"] == "validation-unrelated")["semantic_claims"])
    validation_claims[0]["status"] = "contradicted"
    validation_dispute = sem.build_sidecar(bundle, BASE, facts,
        claims_by_record={"validation-unrelated": validation_claims})
    assert review.build_review_package(validation_dispute, bundle, sample_size=0,
        selection_policy="training-balanced-v2")["cases"] == []


def test_future_base_draws_do_not_depend_on_candidate_or_claim_outcomes():
    bundle, facts, claims = _paired_review_fixture()
    base = sem.build_sidecar(bundle, BASE, facts)
    claims[0]["status"] = "contradicted"
    changed = sem.build_sidecar(bundle, BASE, facts, claims_by_record={"train-vulnerable": claims})
    selections = []
    for sidecar in (base, changed):
        package = review.build_review_package(sidecar, bundle, sample_size=1, seed=1234,
                                              selection_policy="training-balanced-v2")
        selections.append({c["binding"]["record_id"] for c in package["cases"] if c["sampled"]})
    assert selections[0] == selections[1]


def test_unknown_sampling_policy_is_refused():
    bundle, _, sidecar = semantic_fixture()
    with pytest.raises(SemanticError, match="unknown review selection"):
        review.build_review_package(sidecar, bundle, selection_policy="automatic")


@pytest.mark.parametrize("line_count,trailing_newline,separator,expected", [
    (60, False, "", "short"), (60, True, "", "short"),
    (61, False, "", "long"), (61, True, "", "long"),
    (60, False, "\u2028\u2029", "short"), (60, True, "\u2028\u2029", "short"),
])
def test_future_length_bucket_uses_lf_lines_without_a_phantom_trailing_line(
        line_count, trailing_newline, separator, expected):
    bundle, _, _ = semantic_fixture()
    record = bundle.train[0]
    record["input"]["code"] = "\n".join([f'value = "a{separator}b"'] * line_count) + ("\n" if trailing_newline else "")
    bundle.manifest["sample"]["supervision"]["input_sha256"] = canonical_sha256(record["input"])
    sidecar = sem.build_sidecar(bundle, BASE)
    package = review.build_review_package(sidecar, bundle, sample_size=1,
                                         selection_policy="training-balanced-v2")
    assert package["policy"]["initial_coverage"]["length"]["selected"] == {expected: 1}
    assert "Repository diversity is not guaranteed" in package["policy"]["coverage_limit"]
