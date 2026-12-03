"""Synthetic review attestations only; no real approvals or private cases."""
from copy import deepcopy
import json
import stat

import pytest

from sentinel.garden import v7_review as review
from sentinel.garden import v7_semantics as sem
from sentinel.garden.supervision import canonical_sha256
from tests.test_garden_v7_semantics import BASE, semantic_candidate, semantic_fixture


def approved_review(row):
    """Explicit fake human attestations in a public synthetic test fixture."""
    return {"binding": review.review_binding(row),
            "reviewer": {"id": "SYNTHETIC TEST PERSON", "type": "human", "independent": True,
                         "qualified": True, "qualification": "Synthetic security reviewer fixture; not a real review."},
            "timestamp": "2026-12-03T00:00:00Z", "attestation": review.REVIEW_ATTESTATION,
            "decision": "approve", "checks": {key: True for key in review.CHECKS}, "label_status": "supported",
            "justification": "Explicit synthetic label and input assessment.",
            "claim_reviews": [{"claim_id": c["claim_id"], "status": "supported", "justification": "Synthetic explicit claim assessment.",
                               "fact_refs": c["fact_refs"]} for c in row["semantic_claims"]],
            "dispute_resolution": None,
            "negative_scope": "verified_specific_correction" if row["original"]["label"]["decision"] == "no_finding" else None}


def ledger_for(sidecar):
    ledger = review.empty_ledger(sidecar)
    ledger["reviews"] = [approved_review(row) for row in sidecar["records"]]
    return ledger


@pytest.mark.parametrize("decision", ["finding", "no_finding", "abstain"])
def test_only_explicit_reviewed_semantics_eligible(decision):
    _, _, sidecar = semantic_candidate(decision)
    states = review.reviewed_rows(sidecar, review.empty_ledger(sidecar))
    assert states["sample"]["status"] == "pending"
    assert states["sample"]["evidence"] is None
    assert not states["sample"]["eligibility"]["semantic_training"]
    states = review.reviewed_rows(sidecar, ledger_for(sidecar))
    assert states["sample"]["status"] == "approved"
    assert states["sample"]["evidence"] == sidecar["records"][0]["candidate"]["text"]
    assert states["sample"]["eligibility"]["semantic_training"]


def test_source_approval_and_single_attestation_cannot_upgrade_ast_inventory():
    _, _, sidecar = semantic_fixture()
    with pytest.raises(sem.SemanticError, match="mechanical facts alone"):
        review.validate_ledger(ledger_for(sidecar), sidecar)


@pytest.mark.parametrize("field,value", [("type", "ai"), ("qualified", False), ("independent", False), ("id", ""), ("qualification", "")])
def test_independent_qualified_human_is_required(field, value):
    _, _, sidecar = semantic_candidate()
    ledger = ledger_for(sidecar)
    ledger["reviews"][0]["reviewer"][field] = value
    with pytest.raises(sem.SemanticError):
        review.validate_ledger(ledger, sidecar)


@pytest.mark.parametrize("check", sorted(review.CHECKS))
@pytest.mark.parametrize("value", [False, "unknown", 1])
def test_unknown_or_negative_semantic_checks_fail_closed(check, value):
    _, _, sidecar = semantic_candidate()
    ledger = ledger_for(sidecar)
    ledger["reviews"][0]["checks"][check] = value
    with pytest.raises(sem.SemanticError):
        review.validate_ledger(ledger, sidecar)


def test_unsupported_claims_disputed_labels_and_missing_reviews_refused():
    _, _, sidecar = semantic_candidate()
    for mutate in [lambda r: r.update(label_status="disputed"),
                   lambda r: r["claim_reviews"][0].update(status="unsupported"),
                   lambda r: r["claim_reviews"].pop(),
                   lambda r: r["claim_reviews"][0].update(justification=""),
                   lambda r: r.update(attestation=""),
                   lambda r: r["binding"].update(source_sha256="f" * 64)]:
        ledger = ledger_for(sidecar)
        mutate(ledger["reviews"][0])
        with pytest.raises(sem.SemanticError):
            review.validate_ledger(ledger, sidecar)


def test_negative_review_requires_limited_scope():
    _, _, sidecar = semantic_candidate("no_finding")
    ledger = ledger_for(sidecar)
    ledger["reviews"][0]["negative_scope"] = None
    with pytest.raises(sem.SemanticError, match="limited security scope"):
        review.validate_ledger(ledger, sidecar)


def test_contradictions_force_review_even_with_zero_sampling_and_need_adjudication():
    bundle, facts, sidecar = semantic_candidate()
    claims = deepcopy(sidecar["records"][0]["semantic_claims"])
    claims[0]["status"] = "contradicted"
    sidecar = sem.build_sidecar(bundle, BASE, facts, claims_by_record={"sample": claims})
    package = review.build_review_package(sidecar, bundle, sample_size=0)
    assert len(package["cases"]) == 1 and package["cases"][0]["mandatory"]
    ledger = ledger_for(sidecar)
    with pytest.raises(sem.SemanticError, match="adjudication"):
        review.validate_ledger(ledger, sidecar)
    ledger["reviews"][0]["dispute_resolution"] = "Explicit synthetic resolution under the stated assumptions."
    review.validate_ledger(ledger, sidecar)


def test_review_package_has_numbered_source_separate_metadata_no_prediction_or_approvals():
    bundle, _, sidecar = semantic_candidate()
    package = review.build_review_package(sidecar, bundle, sample_size=1, seed=3)
    assert package == review.build_review_package(sidecar, bundle, sample_size=1, seed=3)
    case = package["cases"][0]
    assert "1 | def lookup" in case["visible_input"]["numbered_source"]
    assert "target" not in case["visible_input"] and "cwe" not in case["visible_input"]
    assert case["review_metadata"]["original"]["label"]["cwe"] == "CWE-89"
    assert "prediction" not in json.dumps(package)
    assert case["review_form"]["attestation"] is None and case["review_form"]["reviewer"] is None
    assert package["historical_147_review_state"] == "unchanged_unresolved"


def test_review_versions_are_private_immutable_and_atomic(tmp_path):
    _, _, sidecar = semantic_candidate()
    empty = review.empty_ledger(sidecar)
    path = tmp_path / "reviews-v1.json"
    result = review.append_review_version(empty, approved_review(sidecar["records"][0]), sidecar, path)
    assert review.load_ledger(path, sidecar) == result
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert empty["reviews"] == []
    prior = path.read_bytes()
    with pytest.raises(sem.SemanticError, match="new non-symlink"):
        review.append_review_version(empty, approved_review(sidecar["records"][0]), sidecar, path)
    assert prior == path.read_bytes()
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(sem.SemanticError):
        review.append_review_version(empty, approved_review(sidecar["records"][0]), sidecar, link)
    assert not list(tmp_path.glob(".semantic-review-*"))


def test_activation_is_separate_exact_and_never_implicit_in_review():
    _, _, sidecar = semantic_candidate()
    ledger = ledger_for(sidecar)
    expected = {"sidecar_sha256": canonical_sha256(sidecar), "review_sha256": canonical_sha256(ledger),
                "cohort_sha256": "a" * 64, "protocol_sha256": "b" * 64}
    with pytest.raises(sem.SemanticError):
        review.validate_activation_receipt(ledger, expected)
    receipt = {"schema_version": "garden-v7-activation-v1", "bindings": expected,
               "actor": {"id": "SYNTHETIC TEST OWNER", "type": "human"}, "decision": "activate",
               "attestation": review.ACTIVATION_ATTESTATION, "timestamp": "2026-12-03T00:00:00Z"}
    assert review.validate_activation_receipt(receipt, expected) == canonical_sha256(receipt)
    with pytest.raises(sem.SemanticError):
        review.validate_activation_receipt(receipt, {**expected, "cohort_sha256": "c" * 64})


def test_cli_reloads_governance_and_imports_only_supplied_review(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from sentinel.garden import g1_regions
    from sentinel.train import data
    bundle, _, sidecar = semantic_candidate()
    supplied = approved_review(sidecar["records"][0])
    source = tmp_path / "candidates.json"
    form = tmp_path / "human-review.json"
    output = tmp_path / "reviews-v1.json"
    source.write_text(json.dumps(sidecar))
    form.write_text(json.dumps(supplied))
    calls = []
    def reload_governed(path, **kwargs):
        calls.append((path, kwargs))
        return SimpleNamespace(verified_records=bundle, sha256=BASE)
    monkeypatch.setattr(data, "load_training_data", reload_governed)
    monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", BASE)
    monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", bundle.manifest_sha256)
    args = ["--sidecar", str(source), "--review-input", str(form), "--output", str(output)]
    review.main(args)
    assert calls[0][1] == {"tasks": ("detection", "patch"), "retain_records": True}
    assert review.load_ledger(output, sidecar)["reviews"] == [supplied]
    assert "Training activation remains separate" in capsys.readouterr().out
    # Revocation must stop the same workflow before publishing any review.
    output.unlink()
    def revoked(*args, **kwargs):
        raise data.GovernanceError("synthetic revoked source")
    monkeypatch.setattr(data, "load_training_data", revoked)
    with pytest.raises(SystemExit) as exc:
        review.main(args)
    assert exc.value.code == 2 and not output.exists()
    assert "synthetic revoked source" not in capsys.readouterr().err


def test_cli_rejects_nonfrozen_cohort_before_opening_review_files(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from sentinel.train import data
    bundle, _, _ = semantic_fixture()
    monkeypatch.setattr(data, "load_training_data", lambda *a, **k: SimpleNamespace(verified_records=bundle, sha256="e" * 64))
    output = tmp_path / "ledger.json"
    with pytest.raises(SystemExit) as exc:
        review.main(["--sidecar", str(tmp_path / "missing.json"), "--review-input", str(tmp_path / "missing-review.json"), "--output", str(output)])
    assert exc.value.code == 2 and not output.exists()


def test_explicit_rereview_resolves_dispute_only_in_new_linked_snapshot(tmp_path):
    _, _, sidecar = semantic_candidate()
    supplied = approved_review(sidecar["records"][0])
    dispute = {**deepcopy(supplied), "decision": "dispute", "label_status": "disputed"}
    first_path, second_path = tmp_path / "v1.json", tmp_path / "v2.json"
    first = review.append_review_version(review.empty_ledger(sidecar), dispute, sidecar, first_path)
    original_bytes = first_path.read_bytes()
    with pytest.raises(sem.SemanticError, match="explicit adjudication"):
        review.append_review_version(first, supplied, sidecar, second_path)
    assert not second_path.exists()
    supplied["dispute_resolution"] = "Synthetic explicit adjudication superseding the earlier dispute."
    second = review.append_review_version(first, supplied, sidecar, second_path)
    assert second["previous_ledger_sha256"] == canonical_sha256(first)
    assert second["reviews"] == [supplied]
    assert first["reviews"] == [dispute] and first_path.read_bytes() == original_bytes
    assert review.reviewed_rows(sidecar, second)["sample"]["status"] == "approved"


def _paired_review_fixture():
    from sentinel.train.data import VerifiedRecords
    left, left_facts, annotated = semantic_candidate("finding", "train-vulnerable")
    right, right_facts, _ = semantic_fixture("no_finding", "train-fixed")
    other, other_facts, _ = semantic_fixture("finding", "validation-unrelated", "validation")
    # Deliberately reuse a pair ID across splits to test the package's local
    # boundary even when passed a hand-built synthetic VerifiedRecords bundle.
    for record in [*left.train, *right.train, *other.validation]:
        record["pair_id"] = "synthetic-pair"
    bundle = VerifiedRecords([*left.train, *right.train], other.validation,
                             {**left.manifest, **right.manifest, **other.manifest},
                             left.manifest_sha256, left.validation_export_sha256)
    facts = {**left_facts, **right_facts, **other_facts}
    claims = annotated["records"][0]["semantic_claims"]
    return bundle, facts, claims


def test_review_sampling_adds_same_split_pair_members_with_separate_blank_forms():
    bundle, facts, _ = _paired_review_fixture()
    sidecar = sem.build_sidecar(bundle, BASE, facts)
    before = deepcopy(sidecar)
    # Finding stratum precedes no_finding; choose a deterministic seed that selects
    # its training member rather than its validation member on the initial draw.
    seed = next(seed for seed in range(100) if canonical_sha256({"seed": seed, "record_id": "train-vulnerable"})
                < canonical_sha256({"seed": seed, "record_id": "validation-unrelated"}))
    package = review.build_review_package(sidecar, bundle, sample_size=1, seed=seed)
    assert package == review.build_review_package(sidecar, bundle, sample_size=1, seed=seed)
    assert sidecar == before
    cases = {case["binding"]["record_id"]: case for case in package["cases"]}
    assert set(cases) == {"train-vulnerable", "train-fixed"}
    assert package["policy"]["initial_stratified_count"] == 1
    assert package["policy"]["added_pair_members"] == 1
    assert package["policy"]["mandatory_count"] == 0
    assert package["policy"]["total_count"] == 2
    for rid, case in cases.items():
        assert case["review_form"]["binding"]["record_id"] == rid
        assert case["review_form"]["reviewer"] is None and case["review_form"]["attestation"] is None
        assert case["review_metadata"]["counterpart_record_ids"] == sorted(set(cases) - {rid})
    assert len(sidecar["records"]) == 3  # sampling never removes candidate records


def test_mandatory_contradiction_pair_closure_applies_even_with_zero_draws():
    bundle, facts, claims = _paired_review_fixture()
    claims[0]["status"] = "contradicted"
    sidecar = sem.build_sidecar(bundle, BASE, facts, claims_by_record={"train-vulnerable": claims})
    package = review.build_review_package(sidecar, bundle, sample_size=0)
    cases = {case["binding"]["record_id"]: case for case in package["cases"]}
    assert set(cases) == {"train-vulnerable", "train-fixed"}
    assert cases["train-vulnerable"]["mandatory"] and not cases["train-fixed"]["mandatory"]
    assert package["policy"]["initial_stratified_count"] == 0
    assert package["policy"]["mandatory_count"] == 1
    assert package["policy"]["added_pair_members"] == 1
    assert package["policy"]["total_count"] == 2


def test_numbered_review_preserves_unicode_literal_line_coordinates():
    from sentinel.garden._v7_fact_worker import analyze
    bundle, _, _ = semantic_fixture()
    record = bundle.train[0]
    record['input']['code'] = 'text = "a\u2028b"\nhelper(text)\n'
    bundle.manifest['sample']['supervision']['input_sha256'] = canonical_sha256(record['input'])
    packet = analyze({'language': 'python', 'code': record['input']['code'], 'start_line': 1})
    sidecar = sem.build_sidecar(bundle, BASE, {'sample': packet})
    case = review.build_review_package(sidecar, bundle, sample_size=1)['cases'][0]
    assert case['visible_input']['numbered_source'].startswith('1 | text = "a\u2028b"\n2 | helper(text)\n')
    call = next(f for f in case['mechanical_facts']['facts'] if f['kind'] == 'call')
    assert call['source']['start_line'] == 2
