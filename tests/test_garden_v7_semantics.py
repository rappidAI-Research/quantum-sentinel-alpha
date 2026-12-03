"""Synthetic, public-safe semantic boundary and governed composition fixtures."""
from copy import deepcopy
import hashlib

import pytest

from sentinel.garden import v7_semantics as sem
from sentinel.garden._v7_fact_worker import analyze
from sentinel.garden.supervision import canonical_sha256
from sentinel.train.data import VerifiedRecords

BASE = "a" * 64
MANIFEST = "b" * 64


def semantic_fixture(decision="finding", rid="sample", split="train"):
    record = {"record_id": rid, "split": split, "kind": "vulnerable" if decision == "finding" else "post_fix",
              "pair_id": None,
              "input": {"language": "python", "file": "synthetic.py", "code": "def lookup(key):\n    return database.execute(key)\n", "context": "Synthetic input."},
              "target": {"decision": decision, "cwe": "CWE-89" if decision == "finding" else None,
                         "start_line": 2 if decision == "finding" else None,
                         "end_line": 2 if decision == "finding" else None, "evidence": "Historical fixture evidence."},
              "provenance": {"excerpt_revision": "c" * 40, "repository": "synthetic/public-safe"}}
    manifest = {rid: {"supervision": {"input_sha256": canonical_sha256(record["input"])}}}
    bundle = VerifiedRecords([record] if split == "train" else [], [record] if split == "validation" else [], manifest, MANIFEST, "d" * 64)
    packet = analyze({"language": "python", "code": record["input"]["code"], "start_line": 1})
    sidecar = sem.build_sidecar(bundle, BASE, {rid: packet})
    return bundle, {rid: packet}, sidecar


def semantic_candidate(decision="finding", rid="sample"):
    bundle, facts, sidecar = semantic_fixture(decision, rid)
    fact = next(f for f in sidecar["records"][0]["mechanical_facts"]["facts"] if f["kind"] == "call")
    roles = ["program_behavior", "decision_justification"] + {
        "finding": ["security_precondition", "missing_protection", "cwe_justification"],
        "no_finding": ["protection"], "abstain": ["uncertainty"]}[decision]
    claims = [{"claim_id": role, "role": role, "text": f"Synthetic proposed {role} assertion.",
               "assumptions": ["Fixture-only stated assumption."], "status": "pending",
               "evidence_domain": "visible_semantics", "fact_refs": [fact["fact_id"]], "source_refs": [fact["source"]]}
              for role in roles]
    return bundle, facts, sem.build_sidecar(bundle, BASE, facts, claims_by_record={rid: claims})


def test_deterministic_pending_sidecar_preserves_immutable_v6_record():
    bundle, packets, sidecar = semantic_fixture()
    before = deepcopy(bundle)
    assert sem.build_sidecar(bundle, BASE, packets) == sidecar
    assert bundle == before
    row = sidecar["records"][0]
    assert row["candidate"]["kind"] == "mechanical_fact_inventory"
    assert row["review_status"] == "pending" and not any(row["eligibility"].values())
    assert row["original"]["evidence"] == "Historical fixture evidence."
    assert all(c["evidence_domain"] == "visible_syntax" for c in row["semantic_claims"])
    sem.verify_grounding(sidecar, bundle, BASE, packets)


@pytest.mark.parametrize("field", ["label", "evidence", "source_revision", "input_sha256"])
def test_immutable_original_binding_rejects_changes(field):
    bundle, _, sidecar = semantic_fixture()
    sidecar["records"][0]["original"][field] = {} if field == "label" else "f" * 64
    with pytest.raises(sem.SemanticError):
        sem.validate_sidecar(sidecar, bundle, BASE)


@pytest.mark.parametrize("field,value", [("quote", "invented"), ("source_sha256", "0" * 64), ("start_line", 99), ("end_byte", 9999)])
def test_exact_quotes_locations_and_source_hashes_rebound(field, value):
    bundle, _, sidecar = semantic_fixture()
    # Mutate a fact that is also referred to by a candidate; both must rebind.
    fact = sidecar["records"][0]["mechanical_facts"]["facts"][0]
    fact["source"][field] = value
    with pytest.raises(sem.SemanticError):
        sem.validate_sidecar(sidecar, bundle, BASE)


def test_syntax_is_never_an_automatic_security_conclusion():
    bundle, _, sidecar = semantic_candidate()
    sidecar["records"][0]["semantic_claims"][0]["status"] = "observed"
    with pytest.raises(sem.SemanticError, match="automatically establish"):
        sem.validate_sidecar(sidecar, bundle, BASE)


def test_freeform_claim_text_cannot_evade_candidate_binding():
    bundle, _, sidecar = semantic_candidate()
    sidecar["records"][0]["candidate"]["text"] += " This function is universally safe."
    with pytest.raises(sem.SemanticError, match="exactly bind"):
        sem.validate_sidecar(sidecar, bundle, BASE)


def test_fake_mechanical_security_text_rejected_without_keyword_checks():
    bundle, _, sidecar = semantic_fixture()
    sidecar["records"][0]["mechanical_facts"]["facts"][0]["text"] = "Whatever arbitrary claimed behavior."
    with pytest.raises(sem.SemanticError, match="syntax contract"):
        sem.validate_sidecar(sidecar, bundle, BASE)


def test_missing_fact_and_privileged_domain_refused():
    bundle, _, sidecar = semantic_candidate()
    sidecar["records"][0]["semantic_claims"][0]["fact_refs"] = ["not-present"]
    with pytest.raises(sem.SemanticError, match="unknown"):
        sem.validate_sidecar(sidecar, bundle, BASE)
    bundle, _, sidecar = semantic_candidate()
    sidecar["records"][0]["semantic_claims"][0]["evidence_domain"] = "external_metadata"
    with pytest.raises(sem.SemanticError, match="external metadata"):
        sem.validate_sidecar(sidecar, bundle, BASE)


def test_unavailable_parser_is_explicit_pending_not_safety_or_abstention():
    bundle, _, _ = semantic_fixture()
    sidecar = sem.build_sidecar(bundle, BASE)
    row = sidecar["records"][0]
    assert row["mechanical_facts"]["status"] == "unresolved"
    assert row["candidate"]["text"] == "" and row["semantic_claims"] == []
    assert row["original"]["label"]["decision"] == "finding"
    assert row["context_assessment"]["sufficiency"] == "unknown"


def test_utf8_source_quotes_use_byte_coordinates():
    bundle, _, _ = semantic_fixture()
    record = bundle.train[0]
    record["input"]["code"] = "é = 1\nprint(é)\n\n"
    quote = sem.source_ref(record, 7, len(record["input"]["code"].encode()))
    assert quote["quote"] == "print(é)\n\n" and quote["start_line"] == 2 and quote["end_line"] == 3
    with pytest.raises(sem.SemanticError, match="UTF-8"):
        sem.source_ref(record, 1, 2)


def test_fresh_grounding_refuses_other_parser_observations():
    bundle, facts, sidecar = semantic_fixture()
    altered = deepcopy(facts)
    altered["sample"]["unknowns"].append("additional_unsupported_claim")
    with pytest.raises(sem.SemanticError, match="fresh sandbox"):
        sem.verify_grounding(sidecar, bundle, BASE, altered)


def test_candidate_render_keeps_each_claims_exact_assumptions():
    bundle, facts, sidecar = semantic_candidate("no_finding")
    claims = deepcopy(sidecar["records"][0]["semantic_claims"])
    claims[0]["assumptions"] = ["Input is already validated.", "The database driver binds parameters."]
    claims[1]["assumptions"] = []
    updated = sem.build_sidecar(bundle, BASE, facts, claims_by_record={"sample": claims})
    text = updated["records"][0]["candidate"]["text"]
    assert text.splitlines()[0] == ('Assumptions for this claim: ["Input is already validated.", '
                                   '"The database driver binds parameters."]. ' + claims[0]["text"])
    assert text.splitlines()[1] == claims[1]["text"]


@pytest.mark.parametrize("field,value", [("text", " "), ("text", "x" * (sem.MAX_CLAIM_TEXT + 1)),
                                        ("assumptions", [""]), ("assumptions", ["a"] * (sem.MAX_ASSUMPTIONS + 1)),
                                        ("assumptions", ["a" * (sem.MAX_ASSUMPTION_TEXT + 1)])])
def test_candidate_bounds_refuse_instead_of_truncating(field, value):
    bundle, facts, sidecar = semantic_candidate()
    claims = deepcopy(sidecar["records"][0]["semantic_claims"])
    claims[0][field] = value
    with pytest.raises(sem.SemanticError):
        sem.build_sidecar(bundle, BASE, facts, claims_by_record={"sample": claims})


def test_v1_sidecars_require_explicit_reconstruction_and_new_review():
    _, _, sidecar = semantic_candidate()
    sidecar["schema_version"] = "garden-v7-semantic-v1"
    with pytest.raises(sem.SemanticError, match="schema"):
        sem.validate_structure(sidecar)


def test_real_governed_loader_composition_and_no_export_mutation(monkeypatch):
    from sentinel.train import data
    from tests.train_fixtures import GardenWorkdir, approved_registry
    work = GardenWorkdir().write()
    try:
        monkeypatch.setattr(data, "load_registry", approved_registry)
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*work.workdir.iterdir(), *work.committed.iterdir()]}
        loaded = data.load_training_data(work.config_path, work.approvals, tasks=("detection", "patch"), retain_records=True)
        sidecar = sem.build_sidecar(loaded.verified_records, loaded.sha256)
        sem.validate_sidecar(sidecar, loaded.verified_records, loaded.sha256)
        assert len(sidecar["records"]) == len(loaded.record_ids)
        assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
        with pytest.raises(data.GovernanceError):
            data.load_training_data(work.config_path, {}, retain_records=True)
    finally:
        work.cleanup()
