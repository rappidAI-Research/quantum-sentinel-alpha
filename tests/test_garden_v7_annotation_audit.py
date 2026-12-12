"""Synthetic adversarial checks of immutable annotation source bindings."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from sentinel.garden import v7_annotation as a, v7_drafts as drafts, v7_review as review, v7_semantics as sem
from sentinel.garden._v7_fact_worker import VERSION as FACT_V1, V2_VERSION as FACT_V2, analyze
from sentinel.garden.v7_quality import _duplicate_audit
from tests.test_garden_v7_annotation import (fixture, json_at, complete_first,
                                           complete_reconciliation, complete_drafts)
from tests.test_garden_v7_drafts import filled_form
from tests.test_garden_v7_semantics import BASE, semantic_fixture


@pytest.mark.parametrize("field,value", [
    ("start_line", True), ("end_line", True),
    ("start_line", 1.0), ("end_line", 1.0),
])
def test_type_changed_original_label_is_not_an_immutable_binding(field, value):
    bundle, facts, _ = semantic_fixture()
    bundle.train[0]["target"].update(start_line=1, end_line=1)
    sidecar = sem.build_sidecar(bundle, BASE, facts)
    original = deepcopy(sidecar["records"][0]["original"])
    sidecar["records"][0]["original"]["label"][field] = value
    # This is specifically the Python equality loophole, not a changed span.
    assert sidecar["records"][0]["original"] == original
    assert sem.canonical_sha256(sidecar["records"][0]["original"]) != sem.canonical_sha256(original)
    with pytest.raises(sem.SemanticError, match="original record, label"):
        sem.validate_sidecar(sidecar, bundle, BASE)


def test_rebinding_drafts_to_type_changed_sidecar_does_not_bypass_governance():
    bundle, _, sidecar = semantic_fixture()
    before = deepcopy(bundle)
    package = review.build_review_package(sidecar, bundle, sample_size=1)
    form = filled_form(sidecar, package)
    sidecar["records"][0]["original"]["label"]["start_line"] = 2.0
    # Recompute the draft's top-level digest after changing the sidecar. It
    # cannot authorize a different immutable label representation on import.
    form["sidecar_sha256"] = sem.canonical_sha256(sidecar)
    with pytest.raises(sem.SemanticError, match="original record, label"):
        drafts.apply_drafts(sidecar, form, bundle, BASE)
    assert bundle == before


def test_legacy_sidecar_remains_byte_equivalent_to_frozen_v1_fixture():
    bundle, facts, _ = semantic_fixture()
    # Normalize only the producer interpreter string, which varies by host.
    for packet in facts.values():
        packet["parser_proof"]["python_version"] = "synthetic-runtime"
    sidecar = sem.build_sidecar(bundle, BASE, facts)
    # Captured with the unchanged pre-audit implementation on this fixture.
    assert sem.canonical_sha256(sidecar) == "00a9408fa1f06c043cc50bfa8a0b5af496b4294e8a04cde6f787ec14bc5b90f6"
    assert sem.sidecar_fact_version(sidecar) == FACT_V1
    sem.verify_grounding(sidecar, bundle, BASE, facts)
    assert sem.sidecar_fact_version(sem.build_sidecar(bundle, BASE)) == FACT_V1


@pytest.mark.parametrize("language,code", [("python", "helper()"), ("unsupported", "unknown syntax")])
def test_v2_grounding_is_version_bound_even_without_facts(language, code):
    bundle, _, _ = semantic_fixture()
    record = bundle.train[0]
    record["input"].update(language=language, code=code)
    bundle.manifest[record["record_id"]]["supervision"]["input_sha256"] = sem.canonical_sha256(record["input"])
    payload = {"language": language, "code": code, "start_line": 1}
    v2 = {record["record_id"]: analyze({**payload, "fact_version": FACT_V2})}
    sidecar = sem.build_sidecar(bundle, BASE, v2)
    assert sem.sidecar_fact_version(sidecar) == FACT_V2
    sem.verify_grounding(sidecar, bundle, BASE, v2)
    with pytest.raises(sem.SemanticError, match="fresh sandbox"):
        sem.verify_grounding(sidecar, bundle, BASE, {record["record_id"]: analyze(payload)})
    unknown = deepcopy(v2)
    unknown[record["record_id"]]["version"] = "garden-v7-visible-ast-v999"
    with pytest.raises(sem.SemanticError, match="unknown mechanical"):
        sem.build_sidecar(bundle, BASE, unknown)
    sidecar["records"][0]["mechanical_facts"]["extractor_version"] = "garden-v7-visible-ast-v999"
    with pytest.raises(sem.SemanticError, match="schema"):
        sem.sidecar_fact_version(sidecar)


def test_legacy_fact_ids_cannot_be_retagged_as_v2():
    bundle, _, sidecar = semantic_fixture()
    sidecar["records"][0]["mechanical_facts"]["extractor_version"] = FACT_V2
    with pytest.raises(sem.SemanticError, match="versioned syntax"):
        sem.validate_sidecar(sidecar, bundle, BASE)


def future_fixture(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    f.commit = "e" * 40
    facts = {r["record_id"]: analyze({"language": r["input"]["language"], "code": r["input"]["code"],
             "start_line": 1, "fact_version": FACT_V2}) for r in [*f.bundle.train, *f.bundle.validation]}
    f.sidecar = sem.build_sidecar(f.bundle, BASE, facts)
    _, duplicate = _duplicate_audit(f.bundle.train)
    mandatory = {rid for key in ("exact_groups", "normalized_groups") for group in duplicate[key]
                 if group["different_labels"] for rid in group["record_ids"]}
    f.package = review.build_review_package(f.sidecar, f.bundle, sample_size=48, seed=1234,
        mandatory_record_ids=mandatory, selection_policy="training-balanced-v2")
    f.public["code"]["commit"] = f.commit
    f.public["evidence"]["review_sample"] = {"cases": len(f.package["cases"]), **f.package["policy"]}
    for name, value in {"candidates.json": f.sidecar, "review-package.json": f.package,
                        "shareable.json": f.public,
                        "candidate-drafts.json": drafts.export_drafts(f.sidecar, f.package)}.items():
        (f.preflight / name).write_text(json.dumps(value))
    return f


def test_mixed_extractor_versions_are_not_silently_dispatched(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    packets = {r["record_id"]: analyze({"language": r["input"]["language"], "code": r["input"]["code"],
               "start_line": 1, "fact_version": FACT_V2 if r["split"] == "train" else FACT_V1})
               for r in [*f.bundle.train, *f.bundle.validation]}
    with pytest.raises(sem.SemanticError, match="mixed mechanical"):
        sem.build_sidecar(f.bundle, BASE, packets)


def test_future_pilot_local_and_explicit_chatgpt_return_round_trip(tmp_path, monkeypatch):
    f = future_fixture(tmp_path, monkeypatch)
    counts = a.prepare(f.preflight, Path("configs/garden/seed_v6.yaml"), f.pilot,
                       expected_code_commit=f.commit)
    assert counts == {"package_total": 2, "training_selected": 2, "validation_not_exported": 0}
    manifest = json_at(f.pilot, "manifest.json")
    assert manifest["schema_version"] == a.FUTURE_PILOT_VERSION
    assert manifest["expected_code_commit"] == f.commit
    assert manifest["selection_policy"] == "training-balanced-v2"
    first = complete_first(f)
    session = tmp_path / "session"
    a.reconcile(f.pilot, first, session)
    reconciled = complete_reconciliation(session)
    edited = complete_drafts(f, session)
    report_path = tmp_path / "report"
    report = a.collect(session, reconciled, edited, None, report_path)
    assert report["coverage"]["drafted_records"] == 2
    assert report["coverage"]["human_approved_records"] == 0
    current = json_at(report_path, "candidates.json")
    assert sem.sidecar_fact_version(current) == FACT_V2
    old_validation = next(r for r in f.sidecar["records"] if r["original"]["split"] == "validation")
    assert next(r for r in current["records"] if r["original"]["split"] == "validation") == old_validation
    # Export is still separately authorized; prepare did not authorize transfer.
    packet_path = tmp_path / "packet.json"
    with pytest.raises(sem.SemanticError, match="authorization_required"):
        a.export_chatgpt(f.pilot, packet_path)
    assert not packet_path.exists()
    packet = a.export_chatgpt(f.pilot, packet_path, authorized=True)
    for item in first["cases"] + reconciled["cases"]:
        item["author"]["kind"] = "chatgpt_ai"
    reconciled["first_pass_sha256"] = a.digest(first)
    rows = {r["original"]["record_id"]: r for r in f.sidecar["records"]}
    edited_rows = {r["binding"]["record_id"]: r for r in edited["records"]}
    proposals = []
    for alias, binding in manifest["bindings"].items():
        original = rows[binding["record_id"]]["original"]
        proposals.append({"case_id": alias, "input_sha256": original["input_sha256"],
            "source_sha256": original["source_sha256"], "original_label": original["label"],
            "action": "replace", "claims": edited_rows[binding["record_id"]]["claims"]})
    returned = {"schema_version": a.CHATGPT_RETURN_VERSION, "packet_sha256": packet["packet_sha256"],
                "first_pass": first, "reconciliation": reconciled, "proposals": proposals}
    return_path = tmp_path / "returned.json"
    return_path.write_text(json.dumps(returned))
    imported_path = tmp_path / "imported"
    imported = a.import_chatgpt(f.pilot, packet_path, return_path, imported_path)
    assert imported["coverage"]["drafted_records"] == 2
    assert json_at(imported_path / "report", "candidates.json") == current


@pytest.mark.parametrize("bad", ["implicit_migration", "wrong_commit", "dirty", "unknown_package", "wrong_policy"])
def test_future_pilot_requires_exact_explicit_producer_and_policy(tmp_path, monkeypatch, bad):
    f = future_fixture(tmp_path, monkeypatch)
    expected = f.commit
    if bad == "implicit_migration": expected = None
    elif bad == "wrong_commit": expected = "f" * 40
    elif bad == "dirty": f.public["code"]["dirty"] = True
    elif bad == "unknown_package": f.package["schema_version"] = "garden-v7-review-package-v999"
    elif bad == "wrong_policy": f.package["policy"]["selection_policy"] = "legacy-v1"
    (f.preflight / "shareable.json").write_text(json.dumps(f.public))
    (f.preflight / "review-package.json").write_text(json.dumps(f.package))
    with pytest.raises(sem.SemanticError):
        a.prepare(f.preflight, Path("configs/garden/seed_v6.yaml"), f.pilot, expected_code_commit=expected)
    assert not f.pilot.exists()


@pytest.mark.parametrize("bad", ["unknown_version", "legacy_version", "missing_commit", "wrong_commit", "wrong_policy"])
def test_future_manifest_cannot_reselect_a_different_replay_mode(tmp_path, monkeypatch, bad):
    f = future_fixture(tmp_path, monkeypatch)
    a.prepare(f.preflight, Path("configs/garden/seed_v6.yaml"), f.pilot, expected_code_commit=f.commit)
    manifest = json_at(f.pilot, "manifest.json")
    if bad == "unknown_version": manifest["schema_version"] = "garden-v7-annotation-pilot-v999"
    elif bad == "legacy_version": manifest["schema_version"] = a.VERSION
    elif bad == "missing_commit": manifest.pop("expected_code_commit")
    elif bad == "wrong_commit": manifest["expected_code_commit"] = "f" * 40
    elif bad == "wrong_policy": manifest["selection_policy"] = "legacy-v1"
    (f.pilot / "manifest.json").write_text(json.dumps(manifest))
    marker = json_at(f.pilot, "complete.json")
    marker["files"]["manifest.json"] = a.digest(manifest)
    (f.pilot / "complete.json").write_text(json.dumps(marker))
    with pytest.raises(sem.SemanticError):
        a.load_pilot(f.pilot)
