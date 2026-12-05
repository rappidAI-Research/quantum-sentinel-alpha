"""Synthetic local authoring round trips; no real claims or human approvals."""
from copy import deepcopy
import json
import stat
from types import SimpleNamespace

import pytest

from sentinel.garden import v7_drafts as drafts, v7_review as review, v7_semantics as sem
from tests.test_garden_v7_semantics import BASE, semantic_fixture, semantic_candidate
from tests.test_garden_v7_review import _paired_review_fixture, approved_review


def filled_form(sidecar, package):
    form = drafts.export_drafts(sidecar, package)
    item = form["records"][0]
    item["action"] = "replace"
    row = next(r for r in sidecar["records"] if r["original"]["record_id"] == item["binding"]["record_id"])
    for claim in item["claims"]:
        claim["text"] = "Synthetic explicit proposed " + claim["role"] + "."
        claim["assumptions"] = ["Synthetic condition, not an actual security assessment."]
        claim["fact_refs"] = [row["mechanical_facts"]["facts"][0]["fact_id"]]
    return form


def test_export_has_blank_role_prompts_and_no_semantic_or_human_attestation():
    bundle, _, sidecar = semantic_fixture()
    package = review.build_review_package(sidecar, bundle, sample_size=1)
    form = drafts.export_drafts(sidecar, package)
    assert form == drafts.export_drafts(sidecar, package)
    item = form["records"][0]
    assert item["action"] == "keep"
    assert [c["role"] for c in item["claims"]] == review.required_roles("finding")
    assert all(c["text"] == "" and c["fact_refs"] == [] and c["status"] == "pending" for c in item["claims"])
    assert "attestation" not in json.dumps(form) and "reviewer" not in json.dumps(form)
    with pytest.raises(sem.SemanticError, match="no explicit"):
        drafts.apply_drafts(sidecar, form, bundle, BASE)


def test_draft_import_derives_quotes_hashes_and_preserves_every_unedited_case():
    bundle, facts, _ = _paired_review_fixture()
    sidecar = sem.build_sidecar(bundle, BASE, facts)
    before = deepcopy(sidecar)
    package = review.build_review_package(sidecar, bundle, sample_size=3)
    # Author a training record while retaining validation in the untouched sidecar.
    package["cases"].sort(key=lambda case: case["review_metadata"]["original"]["split"] != "train")
    form = filled_form(sidecar, package)
    changed = form["records"][0]["binding"]["record_id"]
    result = drafts.apply_drafts(sidecar, form, bundle, BASE)
    sem.verify_grounding(result, bundle, BASE, facts)
    assert sidecar == before
    old_rows = {r["original"]["record_id"]: r for r in sidecar["records"]}
    for row in result["records"]:
        rid = row["original"]["record_id"]
        if rid != changed:
            assert row == old_rows[rid]
        else:
            assert row["original"] == old_rows[rid]["original"]
            assert row["mechanical_facts"] == old_rows[rid]["mechanical_facts"]
            assert row["candidate"]["kind"] == "semantic_explanation"
            assert row["candidate"]["status"] == "pending"
            assert not any(row["eligibility"].values())
            source = row["mechanical_facts"]["facts"][0]["source"]
            assert all(c["source_refs"] == [source] for c in row["semantic_claims"])
    states = review.reviewed_rows(result, review.empty_ledger(result))
    assert not any(s["eligibility"]["semantic_training"] for s in states.values())


@pytest.mark.parametrize("bad", ["blank_text", "unknown_fact", "duplicate_fact", "forged_binding", "stale_sidecar",
                                "approval", "observed", "extra_label", "duplicate_case", "edited_keep"])
def test_invalid_or_unbound_draft_edits_refused(bad):
    bundle, _, sidecar = semantic_fixture()
    form = filled_form(sidecar, review.build_review_package(sidecar, bundle, sample_size=1))
    item = form["records"][0]
    if bad == "blank_text": item["claims"][0]["text"] = ""
    elif bad == "unknown_fact": item["claims"][0]["fact_refs"] = ["invented"]
    elif bad == "duplicate_fact": item["claims"][0]["fact_refs"] *= 2
    elif bad == "forged_binding": item["binding"]["source_sha256"] = "f" * 64
    elif bad == "stale_sidecar": form["sidecar_sha256"] = "f" * 64
    elif bad == "approval": item["claims"][0]["status"] = "approved"
    elif bad == "observed": item["claims"][0]["status"] = "observed"
    elif bad == "extra_label": item["label"] = "no_finding"
    elif bad == "duplicate_case": form["records"].append(deepcopy(item))
    elif bad == "edited_keep": item["action"] = "keep"
    before = deepcopy(sidecar)
    with pytest.raises(sem.SemanticError):
        drafts.apply_drafts(sidecar, form, bundle, BASE)
    assert sidecar == before


def test_editing_existing_semantics_invalidates_original_human_form():
    bundle, _, sidecar = semantic_candidate()
    form = drafts.export_drafts(sidecar, review.build_review_package(sidecar, bundle, sample_size=1))
    form["records"][0]["action"] = "replace"
    form["records"][0]["claims"][0]["assumptions"] = ["Changed condition."]
    result = drafts.apply_drafts(sidecar, form, bundle, BASE)
    ledger = review.empty_ledger(result)
    ledger["reviews"] = [approved_review(sidecar["records"][0])]
    with pytest.raises(sem.SemanticError, match="candidate binding differs"):
        review.validate_ledger(ledger, result)


def test_cli_reloads_governance_publishes_private_new_version_and_never_approves(tmp_path, monkeypatch, capsys):
    from sentinel.garden import g1_regions
    from sentinel.train import data
    bundle, _, sidecar = semantic_fixture()
    form = filled_form(sidecar, review.build_review_package(sidecar, bundle, sample_size=1))
    source, draft_path, destination = (tmp_path / name for name in ("candidates.json", "drafts.json", "new.json"))
    source.write_text(json.dumps(sidecar))
    draft_path.write_text(json.dumps(form))
    source_bytes = source.read_bytes()
    calls = []
    def governed(path, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(verified_records=bundle, sha256=BASE)
    monkeypatch.setattr(data, "load_training_data", governed)
    monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", BASE)
    monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", bundle.manifest_sha256)
    args = ["--sidecar", str(source), "--drafts", str(draft_path), "--output", str(destination)]
    drafts.main(args)
    assert calls == [{"tasks": ("detection", "patch"), "retain_records": True}]
    result = sem.load_sidecar(destination, bundle, BASE)
    assert result["records"][0]["review_status"] == "pending"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert source.read_bytes() == source_bytes
    assert "No approval was generated" in capsys.readouterr().out
    published = destination.read_bytes()
    with pytest.raises(SystemExit) as exc:
        drafts.main(args)
    assert exc.value.code == 2 and destination.read_bytes() == published
    destination.unlink()
    def revoked(*args, **kwargs):
        raise data.GovernanceError("PRIVATE source details")
    monkeypatch.setattr(data, "load_training_data", revoked)
    with pytest.raises(SystemExit):
        drafts.main(args)
    assert not destination.exists() and "PRIVATE source details" not in capsys.readouterr().err


def test_cli_blocks_protected_and_symlink_paths_before_governance(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("protected/symlink inputs must stop before governance reload")
    monkeypatch.setattr(review, "load_governed_sidecar", forbidden)
    real = tmp_path / "real.json"
    real.write_text("{}")
    linked = tmp_path / "linked.json"
    linked.symlink_to(real)
    for path in (linked, tmp_path / "final-test.json"):
        with pytest.raises(SystemExit):
            drafts.main(["--sidecar", str(path), "--drafts", str(real), "--output", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()


def test_training_draft_import_cannot_replace_validation_claims():
    bundle, _, sidecar = semantic_fixture(split="validation")
    form = filled_form(sidecar, review.build_review_package(sidecar, bundle, sample_size=1))
    with pytest.raises(sem.SemanticError, match="cannot replace validation"):
        drafts.apply_drafts(sidecar, form, bundle, BASE)
