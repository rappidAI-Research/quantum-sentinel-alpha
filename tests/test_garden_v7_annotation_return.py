"""Synthetic annotation returns only; no private data or semantic truth claims."""
from copy import deepcopy
import json
import stat

import pytest

from sentinel.garden import v7_annotation as a, v7_drafts as drafts, v7_review as review, v7_semantics as sem
from tests.test_garden_v7_annotation import fixture, complete_first, json_at


def return_fixture(tmp_path, monkeypatch, *, replace=True, partial=False):
    f = fixture(tmp_path, monkeypatch)
    f.packet_path = tmp_path / "packet.json"
    f.packet = a.export_chatgpt(f.pilot, f.packet_path, authorized=True, preflight=f.preflight)
    first = complete_first(f, all_cases=not partial)
    for item in first["cases"]:
        if item["status"] == "complete":
            item["author"] = {"id": "SYNTHETIC CHATGPT AUTHOR", "kind": "chatgpt_ai"}
    bindings = json_at(f.pilot, "manifest.json")["bindings"]
    rows = {r["original"]["record_id"]: r for r in f.sidecar["records"]}
    reconciliation, proposals = [], []
    for item in first["cases"]:
        alias = item["case_id"]
        row = rows[bindings[alias]["record_id"]]
        if item["status"] == "complete":
            form = a.reconcile_form(alias)
            form.update(status="complete", author={"id": "SYNTHETIC RECONCILER", "kind": "chatgpt_ai"},
                timestamp="2026-12-05T13:00:00Z", final_state="conditional", label_relation="unverifiable",
                primary_reason="unproven_callee_behavior", explanation="Synthetic unresolved premise.")
            reconciliation.append(form)
        replacing = replace and item["status"] == "complete"
        claims = [{"claim_id": "draft-" + role, "role": role, "status": "pending",
                   "text": "Synthetic proposed " + role, "assumptions": ["Synthetic premise."],
                   "fact_refs": [row["mechanical_facts"]["facts"][0]["fact_id"]]}
                  for role in review.required_roles(row["original"]["label"]["decision"])] if replacing else []
        proposals.append({"case_id": alias, "input_sha256": row["original"]["input_sha256"],
            "source_sha256": row["original"]["source_sha256"], "original_label": deepcopy(row["original"]["label"]),
            "action": "replace" if replacing else "keep", "claims": claims})
    f.returned = {"schema_version": a.CHATGPT_RETURN_VERSION, "packet_sha256": f.packet["packet_sha256"],
        "first_pass": first, "reconciliation": {"schema_version": a.VERSION, "first_pass_sha256": a.digest(first),
                                               "cases": reconciliation}, "proposals": proposals}
    f.return_path = tmp_path / "returned.json"
    f.output = tmp_path / "imported"
    return f


def run_import(f):
    f.return_path.write_text(json.dumps(f.returned))
    return a.import_chatgpt(f.pilot, f.packet_path, f.return_path, f.output)


def add_check(f):
    _, report = a.validate_chatgpt_return(f.returned, f.packet, a.load_pilot(f.pilot), pilot=f.pilot)
    bindings = json_at(f.pilot, "manifest.json")["bindings"]
    item = f.returned["reconciliation"]["cases"][0]
    rid = bindings[item["case_id"]]["record_id"]
    row = next(r for r in report["candidates.json"]["records"] if r["original"]["record_id"] == rid)
    item["adversarial_check"].update(status="concerns", actor={"id": "SYNTHETIC CHECKER", "kind": "local_ai"},
        independent=True, candidate_sha256=row["candidate"]["sha256"], concerns=["Synthetic unresolved premise."])


def test_export_to_alias_return_to_governed_import(tmp_path, monkeypatch):
    f = return_fixture(tmp_path, monkeypatch)
    add_check(f)
    before = {p: p.read_bytes() for root in (f.preflight, f.pilot) for p in root.rglob("*") if p.is_file()}
    supplied = deepcopy(f.returned)
    report = run_import(f)
    assert f.returned == supplied
    assert report["coverage"]["drafted_records"] == report["coverage"]["role_complete_drafts"] == 2
    assert report["coverage"]["first_pass_complete"] == report["coverage"]["reconciled"] == 2
    assert report["coverage"]["validation_not_exported"] == 1
    assert report["first_pass_by_actor_kind"]["chatgpt_ai"] == {"conditional": 2}
    assert report["adversarial_checks"]["performed"] == 1
    assert report["coverage"]["human_approved_records"] == report["coverage"]["human_reviewed"] == 0
    assert not report["training_authorized"] and not report["semantic_truth_automatically_verified"]
    for folder in (f.output, f.output / "session", f.output / "report"):
        a._verify_set(folder)
    assert json_at(f.output, "returned-sealed.json") == supplied
    assert json_at(f.output / "report", "reviews.json")["reviews"] == []
    current = json_at(f.output / "report", "candidates.json")
    old = {r["original"]["record_id"]: r for r in f.sidecar["records"]}
    for row in current["records"]:
        rid = row["original"]["record_id"]
        assert row["original"] == old[rid]["original"]
        assert row["mechanical_facts"] == old[rid]["mechanical_facts"]
        assert row["eligibility"] == {"semantic_training": False, "control_training": False}
        if row["original"]["split"] == "validation":
            assert row == old[rid]
        else:
            assert all(c["status"] == "pending" for c in row["semantic_claims"])
            assert all(ref["record_id"] == rid for c in row["semantic_claims"] for ref in c["source_refs"])
    assert all(json.loads(p.read_text())["attestation"] is None for p in (f.output / "report/review-forms").iterdir())
    assert {p: p.read_bytes() for p in before} == before
    for p in [f.output, *f.output.rglob("*")]:
        assert stat.S_IMODE(p.stat().st_mode) == (0o700 if p.is_dir() else 0o600)
    # The imported session remains compatible with the original report command.
    repeated = a.collect(f.output / "session", supplied["reconciliation"],
                         json_at(f.output / "report", "drafts-sealed.json"), None, tmp_path / "later-report")
    assert repeated == report
    assert f.calls and all(c == {"tasks": ("detection", "patch"), "retain_records": True} for c in f.calls)


def test_keep_only_is_valid_and_preserves_exact_templates(tmp_path, monkeypatch):
    f = return_fixture(tmp_path, monkeypatch, replace=False)
    report = run_import(f)
    assert report["coverage"]["drafted_records"] == report["coverage"]["human_approved_records"] == 0
    assert report["coverage"]["first_pass_complete"] == report["coverage"]["reconciled"] == 2
    assert json_at(f.output / "report", "candidates.json") == f.sidecar
    assert json_at(f.output / "report", "drafts-sealed.json") == json_at(f.output / "session", "drafts-template.json")


def test_partial_first_pass_requires_keep_for_unstarted_alias(tmp_path, monkeypatch):
    f = return_fixture(tmp_path, monkeypatch, partial=True)
    report = run_import(f)
    assert report["coverage"]["first_pass_complete"] == report["coverage"]["drafted_records"] == 1
    assert report["coverage"]["not_started"] == 1
    assert len(json_at(f.output / "session", "drafts-template.json")["records"]) == 1


@pytest.mark.parametrize("bad", [
    "schema", "outer_extra", "packet_hash", "selection_hash", "sealed_first_hash", "first_omitted",
    "first_duplicate", "first_fact", "first_human", "reconciler_human", "first_local_ai", "reconciliation_omitted",
    "unreconciled", "unknown_alias", "validation_alias", "duplicate_alias", "omitted_alias", "raw_binding",
    "input_hash", "source_hash", "label_decision", "label_cwe", "label_lines", "label_alternates", "label_extra",
    "action", "empty_claims", "fact_ref", "cross_case_fact", "claim_extra", "claim_role", "claim_status",
    "claim_duplicate", "claim_assumptions", "keep_claims", "human_timing", "human_ledger", "unsupported_label",
])
def test_invalid_returns_publish_nothing(tmp_path, monkeypatch, bad):
    f = return_fixture(tmp_path, monkeypatch)
    value = f.returned
    proposal = value["proposals"][0]
    first = value["first_pass"]["cases"][0]
    rec = value["reconciliation"]["cases"][0]
    claim = proposal["claims"][0]
    if bad == "schema": value["schema_version"] = a.VERSION
    elif bad == "outer_extra": value["binding"] = {}
    elif bad == "packet_hash": value["packet_sha256"] = a.digest(f.packet)  # Whole-packet hash is not payload hash.
    elif bad == "selection_hash": value["first_pass"]["selection_sha256"] = "0" * 64
    elif bad == "sealed_first_hash": value["reconciliation"]["first_pass_sha256"] = "0" * 64
    elif bad == "first_omitted": value["first_pass"]["cases"].pop()
    elif bad == "first_duplicate": value["first_pass"]["cases"].append(deepcopy(first))
    elif bad == "first_fact": first["evidence"][0]["fact_refs"] = ["unknown"]
    elif bad == "first_human": first["author"]["kind"] = "human"
    elif bad == "first_local_ai": first["author"]["kind"] = "local_ai"
    elif bad == "reconciler_human": rec["author"]["kind"] = "human"
    elif bad == "reconciliation_omitted": value["reconciliation"]["cases"].pop()
    elif bad == "unreconciled": value["reconciliation"]["cases"][0] = a.reconcile_form(rec["case_id"])
    elif bad == "unknown_alias": proposal["case_id"] = "case-9999"
    elif bad == "validation_alias": proposal["case_id"] = "validation-unrelated"
    elif bad == "duplicate_alias": value["proposals"][1] = deepcopy(proposal)
    elif bad == "omitted_alias": value["proposals"].pop()
    elif bad == "raw_binding": proposal["binding"] = {"record_id": "train-fixed"}
    elif bad == "input_hash": proposal["input_sha256"] = "0" * 64
    elif bad == "source_hash": proposal["source_sha256"] = "0" * 64
    elif bad == "label_decision": proposal["original_label"]["decision"] = "abstain"
    elif bad == "label_cwe": proposal["original_label"]["cwe"] = "CWE-999999"
    elif bad == "label_lines": proposal["original_label"]["start_line"] = 9999
    elif bad == "label_alternates": proposal["original_label"]["alternate_cwes"] = ["CWE-999999"]
    elif bad == "label_extra": proposal["original_label"]["evidence"] = "forged"
    elif bad == "action": proposal["action"] = "approve"
    elif bad == "empty_claims": proposal["claims"] = []
    elif bad == "fact_ref": claim["fact_refs"] = ["unknown"]
    elif bad == "cross_case_fact":
        other = next(r for r in f.sidecar["records"] if r["original"]["split"] == "validation")
        claim["fact_refs"] = [other["mechanical_facts"]["facts"][0]["fact_id"]]
    elif bad == "claim_extra": claim["source_refs"] = []
    elif bad == "claim_role": claim["role"] = "invented_role"
    elif bad == "claim_status": claim["status"] = "approved"
    elif bad == "claim_duplicate": proposal["claims"].append(deepcopy(claim))
    elif bad == "claim_assumptions": claim["assumptions"] = [""]
    elif bad == "keep_claims": proposal["action"] = "keep"
    elif bad == "human_timing": rec["human_review_timing"] = {"review_sha256": "0" * 64, "minutes": 1}
    elif bad == "human_ledger": value["reviews"] = {"reviews": []}
    elif bad == "unsupported_label": rec.update(final_state="insufficient_context", label_relation="supported")
    if bad not in {"selection_hash", "sealed_first_hash"}:
        value["reconciliation"]["first_pass_sha256"] = a.digest(value["first_pass"])
    with pytest.raises((sem.SemanticError, ValueError, TypeError)):
        run_import(f)
    assert not f.output.exists()


@pytest.mark.parametrize("bad", ["source", "validation", "selection", "authorization", "scope", "bool_as_int"])
def test_source_packet_tampering_fails_even_with_recomputed_hash(tmp_path, monkeypatch, bad):
    f = return_fixture(tmp_path, monkeypatch)
    packet = f.packet
    if bad == "source": packet["cases"][0]["visible_input"]["code"] = "forged source"
    elif bad == "validation": packet["cases"].append(deepcopy(packet["cases"][0]))
    elif bad == "selection": packet["selection_sha256"] = "0" * 64
    elif bad == "authorization": packet["authorization"]["operator_authorized"] = False
    elif bad == "scope": packet["authorization"]["scope"] = "all_records"
    elif bad == "bool_as_int": packet["authorization"]["operator_authorized"] = 1
    packet["packet_sha256"] = a.digest({k: v for k, v in packet.items() if k != "packet_sha256"})
    f.returned["packet_sha256"] = packet["packet_sha256"]
    f.packet_path.write_text(json.dumps(packet))
    with pytest.raises(sem.SemanticError, match="source_or_scope"):
        run_import(f)
    assert not f.output.exists()


@pytest.mark.parametrize("bad", ["stale_candidate", "first_author", "reconciler", "human_checker", "contradictory_check"])
def test_candidate_and_independence_checks_happen_before_output(tmp_path, monkeypatch, bad):
    f = return_fixture(tmp_path, monkeypatch)
    add_check(f)
    rec = f.returned["reconciliation"]["cases"][0]
    check = rec["adversarial_check"]
    if bad == "stale_candidate": f.returned["proposals"][0]["claims"][0]["text"] += " Changed after check."
    elif bad == "first_author": check["actor"]["id"] = f.returned["first_pass"]["cases"][0]["author"]["id"]
    elif bad == "reconciler": check["actor"]["id"] = rec["author"]["id"]
    elif bad == "human_checker": check["actor"]["kind"] = "human"
    elif bad == "contradictory_check": check["status"] = "no_objection"
    with pytest.raises(sem.SemanticError): run_import(f)
    assert not f.output.exists()


def test_unstarted_first_pass_is_not_silently_completed(tmp_path, monkeypatch):
    f = return_fixture(tmp_path, monkeypatch, replace=False)
    f.returned["first_pass"] = deepcopy(f.packet["first_pass_template"])
    f.returned["reconciliation"] = {"schema_version": a.VERSION, "first_pass_sha256": a.digest(f.returned["first_pass"]), "cases": []}
    with pytest.raises(sem.SemanticError, match="no_completed_first_pass"): run_import(f)
    assert not f.output.exists()


def test_unstarted_alias_cannot_be_replaced(tmp_path, monkeypatch):
    f = return_fixture(tmp_path, monkeypatch, partial=True)
    proposal = next(p for p in f.returned["proposals"] if p["action"] == "keep")
    proposal.update(action="replace", claims=deepcopy(f.returned["proposals"][0]["claims"]))
    with pytest.raises(sem.SemanticError, match="requires_sealed"): run_import(f)
    assert not f.output.exists()


def test_return_cli_is_private_and_never_overwrites(tmp_path, monkeypatch, capsys):
    f = return_fixture(tmp_path, monkeypatch)
    f.return_path.write_text(json.dumps(f.returned))
    args = ["pilot", "import-chatgpt", "--pilot", str(f.pilot), "--chatgpt-export", str(f.packet_path),
            "--returned", str(f.return_path), "--output", str(f.output)]
    drafts.main(args)
    stdout = capsys.readouterr().out
    assert '"drafted_records": 2' in stdout
    for private in ("SYNTHETIC", "train-fixed", "CWE-89", "lookup", "database", str(tmp_path)):
        assert private not in stdout
    before = {p: p.read_bytes() for p in f.output.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as exc: drafts.main(args)
    assert exc.value.code == 2 and {p: p.read_bytes() for p in before} == before
    assert "FileExistsError" in capsys.readouterr().err
    with pytest.raises(SystemExit): drafts.main(args + ["--reviews", str(f.return_path)])


def test_revoked_governance_refuses_without_outputs_or_private_diagnostics(tmp_path, monkeypatch, capsys):
    from sentinel.train import data
    f = return_fixture(tmp_path, monkeypatch)
    f.return_path.write_text(json.dumps(f.returned))
    def revoked(*args, **kwargs):
        raise data.GovernanceError("PRIVATE_SOURCE_CANARY")
    monkeypatch.setattr(data, "load_training_data", revoked)
    with pytest.raises(SystemExit) as exc:
        drafts.main(["pilot", "import-chatgpt", "--pilot", str(f.pilot), "--chatgpt-export", str(f.packet_path),
                     "--returned", str(f.return_path), "--output", str(f.output)])
    assert exc.value.code == 2 and not f.output.exists()
    assert "PRIVATE_SOURCE_CANARY" not in capsys.readouterr().err


@pytest.mark.parametrize("protected", ["holdout", "final-test", "quarantine"])
def test_protected_output_path_is_refused(tmp_path, monkeypatch, protected):
    f = return_fixture(tmp_path, monkeypatch)
    f.output = tmp_path / protected / "imported"
    calls = len(f.calls)
    with pytest.raises(sem.SemanticError): run_import(f)
    assert not f.output.exists() and len(f.calls) == calls


def test_symlink_output_and_partial_previous_output_are_refused(tmp_path, monkeypatch):
    f = return_fixture(tmp_path, monkeypatch)
    f.output.symlink_to(f.preflight, target_is_directory=True)
    with pytest.raises(sem.SemanticError): run_import(f)
    f.output.unlink()
    f.output.mkdir(mode=0o700)
    sentinel = f.output / "partial.txt"
    sentinel.write_text("existing")
    with pytest.raises(FileExistsError): run_import(f)
    assert sentinel.read_text() == "existing"
    assert not (f.output / "complete.json").exists()
