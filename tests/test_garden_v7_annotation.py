"""Synthetic source-bound pilot artifacts; these are not real semantic assessments."""
from copy import deepcopy
import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.garden import v7_annotation as a, v7_drafts as drafts, v7_review as review, v7_semantics as sem
from sentinel.garden.v7_quality import _duplicate_audit
from tests.test_garden_v7_semantics import BASE
from tests.test_garden_v7_review import _paired_review_fixture, approved_review


def fixture(tmp_path, monkeypatch, *, no_facts=False):
    from sentinel.garden import g1_regions
    from sentinel.train import data
    bundle, facts, _ = _paired_review_fixture()
    # Distinct validation content proves its bytes cannot enter the training export.
    from sentinel.garden._v7_fact_worker import analyze
    val = bundle.validation[0]
    val["input"]["code"] += "# VALIDATION_SECRET_CANARY\n"
    bundle.manifest[val["record_id"]]["supervision"]["input_sha256"] = a.digest(val["input"])
    facts[val["record_id"]] = analyze({"language": "python", "code": val["input"]["code"], "start_line": 1})
    sidecar = sem.build_sidecar(bundle, BASE, {} if no_facts else facts)
    _, duplicate = _duplicate_audit(bundle.train + bundle.validation)
    mandatory = {rid for key in ("exact_groups", "normalized_groups") for group in duplicate[key]
                 if group["different_labels"] for rid in group["record_ids"]}
    package = review.build_review_package(sidecar, bundle, sample_size=48, seed=1234, mandatory_record_ids=mandatory)
    public = {"version": "garden-v7-cpu-preflight-v1", "code": {"commit": a.INITIAL_COMMIT, "dirty": False},
        "evidence": {"base": {"data_sha256": BASE, "manifest_sha256": bundle.manifest_sha256,
                              "validation_unchanged": True, "protected_exports_opened": False},
                     "review_sample": {"cases": len(package["cases"]), **package["policy"]}},
        "checks": {name: {"required": True, "status": "verified"} for name in (
            "governed_original_v6", "semantic_sidecar", "private_review_package", "visible_fact_extraction", "isolated_parser_readiness")}}
    # Expected unresolved semantic review is NOT a prerequisite for annotation.
    public["checks"]["reviewed_semantic_tokens"] = {"required": True, "status": "rejected", "code": "no_qualified_semantic_training_cohort"}
    public["checks"]["optional_context_extension"] = {"required": False, "status": "rejected"}
    preflight = tmp_path / "preflights" / "original"
    preflight.mkdir(parents=True)
    for name, value in {"candidates.json": sidecar, "review-package.json": package, "shareable.json": public,
                        "candidate-drafts.json": drafts.export_drafts(sidecar, package)}.items():
        (preflight / name).write_text(json.dumps(value))
    calls = []
    def governed(path, **kw):
        calls.append(kw)
        return SimpleNamespace(verified_records=bundle, sha256=BASE)
    monkeypatch.setattr(data, "load_training_data", governed)
    monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", BASE)
    monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", bundle.manifest_sha256)
    pilot = tmp_path / "pilot"
    return SimpleNamespace(bundle=bundle, sidecar=sidecar, package=package, public=public,
                           preflight=preflight, pilot=pilot, calls=calls)


def json_at(folder, name):
    return json.loads((folder / name).read_text())


def prepare(f):
    return a.prepare(f.preflight, Path("configs/garden/seed_v6.yaml"), f.pilot)


def complete_first(f, *, all_cases=True):
    first = json_at(f.pilot, "first-pass-template.json")
    for item in first["cases"] if all_cases else first["cases"][:1]:
        worksheet = json_at(f.pilot, f"worksheets/{item['case_id']}.json")
        refs = [worksheet["mechanical_facts"]["facts"][0]["fact_id"]]
        item.update(status="complete", author={"id": "SYNTHETIC AUTHOR", "kind": "human"}, timestamp="2026-12-05T12:00:00Z",
            prior_exposure={"label": False, "sibling": False, "advisory": False}, minutes=12,
            evidence_state="conditional", judgment="undetermined", program_behavior="Synthetic behavior observation.",
            security_property="Synthetic property only.", protection="Not established by this fixture.",
            missing_information="Unknown runtime behavior in this fixture.", primary_reason="unproven_callee_behavior",
            evidence=[{"statement": "Synthetic conditional observation.", "fact_refs": refs, "assumptions": ["Synthetic premise."]}])
    return first


def complete_reconciliation(session):
    value = json_at(session, "reconciliation-template.json")
    for item in value["cases"]:
        item.update(status="complete", author={"id": "SYNTHETIC AUTHOR", "kind": "human"}, timestamp="2026-12-05T12:20:00Z",
            final_state="conditional", label_relation="unverifiable", primary_reason="unproven_callee_behavior",
            explanation="Synthetic only. Cannot establish the fixture label.", minutes=3)
    return value


def complete_drafts(f, session):
    value = json_at(session, "drafts-template.json")
    rows = {r["original"]["record_id"]: r for r in f.sidecar["records"]}
    for item in value["records"]:
        item["action"] = "replace"
        for claim in item["claims"]:
            claim.update(text="Synthetic proposed " + claim["role"], assumptions=["Synthetic explicit premise."],
                         fact_refs=[rows[item["binding"]["record_id"]]["mechanical_facts"]["facts"][0]["fact_id"]])
    return value


def test_actual_package_shape_train_only_and_source_blind_worksheets(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    before = {p.name: p.read_bytes() for p in f.preflight.iterdir()}
    counts = prepare(f)
    assert counts == {"package_total": 3, "training_selected": 2, "validation_not_exported": 1}
    manifest = json_at(f.pilot, "manifest.json")
    assert {b["record_id"] for b in manifest["bindings"].values()} == {r["record_id"] for r in f.bundle.train}
    for path in (f.pilot / "worksheets").iterdir():
        w = json.loads(path.read_text())
        raw = json.dumps(w)
        for secret in ("train-vulnerable", "train-fixed", "validation-unrelated", "CWE-89", "Historical fixture", "original_label", "candidate", "counterpart", "review_metadata"):
            assert secret not in raw
        assert w["visible_input"] == f.bundle.train[0]["input"]
        assert w["numbered_source"].startswith("1 | def lookup")
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert all(c == a.first_pass(c["case_id"]) for c in json_at(f.pilot, "first-pass-template.json")["cases"])
    assert stat.S_IMODE(f.pilot.stat().st_mode) == 0o700
    assert f.calls == [{"tasks": ("detection", "patch"), "retain_records": True}]
    assert {p.name: p.read_bytes() for p in f.preflight.iterdir()} == before
    with pytest.raises(FileExistsError): prepare(f)


@pytest.mark.parametrize("bad", ["display", "metadata", "seed", "sample", "missing_case", "candidate", "public_identity", "public_sample", "dirty", "parser_readiness"])
def test_tampered_initial_artifacts_fail_before_output(tmp_path, monkeypatch, bad):
    f = fixture(tmp_path, monkeypatch)
    package, public = f.package, f.public
    if bad == "display": package["cases"][0]["visible_input"]["numbered_source"] = "forged source"
    elif bad == "metadata": package["cases"][0]["review_metadata"]["advisory_id"] = "forged"
    elif bad == "seed": package["policy"]["seed"] = 2
    elif bad == "sample": package["policy"]["sample_size"] = 100
    elif bad == "missing_case": package["cases"].pop()
    elif bad == "candidate": package["cases"][0]["binding"]["candidate_sha256"] = "0" * 64
    elif bad == "public_identity": public["evidence"]["base"]["data_sha256"] = "0" * 64
    elif bad == "public_sample": public["evidence"]["review_sample"]["cases"] = 99
    elif bad == "dirty": public["code"]["dirty"] = True
    elif bad == "parser_readiness": public["checks"]["isolated_parser_readiness"]["status"] = "rejected"
    (f.preflight / "review-package.json").write_text(json.dumps(package))
    (f.preflight / "shareable.json").write_text(json.dumps(public))
    with pytest.raises(sem.SemanticError): prepare(f)
    assert not f.pilot.exists()


def test_full_authoring_round_trip_retains_unknowns_private_reports_and_validation(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    prepare(f)
    first = complete_first(f)
    session = tmp_path / "session"
    a.reconcile(f.pilot, first, session)
    metadata = json_at(session, "session.json")["metadata"]
    assert len(metadata) == 2 and "CWE-89" in json.dumps(metadata)
    assert "Historical fixture evidence" not in json.dumps(metadata)
    rec = complete_reconciliation(session)
    edited = complete_drafts(f, session)
    out = tmp_path / "report"
    report = a.collect(session, rec, edited, None, out)
    current = json_at(out, "candidates.json")
    original_val = next(r for r in f.sidecar["records"] if r["original"]["split"] == "validation")
    assert next(r for r in current["records"] if r["original"]["split"] == "validation") == original_val
    assert report["coverage"]["drafted_records"] == 2
    assert report["coverage"]["human_approved_records"] == 0
    assert report["pairs"]["drafted_groups_complete"] == 1
    assert report["pairs"]["selected_binary_twins"] == 1
    assert report["minutes"]["author"]["median"] == 12
    assert report["minutes"]["human_ledger_review"]["n"] == 0
    assert report["adversarial_checks"]["performed"] == 0
    assert report["selection"]["full_training"]["records"] == 2
    assert report["first_pass_states"] == {"conditional": 2}
    for secret in ("SYNTHETIC AUTHOR", "Synthetic", "def lookup", "database.execute", "train-fixed", "CWE-89"):
        # CWE is an allowed public category, not private free text.
        if secret != "CWE-89": assert secret not in json.dumps(report)
    assert json_at(out, "reviews.json")["reviews"] == []
    assert json_at(session, "first-pass-sealed.json") == first
    assert all(json.loads(p.read_text())["attestation"] is None for p in (out / "review-forms").iterdir())
    # Actual supplied ledger is distinct from author self-assessment.
    human = review.empty_ledger(current)
    human["reviews"] = [approved_review(next(r for r in current["records"] if r["original"]["record_id"] == "train-fixed"))]
    ledger = tmp_path / "synthetic-human-review.json"
    ledger.write_text(json.dumps(human))
    approved = a.collect(session, rec, edited, ledger, tmp_path / "reviewed-report")
    assert approved["coverage"]["human_approved_records"] == 1
    assert approved["coverage"]["pair_closed_approved_records"] == 0
    assert approved["coverage"]["approved_records_waiting_for_pair"] == 1
    assert approved["pairs"]["approved_groups_complete"] == 0


@pytest.mark.parametrize("bad", ["omitted", "duplicate", "unknown", "extra", "no_refs", "bad_refs", "unstarted", "no_time_zone", "negative_time", "nan_time", "external_ai", "unreported_exposure"])
def test_first_pass_refusals(tmp_path, monkeypatch, bad):
    f = fixture(tmp_path, monkeypatch)
    prepare(f)
    first = complete_first(f)
    item = first["cases"][0]
    if bad == "omitted": first["cases"].pop()
    elif bad == "duplicate": first["cases"].append(deepcopy(item))
    elif bad == "unknown": item["case_id"] = "validation-unrelated"
    elif bad == "extra": item["label"] = "finding"
    elif bad == "no_refs": item["evidence"][0]["fact_refs"] = []
    elif bad == "bad_refs": item["evidence"][0]["fact_refs"] = ["made-up"]
    elif bad == "unstarted": item["status"] = "not_started"
    elif bad == "no_time_zone": item["timestamp"] = "2026-12-05T12:00:00"
    elif bad == "negative_time": item["minutes"] = -1
    elif bad == "nan_time": item["minutes"] = float("nan")
    elif bad == "external_ai": item["author"]["kind"] = "external_ai"
    elif bad == "unreported_exposure": item["prior_exposure"]["sibling"] = None
    with pytest.raises(sem.SemanticError): a.reconcile(f.pilot, first, tmp_path / "session")
    assert not (tmp_path / "session").exists()


def test_parser_failure_remains_selected_and_distinct_from_context_insufficiency(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch, no_facts=True)
    prepare(f)
    first = json_at(f.pilot, "first-pass-template.json")
    for item in first["cases"]:
        item.update(status="complete", author={"id": "SYNTHETIC AUTHOR", "kind": "human"}, timestamp="2026-12-05T12:00:00Z",
            prior_exposure={"label": False, "sibling": False, "advisory": False}, evidence_state="unassessed", judgment="undetermined",
            program_behavior="Not assessed.", security_property="Not assessed.", protection="Not assessed.",
            missing_information="No importer-compatible fact references; not proof of missing semantic context.", primary_reason="parser_reference_unavailable")
    session = tmp_path / "session"
    a.reconcile(f.pilot, first, session)
    report = a.collect(session, json_at(session, "reconciliation-template.json"), json_at(session, "drafts-template.json"), None, tmp_path / "report")
    assert report["coverage"]["training_selected"] == report["coverage"]["no_bound_facts"] == 2
    assert report["first_pass_states"] == {"unassessed": 2}
    assert report["first_pass_reasons"] == {"parser_reference_unavailable": 2}
    assert report["minutes"]["author"]["median"] is None


def test_uncompleted_cases_remain_denominator_and_cannot_be_drafted(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    prepare(f)
    first = complete_first(f, all_cases=False)
    session = tmp_path / "session"
    a.reconcile(f.pilot, first, session)
    assert len(json_at(session, "session.json")["metadata"]) == 1
    rec = complete_reconciliation(session)
    edited = complete_drafts(f, session)
    report = a.collect(session, rec, edited, None, tmp_path / "report")
    assert report["coverage"]["training_selected"] == 2
    assert report["coverage"]["first_pass_complete"] == 1 and report["coverage"]["not_started"] == 1
    rec["cases"][0] = a.reconcile_form(rec["cases"][0]["case_id"])
    with pytest.raises(sem.SemanticError, match="requires_sealed"):
        a.collect(session, rec, edited, None, tmp_path / "invalid-report")


@pytest.mark.parametrize("bad", ["same_author", "stale_candidate", "contradictory_check", "unsupported_label", "disputed_label"])
def test_adversarial_and_reconciliation_states_bound_without_approvals(tmp_path, monkeypatch, bad):
    f = fixture(tmp_path, monkeypatch)
    prepare(f)
    session = tmp_path / "session"
    a.reconcile(f.pilot, complete_first(f), session)
    rec, edited = complete_reconciliation(session), complete_drafts(f, session)
    current = drafts.apply_drafts(f.sidecar, edited, f.bundle, BASE)
    alias = rec["cases"][0]["case_id"]
    rid = json_at(session, "session.json")["metadata"][alias]["binding"]["record_id"]
    sha = next(r["candidate"]["sha256"] for r in current["records"] if r["original"]["record_id"] == rid)
    check = rec["cases"][0]["adversarial_check"]
    check.update(status="no_objection", actor={"id": "SYNTHETIC INDEPENDENT PASS", "kind": "local_ai"},
                 independent=True, candidate_sha256=sha, minutes=2)
    if bad == "same_author": check["actor"]["id"] = "SYNTHETIC AUTHOR"
    elif bad == "stale_candidate": check["candidate_sha256"] = "f" * 64
    elif bad == "contradictory_check": check["concerns"] = ["Still unresolved."]
    elif bad == "unsupported_label": rec["cases"][0].update(final_state="insufficient_context", label_relation="supported")
    elif bad == "disputed_label": rec["cases"][0].update(final_state="sufficient", label_relation="disputed")
    with pytest.raises(sem.SemanticError): a.collect(session, rec, edited, None, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_governance_revocation_no_source_output_and_private_errors(tmp_path, monkeypatch, capsys):
    from sentinel.train import data
    f = fixture(tmp_path, monkeypatch)
    def revoked(*args, **kwargs): raise data.GovernanceError("PRIVATE_DATA_CANARY")
    monkeypatch.setattr(data, "load_training_data", revoked)
    with pytest.raises(SystemExit) as exc:
        drafts.main(["pilot", "prepare", "--preflight", str(f.preflight), "--output", str(f.pilot)])
    assert exc.value.code == 2 and not f.pilot.exists()
    assert "PRIVATE_DATA_CANARY" not in capsys.readouterr().err


def test_protected_symlink_and_incomplete_outputs_refused(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    for path in (tmp_path / "holdout", tmp_path / "final-test", tmp_path / "quarantine"):
        with pytest.raises(SystemExit):
            drafts.main(["pilot", "prepare", "--preflight", str(path), "--output", str(f.pilot)])
    assert not f.calls
    link = tmp_path / "linked"
    link.symlink_to(f.preflight, target_is_directory=True)
    with pytest.raises(sem.SemanticError): a.prepare(link, Path("configs/garden/seed_v6.yaml"), f.pilot)
    f.pilot.mkdir()
    with pytest.raises(OSError): a.load_pilot(f.pilot)


def test_sealed_source_and_first_pass_cannot_be_silently_modified(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    prepare(f)
    first = complete_first(f)
    session = tmp_path / "session"
    a.reconcile(f.pilot, first, session)
    first["cases"][0]["judgment"] = "finding"
    (session / "first-pass-sealed.json").write_text(json.dumps(first))
    with pytest.raises(sem.SemanticError, match="sealed_pilot_file_changed"):
        a.collect(session, complete_reconciliation(session), complete_drafts(f, session), None, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_single_command_discovery_refuses_ambiguity_and_uses_no_weights(tmp_path, monkeypatch, capsys):
    import sys
    f = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(a, "ROOT", tmp_path)
    before = {k for k in sys.modules if k in {"torch", "transformers", "peft"}}
    drafts.main(["pilot", "prepare", "--output", str(f.pilot)])
    assert {k for k in sys.modules if k in {"torch", "transformers", "peft"}} == before
    assert '"training_selected": 2' in capsys.readouterr().out
    another = tmp_path / "preflights" / "second"
    another.mkdir()
    (another / "shareable.json").write_text(json.dumps(f.public))
    with pytest.raises(sem.SemanticError, match="ambiguous"): a.discover_preflight()


@pytest.mark.parametrize("bad", ["own_approval", "forged_time", "stale_time"])
def test_human_review_authorship_and_elapsed_time_bindings(tmp_path, monkeypatch, bad):
    f = fixture(tmp_path, monkeypatch)
    prepare(f)
    session = tmp_path / "session"
    a.reconcile(f.pilot, complete_first(f), session)
    rec, edited = complete_reconciliation(session), complete_drafts(f, session)
    current = drafts.apply_drafts(f.sidecar, edited, f.bundle, BASE)
    alias = rec["cases"][0]["case_id"]
    rid = json_at(session, "session.json")["metadata"][alias]["binding"]["record_id"]
    actual = approved_review(next(r for r in current["records"] if r["original"]["record_id"] == rid))
    ledger = review.empty_ledger(current)
    ledger["reviews"] = [actual]
    if bad == "own_approval": actual["reviewer"]["id"] = "SYNTHETIC AUTHOR"
    if bad == "forged_time": ledger["reviews"] = []
    rec["cases"][0]["human_review_timing"] = {"review_sha256": "0" * 64 if bad == "stale_time" else a.digest(actual), "minutes": 20}
    path = tmp_path / "supplied-review.json"
    path.write_text(json.dumps(ledger))
    with pytest.raises(sem.SemanticError): a.collect(session, rec, edited, path, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


def test_actual_human_defer_time_and_ai_check_are_not_qualified_approval(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    prepare(f)
    session = tmp_path / "session"
    a.reconcile(f.pilot, complete_first(f), session)
    rec, edited = complete_reconciliation(session), complete_drafts(f, session)
    current = drafts.apply_drafts(f.sidecar, edited, f.bundle, BASE)
    alias = rec["cases"][0]["case_id"]
    rid = json_at(session, "session.json")["metadata"][alias]["binding"]["record_id"]
    row = next(r for r in current["records"] if r["original"]["record_id"] == rid)
    actual = approved_review(row)
    actual["decision"] = "defer"
    actual["reviewer"].update(qualified=False, independent=False)
    actual["checks"]["input_sufficient"] = "unknown"
    actual["label_status"] = "unverifiable"
    ledger = review.empty_ledger(current)
    ledger["reviews"] = [actual]
    rec["cases"][0]["human_review_timing"] = {"review_sha256": a.digest(actual), "minutes": 20}
    rec["cases"][0]["adversarial_check"].update(status="concerns", actor={"id": "SYNTHETIC LOCAL CHECKER", "kind": "local_ai"},
        independent=True, candidate_sha256=row["candidate"]["sha256"], minutes=2, concerns=["Synthetic unresolved premise."])
    path = tmp_path / "supplied-review.json"
    path.write_text(json.dumps(ledger))
    report = a.collect(session, rec, edited, path, tmp_path / "report")
    assert report["coverage"]["human_approved_records"] == 0
    assert report["minutes"]["human_ledger_review"]["mean"] == 20
    assert report["human_decisions"] == {"defer": 1}
    assert report["human_check_failures"]["input_sufficient"]["unknown"] == 1
    assert report["adversarial_checks"]["by_actor_kind"]["local_ai"] == {"performed": 1, "independent_declared": 1}
    assert report["adversarial_checks"]["with_concerns"] == 1


def test_partial_private_publication_has_no_completion_and_no_overwrite(tmp_path, monkeypatch):
    destination = tmp_path / "partial"
    publish = review.publish_private_json
    def interrupted(value, path):
        if path.name == "second.json": raise OSError("synthetic interruption")
        publish(value, path)
    monkeypatch.setattr(review, "publish_private_json", interrupted)
    with pytest.raises(OSError): a._write_set(destination, {"first.json": {"private": "fixture"}, "second.json": {}})
    assert (destination / "first.json").exists() and not (destination / "complete.json").exists()
    assert stat.S_IMODE((destination / "first.json").stat().st_mode) == 0o600
    with pytest.raises(FileExistsError): a._write_set(destination, {"first.json": {"private": "replacement"}})
    assert json_at(destination, "first.json") == {"private": "fixture"}


def test_documented_cli_reconcile_report_and_unchanged_sources(tmp_path, monkeypatch, capsys):
    f = fixture(tmp_path, monkeypatch)
    original = {p.name: p.read_bytes() for p in f.preflight.iterdir()}
    drafts.main(["pilot", "prepare", "--preflight", str(f.preflight), "--output", str(f.pilot)])
    first_path, rec_path, draft_path = (tmp_path / name for name in ("first-working.json", "reconcile-working.json", "draft-working.json"))
    first_path.write_text(json.dumps(complete_first(f)))
    session = tmp_path / "session"
    drafts.main(["pilot", "reconcile", "--pilot", str(f.pilot), "--first-pass", str(first_path), "--output", str(session)])
    rec_path.write_text(json.dumps(complete_reconciliation(session)))
    draft_path.write_text(json.dumps(complete_drafts(f, session)))
    output = tmp_path / "report"
    args = ["pilot", "report", "--session", str(session), "--reconciliation", str(rec_path),
            "--drafts", str(draft_path), "--output", str(output)]
    drafts.main(args)
    assert json_at(output, "shareable.json")["coverage"]["drafted_records"] == 2
    assert {p.name: p.read_bytes() for p in f.preflight.iterdir()} == original
    assert len(f.calls) == 3
    stdout = capsys.readouterr().out
    for private in ("SYNTHETIC", "lookup", "database", "CWE-89", "train-fixed"):
        assert private not in stdout
    before = (output / "complete.json").read_bytes()
    with pytest.raises(SystemExit) as exc: drafts.main(args)
    assert exc.value.code == 2 and (output / "complete.json").read_bytes() == before


def test_authorized_chatgpt_export_prepares_one_allowlisted_packet(tmp_path, monkeypatch, capsys):
    f = fixture(tmp_path, monkeypatch)
    output = tmp_path / "chatgpt-review.json"
    args = ["pilot", "export-chatgpt", "--preflight", str(f.preflight), "--pilot", str(f.pilot), "--output", str(output)]
    with pytest.raises(SystemExit) as exc: drafts.main(args)
    assert exc.value.code == 2 and not f.calls and not f.pilot.exists() and not output.exists()
    drafts.main(args + ["--allow-chatgpt"])
    packet = json.loads(output.read_text())
    assert packet["case_count"] == len(packet["cases"]) == 2
    assert packet["authorization"] == {"destination": "this ChatGPT conversation",
        "scope": "selected_governed_training_cases_only", "operator_authorized": True,
        "human_approval": False, "training_authorization": False}
    assert packet["packet_sha256"] == a.digest({k: v for k, v in packet.items() if k != "packet_sha256"})
    for canary in ("VALIDATION_SECRET_CANARY", "train-vulnerable", "train-fixed", "validation-unrelated",
                   "Historical fixture", "CWE-89", "review_metadata", "original_label", "counterpart_record_ids", str(tmp_path)):
        assert canary not in json.dumps(packet)
    assert packet["first_pass_template"] == json_at(f.pilot, "first-pass-template.json")
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    before = output.read_bytes()
    drafts.main(args + ["--allow-chatgpt"])
    assert output.read_bytes() == before
    assert "VALIDATION_SECRET_CANARY" not in capsys.readouterr().out
    output.write_text("{}")
    with pytest.raises(SystemExit): drafts.main(args + ["--allow-chatgpt"])
    assert output.read_text() == "{}"


def test_chatgpt_authorship_requires_bound_export_and_remains_ai(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    packet_path = tmp_path / "chatgpt-review.json"
    a.export_chatgpt(f.pilot, packet_path, authorized=True, preflight=f.preflight)
    first = complete_first(f)
    for item in first["cases"]:
        item["author"] = {"id": "SYNTHETIC CHATGPT AUTHOR", "kind": "chatgpt_ai"}
    with pytest.raises(sem.SemanticError, match="requires_bound_export"):
        a.reconcile(f.pilot, first, tmp_path / "refused")
    session = tmp_path / "session"
    a.reconcile(f.pilot, first, session, chatgpt_export=packet_path)
    rec = complete_reconciliation(session)
    for item in rec["cases"]:
        item["author"] = {"id": "SYNTHETIC CHATGPT AUTHOR", "kind": "chatgpt_ai"}
    report = a.collect(session, rec, complete_drafts(f, session), None, tmp_path / "report")
    assert report["first_pass_by_actor_kind"]["chatgpt_ai"] == {"conditional": 2}
    assert report["first_pass_by_actor_kind"]["human"] == report["first_pass_by_actor_kind"]["local_ai"] == {}
    assert report["coverage"]["human_approved_records"] == 0
    assert report["reconciled_by_actor_kind"]["chatgpt_ai"] == {"conditional": 2}


@pytest.mark.parametrize("bad", ["source", "validation", "labels", "scope", "authorization", "template"])
def test_chatgpt_packet_tampering_refused_even_with_recomputed_hash(tmp_path, monkeypatch, bad):
    f = fixture(tmp_path, monkeypatch)
    packet_path = tmp_path / "chatgpt-review.json"
    packet = a.export_chatgpt(f.pilot, packet_path, authorized=True, preflight=f.preflight)
    if bad == "source": packet["cases"][0]["visible_input"]["code"] = "forged source"
    elif bad == "validation": packet["cases"].append(deepcopy(packet["cases"][0]))
    elif bad == "labels": packet["cases"][0]["label"] = "finding"
    elif bad == "scope": packet["authorization"]["scope"] = "all_records"
    elif bad == "authorization": packet["authorization"]["operator_authorized"] = False
    elif bad == "template": packet["first_pass_template"]["cases"].pop()
    packet["packet_sha256"] = a.digest({k: v for k, v in packet.items() if k != "packet_sha256"})
    packet_path.write_text(json.dumps(packet))
    with pytest.raises(sem.SemanticError, match="source_or_scope"):
        a.reconcile(f.pilot, complete_first(f), tmp_path / "refused", chatgpt_export=packet_path)
    assert not (tmp_path / "refused").exists()


def test_chatgpt_export_reloads_rights_on_every_call(tmp_path, monkeypatch):
    from sentinel.train import data
    f = fixture(tmp_path, monkeypatch)
    output = tmp_path / "review.json"
    a.export_chatgpt(f.pilot, output, authorized=True, preflight=f.preflight)
    before = output.read_bytes()
    def revoked(*args, **kwargs): raise data.GovernanceError("synthetic revoked source")
    monkeypatch.setattr(data, "load_training_data", revoked)
    with pytest.raises(data.GovernanceError): a.export_chatgpt(f.pilot, output, authorized=True)
    assert before == output.read_bytes()
