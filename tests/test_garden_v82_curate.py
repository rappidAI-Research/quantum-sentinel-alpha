"""The curated Garden v8.2 export on harmless synthetic inputs: every rule on its own defect, evidence promotion,
deduplication, the v8 contract, determinism and the lifecycle (build, verify, materialize), the identities the SFT
gate audits, and the governed gate itself."""
import hashlib
import json
from dataclasses import replace

import pytest

from sentinel.garden.v82 import curate, inputs
from tests import garden_v82_fixtures as fx


def _root(tmp_path, layout=None, execution=None, pillars=()):
    root = fx.make_root(tmp_path, layout)
    (root / "data/garden/v82").mkdir(parents=True, exist_ok=True)
    (root / curate.EXECUTION).write_text(json.dumps({"families": execution or {}}))
    (root / curate.CWE_HIERARCHY).write_text(json.dumps({"entries": {c: {"abstraction": "Pillar"} for c in pillars}}))
    (root / curate.DECISION).write_text(json.dumps({"decided_by": "owner"}))
    return root


def _render(root):
    blobs = curate.render(inputs.Paths(root=root))
    rows = {split: [json.loads(l) for l in blobs[f"{split}.jsonl"].decode().splitlines()] for split in ("train", "validation")}
    return blobs, rows, json.loads(blobs["selection.json"])


def _families(rows, split="train"):
    return sorted({r["family_id"] for r in rows[split]})


def _reasons(selection, record_id):
    return next(e["reasons"] for e in selection["excluded"] if e["record_id"] == record_id)


def test_tier_c_without_evidence_leaves_and_everything_else_stays_unchanged(tmp_path):
    root = _root(tmp_path)
    blobs, rows, selection = _render(root)
    assert _families(rows) == ["gv8-a", "gv8-b"] and _families(rows, "validation") == ["gv8-v"]
    assert _reasons(selection, "gv81-c:vulnerable:A_isolated") == ["no_execution_or_mechanism_evidence"]
    assert _reasons(selection, "gv81-c:vulnerable:A_isolated:semantic") == ["no_execution_or_mechanism_evidence",
                                                                            "semantic_twin_excluded"]
    # a kept record is byte-identical to its v8.1 line
    original = {json.loads(l)["record_id"]: l for l in (root / "runs/garden_v81/export/train.jsonl").read_text().splitlines()}
    for line in blobs["train.jsonl"].decode().splitlines():
        assert line == original[json.loads(line)["record_id"]]
    manifest = json.loads(blobs["export_manifest.json"])
    assert manifest["files"]["train.jsonl"]["records"] == len(rows["train"]) == 20
    assert selection["summary"]["after"]["train"]["detection_by_tier"] == {"A": 4, "B": 6}


def test_newer_execution_evidence_promotes_and_contradicting_evidence_excludes(tmp_path):
    verified = {"gv81-c": {"status": "verified_property_difference", "origin": "v8.2 re-run"}}
    _, rows, selection = _render(_root(tmp_path, execution=verified))
    promoted = [r for r in rows["train"] if r["family_id"] == "gv81-c"]
    assert promoted and all(r["tier"] == "A" for r in promoted)
    assert selection["summary"]["metadata_changes"]["tier_promoted_to_A_by_newer_execution_evidence"] == len(promoted)
    disputed = {"gv8-b": {"status": "unsupported_or_disputed", "reason": "reference_fix_fails_poc"}}
    _, rows, selection = _render(_root(tmp_path / "2", execution=disputed))
    assert "gv8-b" not in _families(rows)
    assert "execution_does_not_support_label" in _reasons(selection, "gv8-b:corrected:B_context")


def test_a_vitest_assertion_match_is_recorded_but_does_not_promote(tmp_path):
    pending = {"gv81-c": {"status": "verified_property_difference", "reason": "matched_vitest_assertion_difference"}}
    _, rows, selection = _render(_root(tmp_path, execution=pending))
    assert "gv81-c" not in _families(rows)  # still Tier C: needs review against the property first
    assert selection["family_evidence"]["gv81-c"]["promotion"] == "pending review against the property"


def test_r5_admits_a_vitest_match_only_after_the_owner_accepted_it_against_the_property(tmp_path):
    pending = {"gv81-c": {"status": "verified_property_difference", "reason": "matched_vitest_assertion_difference"}}
    root = _root(tmp_path, execution=pending)
    (root / curate.PROFILES["r5"]["execution"]).write_text(json.dumps({"families": pending}))
    (root / curate.PROFILES["r5"]["symbol_review"]).write_text(json.dumps({"families": {}}))
    review = root / curate.PROFILES["r5"]["property_review"]
    for decision, kept in (("rejected", False), ("accepted", True)):
        review.write_text(json.dumps({"families": {"gv81-c": {"decision": decision}}}))
        _, rows, selection = _render_profile(root, "r5")
        assert ("gv81-c" in _families(rows)) is kept
        evidence = selection["family_evidence"]["gv81-c"]
        assert ("property_review" in evidence) is kept and ("promotion" in evidence) is not kept
    assert all(r["tier"] == "C" for r in rows["train"] if r["family_id"] == "gv81-c")  # the record tier stays
    assert any(k.startswith("family_fix_verified_owner_reviewed_property/") for k in selection["evidence_levels"]["train"])
    manifest = json.loads(curate.render(inputs.Paths(root=root), "r5")["export_manifest.json"])
    assert curate.PROFILES["r5"]["property_review"] in manifest["inputs_sha256"]  # the review is bound
    _, rows, _ = _render_profile(root, "r4")
    assert "gv81-c" not in _families(rows)  # r4 has no review: still pending


def test_a_pillar_cwe_family_leaves(tmp_path):
    _, rows, selection = _render(_root(tmp_path, pillars=("CWE-0",)))
    assert rows["train"] == [] and "pillar_cwe" in _reasons(selection, "gv8-a:vulnerable:A_isolated")


def test_near_identical_code_with_another_decision_removes_both_units(tmp_path):
    layout = fx.default_layout()
    layout["train"] = [r for r in layout["train"] if r["family_id"] != "gv81-c"]
    swapped = lambda f, v: fx.code("gv8-b", "corrected" if v == "vulnerable" else "vulnerable")  # noqa: E731
    layout["train"] += fx.records("gv8-d", "train", "B", code_of=swapped, file="other.py")
    layout["v8_families"].append(fx.v8_family("gv8-d", "train", "org/delta", "B"))
    layout["approvals"].append("org/delta")
    _, rows, selection = _render(_root(tmp_path, layout))
    kept = {(r["family_id"], r["variant"]) for r in rows["train"]}
    assert ("gv8-b", "vulnerable") not in kept and ("gv8-d", "corrected") not in kept
    assert ("gv8-b", "insufficient") in kept  # its code has no conflict
    assert "near_identical_code_label_conflict" in _reasons(selection, "gv8-d:corrected:A_isolated")
    # the remaining partner of a broken pair keeps no pair id (the v8 contract allows complete pairs only)
    assert all(r["pair_id"] is None for r in rows["train"] if r["family_id"] in ("gv8-b", "gv8-d") and r["task"] == "detection")


def test_duplicate_code_keeps_the_unit_with_the_strongest_evidence(tmp_path):
    layout = fx.default_layout()
    same = lambda f, v: fx.code("gv8-a", v)  # noqa: E731 - gv8-z repeats gv8-a's code with the same labels
    layout["train"] += fx.records("gv8-z", "train", "B", code_of=same, file="z.py")
    layout["v8_families"].append(fx.v8_family("gv8-z", "train", "org/zeta", "B"))
    layout["approvals"].append("org/zeta")
    _, rows, selection = _render(_root(tmp_path, layout))
    assert "gv8-a" in _families(rows) and "gv8-z" not in _families(rows)  # Tier A beats Tier B
    assert _reasons(selection, "gv8-z:vulnerable:B_context") == ["duplicate_code_across_families"]


def test_an_empty_analysis_leaves_while_its_detection_twin_stays(tmp_path):
    layout = fx.default_layout()
    twin = next(r for r in layout["train"] if r["record_id"] == "gv8-b:corrected:A_isolated:semantic")
    body = json.loads(twin["messages"][-1]["content"])
    body.update(inputs=[])
    twin["messages"][-1]["content"] = json.dumps(body)
    _, rows, selection = _render(_root(tmp_path, layout))
    ids = {r["record_id"] for r in rows["train"]}
    assert "gv8-b:corrected:A_isolated" in ids and "gv8-b:corrected:A_isolated:semantic" not in ids
    assert _reasons(selection, "gv8-b:corrected:A_isolated:semantic") == ["empty_analysis"]


def test_v82_review_statuses_are_excluded(tmp_path):
    layout = fx.default_layout()
    layout["v8_families"][1] = fx.v8_family("gv8-b", "train", "org/beta", "B", "unsupported_or_disputed", "poc_passes_on_vulnerable_tree")
    _, rows, selection = _render(_root(tmp_path, layout))
    assert "v82_status:unresolved" in _reasons(selection, "gv8-b:vulnerable:A_isolated")


def test_lifecycle_is_deterministic_and_refuses_silent_replacement(tmp_path, capsys):
    root = _root(tmp_path)
    assert curate.main(["build", "--root", str(root)]) == 0
    first = (root / curate.MANIFEST).read_bytes()
    assert curate.main(["verify", "--root", str(root)]) == 0
    (root / curate.EXPORT_DIR / "train.jsonl").unlink()
    assert curate.main(["materialize", "--root", str(root)]) == 0 and (root / curate.EXPORT_DIR / "train.jsonl").is_file()
    (root / curate.EXECUTION).write_text(json.dumps({"families": {"gv81-c": {"status": "verified_property_difference"}}}))
    assert curate.main(["verify", "--root", str(root)]) == 1
    assert curate.main(["materialize", "--root", str(root)]) == 1
    assert curate.main(["build", "--root", str(root)]) == 1 and (root / curate.MANIFEST).read_bytes() == first
    assert curate.main(["build", "--root", str(root), "--replace"]) == 0 and (root / curate.MANIFEST).read_bytes() != first


def test_identities_equal_what_the_sft_dataset_binds(tmp_path, monkeypatch):
    """The gate's audit and sentinel.sft compute the same kept-row identity for the curated export."""
    from sentinel.sft.config import load_config
    from sentinel.sft.dataset import load_dataset
    from tests import sft_fixtures as sf

    root = _root(tmp_path)
    assert curate.main(["build", "--root", str(root)]) == 0
    audit = curate.identities(inputs.Paths(root=root))
    for task, reply in (("detection", "control_target"), (["detection", "semantic"], {"detection": "control_target", "semantic": "messages"})):
        doc = sf.config_document(root / curate.EXPORT_DIR, tmp_path / "run")
        doc["data"].update(manifest=str(root / curate.MANIFEST), task=task, reply=reply, max_seq_len=1024)
        doc["evaluation"] = {"positive": "finding", "negative": "no_finding", "abstain": "abstain"}
        data = load_dataset(load_config(sf.write_config(tmp_path / "c.yaml", doc)))
        assert data.identity("detection") == audit["remaining_detection_sha256"]
        if isinstance(task, list):
            assert data.identity("semantic") == audit["remaining_semantic_sha256"]
    (root / curate.MANIFEST).write_text("{}")
    with pytest.raises(curate.CurationError, match="does not reproduce"):
        curate.identities(inputs.Paths(root=root))


def test_the_curated_manifest_is_governed(tmp_path, monkeypatch):
    from sentinel.sft import gates
    from sentinel.sft.config import load_config
    from sentinel.sft.dataset import load_dataset
    from tests import sft_fixtures as sf

    sf.write_dataset(tmp_path / "data")
    config = load_config(sf.write_config(tmp_path / "c.yaml", sf.config_document(tmp_path / "data", tmp_path / "run")))
    curated = "c" * 64
    monkeypatch.setattr(gates, "_v82_manifests", lambda: {curated: "baseline"})
    data = replace(load_dataset(config), manifest_sha256=curated)
    with pytest.raises(gates.ApprovalRequired, match="GARDEN_V82_TRAIN_APPROVED"):
        gates.authorize_training(config, data, real_foundation=False, environ={})
    env = {"GARDEN_V82_TRAIN_APPROVED": "1"}
    with pytest.raises(gates.ApprovalRequired, match="nothing else"):  # the synthetic task is not detection
        gates.authorize_training(config, data, real_foundation=False, environ=env)
    detection = replace(config, data=replace(config.data, task="detection"))
    monkeypatch.setattr(curate, "identities", lambda **k: {"remaining_detection_sha256": "x" * 64})
    with pytest.raises(gates.ApprovalRequired, match="audited"):
        gates.authorize_training(detection, data, real_foundation=False, environ=env)
    monkeypatch.setattr(curate, "identities", lambda **k: {"remaining_detection_sha256": data.identity("detection")})
    with pytest.raises(gates.ApprovalRequired, match="signed off"):
        gates.authorize_training(detection, data, real_foundation=False, environ=env)
    checked = gates.authorize_training(detection, data, real_foundation=False,
                                       environ={**env, gates.BINDING_APPROVAL: data.binding_sha256})
    assert checked["governed_dataset"] == "Garden v8.2 curated"
    assert gates.required_approvals(detection, data, real_foundation=True) == {
        gates.TRAIN_APPROVAL: "1", "GARDEN_V82_TRAIN_APPROVED": "1", gates.BINDING_APPROVAL: data.binding_sha256}


def test_the_committed_curated_candidates_pin_e2s_foundation_and_are_registered_in_q():
    """CI check: both v8.2 configurations load, read the committed curated manifest, and have Q stages."""
    from sentinel.eval import q
    from sentinel.sft import gates
    from sentinel.sft.config import load_config
    from sentinel.train.config import E2_CONFIG, PROJECT_ROOT, load_train_config

    e2 = load_train_config(E2_CONFIG)
    manifest = hashlib.sha256((PROJECT_ROOT / curate.MANIFEST).read_bytes()).hexdigest()
    assert gates._v82_manifests()[manifest] == "baseline" and manifest in gates._governed()
    for arm, stage, previous in (("ornith_sft_v82", "sft-ornith-v82", "ornith_sft_beta2"),
                                 ("ornith_sft_v82_multitask", "sft-ornith-v82-multitask", "ornith_sft_beta2_multitask")):
        foundation, (kind, path) = q.ARMS[arm]
        config = load_config(PROJECT_ROOT / path)
        assert (config.model.model_id, config.model.revision) == (e2.model_id, e2.revision)
        assert config.data.manifest == curate.MANIFEST and config.data.exclusions is None
        assert q.STAGES[stage] == ("ornith_e2_step200", previous, arm) and q.APPROVALS[stage] == gates.EVAL_APPROVAL
        beta2 = load_config(PROJECT_ROOT / q.ARMS[previous][1][1])
        assert config.training == replace(beta2.training, eval_every_steps=25, save_every_steps=25)


# --------------------------------------------------------------------------------------------- review regressions
def test_a_v82_config_with_an_exclusion_file_is_refused_with_a_message(tmp_path, monkeypatch):
    from sentinel.sft import gates
    from sentinel.sft.config import load_config
    from sentinel.sft.dataset import load_dataset
    from tests import sft_fixtures as sf

    sf.write_dataset(tmp_path / "data")
    config = load_config(sf.write_config(tmp_path / "c.yaml", sf.config_document(tmp_path / "data", tmp_path / "run")))
    detection = replace(config, data=replace(config.data, task="detection"))
    monkeypatch.setattr(gates, "_v82_manifests", lambda: {"c" * 64: "baseline"})
    data = replace(load_dataset(config), manifest_sha256="c" * 64, exclusions_sha256="e" * 64)
    with pytest.raises(gates.ApprovalRequired, match="without an exclusion file"):
        gates.authorize_training(detection, data, real_foundation=False, environ={"GARDEN_V82_TRAIN_APPROVED": "1"})


def test_curated_record_hashes_count_as_governed_garden_content(tmp_path):
    from sentinel.sft import gates

    for name, records in (("data/garden/v8/export_manifest.json", {"a": "1" * 64}),
                          ("data/garden/v81/export_manifest.json", {"b": "2" * 64})):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps({"records": records}))
    assert gates.garden_record_hashes(tmp_path) == {"1" * 64, "2" * 64}  # no curated manifest yet: fine
    (tmp_path / curate.MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / curate.MANIFEST).write_text(json.dumps({"records": {"c": "3" * 64}}))
    assert "3" * 64 in gates.garden_record_hashes(tmp_path)


def test_a_duplicate_cluster_is_never_emptied_by_an_excluded_winner(tmp_path):
    layout = fx.default_layout()
    same = lambda f, v: fx.code("gv8-a", v)  # noqa: E731
    layout["train"] += fx.records("gv8-z", "train", "B", code_of=same, file="z.py")
    layout["v8_families"].append(fx.v8_family("gv8-z", "train", "org/zeta", "B"))
    layout["approvals"].append("org/zeta")
    # gv8-a (Tier A, the natural winner) is unresolved by its verifier outcome in the v8.2 ledger
    layout["v8_families"][0] = fx.v8_family("gv8-a", "train", "org/alpha", "A", "unsupported_or_disputed", "poc_passes_on_vulnerable_tree")
    _, rows, selection = _render(_root(tmp_path, layout))
    assert "gv8-z" in _families(rows) and "gv8-a" not in _families(rows)


def test_a_duplicate_cluster_prefers_the_unit_whose_analyses_stay(tmp_path):
    """With equal evidence, the unit with more records still staying wins: a unit whose analyses are empty does not
    push out an identical unit with full analyses (and an input never loses every analysis that way)."""
    layout = fx.default_layout()
    copy = [json.loads(json.dumps(r)) for r in layout["train"] if r["record_id"].startswith("gv8-b:corrected:")]
    for r in copy:
        r["record_id"] = r["record_id"].replace("gv8-b", "gv8-y")
        r["family_id"], r["pair_id"] = "gv8-y", None
    for r in layout["train"]:
        if r["record_id"].startswith("gv8-b:corrected:") and r["task"] == "semantic":
            body = json.loads(r["messages"][-1]["content"])
            body.update(inputs=[])
            r["messages"][-1]["content"] = json.dumps(body)
    layout["train"] += copy
    layout["v8_families"].append(fx.v8_family("gv8-y", "train", "org/beta", "B"))
    _, rows, selection = _render(_root(tmp_path, layout))
    kept = {r["record_id"] for r in rows["train"]}
    assert {"gv8-y:corrected:A_isolated:semantic", "gv8-y:corrected:B_context:semantic"} <= kept
    assert _reasons(selection, "gv8-b:corrected:A_isolated") == ["duplicate_code_across_families"]


def test_an_unregistered_family_is_excluded_without_a_crash(tmp_path):
    layout = fx.default_layout()
    layout["v8_families"].pop(1)  # gv8-b loses its register entry
    _, rows, selection = _render(_root(tmp_path, layout))
    assert "gv8-b" not in _families(rows)
    assert "rights_not_owner_approved" in _reasons(selection, "gv8-b:vulnerable:A_isolated")


def test_collect_never_steps_back_from_committed_evidence(tmp_path, monkeypatch):
    from sentinel.garden.v82 import execution

    monkeypatch.setattr(execution, "SUMMARY", tmp_path / "execution.json")
    monkeypatch.setattr(execution, "_exported", lambda: {"f1": "not_executed", "f2": "not_executed"})
    monkeypatch.setattr(execution, "latest", lambda exported: {f: {"status": s, "origin": "register"} for f, s in exported.items()})
    execution.SUMMARY.write_text(json.dumps({"families": {"f1": {"status": "verified_property_difference",
                                                                 "origin": "verifier outcome"}}}))
    summary = execution.collect()
    families = json.loads(execution.SUMMARY.read_text())["families"]
    assert families["f1"]["status"] == "verified_property_difference" and families["f2"]["status"] == "not_executed"
    assert summary["committed_entries_kept_over_this_host"] == 1


def test_an_unfinished_rerun_is_attempted_again(tmp_path, monkeypatch):
    from sentinel.garden.v8 import common, regress
    from sentinel.garden.v82 import execution

    monkeypatch.setattr(execution, "RERUNS", tmp_path / "reruns")
    monkeypatch.setattr(execution, "SUMMARY", tmp_path / "execution.json")
    family = {"family_id": "f1", "ecosystem": "Go", "fixed_revision": "a" * 40, "vulnerable_revision": "b" * 40,
              "repository_key": "org/x", "language": "go"}
    monkeypatch.setattr(execution, "_families", lambda: {"f1": family})
    monkeypatch.setattr(execution, "_exported", lambda: {"f1": "incomplete"})
    monkeypatch.setattr(regress, "ROOT", tmp_path / "regress")
    outcomes = iter([{"verification": {"status": "incomplete", "reason": "processing_error:network"}},
                     {"verification": {"status": "verified_property_difference", "reason": "poc_fails"}}])
    calls = []
    monkeypatch.setattr(regress, "verify_family", lambda f, log: calls.append(f["family_id"]) or next(outcomes))
    monkeypatch.setattr(regress, "public", lambda o: o)
    monkeypatch.setattr(common, "write_json", lambda path, value: (path.parent.mkdir(parents=True, exist_ok=True),
                                                                   path.write_text(json.dumps(value))))
    execution.run(workers=1, log=lambda *_: None)
    execution.run(workers=1, log=lambda *_: None)  # the incomplete re-run is attempted again
    assert calls == ["f1", "f1"]
    assert json.loads(execution.SUMMARY.read_text())["families"]["f1"]["status"] == "verified_property_difference"
    execution.run(workers=1, log=lambda *_: None)  # definitive now: not run again
    assert calls == ["f1", "f1"]


# ------------------------------------------------------------------- candidate r2 (final quality and evidence pass)
def _render_profile(root, profile):
    blobs = curate.render(inputs.Paths(root=root), profile)
    rows = {split: [json.loads(l) for l in blobs[f"{split}.jsonl"].decode().splitlines()] for split in ("train", "validation")}
    return blobs, rows, json.loads(blobs["selection.json"])


def test_r2_keeps_each_record_tier_and_selects_exactly_the_baselines_records(tmp_path):
    """Family execution evidence is not written into a record: r2 keeps the frozen tier of every kept record, keeps the
    same records as the baseline, and changes nothing else in a row but an orphaned pair_id."""
    verified = {"gv81-c": {"status": "verified_property_difference", "origin": "v8.2 re-run"}}
    root = _root(tmp_path, execution=verified)
    assert curate.main(["build", "--root", str(root)]) == 0
    _, base, _ = _render_profile(root, "baseline")
    _, rows, selection = _render_profile(root, "r2")
    frozen = {json.loads(l)["record_id"]: json.loads(l) for split in ("train", "validation")
              for l in (root / "runs/garden_v81/export" / f"{split}.jsonl").read_text().splitlines()}
    assert {r["record_id"] for s in rows.values() for r in s} == {r["record_id"] for s in base.values() for r in s}
    promoted = [r for r in base["train"] if r["family_id"] == "gv81-c"]
    assert promoted and all(r["tier"] == "A" for r in promoted)  # the baseline promotes (unchanged behaviour)
    for row in (r for s in rows.values() for r in s):
        assert {**row, "pair_id": frozen[row["record_id"]]["pair_id"]} == frozen[row["record_id"]]
    assert all(r["tier"] == "C" for r in rows["train"] if r["family_id"] == "gv81-c")
    assert "tier_promoted_to_A_by_newer_execution_evidence" not in selection["summary"]["metadata_changes"]
    levels = selection["evidence_levels"]
    assert levels["direct_record_level_verification"] == 0
    detection = [r for r in rows["train"] if r["task"] == "detection"]
    assert sum(levels["train"].values()) == len(detection)
    assert levels["train"]["family_fix_execution_verified/finding_or_no_finding"] >= 1
    against = selection["compared_with_baseline"]
    assert against["same_record_ids"] and against["only_in_candidate"] == against["only_in_baseline"] == 0
    assert against["records_whose_line_differs"] == len(promoted)
    assert against["baseline_manifest_sha256"] == hashlib.sha256((root / curate.MANIFEST).read_bytes()).hexdigest()


def test_r2_lifecycle_is_separate_and_leaves_the_baseline_untouched(tmp_path):
    root = _root(tmp_path)
    assert curate.main(["build", "--root", str(root)]) == 0
    baseline = {k: (root / curate.PROFILES["baseline"][k]).read_bytes() for k in ("manifest", "selection")}
    assert curate.main(["verify", "--root", str(root), "--profile", "r2"]) == 1  # nothing committed for r2 yet
    assert curate.main(["build", "--root", str(root), "--profile", "r2"]) == 0
    r2 = curate.PROFILES["r2"]
    assert (root / r2["export_dir"] / "train.jsonl").is_file() and (root / r2["manifest"]).is_file()
    assert curate.main(["verify", "--root", str(root), "--profile", "r2"]) == 0
    assert curate.main(["verify", "--root", str(root)]) == 0
    assert {k: (root / curate.PROFILES["baseline"][k]).read_bytes() for k in ("manifest", "selection")} == baseline
    manifest = json.loads((root / r2["manifest"]).read_text())
    assert (manifest["rules"], manifest["dataset"]) == ("garden-v82-curation-2", "sentinel-garden-v82-curated-r2")
    audit = curate.identities(inputs.Paths(root=root), profile="r2")
    assert audit["manifest_sha256"] == hashlib.sha256((root / r2["manifest"]).read_bytes()).hexdigest()


def test_curation_inputs_must_be_strict_json(tmp_path, capsys):
    root = _root(tmp_path)
    (root / curate.EXECUTION).write_text('{"families": {"gv81-c": {"status": "a"}, "gv81-c": {"status": "b"}}}')
    with pytest.raises(curate.CurationError, match="strict JSON"):
        curate.render(inputs.Paths(root=root))
    assert curate.main(["build", "--root", str(root)]) == 2 and "strict JSON" in capsys.readouterr().err
    root = _root(tmp_path / "2")
    (root / curate.CWE_HIERARCHY).write_text('{"entries": {"CWE-1": {"abstraction": NaN}}}')
    with pytest.raises(curate.CurationError, match="strict JSON"):
        curate.render(inputs.Paths(root=root))


def test_each_curated_profile_is_governed_under_its_own_audit(monkeypatch):
    from sentinel.sft import gates

    monkeypatch.setattr(gates, "_v82_manifests", lambda: {"a" * 64: "baseline", "b" * 64: "r2"})
    seen = []
    monkeypatch.setattr(curate, "identities", lambda **k: seen.append(k["profile"]) or {})
    governed = gates._governed()
    assert governed["a" * 64]["name"] == "Garden v8.2 curated" and governed["b" * 64]["name"] == "Garden v8.2 curated r2"
    for sha in ("a" * 64, "b" * 64):
        assert governed[sha]["approval"] == "GARDEN_V82_TRAIN_APPROVED"
        for variant in governed[sha]["variants"].values():
            assert variant["exclusions_sha256"] is None
            variant["audit"]()
    assert seen == ["baseline", "baseline", "r2", "r2"]


def test_the_committed_r2_candidate_reproduces_and_is_governed():
    """CI check: the committed r2 record names the committed baseline it was compared with, and r2 is governed."""
    from sentinel.sft import gates
    from sentinel.train.config import PROJECT_ROOT

    r2 = curate.PROFILES["r2"]
    sha = hashlib.sha256((PROJECT_ROOT / r2["manifest"]).read_bytes()).hexdigest()
    assert gates._v82_manifests()[sha] == "r2"
    selection = json.loads((PROJECT_ROOT / r2["selection"]).read_text())
    baseline = hashlib.sha256((PROJECT_ROOT / curate.MANIFEST).read_bytes()).hexdigest()
    assert selection["compared_with_baseline"]["baseline_manifest_sha256"] == baseline
    assert selection["compared_with_baseline"]["same_record_ids"] is True
    assert selection["evidence_levels"]["direct_record_level_verification"] == 0
    hashes = gates.garden_record_hashes()
    assert set(json.loads((PROJECT_ROOT / r2["manifest"]).read_text())["records"].values()) <= hashes


def test_r3_readmits_only_tier_c_families_with_a_reviewed_symbol_and_is_not_governed(tmp_path, monkeypatch):
    """Curation r3 = r2 plus the Tier C families whose Go vulndb REVIEWED report names their target: their records keep
    tier C, their evidence says what it is, and r3 itself never trains under the curated export's approval."""
    root = _root(tmp_path)
    assert curate.main(["build", "--root", str(root)]) == 0
    (root / curate.PROFILES["r3"]["symbol_review"]).write_text(json.dumps({"families": {"gv81-c": {"report": "GO-1"}}}))
    _, r2, _ = _render_profile(root, "r2")
    _, r3, selection = _render_profile(root, "r3")
    assert "gv81-c" not in {r["family_id"] for r in r2["train"]}
    readmitted = [r for r in r3["train"] if r["family_id"] == "gv81-c"]
    assert readmitted and all(r["tier"] == "C" for r in readmitted)
    assert selection["family_evidence"]["gv81-c"]["symbol_review"] == "go_vulndb_reviewed_symbol_names_target"
    assert any(k.startswith("family_human_reviewed_symbol_only/") for k in selection["evidence_levels"]["train"])
    manifest = json.loads(curate.render(inputs.Paths(root=root), "r3")["export_manifest.json"])
    assert curate.PROFILES["r3"]["symbol_review"] in manifest["inputs_sha256"]
    assert {r["record_id"] for r in r2["train"]} < {r["record_id"] for r in r3["train"]}
    (root / curate.PROFILES["r3"]["symbol_review"]).write_text('{"families": {"a": 1, "a": 2}}')
    with pytest.raises(curate.CurationError, match="strict JSON"):
        curate.render(inputs.Paths(root=root), "r3")
    from sentinel.sft import gates
    import sentinel.train.config as train_config

    monkeypatch.setattr(train_config, "PROJECT_ROOT", root)
    for profile in ("r3", "r4", "r5"):  # r4 and r5 train only through the dr export, as r3 did
        (root / curate.PROFILES[profile]["manifest"]).parent.mkdir(parents=True, exist_ok=True)
        (root / curate.PROFILES[profile]["manifest"]).write_text("{}")
        assert profile not in gates._v82_manifests().values()
        assert curate.PROFILES[profile]["manifest"] in gates.OPTIONAL_GARDEN_MANIFESTS  # its records count as Garden


def test_a_new_evidence_record_leaves_the_committed_one_untouched_and_never_steps_back(tmp_path, monkeypatch):
    """`--summary` writes newer evidence elsewhere (the committed curated exports bind execution.json), and it keeps
    every definitive entry of execution.json; `--families` restricts a run to the listed families."""
    from sentinel.garden.v8 import common, regress
    from sentinel.garden.v82 import execution

    monkeypatch.setattr(execution, "SUMMARY", tmp_path / "execution.json")
    monkeypatch.setattr(execution, "RERUNS", tmp_path / "reruns")
    base = {"families": {"f1": {"status": "verified_property_difference", "origin": "verifier outcome"}}}
    execution.SUMMARY.write_text(json.dumps(base))
    committed = execution.SUMMARY.read_bytes()
    families = {f: {"family_id": f, "ecosystem": "Go", "fixed_revision": f[-1] * 40, "vulnerable_revision": "b" * 40,
                    "repository_key": "org/x", "language": "go"} for f in ("f1", "f2", "f3")}
    monkeypatch.setattr(execution, "_families", lambda: families)
    monkeypatch.setattr(execution, "_exported", lambda: {"f1": "not_executed", "f2": "incomplete", "f3": "incomplete"})
    monkeypatch.setattr(execution, "latest", lambda exported: {f: {"status": s, "origin": "register"} for f, s in exported.items()})
    monkeypatch.setattr(regress, "ROOT", tmp_path / "regress")
    calls = []
    monkeypatch.setattr(regress, "verify_family", lambda f, log: calls.append(f["family_id"]) or {
        "verification": {"status": "incomplete", "reason": "x"}})
    monkeypatch.setattr(regress, "public", lambda o: o)
    monkeypatch.setattr(common, "write_json", lambda path, value: (path.parent.mkdir(parents=True, exist_ok=True),
                                                                   path.write_text(json.dumps(value))))
    target = tmp_path / "execution_v2.json"
    # a stale earlier version of the new record must not override a definitive entry of execution.json
    target.write_text(json.dumps({"families": {"f1": {"status": "incomplete", "origin": "register"}}}))
    execution.run(workers=1, log=lambda *_: None, everything=True, families={"f2"}, summary=target)
    assert calls == ["f2"]  # only the listed family
    assert execution.SUMMARY.read_bytes() == committed  # the committed record is untouched
    written = json.loads(target.read_text())["families"]
    assert written["f1"]["status"] == "verified_property_difference"  # never steps back from execution.json
