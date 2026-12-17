"""Garden v8.2 integrity build on harmless synthetic inputs (tests/garden_v82_fixtures.py): review statuses by
evidence kind, every audit check failing on its own injected defect, accounting, exclusions, attestations,
determinism and byte-for-byte verification. The real build runs on the private export (docs/GARDEN_V82.md)."""
import json
import subprocess
import sys

import pytest

from sentinel.garden.v82 import __main__ as cli
from sentinel.garden.v82 import inputs, integrity
from tests import garden_v82_fixtures as fx


def _analyse(root):
    return integrity.analyse(inputs.load(inputs.Paths(root=root)))


def _check(result, name):
    return next(c for c in result["audit"]["checks"] if c["check"] == name)


def _status(result, record_id):
    return next(e for e in result["ledger"] if e["record_id"] == record_id)


def test_clean_inputs_pass_every_check_and_statuses_follow_the_evidence(tmp_path):
    result = _analyse(fx.make_root(tmp_path))
    assert result["audit"]["failed"] == []
    # Tier A with a verified property difference: the finding/no_finding detection labels
    assert _status(result, "gv8-a:vulnerable:A_isolated")["review_status"] == "mechanically_verified"
    assert _status(result, "gv8-a:corrected:B_context")["review_status"] == "mechanically_verified"
    # a semantic analysis is generated text even when its decision is execution-verified
    semantic = _status(result, "gv8-a:vulnerable:A_isolated:semantic")
    assert semantic["review_status"] == "automatically_generated" and semantic["label_origin"] == "generated_analysis"
    # Tier B: static mechanism is automated assessment, not verification
    tier_b = _status(result, "gv8-b:vulnerable:A_isolated")
    assert tier_b["review_status"] == "automatically_generated"
    assert tier_b["evidence"]["automated_assessment"] == ["ai_assisted_review:ok:earlier_export", "static_mechanism"]
    assert _status(result, "gv8-b:insufficient:A_isolated")["label_origin"] == "context_withheld_by_construction"
    assert _status(result, "gv81-c:corrected:A_isolated")["evidence"]["execution"] == "not_processed"
    accounting = result["accounting"]
    assert accounting["human_review"]["annotations_independently_reviewed"] == 0
    assert accounting["physical_records"]["total"] == 36 and accounting["derived_records"]["semantic_analyses"] == 18
    assert accounting["underlying_code_cases"]["family_variant_units"] == {"train": 7, "validation": 2}
    assert accounting["independent_units"]["repositories"] == {"train": 3, "validation": 1}
    assert result["comparison"]["garden_v6_e2_training"]["records"] == 2  # the evaluation-role row is not used


def test_ai_assisted_review_never_counts_as_human_review(tmp_path):
    result = _analyse(fx.make_root(tmp_path))
    scope = _check(result, "ai_assisted_review_scope")
    assert scope["evidence_kind"] == "automated_assessment" and scope["count"]["families_sampled"] == 1
    assert all(e["evidence"]["independent_human_review"] is None for e in result["ledger"])
    assert _check(result, "independent_human_review")["note"] == "no independent human review of any annotation exists"


def _attest(root, record_id, verdict="label_confirmed", **overrides):
    return {"version": integrity.ATTESTATION_VERSION, "human": True, "independent_of_implementation": True,
            "reviewer_id": "reviewer-1", "qualification": "application security engineer", "reviewed_at": "2026-12-16",
            "method": "read the record and the fix", **overrides,
            "items": [{"record_id": record_id, "record_sha256": fx.record_sha(root, record_id), "verdict": verdict}]}


@pytest.mark.parametrize("verdict, status", [("label_confirmed", "independently_reviewed"),
                                             ("label_rejected", "disputed"), ("uncertain", "unresolved")])
def test_only_a_bound_independent_human_attestation_sets_a_review_verdict(tmp_path, verdict, status):
    root = fx.make_root(tmp_path)
    layout = fx.default_layout()
    layout["attestations"] = {"r1.json": _attest(root, "gv8-b:vulnerable:A_isolated", verdict)}
    result = _analyse(fx.make_root(root, layout))
    assert _status(result, "gv8-b:vulnerable:A_isolated")["review_status"] == status
    assert _check(result, "independent_human_review")["status"] == "pass"


@pytest.mark.parametrize("change", [{"human": False}, {"independent_of_implementation": False}, {"qualification": ""},
                                    {"version": "other"}])
def test_attestations_that_are_not_independent_human_reviews_are_rejected(tmp_path, change):
    root = fx.make_root(tmp_path)
    layout = fx.default_layout()
    layout["attestations"] = {"r1.json": _attest(root, "gv8-b:vulnerable:A_isolated", **change)}
    result = _analyse(fx.make_root(root, layout))
    assert _check(result, "independent_human_review")["status"] == "fail"
    assert _status(result, "gv8-b:vulnerable:A_isolated")["review_status"] == "automatically_generated"


def test_an_attestation_of_another_record_version_is_rejected(tmp_path):
    root = fx.make_root(tmp_path)
    doc = _attest(root, "gv8-b:vulnerable:A_isolated")
    doc["items"][0]["record_sha256"] = "0" * 64  # reviewed a different line
    layout = fx.default_layout()
    layout["attestations"] = {"r1.json": doc}
    result = _analyse(fx.make_root(root, layout))
    assert _check(result, "independent_human_review")["status"] == "fail"
    assert _status(result, "gv8-b:vulnerable:A_isolated")["evidence"]["independent_human_review"] is None


def test_quarantines_are_reverified_and_only_an_approved_one_quarantines(tmp_path):
    layout = fx.default_layout()
    # gv8-b's vulnerable A_isolated input, copied into gv81-c with the opposite label: identical input, contradiction
    copy = next(r for r in layout["train"] if r["record_id"] == "gv8-b:vulnerable:A_isolated")
    twin = next(r for r in layout["train"] if r["record_id"] == "gv8-b:vulnerable:A_isolated:semantic")
    conflict = json.loads(json.dumps(copy))
    conflict.update(record_id="gv81-c:insufficient:A_isolated", family_id="gv81-c", variant="insufficient",
                    decision="abstain", pair_id=None, tier="C",
                    control_target=json.dumps({"decision": "abstain", "evidence": "synthetic"}))
    conflict["messages"][-1]["content"] = conflict["control_target"]
    semantic = json.loads(json.dumps(twin))
    body = json.loads(semantic["messages"][-1]["content"])
    body.update(decision="abstain", cwe=None)
    semantic.update(record_id="gv81-c:insufficient:A_isolated:semantic", family_id="gv81-c", variant="insufficient", tier="C")
    semantic["messages"][-1]["content"] = json.dumps(body)
    layout["train"] += [conflict, semantic]
    root = fx.make_root(tmp_path, layout)
    unquarantined = _analyse(root)
    assert _check(unquarantined, "identical_input_contradictions")["status"] == "fail"
    assert _status(unquarantined, "gv81-c:insufficient:A_isolated")["review_status"] == "disputed"
    detection = sorted(fx.line_of(root, r) for r in ("gv8-b:vulnerable:A_isolated", "gv81-c:insufficient:A_isolated"))
    semantic_lines = sorted(fx.line_of(root, r + ":semantic") for r in ("gv8-b:vulnerable:A_isolated", "gv81-c:insufficient:A_isolated"))
    layout["quarantines"] = {"quarantine_v1": [detection], "quarantine_v1_multitask": [detection, semantic_lines]}
    result = _analyse(fx.make_root(root, layout))
    assert _check(result, "identical_input_contradictions")["status"] == "pass"
    assert _check(result, "quarantines_reverified")["status"] == "pass"
    assert _status(result, "gv81-c:insufficient:A_isolated")["review_status"] == "quarantined"        # approved
    assert _status(result, "gv81-c:insufficient:A_isolated:semantic")["review_status"] == "disputed"  # only proposed
    proposed = result["exclusions"]["proposed_by_v82"]["lines"]["train"]
    assert set(semantic_lines) <= set(proposed) and not set(detection) & set(proposed)  # approved lines not repeated


def test_a_quarantine_line_that_is_no_contradiction_fails_reverification(tmp_path):
    root = fx.make_root(tmp_path)
    layout = fx.default_layout()
    layout["quarantines"]["quarantine_v1"] = [[fx.line_of(root, "gv8-a:vulnerable:A_isolated"),
                                               fx.line_of(root, "gv8-b:vulnerable:A_isolated")]]
    assert _check(_analyse(fx.make_root(root, layout)), "quarantines_reverified")["status"] == "fail"


def test_identical_code_with_another_label_in_another_family_is_unresolved(tmp_path):
    """Different file names hide the conflict from the exact-input check; the code identity check finds it."""
    layout = fx.default_layout()
    layout["train"] = [r for r in layout["train"] if r["family_id"] != "gv81-c"]
    layout["train"] += fx.records("gv81-c", "train", "C", code_of=lambda f, v: fx.code("gv8-b", "vulnerable" if v == "corrected" else "corrected"))
    result = _analyse(fx.make_root(tmp_path, layout))
    conflicts = _check(result, "code_identity_label_conflicts")
    assert conflicts["count"] == {"code_texts": 2, "units": 4} and _check(result, "identical_input_contradictions")["status"] == "pass"
    record = _status(result, "gv81-c:corrected:B_context")
    assert record["review_status"] == "unresolved" and "code_identical_across_families_label_conflict" in record["issues"]
    assert _status(result, "gv8-b:vulnerable:A_isolated:semantic")["review_status"] == "unresolved"
    assert result["accounting"]["independent_units"]["family_clusters"]["train"] == 2  # gv8-b and gv81-c join
    proposed = result["exclusions"]["proposed_by_v82"]
    assert proposed["records"] == 16 and proposed["by_review_status"] == {"unresolved": 16}


def test_an_execution_outcome_that_does_not_support_the_label_is_unresolved(tmp_path):
    layout = fx.default_layout()
    layout["v8_families"][1] = fx.v8_family("gv8-b", "train", "org/beta", "B", "unsupported_or_disputed",
                                            "reference_fix_fails_poc")
    result = _analyse(fx.make_root(tmp_path, layout))
    record = _status(result, "gv8-b:corrected:A_isolated")
    assert record["review_status"] == "unresolved"
    assert "execution_does_not_support_label:reference_fix_fails_poc" in record["issues"]


def test_v81_tier_a_evidence_counts_without_rewriting_the_export_tier(tmp_path):
    layout = fx.default_layout()
    layout["tier_a"] = [{"family_id": "gv81-c", "status": "verified_property_difference",
                         "reason": "poc_fails_on_vulnerable_and_passes_after_original_fix"}]
    result = _analyse(fx.make_root(tmp_path, layout))
    record = _status(result, "gv81-c:vulnerable:B_context")
    assert record["review_status"] == "mechanically_verified"
    assert "execution_evidence_newer_than_export_tier" in record["issues"]
    assert _check(result, "execution_evidence")["count"]["verified_but_export_tier_not_A"] == 1


@pytest.mark.parametrize("mutate, check", [
    (lambda layout: layout["train"][0].update(decision="no_finding"), "record_contract"),
    (lambda layout: layout["train"][0].update(extra=1), "record_contract"),
    (lambda layout: layout["train"].pop(0), "semantic_twins"),  # a semantic record without its detection twin
    (lambda layout: layout["v8_families"].pop(1), "family_registration"),
    (lambda layout: layout["v8_families"][0].update(tier="B"), "register_consistency"),
    (lambda layout: layout["approvals"].remove("org/beta"), "rights"),
    (lambda layout: layout["v8_families"][2].update(repository_key="org/beta"), "split_separation"),
    (lambda layout: layout.update(eval_families=[]), "validation_is_frozen_evaluation_families"),
    (lambda layout: layout["v8_families"][2].update(cves=["CVE-gv8-a"]), "shared_advisory_aliases"),
])
def test_each_check_fails_on_its_own_defect(tmp_path, mutate, check):
    layout = fx.default_layout()
    mutate(layout)
    result = _analyse(fx.make_root(tmp_path, layout))
    assert check in result["audit"]["failed"]


@pytest.mark.parametrize("commit, pinned, status", [("abc1234", True, "warn"), ("abc1234", False, "fail")])
def test_an_abbreviated_fix_commit_is_never_reported_as_passing(tmp_path, commit, pinned, status):
    layout = fx.default_layout()
    layout["v8_families"][0]["fix_commits"] = [commit]
    if pinned:
        layout["v8_families"][0]["rebuild"] = {"line_map": {"targets": [{"file_sha256": "0" * 64}]}}
    result = _analyse(fx.make_root(tmp_path, layout))
    assert _check(result, "source_revisions")["status"] == status
    assert ("source_revisions" in result["audit"]["warnings"]) == (status == "warn")
    assert _status(result, "gv8-a:vulnerable:A_isolated")["issues"] == ["abbreviated_fix_commit"]


def test_a_duplicate_key_makes_a_record_malformed_and_unresolved(tmp_path):
    root = fx.make_root(tmp_path)
    lines = (root / "runs/garden_v81/export/train.jsonl").read_text().splitlines()
    lines[0] = lines[0][:-1] + ', "decision": "no_finding"}'  # json.loads would silently take the last value
    result = _analyse(fx.make_root(root, raw_lines={"train": lines}))
    assert "record_contract" in result["audit"]["failed"]
    first = next(e for e in result["ledger"] if e["line"] == 1 and e["split"] == "train")
    assert first["review_status"] == "unresolved" and first["issues"][0].startswith("malformed:invalid JSON: duplicate key")


def test_a_tampered_export_fails_the_manifest_checks(tmp_path):
    root = fx.make_root(tmp_path)
    path = root / "runs/garden_v81/export/train.jsonl"
    path.write_text(path.read_text().replace("synthetic", "Synthetic", 1))
    result = _analyse(root)
    assert {"manifest_file_hashes", "manifest_record_hashes"} <= set(result["audit"]["failed"])


def test_build_is_deterministic_verifiable_and_free_of_personal_names(tmp_path):
    root = fx.make_root(tmp_path)
    assert cli.main(["build", "--root", str(root)]) == 0
    out = root / cli.OUTPUT_DIR
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert set(first) == {*cli.FILES, "manifest.json"}
    assert all(fx.OWNER_NAME.encode() not in data for data in first.values())
    # another process with another hash seed reproduces every byte
    run = subprocess.run([sys.executable, "-m", "sentinel.garden.v82", "verify", "--root", str(root)],
                         capture_output=True, text=True, env={"PYTHONHASHSEED": "123", "PATH": ""}, cwd=str(cli.inputs.PROJECT_ROOT))
    assert run.returncode == 0, run.stderr
    manifest = json.loads(first["manifest.json"])
    assert set(manifest["outputs_sha256"]) == set(cli.FILES) and "data/garden/approvals.yaml" in manifest["inputs_sha256"]
    (out / "audit.json").write_text("{}\n")
    assert cli.main(["verify", "--root", str(root)]) == 1


def test_a_missing_private_export_is_named(tmp_path, capsys):
    root = fx.make_root(tmp_path)
    (root / "runs/garden_v81/export/train.jsonl").unlink()
    assert cli.main(["build", "--root", str(root)]) == 2
    assert "v81-build" in capsys.readouterr().err


def test_similar_pairs_finds_near_duplicates_deterministically():
    base = "def paint(name):\n    colour = palette[name]\n    return colour.upper() if colour else 'none'"
    units = {"a": integrity.shingles(base), "b": integrity.shingles(base.replace("upper", "lower")),
             "c": integrity.shingles("def other():\n    return 42")}
    pairs = integrity.similar_pairs(units, 0.5)
    assert [(a, b) for a, b, _ in pairs] == [("a", "b")] and pairs == integrity.similar_pairs(units, 0.5)
    assert integrity.code_section("Language: Python\nCode:\n 1 | x = 1\n 2 | y = 2  ") == "x = 1\ny = 2"


def test_the_v81_manifest_refuses_a_record_id_in_both_splits():
    """validate_records checks one split; the manifest is keyed by record id across both and kept only one."""
    from sentinel.garden.v81 import build

    row = {"record_id": "gv8-x:vulnerable:A_isolated", "split": "train"}
    parts = {"wave": 2, "export": {"manifest_sha256": "0" * 64}, "seal_sha256": "0" * 64,
             "train": [row], "validation": [{**row, "split": "validation"}]}
    with pytest.raises(ValueError, match="record id in both splits"):
        build.beta_manifest(parts)
    manifest, _ = build.beta_manifest({**parts, "validation": [{**row, "record_id": "gv8-y:vulnerable:A_isolated"}]})
    assert len(manifest["records"]) == 2


def test_strict_json_refuses_duplicate_keys_and_non_finite_numbers():
    from sentinel import strict_json

    assert strict_json.loads('{"a": 1, "b": [1.5]}') == {"a": 1, "b": [1.5]}
    for text in ('{"a": 1, "a": 2}', '{"a": NaN}', '{"a": -Infinity}', '{"a": {"b": 1, "b": 1}}', "{", '{"a": 1e400}',
                 '[-1e999]'):
        with pytest.raises(strict_json.StrictJSONError):
            strict_json.loads(text)


def test_a_quarantine_bound_to_another_train_file_marks_nothing(tmp_path):
    """Final pass: line numbers of a quarantine mean nothing on another file; applied there they would mark
    unrelated records (seen when auditing the curated export with the v8.1 quarantines)."""
    root = fx.make_root(tmp_path)
    layout = fx.default_layout()
    layout["quarantines"]["quarantine_v1"] = [[fx.line_of(root, "gv8-a:vulnerable:A_isolated"),
                                               fx.line_of(root, "gv8-b:vulnerable:A_isolated")]]
    root = fx.make_root(root, layout)
    path = root / "data/garden/v81/quarantine_v1.json"
    doc = json.loads(path.read_text())
    path.write_text(json.dumps({**doc, "train_sha256": "0" * 64}))  # bound to another train file
    result = _analyse(root)
    assert _check(result, "quarantines_reverified")["status"] == "fail"
    assert all(e["review_status"] != "quarantined" for e in result["ledger"])
    assert _status(result, "gv8-a:vulnerable:A_isolated")["review_status"] == "mechanically_verified"
