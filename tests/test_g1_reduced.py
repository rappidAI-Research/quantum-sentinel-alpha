import hashlib
import json
import math
import subprocess
from collections import Counter
from dataclasses import replace

import pytest

from sentinel.eval import g1_compare as compare, g1_compatibility, g1_reduced as workflow
from sentinel.eval.decision_scores import decision_token_ids
from sentinel.garden import g1_regions, supervision
from sentinel.train import reduced
from sentinel.train.data import GovernanceError, load_training_data
from tests.test_g1_review import pair
from tests.test_g1_pipeline import DecodeTokenizer
from tests.train_fixtures import GardenWorkdir


@pytest.fixture
def verified(monkeypatch):
    garden = GardenWorkdir()
    try:
        old_fixed = next(r for r in garden.train if r["kind"] == "post_fix")
        old_finding = next(r for r in garden.train if r["kind"] == "vulnerable")
        fixed, finding = pair()
        for fixture, source in ((fixed, old_fixed), (finding, old_finding)):
            row = garden.copy_record(source, record_id=fixture["record_id"], pair_id="test-reduced-delete")
            row["input"]["file"] = "adjust.py"
            row["input"]["code"] = fixture["input"]["code"]
            row["provenance"]["content_sha256"] = hashlib.sha256(row["input"]["code"].encode()).hexdigest()
            row["target"].update(fixture["target"])
            garden.train.append(row)
        garden.train.append(garden.copy_record(old_fixed, record_id="orphan", pair_id=None))
        garden.write()

        def loader(path, **kwargs):
            return load_training_data(path, approvals=garden.approvals, **kwargs)

        base = loader(garden.config_path, tasks=("detection", "patch"), retain_records=True)
        monkeypatch.setattr(reduced, "GARDEN", garden.config_path)
        monkeypatch.setattr(reduced, "load_training_data", loader)
        monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", base.sha256)
        monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", base.verified_records.manifest_sha256)
        monkeypatch.setattr(reduced, "UNRESOLVED", {
            "deletion-only or no visible changed lines": 1, "no approved vulnerable sibling": 1,
        })
        expected = {"train": dict(Counter(e["task"] for e in base.train if e["record_id"] not in {"fixed", "sibling", "orphan"})),
                    "validation": base.examples_by_task["validation"]}
        monkeypatch.setattr(reduced, "COUNTS", expected)
        yield garden, base
    finally:
        garden.cleanup()


def test_all_four_configs_equal_originals_except_cohort_and_identity():
    for seed in reduced.SEEDS:
        for arm in ("e2", "g1"):
            new = reduced.config_for(arm, seed).as_dict()
            original = compare.config_for(seed, legacy=arm == "e2").as_dict()
            assert new["data"].pop("cohort") == compare.contract.REDUCED_COHORT
            for key in ("run_name", "output_dir"):
                assert new.pop(key) != original.pop(key)
            assert new == original
    count = sum(reduced.COUNTS["train"].values())
    assert count == 2707 and reduced.SCHEDULE == {"steps_per_epoch": math.ceil(count / 16), "total_steps": 340}


def test_pair_closure_and_task_order_are_matched_without_touching_exports(verified, tmp_path):
    garden, base = verified
    originals = [garden.workdir / "train.jsonl", garden.workdir / "validation.jsonl", garden.committed / "manifest.jsonl"]
    before = [path.read_bytes() for path in originals]
    control, document = reduced.build_cohort(base)
    assert reduced.build_cohort(base) == (control, document)
    by_id = {row["record_id"]: row for row in document["exclusions"]}
    assert set(by_id) == {"fixed", "sibling", "orphan"}
    assert by_id["sibling"]["trigger_record_id"] == "fixed"
    assert by_id["sibling"]["reason"] == "paired_with_excluded_negative"
    assert {row["task"] for row in by_id["sibling"]["removed_samples"]} == {"detection", "patch"}
    assert all(len(entry["input_sha256"]) == len(entry["target_sha256"]) == 64 for entry in by_id.values())
    path = tmp_path / "exclusions.json"
    workflow.write_once(path, document)
    e2, g1 = reduced.load_matched_views(path)
    assert e2 == control and e2.sha256 != g1.sha256 and e2.cohort == g1.cohort
    assert g1.supervision_layer["reviewed_records"] == 0
    assert e2.validation == base.validation and e2.verified_records.validation == g1.verified_records.validation
    assert e2.pairs == g1.pairs and not (set(by_id) & set(e2.record_ids))
    for standard, region in zip(e2.train + e2.validation, g1.train + g1.validation, strict=True):
        assert (standard["record_id"], standard["task"]) == (region["record_id"], region["task"])
        if standard["task"] == "patch":
            assert standard == region
        else:
            answer = json.loads(region["messages"][-1]["content"])
            assert answer.pop("region")
            assert answer == json.loads(standard["messages"][-1]["content"])
    assert [path.read_bytes() for path in originals] == before
    garden.approvals.clear()
    with pytest.raises(GovernanceError, match="governance"):
        reduced.load_matched_views(path)


def test_freeze_fails_on_stale_hash_wrong_reasons_and_tampered_manifest(verified, monkeypatch, tmp_path):
    _, base = verified
    with pytest.raises(GovernanceError, match="complete verified"):
        reduced.build_cohort(replace(base, sha256="0" * 64))
    _, document = reduced.build_cohort(base)
    path = tmp_path / "exclusions.json"
    workflow.write_once(path, document)
    wrong = {**document, "exclusions": document["exclusions"][1:]}
    with pytest.raises(ValueError, match="different frozen artifact"):
        workflow.write_once(path, wrong)
    path.write_text(json.dumps(wrong))
    with pytest.raises(GovernanceError, match="frozen reduced-cohort"):
        reduced.load_matched_views(path)
    monkeypatch.setattr(reduced, "UNRESOLVED", {})
    with pytest.raises(GovernanceError, match="region audit differs"):
        reduced.build_cohort(base)


def test_cpu_preflight_freezes_both_training_views_without_historical_references(verified, monkeypatch, tmp_path):
    garden, base = verified
    monkeypatch.setattr(workflow, "load_frozen_audit_data", lambda: (base, base.verified_records))
    monkeypatch.setattr(reduced, "MANIFEST", tmp_path / "exclusions.json")
    monkeypatch.setattr(reduced, "READINESS", tmp_path / "readiness.json")
    monkeypatch.setattr(reduced, "ROOT", tmp_path)
    monkeypatch.setattr(compare, "WORK", garden.workdir)
    monkeypatch.setattr(compare, "SPLIT_COUNTS", {"validation": (len(base.verified_records.validation), 1)})
    tokenizer = DecodeTokenizer()
    monkeypatch.setattr(g1_compatibility, "load_tokenizer", lambda _: (
        tokenizer, {"revision": reduced.config_for("g1", 1234).revision, "context_tokens": 8192, "stop_ids": [2, 1],
                    "e2_decision_token_ids": decision_token_ids(tokenizer)},
    ))
    monkeypatch.setattr(g1_compatibility, "audit_host", lambda: (
        {"packages": {name: "fixture" for name in g1_compatibility.REQUIRED_PACKAGES},
         "foundation_revision": reduced.config_for("g1", 1234).revision, "cached_file_count": 10}, [],
    ))
    monkeypatch.setattr(compare, "reference_documents", lambda *args: pytest.fail("used historical references"))
    workflow.preflight(None)
    e2, g1 = reduced.load_matched_views(reduced.MANIFEST)
    receipt = compare.check_receipt(reduced.READINESS, e2)
    assert compare.check_receipt(reduced.READINESS, g1) == receipt
    assert receipt["checkpoint_step"] == 200 and receipt["optimizer_schedule"] == reduced.SCHEDULE
    assert receipt["arm_data_sha256"] == {"e2": e2.sha256, "g1": g1.sha256}
    assert receipt["token_audit"] == json.loads((tmp_path / "compatibility.json").read_text())
    bound = compare.bind_readiness(g1, receipt)
    assert bound.region_budget == compare.generation_for(receipt).region_first_budget
    assert bound.readiness_sha256 == compare.canonical_sha256(receipt)
    assert receipt["training_cohort"]["exclusion_manifest_sha256"] == supervision.canonical_sha256(json.loads(reduced.MANIFEST.read_text()))
    with pytest.raises(ValueError, match="training view differs"):
        compare.check_receipt(reduced.READINESS, replace(g1, sha256="0" * 64))
    tampered = json.loads(reduced.READINESS.read_text())
    tampered["token_audit"]["generation_budget"]["region_tokens"] += 32
    reduced.READINESS.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="frozen G1 phase budget"):
        compare.check_receipt(reduced.READINESS, g1)

    failed_readiness = tmp_path / "failed-readiness.json"
    monkeypatch.setattr(reduced, "READINESS", failed_readiness)
    monkeypatch.setattr(g1_compatibility, "audit_host", lambda: ({"packages": {}}, ["fixture host blocker"]))
    with pytest.raises(ValueError, match="passing pinned CPU compatibility audit"):
        workflow.preflight(None)
    failed_report = json.loads((tmp_path / "compatibility.json").read_text())
    assert "fixture host blocker" in failed_report["blockers"] and failed_report["generation_budget"] is not None
    assert not failed_readiness.exists()


def test_reduced_reference_requires_new_seed_split_and_cohort_provenance(verified, monkeypatch, tmp_path):
    garden, base = verified
    control, _ = reduced.build_cohort(base)
    monkeypatch.setattr(compare, "WORK", garden.workdir)
    monkeypatch.setitem(compare.SPLIT_COUNTS, "validation", (len(base.verified_records.validation), 1))
    monkeypatch.setattr(reduced, "ROOT", tmp_path)
    seed = 1234
    cohort = compare.read_cohort(control.verified_records, "validation")
    receipt = {"fixture": True}
    cfg = reduced.config_for("e2", seed)
    adapter = cfg.output_dir / "checkpoints/step-000200/adapter"
    weights = "f" * 64
    monkeypatch.setattr(compare, "_pinned_checkpoint", lambda *a, **k: (adapter, {"weights_sha256": weights}))
    path = compare.reduced_reference_path(seed, cohort.name)
    with pytest.raises(FileNotFoundError):
        compare.reduced_reference(seed, cohort, control, receipt)
    rows = [{"case_id": c["case_id"], "expected": c["expected_decision"], "decision": c["expected_decision"],
             "language": c["language"], "pair_id": c.get("pair_id"), "cwe": c["ground_truth"]["cwe"],
             "logprob": {"finding": -2., "no_finding": -3., "abstain": -4.}} for c in cohort.cases]
    doc = {"scores_version": "1", "backend": {"resolved_revision": cfg.revision, "loaded_dtype": "bfloat16"},
           "model": {"id": cfg.model_id, "revision": cfg.revision, "dtype": "bfloat16", "quantization": "none",
                     "adapter": {"path": str(adapter), "base_revision": cfg.revision, "verification": {"ok": True},
                                 "adapter_model_sha256": weights}},
           "cases": {"kind": "calibration", "sha256": cohort.source_sha256, "count": len(rows)}, "rows": rows}
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="frozen matched E2 score provenance"):
        compare.reduced_reference(seed, cohort, control, receipt)
    doc["matched"] = compare.reduced_reference_provenance(seed, cohort, control, receipt)
    path.write_text(json.dumps(doc))
    assert compare.reduced_reference(seed, cohort, control, receipt)["rows"] == rows
    with pytest.raises(ValueError, match="frozen matched E2 score provenance"):
        compare.reduced_reference(seed, cohort, control, {"fixture": False})


def test_reduced_checkpoint_binds_completed_schedule_and_adapter_metadata(verified, monkeypatch, tmp_path):
    from sentinel.train.trainer import checkpoint_provenance

    _, base = verified
    data, _ = reduced.build_cohort(base)
    data = replace(data, readiness_sha256="b" * 64, region_budget=compare.contract.GenerationBudget(256, 512, 8192))
    cfg = replace(reduced.config_for("e2", 2), output_dir=tmp_path)
    monkeypatch.setattr(compare, "config_for", lambda seed, **kwargs: cfg)
    run = {"status": "completed", "seed": 2, "config": {"sha256": cfg.sha256},
           "data": {"sha256": data.sha256, "cohort": data.cohort, "readiness_sha256": data.readiness_sha256},
           "schedule": reduced.SCHEDULE, "state": {"step": 340}}
    checkpoint = tmp_path / "checkpoints/step-000200"
    adapter = checkpoint / "adapter"
    adapter.mkdir(parents=True)
    (tmp_path / "run.json").write_text(json.dumps(run))
    (checkpoint / "state.json").write_text(json.dumps({"step": 200}))
    (checkpoint / "provenance.json").write_text(json.dumps(checkpoint_provenance(cfg, data)))
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": cfg.model_id, "revision": cfg.revision}))
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    (checkpoint / "checksums.json").write_text(json.dumps({
        f"adapter/{name}": hashlib.sha256((adapter / name).read_bytes()).hexdigest()
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }))
    metadata = {"cohort": data.cohort, "data_sha256": data.sha256, "prompt_version": compare.PROMPT_VERSION,
                "readiness_sha256": data.readiness_sha256}
    (adapter / "training_run.json").write_text(json.dumps(metadata))
    assert compare._pinned_checkpoint(2, data, legacy=True)[0] == adapter
    with pytest.raises(ValueError, match="readiness or completed"):
        compare._pinned_checkpoint(2, replace(data, readiness_sha256="z" * 64), legacy=True)
    (adapter / "training_run.json").write_text(json.dumps({**metadata, "prompt_version": compare.contract.PROMPT_VERSION}))
    with pytest.raises(ValueError, match="adapter metadata"):
        compare._pinned_checkpoint(2, data, legacy=True)
    (tmp_path / "run.json").write_text(json.dumps({**run, "state": {"step": 200}}))
    with pytest.raises(ValueError, match="completed optimizer schedule"):
        compare._pinned_checkpoint(2, data, legacy=True)


def test_reduced_shell_preflight_is_cpu_only_and_training_needs_approval():
    script = reduced.PROJECT_ROOT / "scripts/dso1_gpu.sh"
    cmd = ["bash", str(script), "g1", "reduced"]
    result = subprocess.run([*cmd, "preflight"], env={"DRY_RUN": "1", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=True)
    assert "sentinel.eval.g1_reduced preflight" in result.stderr
    refused = subprocess.run([*cmd, "train", "e2", "1234"], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert refused.returncode == 2 and "separate owner approval" in refused.stderr
