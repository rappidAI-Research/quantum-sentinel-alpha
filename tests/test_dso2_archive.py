import hashlib
import json
from dataclasses import replace

import pytest

from sentinel.eval import dso2_archive as archive

PRIVATE = "PRIVATE FIXTURE TEXT"


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    reduced, protocol = archive.reduced, archive.protocol
    root = tmp_path / "archive"
    monkeypatch.setattr(protocol, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(reduced, "ROOT", root)
    monkeypatch.setattr(reduced, "READINESS", root / "readiness.json")
    monkeypatch.setattr(reduced, "MANIFEST", root / "exclusions.json")
    configs = {arm: replace(reduced.config_for(arm, 1234), output_dir=tmp_path / "train" / arm)
               for arm in ("e2", "g1")}
    monkeypatch.setattr(reduced, "config_for", lambda arm, seed: configs[arm])
    sha = archive.canonical_sha256
    manifest = {"base_data_sha256": archive.BASE_DATA_SHA256, "manifest_sha256": archive.BASE_MANIFEST_SHA256,
                "validation_export_sha256": "a" * 64, "sample_counts": reduced.COUNTS, "exclusions": [PRIVATE]}
    put(reduced.MANIFEST, manifest)
    cohort = {k: v for k, v in manifest.items() if k != "exclusions"}
    cohort["exclusion_manifest_sha256"] = sha(manifest)
    receipt = {"protocol": protocol.REDUCED_PROTOCOL, "checkpoint_step": 200, "training_cohort": cohort,
               "optimizer_schedule": reduced.SCHEDULE, "arm_data_sha256": {"e2": sha(cohort), "g1": "e" * 64},
               "config_sha256": {f"{arm}-seed1234": cfg.sha256 for arm, cfg in configs.items()},
               "cohorts": {s: {"cases_sha256": sha(s), "source_sha256": "a" * 64} for s in protocol.SPLIT_COUNTS}}
    put(reduced.READINESS, receipt)
    git = {"commit": "b" * 40, "dirty": False}
    for arm, cfg in configs.items():
        data = receipt["arm_data_sha256"][arm]
        binding = {"readiness_sha256": sha(receipt), "data_sha256": data}
        put(cfg.output_dir / "run.json", {"git": git, "seed": 1234, "status": "completed", "state": {"step": 340},
            "schedule": reduced.SCHEDULE, "foundation": {"loaded_revision": cfg.revision},
            "config": {"sha256": cfg.sha256}, "data": {"sha256": data, "cohort": cohort, "readiness_sha256": sha(receipt)}})
        for step in (200, 340):
            folder = cfg.output_dir / f"checkpoints/step-{step:06d}"
            adapter_dir = folder / "adapter"
            provenance = {**binding, "cohort": cohort, "base_revision": cfg.revision, "base_model": cfg.model_id}
            put(folder / "state.json", {"step": step})
            put(folder / "provenance.json", {**provenance, "config_sha256": cfg.sha256})
            put(adapter_dir / "training_run.json", provenance)
            put(adapter_dir / "adapter_config.json", {"base_model_name_or_path": cfg.model_id, "revision": cfg.revision})
            (adapter_dir / "adapter_model.safetensors").write_bytes(f"dummy-{arm}-{step}".encode())
            sums = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in folder.rglob("*") if p.is_file()}
            put(folder / "checksums.json", sums)
            weights = sums["adapter/adapter_model.safetensors"]
            config_hash = sums["adapter/adapter_config.json"]
            for split, (count, _) in protocol.SPLIT_COUNTS.items():
                run = {**binding, "protocol": protocol.evaluation_protocol(True, step), "seed": 1234, "split": split}
                model = {"id": cfg.model_id, "revision": cfg.revision}
                adapter = {"path": str(adapter_dir), "base_revision": cfg.revision}
                cases = {"count": count, "sha256": sha(split)}
                rows = [{"case_id": f"{PRIVATE}-{i}"} for i in range(count)]
                if arm == "e2":
                    adapter.update(verification={"ok": True}, adapter_model_sha256=weights)
                    put(protocol.reduced_reference_path(1234, split, step), {
                        "git": git, "model": {**model, "adapter": adapter}, "backend": {"resolved_revision": cfg.revision},
                        "cases": {"count": count, "sha256": "a" * 64, "kind": "calibration" if split == "validation" else split},
                        "matched": {**run, "checkpoint_step": step, "cases_sha256": sha(split),
                                    "cohort_manifest_sha256": sha(manifest)}, "rows": rows})
                else:
                    if step == 340:
                        run["checkpoint_step"] = step
                    fp = {"g1": {**run, "mode": "greedy"}, "cases": cases,
                          "model": {**model, "adapter_weights_sha256": weights, "adapter_config_sha256": config_hash}}
                    adapter.update(weights_sha256=weights, config_sha256=config_hash)
                    put(protocol.evaluation_output(True, step) / f"seed1234-{split}.json", {
                        "git": git, "model": {**model, "adapter": adapter}, "cases": cases, "predictions": rows,
                        "reportable": True, "runtime": {"resolved_revision": cfg.revision, "adapter_verification": {"ok": True}},
                        "execution": {"fingerprint": fp, "fingerprint_sha256": sha(fp)}})
    return root


def test_inventory_is_private_repeatable_and_preserves_inputs(bundle, tmp_path, capsys):
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert archive.main() == archive.main() == 0
    reports = list((tmp_path / "runs/eval/dso2").glob("*.json"))
    assert len(reports) == 2 and reports[0].read_bytes() == reports[1].read_bytes()
    assert all(p.stat().st_mode & 0o077 == 0 for p in reports)
    assert PRIVATE not in reports[0].read_text() + capsys.readouterr().out
    report = json.loads(reports[0].read_text())
    assert report["consistent"] and len(report["checks"]) == 13
    assert all(p.read_bytes() == content for p, content in before.items())


def test_missing_corrupt_and_linked_files_leave_independent_checks_available(bundle, tmp_path):
    (bundle / "seed1234-validation.json").unlink()
    (bundle / "e2-seed1234-development-scores.json").write_text('{"' + PRIVATE + '":1,"' + PRIVATE + '":2}')
    weights = tmp_path / "train/g1/checkpoints/step-000340/adapter/adapter_model.safetensors"
    weights.write_bytes(b"changed")
    other = bundle / "exploratory-step-000340/e2-seed1234-validation-scores.json"
    reserved = tmp_path / "reserved"
    other.rename(reserved)
    other.symlink_to(reserved)
    assert archive.main() == 2
    report = next((tmp_path / "runs/eval/dso2").glob("*.json")).read_text()
    assert PRIVATE not in report
    checks = json.loads(report)["checks"]
    assert checks["g1/200/validation"]["status"] == "missing"
    assert checks["e2/200/development"]["status"] == "unreadable_or_malformed"
    assert checks["g1/340"]["status"] == "mismatch"
    assert checks["g1/340/development"]["status"] == "blocked"
    assert checks["e2/340/validation"]["check"] == "linked path"
    assert checks["g1/200/development"]["status"] == "consistent"


def test_wrong_step_fingerprint_and_different_case_order_are_detected(bundle):
    primary = bundle / "seed1234-validation.json"
    exploratory = bundle / "exploratory-step-000340/seed1234-validation.json"
    primary.write_bytes(exploratory.read_bytes())
    doc = archive.read(exploratory)
    doc["execution"]["fingerprint"]["g1"]["seed"] = 2
    put(exploratory, doc)
    e2 = bundle / "e2-seed1234-development-scores.json"
    scores = archive.read(e2)
    scores["rows"].reverse()
    put(e2, scores)
    checks = archive.inventory()["checks"]
    assert checks["g1/200/validation"]["status"] == checks["g1/340/validation"]["status"] == "mismatch"
    assert checks["order/development"]["status"] == "mismatch"


def test_mismatched_receipt_and_output_symlink_fail_closed(bundle, tmp_path):
    put(archive.reduced.MANIFEST, {"changed": True})
    report = archive.inventory()
    assert not report["consistent"] and report["checks"]["receipt"]["status"] == "mismatch"
    assert report["checks"]["e2/200"]["status"] == "blocked"
    (tmp_path / "runs").symlink_to(bundle, target_is_directory=True)
    with pytest.raises(archive.Mismatch, match="linked path"):
        archive.main()


def test_duplicate_ids_and_rebound_metadata_cannot_pass(bundle):
    path = bundle / "seed1234-development.json"
    doc = archive.read(path)
    doc["predictions"][1] = doc["predictions"][0]
    put(path, doc)
    path = bundle / "exploratory-step-000340/seed1234-validation.json"
    doc = archive.read(path)
    execution = doc["execution"]
    execution["fingerprint"]["g1"]["readiness_sha256"] = "0" * 64
    execution["fingerprint_sha256"] = archive.canonical_sha256(execution["fingerprint"])
    put(path, doc)
    checks = archive.inventory()["checks"]
    assert checks["g1/200/development"]["check"] == "case identities"
    assert checks["g1/340/validation"]["check"] == "evaluation lineage"


def test_missing_receipt_records_blockers_without_opening_any_runs(bundle, monkeypatch):
    archive.reduced.READINESS.unlink()
    monkeypatch.setattr(archive, "checkpoint", lambda *args: pytest.fail("read a dependent file"))
    report = archive.inventory()
    assert report["consistent"] is False
    assert report["checks"]["receipt"]["status"] == "missing"
    assert report["checks"]["g1/340/development"]["status"] == "blocked"
