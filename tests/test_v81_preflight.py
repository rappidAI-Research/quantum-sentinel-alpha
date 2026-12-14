"""Garden v8.1 preflight: every check fails closed under injected faults, and the CLI exit code blocks training on
any critical failure. CPU only (subprocesses and disk usage are faked where a real fault cannot be produced)."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from sentinel.garden.v81 import cohorts
from sentinel.train import garden_v8
from sentinel.train import v81_preflight as pf


def test_git_check_fails_on_modified_tracked_files(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.txt").write_text("x")
    subprocess.run(["git", "-C", str(tmp_path), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "a"], check=True)
    assert pf.check_git(tmp_path)["status"] == "ok"
    (tmp_path / "a.txt").write_text("y")
    r = pf.check_git(tmp_path)
    assert r["status"] == "fail" and r["critical"]
    assert pf.check_git(tmp_path / "nope")["status"] == "fail"


def test_seal_check_fails_closed(tmp_path, monkeypatch):
    assert pf.check_seal()["status"] == "ok"
    monkeypatch.setattr(cohorts, "SEAL", tmp_path / "missing.json")
    assert pf.check_seal()["status"] == "fail"


def test_disk_check_uses_the_mode_threshold(monkeypatch):
    monkeypatch.setattr(pf.shutil, "disk_usage", lambda _: SimpleNamespace(free=10e9))
    assert pf.check_disk("cpu")["status"] == "ok"
    assert pf.check_disk("train")["status"] == "fail"


def test_resume_check_refuses_a_foreign_run_directory(tmp_path, monkeypatch):
    from dataclasses import replace
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    arm = "d1_qwen_v81_control_s1234"
    cfg = replace(load_train_config(GARDEN_V81_CONFIGS[arm]), output_dir=tmp_path / "run")
    monkeypatch.setattr(pf, "check_resume", pf.check_resume)  # real function, patched config loader below
    import sentinel.train.config as config_module
    monkeypatch.setattr(config_module, "load_train_config", lambda _: cfg)
    assert pf.check_resume(arm)["detail"]["state"] == "fresh"
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "stray.bin").write_text("x")
    assert pf.check_resume(arm)["status"] == "fail"
    (tmp_path / "run" / "run.json").write_text(json.dumps({"status": "running", "config": {"sha256": "other"}}))
    assert pf.check_resume(arm)["status"] == "fail"
    (tmp_path / "run" / "run.json").write_text(json.dumps({"status": "running", "config": {"sha256": cfg.sha256},
                                                           "state": {"step": 300}}))
    assert pf.check_resume(arm)["status"] == "fail"  # run.json alone cannot establish recoverability
    (tmp_path / "run" / "run.json").write_text(json.dumps({"status": "completed", "config": {"sha256": cfg.sha256}}))
    assert pf.check_resume(arm)["status"] == "warn"


def test_budget_check_refuses_an_active_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(garden_v8, "LEDGERS", tmp_path)
    assert pf.check_budget("arm")["status"] == "ok"
    (tmp_path / "arm").mkdir()
    (tmp_path / "arm" / "budget.json").write_text(json.dumps({"active": {"name": "x"}}))
    assert pf.check_budget("arm")["status"] == "fail"


def test_package_drift_from_a_frozen_reference_is_critical(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "REFERENCE", tmp_path / "ref.json")
    assert pf.check_packages()["status"] == "warn"
    versions = pf.check_packages()["detail"]["versions"]
    (tmp_path / "ref.json").write_text(json.dumps({"packages": versions}))
    assert pf.check_packages()["status"] == "ok"
    (tmp_path / "ref.json").write_text(json.dumps({"packages": {**versions, "torch": "0.0.1"}}))
    r = pf.check_packages()
    assert r["status"] == "fail" and "torch" in r["detail"]["drift_from_reference"]


def test_gpu_check_without_a_gpu_fails(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(pf.subprocess, "run", boom)
    assert pf.check_gpu()["status"] == "fail"
    monkeypatch.setattr(pf.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="NVIDIA L40S, 46068, 570.1\n"))
    r = pf.check_gpu()
    assert r["status"] == "ok" and r["detail"]["matches_recorded_host"]
    monkeypatch.setattr(pf.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="T4, 15360, 570.1\n"))
    assert pf.check_gpu()["status"] == "fail"


def test_a_crashing_check_counts_as_a_critical_failure_and_blocks_the_exit_code(monkeypatch, capsys):
    for name in ("check_git", "check_seal", "check_ram", "check_packages", "check_cohorts"):
        monkeypatch.setattr(pf, name, lambda *a: pf._result("ok", {}))
    monkeypatch.setattr(pf, "check_disk", lambda *a: pf._result("ok", {}))
    for name in ("check_config", "check_export", "check_foundation", "check_plan", "check_study_plan", "check_resume",
                 "check_budget"):
        monkeypatch.setattr(pf, name, lambda arm: pf._result("ok", {}))
    assert pf.main(["--arm", "d1_qwen_v81_control_s1234"]) == 0
    monkeypatch.setattr(pf, "check_plan", lambda arm: (_ for _ in ()).throw(RuntimeError("boom")))
    assert pf.main(["--arm", "d1_qwen_v81_control_s1234"]) == 1
    assert "CRITICAL d1_qwen_v81_control_s1234:plan" in capsys.readouterr().out


def test_plan_check_compares_against_the_committed_plan(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sentinel.train import garden_v8
    arm = "d1_qwen_v81_control_s1234"
    binding = {"total_steps": 842, "train_examples": 10, "validation_examples": 2, "seal_sha256": "s",
               "export_manifest_sha256": "e", "dropped_overlength": {"train": []}}
    data = SimpleNamespace(garden_v8=binding, readiness_sha256="r1", encoding_digests={"train": "t", "validation": "v"})
    monkeypatch.setattr(garden_v8, "load_arm", lambda cfg, tok: data)
    monkeypatch.setattr(garden_v8, "_tokenizer", lambda cfg, d: None)
    monkeypatch.setattr(pf, "PLANS", tmp_path)
    assert pf.check_plan(arm)["status"] == "fail"  # no reviewed plan: fail closed
    (tmp_path / f"{arm}.json").write_text(json.dumps({"readiness_sha256": "r1", "encoding_digests": data.encoding_digests}))
    assert pf.check_plan(arm)["status"] == "ok"
    (tmp_path / f"{arm}.json").write_text(json.dumps({"readiness_sha256": "r1", "encoding_digests": {"train": "other"}}))
    result = pf.check_plan(arm)
    assert result["status"] == "fail" and "encoding_digests" in result["detail"]["reason"]


def test_committed_plans_cover_every_v81_arm_at_matched_compute():
    from sentinel.train.config import GARDEN_V81_CONFIGS
    for arm in GARDEN_V81_CONFIGS:
        plan = json.loads((pf.PLANS / f"{arm}.json").read_text())
        assert plan["optimizer_steps"] == 842 and plan["train_examples"] == 6736 and plan["binding"]["arm"] == arm
        assert sum(len(v) for v in plan["binding"]["dropped_overlength"].values()) == 0


def test_d1_training_requires_the_frozen_plan(tmp_path, monkeypatch):
    from sentinel.garden.v81 import cohort_build, cohorts as seal
    monkeypatch.setattr(seal, "STUDY_PLAN", tmp_path / "study_plan.json")
    result = pf.check_study_plan("d1_qwen_v81_control_s1234")
    assert result["status"] == "fail" and "freeze the study plan" in result["detail"]
    assert pf.check_study_plan("d2_ornith_v81_control_s1234")["status"] == "ok"  # exploratory arm, not in the plan
    monkeypatch.setenv("GARDEN_V81_TRAIN_APPROVED", "1")
    with pytest.raises(SystemExit, match="freeze the study plan"):
        garden_v8.main(["train", "--config", "configs/train/qlora_qwen35_9b_garden_v81_d1_control_s1234.yaml"])
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config
    cfg = load_train_config(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"])
    import hashlib
    monkeypatch.setattr(cohort_build, "BUILD", tmp_path / "build.json")
    (tmp_path / "build.json").write_text("{}")
    plan = {"arms": [{"name": "d1_qwen_v81_control_s1234", "config_sha256": cfg.sha256,
                      "export_manifest_sha256": hashlib.sha256((pf.PROJECT_ROOT / "data/garden/v81/export_manifest.json").read_bytes()).hexdigest()}],
            "cohort_build_sha256": hashlib.sha256(b"{}").hexdigest()}
    (tmp_path / "study_plan.json").write_text(json.dumps(plan))
    # A hand-written one-arm plan must not unlock an unqualified cohort.
    assert pf.check_study_plan("d1_qwen_v81_control_s1234")["status"] == "fail"
    (tmp_path / "build.json").write_text('{"changed": 1}')
    assert "cohort build" in pf.check_study_plan("d1_qwen_v81_control_s1234")["detail"]


def test_failed_git_status_is_not_a_clean_checkout(monkeypatch):
    def run(cmd, **kwargs):
        return SimpleNamespace(returncode=int("status" in cmd), stdout="")
    monkeypatch.setattr(pf.subprocess, "run", run)
    assert pf.check_git()["status"] == "fail"


def test_budget_uses_attempts_not_untrusted_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(garden_v8, "LEDGERS", tmp_path)
    path = tmp_path / "example/budget.json"
    path.parent.mkdir()
    ceiling = garden_v8.CEILING_HOURS * 3600
    row = dict(name=f"{garden_v8.VERSION}:example", stage="training", seconds=1800,
               limit_seconds=ceiling, outcome="exit 0")
    doc = dict(version=1, active=None, hourly_usd=2, attempts=[row], spent_seconds=0)
    path.write_text(json.dumps(doc))
    detail = pf.check_budget("example")["detail"]
    assert (detail["spent_seconds"], detail["spent_usd"]) == (1800, 1)
    for attempts in ([row, row], [dict(row, name="other")], [dict(row, seconds=True)],
                     [dict(row, seconds=-8)], [dict(row, seconds=ceiling)],
                     [dict(row, seconds=float("nan"))], [dict(row, limit_seconds=1)]):
        text = json.dumps(dict(doc, attempts=attempts))
        path.write_text(text)
        result = pf.check_budget("example")
        assert result["status"] == "fail" and result["critical"]
        assert path.read_text() == text


def test_preflight_validates_checkpoint_without_deserializing(tmp_path, monkeypatch):
    from dataclasses import replace
    from sentinel.train import config, trainer

    arm = "d2_ornith_v81_control_s1234"
    cfg = replace(config.load_train_config(config.GARDEN_V81_CONFIGS[arm]), output_dir=tmp_path)
    monkeypatch.setattr(config, "load_train_config", lambda _: cfg)
    plan = json.loads((pf.PLANS / f"{arm}.json").read_bytes())
    data = {"sha256": "a" * 64, "record_ids_sha256": "b" * 64}
    (tmp_path / "run.json").write_text(json.dumps(dict(status="interrupted", config={"sha256": cfg.sha256},
                                                       state={"step": 73}, data=data)))
    cp = tmp_path / "checkpoints/step-000050"
    (cp / "adapter").mkdir(parents=True)
    (cp / "state.json").write_text('{"step":50}')
    provenance = dict(config_sha256=cfg.sha256, base_model=cfg.model_id, base_revision=cfg.revision,
                      data_sha256=data["sha256"], record_ids_sha256=data["record_ids_sha256"],
                      garden_v8=plan["binding"], readiness_sha256=plan["readiness_sha256"],
                      encoding_digests=plan["encoding_digests"])
    (cp / "provenance.json").write_text(json.dumps(provenance))
    for file in ("trainer_state.pt", "adapter/adapter_config.json", "adapter/training_run.json",
                 "adapter/adapter_model.safetensors"):
        (cp / file).write_bytes(b"synthetic")
    (cp / trainer.CHECKSUMS).write_text(json.dumps(trainer._file_digests(cp)))
    assert pf.check_resume(arm)["detail"] == {"state": "checkpoint files verified", "step": 50}
    checksums = cp / trainer.CHECKSUMS
    original = checksums.read_text()
    checksums.write_text('{"trainer_state.pt":"ambiguous",' + original[1:])
    assert pf.check_resume(arm)["status"] == "fail"
    checksums.write_text(original)
    (cp / "trainer_state.pt").write_bytes(b"changed")
    assert pf.check_resume(arm)["status"] == "fail"
    (cp / "provenance.json").write_text(json.dumps(dict(provenance, base_revision="other")))
    (cp / trainer.CHECKSUMS).write_text(json.dumps(trainer._file_digests(cp)))
    assert pf.check_resume(arm)["status"] == "fail"


def test_all_committed_plan_receipts_match_config_and_manifest():
    import hashlib
    from sentinel.eval.checkpoint import canonical_sha256
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    for arm, path in GARDEN_V81_CONFIGS.items():
        plan = json.loads((pf.PLANS / f"{arm}.json").read_bytes())
        cfg = load_train_config(path)
        binding = plan["binding"]
        assert binding["arm"] == arm and binding["config_sha256"] == cfg.sha256
        manifest = pf.PROJECT_ROOT / "data/garden" / binding["export"] / "export_manifest.json"
        assert hashlib.sha256(manifest.read_bytes()).hexdigest() == binding["export_manifest_sha256"]
        identity = garden_v8.check_v81_config(cfg)
        assert plan["readiness_sha256"] == canonical_sha256({
            "identity": identity, "binding": binding, "encoding_digests": plan["encoding_digests"]})


def test_budget_refuses_ambiguous_or_linked_ledgers(tmp_path, monkeypatch):
    monkeypatch.setattr(garden_v8, "LEDGERS", tmp_path)
    path = tmp_path / "example/budget.json"
    path.parent.mkdir()
    raw = '{"version":1,"hourly_usd":2,"attempts":[],"active":{"seconds":1},"active":null}'
    path.write_text(raw)
    assert pf.check_budget("example")["status"] == "fail"
    assert path.read_text() == raw
    path.unlink()
    target = tmp_path / "external"
    path.symlink_to(target)
    assert pf.check_budget("example")["status"] == "fail"
    target.write_text('{"version":1,"hourly_usd":2,"attempts":[],"active":null}')
    assert pf.check_budget("example")["status"] == "fail"


def test_resume_refuses_linked_run_metadata(tmp_path, monkeypatch):
    from dataclasses import replace
    from sentinel.train import config

    arm = "d2_ornith_v81_control_s1234"
    out = tmp_path / "out"
    out.mkdir()
    cfg = replace(config.load_train_config(config.GARDEN_V81_CONFIGS[arm]), output_dir=out)
    monkeypatch.setattr(config, "load_train_config", lambda _: cfg)
    target = tmp_path / "external"
    target.write_text(json.dumps({"config": {"sha256": cfg.sha256}, "status": "completed"}))
    (out / "run.json").symlink_to(target)
    assert pf.check_resume(arm)["status"] == "fail"
