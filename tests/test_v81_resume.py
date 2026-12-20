"""Controlled checkpoint verification, including the real CPU training and destruction/restart path."""
from __future__ import annotations

import json
import multiprocessing
import shutil
import signal
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sentinel.train import trainer
from sentinel.train import v81_resume as resume
from sentinel.train import v81_smoke as smoke
from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config


def test_budget_uses_cumulative_explicit_ceiling(monkeypatch):
    ledger = SimpleNamespace(elapsed=lambda: 6500)
    monkeypatch.delenv(resume.EXTRA_APPROVAL, raising=False)
    assert resume.diagnostic_limit(ledger, .1, 0) == 6860
    with pytest.raises(ValueError, match="insufficient cumulative"):
        resume.diagnostic_limit(ledger, .75, 0)
    with pytest.raises(ValueError, match=resume.EXTRA_APPROVAL):
        resume.diagnostic_limit(ledger, .75, .75)
    monkeypatch.setenv(resume.EXTRA_APPROVAL, "1")
    assert resume.diagnostic_limit(ledger, .75, .75) == 9200
    ledger.elapsed = lambda: 9200
    with pytest.raises(ValueError, match="insufficient cumulative"):
        resume.diagnostic_limit(ledger, .75, .75)
    with pytest.raises(ValueError, match="capped"):
        resume.diagnostic_limit(ledger, .25, 1)


def test_diagnostic_worker_cannot_start_without_budget(tmp_path, monkeypatch):
    monkeypatch.setenv(smoke.APPROVAL, "1")
    monkeypatch.setattr(smoke, "LEDGER", tmp_path)
    with pytest.raises(SystemExit, match="budget reservation"):
        resume.worker("test", "repeat", None, 10.0)
    (tmp_path / "budget.json").write_text(json.dumps({
        "active": {"name": f"{resume.VERSION}:test:reference", "stage": "smoke", "limit_seconds": 10}}))
    with pytest.raises(SystemExit, match="budget reservation"):
        resume.worker("test", "recovery", None, 10.0)


@pytest.fixture
def checkpoint_run(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    from sentinel.eval import cache_validation, preflight
    from sentinel.train.data import TrainingData, encode_all, encoding_sha256
    from tests.test_train_smoke import TINY_TARGETS, loader
    from tests.train_fixtures import CharTokenizer

    torch.set_num_threads(1)
    monkeypatch.setenv(smoke.APPROVAL, "1")
    monkeypatch.setattr(smoke, "ROOT", tmp_path)
    monkeypatch.setattr(preflight, "placement", lambda _: {"offloading": False, "parameters_by_device": {"cuda": 1}})
    monkeypatch.setattr(cache_validation, "selected_kernels", lambda _: dict.fromkeys("abcd", "verified.fixture"))
    base = load_train_config(GARDEN_V81_CONFIGS[smoke.ARMS["ornith"]])
    config = smoke.scratch_config(base, "uninterrupted")
    config = replace(config, quantization=replace(config.quantization, mode="none", compute_dtype="float32"),
                     training=replace(config.training, gradient_accumulation_steps=2, gradient_checkpointing=False),
                     lora=replace(config.lora, expected_target_count=TINY_TARGETS))
    rows = [{"record_id": f"toy-{i}", "task": "detection",
             "messages": [{"role": "user", "content": f"classify fixture {i}"},
                          {"role": "assistant", "content": '{"decision": "no_finding"}'}]} for i in range(4)]
    enc = encoding_sha256(encode_all(CharTokenizer(), rows, config.data.max_seq_len, config.data.end_of_turn)[0])
    data = TrainingData(rows, rows, "fixture", tuple(r["record_id"] for r in rows), 1, readiness_sha256="fixture",
                        encoding_digests={"train": enc, "validation": enc},
                        garden_v8={"arm": smoke.ARMS["ornith"], "smoke": True, "total_steps": 2})
    def run(cfg, **kwargs):
        return trainer.train(cfg, data, model_loader=loader, revision_verifier=lambda c: {"revision": c.revision},
                             log=lambda _: None, **kwargs)
    assert run(config)["status"] == "completed"
    return config, data, run


def test_exact_restore_stops_before_forward_if_resume_changes_rng(checkpoint_run, tmp_path, monkeypatch):
    config, data, run = checkpoint_run
    anchor = config.output_dir / resume.STEP1
    snapshot = resume.checkpoint_state(anchor)
    branch = tmp_path / "faulty"
    shutil.copytree(anchor, branch / resume.STEP1)
    original_load = trainer.load_checkpoint

    def load_then_corrupt(*args):
        import torch
        state = original_load(*args)
        torch.manual_seed(999)
        return state

    monkeypatch.setattr(trainer, "load_checkpoint", load_then_corrupt)
    monkeypatch.setattr(trainer, "objective_loss", lambda *args: pytest.fail("no forward after failed restore"))
    observer = resume.StepObserver(tmp_path / "probe", snapshot, resume.checkpoint_digest(anchor),
                                   trainer.checkpoint_provenance(config, data), resume.planned_step(config, data, snapshot["progress"]),
                                   resume.step_learning_rates(config))
    with pytest.raises(RuntimeError, match="failed at before"):
        run(replace(config, output_dir=branch), resume=True, smoke_observer=observer)
    receipt = resume.read_json(tmp_path / "probe/before.json")
    assert receipt["exact_restore"]["torch_rng"] is False
    assert receipt["exact_restore"]["optimizer"] is True
    assert trainer._checkpoints(branch) == [branch / resume.STEP1]


def test_real_step1_reference_crash_repeat_and_recovery(checkpoint_run, tmp_path):
    config, data, run = checkpoint_run
    before = config.output_dir / resume.STEP1
    anchor = resume.checkpoint_state(before)
    digest = resume.checkpoint_digest(before)
    home = tmp_path / "diagnostic"
    home.mkdir()
    (home / "binding.json").write_text(json.dumps({"hashes": {"source_step1": digest}}))
    for stage in resume.STAGES[:2]:
        shutil.copytree(before, resume.stage_path(home, stage) / resume.STEP1)
    for stage in resume.STAGES:
        target = resume.stage_path(home, stage)
        observer = resume.StepObserver(home / stage, anchor, digest, trainer.checkpoint_provenance(config, data),
                                       resume.planned_step(config, data, anchor["progress"]), resume.step_learning_rates(config),
                                       crash=stage == "repeat")

        def train_branch(branch=target, observe=observer):
            assert run(replace(config, output_dir=branch), resume=True, smoke_observer=observe)["status"] == "completed"

        if stage == "repeat":
            child = multiprocessing.get_context("fork").Process(target=train_branch)
            child.start()
            child.join(30)
            if child.is_alive():
                child.kill()
                child.join()
                pytest.fail("resume diagnostic did not reach the crash boundary")
            assert child.exitcode == -signal.SIGKILL
            assert trainer._checkpoints(target) == [target / resume.STEP1]
        else:
            train_branch()
    report = resume.report(home)
    assert report["outcome"] == "controlled_resume_passed"
    assert resume.checkpoint_digest(before) == digest
    for stage in resume.STAGES:
        observation = report["observations"][stage]
        assert all(observation["before"]["exact_restore"].values())
        assert all(observation["after"]["exact_serialization"].values())
        assert observation["before"]["learning_rate"][0] > 0
        assert observation["after"]["learning_rate"] == [0]
        assert observation["before"]["sample_order_sha256"] == observation["after"]["sample_order_sha256"]


def test_optimizer_steps_exact_even_if_numerical_tolerances_pass(checkpoint_run):
    config, _, _ = checkpoint_run
    a = resume.checkpoint_state(config.output_dir / "checkpoints/step-000002")
    b = resume.checkpoint_state(config.output_dir / "checkpoints/step-000002")
    b["optimizer"]["state"][0]["step"] += 0.00001
    result = resume.compare_after(a, b)
    assert not result["passed"] and not result["exact"]["optimizer_groups_and_steps"]
    assert result["moment_max_abs_diff"]["exp_avg"] == 0


def test_numerical_controls_distinguish_moment_drift_and_exact_scheduler(checkpoint_run):
    config, _, _ = checkpoint_run
    a = resume.checkpoint_state(config.output_dir / "checkpoints/step-000002")
    b = resume.checkpoint_state(config.output_dir / "checkpoints/step-000002")
    first = next(iter(b["optimizer"]["state"].values()))
    first["exp_avg"] += 0.0013119155
    result = resume.compare_after(a, b)
    assert all(result["exact"].values()) and not result["passed"]
    assert result["moment_max_abs_diff"]["exp_avg"] == pytest.approx(0.0013119155, abs=1e-8)
    b["scheduler"]["last_epoch"] -= 1
    assert not resume.compare_after(a, b)["exact"]["scheduler"]


def test_valid_checksums_cannot_hide_a_serialization_mismatch(checkpoint_run, tmp_path, monkeypatch):
    import torch

    config, data, run = checkpoint_run
    anchor_path = config.output_dir / resume.STEP1
    anchor = resume.checkpoint_state(anchor_path)
    branch = tmp_path / "serialized"
    shutil.copytree(anchor_path, branch / resume.STEP1)
    original = trainer.save_checkpoint

    def save_with_wrong_moment(*args, **kwargs):
        path = original(*args, **kwargs)
        state_file = path / "trainer_state.pt"
        state = torch.load(state_file, weights_only=True)
        state["optimizer"]["state"][0]["exp_avg"].add_(0.1)
        torch.save(state, state_file)
        (path / trainer.CHECKSUMS).write_text(json.dumps(trainer._file_digests(path)))
        return path

    monkeypatch.setattr(trainer, "save_checkpoint", save_with_wrong_moment)
    observer = resume.StepObserver(tmp_path / "serialization-probe", anchor, resume.checkpoint_digest(anchor_path),
                                   trainer.checkpoint_provenance(config, data), resume.planned_step(config, data, anchor["progress"]),
                                   resume.step_learning_rates(config))
    with pytest.raises(RuntimeError, match="failed at after"):
        run(replace(config, output_dir=branch), resume=True, smoke_observer=observer)
    probe = tmp_path / "serialization-probe"
    assert resume.read_json(probe / "before.json")["checks"]["exact_restore"]
    assert resume.read_json(probe / "after.json")["exact_serialization"]["optimizer"] is False
    assert trainer._checkpoints(branch) == [branch / resume.STEP1]


def test_numerical_variation_does_not_change_acceptance():
    passes = {"exact": {"rng": True}, "passed": True}
    drift = {"exact": {"rng": True}, "passed": False}
    assert resume.classify(True, drift, passes, passes) == "numerical_control_exceeds_threshold"
    assert resume.classify(True, passes, drift, passes) == "recovery_exceeds_threshold"
    assert resume.classify(False, passes, passes, passes) == "state_or_execution_mismatch"
    assert resume.classify(True, passes, passes, passes) == "controlled_resume_passed"


def test_missing_original_ledger_cannot_reset_the_allowance(tmp_path, monkeypatch):
    from sentinel.train import v81_preflight

    monkeypatch.setenv(smoke.APPROVAL, "1")
    monkeypatch.setattr(smoke, "ROOT", tmp_path)
    monkeypatch.setattr(smoke, "LEDGER", tmp_path / "ledger")
    reference = tmp_path / "reference.json"
    reference.write_text("{}")
    monkeypatch.setattr(v81_preflight, "REFERENCE", reference)
    with pytest.raises(ValueError, match="original combined smoke ledger"):
        resume.supervise("fixture", .75, 0, smoke.HOURLY_USD, None)
    with pytest.raises(ValueError, match="original combined smoke ledger"):
        resume.status()
    assert not smoke.LEDGER.exists()
