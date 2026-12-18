"""SFT training workflow end to end on CPU: a tiny randomly initialised Qwen3.5-architecture model learns the
benign synthetic colour task. Covers training, loss reporting, learning, checkpoints, bit-exact resume after a
crash, reproducibility, refused resumes, budget stop, fail-closed non-finite loss, evaluation and adapter
compatibility with the evaluation backends. Needs torch, transformers and peft (CI job inference-cpu)."""
import hashlib
import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from sentinel.sft import checkpoint as ckpt  # noqa: E402
from sentinel.sft.config import load_config  # noqa: E402
from sentinel.sft.evaluate import evaluate_checkpoint  # noqa: E402
from sentinel.sft.train import TrainingError, train  # noqa: E402
from tests import sft_fixtures as f  # noqa: E402

SHORT = {"num_epochs": 2, "eval_every_steps": 4, "save_every_steps": 4}  # 18 optimizer steps


@pytest.fixture(autouse=True)
def offline_peft(monkeypatch):
    """The tiny model carries a model id; PEFT must not look it up on the Hub when saving."""
    import peft.utils.save_and_load as peft_save
    monkeypatch.setattr(peft_save, "check_file_exists_on_hf_hub", lambda *a, **k: None)


def _config(tmp_path, name="run", **training):
    data = tmp_path / "data"
    if not data.exists():
        f.write_dataset(data)
    doc = f.config_document(data, tmp_path / name, **training)
    return load_config(f.write_config(tmp_path / f"{name}.yaml", doc))


def _adapter_sha(output_dir, step):
    return hashlib.sha256((output_dir / "checkpoints" / f"step-{step:06d}" / "adapter" /
                           "adapter_model.safetensors").read_bytes()).hexdigest()


def _quiet(_line):
    pass


def test_training_learns_the_task_and_records_everything(tmp_path):
    config = _config(tmp_path, learning_rate=5e-3, num_epochs=12, decision_token_weight=10.0,
                     eval_every_steps=36, save_every_steps=36)
    run = train(config, model_loader=f.tiny_loader, log=_quiet)
    assert run["status"] == "completed" and run["schedule"]["total_steps"] == 108
    assert run["lora"]["target_modules"] == f.TINY_TARGETS
    losses = [h["loss"] for h in run["history"]]
    assert len(losses) == 108 and all(isinstance(x, float) for x in losses)
    assert sum(losses[-10:]) / 10 < sum(losses[:10]) / 10 - 0.5  # the reply loss falls
    first, last = run["evaluations"][0], run["evaluations"][-1]
    assert [e["step"] for e in run["evaluations"]] == [36, 72, 108]
    # an untrained-looking start versus a model that separates the classes on unseen validation groups
    assert last["accuracy"]["value"] >= 0.75 and last["roc_auc"] >= 0.8, last
    assert last["accuracy"]["count"][1] == 12 and last["false_positive_rate"]["count"][1] == 4
    assert first["validation_loss"] > last["validation_loss"]
    out = config.output_dir
    stored = json.loads((out / "run.json").read_text())
    assert stored["status"] == "completed" and stored["binding"]["config_sha256"] == config.sha256
    assert stored["budget"]["spent_seconds"] > 0 and (out / "report.md").read_text().startswith("# SFT run")
    assert [p.name for p in ckpt.checkpoints(out)] == ["step-000036", "step-000072", "step-000108"]
    # the final adapter is a verified PEFT adapter the evaluation backends accept
    from sentinel.eval.backends import describe_adapter
    adapter = ckpt.final_adapter(out, stored["binding"])
    described = describe_adapter(adapter, config.model.model_id, config.model.revision)
    assert described["training_run"]["data_binding_sha256"] == stored["binding"]["data_binding_sha256"]
    # evaluating the stored checkpoint reproduces the run's final evaluation
    again = evaluate_checkpoint(config, adapter.parent, model_loader=f.tiny_loader)
    assert again["accuracy"] == last["accuracy"] and again["roc_auc"] == last["roc_auc"]
    # the hand-over to the comparable evaluator (sentinel.eval.q): verified final adapter, same base model only
    from types import SimpleNamespace

    from sentinel.sft.evaluate import adapter_for_evaluation
    path, identity = adapter_for_evaluation(config.path, SimpleNamespace(model_id=config.model.model_id,
                                                                         revision=config.model.revision))
    assert path == adapter and identity["checkpoint_step"] == 108 and identity["sft_config_sha256"] == config.sha256
    with pytest.raises(ValueError, match="another base model"):
        adapter_for_evaluation(config.path, SimpleNamespace(model_id="other/model", revision=config.model.revision))


def test_identical_runs_are_reproducible(tmp_path):
    a = train(_config(tmp_path, "a", **SHORT), model_loader=f.tiny_loader, log=_quiet)
    b = train(_config(tmp_path, "b", **SHORT), model_loader=f.tiny_loader, log=_quiet)
    assert [h["loss"] for h in a["history"]] == [h["loss"] for h in b["history"]]
    assert _adapter_sha(tmp_path / "a", 18) == _adapter_sha(tmp_path / "b", 18)
    assert a["binding"]["data_binding_sha256"] == b["binding"]["data_binding_sha256"]


def test_a_crashed_run_resumes_bit_exactly(tmp_path):
    reference = train(_config(tmp_path, "ref", **SHORT), model_loader=f.tiny_loader, log=_quiet)
    config = _config(tmp_path, "crash", **SHORT)

    def crash(state):
        if state.step == 10:  # after the checkpoint of step 8, before the one of step 12
            raise RuntimeError("simulated host failure")

    with pytest.raises(RuntimeError, match="simulated"):
        train(config, model_loader=f.tiny_loader, log=_quiet, on_step=crash)
    crashed = json.loads((config.output_dir / "run.json").read_text())
    assert crashed["status"] == "failed" and "simulated" in crashed["error"]
    assert [p.name for p in ckpt.checkpoints(config.output_dir)] == ["step-000004", "step-000008"]
    with pytest.raises(TrainingError, match="already holds checkpoints"):
        train(config, model_loader=f.tiny_loader, log=_quiet)  # never silently restarted
    resumed = train(config, resume=True, model_loader=f.tiny_loader, log=_quiet)
    assert resumed["status"] == "completed" and resumed["resumed_from"].endswith("step-000008")
    assert [h["loss"] for h in resumed["history"]] == [h["loss"] for h in reference["history"]]
    assert _adapter_sha(config.output_dir, 18) == _adapter_sha(tmp_path / "ref", 18)
    assert resumed["attempt_history"][-1]["status"] == "failed"
    ledger = json.loads((config.output_dir / "budget" / "budget.json").read_text())
    assert [a["status"] for a in ledger["attempts"]] == ["failed", "completed"]


def test_resume_refuses_other_settings_data_or_damaged_checkpoints(tmp_path):
    config = _config(tmp_path, "run", **{**SHORT, "num_epochs": 1})
    with pytest.raises(RuntimeError):
        train(config, model_loader=f.tiny_loader, log=_quiet,
              on_step=lambda s: (_ for _ in ()).throw(RuntimeError("stop")) if s.step == 9 else None)
    changed = _config(tmp_path, "run", **{**SHORT, "num_epochs": 1, "learning_rate": 1e-3})
    with pytest.raises(ckpt.CheckpointMismatch, match="config_sha256"):
        train(changed, resume=True, model_loader=f.tiny_loader, log=_quiet)
    last = ckpt.checkpoints(config.output_dir)[-1]
    weights = last / "adapter" / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\0")
    with pytest.raises(ckpt.CheckpointMismatch, match="modified") as refused:
        train(config, resume=True, model_loader=f.tiny_loader, log=_quiet)
    # Garden v8.2: the refusal names the damaged checkpoint and the intact one a resume would continue from
    earlier = ckpt.checkpoints(config.output_dir)[-2].name
    assert f"{last.name} is damaged" in str(refused.value) and f"continues from {earlier}" in str(refused.value)
    last.rename(tmp_path / "set-aside")
    resumed = train(config, resume=True, model_loader=f.tiny_loader, log=_quiet)
    assert resumed["status"] == "completed" and resumed["resumed_from"].endswith(earlier)


def test_the_budget_stops_cleanly_and_blocks_further_attempts(tmp_path):
    config = _config(tmp_path, "budget", **SHORT)
    doc = f.config_document(tmp_path / "data", tmp_path / "budget", **SHORT)
    doc["budget"]["max_hours"] = 1e-6  # 3.6 ms: spent after the first optimizer step
    config = load_config(f.write_config(tmp_path / "budget.yaml", doc))
    run = train(config, model_loader=f.tiny_loader, log=_quiet)
    assert run["status"] == "stopped_budget" and run["state"]["step"] == 1
    assert [p.name for p in ckpt.checkpoints(config.output_dir)] == ["step-000001"]
    from sentinel.sft.budget import BudgetError, extend
    before = (config.output_dir / "run.json").read_bytes()
    with pytest.raises(BudgetError, match="spent"):
        train(config, resume=True, model_loader=f.tiny_loader, log=_quiet)
    assert (config.output_dir / "run.json").read_bytes() == before  # a refused attempt changes nothing
    extend(config.output_dir / "budget", "owner: complete the schedule", add_hours=0.5)
    resumed = train(config, resume=True, model_loader=f.tiny_loader, log=_quiet)
    assert resumed["status"] == "completed" and resumed["state"]["step"] == 18


def test_a_non_finite_loss_fails_closed_without_a_checkpoint(tmp_path, monkeypatch):
    from sentinel.train import trainer
    original = trainer.example_losses

    def poisoned(logits, labels, batch, weight=1.0, **kw):
        return [(value * float("nan"), n) for value, n in original(logits, labels, batch, weight, **kw)]

    monkeypatch.setattr(trainer, "example_losses", poisoned)
    config = _config(tmp_path, "nan", **SHORT)
    with pytest.raises(TrainingError, match="non-finite"):
        train(config, model_loader=f.tiny_loader, log=_quiet)
    stored = json.loads((config.output_dir / "run.json").read_text())
    assert stored["status"] == "failed" and "non-finite" in stored["error"]
    assert ckpt.checkpoints(config.output_dir) == []


def test_the_real_foundation_is_never_loaded_without_approval(tmp_path, monkeypatch):
    from sentinel.sft import gates
    monkeypatch.delenv(gates.TRAIN_APPROVAL, raising=False)
    config = _config(tmp_path, "real", **SHORT)
    with pytest.raises(gates.ApprovalRequired):
        train(config, log=_quiet)  # no loader injected: the pinned foundation path
    assert not (config.output_dir / "run.json").exists()
    shutil.rmtree(tmp_path / "data")


def test_the_host_must_reproduce_the_committed_readiness(tmp_path, monkeypatch):
    from sentinel.sft import train as train_module
    from sentinel.sft.dataset import load_dataset
    from tests.train_fixtures import CharTokenizer

    monkeypatch.setattr(train_module, "READINESS_DIR", tmp_path / "readiness")
    (tmp_path / "readiness").mkdir()
    config = _config(tmp_path, "ready", **SHORT)
    record = train_module.readiness(config, load_dataset(config), CharTokenizer(), {"tokenizer.json": "fixture"})
    assert record["schedule"]["total_steps"] == 18 and record["dropped_overlength"] == {"train": 0, "validation": 0}
    path = tmp_path / "readiness" / f"{config.run_name}.json"
    path.write_text(json.dumps({**record, "encoding_sha256": {**record["encoding_sha256"], "train": "0" * 64}}))
    with pytest.raises(TrainingError, match="encoding_sha256"):
        train(config, model_loader=f.tiny_loader, log=_quiet)
    other = _config(tmp_path, "ready2", **SHORT)
    path.write_text(json.dumps(train_module.readiness(other, load_dataset(other), CharTokenizer(), {})))
    run = train(other, model_loader=f.tiny_loader, log=_quiet)
    assert run["status"] == "completed" and run["readiness"]["committed"] == str(path)
    path.unlink()
    with pytest.raises(TrainingError, match="governed dataset trains only"):
        train_module._check_readiness(other, load_dataset(other), {}, governed=True)


def test_the_validation_sweep_scores_every_verified_checkpoint_on_validation_only(tmp_path):
    from sentinel.sft.evaluate import SWEEP_FILE, sweep_validation

    config = _config(tmp_path, **SHORT)
    run = train(config, model_loader=f.tiny_loader, log=_quiet)
    record = sweep_validation(config, model_loader=f.tiny_loader)
    steps = [p.name for p in ckpt.checkpoints(config.output_dir)]
    assert [p["checkpoint"] for p in record["points"]] == steps and record["split"] == "validation"
    assert record["data_binding_sha256"] == run["binding"]["data_binding_sha256"]
    assert record["sft_config_sha256"] == config.sha256 and record["final_step"] == run["state"]["step"]
    # the final point reproduces the run's own final evaluation (same rows, same loss)
    final = record["points"][-1]
    assert final["step"] == run["evaluations"][-1]["step"]
    assert final["cross_pair_auc"] == round(run["evaluations"][-1]["cross_pair_auc"], 5)
    assert final["validation_loss"] == run["evaluations"][-1]["validation_loss"]
    assert set(final) >= {"recall_at_fpr_0.15", "recall_at_fpr_0.10"}
    written = (config.output_dir / SWEEP_FILE).read_bytes()
    assert sweep_validation(config, model_loader=f.tiny_loader) == record  # deterministic
    assert (config.output_dir / SWEEP_FILE).read_bytes() == written and b"/tmp" not in written
    # a checkpoint of another binding fails closed
    (config.output_dir / "checkpoints" / steps[0] / "binding.json").write_text(json.dumps({"data_binding_sha256": "x"}))
    with pytest.raises(ckpt.CheckpointMismatch):
        sweep_validation(config, model_loader=f.tiny_loader)
