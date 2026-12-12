"""Garden v8.1 GPU scratch smoke test, CPU part: its own approval, scratch binding and directory, the crash point,
the adapter comparison and the trainer's refusals (no GPU, no weights)."""
import json
from types import SimpleNamespace

import pytest

from sentinel.train import trainer, v81_smoke
from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config


def test_the_smoke_needs_its_own_approval(monkeypatch):
    monkeypatch.delenv(v81_smoke.APPROVAL, raising=False)
    monkeypatch.setenv("GARDEN_V81_TRAIN_APPROVED", "1")  # the training approval does not unlock the smoke
    with pytest.raises(SystemExit, match=v81_smoke.APPROVAL):
        v81_smoke.supervise("qwen", 1.0, 1.861)
    monkeypatch.setenv(v81_smoke.APPROVAL, "1")
    with pytest.raises(SystemExit, match="capped"):
        v81_smoke.supervise("qwen", 5.0, 1.861)


@pytest.mark.parametrize("foundation", sorted(v81_smoke.ARMS))
def test_scratch_config_is_isolated_and_bound_to_its_own_digest(foundation):
    base = load_train_config(GARDEN_V81_CONFIGS[v81_smoke.ARMS[foundation]])
    config = v81_smoke.scratch_config(base, "uninterrupted")
    assert v81_smoke.is_smoke_dir(config.output_dir) and not v81_smoke.is_smoke_dir(base.output_dir)
    assert config.sha256 != base.sha256 and config.training.max_steps == v81_smoke.STEPS
    assert config.training.save_every_steps == 1 and config.training.num_epochs == 1
    assert config.model_id == base.model_id and config.revision == base.revision and config.lora == base.lora
    assert config.training.learning_rate == base.training.learning_rate and config.training.seed == base.training.seed
    assert v81_smoke.scratch_config(base, "resumed").output_dir != config.output_dir


def test_scratch_data_is_rebound_and_marked(monkeypatch):
    from sentinel.train import data as data_module, garden_v8
    rows = [{"record_id": f"r{i}", "messages": []} for i in range(100)]
    real = SimpleNamespace(train=rows, validation=rows[:20], readiness_sha256="parent", sha256="x", record_ids=(),
                           examples_by_task={}, encoding_digests={}, garden_v8={"arm": "d1_qwen_v81_control_s1234", "total_steps": 842})
    monkeypatch.setattr(garden_v8, "load_arm", lambda cfg, tok: real)
    monkeypatch.setattr(data_module, "encode_all", lambda tok, ex, n, e: ([SimpleNamespace(input_ids=[1], labels=[1])] * len(ex), []))
    monkeypatch.setattr(data_module, "encoding_sha256", lambda encoded: f"enc{len(encoded)}")
    import dataclasses
    monkeypatch.setattr(v81_smoke, "replace", lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw})
                        if not dataclasses.is_dataclass(obj) else dataclasses.replace(obj, **kw))
    cfg = SimpleNamespace(data=SimpleNamespace(max_seq_len=4096, end_of_turn="<eot>"))
    data = v81_smoke.scratch_data(cfg, None)
    assert len(data.train) == v81_smoke.EXAMPLES and len(data.validation) == v81_smoke.VALIDATION
    assert data.garden_v8["smoke"] is True and data.garden_v8["total_steps"] == v81_smoke.STEPS
    assert data.garden_v8["parent_readiness_sha256"] == "parent" and data.readiness_sha256 != "parent"
    assert data.encoding_digests == {"train": "enc32", "validation": "enc8"}


def test_the_crash_logger_kills_exactly_at_the_crash_step():
    killed = []
    log = v81_smoke.crash_logger(2, kill=lambda: killed.append(True))
    log(json.dumps({"step": 1, "loss": 1.0}))
    log(json.dumps({"step": 2, "accuracy": 0.5}))  # an evaluation entry is not the update
    log("plain text")
    assert not killed
    log(json.dumps({"step": 2, "loss": 0.9}))
    assert killed == [True]


def test_adapter_comparison(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    for name, value in (("a", 1.0), ("b", 1.0), ("c", 1.5)):
        (tmp_path / name).mkdir()
        save_file({"base.lora_A.weight": torch.full((2, 2), value)}, str(tmp_path / name / "adapter_model.safetensors"))
    assert v81_smoke.compare_adapters(tmp_path / "a", tmp_path / "b")["exact"] is True
    diff = v81_smoke.compare_adapters(tmp_path / "a", tmp_path / "c")
    assert diff["exact"] is False and diff["max_abs_diff"] == pytest.approx(0.5)


def _data(smoke):
    return SimpleNamespace(garden_v8={"arm": "d1_qwen_v81_control_s1234", **({"smoke": True} if smoke else {})},
                           readiness_sha256="r", encoding_digests={"train": "t"})


def test_the_trainer_refuses_mixed_approvals_and_directories(monkeypatch, tmp_path):
    base = load_train_config(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"])
    scratch = v81_smoke.scratch_config(base, "uninterrupted")
    monkeypatch.setenv("GARDEN_V81_TRAIN_APPROVED", "1")
    monkeypatch.delenv(v81_smoke.APPROVAL, raising=False)
    with pytest.raises(ValueError, match=v81_smoke.APPROVAL):
        trainer.train(scratch, _data(True))
    monkeypatch.setenv(v81_smoke.APPROVAL, "1")
    monkeypatch.delenv("GARDEN_V81_TRAIN_APPROVED")
    with pytest.raises(ValueError, match="GARDEN_V81_TRAIN_APPROVED"):  # the smoke approval never trains a real arm
        trainer.train(base, _data(False))
    monkeypatch.setenv("GARDEN_V81_TRAIN_APPROVED", "1")
    with pytest.raises(ValueError, match="runs/garden_v81/smoke"):
        trainer.train(base, _data(True))  # smoke data in the real arm's directory
    with pytest.raises(ValueError, match="runs/garden_v81/smoke"):
        trainer.train(scratch, _data(False))  # real data in a scratch directory


def test_the_worker_refuses_to_run_outside_its_budget_reservation(monkeypatch):
    monkeypatch.setenv(v81_smoke.APPROVAL, "1")
    with pytest.raises(SystemExit, match="budget reservation"):
        v81_smoke.main(["_worker", "--foundation", "qwen", "--run", "uninterrupted", "--seconds", "60"])


def test_existing_smoke_artifacts_are_never_overwritten(monkeypatch, tmp_path):
    monkeypatch.setenv(v81_smoke.APPROVAL, "1")
    monkeypatch.setattr(v81_smoke, "ROOT", tmp_path)
    (tmp_path / v81_smoke.ARMS["ornith"]).mkdir()
    with pytest.raises(SystemExit, match="move it aside"):
        v81_smoke.supervise("ornith", 1.0, 1.861)


def test_eval_reproduction_verdict_and_gating(monkeypatch):
    assert v81_smoke.repro_verdict("a", [0.001, 0.02])["passed"] is True
    assert v81_smoke.repro_verdict("a", [0.001, 0.2])["passed"] is False
    assert v81_smoke.repro_verdict("a", [])["passed"] is False  # nothing compared is never a pass
    monkeypatch.delenv(v81_smoke.APPROVAL, raising=False)
    with pytest.raises(SystemExit, match=v81_smoke.APPROVAL):
        v81_smoke.eval_repro()
    monkeypatch.setenv(v81_smoke.APPROVAL, "1")
    with pytest.raises(SystemExit, match="budget reservation"):
        v81_smoke.main(["_repro", "--seconds", "10"])
