import json
from dataclasses import replace

import pytest

from sentinel.train import curated as c
from sentinel.train.data import TrainingData


def test_separate_overlay_inherits_e2_without_detection_or_warm_start():
    cfg, spec, count = c.configuration()
    old = c.load_train_config(c.E2_CONFIG)
    assert cfg.path != old.path and cfg.sha256 != old.sha256 and cfg.output_dir != old.output_dir
    assert cfg.data.tasks == ("patch",) and old.data.tasks == ("detection", "patch")
    assert cfg.init_adapter is cfg.objective is None and old.objective.decision_token_weight == 10
    assert cfg.quantization == old.quantization and cfg.lora == old.lora
    assert cfg.revision == old.revision and count == 40108032
    assert cfg.training == replace(old.training, keep_last_checkpoints=3)
    assert spec["rows"] == 1237 and cfg.data.max_seq_len == 4096


def test_reject_unbound_inputs(tmp_path):
    cfg, spec, _ = c.configuration()
    file = tmp_path / "quality_repairs/internal/train.patch.chat.jsonl"
    file.parent.mkdir(parents=True)
    file.write_text("{}\n")
    with pytest.raises(ValueError, match="unverified"):
        c.examples(tmp_path, spec)
    with pytest.raises(ValueError, match="release drift"):
        c.examples(tmp_path, dict(spec, curated_manifest_sha256="changed"))


def test_checkpoint_binding_and_cursor(tmp_path):
    cfg, _, _ = c.configuration()
    cfg = replace(cfg, output_dir=tmp_path)
    data = TrainingData([{"prompt_version": "quality-repair-v1"}], [], "synthetic", ("row",), 1,
                        tasks=("patch",), encoding_digests={"train": "test"})
    proof = c.trainer.checkpoint_provenance(cfg, data)
    report = dict(provenance=proof, steps_per_epoch=78, rows=1237, total_steps=156)
    path = tmp_path / "checkpoints/step-000010"
    (path / "adapter").mkdir(parents=True)
    for name in ("adapter/adapter_config.json", "adapter/adapter_model.safetensors", "trainer_state.pt"):
        (path / name).write_bytes(b"synthetic")
    (path / "adapter/training_run.json").write_text(json.dumps(c.trainer.curated_metadata(proof, 10)))
    (path / "provenance.json").write_text(json.dumps(proof))

    def cursor(batch):
        (path / "state.json").write_text(json.dumps(dict(step=10, epoch=0, batch_in_epoch=batch)))
        (path / "checksums.json").write_text(json.dumps(c.trainer._file_digests(path)))

    cursor(160)
    assert c.inspect_run(cfg, report) == [10]
    for key in ("config_sha256", "data_sha256", "curated_patch", "base_revision", "record_ids_sha256"):
        with pytest.raises(RuntimeError, match="cannot resume"):
            c.check_checkpoint(path, {**proof, key: "changed"}, 156)
    cursor(161)
    with pytest.raises(ValueError, match="cursor"):
        c.inspect_run(cfg, report)
    (path / "adapter/adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="modified"):
        c.inspect_run(cfg, report)


@pytest.mark.parametrize("action", ["train", "resume"])
def test_no_implicit_training(monkeypatch, action):
    monkeypatch.delenv("E2_CURATED_TRAIN_APPROVED", raising=False)
    monkeypatch.setattr("sys.argv", ["curated", action])
    with pytest.raises(SystemExit) as exc:
        c.main()
    assert exc.value.code == 2


def test_runtime_distinguishes_cpu_readiness():
    with pytest.raises(RuntimeError, match="missing training packages"):
        c.runtime(None, {"torch": None})
