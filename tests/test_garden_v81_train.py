"""Garden v8.1 trainer support: loadable arm configurations bound to the v8 control, the v8.1 loader (matched 842
steps, recipes, uniform weights, seal binding, fail-closed), separate approval and the production entry points."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from sentinel.garden.v81 import cohorts
from sentinel.train import garden_v8
from sentinel.train.config import GARDEN_V81_CONFIGS, ConfigError, load_train_config
from tests.test_garden_v8_train import _families
from tests.train_fixtures import CharTokenizer


def write_v81_export(root: Path, train, validation, *, version=garden_v8.V81_EXPORT_VERSION, seal_sha=None):
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"version": version, "files": {}, "records": {}}
    if seal_sha is not False:
        manifest["seal_sha256"] = seal_sha or hashlib.sha256(cohorts.SEAL.read_bytes()).hexdigest()
    for name, rows in (("train.jsonl", train), ("validation.jsonl", validation)):
        lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
        raw = ("\n".join(lines) + "\n").encode()
        (root / name).write_bytes(raw)
        manifest["files"][name] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(rows)}
        manifest["records"].update({r["record_id"]: hashlib.sha256(line.encode()).hexdigest() for r, line in zip(rows, lines)})
    path = root / "export_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _load(tmp_path, arm, rows=None, **export_kwargs):
    train, validation = rows or _families(n_train=30)
    manifest = write_v81_export(tmp_path / "export", train, validation, **export_kwargs)
    return garden_v8.load_arm(load_train_config(GARDEN_V81_CONFIGS[arm]), CharTokenizer(), export_dir=tmp_path / "export",
                              manifest_path=manifest, verify_identity=True)


@pytest.mark.parametrize("arm", sorted(GARDEN_V81_CONFIGS))
def test_every_committed_v81_arm_loads_and_differs_only_in_allowed_keys(arm):
    config = load_train_config(GARDEN_V81_CONFIGS[arm])
    identity = garden_v8.check_v81_config(config)
    assert set(identity["changed_keys"]) <= garden_v8.V81_ALLOWED_DIFFERENCES
    assert ("foundation" in identity["changed_keys"]) == arm.startswith("d2_")
    assert config.objective.pair_rank_weight == 0.0 and config.objective.decision_token_weight == 10.0


def test_a_v81_arm_with_any_other_change_is_refused(tmp_path, monkeypatch):
    doc = yaml.safe_load(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"].read_text())
    doc["training"]["learning_rate"] = 5.0e-5
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(doc))
    monkeypatch.setitem(GARDEN_V81_CONFIGS, "d1_qwen_v81_control_s1234", path)
    with pytest.raises(ValueError, match="differ from the v8 control only"):
        garden_v8.check_v81_config(load_train_config(path))


@pytest.mark.parametrize("change", [{"recipe": "semantic"}, {"export": "v9"}, {"export_dir": "runs/garden_v8/export"},
                                    {"extra": 1}])
def test_invalid_v81_data_settings_are_refused(tmp_path, change):
    doc = yaml.safe_load(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"].read_text())
    doc["data"]["garden_v8"].update(change)
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError):
        load_train_config(path)


def test_v81_loader_matches_compute_and_binds_export_seal_and_recipe(tmp_path):
    data = _load(tmp_path / "a", "d1_qwen_v81_control_s1234")
    b = data.garden_v8
    assert b["total_steps"] == 842 == garden_v8.v81_total_steps() and b["recipe"] == "control" and b["export"] == "v81"
    assert b["seal_sha256"] == hashlib.sha256(cohorts.SEAL.read_bytes()).hexdigest()
    assert len(data.train) == 16 * 421 and all(r["weight"] == 1.0 and r["task"] == "detection" for r in data.train)
    assert all(json.loads(r["messages"][-1]["content"]).get("evidence") == "minimal" for r in data.train)
    again = _load(tmp_path / "b", "d1_qwen_v81_control_s1234")
    assert again.readiness_sha256 == data.readiness_sha256 and again.encoding_digests == data.encoding_digests
    seed2 = _load(tmp_path / "c", "d1_qwen_v81_control_s2")
    assert seed2.encoding_digests["train"] != data.encoding_digests["train"]  # the seed changes the example order


def test_grounded_recipe_keeps_the_evidence_targets(tmp_path):
    data = _load(tmp_path, "d3_qwen_v81_grounded_s1234")
    evidence = {json.loads(r["messages"][-1]["content"]).get("evidence") for r in data.train}
    assert "minimal" not in evidence and data.garden_v8["recipe"] == "grounded"


def test_v8_reference_arm_needs_the_v8_export(tmp_path):
    train, validation = _families(n_train=30)
    write_v81_export(tmp_path / "export", train, validation)
    with pytest.raises(garden_v8.ExportError, match="needs a sentinel-garden-v8-export-1"):
        garden_v8.load_arm(load_train_config(GARDEN_V81_CONFIGS["d1_qwen_v8_control_s2"]), CharTokenizer(),
                           export_dir=tmp_path / "export", manifest_path=tmp_path / "export" / "export_manifest.json")


@pytest.mark.parametrize("seal_sha", [False, "0" * 64])
def test_v81_export_not_bound_to_the_current_seal_is_refused(tmp_path, seal_sha):
    with pytest.raises(garden_v8.ExportError, match="sealed cohort"):
        _load(tmp_path, "d1_qwen_v81_control_s1234", seal_sha=seal_sha)


@pytest.mark.parametrize("defect", ["missing", "tampered"])
def test_missing_or_tampered_seal_blocks_v81_training_data(tmp_path, monkeypatch, defect):
    current = hashlib.sha256(cohorts.SEAL.read_bytes()).hexdigest()
    if defect == "missing":
        monkeypatch.setattr(cohorts, "SEAL", tmp_path / "missing.json")
    else:
        copy = tmp_path / "seal.json"
        copy.write_text(cohorts.SEAL.read_text().replace('"temporal"', '"temporal2"'))
        monkeypatch.setattr(cohorts, "SEAL", copy)
    with pytest.raises(cohorts.SealError):
        _load(tmp_path / "x", "d1_qwen_v81_control_s1234", seal_sha=current)


def test_v81_training_needs_its_own_approval(tmp_path, monkeypatch):
    from sentinel.train import trainer

    config = replace(load_train_config(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"]), output_dir=tmp_path / "run")
    data = _load(tmp_path / "d", "d1_qwen_v81_control_s1234")
    monkeypatch.setenv("GARDEN_V8_TRAIN_APPROVED", "1")
    monkeypatch.delenv("GARDEN_V81_TRAIN_APPROVED", raising=False)
    with pytest.raises(ValueError, match="GARDEN_V81_TRAIN_APPROVED"):
        trainer.train(config, data)
    with pytest.raises(SystemExit, match="GARDEN_V81_TRAIN_APPROVED"):
        garden_v8.main(["train", "--config", str(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"])])
    monkeypatch.setenv("GARDEN_V81_TRAIN_APPROVED", "1")
    monkeypatch.setattr(garden_v8, "LEDGERS", tmp_path / "ledgers")
    from sentinel.garden.v81 import cohorts
    monkeypatch.setattr(cohorts, "STUDY_PLAN", tmp_path / "no_plan.json")
    with pytest.raises(SystemExit, match="freeze the study plan"):  # a D1 arm never trains without the frozen plan
        garden_v8.main(["_worker", "--config", str(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"]), "--seconds", "60"])
    monkeypatch.setattr(cohorts, "require_frozen_plan", lambda arm: {"arm": arm})
    with pytest.raises(SystemExit, match="budget reservation"):
        garden_v8.main(["_worker", "--config", str(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"]), "--seconds", "60"])


def test_a_v81_checkpoint_never_resumes_with_another_seed_export_or_recipe(tmp_path):
    from sentinel.train import trainer

    data = _load(tmp_path / "a", "d1_qwen_v81_control_s1234")
    config = load_train_config(GARDEN_V81_CONFIGS["d1_qwen_v81_control_s1234"])
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    provenance = trainer.checkpoint_provenance(config, data)
    assert provenance["garden_v8"]["arm"] == "d1_qwen_v81_control_s1234" and provenance["readiness_sha256"]
    (checkpoint / "provenance.json").write_text(json.dumps(provenance))
    trainer.check_resume_provenance(checkpoint, trainer.checkpoint_provenance(config, data))  # same inputs: allowed
    for other in ("d1_qwen_v81_control_s2", "d3_qwen_v81_grounded_s1234"):
        other_data = _load(tmp_path / other, other)
        other_config = load_train_config(GARDEN_V81_CONFIGS[other])
        with pytest.raises(RuntimeError, match="cannot resume"):
            trainer.check_resume_provenance(checkpoint, trainer.checkpoint_provenance(other_config, other_data))
    train, validation = _families(n_train=31)  # one more family: another export
    changed = _load(tmp_path / "c", "d1_qwen_v81_control_s1234", rows=(train, validation))
    with pytest.raises(RuntimeError, match="cannot resume"):
        trainer.check_resume_provenance(checkpoint, trainer.checkpoint_provenance(config, changed))
    (checkpoint / "provenance.json").unlink()
    with pytest.raises(RuntimeError, match="no provenance"):
        trainer.check_resume_provenance(checkpoint, provenance)
