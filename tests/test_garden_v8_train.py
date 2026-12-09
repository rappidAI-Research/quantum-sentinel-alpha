"""Garden v8 training: export binding, primary and matched control arms, schedule matching, no silent
dropping, token accounting, configuration identity, approval gating and unchanged legacy objectives."""
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sentinel.train import garden_v8
from sentinel.train.config import GARDEN_V8_CONFIGS, ConfigError, load_train_config
from sentinel.train.data import IGNORE_INDEX, encode_all
from tests.train_fixtures import CharTokenizer

SYSTEM = {"role": "system", "content": "You review code."}


def _detection(fid, variant, decision, split, tier="A", pair=True, weight=None, long=False):
    code = "def run(x):\n    os.system(x)\n" + ("    pass\n" * 4000 if long else "")
    evidence = {"finding": "`x` reaches os.system without quoting (lines 1-2).",
                "no_finding": "the argument list is passed without a shell.",
                "abstain": "the decisive callee is not provided."}[decision]
    target = ({"decision": decision, "cwe": "CWE-78", "start_line": 1, "end_line": 2, "evidence": evidence}
              if decision == "finding" else {"decision": decision, "evidence": evidence})
    control = dict(target, evidence="minimal")
    return {"record_id": f"{fid}-{variant}", "family_id": fid, "pair_id": f"{fid}-pair" if pair else None,
            "task": "detection", "tier": tier, "split": split, "language": "python", "variant": variant,
            "decision": decision, "weight": weight if weight is not None else {"A": 1.0, "B": 0.75, "C": 0.4}[tier],
            "source": "test", "messages": [SYSTEM, {"role": "user", "content": f"Code:\n{code}"},
                                          {"role": "assistant", "content": json.dumps(target)}],
            "control_target": json.dumps(control)}


def _semantic(fid, split, tier="A"):
    return {"record_id": f"{fid}-semantic", "family_id": fid, "pair_id": None, "task": "semantic", "tier": tier,
            "split": split, "language": "python", "variant": "analysis", "decision": None, "weight": 0.5,
            "source": "test", "messages": [SYSTEM, {"role": "user", "content": "Analyze run(x)."},
                                          {"role": "assistant", "content": json.dumps({"property": "no shell injection",
                                                                                       "facts": ["x reaches os.system"]})}],
            "control_target": None}


def _families(n_train=6, n_validation=2, long=False):
    train, validation = [], []
    for i in range(n_train):
        fid = f"fam{i}"
        tier = "ABC"[i % 3]
        train += [_detection(fid, "vulnerable", "finding", "train", tier, long=long and i == 0),
                  _detection(fid, "corrected", "no_finding", "train", tier), _semantic(fid, "train", tier)]
        if i % 2 == 0:
            train.append(_detection(fid, "insufficient", "abstain", "train", tier, pair=False))
    for i in range(n_validation):
        fid = f"val{i}"
        validation += [_detection(fid, "vulnerable", "finding", "validation"),
                       _detection(fid, "corrected", "no_finding", "validation"), _semantic(fid, "validation")]
    return train, validation


def write_export(root: Path, train, validation):
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"version": garden_v8.EXPORT_VERSION, "files": {}, "records": {}}
    for name, rows in (("train.jsonl", train), ("validation.jsonl", validation)):
        lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
        raw = ("\n".join(lines) + "\n").encode()
        (root / name).write_bytes(raw)
        manifest["files"][name] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(rows)}
        manifest["records"].update({r["record_id"]: hashlib.sha256(line.encode()).hexdigest() for r, line in zip(rows, lines)})
    path = root / "export_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _config(arm, **data_changes):
    config = load_train_config(GARDEN_V8_CONFIGS[arm])
    return replace(config, data=replace(config.data, **data_changes)) if data_changes else config


def _load(tmp_path, arm, rows=None, **kwargs):
    train, validation = rows or _families()
    manifest = write_export(tmp_path / "export", train, validation)
    return garden_v8.load_arm(_config(arm, **kwargs), CharTokenizer(), export_dir=tmp_path / "export",
                              manifest_path=manifest, verify_identity=False)


def test_export_is_verified_by_file_and_record_hashes(tmp_path):
    train, validation = _families()
    manifest = write_export(tmp_path / "e", train, validation)
    export = garden_v8.load_export(tmp_path / "e", manifest)
    assert len(export["splits"]["train"]) == len(train)
    lines = (tmp_path / "e" / "train.jsonl").read_text().replace('"weight": 1.0', '"weight": 2.0', 1)
    (tmp_path / "e" / "train.jsonl").write_text(lines)
    with pytest.raises(garden_v8.ExportError, match="differs from the frozen export manifest"):
        garden_v8.load_export(tmp_path / "e", manifest)


@pytest.mark.parametrize("mutate, message", [
    (lambda t, v: t.__setitem__(1, _detection("fam0", "corrected", "finding", "train")), "pair is exactly one finding"),
    (lambda t, v: v.append(dict(t[0], split="validation", record_id="x", pair_id=None)), "both train and validation"),
    (lambda t, v: t[0].update(control_target=None), "matched control target"),
    (lambda t, v: t[0]["messages"][-1].update(content='{"evidence": "late", "decision": "finding"}'), "start with the decision"),
    (lambda t, v: t[2].update(decision="finding"), "semantic records carry no decision"),
])
def test_export_contract_violations_are_refused(tmp_path, mutate, message):
    train, validation = _families()
    mutate(train, validation)
    manifest = write_export(tmp_path / "e", train, validation)
    with pytest.raises(garden_v8.ExportError, match=message):
        garden_v8.load_export(tmp_path / "e", manifest)


def test_primary_and_control_arms_differ_only_in_targets_tasks_weights_and_repeats(tmp_path):
    primary = _load(tmp_path / "p", "primary")
    control = _load(tmp_path / "c", "control")
    tasks = {r["task"] for r in primary.train}
    assert tasks == {"detection", "semantic"} and {r["task"] for r in control.train} == {"detection"}
    assert any(json.loads(r["messages"][-1]["content"])["decision"] == "abstain" for r in primary.train if r["task"] == "detection")
    weights = {r["record_id"]: r["weight"] for r in primary.train}
    assert weights["fam1-vulnerable"] == 0.75 and weights["fam2-vulnerable"] == 0.4 and weights["fam0-semantic"] == 0.5
    assert {r["weight"] for r in control.train} == {1.0}
    first = next(r for r in control.train if r["record_id"] == "fam0-vulnerable")
    assert json.loads(first["messages"][-1]["content"])["evidence"] == "minimal"
    assert first["messages"][:-1] == next(r for r in primary.train if r["record_id"] == "fam0-vulnerable")["messages"][:-1]
    # pairs: both arms report validation pairs, only the primary trains on pairs
    assert {primary.pairs[k] for k in ("fam0-vulnerable", "fam0-corrected")} == {"fam0-pair"}
    assert "fam0-vulnerable" not in control.pairs and control.pairs["val0-vulnerable"] == "val0-pair"
    assert all(r["task"] == "detection" for r in primary.validation + control.validation)


def test_both_arms_run_exactly_the_primary_optimizer_steps(tmp_path):
    rows = _families(n_train=40)
    primary = _load(tmp_path / "p", "primary", rows)
    control = _load(tmp_path / "c", "control", rows)
    steps = primary.garden_v8["total_steps"]
    assert control.garden_v8["total_steps"] == steps == control.garden_v8["primary_total_steps"]
    epochs, accumulation = 2, 16
    assert len(control.train) == accumulation * math.ceil(steps / epochs)
    assert epochs * math.ceil(len(control.train) / accumulation) >= steps  # the trainer caps to the matched steps
    assert any("#r1" in r["record_id"] for r in control.train)  # detection records repeated deterministically
    assert control.garden_v8["control_repeat"]["detection_records"] == sum(1 for r in rows[0] if r["task"] == "detection")
    again = _load(tmp_path / "c2", "control", rows)
    assert again.encoding_digests == control.encoding_digests and again.readiness_sha256 == control.readiness_sha256


def test_overlength_examples_are_counted_never_silently_dropped(tmp_path):
    with pytest.raises(garden_v8.ExportError, match="over 1 %"):
        _load(tmp_path / "a", "primary", _families(long=True))
    rows = _families(n_train=40, long=True)  # 1 of > 100 train examples: allowed, reported, never truncated
    data = _load(tmp_path / "b", "primary", rows)
    assert data.garden_v8["dropped_overlength"]["train"] == ["fam0-vulnerable"]
    assert "fam0-vulnerable" not in data.record_ids
    from sentinel.train.data import with_pairs
    encoded, _ = encode_all(CharTokenizer(), data.train, 4096, "<|im_end|>")
    tagged = {e.record_id: e.pair_id for e in with_pairs(encoded, data.pairs)}
    assert tagged["fam0-corrected"] is None and tagged["fam1-corrected"] == "fam1-pair"  # a broken pair is not ranked


def test_plan_accounts_tokens_exposure_and_cost(tmp_path):
    rows = _families(n_train=12)
    manifest = write_export(tmp_path / "e", *rows)
    config = _config("primary")
    report = garden_v8.plan(config, CharTokenizer(), export_dir=tmp_path / "e", manifest_path=manifest, verify_identity=False)
    data = garden_v8.load_arm(config, CharTokenizer(), export_dir=tmp_path / "e", manifest_path=manifest, verify_identity=False)
    encoded, _ = encode_all(CharTokenizer(), data.train, 4096, "<|im_end|>")
    supervised = sum(sum(1 for x in e.labels if x != IGNORE_INDEX) for e in encoded)
    assert report["supervised_tokens"] == supervised and report["total_tokens"] == sum(len(e.input_ids) for e in encoded)
    assert sum(report["composition"]["task"].values()) == len(encoded)
    assert report["composition"]["decision"]["abstain"] == 6 and report["unique_families"] == {"train": 12, "validation": 2}
    exposure = sum(e.weight * sum(1 for x in e.labels if x != IGNORE_INDEX) for e in encoded)
    assert sum(report["effective_exposure_by_tier"].values()) == pytest.approx(exposure, rel=1e-3)
    assert sum(report["example_weight_share"]["task"].values()) == pytest.approx(1.0, abs=1e-3)
    assert report["validation"]["evaluations"] >= 0 and report["pair_padding_fraction"] is not None
    assert report["composition"]["cwe"]["CWE-78"] == 12 and report["pairs_in_train"] == 12
    assert report["estimate"]["seconds"] > 0 and report["optimizer_steps"] == data.garden_v8["total_steps"]


def test_committed_arms_differ_only_in_identity_data_arm_and_objective(tmp_path, monkeypatch):
    for arm in ("primary", "control"):
        identity = garden_v8.check_config(load_train_config(GARDEN_V8_CONFIGS[arm]))
        assert identity["changed_keys"] == garden_v8.ALLOWED_DIFFERENCES
    copies = {}
    for arm, path in GARDEN_V8_CONFIGS.items():
        copies[arm] = tmp_path / path.name
        copies[arm].write_text(path.read_text())
    doc = yaml.safe_load(copies["control"].read_text())
    doc["training"]["learning_rate"] = 2e-4
    copies["control"].write_text(yaml.safe_dump(doc))
    monkeypatch.setattr(garden_v8, "GARDEN_V8_CONFIGS", copies)
    with pytest.raises(ValueError, match="may differ only"):
        garden_v8.check_config(load_train_config(copies["primary"]))


@pytest.mark.parametrize("change", [
    {"garden_v8": {"export_dir": "runs/x", "arm": "treatment"}},
    {"garden_v8": {"export_dir": "/tmp/x", "arm": "primary"}},
    {"tasks": ["detection", "patch"]},
    {"garden_config": "configs/garden/seed_v6.yaml"},
])
def test_invalid_v8_data_settings_are_refused(tmp_path, change):
    doc = yaml.safe_load(GARDEN_V8_CONFIGS["primary"].read_text())
    doc["data"].update(change)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError):
        load_train_config(path)


def test_training_requires_separate_approval_and_the_bound_arm(tmp_path, monkeypatch):
    from sentinel.train import trainer

    config = replace(_config("primary"), output_dir=tmp_path / "run")
    data = _load(tmp_path / "d", "primary")
    monkeypatch.delenv("GARDEN_V8_TRAIN_APPROVED", raising=False)
    with pytest.raises(ValueError, match="GARDEN_V8_TRAIN_APPROVED"):
        trainer.train(config, data)
    monkeypatch.setenv("GARDEN_V8_TRAIN_APPROVED", "1")
    with pytest.raises(ValueError, match="bound export arm"):
        trainer.train(config, replace(data, garden_v8=None))
    with pytest.raises(ValueError, match="bound export arm"):
        trainer.train(config, replace(data, garden_v8={**data.garden_v8, "arm": "control"}))
    # a worker started outside its supervisor's budget reservation is refused before any data or model work
    monkeypatch.setattr(garden_v8, "LEDGERS", tmp_path / "ledgers")
    with pytest.raises(SystemExit, match="budget reservation"):
        garden_v8.main(["_worker", "--config", str(GARDEN_V8_CONFIGS["primary"]), "--seconds", "60"])
    with pytest.raises(SystemExit, match="GARDEN_V8_TRAIN_APPROVED"):
        monkeypatch.delenv("GARDEN_V8_TRAIN_APPROVED")
        garden_v8.main(["train", "--config", str(GARDEN_V8_CONFIGS["primary"])])


def test_weights_are_bound_in_encodings_only_when_used(tmp_path):
    from sentinel.train.data import encoding_sha256

    rows = [{"record_id": "a", "task": "detection", "messages": [SYSTEM, {"role": "user", "content": "c"},
                                                                {"role": "assistant", "content": '{"decision": "no_finding", "evidence": "e"}'}]}]
    plain, _ = encode_all(CharTokenizer(), rows, 4096, "<|im_end|>")
    one, _ = encode_all(CharTokenizer(), [dict(rows[0], weight=1.0)], 4096, "<|im_end|>")
    half, _ = encode_all(CharTokenizer(), [dict(rows[0], weight=0.5)], 4096, "<|im_end|>")
    assert encoding_sha256(plain) == encoding_sha256(one) != encoding_sha256(half)
    with pytest.raises(ValueError, match="weight"):
        encode_all(CharTokenizer(), [dict(rows[0], weight=0)], 4096, "<|im_end|>")


def test_objective_losses_are_unchanged_without_weights_and_scaled_with_them():
    torch = pytest.importorskip("torch")
    from sentinel.train.config import ObjectiveSettings
    from sentinel.train.data import EncodedExample
    from sentinel.train.trainer import objective_loss, pair_objective_loss

    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11)
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5, 6], [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 7, 8, 9]])
    sentinel_loss = torch.tensor(1.2345)
    model = lambda **kw: SimpleNamespace(loss=sentinel_loss, logits=logits)  # noqa: E731
    inputs = {"input_ids": torch.zeros(2, 6, dtype=torch.long), "attention_mask": torch.ones(2, 6), "labels": labels}
    batch = [EncodedExample("a", [0] * 6, labels[0].tolist(), decision="finding", decision_index=3),
             EncodedExample("b", [0] * 6, labels[1].tolist(), decision="no_finding", decision_index=4)]
    # no objective and no weights: exactly the model's own loss, as before Garden v8
    assert objective_loss(model, inputs, batch, None) is sentinel_loss
    assert objective_loss(model, inputs, batch, ObjectiveSettings()) is sentinel_loss
    objective = ObjectiveSettings(10.0, 1.0, 0.0)
    unweighted = objective_loss(model, inputs, batch, objective)
    weighted_batch = [replace(batch[0], weight=0.5), replace(batch[1], weight=0.5)]
    assert float(objective_loss(model, inputs, weighted_batch, objective)) == pytest.approx(0.5 * float(unweighted))
    from sentinel.train.trainer import example_losses
    plain_mean = float(torch.stack([loss for loss, _ in example_losses(logits, labels, batch)]).mean())
    assert float(objective_loss(model, inputs, weighted_batch, None)) == pytest.approx(0.5 * plain_mean)
    ids = {"finding": 1, "no_finding": 2}
    pair = [replace(batch[0], pair_id="p"), replace(batch[1], pair_id="p")]
    full = pair_objective_loss(model, inputs, pair, ObjectiveSettings(10.0, 1.0, 1.0), ids)
    halved = pair_objective_loss(model, inputs, [replace(e, weight=0.5) for e in pair], ObjectiveSettings(10.0, 1.0, 1.0), ids)
    rank = pair_objective_loss(model, inputs, pair, ObjectiveSettings(10.0, 1.0, 1.0), ids) - \
        pair_objective_loss(model, inputs, pair, ObjectiveSettings(10.0, 1.0, 0.0), ids)
    # the ranking term carries the pair's tier weight as well, so the whole pair loss scales with it
    assert float(rank) > 0 and float(halved) == pytest.approx(0.5 * float(full))


def test_matched_control_report_states_the_actual_differences(tmp_path):
    train, validation = _families()
    manifest = write_export(tmp_path / "export", train, validation)
    report = garden_v8.compare_arms(CharTokenizer(), export_dir=tmp_path / "export", manifest_path=manifest,
                                    verify_identity=False)
    assert report["optimizer_steps"]["primary"] == report["optimizer_steps"]["control"]
    assert "semantic" in report["examples_by_task"]["primary"] and "semantic" not in report["examples_by_task"]["control"]
    assert report["unique_training_families"]["primary"] == report["unique_training_families"]["control"]
    assert report["control_repeats"]["examples_per_epoch"] >= report["control_repeats"]["detection_records"]
    assert report["ranking"]["control"].startswith("none") and report["does_not_isolate"]
