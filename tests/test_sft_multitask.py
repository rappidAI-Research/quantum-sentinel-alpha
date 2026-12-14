"""Multi-task SFT (detection + semantic): configuration, the semantic contract, twin integrity, exclusions that must
cover both tasks, and the training workflow end to end on a tiny CPU model with a harmless synthetic task.
Torch-dependent tests skip without torch (they run in the inference-cpu CI job)."""
import hashlib
import json

import pytest

from sentinel.sft.config import SFTConfigError, load_config
from sentinel.sft.dataset import DataIntegrityError, load_dataset
from tests import sft_fixtures as f


def _setup(tmp_path, train=None, validation=None, name="run", **data):
    f.write_dataset(tmp_path / "data", train if train is not None else f.multitask_examples(36, 0, 1),
                    validation if validation is not None else f.multitask_examples(12, 1000, 2))
    doc = f.multitask_document(tmp_path / "data", tmp_path / name)
    doc["data"].update(data)
    return load_config(f.write_config(tmp_path / f"{name}.yaml", doc)), doc


def test_a_multitask_dataset_loads_with_both_contracts_and_twin_pairing(tmp_path):
    config, _ = _setup(tmp_path)
    data = load_dataset(config)
    assert config.tasks == ("detection", "semantic") and len(data.train) == 72 and len(data.validation) == 24
    tasks = data.report["tasks"]
    assert tasks["train"]["detection"]["examples"] == tasks["train"]["semantic"]["examples"] == 36
    assert tasks["train"]["semantic"]["labels"] == tasks["train"]["detection"]["labels"]
    assert data.report["twins"] == {"semantic_with_twin": 48, "detection_without_semantic_twin": 0}
    assert set(data.task_identities) == {"detection", "semantic"}
    assert [e.task for e in data.train[:2]] == ["detection", "semantic"]
    assert data.train[0].as_training_example()["task"] == "detection"
    assert data.train[1].as_training_example()["task"] == "semantic"
    assert load_dataset(config).binding_sha256 == data.binding_sha256


@pytest.mark.parametrize("change, message", [
    ({"task": ["semantic", "detection", "semantic"]}, "distinct"),
    ({"task": ["semantic", "patch"]}, "at least two distinct tasks"),
    ({"task": {"detection": 1}}, "at least two distinct tasks"),
    ({"task": 5}, "at least two distinct tasks"),
    ({"task": "semantic"}, "detection twins"),
    ({"reply": "messages"}, "one reply source per task"),
    ({"reply": {"detection": "short"}}, "exactly one entry per task"),
])
def test_invalid_multitask_settings_are_refused(tmp_path, change, message):
    doc = f.multitask_document(tmp_path / "data", tmp_path / "run")
    doc["data"].update(change)
    with pytest.raises(SFTConfigError, match=message):
        load_config(f.write_config(tmp_path / "c.yaml", doc))


def test_the_task_list_has_one_canonical_order(tmp_path):
    config, _ = _setup(tmp_path, task=["semantic", "detection"])
    assert config.tasks == ("detection", "semantic") and config.data.task == ("detection", "semantic")


def test_a_semantic_record_without_a_string_id_is_a_data_error(tmp_path):
    rows = f.multitask_examples(36, 0, 1)
    rows[1]["record_id"] = None
    f.write_dataset(tmp_path / "data", rows, f.multitask_examples(12, 1000, 2))
    config = load_config(f.write_config(tmp_path / "c.yaml", f.multitask_document(tmp_path / "data", tmp_path / "r")))
    with pytest.raises(DataIntegrityError, match="string record_id"):
        load_dataset(config)


def test_an_overlong_detection_example_takes_its_semantic_twin_with_it(tmp_path):
    """The twin rule holds after encoding too: dropping a detection example as overlong drops its twin."""
    from sentinel.sft.train import _encode
    from tests.train_fixtures import CharTokenizer

    rows = f.multitask_examples(120, 0, 1)
    rows[0]["short"] = json.dumps({"decision": rows[0]["decision"], "cwe": "COLOUR-1", "note": "x" * 600})
    config, _ = _setup(tmp_path, train=rows)
    train, _, dropped = _encode(CharTokenizer(), load_dataset(config), config)
    assert dropped["train"] == ["r0000", "semantic:r0000:semantic"]
    assert len(train) == 238 and not any(e.record_id.startswith("r0000") for e in train)


def _mutated(mutate):
    rows = f.multitask_examples(36, 0, 1)
    mutate(rows)
    return rows


def _body(row):
    return json.loads(row["messages"][-1]["content"])


def _set_body(row, **changes):
    row["messages"][-1]["content"] = json.dumps({**_body(row), **changes})


@pytest.mark.parametrize("mutate, message", [
    (lambda rows: rows.pop(0), "detection twin r0000 is not a kept"),             # semantic without its twin
    (lambda rows: _set_body(rows[1], decision="no", cwe=None), "differs from its detection twin"),
    (lambda rows: _set_body(rows[1], cwe="COLOUR-2"), "differs from its detection twin"),
    (lambda rows: _set_body(rows[3], cwe="COLOUR-1"), "cwe is given exactly"),     # a cwe on a non-positive
    (lambda rows: rows[1]["messages"][-1].update(content='{"decision": "yes"}'), "keys"),
    (lambda rows: rows[1].update(record_id="r0000:analysis"), "ends with ':semantic'"),
])
def test_semantic_contract_and_twin_violations_fail_closed(tmp_path, mutate, message):
    config, _ = _setup(tmp_path, train=_mutated(mutate))
    with pytest.raises(DataIntegrityError, match=message):
        load_dataset(config)


def _exclusion(tmp_path, lines):
    train_sha = json.loads((tmp_path / "data" / "manifest.json").read_text())["files"]["train.jsonl"]["sha256"]
    path = tmp_path / "exclusion.json"
    path.write_text(json.dumps({"train_sha256": train_sha, "lines": lines}))
    return {"exclusions": str(path), "exclusions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_an_excluded_detection_record_must_take_its_semantic_twin_with_it(tmp_path):
    """The multi-task analogue of the Beta-2 finding: excluding only the detection rows would keep their
    contradictory semantic siblings in training."""
    _setup(tmp_path)
    config, doc = _setup(tmp_path, **_exclusion(tmp_path, [1]))  # detection r0000 only
    with pytest.raises(DataIntegrityError, match="excludes its semantic twin too"):
        load_dataset(config)
    config, _ = _setup(tmp_path, **_exclusion(tmp_path, [1, 2]))  # with its twin (the next line)
    data = load_dataset(config)
    assert data.excluded_lines == (1, 2) and len(data.train) == 70


def test_contradictory_semantic_twins_fail_closed_until_excluded(tmp_path):
    rows = f.multitask_examples(36, 0, 1)
    copy = json.loads(json.dumps(rows[0]))
    copy.update(record_id="r9000", family_id="g9000", decision="no", short=json.dumps({"decision": "no"}))
    rows += [copy, f.semantic_twin(copy)]  # same input as r0000, contradictory label, in both tasks
    config, _ = _setup(tmp_path, train=rows)
    with pytest.raises(DataIntegrityError, match="different labels"):
        load_dataset(config)
    config, _ = _setup(tmp_path, train=rows, **_exclusion(tmp_path, [1, 2, 73, 74]))
    assert len(load_dataset(config).train) == 70  # both contradictory pairs leave, in both tasks


# --------------------------------------------------------------------------------------------- torch
@pytest.fixture
def offline_peft(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import peft.utils.save_and_load as peft_save
    monkeypatch.setattr(peft_save, "check_file_exists_on_hf_hub", lambda *a, **k: None)


def _quiet(_):
    pass


SHORT = {"num_epochs": 1, "eval_every_steps": 6, "save_every_steps": 6}  # 72 examples: 18 steps


def _training_config(tmp_path, name):
    data = tmp_path / "data"
    if not data.exists():
        f.write_dataset(data, f.multitask_examples(36, 0, 1), f.multitask_examples(12, 1000, 2))
    return load_config(f.write_config(tmp_path / f"{name}.yaml", f.multitask_document(data, tmp_path / name, **SHORT)))


def test_multitask_training_records_both_tasks_and_evaluates_detection_only(tmp_path, offline_peft):
    from sentinel.sft.train import train

    config = _training_config(tmp_path, "mt")
    run = train(config, model_loader=f.tiny_loader, log=_quiet)
    assert run["status"] == "completed" and run["schedule"]["total_steps"] == 18
    assert run["composition"] == {"detection": {"train": 36, "validation": 12}, "semantic": {"train": 36, "validation": 12}}
    last = run["evaluations"][-1]
    assert last["accuracy"]["count"][1] == 12  # decision metrics on the detection examples only
    assert set(last["validation_loss_by_task"]) == {"detection", "semantic"}
    assert last["validation_loss_by_task"]["detection"] == last["validation_loss"]
    report = (config.output_dir / "report.md").read_text()
    assert "detection (train 36, validation 12), semantic (train 36, validation 12)" in report
    assert "Validation loss (semantic)" in report


def test_a_crashed_multitask_run_resumes_to_the_same_adapter(tmp_path, offline_peft):
    from sentinel.sft.train import train

    reference = train(_training_config(tmp_path, "ref"), model_loader=f.tiny_loader, log=_quiet)
    config = _training_config(tmp_path, "crash")

    def crash(state):
        if state.step == 9:
            raise RuntimeError("simulated host failure")

    with pytest.raises(RuntimeError):
        train(config, model_loader=f.tiny_loader, log=_quiet, on_step=crash)
    resumed = train(config, resume=True, model_loader=f.tiny_loader, log=_quiet)
    assert resumed["resumed_from"].endswith("step-000006") and resumed["binding"] == {
        **reference["binding"], "config_sha256": config.sha256}
    assert [h["loss"] for h in resumed["history"]] == [h["loss"] for h in reference["history"]]
    weights = [(d / "checkpoints/step-000018/adapter/adapter_model.safetensors").read_bytes()
               for d in (tmp_path / "ref", tmp_path / "crash")]
    assert weights[0] == weights[1]


def test_multitask_readiness_reports_per_task_composition_and_identities(tmp_path):
    from sentinel.sft.train import readiness
    from tests.train_fixtures import CharTokenizer

    config, _ = _setup(tmp_path)
    data = load_dataset(config)
    record = readiness(config, data, CharTokenizer(), {"tokenizer.json": "0" * 64})
    assert record["tasks"] == ["detection", "semantic"]
    assert record["train_identity_by_task"] == data.task_identities
    composition = record["composition"]
    assert {t: (c["train"], c["validation"]) for t, c in composition.items()} == {
        "detection": (36, 12), "semantic": (36, 12)}
    assert composition["semantic"]["supervised_mean"] > composition["detection"]["supervised_mean"]
    assert record["dropped_overlength"] == {"train": 0, "validation": 0}
    f.write_dataset(tmp_path / "single")  # a single-task record keeps its earlier shape
    single = load_config(f.write_config(tmp_path / "single.yaml",
                                        f.config_document(tmp_path / "single", tmp_path / "single-out")))
    assert "composition" not in readiness(single, load_dataset(single), CharTokenizer(), {})
