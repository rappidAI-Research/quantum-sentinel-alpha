"""Detection + repair SFT (E2's two tasks): the `patch` contract, its twin rule (a patch repairs a kept finding with
the same CWE and lines), masking, the dropped-twin rule and the training workflow on a tiny CPU model with a harmless
synthetic task. Torch-dependent tests skip without torch (they run in the inference-cpu CI job)."""
import json

import pytest

from sentinel.eval.patch import PATCH_SYSTEM_PROMPT, build_patch_messages
from sentinel.sft.config import SFTConfigError, load_config
from sentinel.sft.dataset import DataIntegrityError, load_dataset
from tests import sft_fixtures as f

def _code(rid):
    return f"def colour_{rid}(thing):\n    return thing.colour"


def _finding(record):
    """A detection record of the colour task whose positive reply names a CWE and lines, as a finding does."""
    if record["decision"] != "yes":
        return dict(record, task="detection")
    reply = {"decision": "yes", "cwe": "COLOUR-1", "start_line": 2, "end_line": 2, "evidence": "line 2"}
    return dict(record, task="detection", messages=[*record["messages"][:-1], {"role": "assistant", "content": json.dumps(reply)}])


def _patch(record, lines=(2, 2), cwe="COLOUR-1", diff=None):
    rid = record["record_id"]
    case = {"language": "Python", "file": "colour.py", "context": None, "code": _code(rid),
            "finding": {"cwe": cwe, "start_line": lines[0], "end_line": lines[1]}, "advisory_summary": "line 2"}
    diff = diff or (f"--- a/colour.py\n+++ b/colour.py\n@@ -1,2 +1,3 @@\n def colour_{rid}(thing):\n"
                    "-    return thing.colour\n+    value = thing.colour\n+    return value")
    return {"record_id": record["record_id"] + ":patch", "family_id": record["family_id"], "task": "patch",
            "decision": None, "messages": build_patch_messages(case) + [{"role": "assistant", "content": diff}]}


def examples(n, offset, seed):
    out = []
    for r in f.examples(n, offset, seed):
        r = _finding(r)
        out.append(r)
        if r["decision"] == "yes":
            out.append(_patch(r))
    return out


def _setup(tmp_path, train=None, validation=None, **data):
    f.write_dataset(tmp_path / "data", train if train is not None else examples(36, 0, 1),
                    validation if validation is not None else examples(12, 1000, 2))
    doc = f.config_document(tmp_path / "data", tmp_path / "run")
    doc["data"].update(task=["detection", "patch"], reply={"detection": "messages", "patch": "messages"}, max_seq_len=1024)
    doc["data"].update(data)
    return load_config(f.write_config(tmp_path / "c.yaml", doc))


def test_detection_and_patch_load_with_their_contracts_and_twins(tmp_path):
    config = _setup(tmp_path)
    data = load_dataset(config)
    assert config.tasks == ("detection", "patch")
    tasks = data.report["tasks"]
    assert tasks["train"]["detection"]["examples"] == 36 and tasks["train"]["patch"]["examples"] == 12
    assert tasks["train"]["patch"]["labels"] == {"yes": 12}  # a patch carries its finding twin's label
    assert data.report["twins"] == {"patch_with_twin": 16, "finding_without_patch_twin": 0}
    assert set(data.task_identities) == {"detection", "patch"}
    patch = next(e for e in data.train if e.task == "patch")
    assert patch.as_training_example()["task"] == "patch" and patch.messages[0]["content"] == PATCH_SYSTEM_PROMPT


@pytest.mark.parametrize("value, message", [("patch", "detection twins"), (["semantic", "patch"], "includes detection")])
def test_a_patch_task_never_trains_without_detection(tmp_path, value, message):
    with pytest.raises(SFTConfigError, match=message):
        _setup(tmp_path, task=value)


def _replace_patch(rows, **changes):
    i = next(i for i, r in enumerate(rows) if r["task"] == "patch")
    rows[i] = _patch({"record_id": rows[i]["record_id"][:-len(":patch")], "family_id": rows[i]["family_id"]}, **changes)
    return rows


@pytest.mark.parametrize("change, message", [
    ({"lines": (1, 2)}, "CWE or lines differ"),
    ({"cwe": "COLOUR-2"}, "CWE or lines differ"),
    ({"diff": "--- a/other.py\n+++ b/other.py\n@@ -1,1 +1,1 @@\n-def colour(thing):\n+def colour(x):"}, "output contract"),
    ({"diff": "--- a/colour.py\n+++ b/colour.py\n@@ -1,1 +1,1 @@\n-def color(thing):\n+def colour(x):"}, "apply strictly"),
    ({"diff": "--- a/colour.py\n+++ b/colour.py\n@@ -9,1 +9,1 @@\n-x\n+y"}, "output contract"),
])
def test_patch_contract_violations_fail_closed(tmp_path, change, message):
    with pytest.raises(DataIntegrityError, match=message):
        load_dataset(_setup(tmp_path, train=_replace_patch(examples(36, 0, 1), **change)))


def test_a_patch_without_a_kept_finding_twin_is_refused(tmp_path):
    rows = [r for r in examples(36, 0, 1) if r["record_id"] != "r0000"]  # r0000 is a finding with a patch
    with pytest.raises(DataIntegrityError, match="finding twin r0000"):
        load_dataset(_setup(tmp_path, train=rows))
    rows = examples(36, 0, 1)
    rows.append(_patch(next(r for r in rows if r["decision"] == "no")))  # a patch of a non-finding
    with pytest.raises(DataIntegrityError, match="finding twin"):
        load_dataset(_setup(tmp_path, train=rows))


def test_a_patch_prompt_must_be_e2s(tmp_path):
    rows = examples(36, 0, 1)
    i = next(i for i, r in enumerate(rows) if r["task"] == "patch")
    rows[i]["messages"][0] = {"role": "system", "content": "Fix it."}
    with pytest.raises(DataIntegrityError, match="sentinel-patch-v1"):
        load_dataset(_setup(tmp_path, train=rows))


def test_patch_examples_mask_the_prompt_and_supervise_the_whole_diff(tmp_path):
    from sentinel.sft.train import _encode
    from sentinel.train.data import IGNORE_INDEX
    from tests.train_fixtures import CharTokenizer

    config = _setup(tmp_path)
    train, _, dropped = _encode(CharTokenizer(), load_dataset(config), config)
    assert dropped["train"] == []
    patch = next(e for e in train if e.task == "patch")
    supervised = [t for t in patch.labels if t != IGNORE_INDEX]
    assert patch.decision_index is None and len(supervised) == len(patch.input_ids) - patch.prompt_tokens
    detection = next(e for e in train if e.task == "detection")
    assert detection.decision_index is not None  # the decision-token weight applies to detection only


def test_an_overlong_finding_takes_its_patch_with_it(tmp_path):
    from sentinel.sft.train import _encode
    from tests.train_fixtures import CharTokenizer

    rows = examples(240, 0, 1)
    reply = json.loads(rows[0]["messages"][-1]["content"])
    rows[0]["messages"][-1]["content"] = json.dumps({**reply, "evidence": "x" * 2100})
    config = _setup(tmp_path, train=rows, max_seq_len=2048)
    train, _, dropped = _encode(CharTokenizer(), load_dataset(config), config)
    assert dropped["train"] == ["r0000", "patch:r0000:patch"]
    assert not any(e.record_id.startswith("r0000") for e in train)


@pytest.fixture
def offline_peft(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import peft.utils.save_and_load as peft_save
    monkeypatch.setattr(peft_save, "check_file_exists_on_hf_hub", lambda *a, **k: None)


def test_detection_and_repair_training_runs_and_evaluates_both(tmp_path, offline_peft):
    from sentinel.sft.train import train

    config = _setup(tmp_path, max_seq_len=2048)
    doc = f.config_document(tmp_path / "data", tmp_path / "run2", num_epochs=1, eval_every_steps=6, save_every_steps=6)
    doc["data"].update(task=["detection", "patch"], reply={"detection": "messages", "patch": "messages"}, max_seq_len=2048)
    config = load_config(f.write_config(tmp_path / "c2.yaml", doc))
    run = train(config, model_loader=f.tiny_loader, log=lambda _: None)
    assert run["status"] == "completed"
    assert run["composition"] == {"detection": {"train": 36, "validation": 12}, "patch": {"train": 12, "validation": 4}}
    last = run["evaluations"][-1]
    assert set(last["validation_loss_by_task"]) == {"detection", "patch"}
