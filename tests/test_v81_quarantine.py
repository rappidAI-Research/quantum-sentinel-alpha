import json

import pytest

from sentinel.garden.v81 import quarantine as q
from sentinel.train import garden_v8, v81_preflight
from sentinel.train.config import GARDEN_V81_CONFIGS
from tests.test_garden_v8_train import write_export


def test_frozen_policy():
    doc, frozen = q.policy()
    assert doc["expected_groups"] == [[821, 7189], [1109, 8041], [1111, 8043]]
    assert doc["training_approved"] is False
    assert len(set(frozen["records"].values())) == 8824
    assert all(rid + ":semantic" in frozen["records"] for rid in frozen["records"]
               if not rid.endswith(":semantic"))


def fixture():
    parts = {"train": [], "validation": []}
    for n, (family, prompt, decision) in enumerate([
        ("a", "one", "finding"), ("b", "two", "finding"), ("b", "three", "abstain"),
        ("c", "one", "no_finding"), ("d", "two", "no_finding"), ("d", "three", "finding"),
        ("a", "four", "no_finding"), ("e", "five", "finding")
    ]):
        split = "validation" if family == "e" else "train"
        target = json.dumps({"decision": decision, "cwe": "fixture"})
        for sem in (False, True):
            parts[split].append(dict(record_id=f"{family}:{n}" + (":semantic" if sem else ""),
                task="semantic" if sem else "detection", family_id=family, split=split,
                pair_id="pair" if n in (0, 6) and not sem else None,
                decision=None if sem else decision, control_target=None if sem else target,
                messages=[dict(role="system", content="toy"), dict(role="user", content=prompt),
                          dict(role="assistant", content=target)],
                tier="A", language="python", weight=1, source="fixture", variant="test"))
    return parts


def setup_export(tmp_path, monkeypatch, parts):
    root = tmp_path / "runs/garden_v81/export"
    path = write_export(root, parts["train"], parts["validation"])
    register = {"train": list("abcd"), "train_new": list("cd"), "validation": ["e"]}
    (root / "families.json").write_text(json.dumps(register))
    import hashlib
    for attr, file in (("BETA2", path), ("REGISTER", root / "families.json")):
        monkeypatch.setattr(q.membership, attr, hashlib.sha256(file.read_bytes()).hexdigest())
    monkeypatch.setattr(q, "DATA", root)
    monkeypatch.setattr(q, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(q, "policy", lambda: ({"expected_groups": [[1, 7], [3, 9], [5, 11]],
        "train_sha256": json.loads(path.read_bytes())["files"]["train.jsonl"]["sha256"]}, json.loads(path.read_bytes())))
    return root


def test_symmetric_read_only_audit(tmp_path, monkeypatch):
    root = setup_export(tmp_path, monkeypatch, fixture())
    before = {p: p.read_bytes() for p in root.iterdir()}
    result = q.audit()
    assert result == q.audit()
    assert result["excluded"] == 6 and result["remaining_detection"] == 1
    assert result["semantic_conflicts_outside_scope"] == 3
    assert result["validation_detection"] == result["retained_pair_partners"] == 1
    assert not result["training_approved"]
    assert before == {p: p.read_bytes() for p in root.iterdir()}
    (root / "train.jsonl").write_bytes(b"bad")
    with pytest.raises(garden_v8.ExportError, match="frozen"):
        q.audit()


@pytest.mark.parametrize("defect", ["position", "sibling", "cross_split", "excluded_overlap", "extra", "system"])
def test_no_partial_or_inconsistent_exclusion(tmp_path, monkeypatch, defect):
    parts = fixture()
    train = parts["train"]
    if defect == "position":
        train[:4] = train[2:4] + train[:2]
    elif defect == "sibling":
        train[1]["messages"][-1]["content"] = '{"decision":"abstain"}'
    elif defect == "cross_split":
        parts["validation"][0]["messages"][1]["content"] = "four"
    elif defect == "excluded_overlap":
        # A third member in validation would disappear from conflict checks after exclusion.
        parts["validation"][0]["messages"][1]["content"] = "one"
    elif defect == "extra":
        train[12]["messages"][1]["content"] = "one"
    else:
        train[0]["messages"][0]["content"] = "other"
    setup_export(tmp_path, monkeypatch, parts)
    with pytest.raises(ValueError, match="conflict|sibling"):
        q.audit()


def test_original_plan_stays_blocked(monkeypatch):
    arm = "d2_ornith_v81_control_s1234"
    monkeypatch.setattr(garden_v8, "load_export", lambda *args: {})
    monkeypatch.setattr(q, "audit", lambda: {"excluded": 6})
    assert v81_preflight.check_export(arm)["status"] == "fail"
    monkeypatch.setenv(garden_v8.V81_APPROVAL, "1")
    with pytest.raises(SystemExit, match="quarantine"):
        garden_v8.main(["train", "--config", str(GARDEN_V81_CONFIGS[arm])])


def test_bound_training_and_resume_cannot_use_original_export(monkeypatch):
    from types import SimpleNamespace
    from sentinel.train import trainer
    from sentinel.train.config import load_train_config

    arm = "d2_ornith_v81_control_s1234"
    config = load_train_config(GARDEN_V81_CONFIGS[arm])
    data = SimpleNamespace(garden_v8={"arm": arm, "export_manifest_sha256": q.membership.BETA2},
                           readiness_sha256="fixture", encoding_digests={"train": "fixture"})
    monkeypatch.setenv(garden_v8.V81_APPROVAL, "1")
    for resume in (True, False):
        with pytest.raises(ValueError, match="quarantine"):
            trainer.train(config, data, resume=resume)
