"""Garden v8.1 end-to-end on CPU: cohort build -> frozen-plan binding -> unsealing -> verified loaders -> stored arm
scores -> the D1 report; plus corruption of each artifact on that path (fail closed)."""
import hashlib
import json
import random

import pytest

from sentinel.eval import garden_v8_eval as g
from sentinel.garden.v81 import cohort_build as cb
from sentinel.garden.v81 import cohorts
from tests.test_v81_cohort_build import _family, _pool  # noqa: F401 - shared fixtures


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    for name, path in (("RUNS", tmp_path / "runs"), ("BUILD", tmp_path / "build.json"),
                       ("CALIBRATION_MANIFEST", tmp_path / "calibration_manifest.json"), ("POOL", tmp_path / "pool.json")):
        monkeypatch.setattr(cb, name, path)
    (tmp_path / "pool.json").write_text("{}")
    monkeypatch.setattr(cohorts, "STUDY_PLAN", tmp_path / "study_plan.json")
    monkeypatch.setattr(g, "ROOT", tmp_path / "eval")
    monkeypatch.setattr(cb, "reference_shingles", lambda: [])
    from sentinel.garden.v8 import factory
    monkeypatch.setattr(factory, "_cwe_names", lambda: {})
    pool = _pool(6, 10)
    monkeypatch.setattr(cb, "pool", lambda osv_dir=None, replay=False: pool)
    monkeypatch.setattr(cb, "approvals", lambda: ({f"o/r{i}": {} for i in range(6)}, set()))
    ids = {c["candidate_id"]: i for i, c in enumerate(pool, 1)}
    monkeypatch.setattr(cb, "build_candidate", lambda c, role, e, n, *rest: _family(c["candidate_id"], c["repository_key"], ids[c["candidate_id"]]))
    cb.build(replay=True)
    plan = {"arms": [{"name": n} for n in ("d1_qwen_v8_control_s2", "d1_qwen_v81_control_s1234", "d1_qwen_v81_control_s2")],
            "cohort_build_sha256": hashlib.sha256(cb.BUILD.read_bytes()).hexdigest()}
    (tmp_path / "study_plan.json").write_text(json.dumps(plan))
    members = [c["candidate_id"] for c in pool if cohorts.role_of(c["candidate_id"]) == "confirmation"]
    monkeypatch.setattr(cohorts, "unseal", lambda keys: members)  # the real unseal gates are tested in test_v81_cohort_seal
    monkeypatch.setattr(cohorts, "load_seal", lambda *a, **k: {"confirmation_commitments": sorted(cohorts.commitment(m) for m in members)})
    return tmp_path


def _score(cases, arm, shift, labels, items):
    out = g.ROOT / cases / arm
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text("{}")
    rng = random.Random(hash((cases, arm)) % 10_000)
    for condition in g.CONDITIONS:
        rows = []
        for item in items[condition]:
            label = labels[item["item_id"]]
            mean = (1.0 + shift) if label["decision"] == "finding" else 0.0
            rows.append({"item_id": item["item_id"], "logprob": {"finding": mean + rng.gauss(0, 0.7), "no_finding": 0.0, "abstain": -4.0}})
        (out / f"{condition}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_build_unseal_evaluate_report(pipeline):
    out = cb.materialize_confirmation(replay=True)
    assert "materialized" in out["confirmation"]
    shifts = {"qwen_v8_control": 0.0, "v81_d1_qwen_v8_control_s2": 0.0,
              "v81_d1_qwen_v81_control_s1234": 3.0, "v81_d1_qwen_v81_control_s2": 3.0}
    for cases, (version, role) in g.COHORT_CASES.items():
        if version != "v1":
            continue
        labels = g.load_cohort_labels(role)
        items = {c: g.load_cohort_inputs(role, c) for c in g.CONDITIONS}
        for arm, shift in shifts.items():
            _score(cases, arm, shift, labels, items)
    report = g.d1_report(reps=200)
    assert report["result"] == "success" and report["primary"]["resampling_unit"] == "cluster"
    assert report["primary"]["families"] == json.loads(cb.BUILD.read_text())["confirmation"]["families"]


def test_corruption_anywhere_on_the_path_fails_closed(pipeline):
    cb.materialize_confirmation(replay=True)
    labels = cb.RUNS / "confirmation" / "labels.jsonl"
    original = labels.read_text()
    labels.write_text(original.replace('"finding"', '"no_finding"', 1))  # a flipped label
    with pytest.raises(ValueError, match="labels differ"):
        g.load_cohort_inputs("confirmation", "B_context")
    labels.write_text(original)
    build = json.loads(cb.BUILD.read_text())
    build["confirmation"]["families"] += 1  # an edited committed build
    cb.BUILD.write_text(json.dumps(build, indent=1, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="not the one the frozen study plan binds"):
        g.load_cohort_inputs("confirmation", "B_context")
    with pytest.raises(SystemExit, match="differ from the committed commitment"):
        cb.materialize_confirmation(replay=True)


def test_an_incomplete_arm_is_never_reported_partially(pipeline):
    cb.materialize_confirmation(replay=True)
    labels = g.load_cohort_labels("confirmation")
    items = {c: g.load_cohort_inputs("confirmation", c) for c in g.CONDITIONS}
    _score("c_confirmation", "qwen_v8_control", 0.0, labels, items)
    path = g.ROOT / "c_confirmation" / "qwen_v8_control" / "B_context.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))  # one item missing
    assert g.cohort_rows("c_confirmation", "qwen_v8_control", "B_context") is None
    assert g.d1_report(reps=10)["status"] == "incomplete"
