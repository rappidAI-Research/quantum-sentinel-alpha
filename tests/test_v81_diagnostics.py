import hashlib
import json

import pytest

from sentinel.eval import v81_cases as cases, v81_evidence, v81_repair as repair
from sentinel.eval.checkpoint import EvalCheckpoint, canonical_sha256
from sentinel.eval.v81_diagnostics import check_contrast


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_repeated_ess_id(tmp_path, monkeypatch):
    from sentinel.ess import ess1
    from sentinel.eval import garden_v8_eval as ev

    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "load_labels", lambda: {})
    monkeypatch.setattr(ev, "load_inputs", lambda c: [])
    monkeypatch.setattr(ess1, "DATA", tmp_path)
    monkeypatch.setattr(ess1, "load_labels", lambda: {"id": dict(family_id="f", decision="abstain", language="go")})
    monkeypatch.setattr(ess1, "load_inputs", lambda c: [dict(item_id="id", code="x", context=c)])
    monkeypatch.setattr(cases, "MATRIX", tmp_path / "matrix")
    monkeypatch.setattr(cases, "MATRIX_MANIFEST", tmp_path / "meta")
    out = tmp_path / "ess" / "arm"
    sha = write(tmp_path / "inputs_manifest.json", {})
    write(out / "run.json", dict(inputs_manifest_sha256=sha))
    for i, c in enumerate(cases.CONDITIONS):
        write(out / f"{c}.jsonl", dict(item_id="id", condition=c, decision="abstain",
                                       logprob=dict(finding=-i, no_finding=0, abstain=0)))
    write(out / "run.json", dict(inputs_manifest_sha256=sha, arm="arm"))
    collected = []
    assert cases.export(("arm",), collect=collected)["rows"] == len(collected) == 4
    assert not cases.MATRIX.exists() and not cases.MATRIX_MANIFEST.exists()
    assert cases.export(("arm",))["rows"] == 4
    rows = cases.load_matrix(cases.MATRIX, cases.MATRIX_MANIFEST)
    assert [(r["condition"], r["arms"]["arm"]["finding_score"]) for r in rows] == [
        (c, -i) for i, c in enumerate(cases.CONDITIONS)]
    path = out / "D_oracle_context.jsonl"
    path.write_text((path.read_text() + "\n") * 2)
    with pytest.raises(ValueError):
        cases.export(("arm",))


@pytest.mark.parametrize("damage", ["tail", "hash", "id", "index", "manifest", "missing"])
def test_checkpoint_archive(tmp_path, monkeypatch, damage):
    plan = dict(stage="v8", arms={"a": {}}, stage_plan_sha256="plan")
    write(tmp_path / "arm-plans/a.json", plan)
    result = {"arms": {"a": {"patch": {"cases": 1, "applies_rate": 1.0}}}}
    write(tmp_path / "shareable.json", dict(result=result, result_sha256=canonical_sha256(result), binding_sha256="plan"))
    cp = EvalCheckpoint(tmp_path / "a/patch.checkpoint")
    cp.open(dict(binding=canonical_sha256(plan), arm="a", stage="patch"), [{"case_id": "p"}], {})
    cp.append(0, dict(case_id="p", output="PRIVATE", score=dict(case_id="p", well_formed=True, applies=True,
                      syntax_ok=True, touches_span=True, exact_match=False, normalized_match=False)))
    monkeypatch.setattr(cases, "Q_MATRIX", tmp_path / "q")
    monkeypatch.setattr(cases, "Q_MANIFEST", tmp_path / "meta")
    before = cp.manifest_path.read_bytes()
    collected = []
    cases.export_q({"v8": tmp_path}, collect=collected)
    assert len(collected) == 1 and not cases.Q_MATRIX.exists() and not cases.Q_MANIFEST.exists()
    assert cases.export_q({"v8": tmp_path})["verified_patch_counts"] == {"v8:a": 1}
    assert "PRIVATE" not in cases.Q_MATRIX.read_text() and cp.manifest_path.read_bytes() == before
    row = json.loads(cp.cases_path.read_bytes())
    if damage == "manifest":
        write(cp.manifest_path, {**json.loads(before), "fingerprint_sha256": "wrong"})
    elif damage == "tail":
        cp.cases_path.write_bytes(cp.cases_path.read_bytes()[:-1])
    elif damage == "missing":
        cp.cases_path.write_bytes(b"")
    else:
        row[{"hash": "sha256", "id": "case_id", "index": "index"}[damage]] = "wrong"
        cp.cases_path.write_text(json.dumps(row) + "\n")
    raw = cp.cases_path.read_bytes()
    with pytest.raises(ValueError):
        cases.export_q({"v8": tmp_path})
    assert cp.cases_path.read_bytes() == raw


def test_bad_contrast():
    with pytest.raises(ValueError):
        check_contrast([dict(metric="auc", estimate=.1, ci95=[-.2, .2])], {"auc": .6}, {"auc": .6}, {"auc"})


def test_receipts(tmp_path):
    metrics = dict(auc=.8, fpr=.1, recall=.5, strict_recall=.2, abstention=.3)
    retention = {s: {a: metrics for a in repair.ARMS} for s in repair.SETS}
    manifest = dict(cases={}, retention_sha256=write(tmp_path / "retention.json", retention))
    log = hashlib.sha256(b"log").hexdigest()
    (tmp_path / f"{log}.log").write_bytes(b"log")

    def receipt(row):
        sha = canonical_sha256(row)
        (tmp_path / f"{sha}.json").write_text(json.dumps(row, sort_keys=True, separators=(",", ":")))
        return sha

    for i in range(92):
        spec = manifest["cases"][str(i)] = dict(suite=log, environment=log, receipts={})
        for role, number in zip((*repair.ARMS, "original", "corrected"), (34, 65, 66, 92, 92)):
            status = "pass" if i < number else "blocked"
            row = dict(case=str(i), role=role, suite=log, environment=log, artifact=canonical_sha256(role), log=log,
                       applies=i < number, syntax=i < number, functional=status,
                       property="fail" if role == "original" else status)
            spec["receipts"][role] = receipt(row)
    path = tmp_path / "manifest.json"
    digest = write(path, manifest)
    assert v81_evidence.evaluate(tmp_path, digest)["decision"] == "consistency check only"
    refs = {arm: {str(i): (i < n, i < n) for i in range(92)}
            for arm, n in zip((repair.CONTROL, repair.Q1), (34, 65))}
    assert all(v81_evidence.evaluate(tmp_path, digest, references=refs)["gates"].values())
    refs[repair.Q1]["0"] = (True, False)
    with pytest.raises(ValueError, match="prerequisite"):
        v81_evidence.evaluate(tmp_path, digest, references=refs)
    spec["receipts"]["corrected"] = receipt({**row, "artifact": canonical_sha256("original")})
    with pytest.raises(ValueError, match="contradictory"):
        v81_evidence.evaluate(tmp_path, write(path, manifest))
    spec["receipts"]["corrected"] = receipt({**row, "property": "fail"})
    with pytest.raises(ValueError, match="controls"):
        v81_evidence.evaluate(tmp_path, write(path, manifest))
    (tmp_path / f"{log}.log").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="log"):
        v81_evidence.evaluate(tmp_path, write(path, manifest))


def test_historical_rejects_collapsed_matrix(monkeypatch):
    monkeypatch.setattr(cases, "export", lambda: {"rows": 406})
    with pytest.raises(ValueError, match="condition matrix"):
        cases.historical()
