"""Clean-checkout regressions for metadata-only eligibility and sizing."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden import supervision
from sentinel.garden.v81 import cohorts, membership, repair
from sentinel.garden.v81 import cohorts_v2 as v2
from sentinel.train import data
from sentinel.train import v81_preflight as pf
from sentinel.train import v81_smoke as smoke

FILES = ("v8/families.jsonl", "v8/export_manifest.json", "v81/families.json", "v81/export_manifest.json",
         "v81/intake/second_wave/discovered.json", "v81/intake/second_wave/candidates.json")


@pytest.fixture
def metadata(tmp_path):
    for name in FILES:
        path = Path("data/garden") / name
        (tmp_path / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(PROJECT_ROOT / path, tmp_path / path)
    return tmp_path


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("kind", ["missing", "incomplete", "tampered"])
def test_no_fallback_to_partial_metadata(metadata, name, kind):
    path = metadata / "data/garden" / name
    raw = path.read_bytes()
    if kind == "missing":
        path.unlink()
    elif kind == "incomplete":
        path.write_bytes(raw[:-100])
    else:
        path.write_bytes(raw.replace(b"gv8", b"xx8", 1) + b" ")
    with pytest.raises(SystemExit, match="cannot verify Beta-2"):
        membership.training_index(metadata)


def test_wrong_repo_and_optional_cache(metadata, monkeypatch):
    index = membership.training_index(metadata)
    assert len(index) == 887 and len(set(index.values())) == 621
    fid = "gv81-rt-01f39813c9edad62"
    path = metadata / f"runs/garden_v81/intake/families/{fid}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"family_id": fid, "repository_key": "wrong/repo"}))
    with pytest.raises(SystemExit, match="conflicts"):
        membership.training_index(metadata)
    path.unlink()
    discovery = metadata / "data/garden/v81/intake/second_wave/discovered.json"
    d = json.loads(discovery.read_bytes())
    d["candidates"].pop()
    discovery.write_text(json.dumps(d))
    monkeypatch.setattr(membership, "DISCOVERY", hashlib.sha256(discovery.read_bytes()).hexdigest())
    with pytest.raises(SystemExit, match="join"):
        membership.training_index(metadata)


@pytest.mark.parametrize("bad", [[0], [-1], [True], [.2, .5], [1.0], [float("nan")]])
def test_fractional_occupancy_is_not_a_sample(bad):
    with pytest.raises(ValueError):
        cohorts.cohort_power({"x": bad})


@pytest.mark.parametrize("rho", [-.01, float("nan"), 1.01])
def test_bad_icc(rho):
    with pytest.raises(ValueError):
        cohorts.design_effect([1], rho)


def test_deff_against_explicit_covariance():
    subjects = list("aabccccddd")
    previous = 0
    for rho in (0, .05, .1, .2, 1):
        deff = cohorts.design_effect([2, 1, 4, 3], rho)
        variance = sum(1 if i == j else rho * (x == y) for i, x in enumerate(subjects)
                       for j, y in enumerate(subjects)) / len(subjects)
        assert deff == pytest.approx(variance)
        assert deff >= max(1, previous)
        previous = deff


def test_transitive_dedup_precedes_roles():
    pool = [{"candidate_id": str(i), "advisory": a, "aliases": [b], "commits": [c]}
            for i, (a, b, c) in enumerate([("A", "B", "1"), ("C", "b", "2"), ("D", "C", "3"),
                                           ("E", "F", "3"), ("G", "H", "4")])]
    kept = v2.canonical_candidates(pool)
    assert len(kept) == 2 and kept == v2.canonical_candidates(list(reversed(pool)))


def test_projection_reproducibility_and_bounds(monkeypatch):
    from sentinel.garden.v81 import cohort_build as cb

    rows = [{"repository_key": "a/b", "cohort": k} for k in ("c1_ext", "c2_ext") for _ in range(500)]
    monkeypatch.setattr(v2, "eligible_candidates", lambda: rows)
    monkeypatch.setattr(cb, "approvals", lambda: ({"a/b": {}}, set()))
    full = v2.projection(1, draws=15)
    assert full == v2.projection(1, draws=15)
    for result in full["scenarios"].values():
        assert result["expected_confirmation_families"] == result["calibration_negatives"] == 24
        assert result["repositories"] == 1
        assert result["effective_families_icc_0.10"] == pytest.approx(24 / 3.3, abs=.005)
    empty = v2.projection(0, draws=5)["scenarios"]["approved_now"]
    assert empty["repositories"] == 0 and empty["mde_80_icc_0.10"] is None
    with pytest.raises(ValueError):
        v2.projection(1.02)


def test_committed_simulation_has_no_optimistic_inflation():
    doc = json.loads((v2.DATA / "projection.json").read_bytes())
    assert len(v2.eligible_candidates()) == doc["eligible_candidates"]
    for row in doc["scenarios"].values():
        assert row["repositories"] <= row["expected_confirmation_families"]
        assert row["effective_families_icc_0.10"] <= row["expected_confirmation_families"]
        assert row["mde_80_icc_0.10"] >= row["mde_80_icc_0.00"]


def test_rounding_cannot_unlock_power():
    # 438 independent families fall just short of the target although the displayed MDE rounds to .0300.
    c = {"by_cohort": {"one": {"cluster_sizes": [1] * 438}}}
    assert not cohorts.power_gates(c, {})["gates"]["minimum_detectable_effect"]["passed"]


def test_repair_manifest_rebuild():
    index = repair.verify_index()
    assert index["eligible"] == 594 and index["considered"] == 734
    assert len(index["patch_example_sha256"]) == index["eligible"]


def test_repair_export_refuses_wrong_rendering(monkeypatch, tmp_path):
    example = {"record_id": "id", "task": "patch", "messages": []}
    index = {"patch_example_sha256": {"id": supervision.canonical_sha256(example)}}
    monkeypatch.setattr(repair, "verify_index", lambda: index)
    monkeypatch.setattr(repair, "PRIVATE", tmp_path)

    def fake(config, tasks, retain_records):
        assert config == repair.CONFIG and retain_records and "patch" in tasks
        return SimpleNamespace(train=[example, {"task": "detection"}],
                               verified_records=SimpleNamespace(manifest_sha256=repair.V6))

    monkeypatch.setattr(data, "load_training_data", fake)
    first = repair.materialize()
    assert first["records"] == 1 and repair.materialize() == first
    example["messages"].append({})
    with pytest.raises(ValueError, match="differs"):
        repair.materialize()


def test_no_reference_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "REFERENCE", tmp_path / "host.json")
    monkeypatch.setattr(pf, "run", lambda *a, **k: {"checks": {}, "ready": False})
    assert pf.main(["--freeze-reference", "--gpu", "--smoke"]) == 1
    assert not pf.REFERENCE.exists()


def test_smoke_preflight_never_unlocks_d1(monkeypatch):
    arm = smoke.ARMS["qwen"]
    monkeypatch.setattr(cohorts, "STUDY_PLAN", Path("/nonexistent"))
    assert f"{arm}:study_plan" not in pf.run([arm], smoke=True)["checks"]
    assert f"{arm}:study_plan" in pf.run([arm])["critical_failures"]


def test_aws_smoke_preflight_cli(tmp_path):
    import os
    result = tmp_path / "preflight.json"
    proc = subprocess.run(["bash", "scripts/garden_v8_aws.sh", "v81-preflight", "--smoke", "--json", str(result)],
                          cwd=PROJECT_ROOT, check=False, env={**os.environ, "GARDEN_V8_PYTHON": sys.executable}, capture_output=True)
    assert proc.returncode in (0, 1)
    doc = json.loads(result.read_bytes())
    assert doc["purpose"] == "scratch_smoke"
    assert all(f"{arm}:config" in doc["checks"] for arm in smoke.ARMS.values())


def test_vendor_mode_keeps_offline_container(tmp_path, monkeypatch):
    from sentinel.garden.v8 import regress
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor/modules.txt").touch()
    assert regress.prefetch_go(tmp_path, ".")["vendored"]
    monkeypatch.setattr(regress, "probe", lambda path: None)
    commands = []

    def record(args, **kwargs):
        commands.append(args)
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(regress.subprocess, "run", record)
    regress.run_go_tests(tmp_path, ".", {".": ["TestExample"]})
    cmd, = commands
    assert {"GOWORK=off", "GOFLAGS=-mod=vendor", "GOPROXY=off", "--cap-drop", "ALL",
            "--network", "none", regress.GO_IMAGE} <= set(cmd)


@pytest.mark.parametrize("error", ["", "wrong_test", "skipped", "api", "timeout", "truncated", "environment"])
def test_vitest_needs_same_passing_assertion(error):
    from sentinel.garden.v8.regress import vitest_evidence

    def run(fail):
        status = "failed" if fail else "skipped" if error == "skipped" else "passed"
        test = {"fullName": "different" if error == "wrong_test" and fail else "example", "status": status,
                "failureMessages": ["AssertionError: " + ("is not a function" if error == "api" else "expected 2")]}
        doc = {"testResults": [{"name": "/tmp/w/a.test.ts", "assertionResults": [test]}],
               "numPassedTests": int(status == "passed"), "numFailedTests": int(fail), "numTotalTests": 1}
        return {"tests": ["a.test.ts"], "exit_code": int(fail), "timed_out": error == "timeout",
                "output_tail": "{" if error == "truncated" else json.dumps(doc),
                "analysis": {"environment_markers": ["error"] if error == "environment" else []}}
    result = vitest_evidence(run(True), run(False))
    assert result["status"] == ("incomplete" if error else "verified_property_difference")


def test_repair_screen_cannot_pass_on_applicability_alone():
    from sentinel.eval import v81_repair as r
    rows = []
    for i in range(92):
        case = {"id": str(i)}
        for arm, n in zip(r.ARMS, (34, 65, 92)):
            case[arm] = {"applies": i < n, "syntax": i < n, "functional": i < n, "property": i < 12}
        rows.append(case)
    outcomes = {"cases": rows, "retention": {name: {
        arm: {"auc": .7, "recall": .3, "fpr": .1, "abstention": .7, "strict_recall": .1} for arm in r.ARMS} for name in r.SETS}}
    assert r.screen(outcomes)["decision"] == "stop"
    for case in rows:
        case[r.CANDIDATE]["property"] = True
    assert all(r.screen(outcomes)["gates"].values())
    outcomes["retention"]["ess"][r.CANDIDATE]["fpr"] = .13
    assert r.screen(outcomes)["decision"] == "stop"
    rows[0][r.CONTROL]["functional"] = None
    with pytest.raises(ValueError):
        r.screen(outcomes)
