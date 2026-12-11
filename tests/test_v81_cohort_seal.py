"""Garden v8.1 cohort sealing: fail-closed loading, tamper detection, artifact-bound and single-use unsealing,
and the keyed (v2) variant. CPU only, synthetic seals in tmp_path; the committed seal is checked read-only."""
import hashlib
import json

import pytest

from sentinel.garden.v81 import cohorts as c


@pytest.fixture()
def sealed(tmp_path):
    path, lock = tmp_path / "seal.json", tmp_path / "lock.json"
    keys = {"repo_disjoint": [f"Go:GHSA-{i}" for i in range(60)], "temporal": [f"npm:GHSA-{i}" for i in range(60)]}
    c.seal(keys, path=path)
    c.write_lock(path, lock)
    members = sorted(k for v in keys.values() for k in v if c.role_of(k) == "confirmation")
    return path, lock, members, keys


def test_membership_and_frozen_reseal(sealed):
    path, lock, members, keys = sealed
    assert members and all(c.is_sealed(k, path, lock) for k in members)
    assert not c.is_sealed("npm:GHSA-not-a-member", path, lock)
    with pytest.raises(ValueError, match="frozen"):
        c.seal({"repo_disjoint": keys["repo_disjoint"][:10]}, path=path)


@pytest.mark.parametrize("defect", ["missing_seal", "missing_lock", "tampered", "malformed", "bad_commitment",
                                    "unsorted", "calibration_is_member", "empty"])
def test_every_defect_fails_closed(sealed, defect):
    path, lock, members, _ = sealed
    doc = json.loads(path.read_text())
    if defect == "missing_seal":
        path.unlink()
    elif defect == "missing_lock":
        lock.unlink()
    elif defect == "tampered":
        doc["confirmation_commitments"] = doc["confirmation_commitments"][1:]
        path.write_text(json.dumps(doc))
    else:
        if defect == "malformed":
            raw = "{not json"
        else:
            if defect == "bad_commitment":
                doc["confirmation_commitments"][0] = "xyz"
            elif defect == "unsorted":
                doc["confirmation_commitments"] = list(reversed(doc["confirmation_commitments"]))
            elif defect == "calibration_is_member":
                doc["cohorts"]["temporal"]["calibration"].append(members[0])
            elif defect == "empty":
                doc["confirmation_commitments"] = []
            raw = json.dumps(doc)
        path.write_text(raw)
        c.write_lock(path, lock)  # even a consistent lock does not legitimize a malformed document
    with pytest.raises(c.SealError):
        c.is_sealed(members[0], path, lock)


def _plan(tmp_path, steps=842, config="c" * 64, manifest="m" * 64):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"arms": [{"name": "d1_v81_s1234", "output_dir": "runs/train/arm",
                                          "config_sha256": config, "export_manifest_sha256": manifest,
                                          "total_steps": steps}]}))
    return plan


def _run(tmp_path, status="completed", step=842, total=842, config="c" * 64, manifest="m" * 64):
    run = tmp_path / "runs/train/arm/run.json"
    run.parent.mkdir(parents=True, exist_ok=True)
    run.write_text(json.dumps({"status": status, "state": {"step": step}, "config": {"sha256": config},
                               "data": {"garden_v8": {"total_steps": total, "export_manifest_sha256": manifest}}}))


@pytest.mark.parametrize("run_kwargs, ok", [({}, True), ({"status": "running"}, False), ({"step": 700}, False),
                                             ({"config": "d" * 64}, False), ({"manifest": "n" * 64}, False),
                                             (None, False)])
def test_unseal_requires_approval_and_completed_bound_training(sealed, tmp_path, monkeypatch, run_kwargs, ok):
    path, lock, members, _ = sealed
    plan = _plan(tmp_path)
    if run_kwargs is not None:
        _run(tmp_path, **run_kwargs)
    ledger = tmp_path / "ledger.json"
    monkeypatch.delenv(c.UNSEAL, raising=False)
    with pytest.raises(SystemExit):
        c.unseal(members, path=path, lock=lock, plan_path=plan, ledger=ledger, root=tmp_path)
    monkeypatch.setenv(c.UNSEAL, "1")
    if ok:
        assert c.unseal(members + ["npm:other"], path=path, lock=lock, plan_path=plan, ledger=ledger, root=tmp_path) == members
    else:
        with pytest.raises(c.SealError):
            c.unseal(members, path=path, lock=lock, plan_path=plan, ledger=ledger, root=tmp_path)
        assert not ledger.exists()


def test_unseal_is_single_use_per_cohort_version(sealed, tmp_path, monkeypatch):
    path, lock, members, _ = sealed
    monkeypatch.setenv(c.UNSEAL, "1")
    _run(tmp_path)
    ledger = tmp_path / "ledger.json"
    plan = _plan(tmp_path)
    c.unseal(members, path=path, lock=lock, plan_path=plan, ledger=ledger, root=tmp_path)
    c.unseal(members, path=path, lock=lock, plan_path=plan, ledger=ledger, root=tmp_path)  # same plan: allowed
    second = tmp_path / "plan2.json"
    second.write_text(json.dumps({**json.loads(plan.read_text()), "note": "D2"}))
    with pytest.raises(SystemExit, match="already unsealed"):
        c.unseal(members, path=path, lock=lock, plan_path=second, ledger=ledger, root=tmp_path)


def test_keyed_seal_is_not_derivable_without_the_key():
    a, b = b"owner-key-1" * 3, b"owner-key-2" * 3
    keys = [f"npm:GHSA-{i}" for i in range(2000)]
    roles_a = [c.keyed_role(a, k) for k in keys]
    assert roles_a != [c.keyed_role(b, k) for k in keys]
    assert abs(roles_a.count("confirmation") / len(keys) - c.PARTITION["confirmation"]) < 0.04
    assert c.keyed_commitment(a, keys[0]) != hashlib.sha256(f"gv81-sealed:{keys[0]}".encode()).hexdigest()


def test_committed_seal_verifies_against_its_lock():
    doc = c.load_seal()
    assert len(doc["confirmation_commitments"]) == 705 and doc["salt_id"] == c.SALT
