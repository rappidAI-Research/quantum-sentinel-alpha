"""Garden v8.1 cohort version 2: keyed (owner-held) partition with real access separation, the evaluation
reservation against training, and the statistical gates of the study-plan freeze."""
import hashlib
import json
import os

import pytest

from sentinel.garden.v81 import cohort_build as cb
from sentinel.garden.v81 import cohorts, cohorts_v2 as v2
from tests.test_v81_cohort_build import _family, _pool


@pytest.fixture
def keyed(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    data.mkdir()
    for name, path in (("DATA", data), ("POOL", data / "pool.json"), ("SEAL", data / "sealed_commitments.json"),
                       ("LOCK", data / "seal_lock.json"), ("BUILD", data / "build.json"), ("RUNS", runs),
                       ("RESERVATION", data / "reservation.json"), ("UNSEAL_LEDGER", runs / "unseal_ledger.json")):
        monkeypatch.setattr(v2, name, path)
    pool = [{**c, "cohort": "c3_reserved"} for c in _pool(8, 4)]
    (data / "pool.json").write_text(json.dumps({"candidates": pool, "reserved_repositories": sorted({c["repository_key"] for c in pool})}))
    # Isolate pool selection and owner receipts from tests of the cryptographic seal.
    monkeypatch.setattr(v2, "eligible_candidates", lambda: v2.canonical_candidates(pool))
    monkeypatch.setattr(v2, "decision_binding", lambda: {"test-only": "fixture"})
    key_dir = tmp_path / "secret"
    key_dir.mkdir()
    monkeypatch.setattr(v2, "PROJECT_ROOT", tmp_path / "repo")
    v2.keygen(key_dir / "key")
    return {"data": data, "pool": pool, "key": v2.load_key(key_dir / "key"), "key_dir": key_dir}


def test_the_key_stays_outside_the_repository_and_private(tmp_path, monkeypatch):
    monkeypatch.setattr(v2, "PROJECT_ROOT", tmp_path)
    with pytest.raises(SystemExit, match="outside the repository"):
        v2.keygen(tmp_path / "key")
    outside = tmp_path.parent / f"{tmp_path.name}-key"
    try:
        v2.keygen(outside)
        assert len(v2.load_key(outside)) >= v2.MIN_KEY_BYTES
        with pytest.raises(SystemExit, match="never overwritten"):
            v2.keygen(outside)
        os.chmod(outside, 0o644)
        with pytest.raises(SystemExit, match="owner only"):
            v2.load_key(outside)
        os.chmod(outside, 0o600)
        outside.write_bytes(b"short")
        with pytest.raises(SystemExit, match="at least"):
            v2.load_key(outside)
    finally:
        outside.unlink(missing_ok=True)
    monkeypatch.delenv(v2.KEY_ENV, raising=False)
    with pytest.raises(SystemExit, match=v2.KEY_ENV):
        v2.load_key()


def test_roles_depend_on_the_key_and_the_seal_lists_no_member(keyed):
    key, pool = keyed["key"], keyed["pool"]
    roles = {c["candidate_id"]: v2.role(key, c["candidate_id"]) for c in pool}
    other = {c["candidate_id"]: v2.role(b"x" * 64, c["candidate_id"]) for c in pool}
    assert set(roles.values()) == {"calibration", "confirmation"} and roles != other
    public = {c["candidate_id"]: cohorts.role_of(c["candidate_id"]) for c in pool}
    assert roles != public  # the public-salt partition says nothing about the keyed one
    v2.seal(key)
    text = (keyed["data"] / "sealed_commitments.json").read_text()
    assert not any(c["candidate_id"] in text or c["advisory"] in text for c in pool)
    doc = v2.load_seal(key)
    assert doc["key_fingerprint"] == v2.fingerprint(key)
    with pytest.raises(cohorts.SealError, match="not the key"):
        v2.load_seal(b"y" * 64)
    with pytest.raises(SystemExit, match="frozen"):
        (keyed["data"] / "pool.json").write_text(json.dumps({"candidates": pool[:-1], "reserved_repositories": []}))
        v2.seal(key)


def test_a_tampered_seal_or_pool_fails_closed(keyed):
    key = keyed["key"]
    v2.seal(key)
    seal = keyed["data"] / "sealed_commitments.json"
    seal.write_text(seal.read_text().replace('"calibration"', '"calibratioN"', 1))
    with pytest.raises(cohorts.SealError, match="differs from its lock"):
        v2.load_seal(key)


def test_the_v2_build_commits_no_identifier_of_either_role(keyed, monkeypatch):
    key, pool = keyed["key"], keyed["pool"]
    v2.seal(key)
    monkeypatch.setattr(cb, "approvals", lambda: ({c["repository_key"]: {} for c in pool}, set()))
    monkeypatch.setattr(cb, "reference_shingles", lambda: [])
    from sentinel.garden.v8 import factory
    monkeypatch.setattr(factory, "_cwe_names", lambda: {})
    ids = {c["candidate_id"]: i for i, c in enumerate(pool, 1)}
    monkeypatch.setattr(cb, "build_candidate", lambda c, role, e, n, *rest: _family(c["candidate_id"], c["repository_key"], ids[c["candidate_id"]]))
    monkeypatch.setattr(cohorts, "STUDY_PLAN", keyed["data"] / "no_plan.json")
    out = v2.build(key)
    text = (keyed["data"] / "build.json").read_text()
    assert out["calibration"]["families"] + out["confirmation"]["families"] > 0
    assert "verdicts" not in json.loads(text)["calibration"]
    assert not any(c["candidate_id"] in text or c["advisory"] in text or "o/r" in text for c in pool)
    labels = (v2.RUNS / "calibration" / "labels.jsonl").read_text()  # on the evaluation host only
    assert labels and all(json.loads(l)["item_id"].startswith("gv81k-") for l in labels.splitlines())
    manifest = (v2.RUNS / "calibration" / "manifest.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == json.loads(text)["calibration"]["manifest_sha256"]


def test_unsealing_v2_needs_approval_completed_training_and_is_single_use(keyed, monkeypatch):
    monkeypatch.delenv(cohorts.UNSEAL, raising=False)
    with pytest.raises(SystemExit, match="sealed"):
        v2.unseal(keyed["key"])
    monkeypatch.setenv(cohorts.UNSEAL, "1")
    with pytest.raises(cohorts.SealError, match="study plan"):
        v2.unseal(keyed["key"], plan_path=keyed["data"] / "missing_plan.json")


def test_the_reservation_keeps_reserved_repositories_out_of_training(keyed, tmp_path, monkeypatch):
    assert v2.reserved() == (set(), set())
    out = v2.reserve("Ich reserviere den v2-Pool für die Evaluation.")
    assert out["repositories"] == 8
    with pytest.raises(SystemExit, match="never rewritten"):
        v2.reserve("again")
    repos, ids = v2.reserved()
    from sentinel.garden.v81 import intake
    from sentinel.garden.v8 import common
    import zipfile
    osv = tmp_path / "osv"
    osv.mkdir()
    for eco, rows in (("npm", [{"id": "GHSA-new", "aliases": [], "published": "2025-01-01",
                                "references": [{"url": "https://github.com/o/r0/commit/abc123def456"}],
                                "database_specific": {"cwe_ids": ["CWE-79"]}},
                               {"id": "GHSA-ok", "aliases": [], "published": "2025-01-01",
                                "references": [{"url": "https://github.com/o/free/commit/abc123def457"}],
                                "database_specific": {"cwe_ids": ["CWE-79"]}}]), ("Go", []), ("PyPI", [])):
        with zipfile.ZipFile(osv / f"{eco}.zip", "w") as z:
            for i, r in enumerate(rows):
                z.writestr(f"{i}.json", json.dumps(r))
    monkeypatch.setattr(cohorts, "used_identifiers", lambda: {"ids": set(), "commits": set(), "repositories": set()})
    monkeypatch.setattr(intake, "approved_repositories", lambda second_wave=False: {"o/r0", "o/free"})
    monkeypatch.setattr(common, "bucket", lambda repo: "train")
    assert [r["candidate_id"] for r in intake.discover(osv)] == ["npm:GHSA-ok"]


def test_beta2_contains_no_repository_of_the_v2_pool():
    pool = json.loads(v2.POOL.read_text())
    register = json.loads((cohorts.DATA / "families.json").read_text())
    train_repos = v2.training_repositories()
    assert not train_repos & {c["repository_key"] for c in pool["candidates"]}
    assert len(register["train"]) == 887


def test_power_gates_pass_only_for_a_large_diverse_cohort():
    small = {"by_cohort": {"temporal": {"cluster_sizes": [11, 6, 6] + [1] * 39, "languages": {"go": 30, "python": 32}}},
             "items_by_decision": {"B_context:no_finding": 62}}
    gates = cohorts.power_gates(small, {"items_by_decision": {"B_context:no_finding": 22}})
    assert not gates["passed"]
    failed = {k for k, g in gates["gates"].items() if not g["passed"]}
    assert {"minimum_detectable_effect", "largest_repository_share", "repositories", "calibration_negatives"} <= failed
    big = {"by_cohort": {"c3_reserved": {"cluster_sizes": [2] * 60 + [1] * 420,
                                         "languages": {"go": 150, "python": 150, "javascript": 140, "typescript": 100}}},
           "items_by_decision": {"B_context:no_finding": 540}}
    ok = cohorts.power_gates(big, {"items_by_decision": {"B_context:no_finding": 230}})
    assert ok["passed"], {k: g for k, g in ok["gates"].items() if not g["passed"]}
    assert ok["gates"]["minimum_detectable_effect"]["value"] <= cohorts.GATE_MDE
