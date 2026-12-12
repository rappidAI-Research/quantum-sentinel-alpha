"""Garden v8.1 C1/C2 cohort builder: rights before any fetch, the A2 cap, label-blind order, deduplication, and the
sealed confirmation role (counted and committed, never written; materialized only on an identical rebuild)."""
import json

import pytest
import yaml

from sentinel.eval.prompt import PROMPT_VERSION, build_messages
from sentinel.garden.v81 import cohort_build as cb
from sentinel.garden.v81 import cohorts


def _record(fid, variant, condition, decision, code):
    case = {"language": "Python", "file": "app/x.py", "context": None, "code": code}
    target = {"decision": decision, "cwe": "CWE-22", "evidence": "e."}
    if decision == "finding":
        target.update(start_line=1, end_line=1)
    return {"record_id": f"{fid}:{variant}:{condition}", "family_id": fid, "task": "detection", "variant": variant,
            "condition": condition, "decision": decision, "language": "python", "tier": "B", "pair_id": None,
            "messages": [*build_messages(case, PROMPT_VERSION), {"role": "assistant", "content": json.dumps(target)}]}


def _family(cid, repo, n, cohort="temporal"):
    fid = f"gv81-co-{n:04d}"
    import hashlib
    words = [hashlib.sha256(f"{n}:{i}".encode()).hexdigest()[:8] for i in range(12)]
    vul = f"def f{n}(p):\n" + "".join(f"    v_{w} = p + '{w}'\n" for w in words) + "    return open('/srv/' + p).read()\n"
    fixed = vul.replace("open(", "open_safe(")
    records = [_record(fid, v, c, d, code) for c in cb.CONDITIONS
               for v, d, code in (("vulnerable", "finding", vul), ("corrected", "no_finding", fixed))]
    return {"candidate_id": cid, "family_id": fid, "status": "built", "advisories": [cid.split(":")[1]],
            "fix": f"{n:040d}", "language": "python", "repository_key": repo, "cohort": cohort,
            "rights": {"pool": "approved"}, "records": records}


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    for name, path in (("RUNS", tmp_path / "runs"), ("BUILD", tmp_path / "build.json"),
                       ("CALIBRATION_MANIFEST", tmp_path / "calibration_manifest.json"), ("POOL", tmp_path / "pool.json")):
        monkeypatch.setattr(cb, name, path)
    (tmp_path / "pool.json").write_text("{}")
    monkeypatch.setattr(cohorts, "STUDY_PLAN", tmp_path / "study_plan.json")
    monkeypatch.setattr(cb, "reference_shingles", lambda: [])
    from sentinel.garden.v8 import factory
    monkeypatch.setattr(factory, "_cwe_names", lambda: {})
    return tmp_path


def _pool(n_repos=3, per_repo=16):
    return [{"candidate_id": f"Go:GHSA-{r}-{i:03d}", "cohort": "temporal", "ecosystem": "Go", "advisory": f"GHSA-{r}-{i:03d}",
             "aliases": [], "repository_key": f"o/r{r}", "commits": [f"{r}{i:039d}"], "cwes": ["CWE-22"], "published": "2026-09-01"}
            for r in range(n_repos) for i in range(per_repo)]


def test_unapproved_and_blocked_repositories_are_never_fetched(sandbox, monkeypatch):
    pool = _pool(3, 2)
    monkeypatch.setattr(cb, "pool", lambda osv_dir=None, replay=False: pool)
    monkeypatch.setattr(cb, "approvals", lambda: ({"o/r0": {}}, {"o/r1"}))
    fetched = []

    def fake(c, role, entries, names, *rest):
        fetched.append(c["repository_key"])
        return _family(c["candidate_id"], c["repository_key"], len(fetched))
    monkeypatch.setattr(cb, "build_candidate", fake)
    out = cb.build(replay=True)
    assert set(fetched) == {"o/r0"}
    reasons = Counter_of(out)
    assert reasons["rights:owner_blocked_repository"] == 2 and reasons["rights:repository_not_owner_approved"] == 2


def Counter_of(out):
    from collections import Counter
    total = Counter()
    for by_role in out["stages"].values():
        for counts in by_role.values():
            total.update({k: v for k, v in counts.items() if k != "pool"})
    return total


def test_a2_caps_each_repository_per_cohort_and_role_in_a_label_blind_order(sandbox, monkeypatch):
    pool = _pool(2, 40)
    monkeypatch.setattr(cb, "pool", lambda osv_dir=None, replay=False: pool)
    monkeypatch.setattr(cb, "approvals", lambda: ({"o/r0": {}, "o/r1": {}}, set()))
    counter = iter(range(1, 10_000))
    monkeypatch.setattr(cb, "build_candidate", lambda c, role, e, n, *rest: _family(c["candidate_id"], c["repository_key"], next(counter)))
    out = cb.build(replay=True)
    for role in ("calibration", "confirmation"):
        sizes = out[role]["by_cohort"]["temporal"]["cluster_sizes"]
        assert sizes and max(sizes) <= cb.MAX_FAMILIES_PER_REPOSITORY
    assert Counter_of(out)["a2_cap:repository_family_cap"] > 0
    calibration = json.loads(cb.BUILD.read_text())["calibration"]["verdicts"]
    accepted = sorted((v["candidate_id"] for v in calibration if v["status"] == "accepted"), key=cb.rank_key)
    for repo in ("o/r0", "o/r1"):  # the cap keeps the first candidates of the salted order, never a label-based choice
        mine = [c["candidate_id"] for c in pool if c["repository_key"] == repo and cohorts.role_of(c["candidate_id"]) == "calibration"]
        assert [a for a in accepted if a in mine] == sorted(mine, key=cb.rank_key)[:len([a for a in accepted if a in mine])]


def test_confirmation_items_are_never_written_but_committed(sandbox, monkeypatch):
    pool = _pool(2, 6)
    monkeypatch.setattr(cb, "pool", lambda osv_dir=None, replay=False: pool)
    monkeypatch.setattr(cb, "approvals", lambda: ({"o/r0": {}, "o/r1": {}}, set()))
    ids = {c["candidate_id"]: i for i, c in enumerate(pool, 1)}
    monkeypatch.setattr(cb, "build_candidate", lambda c, role, e, n, *rest: _family(c["candidate_id"], c["repository_key"], ids[c["candidate_id"]]))
    out = cb.build(replay=True)
    written = {p.relative_to(sandbox).as_posix() for p in sandbox.rglob("*") if p.is_file()}
    assert not any("confirmation" in w for w in written)
    doc = json.loads(cb.BUILD.read_text())
    assert set(doc["confirmation"]) >= {"commitment_sha256", "families", "by_cohort", "items_by_condition"}
    assert "verdicts" not in doc["confirmation"]
    text = cb.BUILD.read_text()
    confirmation_ids = [c["candidate_id"] for c in pool if cohorts.role_of(c["candidate_id"]) == "confirmation"]
    assert confirmation_ids and not any(cid in text for cid in confirmation_ids)  # no member identifier is committed
    assert out["confirmation"]["families"] == len(confirmation_ids)
    # the calibration role is materialized and matches its manifest
    manifest = json.loads(cb.CALIBRATION_MANIFEST.read_text())
    assert manifest["families"] == out["calibration"]["families"] > 0


def test_materialization_refuses_a_different_rebuild(sandbox, monkeypatch):
    pool = _pool(1, 8)
    monkeypatch.setattr(cb, "pool", lambda osv_dir=None, replay=False: pool)
    monkeypatch.setattr(cb, "approvals", lambda: ({"o/r0": {}}, set()))
    ids = {c["candidate_id"]: i for i, c in enumerate(pool, 1)}
    monkeypatch.setattr(cb, "build_candidate", lambda c, role, e, n, *rest: _family(c["candidate_id"], c["repository_key"], ids[c["candidate_id"]]))
    cb.build(replay=True)
    assert "materialized" in cb.build(replay=True, confirmation=True)["confirmation"]
    assert (sandbox / "runs" / "confirmation" / "manifest.json").is_file()
    monkeypatch.setattr(cb, "build_candidate", lambda c, role, e, n, *rest: _family(c["candidate_id"], c["repository_key"], ids[c["candidate_id"]] + 100))
    with pytest.raises(SystemExit, match="differ from the committed commitment"):
        cb.build(replay=True, confirmation=True)


def test_confirmation_materialization_goes_through_the_seal(monkeypatch):
    monkeypatch.setattr(cb, "pool", lambda osv_dir=None, replay=False: _pool(1, 3))
    monkeypatch.delenv(cohorts.UNSEAL, raising=False)
    with pytest.raises(SystemExit, match="sealed"):
        cb.materialize_confirmation(replay=True)


def test_near_duplicates_of_training_and_of_other_cohort_families_are_rejected():
    a = {**_family("Go:GHSA-a", "o/r0", 1), "role": "calibration"}
    b = {**_family("Go:GHSA-b", "o/r1", 1), "role": "confirmation", "family_id": "gv81-co-b", "fix": "f" * 40}
    first, second = sorted([a, b], key=lambda f: cb.rank_key(f["candidate_id"]))
    verdicts = cb.qualify([a, b], [])
    assert verdicts[first["candidate_id"]]["status"] == "accepted"
    assert verdicts[second["candidate_id"]]["reason"] == "near_duplicate_of_cohort_family"
    from sentinel.garden.v81 import intake
    refs = [("train", intake._code_shingles("python", cb._vulnerable_code(a)))]
    assert cb.qualify([a], refs)["Go:GHSA-a"]["reason"] == "near_duplicate_of_training_or_development_item"


def test_approvals_merge_files_and_blocking_wins(tmp_path, monkeypatch):
    def entry(repo, decision):
        return {"repository_key": repo, "decision": decision, "license_file": "LICENSE", "license_file_sha256": "a" * 64,
                "license_spdx": "MIT"}
    files = []
    for i, entries in enumerate(([entry("o/train", "approved_for_training")],
                                 [entry("o/x", "blocked"), entry("o/y", "approved_for_training")],
                                 [entry("o/eval", "approved_for_evaluation"), entry("o/x", "approved_for_evaluation")])):
        p = tmp_path / f"a{i}.yaml"
        p.write_text(yaml.safe_dump({"repositories": entries}))
        files.append(p)
    monkeypatch.setattr(cb, "APPROVAL_FILES", tuple(files))
    approved, blocked = cb.approvals()
    assert set(approved) == {"o/train", "o/y", "o/eval"} and blocked == {"o/x"}


def test_license_file_must_be_unchanged_at_the_used_revision(tmp_path):
    (tmp_path / "LICENSE").write_text("MIT")
    import hashlib
    good = {"o/r": {"license_file": "LICENSE", "license_file_sha256": hashlib.sha256(b"MIT").hexdigest(),
                    "license_spdx": "MIT", "decision": "approved_for_evaluation"}}
    assert cb.license_rights("o/r", tmp_path, good)["pool"] == "approved"
    bad = {"o/r": {**good["o/r"], "license_file_sha256": "0" * 64}}
    assert cb.license_rights("o/r", tmp_path, bad)["reason"] == "approved_license_file_differs_at_used_revision"
    assert cb.license_rights("o/z", tmp_path, good)["reason"] == "repository_not_owner_approved"


def test_an_evaluation_only_approval_never_admits_training():
    from sentinel.garden import governance
    record = {"quality": {"status": "accepted"}, "split": "train",
              "provenance": {"code_source_id": "s", "metadata_source_ids": [], "repository_key": "o/r",
                             "license": {"files": [{"path": "LICENSE", "sha256": "a" * 64}]}}}
    approval = {"o/r": {"decision": "approved_for_evaluation", "license_file": "LICENSE", "license_file_sha256": "a" * 64}}
    status, reasons = governance.gate(record, {"s": {"role": "train", "production_approved": True}}, approval)
    assert "repository_not_approved_for_training" in reasons and status != "approved"


def test_design_effect_and_power_follow_the_cluster_structure():
    assert cohorts.design_effect([1] * 30, 0.2) == 1.0          # singletons: no clustering
    assert cohorts.design_effect([10], 0.1) == pytest.approx(1.9)
    spread = cohorts.cohort_power({"temporal": [1] * 120})
    concentrated = cohorts.cohort_power({"temporal": [12] * 10})
    for icc in ("0.05", "0.10", "0.20"):
        assert concentrated["by_icc"][icc]["mde_80"] > spread["by_icc"][icc]["mde_80"]
    assert concentrated["by_icc"]["0.00"]["mde_80"] == spread["by_icc"]["0.00"]["mde_80"]
    assert spread["by_icc"]["0.10"]["effective_families"] == 120


def test_build_yield_counts_only_processed_candidates():
    build = {"stages": {"temporal": {"calibration": {"pool": 10, "rights:repository_not_owner_approved": 4, "accepted": 3,
                                                       "dedup:x": 3},
                                     "confirmation": {"pool": 20, "a2_cap:repository_candidate_cap": 2, "accepted": 9,
                                                      "build:y": 9}}}}
    assert cohorts.build_yield(build) == pytest.approx(12 / 24)


def test_the_study_plan_is_not_frozen_while_a_precondition_is_unmet(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "BUILD", tmp_path / "build.json")
    target = tmp_path / "study_plan.json"
    with pytest.raises(SystemExit, match="no C1/C2 cohort build"):
        cohorts.freeze_study_plan(path=target)
    (tmp_path / "build.json").write_text(json.dumps({
        "a2": {"max_families_per_repository": 12}, "seal_sha256": __import__("hashlib").sha256(cohorts.SEAL.read_bytes()).hexdigest(),
        "confirmation": {"families": 120, "commitment_sha256": "c" * 64}}))
    with pytest.raises(SystemExit, match="120 confirmation families built, 300 pre-registered"):
        cohorts.freeze_study_plan(path=target)
    assert not target.exists()


def test_a_frozen_plan_pins_the_cohort_build(sandbox, monkeypatch):
    pool = _pool(1, 6)
    monkeypatch.setattr(cb, "pool", lambda osv_dir=None, replay=False: pool)
    monkeypatch.setattr(cb, "approvals", lambda: ({"o/r0": {}}, set()))
    ids = {c["candidate_id"]: i for i, c in enumerate(pool, 1)}
    monkeypatch.setattr(cb, "build_candidate", lambda c, role, e, n, *rest: _family(c["candidate_id"], c["repository_key"], ids[c["candidate_id"]]))
    cb.build(replay=True)
    import hashlib
    (sandbox / "study_plan.json").write_text(json.dumps({"cohort_build_sha256": hashlib.sha256(cb.BUILD.read_bytes()).hexdigest()}))
    cb.build(replay=True)  # an identical rebuild is allowed
    before = (cb.BUILD.read_bytes(), cb.CALIBRATION_MANIFEST.read_bytes())
    monkeypatch.setattr(cb, "build_candidate", lambda c, role, e, n, *rest: _family(c["candidate_id"], c["repository_key"], ids[c["candidate_id"]] + 50))
    with pytest.raises(SystemExit, match="binds another cohort build"):
        cb.build(replay=True)
    assert (cb.BUILD.read_bytes(), cb.CALIBRATION_MANIFEST.read_bytes()) == before  # nothing committed was touched
