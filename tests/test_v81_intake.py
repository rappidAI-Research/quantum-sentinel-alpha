"""Garden v8.1 Beta intake and lifecycle: discovery filters on a synthetic OSV export, qualification verdicts with
machine-readable reasons, atomic writes, process-independent hashing and the compatibility verdict logic."""
import json
import os
import subprocess
import sys
import zipfile

import pytest

from sentinel.garden.v81 import cohorts, intake


def _osv(tmp_path, eco, rows):
    path = tmp_path / f"{eco}.zip"
    with zipfile.ZipFile(path, "w") as z:
        for i, r in enumerate(rows):
            z.writestr(f"{i}.json", json.dumps(r))
    return path


def test_discovery_keeps_only_new_approved_train_bucket_advisories_before_the_cutoff(tmp_path, monkeypatch):
    def adv(gid, repo, published, cwe=True, commit="abc123def456"):
        return {"id": gid, "aliases": [], "published": published,
                "references": [{"url": f"https://github.com/{repo}/commit/{commit}"}],
                "database_specific": {"cwe_ids": ["CWE-79"] if cwe else []}}
    _osv(tmp_path, "npm", [adv("GHSA-new", "o/approved", "2025-01-01"), adv("GHSA-late", "o/approved", "2026-09-01"),
                           adv("GHSA-used", "o/approved", "2025-01-01"), adv("GHSA-nocwe", "o/approved", "2025-01-01", cwe=False),
                           adv("GHSA-other", "o/unapproved", "2025-01-01"), adv("GHSA-val", "o/validation", "2025-01-01")])
    _osv(tmp_path, "Go", [])
    _osv(tmp_path, "PyPI", [])
    monkeypatch.setattr(cohorts, "used_identifiers", lambda: {"ids": {"GHSA-used"}, "commits": set(), "repositories": set()})
    monkeypatch.setattr(intake, "approved_repositories", lambda second_wave=False: {"o/approved", "o/validation"})
    from sentinel.garden.v8 import common
    monkeypatch.setattr(common, "bucket", lambda repo: "validation" if repo == "o/validation" else "train")
    rows = intake.discover(tmp_path)
    assert [r["candidate_id"] for r in rows] == ["npm:GHSA-new"]
    assert rows[0]["commits"] == ["abc123def456"] and rows[0]["repository_key"] == "o/approved"


def _family(fid, advisory, code, *, status="built", pool="approved", split="train", tier="B"):
    return {"family_id": fid, "repository_key": f"o/{fid}", "status": status, "reason": None if status == "built" else "build_error:X",
            "rights": {"pool": pool, "reason": None if pool == "approved" else "repository_not_owner_approved"},
            "split": split, "tier": tier, "advisories": [advisory], "language": "python",
            "records": [{"task": "detection", "variant": "vulnerable", "messages": [{}, {"content": f"Language: Python\nCode:\n{code}"}]}]}


def test_qualification_gives_every_rejection_a_stage_and_reason():
    code_a = "def a(x):\n    return os.system('ls ' + x)\n" * 3
    code_b = "def b(path):\n    with open(path) as fh:\n        return fh.read()\n"
    built = [_family("f1", "GHSA-1", code_a), _family("f2", "GHSA-1", code_b),
             _family("f3", "GHSA-3", code_a), _family("f4", "GHSA-4", code_b, status="rejected"),
             _family("f5", "GHSA-5", code_b, pool="rights_pending"), _family("f6", "GHSA-6", code_b, split="temporal_quarantine"),
             _family("f7", "GHSA-7", "def c(q):\n    return db.execute('select ' + q)\n")]
    refs = [("evaluation", intake._code_shingles("python", "def c(q):\n    return db.execute('select ' + q)\n"))]
    v = intake.qualify(built, refs)
    assert v["f1"] == {"status": "accepted", "tier": "B"}
    assert v["f2"]["reason"] == "advisory_already_has_a_family"
    assert v["f3"]["reason"] == "near_duplicate_of_existing_family"
    assert v["f4"]["stage"] == "build" and v["f5"]["stage"] == "rights" and v["f6"]["reason"] == "split_temporal_quarantine"
    assert v["f7"]["reason"] == "near_duplicate_of_evaluation_item"
    assert all(x["status"] == "accepted" or (x.get("stage") and x.get("reason")) for x in v.values())


@pytest.mark.parametrize("path, ecosystem, expected", [("src/app.ts", "npm", "typescript"), ("lib/a.js", "npm", "javascript"),
                                                         ("a.py", "npm", None), ("pkg/x.go", "Go", "go"), ("m/a.py", "PyPI", "python")])
def test_language_follows_the_ecosystem(path, ecosystem, expected):
    assert intake.language_of(path, ecosystem) == expected


@pytest.mark.parametrize("path, test", [("tests/test_a.py", True), ("a_test.go", True), ("src/x.spec.ts", True),
                                        ("docs/a.py", True), ("src/server.py", False), ("pkg/handler.go", False)])
def test_test_and_documentation_paths_are_not_localized(path, test):
    assert bool(intake.TEST_PATH.search(path)) is test


def test_atomic_write_leaves_no_partial_file(tmp_path, monkeypatch):
    target = tmp_path / "a" / "out.json"
    intake._write(target, {"x": 1})
    assert json.loads(target.read_text()) == {"x": 1}
    def boom(self, *_):
        raise OSError("disk full")
    monkeypatch.setattr(type(target), "replace", boom)
    with pytest.raises(OSError):
        intake._write(target, {"x": 2})
    assert json.loads(target.read_text()) == {"x": 1}  # the previous complete artifact survives


def test_shingles_are_identical_across_processes_with_different_hash_seeds():
    code = "from sentinel.garden.v81 import forensics; print(sorted(forensics._shingles('def f(x):\\n    return eval(x)'))[:4])"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2", "3")}
    assert len(outs) == 1


def test_compatibility_verdict_ignores_only_the_documented_differences():
    from sentinel.train import v81_compat

    row = {"architecture": ["A"], "layers": 32, "hidden_size": 4096, "layer_types_sha256": "l", "tensor_shapes_sha256": "s",
           "tokenizer_sha256": "t", "chat_template_sha256": "c1", "rendered_sha256": {"p": "r"}, "end_of_turn_ids": [1],
           "decision_token_ids": {"finding": 2}, "lora_target_modules": 200, "dtype": "bfloat16", "weight_dtypes": ["BF16"],
           "all_present_files_match_pins": True, "lora_matches_expected": True}
    same = v81_compat.matrix({"ornith": row, "qwen": {**row, "chat_template_sha256": "c2", "weight_dtypes": ["BF16", "F32"]}})
    assert same["cpu_verdict"].startswith("compatible")
    broken = v81_compat.matrix({"ornith": row, "qwen": {**row, "rendered_sha256": {"p": "other"}}})
    assert not broken["cpu_verdict"].startswith("compatible")
    committed = json.loads(v81_compat.OUT.read_text())
    assert committed["cpu_verdict"].startswith("compatible")
    assert {k for k, v in committed["identical_between_foundations"].items() if not v} <= {"chat_template_sha256", "weight_dtypes"}


def test_repository_caps_are_deterministic_and_label_blind(monkeypatch):
    cands = [{"candidate_id": f"npm:GHSA-{i}", "repository_key": "o/big" if i < 50 else f"o/r{i}"} for i in range(60)]
    rank = intake.repository_rank(cands)
    assert rank == intake.repository_rank(list(reversed(cands)))
    assert sum(rank[c["candidate_id"]] < intake.MAX_PROCESSED_PER_REPOSITORY for c in cands if c["repository_key"] == "o/big") == 40
    monkeypatch.setattr(intake, "MAX_ACCEPTED_PER_REPOSITORY", 2)
    built = [{**_family(f"f{i}", f"GHSA-{i}", f"def g{i}(a{i}):\n    return os.system('x' + a{i} * {i})\n"), "repository_key": "o/big"}
             for i in range(4)]
    verdicts = intake.qualify(built, [])
    assert [v["status"] for _, v in sorted(verdicts.items())] == ["accepted", "accepted", "rejected", "rejected"]
    assert {v.get("reason") for v in verdicts.values()} == {None, "repository_family_cap"}


def test_run_records_the_candidate_list_and_replay_uses_it_without_a_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(intake, "DISCOVERED", tmp_path / "discovered.json")
    rows = [{"candidate_id": "npm:GHSA-x", "repository_key": "o/r"}]
    monkeypatch.setattr(intake, "discover", lambda osv_dir, second_wave=False: rows)
    (tmp_path / "osv").mkdir()
    (tmp_path / "osv" / "npm.zip").write_bytes(b"snapshot")
    assert intake.discovered_candidates(tmp_path / "osv", False, False, record_dir=tmp_path) == rows
    doc = json.loads((tmp_path / "discovered.json").read_text())
    assert doc["candidates"] == rows and doc["version"] == intake.VERSION and doc["second_wave"] is False
    assert doc["osv_snapshots_sha256"] == {"npm": __import__("hashlib").sha256(b"snapshot").hexdigest()}
    monkeypatch.setattr(intake, "discover", lambda *a, **k: pytest.fail("replay must not read a snapshot"))
    assert intake.discovered_candidates(None, False, True) == rows
    with pytest.raises(SystemExit, match="second_wave"):
        intake.discovered_candidates(None, True, True)  # a first-wave list never stands in for a second-wave run
    assert intake.output_dir(True) == tmp_path / "second_wave" and intake.output_dir(False) == tmp_path
    (tmp_path / "second_wave").mkdir()
    (tmp_path / "second_wave" / "discovered.json").write_text(json.dumps({**doc, "second_wave": False}))
    with pytest.raises(SystemExit, match="second_wave=False"):
        intake.discovered_candidates(None, True, True)  # a mislabelled record is refused too
    monkeypatch.setattr(intake, "discover", lambda osv_dir, second_wave=False: rows)
    # Discovery cannot overwrite the malformed historical file. A fresh destination is required.
    with pytest.raises(SystemExit, match="output already exists"):
        intake.discovered_candidates(tmp_path / "osv", True, False, record_dir=tmp_path / "second_wave")
    fresh = tmp_path / "fresh"
    intake.discovered_candidates(tmp_path / "osv", True, False, record_dir=fresh)
    assert json.loads((tmp_path / "discovered.json").read_text())["second_wave"] is False  # first wave untouched
    assert json.loads((tmp_path / "second_wave" / "discovered.json").read_text())["second_wave"] is False
    assert json.loads((fresh / "discovered.json").read_text())["second_wave"] is True
    monkeypatch.setattr(intake, "discover", lambda *a, **k: pytest.fail("replay must not read a snapshot"))
    (tmp_path / "discovered.json").unlink()
    with pytest.raises(SystemExit, match="needs the recorded candidate list"):
        intake.discovered_candidates(None, False, True)
    with pytest.raises(SystemExit, match="--osv-dir or --replay"):
        intake.discovered_candidates(None, False, False)


def test_committed_candidate_list_matches_the_committed_run_and_the_cohort_snapshots():
    doc = json.loads(intake.DISCOVERED.read_text())
    committed = json.loads((intake.DATA / "candidates.json").read_text())
    assert sorted(c["candidate_id"] for c in doc["candidates"]) == sorted(r["candidate_id"] for r in committed)
    seal = json.loads((cohorts.DATA / "cohorts" / "sealed_commitments.json").read_text())
    assert doc["osv_snapshots_sha256"] == seal["osv_snapshots_sha256"]
    assert all(set(c) == {"candidate_id", "ecosystem", "advisory", "aliases", "repository_key", "commits", "cwes",
                          "published"} for c in doc["candidates"])  # public metadata only, no code


def _beta(monkeypatch, tmp_path, records):
    from sentinel.garden.v81 import build
    monkeypatch.setattr(build, "MANIFEST", tmp_path / "data" / "export_manifest.json")
    monkeypatch.setattr(build, "EXPORT", tmp_path / "runs" / "export")
    monkeypatch.setattr(build, "DATA", tmp_path / "data")
    monkeypatch.setattr(build, "beta_records", lambda log=print, wave=None: {"records": records})

    def manifest(parts):
        blobs = {"train.jsonl": ("\n".join(parts["records"]) + "\n").encode(), "validation.jsonl": b"v\n"}
        return ({"version": build.EXPORT_VERSION, "dataset": build.BETA_VERSION,
                 "files": {k: {"sha256": __import__("hashlib").sha256(v).hexdigest()} for k, v in blobs.items()},
                 "records": {r: r for r in parts["records"]}}, blobs)
    monkeypatch.setattr(build, "beta_manifest", manifest)
    return build


def test_verify_and_materialize_never_touch_the_frozen_manifest_and_fail_closed(tmp_path, monkeypatch):
    build = _beta(monkeypatch, tmp_path, ["a", "b"])
    frozen, _ = build.beta_manifest({"records": ["a", "b"]})
    build.MANIFEST.parent.mkdir(parents=True)
    build.MANIFEST.write_text(json.dumps(frozen, indent=1, sort_keys=True) + "\n")
    before = build.MANIFEST.read_bytes()
    assert "matches" in build.build_beta(verify=True)["verify"] and not build.EXPORT.exists()  # verify writes nothing
    out = build.build_beta(materialize=True)
    assert (build.EXPORT / "train.jsonl").read_text() == "a\nb\n" and build.MANIFEST.read_bytes() == before
    assert set(out["files"]) == {"train.jsonl", "validation.jsonl"}
    (build.EXPORT / "train.jsonl").unlink()
    build = _beta(monkeypatch, tmp_path, ["a", "c"])  # this host rebuilds something else
    for kwargs in ({"verify": True}, {"materialize": True}):
        with pytest.raises(SystemExit, match="1 missing, 1 new"):
            build.build_beta(**kwargs)
    assert not (build.EXPORT / "train.jsonl").exists() and build.MANIFEST.read_bytes() == before


def test_a_build_refuses_to_replace_a_differing_frozen_manifest(tmp_path, monkeypatch):
    build = _beta(monkeypatch, tmp_path, ["a"])
    frozen, _ = build.beta_manifest({"records": ["a"]})
    build.MANIFEST.parent.mkdir(parents=True)
    build.MANIFEST.write_text(json.dumps(frozen, indent=1, sort_keys=True) + "\n")
    before = build.MANIFEST.read_bytes()
    build = _beta(monkeypatch, tmp_path, ["a", "z"])
    with pytest.raises(SystemExit, match="--replace-frozen"):
        build.build_beta()
    assert build.MANIFEST.read_bytes() == before and not build.EXPORT.exists()
    with pytest.raises(SystemExit, match="no frozen Beta manifest"):
        build.MANIFEST.unlink()
        build.build_beta(verify=True)


def test_the_superseded_alpha_build_cannot_overwrite_the_beta(tmp_path, monkeypatch):
    from sentinel.garden.v81 import build
    monkeypatch.setattr(build, "MANIFEST", tmp_path / "export_manifest.json")
    build.MANIFEST.write_text(json.dumps({"dataset": build.BETA_VERSION}))
    monkeypatch.setattr(build, "build", lambda: pytest.fail("alpha build must not run"))
    with pytest.raises(SystemExit, match="superseded alpha"):
        build.main(["--alpha"])


def test_second_wave_rights_use_the_v81_approval_and_are_never_cached(tmp_path):
    tree = tmp_path / "vulnerable"
    tree.mkdir()
    (tree / "LICENSE").write_text("MIT text")
    digest = __import__("hashlib").sha256(b"MIT text").hexdigest()
    family = {"family_id": "f", "status": "built", "repository_key": "O/R",
              "rights": {"pool": "rights_pending", "reason": "repository_not_owner_approved"}}
    entry = {"license_file": "LICENSE", "license_file_sha256": digest, "license_spdx": "MIT", "reviewer": "owner",
             "reviewed_at": "2026-12-11"}
    assert intake.with_v81_rights(family, tree, {"o/r": entry})["rights"]["pool"] == "approved"
    assert intake.with_v81_rights(family, tree, {})["rights"]["pool"] == "rights_pending"  # blocked or absent: default-deny
    changed = intake.with_v81_rights(family, tree, {"o/r": {**entry, "license_file_sha256": "0" * 64}})
    assert changed["rights"]["reason"] == "approved_license_file_differs_at_used_revision"
    first_wave = {**family, "rights": {"pool": "approved"}}
    assert intake.with_v81_rights(first_wave, tree, {"o/r": {**entry, "license_file_sha256": "0" * 64}}) is first_wave
    rejected = {**family, "status": "rejected"}
    assert intake.with_v81_rights(rejected, tree, {"o/r": entry}) is rejected


def test_owner_excluded_repositories_are_recorded_and_never_fetched(tmp_path, monkeypatch):
    def adv(gid, repo):
        return {"id": gid, "aliases": [], "published": "2025-01-01",
                "references": [{"url": f"https://github.com/{repo}/commit/abc123def456"}],
                "database_specific": {"cwe_ids": ["CWE-79"]}}
    _osv(tmp_path, "npm", [adv("GHSA-a", "o/approved"), adv("GHSA-b", "o/excluded"), adv("GHSA-c", "o/unknown")])
    _osv(tmp_path, "Go", [])
    _osv(tmp_path, "PyPI", [])
    monkeypatch.setattr(cohorts, "used_identifiers", lambda: {"ids": set(), "commits": set(), "repositories": set()})
    monkeypatch.setattr(intake, "approved_repositories", lambda second_wave=False: {"o/approved"})
    monkeypatch.setattr(intake, "owner_excluded_repositories", lambda second_wave=False: {"o/excluded"} if second_wave else set())
    from sentinel.garden.v8 import common
    monkeypatch.setattr(common, "bucket", lambda repo: "train")
    assert [r["candidate_id"] for r in intake.discover(tmp_path)] == ["npm:GHSA-a"]
    rows = intake.discover(tmp_path, second_wave=True)
    assert [(r["candidate_id"], r.get("owner_excluded")) for r in rows] == [("npm:GHSA-a", None), ("npm:GHSA-b", True)]


def test_a_later_wave_never_displaces_an_earlier_family():
    code = "def handler(request):\n    path = request.args['p']\n    return open(path).read()\n" * 3
    early = _family("z-first-wave", "GHSA-1", code)
    late = _family("a-second-wave", "GHSA-2", code)  # sorts first by id, but is a near duplicate of the early one
    plain = intake.qualify([early, late], [])
    assert plain["a-second-wave"]["status"] == "accepted" and plain["z-first-wave"]["status"] == "rejected"
    ordered = intake.qualify([early, late], [], {"z-first-wave": 0, "a-second-wave": 1})
    assert ordered["z-first-wave"]["status"] == "accepted"
    assert ordered["a-second-wave"]["reason"] == "near_duplicate_of_existing_family"


def test_select_waves_keeps_earlier_waves_and_reduces_to_the_v8_selection_for_one_wave(monkeypatch):
    from sentinel.garden.v8 import assemble
    from sentinel.garden.v81 import build
    monkeypatch.setattr(assemble, "select", lambda fams, log=None: (list(fams), {f["family_id"]: "kept" for f in fams}))

    def fam(fid, adv, code):
        return {"family_id": fid, "advisories": [adv], "cves": [], "language": "python",
                "records": [{"task": "detection", "variant": "vulnerable", "condition": "A_isolated",
                             "messages": [{}, {"content": f"Code:\n{code}"}]}]}
    code = "def handler(request):\n    path = request.args['p']\n    return open(path).read()\n" * 3
    first = [fam("w1-a", "GHSA-1", code), fam("w1-b", "GHSA-2", "x = 1\n" * 30)]
    alone, decisions = build.select_waves([first, []])
    assert [f["family_id"] for f in alone] == ["w1-a", "w1-b"] and set(decisions.values()) == {"kept"}
    second = [fam("w2-dup", "GHSA-3", code), fam("w2-adv", "GHSA-2", "y = 2\n" * 30),
              fam("w2-new", "GHSA-4", "def other(a, b):\n    return a + b\n" * 5)]
    kept, decisions = build.select_waves([first, second])
    assert [f["family_id"] for f in kept] == ["w1-a", "w1-b", "w2-new"]
    assert decisions["w2-dup"] == "excluded:earlier_wave:w1-a" and decisions["w2-adv"] == "excluded:earlier_wave:w1-b"


def test_an_archived_wave_can_only_be_verified(monkeypatch):
    from sentinel.garden.v81 import build
    monkeypatch.setattr(build, "beta_records", lambda *a, **k: pytest.fail("must refuse before building"))
    for kwargs in ({}, {"materialize": True}, {"replace_frozen": True}):
        with pytest.raises(SystemExit, match="archived"):
            build.build_beta(wave=1, **kwargs)


def test_the_second_wave_run_reproduces_every_first_wave_verdict_and_records_the_exclusions():
    first = {r["candidate_id"]: r for r in json.loads((intake.DATA / "candidates.json").read_text())}
    union = {r["candidate_id"]: r for r in json.loads((intake.output_dir(True) / "candidates.json").read_text())}
    assert all(union[c] == row for c, row in first.items())  # the frozen Beta-1 families are untouched
    doc = json.loads((intake.output_dir(True) / "discovered.json").read_text())
    seal = json.loads((cohorts.DATA / "cohorts" / "sealed_commitments.json").read_text())
    assert doc["second_wave"] is True and doc["osv_snapshots_sha256"] == seal["osv_snapshots_sha256"]
    excluded = {c["candidate_id"] for c in doc["candidates"] if c.get("owner_excluded")}
    assert excluded == {c for c, r in union.items() if r.get("reason") == "owner_excluded_repository"}
    blocked = intake.owner_excluded_repositories(True)
    assert {c["repository_key"] for c in doc["candidates"] if c.get("owner_excluded")} <= blocked
