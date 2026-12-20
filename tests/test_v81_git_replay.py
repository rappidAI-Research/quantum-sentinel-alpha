"""Git transport integration and fail-closed reconstruction. Every source fixture is a real Git repository."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from sentinel.garden.v8 import acquire, assemble, common, factory, regress
from sentinel.garden.v81 import build, cohorts, intake, replay


def git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True,
                          env={**os.environ, "GIT_AUTHOR_DATE": "2025-01-01T00:00:00+00:00",
                               "GIT_COMMITTER_DATE": "2025-01-01T00:00:00+00:00"}).stdout.decode().strip()


@pytest.fixture
def history(tmp_path, monkeypatch):
    remote = tmp_path / "source"
    remote.mkdir()
    git(remote, "init", "-q")
    git(remote, "config", "user.email", "test@example.invalid")
    git(remote, "config", "user.name", "Integration")
    (remote / "LICENSE").write_text("MIT fixture license\n")
    commits = []
    for n in range(5):
        (remote / "calc.py").write_text(f"def calculate(value):\n    result = value + {n}\n    result *= 2\n    return result\n")
        git(remote, "add", "-A")
        git(remote, "commit", "-qm", f"step {n}")
        commits.append(git(remote, "rev-parse", "HEAD"))
    monkeypatch.setattr(regress, "GIT_CACHE", tmp_path / "git-cache")
    monkeypatch.setattr(regress, "repository_url", lambda key: remote.as_uri())
    # Only the test fixture may use local transport. Production continues to refuse it.
    monkeypatch.setattr(regress, "GIT", [*regress.GIT, "-c", "protocol.file.allow=always"])
    monkeypatch.setattr(acquire, "TREES", tmp_path / "trees")
    monkeypatch.setattr(intake, "MIN_FREE_BYTES", 0)
    monkeypatch.setattr(regress, "MIN_GIT_FREE_BYTES", 0)
    return remote, commits


def candidate(fix, cid="PyPI:GHSA-fixture"):
    return {"candidate_id": cid, "repository_key": "fixture/calculator", "commits": [fix],
            "ecosystem": "PyPI", "advisory": cid.split(":")[1], "aliases": [cid.split(":")[1]],
            "cwes": ["CWE-20"], "published": "2025-01-01T00:00:00Z"}


def shallow(history, revision, depth=1):
    _, commits = history
    cache = regress.GIT_CACHE / "fixture__calculator"
    cache.mkdir(parents=True, exist_ok=True)
    git(cache, "init", "-q", "--bare")
    git(cache, "-c", "protocol.file.allow=always", "fetch", "-q", f"--depth={depth}",
        regress.repository_url("fixture/calculator"), commits[revision])
    return cache


def test_exact_old_failure_is_a_shallow_boundary_not_a_root(history):
    _, commits = history
    cache = shallow(history, 4, depth=2)
    boundary = commits[3]
    assert git(cache, "cat-file", "-t", boundary) == "commit"  # old fetch would skip this object
    assert git(cache, "rev-list", "--parents", "-n1", boundary).split() == [boundary]
    assert "parent " + commits[2] in git(cache, "cat-file", "-p", boundary)
    assert regress.commit_metadata(cache, boundary)["parents"] == [commits[2]]
    regress.fetch("fixture/calculator", boundary)
    assert git(cache, "cat-file", "-t", commits[2]) == "commit"
    a = intake.acquire_candidate(candidate(boundary), cache_dir=None)
    assert a["status"] == "localized" and a["parent"] == commits[2]


def test_genuine_root_has_no_parent_in_the_verified_object(history):
    _, commits = history
    a = intake.acquire_candidate(candidate(commits[0]), cache_dir=None)
    assert a["reason"] == "root_commit_without_parent"
    assert regress.commit_metadata(regress.fetch("fixture/calculator", commits[0]), commits[0])["parents"] == []


@pytest.mark.parametrize("order", list(itertools.permutations([2, 3, 4])))
def test_orders_cold_and_warm_caches_give_identical_pinned_targets(history, tmp_path, order):
    _, commits = history
    expected = {}
    for warm in (False, True):
        for i in order:
            c = candidate(commits[i], f"PyPI:GHSA-{i}")
            a = intake.acquire_candidate(c, cache_dir=tmp_path / "acquired")
            assert a["status"] == "localized" and a["parent"] == commits[i-1]
            signature = (a["family_id"], a["fix"], a["parent"], json.dumps(a["targets"], sort_keys=True))
            if warm:
                assert signature == expected[i]
            else:
                expected[i] = signature
            tree = acquire.TREES / commits[i]
            assert (tree / "fixed/calc.py").read_text().splitlines()[1].endswith(str(i))


def test_cached_fix_without_its_parent_is_repaired(history):
    _, commits = history
    cache = shallow(history, 3)
    assert git(cache, "cat-file", "-t", commits[3]) == "commit"
    assert subprocess.run(["git", "-C", str(cache), "cat-file", "-e", commits[2]], capture_output=True, check=False).returncode != 0
    regress.fetch("fixture/calculator", commits[3])
    assert git(cache, "cat-file", "-t", commits[2]) == "commit"


@pytest.mark.parametrize("old", ["truncated", "root_rejection", "transient", "wrong_binding"])
def test_stale_rejection_or_invalid_intake_cache_is_preserved_and_retried(history, tmp_path, old):
    _, commits = history
    path = tmp_path / "cached" / "PyPI__GHSA-fixture.json"
    path.parent.mkdir()
    raw = ("{" if old == "truncated" else json.dumps(
        {"status": "rejected", "reason": "root_commit_without_parent" if old == "root_rejection" else "source_unavailable",
         "cache_binding": "different" if old == "wrong_binding" else None}))
    path.write_text(raw)
    a = intake.acquire_candidate(candidate(commits[3]), cache_dir=path.parent)
    assert a["status"] == "localized" and a["parent"] == commits[2]
    assert next(path.parent.glob("*.invalid-*")).read_text() == raw


def test_interrupted_and_tampered_tree_caches_are_recovered_without_destroying_evidence(history):
    _, commits = history
    out = acquire.TREES / commits[2]
    out.mkdir(parents=True)
    (out / "_vulnerable").mkdir()
    (out / "_vulnerable/partial").write_text("interrupted")
    family = {"family_id": "fixture", "repository_key": "fixture/calculator", "fixed_revision": commits[2],
              "vulnerable_revision": commits[1], "language": "python"}
    assert acquire.acquire_family(family)["status"] == "acquired"
    assert next(acquire.TREES.glob("*.invalid-*")).joinpath("_vulnerable/partial").read_text() == "interrupted"
    (out / "vulnerable/calc.py").write_text("corrupted")
    assert acquire.cached_family(family) is None
    assert acquire.acquire_family(family)["status"] == "acquired"
    assert "value + 1" in (out / "vulnerable/calc.py").read_text()


def test_localization_and_diff_cache_tampering_is_recomputed(history, tmp_path):
    _, commits = history
    c = candidate(commits[3])
    a = intake.acquire_candidate(c, cache_dir=tmp_path / "acquired")
    original = json.loads(json.dumps(a))
    path = tmp_path / "acquired/PyPI__GHSA-fixture.json"
    a["targets"][0]["lines"] = [1, 2]
    path.write_text(json.dumps(a))
    tree_record = acquire.TREES / commits[3] / "acquired.json"
    record = json.loads(tree_record.read_bytes())
    record["changed_files"] = []
    tree_record.write_text(json.dumps(record))
    actual = intake.acquire_candidate(c, cache_dir=tmp_path / "acquired")
    assert actual["targets"] == original["targets"]
    assert json.loads(tree_record.read_bytes())["changed_files"] == [["M", "calc.py"]]


def test_different_explicit_source_pairs_never_share_a_tree_cache(history):
    _, commits = history
    family = {"family_id": "fixture", "repository_key": "fixture/calculator", "fixed_revision": commits[3],
              "vulnerable_revision": commits[2], "language": "python"}
    assert acquire.acquire_family(family)["status"] == "acquired"
    # Historical v8 sources may explicitly pin an earlier vulnerable revision. Intake chooses the actual parent.
    other = {**family, "vulnerable_revision": commits[0]}
    assert acquire.cached_family(other) is None
    result = acquire.acquire_family(other)
    assert result["status"] == "acquired" and result["vulnerable_revision"] == commits[0]
    assert "value + 0" in (acquire.TREES / commits[3] / "vulnerable/calc.py").read_text()


def test_interrupted_extraction_is_not_a_permanent_failed_cache(history, monkeypatch):
    _, commits = history
    family = {"family_id": "fixture", "repository_key": "fixture/calculator", "fixed_revision": commits[2],
              "vulnerable_revision": commits[1], "language": "python"}
    original = regress.archive
    def interrupt(*args):
        original(*args)
        raise OSError("interrupted extraction")
    monkeypatch.setattr(regress, "archive", interrupt)
    assert acquire.acquire_family(family)["status"] == "failed"
    monkeypatch.setattr(regress, "archive", original)
    assert acquire.acquire_family(family)["status"] == "acquired"
    failed = [json.loads(p.read_bytes()) for p in acquire.TREES.glob("*.invalid-*/acquired.json")]
    assert len(failed) == 1 and failed[0]["status"] == "failed"


def test_merge_keeps_the_actual_first_parent_and_fetches_both_parents(history):
    remote, commits = history
    git(remote, "checkout", "-qb", "side", commits[1])
    (remote / "side.py").write_text("x = 1\n")
    git(remote, "add", "side.py")
    git(remote, "commit", "-qm", "side")
    side = git(remote, "rev-parse", "HEAD")
    git(remote, "checkout", "--detach", commits[3])
    git(remote, "merge", "--no-ff", "side", "-m", "merge")
    merged = git(remote, "rev-parse", "HEAD")
    cache = regress.fetch("fixture/calculator", merged)
    assert regress.commit_metadata(cache, merged)["parents"] == [commits[3], side]
    assert git(cache, "cat-file", "-t", side) == "commit"


def test_commit_metadata_rejects_replaced_bytes(history, monkeypatch):
    _, commits = history
    cache = regress.fetch("fixture/calculator", commits[2])
    original = regress._git
    def corrupt(path, *args, **kwargs):
        result = original(path, *args, **kwargs)
        if args[:2] == ("cat-file", "commit"):
            result.stdout = result.stdout.replace(commits[1].encode(), commits[0].encode())
        return result
    monkeypatch.setattr(regress, "_git", corrupt)
    with pytest.raises(ValueError, match="hash mismatch"):
        regress.commit_metadata(cache, commits[2])


def test_fetch_retries_transient_transport_once_but_never_authorization_errors(history, monkeypatch):
    _, commits = history
    original = regress._transfer
    calls = []

    def fail_once(stage, pins, **kwargs):
        calls.append(pins)
        if len(calls) == 1:
            raise regress.GitOperationError(["git", "fetch"], 128, b"connection reset")
        return original(stage, pins, **kwargs)

    monkeypatch.setattr(regress, "_transfer", fail_once)
    regress.fetch("fixture/calculator", commits[2])
    assert len(calls) == 2

    def denied(stage, pins, **kwargs):
        raise regress.GitOperationError(["git", "fetch"], 128, b"authentication required")

    monkeypatch.setattr(regress, "_transfer", denied)
    with pytest.raises(regress.GitOperationError, match="authentication"):
        regress.fetch("fixture/calculator", commits[4])



def test_frozen_selection_pins_only_original_accepted_fixes():
    frozen, selected = replay.frozen_inputs()
    assert len(selected) == 166 and Counter(v["tier"] for _, v in selected) == {"B": 80, "C": 86}
    assert all(len(c["commits"]) == 1 for c, _ in selected)
    assert not any(c["candidate_id"] == "npm:GHSA-rmxw-jxxx-4cpc" for c, _ in selected)
    assert frozen["intake_candidates_sha256"] == hashlib.sha256(
        (intake.output_dir(True) / "candidates.json").read_bytes()).hexdigest()


def test_missing_baseline_dedup_source_cannot_silently_disappear(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RUNS", tmp_path)
    with pytest.raises(FileNotFoundError, match="families"):
        replay.references({"splits": {"train": [], "validation": []}})


def test_failed_replay_diagnostics_never_write_frozen_metadata(tmp_path, monkeypatch):
    before = {p: p.read_bytes() for p in (common.PROJECT_ROOT / "data/garden/v81/intake").rglob("*") if p.is_file()}
    monkeypatch.setattr(intake, "RUNS", tmp_path / "runtime")
    def missing(*a, **k):
        raise FileNotFoundError("missing private v8 export")
    monkeypatch.setattr(replay.garden_v8, "load_export", missing)
    with pytest.raises(SystemExit, match="missing private v8 export"):
        intake.run(None, second_wave=True, replay=True, log=lambda _: None)
    report = json.loads(next((intake.RUNS / "replays").rglob("report.json")).read_text())
    assert report["status"] == "failed" and report["phase"] == "verified_v8_baseline"
    assert all(path.read_bytes() == raw for path, raw in before.items())


def test_discovery_cannot_write_into_frozen_metadata(tmp_path, monkeypatch):
    before = {p: p.read_bytes() for p in intake.DATA.rglob("*") if p.is_file()}
    monkeypatch.setattr(intake, "discover", lambda *a: pytest.fail("must refuse before discovery"))
    with pytest.raises(SystemExit, match="outside frozen metadata"):
        intake.run(tmp_path, output=intake.DATA / "new")
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("kwargs", [{"limit": 1}, {"second_wave": False}, {"output": Path("/tmp/override")}])
def test_partial_or_discovery_replay_is_refused(kwargs):
    with pytest.raises(SystemExit, match="frozen replay requires"):
        intake.run(None, replay=True, **({"second_wave": True} | kwargs))


@pytest.mark.parametrize("corrupt", [False, True])
def test_real_source_factory_and_exact_frozen_manifest(history, tmp_path, monkeypatch, corrupt):
    """Freeze real generated fixture records, then rebuild through the production factory and exporter."""
    _, commits = history
    c = candidate(commits[3])
    fid = "gv81-rt-" + hashlib.sha256(f"{c['repository_key']}@{commits[3]}".encode()).hexdigest()[:16]
    verdict = {"candidate_id": c["candidate_id"], "family_id": fid, "status": "accepted", "tier": "C"}
    meta = tmp_path / "frozen"
    meta.mkdir()
    (meta / "candidates.json").write_text(json.dumps([verdict]))
    (meta / "discovered.json").write_text(json.dumps([c, candidate(commits[4], "PyPI:GHSA-rejected")]))
    monkeypatch.setattr(intake, "RUNS", tmp_path / "runtime")
    monkeypatch.setattr(intake, "approved_repositories", lambda second_wave=False: {c["repository_key"]})
    monkeypatch.setattr(intake, "owner_excluded_repositories", lambda _: set())
    monkeypatch.setattr(intake, "v81_approvals", dict)
    monkeypatch.setattr(factory, "_budget", lambda: None)  # small fixture has no token truncation
    monkeypatch.setattr(factory, "_cwe_names", lambda: {"CWE-20": "Improper Input Validation"})
    monkeypatch.setattr(factory, "approvals", lambda: {c["repository_key"]: {
        "license_file": "LICENSE", "license_file_sha256": hashlib.sha256(b"MIT fixture license\n").hexdigest(),
        "license_spdx": "MIT", "reviewer": "fixture", "reviewed_at": "2025-01-01"}})
    monkeypatch.setattr(common, "split_for", lambda *_: "train")
    monkeypatch.setattr(build, "MANIFEST", meta / "export_manifest.json")
    monkeypatch.setattr(build, "INTAKE_FAMILIES", intake.RUNS / "families")
    monkeypatch.setattr(build, "WAVES", {2: {"candidates": meta / "candidates.json", "dataset": "fixture-beta2"}})
    monkeypatch.setattr(build, "evaluation_identifiers", lambda: {"repositories": set()})
    monkeypatch.setattr(cohorts, "load_seal", lambda: {"confirmation_commitments": []})
    # This fixture has its own empty baseline and no external advisories. Scope the leakage index accordingly.
    index = assemble.overlap.garden_index(tmp_path / "empty-garden")
    monkeypatch.setattr(assemble.overlap, "garden_index", lambda: index)
    base = {"manifest_sha256": "synthetic-base-identity", "splits": {"train": [], "validation": []}}
    monkeypatch.setattr(replay.garden_v8, "load_export", lambda *_: base)
    monkeypatch.setattr(replay, "references", lambda _: [])
    a = intake.acquire_candidate(c, cache_dir=None)
    family = factory.build_one(intake.spec_for(c, a), factory._cwe_names())
    assert family["status"] == "built" and family["tier"] == "C"
    intake._write(build.INTAKE_FAMILIES / f"{fid}.json", family)
    frozen, _ = build.beta_manifest(build.beta_records(log=lambda _: None))
    build.MANIFEST.write_text(json.dumps(frozen))
    monkeypatch.setattr(replay, "frozen_inputs", lambda: (frozen, [(c, verdict)]))
    if corrupt:
        frozen["records"][next(iter(frozen["records"]))] = "0" * 64
        build.MANIFEST.write_text(json.dumps(frozen))
    before = {p: p.read_bytes() for p in meta.iterdir()}
    previous = (build.INTAKE_FAMILIES / f"{fid}.json").read_bytes()
    shutil.rmtree(regress.GIT_CACHE)
    shutil.rmtree(acquire.TREES)
    cache = shallow(history, 4, depth=2)  # selected fix is a boundary, so the former replay rejected it
    assert git(cache, "rev-list", "--parents", "-n1", commits[3]).split() == [commits[3]]
    if corrupt:
        with pytest.raises(SystemExit, match="1 changed records"):
            replay.reconstruct(log=lambda _: None)
        assert (build.INTAKE_FAMILIES / f"{fid}.json").read_bytes() == previous
    else:
        for _ in range(2):  # warm replay must produce the same export as the cold one
            report = replay.reconstruct(log=lambda _: None)
            assert report["status"] == "verified" and report["reconstructed"] == 1
            assert build.manifest_difference(frozen, build.beta_manifest(build.beta_records(log=lambda _: None))[0]) is None
    assert {p: p.read_bytes() for p in meta.iterdir()} == before


def test_real_shallow_state_failure_uses_one_isolated_non_shallow_fetch(history, tmp_path, monkeypatch):
    _, commits = history
    # Act as a concurrent writer only after the client has sent the pinned want.
    upload = tmp_path / "upload"
    upload.write_text("""#!/usr/bin/env python3
import os
import subprocess
import sys
import threading
from pathlib import Path

proc = subprocess.Popen(["git", "upload-pack", *sys.argv[1:]], stdin=subprocess.PIPE)
def relay():
    seen = b""
    while chunk := os.read(0, 65536):
        if seen is not None:
            seen += chunk
            if (b"want " + os.environ["TEST_FETCH_WANT"].encode()) in seen:
                Path(os.environ["TEST_FETCH_SHALLOW"]).write_text(os.environ["TEST_FETCH_PARENT"] + "\\n")
                seen = None
        proc.stdin.write(chunk)
        proc.stdin.flush()
    proc.stdin.close()

threading.Thread(target=relay, daemon=True).start()
sys.exit(proc.wait())
""")
    upload.chmod(0o700)
    original = regress._transfer
    calls = []

    def raced(stage, pins, **options):
        calls.append((stage, pins, options["shallow"]))
        assert not (stage / "shallow").exists()
        if not options["shallow"]:
            return original(stage, pins, **options)
        with monkeypatch.context() as scoped:
            scoped.setenv("TEST_FETCH_WANT", commits[3])
            scoped.setenv("TEST_FETCH_PARENT", commits[2])
            scoped.setenv("TEST_FETCH_SHALLOW", str(stage / "shallow"))
            scoped.setattr(regress, "GIT", [*regress.GIT, "-c", f"remote.origin.uploadpack={upload}"])
            return original(stage, pins, **options)

    monkeypatch.setattr(regress, "_transfer", raced)
    a = intake.acquire_candidate(candidate(commits[3]), cache_dir=None)
    assert a["status"] == "localized" and a["parent"] == commits[2]
    assert [mode for _, _, mode in calls] == [True, False]
    assert all(pins == [commits[3]] for _, pins, _ in calls)
    cache = regress._cache_path("fixture/calculator")
    evidence = cache.with_suffix(".fetch-failure.txt").read_text()
    assert "shallow file has changed since we read it" in evidence
    assert "--depth=2" in evidence and commits[3] in evidence
    assert not (cache / "shallow").exists() and not calls[0][0].exists()


def test_no_grandparent_transfers_or_cache_shallow_updates(history, monkeypatch):
    _, commits = history
    transfer = regress._transfer
    transfers = []

    def record(stage, pins, **options):
        transfers.append(pins)
        transfer(stage, pins, **options)

    monkeypatch.setattr(regress, "_transfer", record)
    c = candidate(commits[3])
    a = intake.acquire_candidate(c, cache_dir=None)
    b = intake.acquire_candidate(c, cache_dir=None)
    assert a == b
    assert transfers == [[commits[3]]]
    cache = regress._cache_path("fixture/calculator")
    assert not (cache / "shallow").exists()
    assert not regress._complete_commit(cache, commits[1])


def test_interrupted_transfer_staging_is_never_reused(history, monkeypatch):
    _, commits = history
    stage = regress.GIT_CACHE / ".transfer"
    stage.mkdir(parents=True)
    (stage / "shallow.lock").write_text("interrupted")
    transfer = regress._transfer

    def check_clean(path, pins, **kwargs):
        assert not (path / "shallow.lock").exists()
        assert not (path / "shallow").exists()
        return transfer(path, pins, **kwargs)

    monkeypatch.setattr(regress, "_transfer", check_clean)
    assert intake.acquire_candidate(candidate(commits[2]), cache_dir=None)["status"] == "localized"
    assert not stage.exists()


@pytest.mark.parametrize("limit", ["repository", "aggregate", "fallback", "archive", "reserve"])
def test_resource_limits_do_not_publish_out_of_budget_history(history, monkeypatch, tmp_path, limit):
    _, commits = history
    key = "fixture/calculator"
    if limit == "archive":
        cache = regress.fetch(key, commits[2])
        monkeypatch.setattr(regress, "MAX_ARCHIVE_BYTES", 1)
        with pytest.raises(regress.AcquisitionLimit, match="Git archive disk limit"):
            regress.archive(cache, commits[2], tmp_path / "limited")
        return
    if limit == "reserve":
        monkeypatch.setattr(regress, "MIN_GIT_FREE_BYTES", 2**64)
    elif limit == "fallback":
        real = regress._transfer

        def fail_shallow(stage, pins, **options):
            if options["shallow"]:
                raise regress.GitOperationError(["git", "fetch"], 128, b"shallow file has changed since we read it")
            assert options["max_bytes"] == 256
            real(stage, pins, **options)

        monkeypatch.setattr(regress, "MAX_FALLBACK_BYTES", 256)
        monkeypatch.setattr(regress, "_transfer", fail_shallow)
    else:
        monkeypatch.setattr(regress, "MAX_REPO_BYTES" if limit == "repository" else "MAX_GIT_CACHE_BYTES", 256)
    with pytest.raises(RuntimeError, match="budget exhausted|disk limit|fallback failed"):
        regress.fetch(key, commits[2])
    assert not regress._complete_commit(regress._cache_path(key), commits[2])
    assert not (regress.GIT_CACHE / ".transfer").exists()


def test_independent_process_cleanup_waits_for_repository_read_lease(history):
    import multiprocessing

    _, commits = history
    key = "fixture/calculator"
    cache = regress.fetch(key, commits[2])
    ctx = multiprocessing.get_context("fork")
    started, cleaned = ctx.Event(), ctx.Event()
    release = ctx.Event()

    def cleanup():
        assert release.wait(5)
        started.set()
        regress.drop_repository_cache(key.upper())
        cleaned.set()

    worker = ctx.Process(target=cleanup)
    worker.start()
    try:
        with regress.repository_lock(key):
            release.set()
            assert started.wait(5)
            assert not cleaned.wait(0.25)
            assert regress.commit_metadata(cache, commits[2])["parents"] == [commits[1]]
        assert cleaned.wait(5)
        assert not cache.exists()
    finally:
        worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join()
    assert worker.exitcode == 0


def test_killed_supervisor_keeps_stage_leased_until_transport_exits(history, tmp_path):
    import fcntl
    import multiprocessing
    import time

    _, commits = history
    ready = tmp_path / "transport-ready"
    release = tmp_path / "release-transport"
    upload = tmp_path / "blocked-upload"
    upload.write_text(f"""#!/usr/bin/env python3
import os
import time
from pathlib import Path
Path({str(ready)!r}).touch()
deadline = time.monotonic() + 10
while not Path({str(release)!r}).exists():
    if time.monotonic() > deadline:
        raise SystemExit(1)
    time.sleep(0.01)
os.execvp("git", ["git", "upload-pack", *os.sys.argv[1:]])
""")
    upload.chmod(0o700)

    def transfer():
        regress.GIT.extend(["-c", f"remote.origin.uploadpack={upload}"])
        regress.fetch("fixture/calculator", commits[3])

    worker = multiprocessing.get_context("fork").Process(target=transfer)
    worker.start()
    try:
        until = time.monotonic() + 8
        while not ready.exists() and time.monotonic() < until:
            time.sleep(0.01)
        assert ready.exists()
        worker.kill()
        worker.join(timeout=5)
        assert worker.exitcode == -9
        with (regress.GIT_CACHE / ".transfer.lock").open("a") as lease:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (regress.GIT_CACHE / ".transfer" / "HEAD").exists()
        release.touch()
        a = intake.acquire_candidate(candidate(commits[3]), cache_dir=None)
        assert a["status"] == "localized" and a["parent"] == commits[2]
        assert not (regress.GIT_CACHE / ".transfer").exists()
    finally:
        release.touch()
        if worker.is_alive():
            worker.kill()
            worker.join()
