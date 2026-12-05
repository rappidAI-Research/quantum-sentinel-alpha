"""Synthetic local Git objects only; no source acquisition or real corpus reads."""
import copy
import hashlib
import json
import os
import signal
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest

from sentinel.garden import v7_context as context
from sentinel.garden import v7_grounding as grounding
from sentinel.garden.supervision import canonical_sha256


CODE = "def check(x):\n    return helper(x)\n"
SOURCE = CODE + "\ndef helper(x):\n    return x.strip()\n"


def git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True,
                          env={**os.environ, "GIT_AUTHOR_NAME": "Fixture", "GIT_AUTHOR_EMAIL": "test@example.invalid",
                               "GIT_COMMITTER_NAME": "Fixture", "GIT_COMMITTER_EMAIL": "test@example.invalid"}).stdout.strip()


def make_governed(tmp_path, *, code=CODE, source=SOURCE, ranges=None):
    checkout = tmp_path / "upstream"
    checkout.mkdir()
    git(checkout, "init", "-q")
    (checkout / "LICENSE").write_text("Fixture permissive license\n")
    (checkout / "module.py").write_bytes(source.encode())
    git(checkout, "add", "LICENSE", "module.py")
    git(checkout, "commit", "-qm", "fixture")
    revision = git(checkout, "rev-parse", "HEAD")
    cache = tmp_path / "cache"
    cache.mkdir()
    repo = cache / "example__repo"
    subprocess.run(["git", "clone", "--bare", "--no-hardlinks", str(checkout), str(repo)], check=True, capture_output=True)
    license_hash = hashlib.sha256((checkout / "LICENSE").read_bytes()).hexdigest()
    original = {"language": "python", "code": code, "file": "module.py", "context": "Function check."}
    provenance = {"repository_key": "example/repo", "repository": "https://github.com/example/repo", "code_source_id": "fixture", "metadata_source_ids": [],
                  "excerpt_revision": revision, "file_path": "module.py", "excerpt_file_lines": ranges or [[1, 2]],
                  "content_sha256": hashlib.sha256(code.encode()).hexdigest(),
                  "license": {"files": [{"path": "LICENSE", "sha256": license_hash}]}}
    record = {"record_id": "private-case", "split": "train", "input": original, "provenance": provenance,
              "evaluation_role": "training", "governance": {"approval_status": "training_approved"}, "quality": {"status": "accepted"},
              "target": {"decision": "finding", "cwe": "PRIVATE-ORACLE", "evidence": "PRIVATE-TARGET"}}
    manifest = {record["record_id"]: {**copy.deepcopy(record), "supervision": {"input_sha256": canonical_sha256(original)}}}
    approvals = {"example/repo": {"decision": "approved_for_training", "license_file": "LICENSE", "license_file_sha256": license_hash,
                                  "license_spdx": "MIT", "terms_status": "approved_for_project", "redistribution_status": "not_redistributed"}}
    sources = {"fixture": {"role": "train_candidate", "production_approved": True}}
    return SimpleNamespace(train=[record], manifest=manifest), approvals, sources, cache, repo


@pytest.fixture
def governed(tmp_path):
    return make_governed(tmp_path)


@pytest.fixture
def fake_extraction(monkeypatch):
    calls = []
    def extract(rows, **kwargs):
        calls.extend(rows)
        assert all(set(row) == {"case_id", "language", "code", "start_line"} for row in rows)
        assert all(row["start_line"] == 1 for row in rows)
        return {row["case_id"]: {"status": "available", "facts": [{"evidence": {"start_line": 5, "end_line": 5}}]}
                for row in rows}, {"status_counts": {"available": len(rows)}}
    monkeypatch.setattr(grounding, "extract_visible_facts", extract)
    return calls


def audit(governed, **kwargs):
    bundle, approvals, sources, cache, _ = governed
    return context.audit_context(bundle, cache, approvals=approvals, registry_sources=sources,
                                 executor=SimpleNamespace(isolated=True), **kwargs)


def tree_digest(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_exact_source_revision_readonly_and_original_coordinates(governed, fake_extraction, monkeypatch):
    before = tree_digest(governed[-1])
    monkeypatch.setattr(context.source, "_analyze", lambda *a: pytest.fail("P2 binding parser must not run"))
    private, public = audit(governed)
    record = private["private-case"]
    assert record["status"] == "source_verified"
    assert record["revision"] == governed[0].train[0]["provenance"]["excerpt_revision"]
    assert record["source_sha256"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert record["coordinate_domain"] == "original_file" and record["additional_fact_count"] == 1
    assert fake_extraction[0]["code"] == SOURCE
    assert tree_digest(governed[-1]) == before
    assert not any(token in json.dumps(public) for token in ("private-case", "helper", "example/repo", "module.py"))


@pytest.mark.parametrize("source,excerpt,ranges", [
    ('x = """a\n\nb"""\n', 'x = """a\nb"""\n', [[1, 3]]),
    ('x = """a  \nb"""\n', 'x = """a\nb"""\n', [[1, 2]]),
    ('x = 1  # source comment\n', 'x = 1\n', [[1, 1]]),
])
def test_nonexact_literal_or_comment_cleaning_requires_review(tmp_path, fake_extraction, source, excerpt, ranges):
    private, public = audit(make_governed(tmp_path, code=excerpt, source=source, ranges=ranges))
    assert private["private-case"] == {"status": "unresolved_requires_review", "reason": "nonexact_excerpt_requires_review"}
    assert not fake_extraction and not public["stage_budget_exhausted"]


def test_exact_bytes_preserve_crlf_unicode_and_discontiguous_line_join():
    assert context._exact_excerpt(b'a\r\nb\r\n', 'a\r\nb\r\n', [[1, 2]])
    assert not context._exact_excerpt(b'a\r\nb\r\n', 'a\nb\n', [[1, 2]])
    assert context._exact_excerpt('x = "a\u2028b"\n'.encode(), 'x = "a\u2028b"\n', [[1, 1]])
    assert context._exact_excerpt(b'a\nb\nc\n', 'a\n\nc\n', [[1, 1], [3, 3]])
    assert not context._exact_excerpt(b'a', 'a\n', [[1, 1]])


@pytest.mark.parametrize("ranges", [[], [[0, 1]], [[2, 1]], [[1, 3]], [[1, 1], [1, 2]], [[True, 1]]])
def test_invalid_coordinates_are_integrity_failures(ranges):
    with pytest.raises(context.source.ContextIntegrityError, match="invalid_excerpt_coordinates"):
        context._exact_excerpt(b'a\nb\n', 'a\n', ranges)


@pytest.mark.parametrize("mutation,reason", [
    (lambda b, a, s: b.train[0]["input"].update(context="tampered"), "context_input_hash_mismatch"),
    (lambda b, a, s: b.train[0]["provenance"].update(excerpt_revision="0" * 40), "context_provenance_mismatch"),
    (lambda b, a, s: b.manifest["private-case"].update(evaluation_role="retired_development"), "protected_context_role"),
    (lambda b, a, s: a["example/repo"].update(decision="blocked"), "context_source_not_approved"),
    (lambda b, a, s: a["example/repo"].update(terms_status="blocked"), "context_source_not_approved"),
    (lambda b, a, s: a["example/repo"].update(redistribution_status="blocked"), "context_source_not_approved"),
    (lambda b, a, s: a.clear(), "context_source_not_approved"),
    (lambda b, a, s: s["fixture"].update(production_approved=False), "context_source_not_approved"),
    (lambda b, a, s: s["fixture"].update(role="eval_only"), "context_source_not_approved"),
])
def test_rights_role_and_input_binding_precede_any_cache_read(governed, monkeypatch, mutation, reason):
    mutation(*governed[:3])
    monkeypatch.setattr(context.source, "OfflineGit", lambda *a: pytest.fail("must not open cached objects"))
    private, _ = audit(governed)
    assert private["private-case"] == {"status": "integrity_refused", "reason": reason}


def test_protected_repository_refused_even_for_train_record(governed, monkeypatch):
    other = copy.deepcopy(governed[0].train[0])
    other.update(record_id="protected", split="temporal_quarantine")
    governed[0].manifest["protected"] = other
    monkeypatch.setattr(context.source, "OfflineGit", lambda *a: pytest.fail("must not open cached objects"))
    private, _ = audit(governed)
    assert private["private-case"]["reason"] == "protected_context_repository"


def test_exact_revision_license_independent_of_manifest(governed, fake_extraction):
    bundle, approvals, _, _, _ = governed
    approvals["example/repo"]["license_file_sha256"] = "0" * 64
    for record in [bundle.train[0], bundle.manifest["private-case"]]:
        record["provenance"]["license"]["files"][0]["sha256"] = "0" * 64
    private, _ = audit(governed)
    assert private["private-case"]["reason"] == "exact_revision_license_mismatch"
    assert not fake_extraction


@pytest.mark.parametrize("kind,reason", [("symlink", "cache_symlink"), ("alternates", "external_object_alternates_refused"),
                                         ("missing", "cached_repository_missing")])
def test_cache_presence_does_not_grant_authority_or_escape_paths(governed, fake_extraction, kind, reason):
    repo = governed[-1]
    if kind == "symlink":
        moved = repo.with_name("saved-repository")
        repo.rename(moved)
        repo.symlink_to(moved, target_is_directory=True)
    elif kind == "alternates":
        (repo / "objects" / "info" / "alternates").write_text("/private/objects\n")
    else:
        repo.rename(repo.with_name("missing-repository"))
    private, _ = audit(governed)
    assert private["private-case"]["reason"] == reason and not fake_extraction


def test_oversize_blob_refused_before_blob_allocation(tmp_path, fake_extraction, monkeypatch):
    fixture = make_governed(tmp_path, source=SOURCE + "#" * context.MAX_SOURCE_BYTES)
    oid = git(fixture[-1], "rev-parse", fixture[0].train[0]["provenance"]["excerpt_revision"] + ":module.py")
    original = context.source.OfflineGit._git
    def checked(self, *args):
        assert args != ("cat-file", "blob", oid), "oversized source must never be allocated"
        return original(self, *args)
    monkeypatch.setattr(context.source.OfflineGit, "_git", checked)
    private, _ = audit(fixture)
    assert private["private-case"]["reason"] == "cached_blob_size_limit" and not fake_extraction


def test_one_missing_source_does_not_abort_other_records(governed, fake_extraction):
    bundle = governed[0]
    other = copy.deepcopy(bundle.train[0])
    other["record_id"] = "missing-case"
    other["provenance"]["excerpt_revision"] = "0" * 40
    bundle.train.append(other)
    bundle.manifest[other["record_id"]] = {**copy.deepcopy(other), "supervision": {"input_sha256": canonical_sha256(other["input"])}}
    private, public = audit(governed)
    assert private["private-case"]["status"] == "source_verified"
    assert private["missing-case"]["reason"] == "cached_object_missing"
    assert len(fake_extraction) == 1 and sum(public["status_counts"].values()) == 2


def test_deadline_interrupts_object_walk_and_restores_alarm(governed, fake_extraction, monkeypatch):
    previous = signal.getsignal(signal.SIGALRM)
    before = tree_digest(governed[-1])
    def blocked(*args):
        time.sleep(3)
        pytest.fail("deadline failed to interrupt object traversal")
    monkeypatch.setattr(context.source, "OfflineGit", blocked)
    start = time.monotonic()
    private, public = audit(governed, time_budget_seconds=1)
    assert time.monotonic() - start < 2.5
    assert public["stage_budget_exhausted"] and public["stage_failure"] == "context_stage_time_budget_exhausted"
    assert private["private-case"]["reason"] == "context_stage_time_budget_exhausted"
    assert signal.getsignal(signal.SIGALRM) == previous and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    assert tree_digest(governed[-1]) == before and not fake_extraction


def test_deadline_caught_by_inherited_oserror_handler_still_stops(governed, fake_extraction, monkeypatch):
    def blocked(*args, **kwargs):
        time.sleep(3)
        pytest.fail("deadline failed")
    monkeypatch.setattr(context.source.subprocess, "run", blocked)
    private, public = audit(governed, time_budget_seconds=1)
    assert public["stage_budget_exhausted"] and not fake_extraction
    assert private["private-case"]["status"] == "unresolved"


def test_deadline_during_extraction_marks_partial_source_and_kills_container(governed, monkeypatch):
    calls = []
    executor = SimpleNamespace(isolated=True, container_args=lambda *args: [], _cli=lambda *args, **kwargs: calls.append((args, kwargs)))
    def blocked(rows, *, executor, **kwargs):
        executor.container_args(None, "synthetic-container")
        time.sleep(3)
    monkeypatch.setattr(grounding, "extract_visible_facts", blocked)
    bundle, approvals, sources, cache, _ = governed
    private, public = context.audit_context(bundle, cache, approvals=approvals, registry_sources=sources,
                                             executor=executor, time_budget_seconds=1)
    assert public["stage_budget_exhausted"]
    assert private["private-case"]["status"] == "source_verified"
    assert private["private-case"]["extraction_reason"] == "context_stage_time_budget_exhausted"
    assert calls == [(("kill", "synthetic-container"), {"timeout": 2})]


def test_ordinary_probe_timeout_cleans_context_without_global_deadline(governed, monkeypatch):
    calls = []
    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        output = executor.policy.image.split("@")[1] if command[1] == "image" else "synthetic-server"
        return subprocess.CompletedProcess(command, 0, output, "")
    executor = context.ContainerExecutor(run=fake_run)
    original_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name: "/synthetic/docker" if name == executor.policy.runtime else original_which(name))
    bundle, approvals, sources, cache, _ = governed
    private, public = context.audit_context(bundle, cache, approvals=approvals, registry_sources=sources,
                                             executor=executor, time_budget_seconds=10)
    assert not public["stage_budget_exhausted"]
    assert private["private-case"]["status"] == "source_verified"
    assert private["private-case"]["extraction_status"] == "unresolved"
    assert not public["extraction"]["isolation_available"]
    probe = next(command for command, _ in calls if command[1] == "run")
    name = probe[probe.index("--name") + 1]
    kills = [(command, kwargs) for command, kwargs in calls if command[1] == "kill"]
    assert len(kills) == 1 and kills[0][0][2] == name and kills[0][1]["timeout"] == 2


def test_existing_alarm_fails_closed_without_replacing_it(governed, fake_extraction, monkeypatch):
    monkeypatch.setattr(signal, "getitimer", lambda *args: (5.0, 0.0))
    private, public = audit(governed)
    assert private["private-case"]["reason"] == "context_deadline_already_in_use"
    assert not fake_extraction and not public["stage_budget_exhausted"]


def test_non_main_thread_fails_closed_without_cache_reads(governed, fake_extraction, monkeypatch):
    monkeypatch.setattr(context.threading, "current_thread", lambda: object())
    monkeypatch.setattr(context.source, "OfflineGit", lambda *a: pytest.fail("must not read source without deadline"))
    private, _ = audit(governed)
    assert private["private-case"]["reason"] == "context_deadline_unavailable"
    assert not fake_extraction


def test_selection_at_most_32_and_independent_of_labels():
    rows = [{"record_id": f"{language}-{i}", "split": "train", "input": {"language": language},
             "target": {"decision": "finding", "cwe": "CWE-89"}}
            for language in ("python", "javascript", "typescript", "go") for i in range(20)]
    selected = [r["record_id"] for r in context.select_records(rows)]
    for row in rows:
        row["target"] = {"decision": "abstain", "cwe": None}
    assert len(selected) == 32 and selected == [r["record_id"] for r in context.select_records(rows)]


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_context_interrupt_cleans_active_container_and_restores_alarm(governed, monkeypatch, interruption):
    calls = []
    executor = SimpleNamespace(isolated=True, container_args=lambda *args: [],
                               _cli=lambda *args, **kwargs: calls.append((args, kwargs)))
    previous = signal.getsignal(signal.SIGALRM)
    def interrupted(rows, *, executor, **kwargs):
        executor.container_args(None, "synthetic-interrupted-container")
        raise interruption("synthetic cancellation")
    monkeypatch.setattr(grounding, "extract_visible_facts", interrupted)
    bundle, approvals, sources, cache, _ = governed
    with pytest.raises(interruption):
        context.audit_context(bundle, cache, approvals=approvals, registry_sources=sources,
                              executor=executor, time_budget_seconds=10)
    assert calls == [(("kill", "synthetic-interrupted-container"), {"timeout": 2})]
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
