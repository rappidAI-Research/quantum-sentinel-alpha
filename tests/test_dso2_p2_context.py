"""Real local Git objects and realistic governed record shape; no private data."""
import copy
import hashlib
import json
import os
import stat
import subprocess
import tempfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.eval import dso2_p2_context as context
from sentinel.eval._p2_context_worker import analyze, _clean
from sentinel.garden.supervision import canonical_sha256


def value(source, code, ranges, language="python"):
    return {"source": source, "code": code, "context": "Function from module.", "language": language, "ranges": ranges}


PYTHON = "def check(x):\n    return sanitize(x)\n\ndef sanitize(x):\n    # CVE fix provenance must not be copied\n    \"\"\"Privileged advisory prose.\"\"\"\n    return x.strip()\n"


def test_python_actual_definition_not_visible_rephrasing_and_no_prose():
    result = analyze(value(PYTHON, "def check(x):\n    return sanitize(x)\n", [[1, 2]]))
    assert result["missing"] is None
    block, = result["blocks"]
    assert block["start_line"] == 4 and block["end_line"] == 7
    assert "return x.strip()" in block["text"]
    assert "CVE" not in block["text"] and "Privileged" not in block["text"]
    assert "check" not in block["text"]


@pytest.mark.parametrize("language,source", [
    ("javascript", "function check(x) { return sanitize(x); }\nfunction sanitize(x) { return x.trim(); }\n"),
    ("typescript", "function check(x: string) { return sanitize(x); }\nfunction sanitize(x: string): string { return x.trim(); }\n"),
    ("go", "func check(x string) string { return sanitize(x) }\nfunc sanitize(x string) string { return strings.TrimSpace(x) }\n"),
])
def test_four_language_standalone_definitions(language, source):
    result = analyze(value(source, source.splitlines()[0] + "\n", [[1, 1]], language))
    assert result["missing"] is None
    assert result["blocks"][0]["start_line"] == 2
    assert "sanitize" in result["blocks"][0]["text"]


@pytest.mark.parametrize("source,excerpt,ranges", [
    ("def f(x):\n    return x\n", "def f(x):\n    return x\n", [[1, 2]]),
    ("def f(x, sanitize):\n    return sanitize(x)\n\ndef sanitize(x):\n    return x\n", "def f(x, sanitize):\n    return sanitize(x)\n", [[1, 2]]),
    ("def f(x):\n    sanitize = x\n    return sanitize(x)\n\ndef sanitize(x):\n    return x\n", "def f(x):\n    sanitize = x\n    return sanitize(x)\n", [[1, 3]]),
    (PYTHON + "\ndef sanitize(x):\n    return x\n", "def check(x):\n    return sanitize(x)\n", [[1, 2]]),
    (PYTHON + "\nif enabled:\n    sanitize = replacement\n", "def check(x):\n    return sanitize(x)\n", [[1, 2]]),
])
def test_missing_shadowed_and_duplicate_definitions_are_not_substituted(source, excerpt, ranges):
    result = analyze(value(source, excerpt, ranges))
    assert result["blocks"] == [] and result["missing"] == "no_independent_definition"


def test_tree_parser_rebinding_refused_and_complex_return_type_preserved():
    source = "function check(x) { return sanitize(x); }\nfunction sanitize(x) { return x.trim(); }\nsanitize = replacement;\n"
    assert not analyze(value(source, source.splitlines()[0] + "\n", [[1, 1]], "javascript"))["blocks"]
    source = "func check(x string) string { return sanitize(x) }\nfunc sanitize(x string) struct { field string } { return value }\n"
    assert "struct { field string }" in analyze(value(source, source.splitlines()[0] + "\n", [[1, 1]], "go"))["blocks"][0]["text"]


@pytest.mark.parametrize("literal", [r"/[/*]abc[*/]/", r"/[//]/", r"/https?:\/\/[^/]+/", r"/\{.*\}/"])
def test_executable_regex_literals_survive_comment_removal(literal):
    code = "function helper(x) { /* prose */ return " + literal + ".test(x); }\n"
    cleaned, _ = _clean(code, "javascript")
    assert literal in cleaned and "prose" not in cleaned
    source = "function check(x) { return helper(x); }\n" + code
    result = analyze(value(source, source.splitlines()[0] + "\n", [[1, 1]], "javascript"))
    assert literal in result["blocks"][0]["text"]


def test_tree_sitter_arrow_callee_is_source_not_dynamic_guessing():
    source = "function check(x) { return helper(x); }\nconst helper = (x) => { return x.trim(); };\n"
    result = analyze(value(source, source.splitlines()[0] + "\n", [[1, 1]], "javascript"))
    assert "const helper" in result["blocks"][0]["text"]


def test_inline_docstring_never_deletes_executable_statements():
    with pytest.raises(ValueError, match="inline docstring"):
        _clean('def helper(x): "prose"; return x.strip()\n', "python")


@pytest.mark.parametrize("excerpt", [
    "def check(x):\n    try:\n        process(x)\n    except Exception as helper:\n        return helper(x)\n",
    "def check(x):\n    match x:\n        case helper:\n            return helper(x)\n",
    "def check(x):\n    match x:\n        case [*helper]:\n            return helper(x)\n",
    "def check(x):\n    match x:\n        case {'key': y, **helper}:\n            return helper(x)\n",
])
def test_python_string_valued_bindings_are_not_global_callees(excerpt):
    source = excerpt + "\ndef helper(x):\n    return x.strip()\n"
    result = analyze(value(source, excerpt, [[1, len(excerpt.splitlines())]]))
    assert not result["blocks"] and result["missing"] == "no_independent_definition"


def test_python_decorated_redefinition_makes_plain_definition_ambiguous():
    excerpt = "def check(x):\n    return helper(x)\n"
    source = excerpt + "\ndef helper(x):\n    return x.strip()\n\n@wrap\ndef helper(x):\n    return x\n"
    result = analyze(value(source, excerpt, [[1, 2]]))
    assert not result["blocks"] and result["missing"] == "no_independent_definition"


@pytest.mark.parametrize("change", [
    lambda v: v.update(code=v["code"].replace("sanitize", "execute")),
    lambda v: v.update(ranges=[[1, 99]]),
    lambda v: v.update(ranges=[[1, 2], [2, 3]]),
    lambda v: v.update(target={"decision": "finding"}),
    lambda v: v.update(code=v["code"].replace("    return", "return")),
])
def test_binding_and_payload_reject_private_target_and_mismatches(change):
    payload = value(PYTHON, "def check(x):\n    return sanitize(x)\n", [[1, 2]])
    change(payload)
    with pytest.raises((ValueError, SyntaxError)):
        analyze(payload)


def test_comment_only_deletions_verified_without_reading_fix_or_sibling():
    source = "def check(x):\n    # security fix\n    return sanitize(x)\n\ndef sanitize(x):\n    return x\n"
    result = analyze(value(source, "def check(x):\n    return sanitize(x)\n", [[1, 3]]))
    assert result["blocks"] and result["blocks"][0]["start_line"] == 5


def test_static_parser_never_executes_scanned_source(tmp_path):
    marker = tmp_path / "executed"
    source = f"open({str(marker)!r}, 'w').write('unsafe')\n" + PYTHON
    assert analyze(value(source, "def check(x):\n    return sanitize(x)\n", [[2, 3]]))["blocks"]
    assert not marker.exists()


def test_isolated_output_is_reconstructed_from_pinned_source(monkeypatch, tmp_path):
    payload = value(PYTHON, "def check(x):\n    return sanitize(x)\n", [[1, 2]])
    answer = analyze(payload)
    executor = SimpleNamespace(container_args=lambda *args: ["container"], policy=SimpleNamespace(timeout_seconds=5))
    monkeypatch.setattr(context.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=json.dumps(answer)))
    assert context._analyze(payload, executor, tmp_path)["blocks"]
    answer["blocks"][0]["text"] = "def fabricated():\n    return True\n"
    answer["blocks"][0]["sha256"] = hashlib.sha256(answer["blocks"][0]["text"].encode()).hexdigest()
    with pytest.raises(context.ContextUnavailable, match="context_analysis_invalid_output"):
        context._analyze(payload, executor, tmp_path)


@pytest.mark.parametrize("mutation", [
    lambda b: b.update(start_line=1),
    lambda b: b.update(removed_spans=[[-1, 3]]),
    lambda b: b.update(removed_spans=[[0, 9999]]),
    lambda b: b.update(sha256="0" * 64),
])
def test_malformed_isolated_output_is_rejected(monkeypatch, tmp_path, mutation):
    payload = value(PYTHON, "def check(x):\n    return sanitize(x)\n", [[1, 2]])
    answer = analyze(payload)
    mutation(answer["blocks"][0])
    executor = SimpleNamespace(container_args=lambda *args: ["container"], policy=SimpleNamespace(timeout_seconds=5))
    monkeypatch.setattr(context.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=json.dumps(answer)))
    with pytest.raises(context.ContextUnavailable, match="context_analysis_invalid_output"):
        context._analyze(payload, executor, tmp_path)


def git(path, *args):
    done = subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True,
                          env={**os.environ, "GIT_AUTHOR_NAME": "Fixture", "GIT_AUTHOR_EMAIL": "test@example.invalid",
                               "GIT_COMMITTER_NAME": "Fixture", "GIT_COMMITTER_EMAIL": "test@example.invalid"})
    return done.stdout.strip()


@pytest.fixture
def governed(tmp_path):
    checkout = tmp_path / "upstream"
    checkout.mkdir()
    git(checkout, "init", "-q")
    (checkout / "LICENSE").write_text("Fixture permissive license\n")
    (checkout / "module.py").write_text(PYTHON)
    git(checkout, "add", "LICENSE", "module.py")
    git(checkout, "commit", "-qm", "fixture")
    revision = git(checkout, "rev-parse", "HEAD")
    cache = tmp_path / "cache"
    cache.mkdir()
    repo = cache / "example__repo"
    subprocess.run(["git", "clone", "--bare", "--no-hardlinks", str(checkout), str(repo)], check=True, capture_output=True)
    license_hash = hashlib.sha256((checkout / "LICENSE").read_bytes()).hexdigest()
    original = {"language": "python", "code": "def check(x):\n    return sanitize(x)\n", "file": "module.py", "context": "Function check."}
    provenance = {"repository_key": "example/repo", "repository": "https://github.com/example/repo", "code_source_id": "fixture", "metadata_source_ids": [],
                  "excerpt_revision": revision, "file_path": "module.py", "excerpt_file_lines": [[1, 2]],
                  "content_sha256": hashlib.sha256(original["code"].encode()).hexdigest(),
                  "license": {"files": [{"path": "LICENSE", "sha256": license_hash}]}}
    record = {"record_id": "example", "split": "validation", "input": original, "provenance": provenance,
              "evaluation_role": "retired_development", "governance": {"approval_status": "training_approved"}, "quality": {"status": "accepted"}}
    manifest = {"example": {**copy.deepcopy(record), "supervision": {"input_sha256": canonical_sha256(original)}}}
    approvals = {"example/repo": {"decision": "approved_for_training", "license_file": "LICENSE", "license_file_sha256": license_hash,
                                  "license_spdx": "MIT", "terms_status": "approved_for_project", "redistribution_status": "not_redistributed"}}
    sources = {"fixture": {"role": "train_candidate", "production_approved": True}}
    return record, manifest, approvals, sources, cache, repo


def fake_executor():
    return SimpleNamespace(preflight=lambda: None, policy=SimpleNamespace(sha256=lambda: "a" * 64))


def retrieve(governed, monkeypatch):
    record, manifest, approvals, sources, cache, _ = governed
    monkeypatch.setattr(context, "_analyze", lambda payload, executor, scripts: analyze(payload))
    return context.retrieve_context([record], manifest, cache, approvals=approvals, registry_sources=sources, executor=fake_executor())


def tree_digest(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob("*") if p.is_file()}


def test_real_git_artifact_path_with_manifest_authorization_is_read_only(governed, monkeypatch):
    before = tree_digest(governed[-1])
    results, audit = retrieve(governed, monkeypatch)
    assert audit["with_context"] == 1 and audit["isolation_available"]
    result = results["example"]
    assert result["source_sha256"] == hashlib.sha256(PYTHON.encode()).hexdigest()
    assert len(result["source_git_blob"]) == 40
    assert tree_digest(governed[-1]) == before
    # Shareable feasibility metadata contains neither raw source nor private IDs.
    serialized = json.dumps(audit)
    assert "sanitize" not in serialized and "example" not in serialized


@pytest.mark.parametrize("mutation,reason", [
    (lambda r, m, a: r["input"].update(context="tampered"), "original_input_hash_mismatch"),
    (lambda r, m, a: r["provenance"].update(excerpt_revision="0" * 40), "source_provenance_mismatch"),
    (lambda r, m, a: m["example"].update(split="holdout_reserved"), "nonvalidation_record_refused"),
    (lambda r, m, a: a["example/repo"].update(decision="blocked"), "source_governance_refused"),
    (lambda r, m, a: a["example/repo"].update(license_file_sha256="0" * 64), "source_governance_refused"),
])
def test_governance_and_binding_fail_before_any_cached_file_read(governed, monkeypatch, mutation, reason):
    mutation(*governed[:3])
    monkeypatch.setattr(context.OfflineGit, "blob", lambda *a, **k: pytest.fail("must not read source"))
    with pytest.raises(context.ContextIntegrityError, match=reason):
        retrieve(governed, monkeypatch)


def test_actual_license_at_excerpt_revision_is_independently_verified(governed, monkeypatch):
    record, manifest, approvals, sources, cache, repo = governed
    # Manifest can legitimately record the FIXED revision's license. P2 additionally
    # verifies the actual excerpt revision; this fixture simulates a different approved hash.
    digest = "0" * 64
    approvals["example/repo"]["license_file_sha256"] = digest
    manifest["example"]["provenance"]["license"]["files"][0]["sha256"] = digest
    record["provenance"]["license"]["files"][0]["sha256"] = digest
    results, _ = retrieve(governed, monkeypatch)
    assert results["example"]["missing"] == "exact_revision_license_mismatch"


def test_git_config_remotes_and_replace_objects_never_loaded(governed, monkeypatch):
    repo = governed[-1]
    config = repo / "config"
    config.write_text(config.read_text() + "\n[include]\n path = /nonexistent/p2-must-not-open\n[remote \"evil\"]\n url = ext::touch /tmp/p2-never\n promisor = true\n")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.bare")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")
    results, _ = retrieve(governed, monkeypatch)
    assert results["example"]["blocks"]


def test_missing_local_blob_never_fetches_or_mutates_cache(governed, monkeypatch):
    repo = governed[-1]
    revision = governed[0]["provenance"]["excerpt_revision"]
    blob = git(repo, "rev-parse", revision + ":module.py")
    object_file = repo / "objects" / blob[:2] / blob[2:]
    assert object_file.exists()
    object_file.unlink()
    before = tree_digest(repo)
    results, _ = retrieve(governed, monkeypatch)
    assert results["example"]["missing"] == "cached_object_missing"
    assert tree_digest(repo) == before


def test_corrupt_tree_object_hard_stops_without_partial_coverage(governed, monkeypatch):
    repo = governed[-1]
    revision = governed[0]["provenance"]["excerpt_revision"]
    oid = git(repo, "rev-parse", revision + "^{tree}")
    path = repo / "objects" / oid[:2] / oid[2:]
    raw = zlib.decompress(path.read_bytes())
    changed = raw.replace(b"module.py", b"modulE.py")
    assert changed != raw
    path.chmod(0o644)
    path.write_bytes(zlib.compress(changed))
    with pytest.raises(context.ContextIntegrityError, match="cached_tree_hash_mismatch"):
        retrieve(governed, monkeypatch)


def test_source_binding_worker_failure_hard_stops(governed, monkeypatch):
    record, manifest, approvals, sources, cache, _ = governed
    def analyzer(payload, *args):
        if payload["language"] == "javascript":
            return analyze(payload)  # real parser ABI probe
        return {"blocks": [], "missing": "source_binding_failure", "method": "none"}
    monkeypatch.setattr(context, "_analyze", analyzer)
    with pytest.raises(context.ContextIntegrityError, match="pinned_source_excerpt_binding_mismatch"):
        context.retrieve_context([record], manifest, cache, approvals=approvals, registry_sources=sources, executor=fake_executor())


def test_parser_package_failure_is_explicit_and_never_opens_source(governed, monkeypatch):
    def missing(directory):
        raise context.ContextUnavailable("context_parser_version_mismatch")
    monkeypatch.setattr(context, "_prepare_parser", missing)
    monkeypatch.setattr(context.OfflineGit, "blob", lambda *a, **k: pytest.fail("must not read source"))
    result, audit = retrieve(governed, monkeypatch)
    assert not audit["parser_probe_passed"]
    assert result["example"]["missing"] == "context_parser_version_mismatch"


@pytest.mark.parametrize("escape", ["../module.py", "/tmp/module.py", "module.py:evil", "a/../module.py", "a\\module.py"])
def test_invalid_manifest_paths_refused(escape):
    with pytest.raises(context.ContextUnavailable):
        context._safe_path(escape)


def test_object_alternates_and_symlink_refused(governed, monkeypatch, tmp_path):
    repo = governed[-1]
    info = repo / "objects" / "info"
    info.mkdir(exist_ok=True)
    (info / "alternates").write_text("/private/objects\n")
    results, _ = retrieve(governed, monkeypatch)
    assert results["example"]["missing"] == "external_object_alternates_refused"
    (info / "alternates").unlink()
    (repo / "objects" / "escape").symlink_to(tmp_path)
    results, _ = retrieve(governed, monkeypatch)
    assert results["example"]["missing"] == "cache_object_symlink"


def test_missing_isolation_never_falls_back_to_host_parser(governed, monkeypatch):
    def unavailable():
        raise context.IsolationUnavailable("no daemon")
    executor = fake_executor()
    executor.preflight = unavailable
    monkeypatch.setattr(context, "_analyze", lambda *a: pytest.fail("host fallback"))
    record, manifest, approvals, sources, cache, _ = governed
    results, audit = context.retrieve_context([record], manifest, cache, approvals=approvals, registry_sources=sources, executor=executor)
    assert not audit["isolation_available"]
    assert results["example"]["missing"] == "context_isolation_unavailable"


def test_trusted_parser_mount_survives_private_umask_without_exposing_parent(tmp_path):
    previous = os.umask(0o077)
    try:
        private = tmp_path / "private"
        private.mkdir(mode=0o700)
        worker = private / "worker"
        worker.mkdir(mode=0o755)
        assert stat.S_IMODE(worker.stat().st_mode) == 0o700  # reproduce real P2 CLI umask
        context._prepare_parser(worker)
        assert stat.S_IMODE(private.stat().st_mode) == 0o700
        assert stat.S_IMODE(worker.stat().st_mode) == 0o755
        for path in worker.rglob("*"):
            assert stat.S_IMODE(path.stat().st_mode) == (0o755 if path.is_dir() else 0o644)
    finally:
        os.umask(previous)


def test_real_p2_isolation_when_available(governed):
    executor = context.ContainerExecutor()
    try:
        executor.preflight()
    except context.IsolationUnavailable as exc:
        pytest.skip(str(exc))
    record, manifest, approvals, sources, cache, _ = governed
    previous = os.umask(0o077)
    try:
        result, audit = context.retrieve_context([record], manifest, cache, approvals=approvals, registry_sources=sources, executor=executor)
    finally:
        os.umask(previous)
    diagnostics = {"isolation": audit["isolation_available"], "parser_probe": audit.get("parser_probe_passed"),
                   "missing": result["example"]["missing"]}
    if not result["example"]["blocks"]:
        # Public synthetic fixture only: diagnose actual container import/ABI
        # failures without ever printing private source or production errors.
        with tempfile.TemporaryDirectory(prefix="qsa-p2-test-import-") as temporary:
            directory = Path(temporary)
            directory.chmod(0o755)
            try:
                context._prepare_parser(directory)
                command = executor.container_args(directory, "qsa-p2-test-import") + ["python", "-I", "-B", "-c",
                    "import sys; sys.path.insert(0, '/work'); import _p2_syntax; print('parser imports verified')"]
                done = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
                diagnostics["synthetic_import"] = {"exit": done.returncode, "stdout": done.stdout[-4000:], "stderr": done.stderr[-4000:]}
            except context.ContextUnavailable as exc:
                diagnostics["synthetic_import"] = str(exc)
    assert audit["isolation_available"] and result["example"]["blocks"], diagnostics
