"""Synthetic snippets only; real corpus parsing is container-only."""
import copy
import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.garden import v7_grounding as grounding
from sentinel.garden._v7_fact_worker import MAX_FACTS, analyze, analyze_batch
from sentinel.eval.sandbox import ContainerExecutor, IsolationUnavailable


def payload(code, language="python", start_line=1):
    return {"code": code, "language": language, "start_line": start_line}


@pytest.mark.parametrize("language,code", [
    ("python", "import os\ndef check(x):\n    if x:\n        y = x + 1\n        return helper(y)\n"),
    ("javascript", "import helper from 'pkg';\nfunction check(x) { if (x) { const y = x + 1; return helper(y); } }\n"),
    ("typescript", "import {helper} from 'pkg';\nfunction check(x: number) { if (x) { const y = x + 1; return helper(y); } }\n"),
    ("go", 'package p\nimport "pkg"\nfunc check(x int) int { if x > 0 { y := x + 1; return helper(y) }; return 0 }\n'),
])
def test_real_parsers_bind_all_fact_kinds_without_semantic_edges(language, code):
    item = payload(code, language, 17)
    result = analyze(item)
    assert result == analyze(item)
    assert result["status"] == "available"
    assert {f["kind"] for f in result["facts"]} == {"definition", "import", "control", "operation", "call"}
    assert result["relationships"] == []
    assert "attacker_control_not_proven" in result["unknowns"]
    assert grounding._validate_result(result, item) == result


def test_indented_python_unicode_crlf_preserves_original_byte_evidence():
    code = '    def café(x):\r\n        if x:\r\n            return répare("é", x)\r\n'
    item = payload(code, start_line=80)
    result = grounding._validate_result(analyze(item), item)
    call, = [f for f in result["facts"] if f["kind"] == "call"]
    evidence = call["evidence"]
    assert code.encode()[evidence["start_byte"]:evidence["end_byte"]].decode() == 'répare("é", x)'
    assert evidence["start_line"] == evidence["end_line"] == 82


@pytest.mark.parametrize("language,code", [
    ("python", 'def f(helper):\n    helper = replacement\n    return helper("x")\n'),
    ("javascript", "function f(helper) { helper = replacement; return helper('x'); }"),
    ("typescript", "class Box { run(x: string) { return this.process(x); } }"),
    ("go", "func (b Box) run(x string) string { return b.process(x) }"),
])
def test_shadowing_and_methods_are_syntax_not_resolved_calls(language, code):
    result = analyze(payload(code, language))
    assert any(f["kind"] == "call" for f in result["facts"])
    assert result["relationships"] == []
    assert "name_resolution_and_shadowing_unresolved" in result["unknowns"]
    assert "scoped_methods_and_dynamic_dispatch_unresolved" in result["unknowns"]
    assert all(f["enclosing_definition"] is not None for f in result["facts"] if f["kind"] == "call")


def test_scanned_source_is_never_executed_or_imported(tmp_path):
    marker = tmp_path / "must-not-exist"
    result = analyze(payload(f"import hostile_missing_module\nopen({str(marker)!r}, 'w').write('executed')\n"))
    assert result["status"] == "available"
    assert not marker.exists()


@pytest.mark.parametrize("field", ["target", "expected_label", "cwe", "fix", "sibling", "source", "path", "context"])
def test_payload_rejects_nonvisible_fields(field):
    item = payload("f(x)")
    item[field] = "PRIVATE-ORACLE"
    with pytest.raises(ValueError, match="visible_only"):
        analyze(item)
    with pytest.raises(ValueError, match="visible_only"):
        grounding.extract_visible_facts([{"case_id": "case", **item}])


@pytest.mark.parametrize("language,code", [("python", "def broken(:"), ("javascript", "function x( {"), ("typescript", "const = ;"), ("go", "func (")])
def test_parse_failures_never_emit_partial_or_regex_facts(language, code):
    result = analyze(payload(code, language))
    assert result["status"] == "unresolved"
    assert result["facts"] == []


def test_bounded_extraction_and_no_supported_facts_are_distinct():
    result = analyze(payload("f(x)\n" * (MAX_FACTS + 1)))
    assert len(result["facts"]) == MAX_FACTS
    assert "fact_limit_partial_coverage" in result["unknowns"]
    empty = analyze(payload("# f(x)\n'string containing helper(x)'\n"))
    assert empty["status"] == "available" and empty["facts"] == []
    assert "no_supported_syntax_facts" in empty["unknowns"]
    unsupported = analyze(payload("f(x)", "rust"))
    assert unsupported["status"] == "unresolved" and unsupported["facts"] == []


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(code_sha256="0" * 64),
    lambda r: r["facts"][0]["evidence"].update(sha256="0" * 64),
    lambda r: r["facts"][0]["evidence"].update(start_line=99),
    lambda r: r["facts"][0]["evidence"].update(start_byte=-1),
    lambda r: r["facts"][0].update(claim="Attacker-controlled input reaches a sink."),
    lambda r: r.update(relationships=[{"type": "taint_flow"}]),
    lambda r: r["facts"].append(copy.deepcopy(r["facts"][0])),
    lambda r: r.update(unknowns=[]),
])
def test_host_rejects_tampered_facts_and_semantic_claims(mutation):
    item = payload("helper(x)")
    result = analyze(item)
    mutation(result)
    with pytest.raises(grounding.FactUnavailable, match="invalid_output"):
        grounding._validate_result(result, item)


def executor_stub():
    return SimpleNamespace(isolated=True, policy=SimpleNamespace(sha256=lambda: "policy-hash", timeout_seconds=5),
                           preflight=lambda: None)


def test_isolation_failure_no_unsandboxed_fallback_or_private_audit(monkeypatch):
    executor = executor_stub()
    def unavailable():
        raise IsolationUnavailable("internal-sensitive-runtime-detail")
    executor.preflight = unavailable
    monkeypatch.setattr(grounding, "_analyze", lambda *a: pytest.fail("must not parse outside isolation"))
    private, public = grounding.extract_visible_facts([{"case_id": "private-id", **payload("secret_identifier(x)")}], executor=executor)
    assert private["private-id"]["status"] == "unresolved"
    assert public["facts_available_cases"] == 0
    assert public["context_sufficient_cases"] is None
    assert not public["isolation_available"]
    assert all(value not in json.dumps(public) for value in ("private-id", "secret_identifier", "internal-sensitive"))


def test_trusted_mount_private_parent_under_umask_077_and_aggregate_only(monkeypatch):
    executor = executor_stub()
    calls = []
    real_prepare = grounding._prepare_parser
    def prepare(directory):
        assert stat.S_IMODE(directory.parent.stat().st_mode) == 0o700
        result = real_prepare(directory)
        assert stat.S_IMODE(directory.stat().st_mode) == 0o755
        assert all(stat.S_IMODE(p.stat().st_mode) == 0o644 for p in directory.rglob("*") if p.is_file())
        return result
    def fake_analyze(item, executor, scripts):
        calls.append(item)
        return grounding._validate_result(analyze(item), item)
    monkeypatch.setattr(grounding, "_prepare_parser", prepare)
    monkeypatch.setattr(grounding, "_analyze", fake_analyze)
    monkeypatch.setattr(grounding, "_analyze_batch", lambda items, executor, scripts: [fake_analyze(item, executor, scripts) for item in items])
    previous = os.umask(0o077)
    try:
        private, public = grounding.extract_visible_facts([{"case_id": "private-id", **payload("secret_identifier(x)")}], executor=executor)
    finally:
        os.umask(previous)
    assert public["parser_probe_passed"] and public["facts_available_cases"] == 1
    assert private["private-id"]["facts"]
    assert all(set(item) == {"code", "language", "start_line"} for item in calls)
    assert "secret_identifier" not in json.dumps(public) and "private-id" not in json.dumps(public)
    assert not public["capabilities"]["p2_context_dependency"]


def test_trusted_worker_path_rejects_symlink(tmp_path):
    original = tmp_path / "worker.py"
    original.write_text("pass")
    linked = tmp_path / "link.py"
    linked.symlink_to(original)
    with pytest.raises(grounding.FactUnavailable, match="path_invalid"):
        grounding._trusted_bytes(linked)


def test_batch_protocol_rejects_oracle_and_caps_size():
    with pytest.raises(ValueError):
        analyze_batch({"excerpts": [payload("f(x)")], "expected": "label"})
    with pytest.raises(ValueError):
        analyze_batch({"excerpts": [payload("f(x)")] * 17})
    assert len(analyze_batch({"excerpts": [payload("f(x)"), payload("x = 1")]})["results"]) == 2


def test_failed_batch_accounts_for_every_case_without_silent_drop(monkeypatch):
    executor = executor_stub()
    monkeypatch.setattr(grounding, "_prepare_parser", lambda scripts: {})
    monkeypatch.setattr(grounding, "_analyze", lambda item, *args: analyze(item))
    batches = []
    def batch(items, *args):
        batches.append(len(items))
        if len(batches) == 1:
            raise grounding.FactUnavailable("fact_analysis_timeout")
        return [analyze(item) for item in items]
    monkeypatch.setattr(grounding, "_analyze_batch", batch)
    progress = []
    private, public = grounding.extract_visible_facts([{"case_id": str(i), **payload("f(x)")} for i in range(18)], executor=executor, progress=progress.append)
    assert batches == [16, 2] and len(private) == 18
    assert public["status_counts"] == {"available": 2, "unresolved": 16}
    assert progress[-1] == {"completed": 18, "total": 18, "available": 2}


def test_stage_budget_never_starts_remaining_batches(monkeypatch):
    executor = executor_stub()
    monkeypatch.setattr(grounding, "_prepare_parser", lambda scripts: {})
    monkeypatch.setattr(grounding, "_analyze", lambda item, *args: analyze(item))
    monkeypatch.setattr(grounding, "_analyze_batch", lambda *a: pytest.fail("exhausted budget must not launch batch"))
    times = iter([0, 1000])
    monkeypatch.setattr(grounding.time, "monotonic", lambda: next(times))
    private, public = grounding.extract_visible_facts([{"case_id": str(i), **payload("f(x)")} for i in range(18)], executor=executor)
    assert len(private) == 18
    assert public["unknown_counts"]["fact_stage_time_budget_exhausted"] == 18


@pytest.mark.parametrize("language,code", [
    ("javascript", "// fake(x)\nconst text = 'hidden(y)'; const re = /fake\\(x\\)/;"),
    ("typescript", "// fake(x)\nconst text: string = 'hidden(y)';"),
    ("go", 'package p\n// fake(x)\nvar text = "hidden(y)"\n'),
])
def test_call_spelling_in_comments_literals_and_regex_is_not_a_call(language, code):
    result = analyze(payload(code, language))
    assert result["status"] == "available"
    assert not [f for f in result["facts"] if f["kind"] == "call"]


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_python_decorators_use_actual_surrounding_definition(ending):
    code = ending.join(['@decorate("top")', 'class Box:', '    @route("/x")',
                        '    def f(self, x):', '        return helper(x)', ''])
    item = payload(code, start_line=10)
    result = grounding._validate_result(analyze(item), item)
    calls = [f for f in result["facts"] if f["kind"] == "call"]
    assert len(calls) == 3
    assert calls[0]["enclosing_definition"] is None
    assert calls[1]["enclosing_definition"]["ast_kind"] == "ClassDef"
    assert calls[2]["enclosing_definition"]["ast_kind"] == "FunctionDef"
    assert [f["evidence"]["start_line"] for f in calls] == [10, 12, 14]


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x0b", "\x0c", "\x85"])
def test_python_legal_string_separators_do_not_shift_ast_byte_rows(ending, separator):
    code = ending.join(['    def f():', f'        text = "a{separator}b"', '        return helper(text)', ''])
    item = payload(code, start_line=70)
    result = grounding._validate_result(analyze(item), item)
    call, = [f for f in result["facts"] if f["kind"] == "call"]
    evidence = call["evidence"]
    assert code.encode()[evidence["start_byte"]:evidence["end_byte"]] == b"helper(text)"
    assert evidence["start_line"] == evidence["end_line"] == 72


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
@pytest.mark.parametrize("language,template", [
    ("javascript", 'const text = "a\u2028b";{e}helper(text);{e}'),
    ("typescript", 'const text: string = "a\u2028b";{e}helper(text);{e}'),
    ("go", 'package p{e}var text = "a\u2028b"{e}func f() {{ helper(text) }}{e}'),
])
def test_tree_sitter_evidence_line_domain_is_lf_bytes(language, template, ending):
    code = template.format(e=ending)
    item = payload(code, language, start_line=8)
    result = grounding._validate_result(analyze(item), item)
    assert result["status"] == "available"
    call, = [f for f in result["facts"] if f["kind"] == "call"]
    assert call["evidence"]["start_line"] == (10 if language == "go" else 9)


def test_one_invalid_batch_packet_does_not_discard_verified_sibling(monkeypatch, tmp_path):
    items = [payload("helper(x)"), payload('@route("/")\ndef f():\n    return helper(x)\n')]
    results = [analyze(item) for item in items]
    results[0]["code_sha256"] = "0" * 64
    monkeypatch.setattr(grounding.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, json.dumps({"results": results}), ""))
    executor = executor_stub()
    executor.container_args = lambda *a: ["synthetic-container"]
    got = grounding._analyze_batch(items, executor, tmp_path)
    assert got[0]["status"] == "unresolved" and got[0]["facts"] == []
    assert "fact_analysis_invalid_output" in got[0]["unknowns"]
    assert got[1] == results[1]


def test_invalid_singleton_probe_still_blocks_entire_extraction(monkeypatch):
    monkeypatch.setattr(grounding, "_prepare_parser", lambda scripts: {})
    monkeypatch.setattr(grounding, "_analyze", lambda item, *args: grounding._missing(item, "fact_analysis_invalid_output"))
    monkeypatch.setattr(grounding, "_analyze_batch", lambda *a: pytest.fail("must stop at failed probe"))
    private, public = grounding.extract_visible_facts([{"case_id": "case", **payload("helper(x)")}], executor=executor_stub())
    assert not public["parser_probe_passed"]
    assert private["case"]["status"] == "unresolved"
    assert "fact_parser_probe_failure" in private["case"]["unknowns"]


@pytest.mark.parametrize("failure", ["timeout", "nonzero", "malformed"])
def test_real_preflight_failure_kills_named_probe_with_two_second_bound(monkeypatch, failure):
    calls = []
    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[1] == "run":
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            return subprocess.CompletedProcess(command, int(failure == "nonzero"), "not valid probe JSON", "")
        output = executor.policy.image.split("@")[1] if command[1] == "image" else "synthetic-server"
        return subprocess.CompletedProcess(command, 0, output, "")
    executor = ContainerExecutor(run=fake_run)
    monkeypatch.setattr("sentinel.eval.sandbox.shutil.which", lambda name: "/synthetic/docker")
    monkeypatch.setattr(grounding, "_prepare_parser", lambda *a: pytest.fail("must stop before parser preparation"))
    private, public = grounding.extract_visible_facts([{"case_id": "case", **payload("helper(x)")}], executor=executor)
    assert private["case"]["status"] == "unresolved" and not public["isolation_available"]
    probe = next(command for command, _ in calls if command[1] == "run")
    name = probe[probe.index("--name") + 1]
    kills = [(command, kwargs) for command, kwargs in calls if command[1] == "kill"]
    assert len(kills) == 1 and kills[0][0][2] == name and kills[0][1]["timeout"] == 2


def test_fact_timeout_cleanup_is_bounded_and_idempotent(monkeypatch, tmp_path):
    calls = []
    executor = executor_stub()
    executor.container_args = lambda *a: ["synthetic-container"]
    executor._cli = lambda *a, **k: calls.append((a, k))
    tracked = grounding._TrackedExecutor(executor)
    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])
    monkeypatch.setattr(grounding.subprocess, "run", timeout)
    with pytest.raises(grounding.FactUnavailable, match="fact_analysis_timeout"):
        grounding._analyze_batch([payload("helper(x)")], tracked, tmp_path)
    tracked.cleanup()
    assert len(calls) == 1 and calls[0][0][0] == "kill" and calls[0][1] == {"timeout": 2}


@pytest.mark.parametrize("failure", [KeyboardInterrupt, SystemExit, OSError, UnicodeError])
def test_fact_client_interruption_cleans_daemon_container_without_swallowing_cancel(monkeypatch, tmp_path, failure):
    calls = []
    executor = SimpleNamespace(policy=SimpleNamespace(timeout_seconds=5),
                               container_args=lambda directory, name: ["synthetic-docker", "run", "--name", name],
                               _cli=lambda *args, **kwargs: calls.append((args, kwargs)))
    tracked = grounding._TrackedExecutor(executor)
    def interrupted(*args, **kwargs):
        raise failure("synthetic interruption")
    monkeypatch.setattr(grounding.subprocess, "run", interrupted)
    expected = grounding.FactUnavailable if issubclass(failure, (OSError, UnicodeError)) else failure
    with pytest.raises(expected):
        grounding._analyze_batch([payload("f(x)")], tracked, tmp_path)
    tracked.cleanup()
    assert tracked.last_container is None
    assert len(calls) == 1
    assert calls[0][0][0] == "kill" and calls[0][0][1].startswith("qsa-v7-facts-")
    assert calls[0][1] == {"timeout": 2}


def test_successful_fact_container_needs_no_cleanup_call(monkeypatch, tmp_path):
    executor = SimpleNamespace(policy=SimpleNamespace(timeout_seconds=5), container_args=lambda *a: ["synthetic"],
                               _cli=lambda *a, **k: pytest.fail("completed --rm invocation must not be killed"))
    tracked = grounding._TrackedExecutor(executor)
    item = payload("f(x)")
    monkeypatch.setattr(grounding.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a[0], 0, json.dumps({"results": [analyze(item)]}), ""))
    assert grounding._analyze_batch([item], tracked, tmp_path)[0]["status"] == "available"
    tracked.cleanup()


def test_real_offline_fact_worker_under_private_umask():
    """The supported Linux job must execute the actual new worker/container path."""
    executor = ContainerExecutor()
    try:
        executor.preflight()
    except IsolationUnavailable as exc:
        if os.environ.get("CI"):
            pytest.fail(f"required Linux sandbox unavailable: {exc}")
        pytest.skip("real pinned sandbox unavailable locally")
    samples = [
        {"case_id": "synthetic-python", **payload('@route("/x")\ndef f(x):\n    return helper(x)\n')},
        {"case_id": "synthetic-javascript", "language": "javascript", "code": 'function f(x) { return x.trim(); }', "start_line": 1},
        {"case_id": "synthetic-typescript", "language": "typescript", "code": 'function f(x: string) { return x.trim(); }', "start_line": 1},
        {"case_id": "synthetic-go", "language": "go", "code": 'func f(x string) string { return strings.TrimSpace(x) }', "start_line": 1},
    ]
    original = json.dumps(samples, sort_keys=True)
    previous = os.umask(0o077)
    try:
        private, public = grounding.extract_visible_facts(samples, executor=executor, time_budget_seconds=120)
    finally:
        os.umask(previous)
    assert public["isolation_available"] and public["parser_probe_passed"], public
    assert public["facts_available_cases"] == 4, {key: value["unknowns"] for key, value in private.items()}
    for packet in private.values():
        assert packet["status"] == "available" and packet["parser_proof"]
        assert any(fact["kind"] == "call" for fact in packet["facts"])
    assert json.dumps(samples, sort_keys=True) == original
