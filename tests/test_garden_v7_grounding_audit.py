"""Synthetic parser regressions; no corpus source is executed or imported."""
import copy
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from sentinel.garden import v7_grounding as grounding
from sentinel.eval.sandbox import ContainerExecutor, IsolationUnavailable
from sentinel.garden._v7_fact_worker import VERSION, V2_VERSION, analyze
from sentinel.garden.v7_grounding import _validate_result


def packet(language, code):
    payload = {"language": language, "code": code, "start_line": 30, "fact_version": V2_VERSION}
    result = _validate_result(analyze(payload), payload)
    assert result["status"] == "available"
    assert result["relationships"] == []
    assert "security_or_safety_not_assessed" in result["unknowns"]
    return result


def text(code, fact):
    span = fact["evidence"]
    return code.encode()[span["start_byte"]:span["end_byte"]].decode()


@pytest.mark.parametrize("language", ["javascript", "typescript"])
@pytest.mark.parametrize("code,expected", [
    ("function f() { return helper(); }", ["function_declaration"]),
    ("class Box { run() { return helper(); } }", ["class_declaration", "method_definition"]),
    ("const f = function() { return helper(); };", ["function_expression"]),
    ("const Box = class { run() { return helper(); } };", ["class", "method_definition"]),
])
def test_keyword_tokens_are_not_definitions_but_anonymous_definitions_remain(language, code, expected):
    definitions = [f for f in packet(language, code)["facts"] if f["kind"] == "definition"]
    assert [f["ast_kind"] for f in definitions] == expected
    assert all(text(code, f) not in {"class", "function"} for f in definitions)


def test_go_closure_is_the_nearest_textual_definition():
    code = 'func outer() { callback := func() { helper("é") }; callback() }'
    facts = packet("go", code)["facts"]
    outer, closure = [f for f in facts if f["kind"] == "definition"]
    inner_call, outer_call = [f for f in facts if f["kind"] == "call"]
    assert closure["ast_kind"] == "func_literal"
    assert text(code, closure) == 'func() { helper("é") }'
    assert "symbol" not in closure
    for call, definition in [(inner_call, closure), (outer_call, outer), (closure, outer)]:
        assert call["enclosing_definition"] == {
            "ast_kind": definition["ast_kind"],
            "start_byte": definition["evidence"]["start_byte"],
            "end_byte": definition["evidence"]["end_byte"],
        }


def test_go_package_level_closure_has_a_definition_and_contained_call():
    code = "package p\nvar callback = func() { helper() }\n"
    facts = packet("go", code)["facts"]
    definition, = [f for f in facts if f["kind"] == "definition"]
    call, = [f for f in facts if f["kind"] == "call"]
    assert definition["ast_kind"] == "func_literal"
    assert definition["enclosing_definition"] is None
    assert call["enclosing_definition"]["ast_kind"] == "func_literal"
    assert call["evidence"]["start_line"] == call["evidence"]["end_line"] == 31


def test_typescript_abstract_class_contains_field_initializer_call():
    code = 'abstract class Box { field = helper("é"); abstract run(): void; }'
    facts = packet("typescript", code)["facts"]
    definition, = [f for f in facts if f["kind"] == "definition"]
    call, = [f for f in facts if f["kind"] == "call"]
    assert definition["ast_kind"] == "abstract_class_declaration"
    assert definition["symbol"] == "Box"
    assert text(code, definition) == code
    assert call["enclosing_definition"] == {
        "ast_kind": "abstract_class_declaration", "start_byte": 0, "end_byte": len(code.encode())}


@pytest.mark.parametrize("language,code,expected", [
    ("python", '@decorate("é")\nclass Box:\n    def run(self):\n        return helper()\n',
     "f36663804f10230a9099b14158b24b2a4556cdf04e288f220905fe1f95244ffc"),
    ("javascript", "class Box { run() { return helper(); } }\nfunction f() {}",
     "94eb490ca9582b1a0bb5068e07d6317078738db04459289cc60bb02d6cac3d8c"),
    ("typescript", "abstract class Box { field = helper(); abstract run(): void; }",
     "9344183806cededda455217e1df9c2d78f8e2914326af4b5ca9225dbe3a4e39d"),
    ("go", 'func outer() { callback := func() { helper("é") }; callback() }',
     "bffde7c4fc35f734d36f6fdd981235dca9fd6abeeeab5eb53728408bd2ea072f"),
    ("python", "def broken(:", "384f435bb11f9da4cd279f06ad131be3733a4d1d4aa8f3900bc082b14681bfba"),
    ("rust", "fn main() {}", "e78f0ad417a85de9f3fcc5ab1248431d9e4362612e7ee21e233b7d57eb056501"),
])
def test_legacy_replay_matches_pre_audit_packets(language, code, expected):
    # Golden hashes captured from d5c2abc's trusted worker on these synthetic
    # snippets. Normalize only the host Python version, not fact content/IDs.
    payload = {"language": language, "code": code, "start_line": 30}
    result = analyze(payload)
    assert result == analyze({**payload, "fact_version": VERSION})
    assert _validate_result(result, payload) == result
    result["parser_proof"]["python_version"] = "<runtime>"
    serialized = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(serialized.encode()).hexdigest() == expected


@pytest.mark.parametrize("mutation", [
    lambda r, legacy: r.update(version=VERSION),
    lambda r, legacy: r["facts"][0].update(id=legacy["facts"][0]["id"]),
    lambda r, legacy: r["parser_proof"].update(grammar="javascript"),
    lambda r, legacy: r["parser_proof"].update(engine="garden-tree-sitter"),
    lambda r, legacy: r.update(code_sha256="0" * 64),
    lambda r, legacy: r["facts"][0]["evidence"].update(sha256="0" * 64),
])
def test_v2_packet_version_ids_parser_proof_and_source_hash_remain_bound(mutation):
    payload = {"language": "python", "code": "helper()", "start_line": 1}
    legacy = analyze(payload)
    selected = {**payload, "fact_version": V2_VERSION}
    result = analyze(selected)
    assert result["facts"][0]["id"] != legacy["facts"][0]["id"]
    assert _validate_result(result, selected) == result
    mutation(result, legacy)
    with pytest.raises(grounding.FactUnavailable, match="invalid_output"):
        _validate_result(result, selected)


@pytest.mark.parametrize("version", [VERSION, V2_VERSION])
@pytest.mark.parametrize("fail_batch", [False, True])
def test_explicit_version_reaches_probes_batches_and_unresolved_packets(monkeypatch, version, fail_batch):
    executor = SimpleNamespace(isolated=True, preflight=lambda: None,
                               policy=SimpleNamespace(sha256=lambda: "synthetic", timeout_seconds=5))
    monkeypatch.setattr(grounding, "_prepare_parser", lambda scripts: {})
    seen = []

    def probe(payload, *args):
        seen.append(copy.deepcopy(payload))
        assert payload.get("fact_version", VERSION) == version
        return _validate_result(analyze(payload), payload)

    def batch(payloads, *args):
        if fail_batch:
            assert all(p.get("fact_version", VERSION) == version for p in payloads)
            raise grounding.FactUnavailable("fact_analysis_timeout")
        return [probe(p) for p in payloads]

    monkeypatch.setattr(grounding, "_analyze", probe)
    monkeypatch.setattr(grounding, "_analyze_batch", batch)
    private, public = grounding.extract_visible_facts(
        [{"case_id": "case", "language": "javascript", "code": "function f() {}"}],
        executor=executor, fact_version=version)
    assert public["version"] == private["case"]["version"] == version
    assert public["parser_probe_passed"]
    assert len(seen) == (4 if fail_batch else 5)
    assert private["case"]["status"] == ("unresolved" if fail_batch else "available")
    if version == VERSION:
        assert all(set(p) == {"language", "code", "start_line"} for p in seen)


def test_unknown_version_refused_before_sandbox_launch():
    with pytest.raises(ValueError, match="unsupported_fact_version"):
        grounding.extract_visible_facts([], fact_version="garden-v7-visible-ast-v999")
    with pytest.raises(ValueError, match="unsupported_fact_version"):
        analyze({"language": "python", "code": "helper()", "start_line": 1, "fact_version": "future"})


def test_real_v2_sandbox_preserves_version_and_corrected_definition_spans():
    """The Linux CI sandbox remains authoritative for the production path."""
    executor = ContainerExecutor()
    try:
        executor.preflight()
    except IsolationUnavailable as exc:
        if os.environ.get("CI"):
            pytest.fail(f"required Linux sandbox unavailable: {exc}")
        pytest.skip("real pinned sandbox unavailable locally")
    samples = [
        {"case_id": "python", "language": "python", "code": "def f():\n    helper()\n"},
        {"case_id": "javascript", "language": "javascript", "code": "function f() { helper(); }"},
        {"case_id": "typescript", "language": "typescript", "code": "abstract class Box { field = helper(); }"},
        {"case_id": "go", "language": "go", "code": "package p\nvar f = func() { helper() }"},
    ]
    original = copy.deepcopy(samples)
    previous = os.umask(0o077)
    try:
        private, public = grounding.extract_visible_facts(samples, executor=executor,
                                                          fact_version=V2_VERSION, time_budget_seconds=120)
    finally:
        os.umask(previous)
    assert public["parser_probe_passed"] and public["isolation_available"]
    assert public["version"] == V2_VERSION
    assert public["facts_available_cases"] == 4
    expected = {"python": "FunctionDef", "javascript": "function_declaration",
                "typescript": "abstract_class_declaration", "go": "func_literal"}
    for row in samples:
        result = private[row["case_id"]]
        assert result["version"] == V2_VERSION
        definitions = [f for f in result["facts"] if f["kind"] == "definition"]
        assert len(definitions) == 1 and definitions[0]["ast_kind"] == expected[row["case_id"]]
        call, = [f for f in result["facts"] if f["kind"] == "call"]
        assert call["enclosing_definition"]["ast_kind"] == expected[row["case_id"]]
    assert samples == original
