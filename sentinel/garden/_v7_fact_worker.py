"""Bounded syntactic facts. Production runs only inside the offline sandbox.

Source is parser input, never a module, executable, build or dependency request.
Only exact syntax is asserted; name resolution and security semantics are unknown.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import textwrap
from pathlib import Path

VERSION = "garden-v7-visible-ast-v1"
V2_VERSION = "garden-v7-visible-ast-v2"
FACT_VERSIONS = (VERSION, V2_VERSION)
MAX_SOURCE_BYTES = 128_000
MAX_FACTS = 256
MAX_NODES = 50_000
MAX_BATCH_RECORDS = 16
MAX_BATCH_BYTES = 512_000
CLAIMS = {
    "definition": "A definition occurs in the visible syntax.",
    "import": "An import occurs in the visible syntax; its target is not resolved.",
    "call": "A call expression occurs in the visible syntax; its target is not resolved.",
    "control": "A control construct occurs in the visible syntax; reachability is not established.",
    "operation": "An operation occurs in the visible syntax; its runtime effect is not established.",
}
UNKNOWNS = ["name_resolution_and_shadowing_unresolved", "scoped_methods_and_dynamic_dispatch_unresolved",
            "data_flow_not_proven", "control_flow_reachability_not_proven",
            "attacker_control_not_proven", "security_or_safety_not_assessed", "cross_file_context_not_read"]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fact_id(code_hash, kind, ast_kind, start, end, *, version=VERSION):
    return "vf_" + digest(json.dumps([version, code_hash, kind, ast_kind, start, end], separators=(",", ":")).encode())[:24]


def _python_nodes(code):
    # Garden excerpts can begin at an indented method. Dedent only for parsing;
    # every emitted coordinate maps back to the untouched original UTF-8 bytes.
    parsed_text = textwrap.dedent(code)
    # AST coordinates count LF/CRLF, not Unicode string characters such as
    # U+2028, U+2029 or vertical tabs (which str.splitlines would split).
    # Bare CR uses another AST line domain; refuse it rather than misbind bytes.
    if "\r" in code.replace("\r\n", ""):
        raise ValueError("unsupported_line_terminator")
    original_rows = code.split("\n")
    parsed_rows = parsed_text.split("\n")
    offsets, cursor = [], 0
    for row in original_rows:
        offsets.append(cursor)
        cursor += len(row.encode()) + 1
    removed = [len(a.encode()) - len(b.encode()) for a, b in zip(original_rows, parsed_rows)]
    tree = ast.parse(parsed_text)
    def span(node):
        return {"ast_kind": type(node).__name__,
                "start_byte": offsets[node.lineno - 1] + removed[node.lineno - 1] + node.col_offset,
                "end_byte": offsets[node.end_lineno - 1] + removed[node.end_lineno - 1] + node.end_col_offset}
    stack = [(tree, None)]
    visited = 0
    while stack:
        node, enclosing = stack.pop()
        visited += 1
        if visited > MAX_NODES:
            raise ValueError("node_limit")
        child_enclosing = span(node) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)) else enclosing
        decorators = {id(child) for child in getattr(node, "decorator_list", [])}
        # Python attaches decorators to the definition AST, but their source
        # precedes its span. Preserve the surrounding definition for them; a
        # decorator is not textually contained by the function/class it decorates.
        stack.extend((child, enclosing if id(child) in decorators else child_enclosing)
                     for child in reversed(list(ast.iter_child_nodes(node))))
        kind = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            kind = "definition"
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            kind = "import"
        elif isinstance(node, ast.Call):
            kind = "call"
        elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar,
                               ast.With, ast.AsyncWith, ast.Match, ast.Return, ast.Raise,
                               ast.Break, ast.Continue, ast.Assert, ast.Yield, ast.YieldFrom)):
            kind = "control"
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.BinOp, ast.UnaryOp,
                               ast.BoolOp, ast.Compare, ast.Subscript, ast.Await, ast.NamedExpr)):
            kind = "operation"
        if kind is None:
            continue
        start = offsets[node.lineno - 1] + removed[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + removed[node.end_lineno - 1] + node.end_col_offset
        attributes = {"enclosing_definition": enclosing}
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            attributes["symbol"] = node.name
        if isinstance(node, ast.Call):
            attributes["callee_form"] = "bare_name" if isinstance(node.func, ast.Name) else "member" if isinstance(node.func, ast.Attribute) else "dynamic"
        yield kind, type(node).__name__, start, end, node.lineno, node.end_lineno, attributes


def _tree_nodes(language, code, *, version=VERSION):
    # The production mount contains trusted copies prepared by the existing P2
    # helper. Test-only in-process imports never touch a scanned project.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import _p2_syntax as syntax
    except ModuleNotFoundError:
        from sentinel.garden import syntax
    source = syntax.Source(language, code)
    if source.root.has_error:
        raise SyntaxError("parse_failure")
    definitions = syntax.FUNCTION_NODES | syntax.GO_FUNCTION_NODES | {"class_declaration", "class", "type_declaration"}
    if version == V2_VERSION:
        definitions |= {"func_literal", "abstract_class_declaration"}
    controls = {"if_statement", "for_statement", "for_in_statement", "while_statement", "do_statement", "switch_statement",
                "expression_switch_statement", "type_switch_statement", "select_statement", "try_statement", "catch_clause",
                "return_statement", "throw_statement", "break_statement", "continue_statement", "defer_statement", "go_statement"}
    operations = {"assignment_expression", "assignment_statement", "augmented_assignment_expression", "binary_expression",
                  "unary_expression", "update_expression", "index_expression", "subscript_expression", "await_expression",
                  "short_var_declaration", "variable_declarator", "send_statement", "inc_statement", "dec_statement"}
    for index, node in enumerate(source.walk()):
        if index >= MAX_NODES:
            raise ValueError("node_limit")
        # The walker also visits anonymous keyword tokens. In the pinned
        # grammars, `class` and `function` can name both a definition node and
        # its keyword token; only named syntax nodes describe definitions.
        # V1 replay remains exact for already-bound annotation packets.
        if version == V2_VERSION and not node.is_named:
            continue
        kind = ("definition" if node.type in definitions else "import" if node.type in {"import_declaration", "import_statement"}
                else "call" if node.type in {"call_expression", "new_expression"} else "control" if node.type in controls
                else "operation" if node.type in operations else None)
        if kind is None:
            continue
        enclosing = node.parent
        while enclosing is not None and enclosing.type not in definitions:
            enclosing = enclosing.parent
        attributes = {"enclosing_definition": None if enclosing is None else
                      {"ast_kind": enclosing.type, "start_byte": enclosing.start_byte, "end_byte": enclosing.end_byte}}
        name = node.child_by_field_name("name")
        if kind == "definition" and name is not None and name.type in {"identifier", "type_identifier", "property_identifier", "field_identifier"}:
            attributes["symbol"] = source.node_text(name)
        if kind == "call":
            target = node.child_by_field_name("function") or node.child_by_field_name("constructor")
            attributes["callee_form"] = "bare_name" if target is not None and target.type == "identifier" else "member" if target is not None and target.type in {"member_expression", "selector_expression"} else "dynamic"
        yield kind, node.type, node.start_byte, node.end_byte, source.first_line(node), source.last_line(node), attributes


def analyze(payload):
    required = {"language", "code", "start_line"}
    if not isinstance(payload, dict) or not required <= set(payload) <= required | {"fact_version"}:
        raise ValueError("visible_only_payload_required")
    version = payload.get("fact_version", VERSION)
    if version not in FACT_VERSIONS:
        raise ValueError("unsupported_fact_version")
    language, code, start_line = payload["language"], payload["code"], payload["start_line"]
    if not isinstance(language, str) or not isinstance(code, str) or type(start_line) is not int or not 1 <= start_line <= 10_000_000:
        raise ValueError("invalid_visible_input")
    raw = code.encode("utf-8")
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("source_limit")
    result = {"version": version, "code_sha256": digest(raw), "status": "unresolved", "facts": [], "relationships": [],
              "unknowns": list(UNKNOWNS), "parser_proof": {"python_version": sys.version.split()[0], "engine": "none", "grammar": language}}
    if language not in {"python", "javascript", "typescript", "go"}:
        result["unknowns"].append("unsupported_language")
        return result
    result["parser_proof"]["engine"] = "python-ast" if language == "python" else "garden-tree-sitter"
    try:
        nodes = list(_python_nodes(code) if language == "python" else _tree_nodes(language, code, version=version))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        result["unknowns"].append("source_parse_failure_or_limit")
        return result
    nodes.sort(key=lambda n: (n[2], n[3], n[0], n[1]))
    for kind, ast_kind, start, end, first, last, attributes in nodes[:MAX_FACTS]:
        result["facts"].append({"id": fact_id(result["code_sha256"], kind, ast_kind, start, end, version=version), "kind": kind,
                                "ast_kind": ast_kind, "claim": CLAIMS[kind], **attributes,
                                "evidence": {"start_byte": start, "end_byte": end, "start_line": start_line + first - 1,
                                             "end_line": start_line + last - 1, "sha256": digest(raw[start:end])}})
    if len(nodes) > MAX_FACTS:
        result["unknowns"].append("fact_limit_partial_coverage")
    if not result["facts"]:
        result["unknowns"].append("no_supported_syntax_facts")
    result["status"] = "available"
    return result


def analyze_batch(payload):
    if not isinstance(payload, dict) or set(payload) != {"excerpts"} or not isinstance(payload["excerpts"], list):
        raise ValueError("visible_only_batch_required")
    rows = payload["excerpts"]
    if not 1 <= len(rows) <= MAX_BATCH_RECORDS or sum(len(row.get("code", "").encode()) for row in rows) > MAX_BATCH_BYTES:
        raise ValueError("batch_limit")
    return {"results": [analyze(row) for row in rows]}


if __name__ == "__main__":
    try:
        value = analyze_batch(json.loads(sys.stdin.read(4_000_000)))
        print(json.dumps(value, sort_keys=True, ensure_ascii=False))
    except (ValueError, TypeError, UnicodeError, RecursionError, MemoryError):
        # Do not echo source, exception text or payload values to logs.
        print(json.dumps({"error": "invalid_visible_payload"}))
