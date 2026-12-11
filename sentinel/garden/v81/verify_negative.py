"""Semantic verification of property-scoped negatives (Garden v8.1 B4).

The structural miner (sentinel.garden.v81.negatives) proposes a function, an access sink and a safeguard. This module
decides whether the safeguard *governs the value the sink receives*. Anything it cannot establish is rejected with
a reason; it never turns uncertainty into a negative label.

Python (AST, intraprocedural, straight-line reasoning over the function body):

- inline:   the sink argument is (or contains as its outermost wrapper of a variable) a call of the safeguard.
- assigned: `v = safeguard(...)` executes before the sink in the same or an enclosing block, the sink argument is
            exactly `v`, and `v` is not rebound between the two (assignment, augmented assignment, loop or with
            target, walrus, deletion).
- exit:     `if not safeguard(x, ...): raise/return/continue/break` (the whole branch terminates) precedes the sink
            in the same or an enclosing block, the sink argument is exactly `x`, and `x` is not rebound in between.
- nested:   the sink lies in the body (not the else branch) of `if safeguard(x, ...):` and receives exactly `x`.
- path containment (startswith/HasPrefix/commonpath/is_relative_to): additionally, the checked value must be
  assigned from a normalizer (realpath/abspath/normpath/resolve) before the check, and the base must not be a literal.

Go and JavaScript: only `sink(..., safeguard(x), ...)` (the safeguard call is a whole argument of the sink call) is
accepted; every other relation is rejected as "unverifiable_without_language_dataflow".

Assumptions stated with every accepted negative: the safeguard implementation is correct for the property (catalogued
library function or the repository's own fix-introduced function), aliasing through containers and other functions
is not modeled, and the scope is the family's property only.
"""
from __future__ import annotations

import ast
import re
from typing import Any

NORMALIZERS = {"realpath", "abspath", "normpath", "resolve", "normcase"}
CONTAINMENT = {"startswith", "is_relative_to", "relative_to", "commonpath", "is_in_or_equal", "clean_path",
               "safe_join", "isSubPath", "is_subpath"}
TERMINATORS = (ast.Return, ast.Raise, ast.Continue, ast.Break)


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        f = node.func
        return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
    return None


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and _call_name(n) == name]


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _bound(node: ast.AST) -> set[str]:
    """Names (re)bound by one statement."""
    out: set[str] = set()
    targets: list[ast.AST] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        targets = [node.target]
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        targets = [i.optional_vars for i in node.items if i.optional_vars is not None]
    elif isinstance(node, ast.Delete):
        targets = node.targets
    for t in targets:
        out |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    out |= {n.target.id for n in ast.walk(node) if isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name)}
    return out


def _terminates(body: list[ast.stmt]) -> bool:
    return bool(body) and isinstance(body[-1], TERMINATORS)


def _path_to(root: ast.AST, target: ast.AST) -> list[tuple[ast.AST, str, int]] | None:
    """(container, field, index) steps from root to target through statement lists."""
    for field in ("body", "orelse", "finalbody", "handlers"):
        block = getattr(root, field, None)
        if not isinstance(block, list):
            continue
        for i, stmt in enumerate(block):
            if stmt is target or any(n is target for n in ast.walk(stmt)):
                deeper = _path_to(stmt, target)
                return [(root, field, i)] + (deeper or [])
    return None


def _statements_before(fn: ast.AST, sink_stmt_path: list[tuple[ast.AST, str, int]]) -> list[tuple[ast.stmt, int]]:
    """Statements that execute before the sink on every path that reaches it: earlier siblings at every level of
    nesting (depth recorded), excluding the else-branch semantics handled by the caller."""
    out = []
    for depth, (container, field, index) in enumerate(sink_stmt_path):
        for stmt in getattr(container, field)[:index]:
            out.append((stmt, depth))
    return out


def _sink_argument(call: ast.Call) -> ast.AST | None:
    args = list(call.args) + [k.value for k in call.keywords]
    return args[0] if args else None


def _rebinds_between(stmts: list[ast.stmt], start: ast.stmt, name: str) -> bool:
    seen = False
    for s in stmts:
        if s is start:
            seen = True
            continue
        if seen and name in {n for sub in ast.walk(s) if isinstance(sub, ast.stmt) for n in _bound(sub)}:
            return True
    return False


def _normalized_before(stmts: list[ast.stmt], check: ast.stmt, name: str) -> bool:
    for s in stmts:
        if s is check:
            return False
        if isinstance(s, ast.Assign) and name in _bound(s) and any(_call_name(c) in NORMALIZERS for c in ast.walk(s.value)
                                                                   if isinstance(c, ast.Call)):
            return True
    return False


def _literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) or (isinstance(node, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) for e in node.elts))


def verify_python(source: str, sink_name: str, sink_line: int, safeguard: str, guard_line: int) -> dict[str, Any]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"verified": False, "reason": "unparsable"}
    fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not fns:
        return {"verified": False, "reason": "no_function"}
    fn = fns[0]
    sinks = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and _call_name(c) == sink_name and c.lineno == sink_line]
    if not sinks:
        return {"verified": False, "reason": "sink_not_found"}
    sink = sinks[0]
    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and n is not fn and any(m is sink for m in ast.walk(n))
           for n in ast.walk(fn)):
        return {"verified": False, "reason": "sink_in_nested_function"}
    arg = _sink_argument(sink)
    if arg is None:
        return {"verified": False, "reason": "sink_without_argument"}
    # inline: the safeguard call is the sink argument itself or wraps it (e.g. open(safe_join(base, p)))
    if isinstance(arg, ast.Call) and _call_name(arg) == safeguard:
        if safeguard in CONTAINMENT - {"safe_join", "clean_path"}:
            return {"verified": False, "reason": "boolean_check_used_as_value"}
        return {"verified": True, "relation": "inline"}
    if not isinstance(arg, ast.Name):
        return {"verified": False, "reason": "sink_argument_is_not_the_protected_value"}
    value = arg.id
    path = _path_to(fn, sink)
    if not path:
        return {"verified": False, "reason": "control_flow_unresolved"}
    before = _statements_before(fn, path)
    flat = [s for s, _ in before]
    # nested: sink inside the body of an `if` whose test calls the safeguard on the value
    for container, field, _ in path:
        if isinstance(container, ast.If) and field == "body":
            for c in _calls(container.test, safeguard):
                if value in _names(c) and not isinstance(container.test, ast.UnaryOp):
                    return _containment_ok(safeguard, c, flat, container, value, "nested")
    # assigned / exit: earlier statements on the sink's path
    for stmt, _ in reversed(before):
        if isinstance(stmt, ast.Assign) and value in _bound(stmt) and any(c for c in _calls(stmt.value, safeguard)):
            if safeguard in CONTAINMENT - {"safe_join", "clean_path"}:
                return {"verified": False, "reason": "boolean_check_used_as_value"}
            if _rebinds_between(flat, stmt, value):
                return {"verified": False, "reason": "protected_value_rebound_before_sink"}
            return {"verified": True, "relation": "assigned"}
        if isinstance(stmt, ast.If) and _terminates(stmt.body) and isinstance(stmt.test, ast.UnaryOp) \
                and isinstance(stmt.test.op, ast.Not):
            for c in _calls(stmt.test, safeguard):
                if value in _names(c):
                    if _rebinds_between(flat, stmt, value):
                        return {"verified": False, "reason": "protected_value_rebound_before_sink"}
                    return _containment_ok(safeguard, c, flat, stmt, value, "exit")
        if value in _bound(stmt):
            earlier = flat[:flat.index(stmt)]
            guarded = any(value in _names(c) or (isinstance(e, ast.Assign) and value in _bound(e))
                          for e in earlier for c in _calls(e, safeguard))
            return {"verified": False, "reason": "protected_value_rebound_before_sink" if guarded
                    else "value_bound_without_safeguard_before_sink"}
    return {"verified": False, "reason": "no_governing_safeguard"}


def _containment_ok(safeguard: str, call: ast.Call, flat: list[ast.stmt], check: ast.stmt, value: str, relation: str) -> dict[str, Any]:
    if safeguard in {"startswith", "is_relative_to", "relative_to", "commonpath"}:
        base = call.args[0] if call.args else None
        if base is None or _literal(base):
            return {"verified": False, "reason": "containment_against_a_literal"}
        if not _normalized_before(flat, check, value):
            return {"verified": False, "reason": "containment_without_normalization"}
    return {"verified": True, "relation": relation}


_OUTER = re.compile(r"^\s*(?:[\w.]+\.)?(?P<name>\w+)\s*\(")


def _top_level_arguments(text: str) -> list[str]:
    t = text.strip()
    if t.startswith("(") and t.endswith(")") and _matching(t, 0) == len(t) - 1:
        t = t[1:-1]
    args, depth, cur, quote = [], 0, [], None
    for ch in t:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'`":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    args.append("".join(cur).strip())
    return [a for a in args if a]


def _matching(text: str, open_index: int) -> int:
    depth, quote = 0, None
    for i in range(open_index, len(text)):
        ch = text[i]
        if quote:
            quote = None if ch == quote else quote
            continue
        if ch in "\"'`":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def verify_inline_text(arguments: str, safeguard: str) -> dict[str, Any]:
    """Go/JavaScript: one whole top-level argument of the sink call is exactly a call of the safeguard."""
    for a in _top_level_arguments(arguments):
        m = _OUTER.match(a)
        if m and m.group("name") == safeguard and _matching(a, m.end() - 1) == len(a.rstrip()) - 1:
            return {"verified": True, "relation": "inline"}
    return {"verified": False, "reason": "unverifiable_without_language_dataflow"}


def verify(candidate: dict[str, Any], unit_source: str, sink_arguments: str | None = None) -> dict[str, Any]:
    e = candidate["evidence"]
    if candidate["language"] == "python":
        import textwrap
        offset = candidate["lines"][0] - 1
        result = verify_python(textwrap.dedent(unit_source), e["sink"], e["sink_line"] - offset, e["safeguard"],
                               e["safeguard_line"] - offset)
    else:
        result = verify_inline_text(sink_arguments or "", e["safeguard"])
    result["assumptions"] = ["the safeguard implementation is correct for the family's property",
                             "aliasing through containers and other functions is not modeled",
                             "the label is scoped to the family's property, not global safety"]
    return result
