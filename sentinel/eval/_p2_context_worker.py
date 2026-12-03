"""Trusted P2 parser using the existing pinned Garden grammars. Scanned source is data, never executed/imported.

Run only in the existing offline container in production. Conservative direct,
same-file named callees are candidates, not a complete call graph or safety proof.
"""
import ast
import hashlib
import io
import json
import sys
import textwrap
import tokenize
from pathlib import Path

# Production mounts only these trusted modules/packages, never source repositories.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import _p2_syntax as syntax
except ModuleNotFoundError:
    from sentinel.garden import syntax


class BindingError(ValueError):
    pass

MAX_SOURCE = 1_000_000
MAX_BLOCK = 32_000


def _mask(text, language, strings=False):
    """Remove comment prose, preserving coordinates and executable string literals."""
    if language == "python":
        rows = text.splitlines(keepends=True)
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        spans = [(t.start, t.end) for t in tokens if t.type == tokenize.COMMENT or strings and t.type == tokenize.STRING]
        for (a, x), (b, y) in reversed(spans):
            for n in range(a, b + 1):
                start = x if n == a else 0
                end = y if n == b else len(rows[n - 1].rstrip("\r\n"))
                rows[n - 1] = rows[n - 1][:start] + " " * (end - start) + rows[n - 1][end:]
        return "".join(rows)
    parsed = syntax.parse(language, text)
    result = list(text)
    nodes = list(syntax.comments(parsed))
    if strings:
        nodes.extend(syntax.literals(parsed))
    for node in nodes:
        start, end = parsed.span(node)
        for index in range(start, end):
            if result[index] not in "\r\n":
                result[index] = " "
    return "".join(result)


def _tokens(text, language):
    # Garden can remove comment-only fix prose, but does not rewrite code.
    # Preserve indentation and nonempty line boundaries (Python / JS ASI).
    return [line.rstrip() for line in _mask(text, language).splitlines() if line.strip()]


def _clean(text, language):
    result = _mask(text, language)
    if language == "python":
        tree = ast.parse(textwrap.dedent(result))
        lines = result.splitlines(keepends=True)
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                # Inline docstrings share a line with executable statements.
                # Removing the entire line would delete semantics. Refuse that
                # uncommon candidate rather than rewriting the statement.
                first, last = body[0].lineno, body[0].end_lineno
                start = len(lines[first - 1].encode()[:body[0].col_offset].decode())
                end = len(lines[last - 1].encode()[:body[0].end_col_offset].decode())
                if lines[first - 1][:start].strip() or lines[last - 1][end:].strip():
                    raise ValueError("inline docstring is not a standalone prose line")
                for n in range(first, last + 1):
                    lines[n - 1] = "".join(c if c in "\r\n" else " " for c in lines[n - 1])
        result = "".join(lines)
    # Carry an exact character-removal proof so the host can reconstruct the
    # output from pinned source without parsing source outside isolation.
    assert len(result) == len(text)
    removed = []
    for index, (before, after) in enumerate(zip(text, result)):
        if before == after:
            continue
        assert after == " "
        if removed and removed[-1][1] == index:
            removed[-1][1] = index + 1
        else:
            removed.append([index, index + 1])
    return "\n".join(line.rstrip() for line in result.splitlines()).strip() + "\n", removed


def _python_candidates(source, code):
    tree = ast.parse(source)
    excerpt = ast.parse(textwrap.dedent(code))
    calls = [(n.lineno, n.col_offset, n.func.id) for n in ast.walk(excerpt) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    # Any local binding is conservatively ambiguous. Definition names themselves
    # only matter when they collide with a candidate from outside the excerpt.
    bound = {n.id for n in ast.walk(excerpt) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    bound.update(n.arg for n in ast.walk(excerpt) if isinstance(n, ast.arg))
    bound.update(n.name for n in ast.walk(excerpt) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
    # These bindings are stored as strings by Python's AST, not Name(Store).
    bound.update(n.name for n in ast.walk(excerpt)
                 if isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and n.name)
    bound.update(n.rest for n in ast.walk(excerpt) if isinstance(n, ast.MatchMapping) and n.rest)
    for node in ast.walk(excerpt):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update(a.asname or a.name.split(".")[0] for a in node.names)
    definitions = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions.setdefault(node.name, []).append(None if node.decorator_list else (node.lineno, node.end_lineno))
        elif isinstance(node, (ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            # Redefinition or import collisions are not statically resolved here.
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                    definitions.setdefault(child.id, []).append(None)
            if isinstance(node, (ast.ClassDef,)):
                definitions.setdefault(node.name, []).append(None)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    definitions.setdefault(alias.asname or alias.name.split(".")[0], []).append(None)
    # Conditional/global rebinding is not resolved. A broad collision scan is
    # intentionally conservative even if a same-named binding is in another scope.
    top_functions = {id(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in definitions:
            definitions[node.id].append(None)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(node) not in top_functions and node.name in definitions:
            definitions[node.name].append(None)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name in definitions:
            definitions[node.name].append(None)
        elif isinstance(node, ast.MatchMapping) and node.rest in definitions:
            definitions[node.rest].append(None)
    return [(line, column, name, definitions[name][0]) for line, column, name in sorted(calls)
            if name not in bound and len(definitions.get(name, [])) == 1 and definitions[name][0]], "python-ast-direct-top-level"


def _tree_candidates(source, ranges, language):
    parsed = syntax.parse(language, source)
    if parsed.root.has_error:
        raise ValueError("full source is not parseable by the pinned grammar")
    definitions = {}
    for fn in syntax.functions(parsed):
        if fn.kind not in ("declaration", "go_function", "variable"):
            continue
        parent = fn.node.parent
        allowed = {"export_statement", "lexical_declaration", "variable_declaration", "variable_declarator"}
        while parent is not None and parent.type in allowed:
            parent = parent.parent
        if parent != parsed.root:
            continue
        name_node = fn.node.child_by_field_name("name")
        if name_node is None and fn.node.parent is not None:
            name_node = fn.node.parent.child_by_field_name("name")
        if name_node is not None:
            definitions.setdefault(fn.name, []).append((fn, name_node.id))
    calls = [call for call in syntax.calls(parsed) if call.receiver is None]
    call_ids = {call.callee.id for call in calls}
    candidates = []
    for call in calls:
        if not any(a <= call.line <= b for a, b in ranges) or len(definitions.get(call.name, [])) != 1:
            continue
        fn, name_id = definitions[call.name][0]
        # Every same-name identifier must be the one definition or a bare call.
        # Rebinding, aliases, parameter shadowing and dynamic use are noncoverage.
        if any(node.id != name_id and node.id not in call_ids for node in syntax.identifiers(parsed, call.name)):
            continue
        candidates.append((call.line, call.callee.start_byte, call.name, (fn.start, fn.end)))
    return sorted(candidates), "garden-tree-sitter-direct-top-level-candidate"


def analyze(value):
    if set(value) != {"source", "code", "context", "language", "ranges"}:
        raise ValueError("visible-only payload required")
    source, code, language = value["source"], value["code"], value["language"]
    if not all(isinstance(value[k], str) for k in ("source", "code", "context", "language")) or len(source.encode()) > MAX_SOURCE:
        raise ValueError("source limit")
    if language not in ("python", "javascript", "typescript", "go"):
        return {"blocks": [], "missing": "unsupported_language", "method": "none"}
    ranges = value["ranges"]
    lines = source.splitlines()
    previous = 0
    for bounds in ranges:
        if not isinstance(bounds, list) or len(bounds) != 2 or any(type(n) is not int for n in bounds) or not previous < bounds[0] <= bounds[1] <= len(lines):
            raise BindingError("invalid source coordinates")
        previous = bounds[1]
    if not ranges:
        raise BindingError("missing coordinates")
    reconstructed = "\n\n".join("\n".join(lines[a - 1:b]) for a, b in ranges) + "\n"
    if _tokens(reconstructed, language) != _tokens(code, language):
        raise BindingError("excerpt does not match pinned source")
    candidates, method = _python_candidates(source, code) if language == "python" else _tree_candidates(source, ranges, language)
    blocks, seen = [], set()
    for _, _, name, (start, end) in candidates:
        if name in seen or any(start <= b and a <= end for a, b in ranges):
            continue
        seen.add(name)
        text, removed = _clean("\n".join(lines[start - 1:end]) + "\n", language)
        if len(text.encode()) > MAX_BLOCK or text.strip() in code or text.strip() in value["context"]:
            continue
        blocks.append({"text": text, "kind": "same_file_direct_callee", "start_line": start, "end_line": end,
                       "sha256": hashlib.sha256(text.encode()).hexdigest(), "removed_spans": removed})
        if len(blocks) == 8:
            break
    return {"blocks": blocks, "missing": None if blocks else "no_independent_definition", "method": method}


if __name__ == "__main__":
    try:
        print(json.dumps(analyze(json.loads(sys.stdin.read(3_000_000))), sort_keys=True))
    except BindingError:
        print(json.dumps({"blocks": [], "missing": "source_binding_failure", "method": "none"}))
    except (ValueError, SyntaxError, RecursionError, MemoryError, tokenize.TokenError, IndentationError):
        print(json.dumps({"blocks": [], "missing": "source_parse_failure", "method": "none"}))
