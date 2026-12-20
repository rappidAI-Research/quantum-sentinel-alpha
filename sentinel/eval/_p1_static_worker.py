"""Trusted, stdlib-only analyzer. Input is JSON data; NEVER imported or executed.

Executed only inside the existing offline read-only container sandbox. These
candidate rules are not a vulnerability detector or an interprocedural analysis.
"""
import ast
import io
import json
import re
import sys
import tokenize

SINKS = frozenset(("eval", "exec", "execute", "executemany", "query", "raw", "system", "popen",
                  "command", "open", "readfile", "sendfile", "redirect", "deserialize", "loads",
                  "render", "write", "writefile", "compile", "unmarshal", "parse", "extractall"))


def visible_calls(code, language):
    if language == "python":
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            # Excerpts can omit indentation/context: tokenize without evaluating.
            try:
                tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
                return [(a.string.casefold(), a.start[0]) for a, b in zip(tokens, tokens[1:])
                        if a.type == tokenize.NAME and b.string == "("], "python-tokenize"
            except (tokenize.TokenError, IndentationError):
                return [], "unparseable"
        return [(getattr(n.func, "attr", getattr(n.func, "id", "")).casefold(), n.lineno)
                for n in ast.walk(tree) if isinstance(n, ast.Call)], "python-ast"
    if language not in ("javascript", "typescript", "go"):
        return [], "unsupported"
    # Mask comments/quoted literals, preserving every newline and coordinate.
    pattern = r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\[\s\S]|[^"\\])*"|\'(?:\\[\s\S]|[^\'\\])*\'|`(?:\\[\s\S]|[^`\\])*`'
    masked = re.sub(pattern, lambda m: "".join("\n" if c == "\n" else " " for c in m[0]), code)
    ignored = {"if", "for", "while", "switch", "catch", "function", "func"}
    return [(m[1].casefold(), masked.count("\n", 0, m.start()) + 1)
            for m in re.finditer(r"\b([A-Za-z_$][\w$]*)\s*\(", masked) if m[1] not in ignored], "lexical-call-sites"


def propose(value):
    if set(value) != {"code", "language"} or not all(isinstance(v, str) for v in value.values()):
        raise ValueError("visible-only input required")
    code = value["code"]
    if not code or len(code.encode()) > 512_000 or len(code.splitlines()) > 20_000:
        return {"ranges": None, "missing": "static_input_limit", "screen": "abstain", "method": "none"}
    calls, method = visible_calls(code, value["language"])
    sinks = [(name, line) for name, line in calls if name in SINKS]
    candidates = sinks or calls
    lines = sorted({line for _, line in candidates})[:3]
    ranges = []
    for line in lines:
        start, end = max(1, line - 1), min(len(code.splitlines()), line + 1)
        if ranges and start <= ranges[-1][1] + 1:
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    return {"ranges": ranges or None, "missing": None if ranges else "static_no_candidate",
            "screen": "finding" if sinks else "abstain", "method": method}


if __name__ == "__main__":
    try:
        value = json.loads(sys.stdin.read(600_000))
        print(json.dumps(propose(value), sort_keys=True))
    except (ValueError, RecursionError, MemoryError):
        print(json.dumps({"ranges": None, "missing": "static_parse_failure", "screen": "abstain", "method": "none"}))
