"""Deterministic, label-blind program-context reconstruction for Python, JavaScript, TypeScript and Go.

One procedure is applied unchanged to the vulnerable and to the corrected repository tree. It never
reads the label, the CVE text or the patch (the oracle condition, `oracle_units`, is a separate
diagnostic that does). Starting from the function under analysis it collects:

- direct callees resolved to repository definitions (same file; same Go package; Python modules and
  JavaScript/TypeScript files imported by relative or package path);
- callers of the function in the same file, package or importing modules;
- the target file's imports, the enclosing class header and referenced module-level constants;
- the repository's dependency manifests (names and versions only).

Facts are split by their basis: `deterministic_syntax` (exact syntax: parameters, calls, enclosing
conditions, early exits, syntactic def-use of identifiers), `heuristic_catalog` (name matches against
fixed catalogs of sinks, sanitizers, authorization checks and input sources: suggestive, never
proven) and `unresolved` (calls without a repository definition). Every fact points to lines of the
model-visible context and carries the SHA-256 of the cited text.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from sentinel.garden import code as garden_code
from sentinel.garden import syntax

VERSION = "ess-context-v1"
MAX_UNIT_LINES = 120
MAX_CALLEES = 6
MAX_CALLERS = 3
MAX_CONTEXT_LINES = 360
MAX_SCAN_FILES = 4000
MAX_FILE_BYTES = 1_000_000
LANG_SUFFIXES = {"python": {".py"}, "go": {".go"}, "javascript": {".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx"},
                 "typescript": {".ts", ".tsx", ".js", ".mjs", ".cjs", ".jsx"}}
SUFFIX_LANGUAGE = {".py": "python", ".go": "go", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
                   ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript"}

# Catalogs are fixed before any case was inspected; matches are heuristic evidence only.
CATALOGS = {
    "sink": re.compile(
        r"^(exec|execSync|execFile|execFileSync|spawn|spawnSync|fork|system|popen|Popen|call|check_call|check_output|"
        r"run|eval|exec_|Function|compile|setTimeout|setInterval|Command|CommandContext|StartProcess|"
        r"open|readFile|readFileSync|writeFile|writeFileSync|createReadStream|createWriteStream|unlink|rmdir|rm|"
        r"ReadFile|WriteFile|OpenFile|Create|Remove|RemoveAll|Rename|Mkdir|MkdirAll|send_file|send_from_directory|"
        r"sendFile|download|extract|extractall|extractfile|Join|join|resolve|"
        r"execute|executemany|raw|query|Query|QueryRow|Exec|QueryContext|ExecContext|"
        r"redirect|Redirect|HttpResponseRedirect|location|"
        r"get|post|request|urlopen|fetch|Get|Post|Do|NewRequest|"
        r"loads|load|unserialize|deserialize|yaml_load|pickle|render_template_string|Template|"
        r"innerHTML|write|Write|WriteString|Fprintf|merge|extend|assign|defaultsDeep|set)$"),
    "sanitizer": re.compile(
        r"(?i)^(.*escape.*|.*sanitiz.*|.*quote.*|.*valid.*|.*clean.*|.*normaliz.*|abspath|realpath|EvalSymlinks|Rel|"
        r"basename|Base|secure_filename|is_safe_url|url_has_allowed_host_and_scheme|safe_join|HasPrefix|startswith|"
        r"startsWith|includes|test|match|fullmatch|MatchString|check.*|verify.*|allow.*|whitelist.*|allowlist.*|"
        r"encodeURIComponent|encodeURI|parseInt|Number|int|Atoi|ParseInt|filter.*|strip|trim|TrimPrefix|"
        r"hasOwnProperty|Object\.create|freeze)$"),
    "authorization": re.compile(
        r"(?i)(auth|permission|perm|role|admin|owner|acl|privilege|access|login|session|token|csrf|is_staff|"
        r"is_superuser|can[A-Z_]|may[A-Z_]|allowed|forbid|deny|scope|policy|rbac|grant)"),
    "input_source": re.compile(
        r"(request\.(GET|POST|args|form|values|json|data|files|cookies|headers|query_params|body|params)|"
        r"req\.(query|body|params|headers|cookies|url|path)|ctx\.(query|request|params)|"
        r"\.URL\.Query\(\)|\.FormValue\(|\.PostFormValue\(|\.Header\.Get\(|mux\.Vars\(|\.Param\(|\.Query\(|"
        r"os\.Args|process\.argv|sys\.argv|os\.environ|process\.env|os\.Getenv|input\(|stdin)"),
}


@dataclass
class CallSite:
    name: str
    receiver: str | None
    line: int
    text: str
    arguments: str
    conditions: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class Unit:
    file: str
    language: str
    name: str
    owner: str | None
    start: int
    end: int
    params: list[str]
    calls: list[CallSite]
    early_exits: list[tuple[int, str]]

    @property
    def key(self) -> str:
        return f"{self.file}:{self.start}-{self.end}:{self.name}"


# ---------------------------------------------------------------------------------------------
# Per-language parsing
# ---------------------------------------------------------------------------------------------
def _parse_python(text: str) -> ast.Module | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _segment(lines: list[str], node: ast.AST) -> str:
    start, end = node.lineno, getattr(node, "end_lineno", node.lineno)
    return " ".join(line.strip() for line in lines[start - 1:end])[:240]


def _py_call_name(node: ast.Call) -> tuple[str, str | None] | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id, None
    if isinstance(func, ast.Attribute):
        try:
            receiver = ast.unparse(func.value)
        except Exception:  # noqa: BLE001
            receiver = "?"
        return func.attr, receiver
    return None


def _python_units(path: str, text: str) -> list[Unit]:
    tree = _parse_python(text)
    if tree is None:
        # unparsable for this interpreter (e.g. Python 2): indentation-based boundaries, no calls
        return [Unit(path, "python", f.name, None, f.start, f.end, [], [], [])
                for f in garden_code._python_functions_by_indent(text)]
    lines = text.split("\n")
    units = []
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        owner = None
        parent = parents.get(node)
        if isinstance(parent, ast.ClassDef):
            owner = parent.name
        args = node.args
        params = [a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]]
        params += [a.arg for a in (args.vararg, args.kwarg) if a is not None]
        calls = []
        for inner in ast.walk(node):
            if isinstance(inner, ast.Call):
                named = _py_call_name(inner)
                if named is None:
                    continue
                conditions = []
                cursor = parents.get(inner)
                while cursor is not None and cursor is not node:
                    if isinstance(cursor, (ast.If, ast.While, ast.IfExp)):
                        conditions.append((cursor.test.lineno, _segment(lines, cursor.test)))
                    cursor = parents.get(cursor)
                arguments = " ".join(_segment(lines, a) for a in [*inner.args, *[k.value for k in inner.keywords]])
                calls.append(CallSite(named[0], named[1], inner.lineno, _segment(lines, inner), arguments[:400],
                                      sorted(conditions)))
        exits = []
        for stmt in node.body:
            if isinstance(stmt, ast.If) and any(isinstance(s, (ast.Return, ast.Raise)) for s in stmt.body):
                exits.append((stmt.lineno, _segment(lines, stmt.test)))
        units.append(Unit(path, "python", node.name, owner, start, node.end_lineno or node.lineno, params,
                          sorted(calls, key=lambda c: (c.line, c.name)), exits))
    return sorted(units, key=lambda u: (u.start, u.end))


def _ts_text(src: syntax.Source, node: Any) -> str:
    return " ".join(src.node_text(node).split())[:240]


_TS_CONTROL = {"if_statement", "while_statement", "for_statement", "ternary_expression", "conditional_expression",
               "expression_switch_statement", "switch_statement", "case_clause", "expression_case"}
_TS_EXIT = {"return_statement", "throw_statement"}


def _tree_units(path: str, language: str, text: str) -> list[Unit]:
    try:
        src = syntax.parse("typescript" if language == "typescript" else language, text)
    except Exception:  # noqa: BLE001
        return []
    units = []
    for fn in syntax.functions(src):
        node = fn.node
        params = []
        plist = node.child_by_field_name("parameters") or node.child_by_field_name("parameter")
        if plist is not None:
            for p in src.walk(plist):
                if p.type in {"identifier", "shorthand_property_identifier_pattern"} and (
                        p.parent is not None and p.parent.type not in {"type_identifier", "qualified_type"}):
                    name = src.node_text(p)
                    if name not in params:
                        params.append(name)
        calls = []
        for inner in src.walk(node):
            if inner.type not in {"call_expression", "new_expression"}:
                continue
            target = inner.child_by_field_name("function") or inner.child_by_field_name("constructor")
            if target is None:
                continue
            if target.type == "identifier":
                name, receiver = src.node_text(target), None
            elif target.type in {"member_expression", "selector_expression"}:
                prop = target.child_by_field_name("property") or target.child_by_field_name("field")
                obj = target.child_by_field_name("object") or target.child_by_field_name("operand")
                if prop is None or obj is None:
                    continue
                name, receiver = src.node_text(prop), "".join(src.node_text(obj).split())
            else:
                continue
            # skip calls that belong to a nested named function (they are that function's calls)
            owner = syntax.enclosing_function(src, inner)
            if owner is not None and owner != node and owner.type not in {"arrow_function", "function_expression",
                                                                           "func_literal", "function"}:
                continue
            conditions = []
            cursor = inner.parent
            while cursor is not None and cursor != node:
                if cursor.type in _TS_CONTROL:
                    cond = cursor.child_by_field_name("condition") or cursor.child_by_field_name("value")
                    if cond is not None:
                        conditions.append((src.first_line(cond), _ts_text(src, cond)))
                cursor = cursor.parent
            args = inner.child_by_field_name("arguments")
            calls.append(CallSite(name, receiver, src.first_line(inner), _ts_text(src, inner),
                                  (_ts_text(src, args) if args is not None else "")[:400], sorted(conditions)))
        exits = []
        body = node.child_by_field_name("body")
        if body is not None:
            for stmt in body.named_children:
                if stmt.type == "if_statement":
                    consequence = stmt.child_by_field_name("consequence")
                    if consequence is not None and any(n.type in _TS_EXIT for n in src.walk(consequence)):
                        cond = stmt.child_by_field_name("condition")
                        exits.append((src.first_line(stmt), _ts_text(src, cond) if cond is not None else ""))
        units.append(Unit(path, language, fn.name, fn.owner, fn.start, fn.end, params,
                          sorted(calls, key=lambda c: (c.line, c.name)), exits))
    return units


def units_of(path: str, text: str) -> list[Unit]:
    language = SUFFIX_LANGUAGE.get(PurePosixPath(path).suffix)
    if language is None:
        return []
    if language == "python":
        return _python_units(path, text)
    return _tree_units(path, language, text)


# ---------------------------------------------------------------------------------------------
# Repository view
# ---------------------------------------------------------------------------------------------
class Repository:
    def __init__(self, root: Path, language: str) -> None:
        self.root = root
        self.language = language
        self._text: dict[str, str | None] = {}
        self._units: dict[str, list[Unit]] = {}
        suffixes = LANG_SUFFIXES[language]
        self.files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                            if p.is_file() and p.suffix in suffixes and garden_code.path_role(
                                p.relative_to(root).as_posix()) == "source")[:MAX_SCAN_FILES]

    def text(self, path: str) -> str | None:
        if path not in self._text:
            full = self.root / path
            self._text[path] = (full.read_text(encoding="utf-8", errors="replace")
                                if full.is_file() and full.stat().st_size <= MAX_FILE_BYTES else None)
        return self._text[path]

    def units(self, path: str) -> list[Unit]:
        if path not in self._units:
            text = self.text(path)
            self._units[path] = units_of(path, text) if text is not None else []
        return self._units[path]

    def lines(self, path: str, start: int, end: int) -> list[str]:
        text = self.text(path) or ""
        return text.split("\n")[start - 1:end]

    # imports of a file: local name -> repository file (resolved) or None
    def imports(self, path: str) -> dict[str, str | None]:
        text = self.text(path) or ""
        result: dict[str, str | None] = {}
        here = PurePosixPath(path).parent
        if self.language == "python":
            tree = _parse_python(text)
            if tree is None:
                return result
            for node in tree.body if tree else []:
                if isinstance(node, ast.ImportFrom):
                    base = self._python_module(here, node.module or "", node.level)
                    for alias in node.names:
                        target = self._python_module(here, ((node.module or "") + "." + alias.name).strip("."), node.level)
                        result[alias.asname or alias.name] = target or base
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        result[alias.asname or alias.name.split(".")[0]] = self._python_module(here, alias.name, 0)
        elif self.language in {"javascript", "typescript"}:
            for match in re.finditer(r"(?:const|let|var)\s+(\{[^}]*\}|\w+)\s*=\s*require\(\s*['\"]([^'\"]+)['\"]\s*\)", text):
                self._bind_js(result, match.group(1), match.group(2), here)
            for match in re.finditer(r"import\s+([\w*{}\s,]+?)\s+from\s+['\"]([^'\"]+)['\"]", text):
                self._bind_js(result, match.group(1), match.group(2), here)
        elif self.language == "go":
            module = self._go_module()
            for match in re.finditer(r'^\s*(?:import\s+)?(\w+\s+)?"([^"]+)"\s*$', text, re.M):
                alias, imported = (match.group(1) or "").strip(), match.group(2)
                local = alias or imported.rsplit("/", 1)[-1]
                directory = imported[len(module) + 1:] if module and imported.startswith(module + "/") else None
                result[local] = directory if directory and (self.root / directory).is_dir() else None
        return result

    def _python_module(self, here: PurePosixPath, dotted: str, level: int) -> str | None:
        base = here
        for _ in range(max(level - 1, 0)):
            base = base.parent
        parts = [p for p in dotted.split(".") if p]
        roots = [base] if level else [PurePosixPath(""), *[PurePosixPath(p) for p in ("src", "lib")]]
        for root in roots:
            candidate = root.joinpath(*parts) if parts else root
            for option in (f"{candidate}.py", f"{candidate}/__init__.py"):
                option = option.lstrip("/")
                if option in self.files:
                    return option
        return None

    def _bind_js(self, result: dict[str, str | None], names: str, spec: str, here: PurePosixPath) -> None:
        target = None
        if spec.startswith("."):
            base = (here / spec).as_posix()
            parts = []
            for part in base.split("/"):
                if part == "..":
                    if parts:
                        parts.pop()
                elif part not in ("", "."):
                    parts.append(part)
            base = "/".join(parts)
            for option in (base, *(base + s for s in (".js", ".ts", ".mjs", ".cjs", ".jsx", ".tsx")),
                           *(base + "/index" + s for s in (".js", ".ts"))):
                if option in self.files:
                    target = option
                    break
        names = names.strip()
        if names.startswith("{"):
            for item in names.strip("{} ").split(","):
                item = item.strip()
                if item:
                    local = item.split(" as ")[-1].split(":")[-1].strip()
                    result[local] = target
        else:
            for item in names.replace("* as ", "").split(","):
                item = item.strip().strip("{} ")
                if item:
                    result[item] = target

    def _go_module(self) -> str | None:
        mod = self.root / "go.mod"
        if mod.is_file():
            match = re.search(r"^module\s+(\S+)", mod.read_text(errors="replace"), re.M)
            if match:
                return match.group(1)
        return None

    def package_files(self, path: str) -> list[str]:
        here = PurePosixPath(path).parent.as_posix()
        return [f for f in self.files if PurePosixPath(f).parent.as_posix() == here]

    def module_constants(self, path: str) -> dict[str, tuple[int, int]]:
        text = self.text(path) or ""
        found: dict[str, tuple[int, int]] = {}
        if self.language == "python":
            tree = _parse_python(text)
            for node in tree.body if tree else []:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            found[target.id] = (node.lineno, node.end_lineno or node.lineno)
        else:
            try:
                src = syntax.parse("typescript" if self.language == "typescript" else self.language, text)
            except Exception:  # noqa: BLE001
                return found
            for node in src.root.named_children:
                if node.type in {"lexical_declaration", "variable_declaration", "const_declaration", "var_declaration"}:
                    for declarator in src.walk(node):
                        name = declarator.child_by_field_name("name")
                        if declarator.type in {"variable_declarator", "const_spec", "var_spec"} and name is not None:
                            found[src.node_text(name)] = (src.first_line(node), src.last_line(node))
        return found


# ---------------------------------------------------------------------------------------------
# Context selection (the same procedure for every tree)
# ---------------------------------------------------------------------------------------------
def target_unit(repo: Repository, path: str, start: int, end: int, name: str | None = None) -> Unit | None:
    units = repo.units(path)
    if name is not None:
        named = [u for u in units if u.name == name]
        overlapping = [u for u in named if u.start <= end and start <= u.end] or named
        if overlapping:
            return min(overlapping, key=lambda u: (u.end - u.start, u.start))
    containing = [u for u in units if u.start <= start and end <= u.end]
    if containing:
        return min(containing, key=lambda u: (u.end - u.start, -u.start))
    overlapping = [u for u in units if u.start <= end and start <= u.end]
    return max(overlapping, key=lambda u: min(u.end, end) - max(u.start, start)) if overlapping else None


def resolve_call(repo: Repository, unit: Unit, call: CallSite) -> list[Unit]:
    """Repository definitions a call can name, by deterministic scope rules (ambiguity is kept)."""
    imports = repo.imports(unit.file)
    candidates: list[Unit] = []
    if call.receiver is not None and unit.owner is not None and call.receiver == unit.owner:
        candidates = [u for u in repo.units(unit.file) if u.name == call.name and u.owner == unit.owner]
    elif call.receiver is None or call.receiver in {"this", "self", "cls"}:
        scope = repo.package_files(unit.file) if repo.language == "go" else [unit.file]
        for path in scope:
            for other in repo.units(path):
                if other.name == call.name and other.key != unit.key and (
                        call.receiver is None or other.owner == unit.owner or repo.language == "go"):
                    candidates.append(other)
        if not candidates and call.receiver is None and imports.get(call.name):
            candidates = [u for u in repo.units(imports[call.name]) if u.name == call.name]
    else:
        root = call.receiver.split(".")[0].split("(")[0]
        target = imports.get(root)
        if target:
            paths = ([f for f in repo.files if PurePosixPath(f).parent.as_posix() == target]
                     if repo.language == "go" else [target])
            for path in paths:
                candidates += [u for u in repo.units(path) if u.name == call.name]
        elif repo.language == "go":
            # a method on a package-local receiver: same package, matching method name
            candidates = [u for path in repo.package_files(unit.file) for u in repo.units(path)
                          if u.name == call.name and u.owner is not None and u.key != unit.key]
    unique = {u.key: u for u in candidates}
    return sorted(unique.values(), key=lambda u: (u.file, u.start))


def find_callers(repo: Repository, unit: Unit) -> list[tuple[Unit, str]]:
    """Callers of `unit` with their basis: `resolved` by scope rules, else `name_match` (heuristic).

    Name matching is used only when no caller resolves: a member call `x.<name>(...)` for a method,
    or a bare call `<name>(...)` from a file that does not define `<name>` itself.
    """
    constructor = unit.name in {"__init__", "constructor"} and unit.owner is not None
    name = unit.owner if constructor else unit.name
    if name is None or (name.startswith("__") and not constructor):
        return []
    pattern = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    resolved, matched = [], []
    for path in repo.files:
        text = repo.text(path)
        if not text or not pattern.search(text):
            continue
        local_names = {u.name for u in repo.units(path)}
        imports = repo.imports(path) if constructor else {}
        for other in repo.units(path):
            if other.key == unit.key:
                continue
            for call in other.calls:
                if call.name != name:
                    continue
                if constructor:
                    root = (call.receiver or call.name).split(".")[0]
                    if path == unit.file or imports.get(root) == unit.file:
                        resolved.append(other)
                    else:
                        matched.append(other)
                    break
                if any(t.key == unit.key for t in resolve_call(repo, other, call)):
                    resolved.append(other)
                    break
                if (unit.owner is not None and call.receiver is not None) or (
                        call.receiver is None and unit.name not in local_names):
                    matched.append(other)
                    break
    here = PurePosixPath(unit.file).parent
    def order(u: Unit) -> tuple:
        there = PurePosixPath(u.file).parent
        return (u.file != unit.file, there != here, len(there.parts), u.file, u.start)
    if resolved:
        return [(u, "resolved") for u in sorted(resolved, key=order)]
    return [(u, "name_match") for u in sorted(matched, key=order)]


@dataclass
class Block:
    role: str  # target | callee | caller | imports | class | constant | withheld
    file: str
    start: int
    end: int
    lines: list[str]
    name: str | None = None

    def render(self) -> str:
        width = len(str(self.end))
        header = f"// {self.role}: {self.name + ' — ' if self.name else ''}{self.file}:{self.start}-{self.end}"
        return header + "\n" + "\n".join(f"{n:>{width}} | {line}" for n, line in
                                       zip(range(self.start, self.end + 1), self.lines))


def _imports_block(repo: Repository, path: str) -> Block | None:
    text = repo.text(path) or ""
    lines = sorted(garden_code.import_statement_lines(repo.language if repo.language != "typescript" else "typescript", text))
    if not lines:
        return None
    lines = lines[:25]
    rows = text.split("\n")
    first, last = lines[0], lines[-1]
    return Block("imports", path, first, last, rows[first - 1:last])


def context_for(repo: Repository, unit: Unit, *, withheld: set[str] = frozenset(), budget: int = MAX_CONTEXT_LINES,
                constant_limit: int = 15) -> dict[str, Any]:
    """Context blocks for `unit` (the target block itself is not included). `constant_limit`: the longest
    referenced module constant shown (ESS-1: 15 lines)."""
    blocks: list[Block] = []
    notes: list[str] = []
    used = 0

    def add(block: Block | None, *, limit: int = MAX_UNIT_LINES) -> None:
        nonlocal used
        if block is None:
            return
        if block.end - block.start + 1 > limit:
            notes.append(f"omitted_long_{block.role}:{block.name or block.file}")
            return
        if used + len(block.lines) > budget:
            notes.append(f"omitted_budget_{block.role}:{block.name or block.file}")
            return
        blocks.append(block)
        used += len(block.lines)

    add(_imports_block(repo, unit.file), limit=40)
    if unit.owner and repo.language == "python":
        tree = _parse_python(repo.text(unit.file) or "")
        for node in ast.walk(tree) if tree else []:
            if isinstance(node, ast.ClassDef) and node.name == unit.owner and node.lineno <= unit.start <= (node.end_lineno or 0):
                add(Block("class", unit.file, node.lineno, node.lineno, repo.lines(unit.file, node.lineno, node.lineno), unit.owner))
                break
    constants = repo.module_constants(unit.file)
    body = "\n".join(repo.lines(unit.file, unit.start, unit.end))
    for name, (a, b) in sorted(constants.items(), key=lambda kv: kv[1]):
        if re.search(r"\b" + re.escape(name) + r"\b", body) and not (unit.start <= a <= unit.end):
            add(Block("constant", unit.file, a, b, repo.lines(unit.file, a, b), name), limit=constant_limit)
    seen = {unit.key}
    resolution = []
    callees = 0
    for call in unit.calls:
        targets = resolve_call(repo, unit, call)
        resolution.append({"call": call.name, "line": call.line,
                           "resolved": [f"{t.file}:{t.start}-{t.end}" for t in targets],
                           "status": "resolved" if len(targets) == 1 else "ambiguous" if targets else "unresolved"})
        for target in targets[:1]:
            if target.key in seen:
                continue
            seen.add(target.key)
            if target.name in withheld:
                add(Block("withheld", target.file, target.start, target.start, ["<definition not provided>"], target.name))
                continue
            if callees < MAX_CALLEES:
                add(Block("callee", target.file, target.start, target.end,
                          repo.lines(target.file, target.start, target.end), target.name))
                callees += 1
    callers = find_callers(repo, unit)
    for caller, basis in callers[:MAX_CALLERS]:
        if caller.key in seen:
            continue
        seen.add(caller.key)
        add(Block("caller" if basis == "resolved" else "caller (name match)", caller.file, caller.start, caller.end,
                  repo.lines(caller.file, caller.start, caller.end), caller.name))
    return {"blocks": blocks, "notes": notes, "call_resolution": resolution,
            "callers_found": len(callers), "caller_basis": callers[0][1] if callers else None, "lines": used}


# ---------------------------------------------------------------------------------------------
# Facts
# ---------------------------------------------------------------------------------------------
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fact(kind: str, basis: str, claim: str, file: str, line: int, text: str, **extra: Any) -> dict[str, Any]:
    body = {"kind": kind, "basis": basis, "claim": claim,
            "evidence": {"file": file, "line": line, "text_sha256": _sha(text)}, **extra}
    body["id"] = "ef_" + _sha(json.dumps(body, sort_keys=True))[:20]
    return body


def facts_for(repo: Repository, units: list[Unit]) -> list[dict[str, Any]]:
    """Facts about visible units; each cites a line whose text is in the rendered context."""
    facts = []
    for unit in units:
        rows = repo.lines(unit.file, unit.start, unit.end)
        def line_text(n: int) -> str:
            return rows[n - unit.start] if unit.start <= n <= unit.end else ""
        header = line_text(unit.start)
        if unit.params:
            facts.append(_fact("parameters", "deterministic_syntax",
                               f"{unit.name} takes parameters: {', '.join(unit.params[:12])}",
                               unit.file, unit.start, header, unit=unit.name))
        tainted = set(unit.params)
        for call in unit.calls:
            text = line_text(call.line)
            argument_names = set(re.findall(r"[A-Za-z_]\w*", call.arguments))
            reaching = sorted(tainted & argument_names)
            resolved = resolve_call(repo, unit, call)
            facts.append(_fact("call", "deterministic_syntax" if resolved else "unresolved",
                               f"{unit.name} calls {(call.receiver + '.') if call.receiver else ''}{call.name}"
                               + (f" (defined at {resolved[0].file}:{resolved[0].start})" if len(resolved) == 1 else
                                  " (several repository definitions)" if resolved else " (no repository definition)"),
                               unit.file, call.line, text, unit=unit.name, callee=call.name))
            if reaching:
                facts.append(_fact("def_use", "deterministic_syntax",
                                   f"identifiers {', '.join(reaching)} (parameters or values assigned from them) occur in "
                                   f"the arguments of {call.name}; aliasing and sanitization are not modeled",
                                   unit.file, call.line, text, unit=unit.name, callee=call.name))
            for line, condition in call.conditions:
                facts.append(_fact("guard", "deterministic_syntax",
                                   f"the call to {call.name} at line {call.line} is nested under the condition `{condition}`",
                                   unit.file, line, line_text(line), unit=unit.name, callee=call.name))
            for kind in ("sink", "sanitizer"):
                if CATALOGS[kind].match(call.name):
                    facts.append(_fact(kind, "heuristic_catalog",
                                       f"{call.name} matches the {kind} catalog by name only",
                                       unit.file, call.line, text, unit=unit.name, callee=call.name))
            if CATALOGS["authorization"].search(call.name) or any(CATALOGS["authorization"].search(c) for _, c in call.conditions):
                facts.append(_fact("authorization", "heuristic_catalog",
                                   f"the call to {call.name} involves an authorization-like name",
                                   unit.file, call.line, text, unit=unit.name, callee=call.name))
            # one-step propagation: `x = f(param)` makes x derived from param
            assign = re.match(r"\s*(?:const|let|var)?\s*([A-Za-z_]\w*)\s*(?::?=)\s*", text)
            if assign and reaching:
                tainted.add(assign.group(1))
        for line, condition in unit.early_exits:
            facts.append(_fact("early_exit", "deterministic_syntax",
                               f"{unit.name} returns or raises early when `{condition}` holds",
                               unit.file, line, line_text(line), unit=unit.name))
        for n, text in enumerate(rows, start=unit.start):
            match = CATALOGS["input_source"].search(text)
            if match:
                facts.append(_fact("input_source", "heuristic_catalog",
                                   f"line {n} reads `{match.group(0)}`, a typical external input",
                                   unit.file, n, text, unit=unit.name))
    unique = {f["id"]: f for f in facts}
    return sorted(unique.values(), key=lambda f: (f["evidence"]["file"], f["evidence"]["line"], f["kind"], f["id"]))


def dependency_facts(root: Path) -> list[dict[str, Any]]:
    facts = []
    package = root / "package.json"
    if package.is_file():
        try:
            data = json.loads(package.read_text(errors="replace"))
            for section in ("dependencies", "peerDependencies"):
                for name, version in sorted((data.get(section) or {}).items())[:40]:
                    facts.append({"kind": "dependency", "basis": "deterministic_manifest", "manifest": "package.json",
                                  "name": name, "version": str(version)})
        except ValueError:
            pass
    gomod = root / "go.mod"
    if gomod.is_file():
        for name, version in re.findall(r"^\s*([\w./-]+\.[\w./-]+)\s+(v[\w.+-]+)", gomod.read_text(errors="replace"), re.M)[:60]:
            facts.append({"kind": "dependency", "basis": "deterministic_manifest", "manifest": "go.mod",
                          "name": name, "version": version})
    for req in ("requirements.txt",):
        path = root / req
        if path.is_file():
            for line in path.read_text(errors="replace").splitlines()[:60]:
                line = line.split("#")[0].strip()
                if line and not line.startswith("-"):
                    name = re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0]
                    facts.append({"kind": "dependency", "basis": "deterministic_manifest", "manifest": req,
                                  "name": name, "version": line[len(name):].strip()})
    return facts


def render_facts(facts: list[dict[str, Any]], limit: int = 60) -> str:
    order = {"deterministic_syntax": 0, "deterministic_manifest": 1, "unresolved": 2, "heuristic_catalog": 3}
    chosen = sorted((f for f in facts if "evidence" in f), key=lambda f: (order.get(f["basis"], 9), f["evidence"]["file"],
                                                                         f["evidence"]["line"]))[:limit]
    rows = [f"- [{f['basis']}] {f['evidence']['file']}:{f['evidence']['line']}: {f['claim']}" for f in chosen]
    return "\n".join(rows)
