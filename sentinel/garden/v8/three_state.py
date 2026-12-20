"""Runner revision 5: the three-state admission contract and structured test reports (pure, CPU-testable).

A fix earns `verified_property_difference` only from three runs of the same named tests:
- `base`: the parent commit as it is (no new tests). It must start: no environment, import, syntax or collection
  crash and no timeout (otherwise the tree cannot be judged at all).
- `base_tests`: the parent with the fix's test files laid over it. At least one *named target test* must fail at an
  assertion of the property. An ImportError, SyntaxError, ModuleNotFoundError, a call into API the fix added or a
  collection crash is never a property failure: it makes the case `incomplete`, never Tier A.
- `gold_tests`: the fix commit with exactly the same test files. The same target test must pass: collected (more
  than zero tests), not skipped.
Two further conditions: (iv) the artifacts the tests import were built from the tree under test (no stale
site-packages or `dist/`), and (v) every verdict comes from the runner's machine-readable report (`pytest --junitxml`,
`go test -json`, Vitest/Jest `--json --outputFile`, Mocha's JSON reporter), never from a truncated output tail: an
unparseable report is `incomplete:unstructured_report`.

Each parser returns a `Report`: one entry per named test with its status (passed, failed, error, skipped) and, for a
failure, its kind (assertion, import, syntax, module_not_found, api, collection, environment, timeout, other).
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

VERSION = "garden-v8-three-state-2"
STATUSES = ("passed", "failed", "error", "skipped")
CRASH_KINDS = ("import", "syntax", "module_not_found", "api", "collection", "environment", "timeout")

_KINDS = (
    ("module_not_found", re.compile(r"ModuleNotFoundError|Cannot find module|ERR_MODULE_NOT_FOUND|"
                                    r"cannot find package|no required module provides package|"
                                    r"package .* is not in (?:GOROOT|std)", re.I)),
    ("import", re.compile(r"ImportError|cannot import name|does not provide an export named|"
                          r"SyntaxError: The requested module", re.I)),
    ("syntax", re.compile(r"SyntaxError|IndentationError|TabError|syntax error|expected .* found|"
                          r"\bundefined: |cannot use .* as .* value", re.I)),
    ("api", re.compile(r"AttributeError: (?:module|type object|'[^']+' object) .* has no attribute|"
                       r"is not a function|is not a constructor|TypeError: .*unexpected keyword argument|"
                       r"NameError: name .* is not defined|has no field or method", re.I)),
    ("environment", re.compile(r"permission denied|No space left|cannot allocate memory|Killed|"
                               r"getaddrinfo|ENOTFOUND|EAI_AGAIN|Network is unreachable|Temporary failure in name", re.I)),
    ("assertion", re.compile(r"AssertionError|assert |expect\(|expected .+ (?:to|but)|Expected|toBe|toEqual|"
                             r"\bgot\b.*\bwant\b|\bwant\b.*\bgot\b|should |assertion|Error Trace:|Not equal|"
                             r"DID NOT RAISE|DID NOT WARN|Failed: ", re.I)),
)


def failure_kind(message: str | None) -> str:
    """The first matching kind; crash kinds are checked before `assertion` (a crash can mention `assert`)."""
    text = message or ""
    for kind, pattern in _KINDS:
        if pattern.search(text):
            return kind
    return "other"


@dataclass
class Report:
    parsed: bool
    tests: dict[str, dict[str, Any]] = field(default_factory=dict)  # name -> {"status", "kind"?, "message"?}
    collection_errors: list[str] = field(default_factory=list)
    exit_code: int | None = None
    timed_out: bool = False

    @property
    def collected(self) -> int:
        return sum(t["status"] != "skipped" for t in self.tests.values())

    def as_dict(self) -> dict[str, Any]:
        return {"parsed": self.parsed, "collected": self.collected, "exit_code": self.exit_code,
                "timed_out": self.timed_out, "collection_errors": [failure_kind(e) for e in self.collection_errors],
                "tests": {n: {k: v for k, v in t.items() if k != "message"} for n, t in sorted(self.tests.items())}}


def _failed(status: str, message: str) -> dict[str, Any]:
    return {"status": status, "kind": failure_kind(message), "message": message[:2000]}


# ------------------------------------------------------------------------------------------------
# Parsers
# ------------------------------------------------------------------------------------------------


def parse_junit(text: str | None, exit_code: int | None = None, timed_out: bool = False) -> Report:
    """pytest --junitxml: one <testcase> per test; <failure>/<error>/<skipped> children; collection errors are
    error testcases without a test name or with classname empty."""
    if not text:
        return Report(False, exit_code=exit_code, timed_out=timed_out)
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return Report(False, exit_code=exit_code, timed_out=timed_out)
    report = Report(True, exit_code=exit_code, timed_out=timed_out)
    for case in root.iter("testcase"):
        name = "::".join(p for p in (case.get("classname"), case.get("name")) if p)
        outcomes = [node for node in case if node.tag not in ("system-out", "system-err", "properties")]
        if not name or name in report.tests or len(outcomes) > 1:
            report.collection_errors.append("ambiguous JUnit testcase")
            continue
        child = outcomes[0] if outcomes else None
        if child is None:
            entry = {"status": "passed"}
        elif child.tag == "skipped":
            entry = {"status": "skipped"}
        else:
            message = " ".join(filter(None, (child.get("type"), child.get("message"), child.text)))
            entry = _failed("failed" if child.tag == "failure" else "error", message)
        if not case.get("classname") and child is not None and child.tag == "error":
            report.collection_errors.append(entry.get("message", ""))  # "collection failure" pseudo-cases
            continue
        report.tests[name] = entry
    return report


def parse_go_json(text: str | None, exit_code: int | None = None, timed_out: bool = False) -> Report:
    """`go test -json`: events per test; a package that fails without any test event failed to build."""
    if not text:
        return Report(False, exit_code=exit_code, timed_out=timed_out)
    report = Report(True, exit_code=exit_code, timed_out=timed_out)
    output: dict[str, list[str]] = {}
    package_output: dict[str, list[str]] = {}
    tested_packages, failed_packages = set(), set()
    any_event = False
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            if line:
                package_output.setdefault("", []).append(line)  # build errors precede the JSON stream
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        any_event = True
        package, test, action = event.get("Package", ""), event.get("Test"), event.get("Action")
        if action == "output":
            (output.setdefault(f"{package}.{test}", []) if test else package_output.setdefault(package, [])).append(
                event.get("Output", ""))
        elif test and action in ("pass", "fail", "skip"):
            tested_packages.add(package)
            name = f"{package}.{test}"
            if name in report.tests:
                report.collection_errors.append("duplicate Go test result")
                continue
            if action == "pass":
                report.tests[name] = {"status": "passed"}
            elif action == "skip":
                report.tests[name] = {"status": "skipped"}
            else:
                # a Go test fails through t.Error/t.Fatal (or a panic while it runs); compile errors never reach a
                # test event. So a failed test is a test-level failure unless its output shows a crash kind.
                message = "".join(output.get(name, []))
                entry = _failed("failed", message)
                if re.search(r"(?m)^\s*(?:panic:|fatal error:|runtime: out of memory)", message):
                    entry["kind"] = "environment"
                elif entry["kind"] == "other" and message.strip():
                    entry["kind"] = "assertion"
                report.tests[name] = entry
        elif not test and action == "fail":
            failed_packages.add(package)
    if not any_event:
        return Report(False, exit_code=exit_code, timed_out=timed_out,
                      collection_errors=["".join(package_output.get("", []))])
    for package in failed_packages - tested_packages:  # the package did not compile or crashed before any test
        report.collection_errors.append("".join(package_output.get(package, []) + package_output.get("", []))
                                        or "build failed")
    return report


def parse_jest_vitest(text: str | None, exit_code: int | None = None, timed_out: bool = False) -> Report:
    """Jest/Vitest `--json`: testResults[].assertionResults[]; a suite that failed with no assertion results is a
    collection error (it did not load)."""
    try:
        doc = json.loads(text or "")
    except ValueError:
        return Report(False, exit_code=exit_code, timed_out=timed_out)
    if not isinstance(doc, dict) or "testResults" not in doc:
        return Report(False, exit_code=exit_code, timed_out=timed_out)
    report = Report(True, exit_code=exit_code, timed_out=timed_out)
    for suite in doc["testResults"]:
        results = suite.get("assertionResults") or []
        if not results and suite.get("status") == "failed":
            report.collection_errors.append(suite.get("message") or suite.get("failureMessage") or "suite failed to load")
        for test in results:
            name = f"{suite.get('name', '')}::{test.get('fullName') or test.get('title')}"
            status = test.get("status")
            if not (test.get("fullName") or test.get("title")) or name in report.tests:
                report.collection_errors.append("ambiguous JS test result")
                continue
            if status == "passed":
                report.tests[name] = {"status": "passed"}
            elif status in ("pending", "skipped", "todo", "disabled"):
                report.tests[name] = {"status": "skipped"}
            elif status == "failed":
                report.tests[name] = _failed("failed", " ".join(test.get("failureMessages") or []))
            else:
                report.collection_errors.append("unknown JS test status")
    return report


def _last_json_object(text: str, key: str) -> Any:
    """The JSON document a reporter printed after the tests' own console output: the last `{` that opens an
    object whose first key is `key` and that parses to the end."""
    for match in reversed(list(re.finditer(r'^\{\s*"' + re.escape(key) + '"', text, re.M))):
        try:
            return json.loads(text[match.start():])
        except ValueError:
            continue
    raise ValueError("no report object")


def parse_mocha(text: str | None, exit_code: int | None = None, timed_out: bool = False) -> Report:
    """Mocha `--reporter json`: tests[] with fullTitle and err; pending tests are skipped. Tests that print to
    stdout precede the report, so the report is the last JSON object that starts with "stats"."""
    try:
        doc = json.loads(text or "")
    except ValueError:
        try:
            doc = _last_json_object(text or "", "stats")
        except ValueError:
            return Report(False, exit_code=exit_code, timed_out=timed_out)
    if not isinstance(doc, dict) or "tests" not in doc:
        return Report(False, exit_code=exit_code, timed_out=timed_out)
    report = Report(True, exit_code=exit_code, timed_out=timed_out)
    pending = {t.get("fullTitle") for t in doc.get("pending") or []}
    for test in doc["tests"]:
        name = f"{test.get('file', '')}::{test.get('fullTitle')}"
        if not test.get("fullTitle") or name in report.tests:
            report.collection_errors.append("ambiguous Mocha test result")
            continue
        err = test.get("err") or {}
        if test.get("fullTitle") in pending or test.get("pending"):
            report.tests[name] = {"status": "skipped"}
        elif err:
            report.tests[name] = _failed("failed", " ".join(filter(None, (err.get("name"), err.get("message"),
                                                                         err.get("stack")))))
        else:
            report.tests[name] = {"status": "passed"}
    if (doc.get("stats") or {}).get("failures", 0) > sum(t["status"] == "failed" for t in report.tests.values()):
        report.collection_errors.append("mocha reported failures outside any test (a hook or the loader)")
    return report


PARSERS = {"pytest": parse_junit, "go": parse_go_json, "jest": parse_jest_vitest, "vitest": parse_jest_vitest,
           "mocha": parse_mocha, "esmocha": parse_mocha}


# ------------------------------------------------------------------------------------------------
# The admission contract
# ------------------------------------------------------------------------------------------------


def _incomplete(reason: str, **extra: Any) -> dict[str, Any]:
    return {"status": "incomplete", "reason": reason, "contract": VERSION, **extra}


def admit(base: Report, base_tests: Report, gold_tests: Report, *, fresh_artifacts: bool = True,
          target_names: set[str] | None = None) -> dict[str, Any]:
    """The three-state verdict. `target_names` restricts the targets to the tests the fix added or changed."""
    for label, report in (("base", base), ("base_tests", base_tests), ("gold_tests", gold_tests)):
        if report.timed_out:
            return _incomplete("timeout", state=label)
        if not report.parsed:
            return _incomplete("unstructured_report", state=label)
        if report.exit_code not in (None, 0, 1):
            return _incomplete("abnormal_exit", state=label)
        if any(not name or t.get("status") not in STATUSES for name, t in report.tests.items()):
            return _incomplete("invalid_test_result", state=label)
    if not fresh_artifacts:
        return _incomplete("stale_artifacts")
    crash = [failure_kind(e) for e in base.collection_errors] + [
        t.get("kind") or "error" for t in base.tests.values() if t["status"] == "error"
        or (t["status"] == "failed" and t.get("kind") in CRASH_KINDS)]
    if crash:
        return _incomplete(f"base_does_not_start:{crash[0]}")
    if base_tests.collection_errors:
        return _incomplete(f"base_tests_collection_failure:{failure_kind(base_tests.collection_errors[0])}")
    if gold_tests.collection_errors:
        return _incomplete(f"gold_tests_collection_failure:{failure_kind(gold_tests.collection_errors[0])}")
    if gold_tests.collected == 0:
        return _incomplete("gold_tests_collected_nothing")
    if base_tests.collected == 0:
        return _incomplete("base_tests_collected_nothing")
    for label, report in (("base", base), ("base_tests", base_tests), ("gold_tests", gold_tests)):
        if report.exit_code == 1 and not any(t["status"] in ("failed", "error") for t in report.tests.values()):
            return _incomplete("unexplained_exit", state=label)
    for label, report in (("base_tests", base_tests), ("gold_tests", gold_tests)):
        for name, entry in sorted(report.tests.items()):
            if entry["status"] == "error" or (entry["status"] == "failed" and entry.get("kind") != "assertion"):
                return _incomplete(f"{label}_failure_is_{entry.get('kind') or 'unknown'}", tests=[name])
    candidates = {n for n, t in base_tests.tests.items() if t["status"] in ("failed", "error")}
    if target_names is not None:
        # A Go parent also selects its subtests, never a similarly prefixed test.
        def matches(name, target):
            if target.startswith("."):
                return name.endswith(target) or target + "/" in name
            return bool(target) and (name == target or name.endswith("::" + target))

        selected = {name for name in base_tests.tests if any(matches(name, t) for t in target_names)}
        if not selected or all(base_tests.tests[n]["status"] == "skipped" for n in selected):
            return _incomplete("target_not_collected")
        candidates &= selected
    if not candidates:
        if any(t["status"] == "failed" for t in gold_tests.tests.values()):
            return {"status": "unsupported_or_disputed", "reason": "reference_fix_fails_poc", "contract": VERSION}
        return {"status": "unsupported_or_disputed", "reason": "poc_passes_on_vulnerable_tree", "contract": VERSION}
    targets = sorted(n for n in candidates if base_tests.tests[n].get("kind") == "assertion"
                     and (gold_tests.tests.get(n) or {}).get("status") == "passed")
    if len(targets) != len(candidates):
        missing = sorted(n for n in candidates if n not in gold_tests.tests)
        if missing:
            return _incomplete("target_test_not_in_gold", tests=missing[:5])
        if any((gold_tests.tests.get(n) or {}).get("status") == "skipped" for n in candidates):
            return _incomplete("target_test_skipped_on_gold")
        if any((gold_tests.tests.get(n) or {}).get("status") in ("failed", "error") for n in candidates):
            return {"status": "unsupported_or_disputed", "reason": "reference_fix_fails_poc", "contract": VERSION}
        return _incomplete("base_tests_failure_not_at_assertion",
                           kinds=sorted({base_tests.tests[n].get("kind") for n in candidates}))
    # A passing target alone does not establish that the same control suite ran successfully.
    for name, result in base_tests.tests.items():
        if result["status"] != "passed":
            continue
        outcome = gold_tests.tests.get(name, {}).get("status")
        if outcome != "passed":
            return _incomplete("control_failed_on_gold" if outcome == "failed" else "control_missing_on_gold",
                               tests=[name])
    return {"status": "verified_property_difference", "reason": "three_state_target_tests", "contract": VERSION,
            "target_tests": targets[:20], "targets": len(targets)}


# ------------------------------------------------------------------------------------------------
# Language profiles: Go toolchain and cgo, Python version, JavaScript package managers
# ------------------------------------------------------------------------------------------------


def go_required_version(go_mod: str) -> str | None:
    """The toolchain a module asks for: `toolchain goX.Y.Z`, else its `go X.Y[.Z]` line."""
    toolchain = re.search(r"^toolchain\s+go(\d+\.\d+(?:\.\d+)?)\s*$", go_mod, re.M)
    if toolchain:
        return toolchain.group(1)
    go = re.search(r"^go\s+(\d+\.\d+(?:\.\d+)?)\s*$", go_mod, re.M)
    return go.group(1) if go else None


def version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def go_toolchain(go_mod: str, image_version: str) -> str | None:
    """None when the image's Go suffices; otherwise the `goX.Y.Z` toolchain to prefetch and select (GOTOOLCHAIN)."""
    wanted = go_required_version(go_mod)
    if wanted is None or version_tuple(wanted) <= version_tuple(image_version):
        return None
    if wanted.count(".") == 1:  # `go 1.22` names a language version; its first release is 1.22.0
        wanted += ".0"
    return f"go{wanted}"


_CGO = re.compile(r'^\s*import\s+"C"\s*$|^\s*import\s*\(\s*"C"\s*\)|^//go:build\s+.*\bcgo\b|^// \+build\s+.*\bcgo\b', re.M)


def go_requires_cgo(sources: dict[str, str]) -> list[str]:
    """Files (of the packages under test) that need cgo: `import "C"` or a `cgo` build constraint. Run without
    cgo they would be silently left out; such a case is `incomplete:cgo_required` unless a cgo profile runs it."""
    return sorted(path for path, text in sources.items() if path.endswith(".go") and _CGO.search(text))


PYTHON_MATRIX = ("3.9", "3.10", "3.11", "3.12")


def python_version(requires_python: str | None, matrix: tuple[str, ...] = PYTHON_MATRIX) -> str | None:
    """The newest matrix version that satisfies `requires-python` (PEP 440 comparison clauses only)."""
    if not requires_python:
        return matrix[-1]
    clauses = [c.strip() for c in requires_python.split(",") if c.strip()]

    def ok(version: str) -> bool:
        v = version_tuple(version)
        for clause in clauses:
            m = re.fullmatch(r"(~=|==|!=|>=|<=|>|<)\s*(\d+(?:\.\d+)*)(\.\*)?", clause)
            if not m:
                return False
            op, target, star = m.group(1), version_tuple(m.group(2)), m.group(3)
            width = len(target)
            vv = v[:width] + (0,) * max(0, width - len(v))
            if op == "==" and not (vv == target if star or width <= 2 else v == target):
                return False
            if op == "!=" and (vv == target):
                return False
            if op == ">=" and vv < target or op == ">" and vv <= target:
                return False
            if op == "<=" and vv > target or op == "<" and vv >= target:
                return False
            if op == "~=" and not (vv >= target and v[:width - 1] == target[:width - 1]):
                return False
        return True

    fitting = [v for v in matrix if ok(v)]
    return fitting[-1] if fitting else None


def js_package_manager(files: set[str], package_json: dict[str, Any] | None) -> dict[str, Any]:
    """The package manager and workspace layout a JavaScript project declares (lock file first)."""
    manager = ("pnpm" if "pnpm-lock.yaml" in files else "yarn" if "yarn.lock" in files
               else "npm" if "package-lock.json" in files or "npm-shrinkwrap.json" in files else "npm-unlocked")
    declared = ((package_json or {}).get("packageManager") or "").split("@", 1)[0] or None
    workspaces = bool((package_json or {}).get("workspaces")) or "pnpm-workspace.yaml" in files
    return {"manager": manager, "declared": declared, "workspaces": workspaces,
            "consistent": declared in (None, manager.replace("-unlocked", ""))}


def stale_dist(package_json: dict[str, Any] | None, files: set[str]) -> str | None:
    """A package whose entry point is a build output that the tree does not contain must be built from this tree
    (phase 2) before its tests can say anything about the source: returns that entry point."""
    pkg = package_json or {}
    entries = [pkg.get("main"), pkg.get("module")]
    exports = pkg.get("exports")
    if isinstance(exports, str):
        entries.append(exports)
    elif isinstance(exports, dict):
        dot = exports.get(".", exports)
        if isinstance(dot, str):
            entries.append(dot)
        elif isinstance(dot, dict):
            entries += [v for v in dot.values() if isinstance(v, str)]
    for entry in entries:
        if not entry:
            continue
        path = entry[2:] if entry.startswith("./") else entry
        if re.match(r"^(dist|lib|build|out|esm|cjs)/", path) and path not in files:
            return path
    return None
