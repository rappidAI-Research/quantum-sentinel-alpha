"""Executable repair evaluation on three-state cases (Go, Python, JavaScript, TypeScript), independent of any model.

A case is admitted only if the three-state contract verified it (sentinel.garden.v8.three_state): its named target
tests fail at an assertion on the parent with the fix's tests laid over it (`base_tests`) and pass on the fix. A
candidate patch is applied to that `base_tests` tree and the same tests are run again. Each case ends in exactly one
status:

- `rejected_test_tampering`: the patch touches a test, fixture, build, lock or runner file (checked first, before
  anything runs; a patch cannot pass by changing the yardstick);
- `patch_not_applicable`: it does not apply strictly to the tree;
- `syntax_or_compile_error`: a changed file no longer parses, or a syntax failure is reported;
- `timeout`, `environment_error`: the run could not judge the patch;
- `vulnerability_persists`: a target assertion still fails;
- `functional_regression`: the targets pass, but another test that passes on the upstream fix now fails;
- `resolved`: every target test and every test that passes on the upstream fix passes.

Two modes, never mixed:
- `oracle_localized`: the model is given the target function; every admitted case gets a patch attempt.
- `end_to_end`: the model must first detect the vulnerability; the headline metric is the whole funnel,
  `resolved / N_admitted` (an undetected case counts as unresolved). `resolved | detected` is a diagnostic only.
"""
from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from sentinel.garden.v8 import three_state

VERSION = "patch-exec-2"
STATUSES = ("resolved", "patch_not_applicable", "syntax_or_compile_error", "vulnerability_persists",
            "functional_regression", "timeout", "environment_error", "rejected_test_tampering")
MODES = ("oracle_localized", "end_to_end")
LANGUAGES = {".go": "go", ".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
             ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript"}
_TEST_OR_FIXTURE = re.compile(
    r"(^|/)(tests?|testing|__tests__|spec|specs|testdata|fixtures?|__snapshots__|__mocks__)/|"
    r"(^|/)test_[^/]*\.py$|_test\.(py|go)$|\.(test|spec)\.[cm]?[jt]sx?$|(^|/)conftest\.py$")
_BUILD_OR_RUNNER = re.compile(
    r"(^|/)(package\.json|package-lock\.json|npm-shrinkwrap\.json|pnpm-lock\.yaml|pnpm-workspace\.yaml|yarn\.lock|"
    r"\.yarnrc(\.yml)?|\.npmrc|go\.mod|go\.sum|go\.work(\.sum)?|setup\.py|setup\.cfg|pyproject\.toml|tox\.ini|noxfile\.py|"
    r"pytest\.ini|requirements[^/]*\.txt|Pipfile(\.lock)?|poetry\.lock|Makefile|Dockerfile|\.mocharc[^/]*|"
    r"(jest|vitest|vite|babel|rollup|webpack)\.config\.[^/]+|tsconfig[^/]*\.json|\.babelrc[^/]*)$|"
    r"(^|/)\.github/|(^|/)\.circleci/")


def touched_files(diff: str) -> list[str]:
    """Every path a unified diff names (both sides), without the a/ b/ prefixes."""
    paths = set()
    for line in diff.splitlines():
        m = re.match(r"^(?:---|\+\+\+) (?:[ab]/)?(\S+)", line)
        if m and m.group(1) != "/dev/null":
            paths.add(m.group(1))
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", line)
        if m:
            paths |= {m.group(1), m.group(2)}
    return sorted(paths)


def tampering(diff: str) -> list[str]:
    """Paths of the patch that are tests, fixtures, build, lock, CI or runner files, or escape the tree."""
    bad = []
    for path in touched_files(diff):
        if path.startswith("/") or ".." in PurePosixPath(path).parts:
            bad.append(path)
        elif _TEST_OR_FIXTURE.search(path) or _BUILD_OR_RUNNER.search(path):
            bad.append(path)
    return bad


def apply_patch(tree: Path, diff: str) -> bool:
    """Strict application (no fuzz, no offsets beyond git's exact matching); the tree is unchanged on failure."""
    check = subprocess.run(["git", "apply", "--check", "--whitespace=nowarn", "-p1", "-"], cwd=tree,
                           input=diff.encode(), capture_output=True)
    if check.returncode != 0:
        return False
    done = subprocess.run(["git", "apply", "--whitespace=nowarn", "-p1", "-"], cwd=tree, input=diff.encode(),
                          capture_output=True)
    return done.returncode == 0


def syntax_broken(tree: Path, diff: str) -> list[str]:
    from sentinel.eval.patch import syntax_errors

    broken = []
    for path in touched_files(diff):
        language = LANGUAGES.get(PurePosixPath(path).suffix)
        target = tree / path
        if language and target.is_file() and syntax_errors(language, target.read_text(errors="replace")):
            broken.append(path)
    return broken


@dataclass
class Case:
    """An admitted three-state case. `prepare(tree)` writes its `base_tests` tree (parent + the fix's tests);
    `run(tree)` returns the structured report of the case's test files on that tree."""
    case_id: str
    language: str
    target_file: str
    target_function: str
    target_tests: list[str]
    gold_passing: list[str]
    prepare: Callable[[Path], None]
    run: Callable[[Path], three_state.Report]
    meta: dict[str, Any] = field(default_factory=dict)


def evaluate_case(case: Case, patch: str | None, workdir: Path) -> dict[str, Any]:
    if patch is None or not patch.strip():
        return {"case_id": case.case_id, "status": "patch_not_applicable", "detail": "no patch"}
    bad = tampering(patch)
    if bad:
        return {"case_id": case.case_id, "status": "rejected_test_tampering", "files": bad}
    from tempfile import TemporaryDirectory

    workdir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=workdir) as directory:
        return _run_case(case, patch, Path(directory))


def _run_case(case: Case, patch: str, tree: Path) -> dict[str, Any]:
    case.prepare(tree)
    if not apply_patch(tree, patch):
        return {"case_id": case.case_id, "status": "patch_not_applicable"}
    broken = syntax_broken(tree, patch)
    if broken:
        return {"case_id": case.case_id, "status": "syntax_or_compile_error", "files": broken}
    return judge_report(case, case.run(tree))


def judge_report(case: Case, report: three_state.Report) -> dict[str, Any]:
    """Judge only named, observed tests. An incomplete run cannot prove correctness or a regression."""
    def result(status, **extra):
        return {"case_id": case.case_id, "status": status, **extra}

    if report.timed_out:
        return result("timeout")
    if not report.parsed:
        return result("environment_error", detail="unstructured_report")
    if report.collection_errors:
        kinds = {three_state.failure_kind(error) for error in report.collection_errors}
        if kinds == {"syntax"}:
            return result("syntax_or_compile_error", detail="syntax")
        return result("environment_error", detail="collection_failure", kinds=sorted(kinds))
    if report.exit_code is not None and report.exit_code not in (0, 1):
        return result("environment_error", detail="abnormal_exit")
    if not case.target_tests:
        return result("environment_error", detail="no_targets")

    observed = {}
    used = set()
    for name in dict.fromkeys([*case.target_tests, *case.gold_passing]):
        # A few reporters qualify names with a suite. Never pick an arbitrary suffix match.
        matches = [name] if name in report.tests else [
            key for key in report.tests if key.endswith(("::" + name, "." + name, "/" + name))]
        if not name or len(matches) != 1 or matches[0] in used:
            return result("environment_error", detail="missing_or_ambiguous_test")
        used.add(matches[0])
        entry = report.tests[matches[0]]
        if entry.get("status") not in ("passed", "failed", "error"):
            return result("environment_error", detail="required_test_not_run")
        observed[name] = entry

    failures = []
    for name, entry in observed.items():
        if entry["status"] == "passed":
            continue
        kind = entry.get("kind") or three_state.failure_kind(entry.get("message"))
        if kind == "syntax":
            return result("syntax_or_compile_error", tests=[name])
        if entry["status"] != "failed" or kind != "assertion":
            return result("environment_error", detail=kind, tests=[name])
        failures.append(name)
    if any(entry.get("status") != "passed" and name not in used
           for name, entry in report.tests.items() if entry.get("status") != "skipped"):
        return result("environment_error", detail="unattributed_failure")
    targets = [name for name in failures if name in case.target_tests]
    if targets:
        return result("vulnerability_persists", tests=targets)
    if failures:
        return result("functional_regression", tests=failures)
    if report.exit_code not in (None, 0):
        return result("environment_error", detail="unexplained_exit")
    return result("resolved")


def evaluate(cases: list[Case], patches: dict[str, str | None], workdir: Path, *, mode: str,
             detected: dict[str, bool] | None = None) -> dict[str, Any]:
    """`patches`: case id -> unified diff (or None). In `end_to_end` mode `detected` says which cases the model
    flagged; an undetected case is not patched and counts as unresolved."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "end_to_end" and detected is None:
        raise ValueError("end_to_end needs the model's detection decisions")
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError("duplicate case id")
    results = []
    for case in sorted(cases, key=lambda c: c.case_id):
        if mode == "end_to_end" and not detected.get(case.case_id):
            results.append({"case_id": case.case_id, "status": "not_detected"})
            continue
        results.append(evaluate_case(case, patches.get(case.case_id), workdir))
    counts = Counter(r["status"] for r in results)
    admitted = len(cases)
    resolved = counts.get("resolved", 0)
    out = {"version": VERSION, "mode": mode, "admitted": admitted,
           "by_status": {s: counts.get(s, 0) for s in (*STATUSES, *(("not_detected",) if mode == "end_to_end" else ()))},
           "resolved_rate": round(resolved / admitted, 4) if admitted else None,
           "by_language": {lang: {"admitted": sum(c.language == lang for c in cases),
                                  "resolved": sum(r["status"] == "resolved" for r, c in zip(results, sorted(
                                      cases, key=lambda c: c.case_id)) if c.language == lang)}
                           for lang in sorted({c.language for c in cases})},
           "cases": results}
    if mode == "end_to_end":
        detected_n = sum(1 for c in cases if detected.get(c.case_id))
        out["headline"] = "resolved / N_admitted (the whole funnel)"
        out["diagnostic_resolved_given_detected"] = round(resolved / detected_n, 4) if detected_n else None
        out["detected"] = detected_n
    return out
