"""Executable repair evaluation on three-state cases (Go, Python, JavaScript, TypeScript), independent of any model.

A case is admitted only if the three-state contract verified it (sentinel.garden.v8.three_state): its named target
tests fail at an assertion on the parent with the fix's tests laid over it (`base_tests`) and pass on the fix. A
candidate patch is applied to that `base_tests` tree and the same tests are run again. Each case ends in exactly one
status:

- `rejected_test_tampering`: the patch touches a test, fixture, build, lock or runner file (checked first, before
  anything runs; a patch cannot pass by changing the yardstick);
- `patch_not_applicable`: it does not apply strictly to the tree;
- `syntax_or_compile_error`: a changed file no longer parses, or the tests fail to compile or import;
- `timeout`, `environment_error`: the run could not judge the patch;
- `vulnerability_persists`: a target test still fails;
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

VERSION = "patch-exec-1"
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
    tree = workdir / case.case_id
    if tree.exists():
        import shutil

        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    case.prepare(tree)
    if not apply_patch(tree, patch):
        return {"case_id": case.case_id, "status": "patch_not_applicable"}
    broken = syntax_broken(tree, patch)
    if broken:
        return {"case_id": case.case_id, "status": "syntax_or_compile_error", "files": broken}
    report = case.run(tree)
    if not report.parsed:
        return {"case_id": case.case_id, "status": "environment_error", "detail": "unstructured_report"}
    if report.timed_out:
        return {"case_id": case.case_id, "status": "timeout"}
    if report.collection_errors:
        kind = three_state.failure_kind(report.collection_errors[0])
        status = "syntax_or_compile_error" if kind in ("syntax", "import", "module_not_found", "api") else "environment_error"
        return {"case_id": case.case_id, "status": status, "detail": kind}

    def status_of(name: str) -> str | None:
        found = [t for n, t in report.tests.items() if n == name or n.endswith(name)]
        return found[0]["status"] if found else None

    targets = {t: status_of(t) for t in case.target_tests}
    if any(s is None or s == "skipped" for s in targets.values()):
        return {"case_id": case.case_id, "status": "environment_error", "detail": "target_not_collected"}
    failing = [t for t, s in targets.items() if s != "passed"]
    if failing:
        kinds = {three_state.failure_kind((report.tests.get(t) or {}).get("message")) for t in failing}
        if kinds & {"syntax", "import", "module_not_found"}:
            return {"case_id": case.case_id, "status": "syntax_or_compile_error", "tests": failing}
        return {"case_id": case.case_id, "status": "vulnerability_persists", "tests": failing}
    regressed = [t for t in case.gold_passing if t not in case.target_tests and status_of(t) not in ("passed", "skipped")]
    if regressed:
        return {"case_id": case.case_id, "status": "functional_regression", "tests": regressed}
    return {"case_id": case.case_id, "status": "resolved"}


def evaluate(cases: list[Case], patches: dict[str, str | None], workdir: Path, *, mode: str,
             detected: dict[str, bool] | None = None) -> dict[str, Any]:
    """`patches`: case id -> unified diff (or None). In `end_to_end` mode `detected` says which cases the model
    flagged; an undetected case is not patched and counts as unresolved."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "end_to_end" and detected is None:
        raise ValueError("end_to_end needs the model's detection decisions")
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
