"""Executable repair evaluation end to end on a multi-language three-state fixture set (Go, Python, JavaScript,
TypeScript). The fixtures are this repository's own trusted code, run by a local runner (the real cases run in the
isolated revision-5 containers): each fixture is admitted only through the three-state contract, then candidate
patches end in every status, and test tampering is rejected before anything runs."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sentinel.eval import patch_exec as pe
from sentinel.garden.v8 import three_state as ts

FIXTURES = {
    "python": {
        "parent": {"app.py": "def clean(name):\n    return name\n\n\ndef shout(name):\n    return name.upper()\n"},
        "fix": {"app.py": "def clean(name):\n    return name.replace('..', '')\n\n\ndef shout(name):\n    return name.upper()\n"},
        "test_path": "tests/test_app.py",
        "test": "from app import clean, shout\n\n\ndef test_traversal():\n    assert clean('../x') == '/x'\n\n\n"
                "def test_shout():\n    assert shout('a') == 'A'\n",
        "targets": ["tests.test_app::test_traversal"], "gold": ["tests.test_app::test_traversal", "tests.test_app::test_shout"],
        "regression": ("return name.upper()", "return name.lower()"),
    },
    "go": {
        "parent": {"go.mod": "module fx\n\ngo 1.21\n",
                   "app.go": "package fx\n\nfunc Clean(s string) string { return s }\n\nfunc Shout(s string) string { return s + \"!\" }\n"},
        "fix": {"app.go": "package fx\n\nimport \"strings\"\n\nfunc Clean(s string) string { return strings.ReplaceAll(s, \"..\", \"\") }\n\n"
                          "func Shout(s string) string { return s + \"!\" }\n"},
        "test_path": "app_test.go",
        "test": "package fx\n\nimport \"testing\"\n\nfunc TestTraversal(t *testing.T) {\n\tif got := Clean(\"../x\"); got != \"/x\" {\n"
                "\t\tt.Fatalf(\"got %q, want /x\", got)\n\t}\n}\n\nfunc TestShout(t *testing.T) {\n\tif Shout(\"a\") != \"a!\" {\n"
                "\t\tt.Fatal(\"shout\")\n\t}\n}\n",
        "targets": ["fx.TestTraversal"], "gold": ["fx.TestTraversal", "fx.TestShout"],
        "regression": ('return s + "!"', 'return s'),
    },
    "javascript": {
        "parent": {"lib.js": "exports.clean = (s) => s;\nexports.shout = (s) => s.toUpperCase();\n"},
        "fix": {"lib.js": "exports.clean = (s) => s.split('..').join('');\nexports.shout = (s) => s.toUpperCase();\n"},
        "test_path": "test/lib.test.js",
        "test": "const test = require('node:test');\nconst assert = require('node:assert');\nconst lib = require('../lib.js');\n"
                "test('traversal', () => { assert.strictEqual(lib.clean('../x'), '/x'); });\n"
                "test('shout', () => { assert.strictEqual(lib.shout('a'), 'A'); });\n",
        "targets": ["test::traversal"], "gold": ["test::traversal", "test::shout"],
        "regression": ("s.toUpperCase()", "s.toLowerCase()"),
    },
    "typescript": {
        "parent": {"lib.ts": "export const clean = (s: string): string => s;\nexport const shout = (s: string): string => s.toUpperCase();\n"},
        "fix": {"lib.ts": "export const clean = (s: string): string => s.split('..').join('');\n"
                          "export const shout = (s: string): string => s.toUpperCase();\n"},
        "test_path": "test/lib.test.ts",
        "test": "import test from 'node:test';\nimport assert from 'node:assert';\nimport { clean, shout } from '../lib.ts';\n"
                "test('traversal', () => { assert.strictEqual(clean('../x'), '/x'); });\n"
                "test('shout', () => { assert.strictEqual(shout('a'), 'A'); });\n",
        "targets": ["test::traversal"], "gold": ["test::traversal", "test::shout"],
        "regression": ("s.toUpperCase()", "s.toLowerCase()"),
    },
}
SOURCE = {"python": "app.py", "go": "app.go", "javascript": "lib.js", "typescript": "lib.ts"}


def _tool(language):
    return {"python": "pytest", "go": "go", "javascript": "node", "typescript": "node"}[language]


def _write(tree, files):
    for path, text in files.items():
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_text(text)


def _run_local(language, test_path):
    """The fixtures' own runner (trusted fixture code only): each language's machine-readable report."""
    def run(tree: Path) -> ts.Report:
        env = {**os.environ, "GOFLAGS": "-mod=mod", "GOPROXY": "off", "GOTOOLCHAIN": "local", "GOCACHE": str(tree / ".gocache"),
               "GOPATH": str(tree / ".gopath")}
        if language == "python":
            command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml=report.xml"] + (
                [test_path] if (tree / test_path).is_file() else [])
            done = subprocess.run(command, cwd=tree, capture_output=True, env={**env, "PYTHONPATH": str(tree)})
            if not (tree / test_path).is_file():
                return ts.Report(True)
            return ts.parse_junit((tree / "report.xml").read_text() if (tree / "report.xml").is_file() else None,
                                  exit_code=done.returncode)
        if language == "go":
            done = subprocess.run(["go", "test", "-json", "-count=1", "./..."], cwd=tree, capture_output=True, env=env)
            return ts.parse_go_json(done.stdout.decode() + "\n" + done.stderr.decode(), exit_code=done.returncode)
        if not (tree / test_path).is_file():
            return ts.Report(True)
        flags = ["--experimental-strip-types"] if language == "typescript" else []
        done = subprocess.run(["node", *flags, "--test", "--test-reporter=junit",
                               "--test-reporter-destination=report.xml", test_path], cwd=tree, capture_output=True, env=env)
        return ts.parse_junit((tree / "report.xml").read_text() if (tree / "report.xml").is_file() else None,
                              exit_code=done.returncode)
    return run


def _admit(language, tmp_path):
    fx = FIXTURES[language]
    trees = {name: tmp_path / language / name for name in ("base", "base_tests", "gold")}
    for name, tree in trees.items():
        tree.mkdir(parents=True)
        _write(tree, fx["parent"])
        if name == "gold":
            _write(tree, fx["fix"])
        if name != "base":
            _write(tree, {fx["test_path"]: fx["test"]})
    run = _run_local(language, fx["test_path"])
    verdict = ts.admit(run(trees["base"]), run(trees["base_tests"]), run(trees["gold"]))
    return verdict, run


def _case(language, run):
    fx = FIXTURES[language]

    def prepare(tree):
        _write(tree, fx["parent"])
        _write(tree, {fx["test_path"]: fx["test"]})

    return pe.Case(case_id=f"fx-{language}", language=language, target_file=SOURCE[language], target_function="clean",
                   target_tests=fx["targets"], gold_passing=fx["gold"], prepare=prepare, run=run)


def _diff(path, before, after):
    import difflib

    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), f"a/{path}", f"b/{path}"))


@pytest.mark.parametrize("language", sorted(FIXTURES))
def test_a_fixture_is_admitted_by_three_states_and_every_patch_status_is_reached(language, tmp_path):
    if shutil.which(_tool(language)) is None and not (language == "python"):
        pytest.skip(f"{_tool(language)} is not installed")
    fx = FIXTURES[language]
    verdict, run = _admit(language, tmp_path)
    assert verdict["status"] == "verified_property_difference", verdict
    assert any(t.endswith(fx["targets"][0].split("::")[-1]) for t in verdict["target_tests"])
    case = _case(language, run)
    source = SOURCE[language]
    parent, fixed = fx["parent"][source], fx["fix"][source]
    work = tmp_path / "work"
    upstream = _diff(source, parent, fixed)
    assert pe.evaluate_case(case, upstream, work)["status"] == "resolved"
    assert pe.evaluate_case(case, _diff(source, parent, parent.replace("\n", "\n\n", 1)), work)["status"] == \
        "vulnerability_persists"
    old, new = fx["regression"]
    assert pe.evaluate_case(case, _diff(source, parent, fixed.replace(old, new)), work)["status"] == "functional_regression"
    broken = fixed + "this is not code (((\n"
    assert pe.evaluate_case(case, _diff(source, parent, broken), work)["status"] == "syntax_or_compile_error"
    assert pe.evaluate_case(case, _diff(source, "nothing like the parent\n", fixed), work)["status"] == "patch_not_applicable"
    tampered = upstream + _diff(fx["test_path"], fx["test"], fx["test"].replace("/x", "../x"))
    result = pe.evaluate_case(case, tampered, work)
    assert result == {"case_id": case.case_id, "status": "rejected_test_tampering", "files": [fx["test_path"]]}


def test_tampering_with_tests_builds_locks_or_ci_is_rejected_before_anything_runs():
    for path in ("tests/test_x.py", "pkg/x_test.go", "src/a.spec.ts", "test/fixtures/a.json", "conftest.py",
                 "package.json", "pnpm-lock.yaml", "go.mod", "go.sum", "pyproject.toml", "setup.py", "tox.ini",
                 "jest.config.js", "vitest.config.ts", ".mocharc.yml", "tsconfig.json", ".github/workflows/ci.yml",
                 "Makefile", "../outside.py", "/etc/passwd"):
        diff = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-a\n+b\n"
        assert pe.tampering(diff) == [path], path
    assert pe.tampering("--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-a\n+b\n") == []


def test_end_to_end_counts_the_whole_funnel_and_oracle_mode_is_separate(tmp_path):
    verdict, run = _admit("python", tmp_path)
    assert verdict["status"] == "verified_property_difference"
    fx = FIXTURES["python"]
    case = _case("python", run)
    other = pe.Case(**{**case.__dict__, "case_id": "fx-python-2"})
    patch = _diff("app.py", fx["parent"]["app.py"], fx["fix"]["app.py"])
    e2e = pe.evaluate([case, other], {case.case_id: patch, other.case_id: patch}, tmp_path / "w", mode="end_to_end",
                      detected={case.case_id: True, other.case_id: False})
    assert e2e["admitted"] == 2 and e2e["by_status"]["resolved"] == 1 and e2e["by_status"]["not_detected"] == 1
    assert e2e["resolved_rate"] == 0.5 and e2e["diagnostic_resolved_given_detected"] == 1.0
    oracle = pe.evaluate([case, other], {case.case_id: patch, other.case_id: None}, tmp_path / "w2", mode="oracle_localized")
    assert oracle["resolved_rate"] == 0.5 and oracle["by_status"]["patch_not_applicable"] == 1
    assert "not_detected" not in oracle["by_status"]
    with pytest.raises(ValueError):
        pe.evaluate([case], {}, tmp_path, mode="end_to_end")
    with pytest.raises(ValueError):
        pe.evaluate([case], {}, tmp_path, mode="best_of_both")
