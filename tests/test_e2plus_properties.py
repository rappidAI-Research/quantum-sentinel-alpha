"""Only the committed, project-authored pure policy fixtures are ever executed."""
import json
import shutil
import subprocess
import sys

import pytest

from sentinel.eval.sandbox import ContainerExecutor, IsolationUnavailable
from sentinel.garden.e2plus import cleanroom


def cases(language):
    return [c for c in cleanroom()[0] if c["language"] == language]


def _python():
    rows = cases("python")
    code = "\n".join(row["code"] for row in rows)
    checks = "\n".join(
        f"assert {row['entry']}(*{check['args']!r}) == {check['expected']!r}, {row['record_id']!r}"
        for row in rows for check in row["checks"]
    )
    return code, checks


def test_trusted_python_properties(tmp_path):
    code, checks = _python()
    path = tmp_path / "policy.py"
    path.write_text(code + "\n" + checks)
    result = subprocess.run([sys.executable, "-I", "-B", str(path)], cwd=tmp_path, env={},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_trusted_python_properties_container():
    executor = ContainerExecutor()
    try:
        executor.preflight()
    except IsolationUnavailable as exc:
        pytest.skip(str(exc))
    ok, problem = executor.execute(*_python())
    assert ok, problem


@pytest.mark.parametrize("language,ext", [("javascript", "mjs"), ("typescript", "mts")])
def test_trusted_node_properties(language, ext, tmp_path):
    executable = shutil.which("node")
    if executable is None:
        pytest.skip("Node not installed")
    version = subprocess.run([executable, "--version"], capture_output=True, check=True, text=True, timeout=5).stdout
    if int(version.split(".")[0][1:]) < 22:
        pytest.skip("requires a Node runtime supporting TS type stripping")
    rows = cases(language)
    source = "import {deepStrictEqual} from 'node:assert/strict';\n"
    source += "\n".join(r["code"] for r in rows)
    for row in rows:
        for check in row["checks"]:
            source += (f"deepStrictEqual({row['entry']}(...{json.dumps(check['args'])}), "
                       f"{json.dumps(check['expected'])}, {json.dumps(row['record_id'])});\n")
    path = tmp_path / f"cases.{ext}"
    path.write_text(source)
    result = subprocess.run([executable, "--experimental-strip-types", "--permission", f"--allow-fs-read={path}", str(path)],
                            cwd=tmp_path, env={}, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_trusted_go_properties(tmp_path):
    executable = shutil.which("go")
    if executable is None:
        pytest.skip("Go not installed")
    rows = cases("go")
    source = "package main\n\n" + "\n".join(r["code"] for r in rows) + "\nfunc main(){\n"
    for row in rows:
        for check in row["checks"]:
            args = ", ".join(json.dumps(a) for a in check["args"])
            source += f"if {row['entry']}({args}) != {json.dumps(check['expected'])} {{ panic({json.dumps(row['record_id'])}) }}\n"
    path = tmp_path / "cases.go"
    path.write_text(source + "}\n")
    result = subprocess.run([executable, "run", str(path)], cwd=tmp_path, capture_output=True, text=True, timeout=90,
                            env={"GOPROXY": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local", "GOENV": "off",
                                 "GO111MODULE": "off", "CGO_ENABLED": "0", "GOCACHE": str(tmp_path / "cache")})
    assert result.returncode == 0, result.stderr
