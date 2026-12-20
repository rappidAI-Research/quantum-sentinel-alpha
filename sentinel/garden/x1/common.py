"""Shared paths, pins and helpers of the expansion candidate X1."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from sentinel.train.config import PROJECT_ROOT

DATA = "data/garden/x1"
RUNS = "runs/garden_x1"
# Pinned source revisions (full SHA-1); `acquire` refuses anything else.
PINS = {
    "vulndb": ("https://github.com/golang/vulndb.git", "f764e30d5e27e614a783fcc8692f29c18c7a55e5"),
    "sven": ("https://github.com/eth-sri/sven.git", "e8449a0d54a5ae0bbdc6bb236330b8c7ec71df57"),
}
V82_EXPORT = "runs/garden_v82/export"
V82_MANIFEST = "data/garden/v82/export_manifest.json"
_ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true", "LC_ALL": "C"}


class X1Error(RuntimeError):
    pass


def git(cwd: Path, *args: str, timeout: int = 600) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, env=_ENV, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise X1Error(f"git {' '.join(args[:2])} failed: {done.stderr.strip()[:300]}")
    return done.stdout


def pinned_source(root: Path, name: str) -> Path:
    """The source checkout at its pin; raises unless HEAD is exactly the pinned commit."""
    path = root / RUNS / "src" / name
    if not (path / ".git").exists():
        raise X1Error(f"{name} is not acquired: python -m sentinel.garden.x1 acquire")
    head = _head(path)
    if head != PINS[name][1]:
        raise X1Error(f"{name} is at {head}, not at its pin {PINS[name][1]}")
    return path


def _head(path: Path) -> str | None:
    try:
        return git(path, "rev-parse", "--verify", "-q", "HEAD").strip()
    except X1Error:  # no commit yet (an interrupted acquire)
        return None


def acquire(root: Path, name: str) -> Path:
    """Fetch exactly the pinned commit of a source (shallow) and check it out detached."""
    url, pin = PINS[name]
    path = root / RUNS / "src" / name
    if (path / ".git").exists() and _head(path) == pin:
        return path
    path.mkdir(parents=True, exist_ok=True)
    if not (path / ".git").exists():
        git(path, "init", "-q")
    if "origin" in git(path, "remote").split():  # an interrupted earlier acquire left the remote behind
        git(path, "remote", "set-url", "origin", url)
    else:
        git(path, "remote", "add", "origin", url)
    git(path, "fetch", "-q", "--depth=1", "origin", pin, timeout=1800)
    git(path, "checkout", "-q", "--detach", "FETCH_HEAD")
    return pinned_source(root, name)


def family_meta(root: Path, family_id: str, v8: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Family metadata: the committed v8 register, else the private v8.1 intake record of the host."""
    if family_id in v8:
        return v8[family_id]
    path = root / "runs/garden_v81/intake/families" / f"{family_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def v8_families(root: Path) -> dict[str, dict[str, Any]]:
    out = {}
    with open(root / "data/garden/v8/families.jsonl", encoding="utf-8") as handle:
        for line in handle:
            d = json.loads(line)
            out[d["family_id"]] = d
    return out


def export_rows(root: Path, export_dir: str = V82_EXPORT) -> list[dict[str, Any]]:
    rows = []
    for split in ("train", "validation"):
        with open(root / export_dir / f"{split}.jsonl", encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle]
    return rows


def dump(value: Any) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def project_root() -> Path:
    return PROJECT_ROOT
