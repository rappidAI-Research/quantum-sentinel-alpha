"""v8 acquisition: vulnerable and fixed source trees of approved Garden fixes (content-addressed, resumable).

Each fix commit and its parent are fetched once into the shared shallow cache; only source files of the
family's language, dependency manifests and root license files are kept (tests, vendored and generated code
excluded), which is what context reconstruction reads. A tree manifest (SHA-256 per file) makes every later
stage reproducible; a rebuild elsewhere re-fetches by commit SHA and must reproduce the manifest exactly.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import secrets
import shutil
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

from sentinel.ess import verify
from sentinel.garden import code as garden_code
from sentinel.garden.v8 import common, regress

TREES = common.RUNS / "trees"
SUFFIXES = {"go": {".go"}, "python": {".py"}, "javascript": {".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx"},
            "typescript": {".ts", ".tsx", ".js", ".mjs", ".cjs", ".jsx"}}
MAX_TREE_FILES = 20000
ACQUISITION_VERSION = "git-object-parents-1"


def keep(path: str, language: str) -> bool:
    p = PurePosixPath(path)
    if verify.is_license_file(path) or p.name in verify.MANIFEST_NAMES:
        return len(p.parts) <= 3
    if p.suffix not in SUFFIXES.get(language, set()):
        return False
    if any(part in verify.EXCLUDED_PARTS for part in p.parts[:-1]):
        return False
    return garden_code.path_role(path) == "source"


def tree_manifest(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def cached_family(family: dict[str, Any]) -> dict[str, Any] | None:
    root = TREES / family["fixed_revision"]
    try:
        result = json.loads((root / "acquired.json").read_bytes())
        if (result.get("acquisition_version") != ACQUISITION_VERSION or result.get("status") != "acquired"
                or any(result.get(k) != family[k] for k in
                       ("repository_key", "fixed_revision", "vulnerable_revision", "language"))):
            return None
        for side in ("vulnerable", "fixed"):
            if not (root / side).is_dir() or any(p.is_symlink() for p in (root / side).rglob("*")):
                return None
            manifest = tree_manifest(root / side)
            if result[side] != {"files": len(manifest),
                                "tree_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}:
                return None
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def acquire_family(family: dict[str, Any]) -> dict[str, Any]:
    """Keep the repository cache leased until all archive reads are complete."""
    with regress.repository_lock(family["repository_key"]):
        return _acquire_family_locked(family)


def _acquire_family_locked(family: dict[str, Any]) -> dict[str, Any]:
    fix = family["fixed_revision"]
    if not __import__("re").fullmatch(r"[0-9a-f]{40}", fix):
        raise ValueError("full fix SHA required")
    locks = TREES / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    with regress._LOCKS[f"tree:{fix}"], (locks / f"{fix}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if result := cached_family(family):
            gitdir = regress.fetch(family["repository_key"], fix, family["vulnerable_revision"])
            expected = [[s, p] for s, p in regress.changed(gitdir, family["vulnerable_revision"], fix)]
            if result.get("changed_files") == expected:
                return result
        out_dir = TREES / fix
        if out_dir.exists():
            out_dir.rename(TREES / f"{fix}.invalid-{secrets.token_hex(8)}")
        return _acquire_family(family)


def _acquire_family(family: dict[str, Any]) -> dict[str, Any]:
    fix, parent = family["fixed_revision"], family["vulnerable_revision"]
    out_dir = TREES / fix
    record_path = out_dir / "acquired.json"
    started = time.monotonic()
    result: dict[str, Any] = {"family_id": family["family_id"], "repository_key": family["repository_key"],
                              "fixed_revision": fix, "vulnerable_revision": parent, "language": family["language"],
                              "acquisition_version": ACQUISITION_VERSION}
    try:
        gitdir = regress.fetch(family["repository_key"], fix, parent)
        files = regress.changed(gitdir, parent, fix)
        result["changed_files"] = [[s, p] for s, p in files]
        for side, rev in (("vulnerable", parent), ("fixed", fix)):
            staged = out_dir / f"_{side}"
            shutil.rmtree(staged, ignore_errors=True)
            regress.archive(gitdir, rev, staged)
            target = out_dir / side
            shutil.rmtree(target, ignore_errors=True)
            kept = 0
            for path in sorted(staged.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(staged).as_posix()
                    if keep(rel, family["language"]) and path.stat().st_size <= 1_000_000 and kept < MAX_TREE_FILES:
                        dest = target / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        path.replace(dest)
                        kept += 1
            shutil.rmtree(staged, ignore_errors=True)
            manifest = tree_manifest(target) if target.is_dir() else {}
            result[side] = {"files": len(manifest),
                            "tree_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}
        result["status"] = "acquired"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = round(time.monotonic() - started, 1)
    common.write_json(record_path, result)
    return result


def run(ecosystems: tuple[str, ...], workers: int = 4, log=print) -> dict[str, Any]:
    fams = [f for f in regress.families(ecosystems) if not f["excluded"]]
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in fams:
        by_repo[f["repository_key"]].append(f)
    done = Counter()
    lock = threading.Lock()

    def repo_job(key: str) -> None:
        for f in by_repo[key]:
            result = acquire_family(f)
            with lock:
                done[result["status"]] += 1
                if sum(done.values()) % 25 == 0:
                    log(f"[v8-acquire] {dict(done)}")
        # the Go/npm regression stages keep their own caches; acquired trees no longer need this one
        if all((regress.outcome_path(f)).is_file() or f["ecosystem"] == "PyPI" for f in by_repo[key]):
            regress.drop_repository_cache(key)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(repo_job, sorted(by_repo)))
    log(f"[v8-acquire] done {dict(done)}")
    return summary(ecosystems)


def summary(ecosystems: tuple[str, ...]) -> dict[str, Any]:
    fams = [f for f in regress.families(ecosystems) if not f["excluded"]]
    status = Counter()
    for f in fams:
        path = TREES / f["fixed_revision"] / "acquired.json"
        status[json.loads(path.read_text())["status"] if path.is_file() else "pending"] += 1
    return {"families": len(fams), "status": dict(status)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v8.acquire")
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--ecosystems", default="Go,npm,PyPI")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    ecos = tuple(args.ecosystems.split(","))
    print(json.dumps(run(ecos, args.workers) if args.command == "run" else summary(ecos), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
