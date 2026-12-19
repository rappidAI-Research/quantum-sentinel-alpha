"""v8 source 2: upstream security regression tests of approved Garden fixes (Tier A candidates).

For each approved fix commit (owner-approved repositories only), the fix commit and its parent are fetched
shallowly into a content-addressed cache. The tests the fix added or changed are identified syntactically.
The vulnerable tree is the parent with only those test files (and changed testdata) overlaid; the fixed tree
is the fix commit. Dependencies are fetched on the host by the language's package tool without running any
repository code; the tests then run in a disposable container without network, capabilities or host write
access, against both trees. Classification reuses the conservative ESS rules: only a test-level failure on
the vulnerable tree that passes on the fixed tree is a verified security-property difference.

Go is implemented first because its modules are hermetic; other ecosystems are reported as not attempted.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from typing import Any

from sentinel.ess import verify
from sentinel.garden import syntax
from sentinel.garden.v8 import common

ROOT = common.RUNS / "regress"
GIT_CACHE = common.RUNS / "git"
GOMODCACHE = common.RUNS / "gomodcache"
GARDEN_MANIFEST = common.PROJECT_ROOT / "data" / "garden" / "seed_v6" / "manifest.jsonl"
# golang:1.27-bookworm (go1.27.5): newer than every go directive, so no toolchain switch is needed offline
GO_IMAGE = "golang@sha256:d4287285014a0f2664e06158c254c19ac707abbdc2120e66cf6a5b6b6d29ed8f"
GIT = ["git", "--no-replace-objects", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "protocol.file.allow=never",
       "-c", "protocol.ext.allow=never", "-c", "credential.helper=", "-c", "advice.detachedHead=false"]
MAX_REPO_BYTES = 1_500_000_000
MAX_GIT_CACHE_BYTES = 12_000_000_000
MAX_FALLBACK_BYTES = 512_000_000
MIN_GIT_FREE_BYTES = 6_000_000_000
TRANSFER_TIMEOUT = 600
FALLBACK_TIMEOUT = 180
MAX_ARCHIVE_BYTES = 2_500_000_000
MIN_ARCHIVE_FREE_BYTES = 512_000_000
_HELD_LOCKS = threading.local()
POLICY = {**{k: v for k, v in verify.POLICY.items() if k not in ("capabilities", "host_mounts")},
          "version": "garden-v8-regress-isolation-v1", "capabilities": "drop ALL",
          "host_mounts": "two read-only bind mounts: the tree and the pre-fetched module cache",
          "memory_mib": 6144, "tmpfs_tmp_mib": 4096}
_LOCKS: dict[str, threading.RLock] = defaultdict(threading.RLock)
# Runner fixes (2026-12-12, Garden v8.1 Tier-A follow-up), isolation unchanged: vendored Go modules build with
# -mod=vendor (the module cache is deliberately not prefetched for them); an npm install that fails only on peer-
# dependency resolution (ERESOLVE) is retried with --legacy-peer-deps, still with --ignore-scripts.
# Runner fixes (2026-12-18, Garden v8.2 re-runs), isolation unchanged: Python dependencies from a setup.py are parsed
# with `ast` (implicit concatenation and environment markers had split into fragments such as `and` or `3.8`, and
# its test extras are read like setup.cfg's); tox factor-conditional deps (`django110: Django<1.11`) and bare version
# numbers (requirements/python-version.txt) are no longer taken for package names.
RUNNER_REVISION = "garden-v8-regress-runners-4"


# ---------------------------------------------------------------------------------------------
# Families (approved Garden v6 fixes; identifiers only)
# ---------------------------------------------------------------------------------------------
def families(ecosystems: tuple[str, ...] = ("Go",)) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for line in GARDEN_MANIFEST.read_text().splitlines():
        r = json.loads(line)
        if (r.get("governance") or {}).get("approval_status") != "training_approved":
            continue
        if r["kind"] not in ("vulnerable", "post_fix"):
            continue
        p = r["provenance"]
        if p["ecosystem"] not in ecosystems:
            continue
        key = (p["repository_key"], p["fixed_revision"])
        f = grouped.setdefault(key, {
            "family_id": "gv8-rt-" + hashlib.sha256(f"{key[0]}@{key[1]}".encode()).hexdigest()[:16],
            "ecosystem": p["ecosystem"], "language": r["label"]["language"], "repository_key": p["repository_key"],
            "fixed_revision": p["fixed_revision"], "vulnerable_revision": p["vulnerable_revision"],
            "fix_committed_at": p["fix_committed_at"], "advisories": set(), "aliases": set(), "records": [],
            "split": common.split_for(p["repository_key"], p["fix_committed_at"])})
        f["advisories"].add(p["advisory_id"])
        f["aliases"].update(p.get("aliases") or [])
        f["records"].append({"record_id": r["record_id"], "kind": r["kind"], "file_path": p["file_path"],
                             "function": p.get("excerpt_function"), "lines": p.get("excerpt_file_lines"),
                             "cwe": r["label"].get("cwe"), "alternate_cwes": r["label"].get("alternate_cwes", []),
                             "decision": r["label"]["decision"], "content_sha256": p["content_sha256"],
                             "pair_id": r.get("pair_id")})
    out = []
    for f in grouped.values():
        f["advisories"], f["aliases"] = sorted(f["advisories"]), sorted(f["aliases"])
        cves = {a for a in f["aliases"] + f["advisories"] if a.startswith("CVE-")}
        f["excluded"] = ("ess_pilot" if any(common.pilot_excluded(c, f["repository_key"]) for c in cves or {None})
                         else None if f["split"] in ("train", "validation") else f"split_{f['split']}")
        out.append(f)
    return sorted(out, key=lambda f: f["family_id"])


# ---------------------------------------------------------------------------------------------
# Git acquisition (content-addressed cache, no checkout hooks or filters)
# ---------------------------------------------------------------------------------------------
def _git_env() -> dict[str, str]:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "/bin/false", "GIT_CONFIG_NOSYSTEM": "1"}
    for key in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
                "GIT_SHALLOW_FILE", "GIT_INDEX_FILE", "GIT_QUARANTINE_PATH"):
        env.pop(key, None)
    return env


class GitOperationError(RuntimeError):
    def __init__(self, command: list[str], returncode: int, stderr: bytes):
        self.command = command
        self.returncode = returncode
        self.stderr = stderr.decode(errors="replace").strip()
        super().__init__(f"{shlex.join(command)} exited {returncode}: {self.stderr[-2000:]}")


def _git(gitdir: Path, *args: str, timeout: int = 900, check: bool = True) -> subprocess.CompletedProcess:
    command = [*GIT, "-C", str(gitdir), *args]
    done = subprocess.run(command, capture_output=True, timeout=timeout, env=_git_env(), check=False)
    if check and done.returncode != 0:
        raise GitOperationError(command, done.returncode, done.stderr)
    return done


def _cache_path(repository_key: str) -> Path:
    return GIT_CACHE / repository_key.lower().replace("/", "__")


@contextmanager
def repository_lock(repository_key: str):
    key = repository_key.lower()
    if not re.fullmatch(r"[a-z0-9_.-]+/[a-z0-9_.-]+", key) or any(p in (".", "..") for p in key.split("/")):
        raise ValueError("invalid repository key")
    path = _cache_path(key)
    GIT_CACHE.mkdir(parents=True, exist_ok=True)
    # Use the same key for the lock and path, including case aliases. Nested callers on this thread
    # already own the file lock. The lock file lives outside the cache directory it protects.
    held = getattr(_HELD_LOCKS, "paths", set())
    if path in held:
        yield
        return
    locks = GIT_CACHE / ".locks"
    locks.mkdir(exist_ok=True)
    with _LOCKS[str(path)], (locks / (path.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _HELD_LOCKS.paths = held | {path}
        try:
            yield
        finally:
            _HELD_LOCKS.paths = held


def drop_repository_cache(repository_key: str) -> None:
    with repository_lock(repository_key), (GIT_CACHE / ".transfer.lock").open("a") as transfer_lock:
        fcntl.flock(transfer_lock, fcntl.LOCK_EX)
        shutil.rmtree(_cache_path(repository_key), ignore_errors=True)


def repository_url(repository_key: str) -> str:
    return f"https://github.com/{repository_key}.git"


def commit_metadata(gitdir: Path, revision: str) -> dict[str, Any]:
    """Read and hash the actual commit object. Shallow traversal and replacement refs cannot hide parents."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("acquisition requires a full commit SHA")
    raw = _git(gitdir, "cat-file", "commit", revision).stdout
    digest = hashlib.sha1(b"commit " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if digest != revision:
        raise ValueError("commit object hash mismatch")
    headers = raw.split(b"\n\n", 1)[0].splitlines()
    trees = [line[5:].decode("ascii") for line in headers if line.startswith(b"tree ")]
    parents = [line[7:].decode("ascii") for line in headers if line.startswith(b"parent ")]
    if len(trees) != 1 or any(not re.fullmatch(r"[0-9a-f]{40}", sha) for sha in [*trees, *parents]):
        raise ValueError("invalid commit metadata")
    return {"revision": revision, "tree": trees[0], "parents": parents}


def _require_commit(gitdir: Path, revision: str) -> dict[str, Any]:
    meta = commit_metadata(gitdir, revision)
    objects = _git(gitdir, "rev-list", "--objects", "--no-object-names", "--missing=print", meta["tree"])
    if any(line.startswith(b"?") for line in objects.stdout.splitlines()):
        raise ValueError(f"incomplete tree for {revision}")
    return meta


def _complete_commit(gitdir: Path, revision: str) -> bool:
    try:
        _require_commit(gitdir, revision)
        return True
    except (RuntimeError, ValueError):
        return False


def _cache_size(path: Path) -> int:
    size = 0
    for file in path.rglob("*"):
        with suppress(FileNotFoundError):  # index-pack may atomically rename a temporary file
            if file.is_file():
                size += file.stat().st_size
    return size


class AcquisitionLimit(RuntimeError):
    pass


def _transfer(stage: Path, pins: list[str], *, shallow: bool, max_bytes: int, lease_fd: int) -> None:
    timeout = TRANSFER_TIMEOUT if shallow else FALLBACK_TIMEOUT
    options = ["--depth=2"] if shallow else []
    command = [*GIT, "-C", str(stage), "-c", "fetch.fsckObjects=true", "-c", "fetch.unpackLimit=1",
               "fetch", "--quiet", "--no-auto-maintenance", "--no-tags", "--no-write-fetch-head",
               *options, "origin", *pins]
    # The file limit is inherited by index-pack. The monitor also limits total staging size and
    # minimum free space. Serialize transfers so a parallel fetch cannot consume the same budget.
    # Use the same inherited hard and soft limits without depending on Linux util-linux.
    limiter = ("import os,resource,sys; n=int(sys.argv[1]); "
               "resource.setrlimit(resource.RLIMIT_FSIZE,(n,n)); os.execvp(sys.argv[2],sys.argv[2:])")
    limited = ["timeout", "--signal=KILL", f"{timeout}s", sys.executable, "-I", "-S", "-c",
               limiter, str(max_bytes), *command]
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryFile(dir=stage) as stderr, subprocess.Popen(
            limited, stdout=subprocess.DEVNULL, stderr=stderr, start_new_session=True, env=_git_env(), pass_fds=(lease_fd,)) as proc:
        try:
            while proc.poll() is None:
                if shutil.disk_usage(stage).free < MIN_GIT_FREE_BYTES or _cache_size(stage) >= max_bytes:
                    raise AcquisitionLimit(f"Git transfer disk limit ({max_bytes} bytes): {shlex.join(command)}")
                if time.monotonic() >= deadline:
                    raise GitOperationError(command, 124, b"transfer timed out")
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        stderr.seek(0, os.SEEK_END)
        stderr.seek(max(0, stderr.tell() - 4096))
        error = stderr.read()
    if _cache_size(stage) > max_bytes or shutil.disk_usage(stage).free < MIN_GIT_FREE_BYTES:
        raise AcquisitionLimit(f"Git transfer disk limit ({max_bytes} bytes): {shlex.join(command)}")
    if proc.returncode:
        if proc.returncode in (124, 137):
            error = b"transfer timed out or its process group was killed: " + error
        raise GitOperationError(command, proc.returncode, error)


def _download(gitdir: Path, pins: list[str], *, shallow: bool) -> None:
    with (GIT_CACHE / ".transfer.lock").open("a") as transfer_lock:
        fcntl.flock(transfer_lock, fcntl.LOCK_EX)
        # A terminated process may leave one uncommitted stage. No Git transport may reuse it.
        stage = GIT_CACHE / ".transfer"
        if stage.exists():
            shutil.rmtree(stage)
        budget = min(MAX_REPO_BYTES - _cache_size(gitdir), MAX_GIT_CACHE_BYTES - _cache_size(GIT_CACHE),
                     shutil.disk_usage(GIT_CACHE).free - MIN_GIT_FREE_BYTES)
        if not shallow:
            budget = min(budget, MAX_FALLBACK_BYTES)
        if budget <= 0:
            raise AcquisitionLimit(f"Git cache budget exhausted for {gitdir.name}; required pins: {', '.join(pins)}")
        try:
            stage.mkdir(mode=0o700)
            _git(stage, "init", "-q", "--bare", "--template=")
            url = _git(gitdir, "config", "--get", "remote.origin.url").stdout.decode().strip()
            _git(stage, "remote", "add", "origin", url)
            _transfer(stage, pins, shallow=shallow, max_bytes=budget, lease_fd=transfer_lock.fileno())
            for pin in pins:
                _require_commit(stage, pin)
            if not shallow and (stage / "shallow").exists():
                raise RuntimeError("non-shallow fallback received shallow history")
            src = stage / "objects" / "pack"
            packs = sorted(src.glob("pack-*.pack"))
            if not packs:
                raise RuntimeError("verified Git transfer produced no pack")
            target = gitdir / "objects" / "pack"
            for pack in packs:
                index = pack.with_suffix(".idx")
                if not index.is_file():
                    raise RuntimeError(f"Git pack has no index: {pack.name}")
                # Both directories are on the same filesystem; no pack data is copied. The pack was
                # checked by index-pack's strict fetch mode, and is verified again at the requested pins.
                pack.replace(target / pack.name)
                index.replace(target / index.name)
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def _fetch_missing(gitdir: Path, pins: list[str]) -> None:
    if not pins:
        return
    try:
        try:
            _download(gitdir, pins, shallow=True)
        except GitOperationError as first:
            if not any(reason in first.stderr.lower() for reason in
                       ("timed out", "connection reset", "could not resolve", "early eof", "http 502", "http 503", "http 504")):
                raise
            _download(gitdir, pins, shallow=True)
    except GitOperationError as exc:
        # A single isolated full fetch is only for a demonstrable shallow-state failure.
        if not any(reason in exc.stderr.lower() for reason in
                   ("shallow file has changed since we read it", "shallow.lock", "shallow update not allowed")):
            raise
        note = gitdir.with_name(gitdir.name + ".fetch-failure.txt")
        note.write_text(str(exc) + "\n")
        try:
            _download(gitdir, pins, shallow=False)
        except (RuntimeError, ValueError, OSError) as fallback:
            raise RuntimeError(f"isolated non-shallow fallback failed: {fallback}; primary failure: {exc}") from fallback


def fetch(repository_key: str, *revisions: str) -> Path:
    """Acquire explicit snapshots and the primary pin's direct parents. Hold repository_lock while using the result."""
    if not revisions or any(not re.fullmatch(r"[0-9a-f]{40}", rev) for rev in revisions):
        raise ValueError("acquisition requires full commit SHAs")
    gitdir = _cache_path(repository_key)
    with repository_lock(repository_key):
        if not (gitdir / "HEAD").exists():
            gitdir.mkdir(parents=True, exist_ok=True)
            _git(gitdir, "init", "-q", "--bare", "--template=")
        url = repository_url(repository_key)
        origin = _git(gitdir, "config", "--get", "remote.origin.url", check=False)
        if origin.returncode == 1:
            _git(gitdir, "remote", "add", "origin", url)
        elif origin.returncode or origin.stdout.decode().strip() != url:
            raise ValueError("Git cache origin differs from the requested repository")
        pins = list(dict.fromkeys(revisions))
        _fetch_missing(gitdir, [pin for pin in pins if not _complete_commit(gitdir, pin)])
        parents = _require_commit(gitdir, pins[0])["parents"]
        _fetch_missing(gitdir, [parent for parent in parents if not _complete_commit(gitdir, parent)])
        for pin in dict.fromkeys([*pins, *parents]):
            _require_commit(gitdir, pin)
    return gitdir


def archive(gitdir: Path, revision: str, dest: Path) -> int:
    """Extract regular files with bounded temporary disk use and no archive-controlled links."""
    dest.mkdir(parents=True, exist_ok=True)
    command = [*GIT, "-C", str(gitdir), "archive", "--format=tar", revision]
    count = size = 0
    with tempfile.TemporaryFile(dir=dest.parent) as stderr, subprocess.Popen(
            ["timeout", "--signal=KILL", "900s", *command], stdout=subprocess.PIPE,
            stderr=stderr, start_new_session=True, env=_git_env()) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for member in tar:
                    if not member.isreg():
                        continue
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or ".." in path.parts:
                        continue
                    size += member.size
                    if size > MAX_ARCHIVE_BYTES or shutil.disk_usage(dest).free - member.size < MIN_ARCHIVE_FREE_BYTES:
                        raise AcquisitionLimit(f"Git archive disk limit: {shlex.join(command)} ({dest})")
                    target = dest / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, target.open("wb") as file:
                        shutil.copyfileobj(source, file, length=1_048_576)
                    target.chmod(0o644)
                    count += 1
        finally:
            # On an extraction exception close the pipe and stop the process group before returning.
            proc.stdout.close()
            if sys.exc_info()[0] is not None and proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if proc.wait() != 0:
            stderr.seek(0)
            raise GitOperationError(command, proc.returncode, stderr.read())
    for directory in [dest, *[p for p in dest.rglob("*") if p.is_dir()]]:
        directory.chmod(0o755)
    return count


def changed(gitdir: Path, parent: str, fix: str) -> list[tuple[str, str]]:
    out = _git(gitdir, "diff", "--name-status", "--no-renames", parent, fix).stdout.decode(errors="replace")
    rows = []
    for line in out.splitlines():
        status, _, path = line.partition("\t")
        if path and not PurePosixPath(path).is_absolute() and ".." not in PurePosixPath(path).parts:
            rows.append((status[:1], path))
    return rows


def show(gitdir: Path, rev: str, path: str) -> str | None:
    done = _git(gitdir, "show", f"{rev}:{path}", check=False)
    return done.stdout.decode(errors="replace") if done.returncode == 0 else None


# ---------------------------------------------------------------------------------------------
# Go: changed tests, module roots, dependency prefetch, isolated execution
# ---------------------------------------------------------------------------------------------
def go_test_functions(text: str | None) -> dict[str, str]:
    if not text:
        return {}
    try:
        src = syntax.parse("go", text)
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for fn in syntax.functions(src):
        if fn.kind == "go_function" and re.match(r"^Test[A-Z0-9_]", fn.name):
            out[fn.name] = src.node_text(fn.node)
    return out


def changed_go_tests(gitdir: Path, parent: str, fix: str, files: list[tuple[str, str]]) -> dict[str, list[str]]:
    """package directory -> test functions the fix added or changed."""
    result: dict[str, set[str]] = defaultdict(set)
    for status, path in files:
        if not path.endswith("_test.go") or status == "D":
            continue
        old, new = go_test_functions(show(gitdir, parent, path)), go_test_functions(show(gitdir, fix, path))
        for name, body in new.items():
            if old.get(name) != body:
                result[str(PurePosixPath(path).parent)].add(name)
    return {k: sorted(v) for k, v in result.items() if v}


def module_root(tree: Path, package_dir: str) -> str | None:
    path = PurePosixPath(package_dir)
    for candidate in [path, *path.parents]:
        if (tree / candidate / "go.mod").is_file():
            return str(candidate)
    return None


def go_env() -> dict[str, str]:
    return {**os.environ, "GOMODCACHE": str(GOMODCACHE), "GOFLAGS": "-mod=mod", "GOTOOLCHAIN": "auto",
            "GOPROXY": "https://proxy.golang.org", "GONOSUMDB": "", "GOPATH": str(common.RUNS / "gopath"),
            "GOCACHE": str(common.RUNS / "gocache-host"), "CGO_ENABLED": "0"}


def prefetch_go(tree: Path, modroot: str) -> dict[str, Any]:
    """`go mod download` on the host: fetches modules (and a required toolchain) without running repo code."""
    started = time.monotonic()
    if (tree / modroot / "vendor" / "modules.txt").is_file():
        return {"ok": True, "vendored": True, "seconds": 0.0}
    done = subprocess.run(["go", "mod", "download"], cwd=tree / modroot, capture_output=True, timeout=1800,
                          env=go_env())
    # toolchain switch needs the toolchain module too; `go version` inside the module triggers that download
    subprocess.run(["go", "version"], cwd=tree / modroot, capture_output=True, timeout=600, env=go_env())
    return {"ok": done.returncode == 0, "seconds": round(time.monotonic() - started, 1),
            "error": done.stderr.decode(errors="replace")[-400:] if done.returncode else None}


def container_args(name: str, tree: Path) -> list[str]:
    p = POLICY
    return ["docker", "run", "--rm", "--name", name, "--network", "none", "--log-driver", "none",
            *[a for v in verify.PROXY_VARIABLES for a in ("--env", f"{v}=")],
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", str(p["pids_limit"]),
            "--memory", f"{p['memory_mib']}m", "--memory-swap", f"{p['memory_mib']}m", "--cpus", str(p["cpus"]),
            "--ulimit", f"nofile={p['nofile']}:{p['nofile']}", "--ulimit", f"fsize={p['file_size_mib'] * 1024 * 1024}",
            "--tmpfs", f"/tmp:rw,nosuid,nodev,exec,size={p['tmpfs_tmp_mib']}m",
            "--mount", f"type=bind,source={tree},target=/src,readonly",
            "--mount", f"type=bind,source={GOMODCACHE},target=/gomodcache,readonly",
            "--env", "GOMODCACHE=/gomodcache", "--env", "GOPROXY=off", "--env", "GOFLAGS=-mod=mod",
            "--env", "GOSUMDB=off", "--env", "GOTOOLCHAIN=local", "--env", "GOCACHE=/tmp/gocache",
            "--env", "HOME=/tmp", "--env", "GOPATH=/tmp/gopath", "--workdir", "/tmp", "--entrypoint", "",
            "--pull", "never", GO_IMAGE]


def check_probe(text: str) -> list[str]:
    """ESS probe rules, with exactly the two read-only mounts and no added capabilities."""
    lines = []
    for line in text.splitlines():
        if line.startswith("MOUNTS="):
            mounts = [m for m in line[7:].split(",") if m and m not in ("/src", "/gomodcache")]
            line = "MOUNTS=" + ",".join(mounts)
        if line.startswith("CapEff="):
            if line != "CapEff=0000000000000000":
                return [f"effective capabilities {line}"]
            line = "CapEff=" + verify.EXPECTED_CAPEFF
        lines.append(line)
    return verify.check_probe("\n".join(lines))


_PROBED = threading.Event()


def probe(tree: Path) -> None:
    GOMODCACHE.mkdir(parents=True, exist_ok=True)
    if _PROBED.is_set():
        return
    done = subprocess.run(container_args(f"gv8-probe-{secrets.token_hex(4)}", tree) + ["bash", "-c", verify.PROBE],
                          capture_output=True, timeout=180, stdin=subprocess.DEVNULL)
    problems = check_probe(done.stdout.decode(errors="replace")) if done.returncode == 0 else [
        f"probe exit {done.returncode}: {done.stderr.decode(errors='replace')[-200:]}"]
    if problems:
        raise verify.IsolationUnavailable("; ".join(problems))
    _PROBED.set()


def run_go_tests(tree: Path, modroot: str, packages: dict[str, list[str]]) -> dict[str, Any]:
    probe(tree)
    names = sorted({t for tests in packages.values() for t in tests})
    regex = "^(" + "|".join(re.escape(n) for n in names) + ")$"
    pkgs = shlex.join("./" + str(PurePosixPath(d).relative_to(modroot)) if d != modroot else "." for d in sorted(packages))
    script = f"cp -r /src /tmp/w && cd /tmp/w/{shlex.quote(modroot)} && go test -count=1 -run '{regex}' {pkgs}"
    name = f"gv8-run-{secrets.token_hex(6)}"
    args = container_args(name, tree)
    if (tree / modroot / "vendor" / "modules.txt").is_file():
        # Select this module's checked-in vendor tree even when an ancestor
        # go.work would otherwise override its dependency resolution.
        args = [a.replace("GOFLAGS=-mod=mod", "GOFLAGS=-mod=vendor") for a in args]
        args[-1:-1] = ["--env", "GOWORK=off"]
    started = time.monotonic()
    timed_out = False
    try:
        done = subprocess.run(args + ["timeout", "-k", "10", "600", "bash", "-c", script],
                              capture_output=True, timeout=800, stdin=subprocess.DEVNULL)
        code, out = done.returncode, done.stdout + b"\n" + done.stderr
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], capture_output=True)
        timed_out, code, out = True, None, (exc.stdout or b"") + (exc.stderr or b"")
    text = out.decode(errors="replace")
    tail = text[-POLICY["max_output_kib"] * 1024:]
    return {"exit_code": code, "timed_out": timed_out or code == 124, "seconds": round(time.monotonic() - started, 1),
            "output_sha256": hashlib.sha256(out).hexdigest(), "analysis": verify.analyze_output(tail),
            "output_tail": tail, "tests": names}


# ---------------------------------------------------------------------------------------------
# JavaScript / TypeScript (npm): changed test files, dependencies without lifecycle scripts, runners
# ---------------------------------------------------------------------------------------------
NODE_IMAGE = "node@sha256:452a97b71465cc1dfb61eddf8e5f3b6f156bab7de21f37d25d8a61eaccc24844"  # node:22-bookworm
NPM_CACHE = common.RUNS / "npm-cache"
JS_TEST_FILE = re.compile(r"(^|/)(test|tests|__tests__|spec|specs)/.*\.[cm]?[jt]sx?$|\.(test|spec)\.[cm]?[jt]sx?$")
RUNNERS = ("jest", "vitest", "mocha", "esmocha", "ava", "tap", "tape")
# a test that fails on the vulnerable tree only because it calls API added by the fix is no property check
API_ERROR = re.compile(r"is not a function|is not a constructor|is not defined|Cannot find module|"
                       r"Cannot read propert(?:y|ies) of undefined|does not provide an export named|"
                       r"SyntaxError: The requested module|ERR_MODULE_NOT_FOUND")


def js_project(tree: Path, test_path: str) -> str | None:
    path = PurePosixPath(test_path).parent
    for candidate in [path, *path.parents]:
        if (tree / candidate / "package.json").is_file():
            return str(candidate)
    return None


def js_runner(tree: Path, project: str) -> str | None:
    try:
        pkg = json.loads((tree / project / "package.json").read_text())
    except (OSError, ValueError):
        return None
    deps = {**(pkg.get("devDependencies") or {}), **(pkg.get("dependencies") or {})}
    script = (pkg.get("scripts") or {}).get("test", "") or ""
    for name in RUNNERS:
        if name in deps or re.search(rf"\b{name}\b", script):
            return name
    if re.search(r"node\s+--test\b", script):
        return "node-test"
    if re.search(r"\b(kcd-scripts|tsdx|react-scripts)\s+test\b", script):
        return "jest"  # these test commands run the jest binary they install
    return None


def install_js(tree: Path, install_dir: str) -> dict[str, Any]:
    """npm install on the host with --ignore-scripts: no package or repository script runs."""
    started = time.monotonic()
    NPM_CACHE.mkdir(parents=True, exist_ok=True)
    lock = (tree / install_dir / "package-lock.json").is_file()
    command = ["npm", "ci" if lock else "install", "--ignore-scripts", "--no-audit", "--no-fund",
               "--loglevel=error", "--cache", str(NPM_CACHE)] + ([] if lock else ["--no-save"])
    env = {**os.environ, "NODE_EXTRA_CA_CERTS": "/root/.ccr/ca-bundle.crt", "npm_config_update_notifier": "false"}
    done = subprocess.run(command, cwd=tree / install_dir, capture_output=True, timeout=1800, env=env)
    if done.returncode != 0 and lock:  # an outdated lock file: fall back to a plain install
        done = subprocess.run(command[:1] + ["install"] + command[2:] + ["--no-save"], cwd=tree / install_dir,
                              capture_output=True, timeout=1800, env=env)
    if done.returncode != 0 and b"ERESOLVE" in done.stderr:  # peer-dependency conflict only: no script runs either way
        retry = command[:1] + ["install"] + command[2:] + ([] if "--no-save" in command else ["--no-save"]) + ["--legacy-peer-deps"]
        done = subprocess.run(retry, cwd=tree / install_dir, capture_output=True, timeout=1800, env=env)
    return {"ok": done.returncode == 0, "seconds": round(time.monotonic() - started, 1),
            "error": done.stderr.decode(errors="replace")[-400:] if done.returncode else None}


def node_container_args(name: str, tree: Path) -> list[str]:
    args = container_args(name, tree)
    # same isolation; swap the Go module cache mount and environment for none
    out, skip = [], 0
    for i, a in enumerate(args):
        if skip:
            skip -= 1
            continue
        if a == "--mount" and "gomodcache" in args[i + 1]:
            skip = 1
            continue
        if a == "--env" and args[i + 1].startswith(("GOMODCACHE", "GOPROXY", "GOFLAGS", "GOSUMDB", "GOTOOLCHAIN",
                                                     "GOCACHE", "GOPATH")):
            skip = 1
            continue
        out.append(a)
    out[-1] = NODE_IMAGE
    return out


def vitest_evidence(before: dict, after: dict) -> dict:
    """Parse Vitest JSON. Require the exact same named assertions to run on both revisions."""
    incomplete = {"status": "incomplete", "reason": "vitest_unmatched_assertions", "poc_kind": "framework"}

    def assertions(run):
        doc = json.loads(run["output_tail"])
        rows = {}
        for suite in doc["testResults"]:
            for test in suite["assertionResults"]:
                key = (suite["name"], test["fullName"])
                if not all(key) or key in rows or not any(key[0].endswith("/" + f) for f in run["tests"]):
                    raise ValueError("unexpected test identity")
                if test["status"] == "failed":
                    errors = " ".join(test["failureMessages"])
                    if not re.search(r"AssertionError|expect\(|expected .+ to ", errors, re.IGNORECASE) or API_ERROR.search(errors):
                        raise ValueError("not an assertion failure")
                rows[key] = test["status"]
        if (not rows or doc["numTotalTests"] != len(rows)
                or doc["numFailedTests"] != list(rows.values()).count("failed")
                or doc["numPassedTests"] != list(rows.values()).count("passed")):
            raise ValueError("inconsistent Vitest counts")
        return rows

    if before["exit_code"] != 1 or after["exit_code"] != 0:
        return incomplete
    if any(r["timed_out"] or r["analysis"]["environment_markers"] for r in (before, after)):
        return incomplete
    try:
        a, b = assertions(before), assertions(after)
    except (ValueError, KeyError, TypeError, AttributeError):
        return incomplete
    failures = [k for k in a if a[k] == "failed"]
    if not failures or a.keys() != b.keys() or any(
            b[k] != ("passed" if a[k] == "failed" else a[k]) for k in a):
        return incomplete
    before["analysis"]["failed_tests"] = [name for _, name in failures]
    return {"status": "verified_property_difference", "reason": "matched_vitest_assertion_difference",
            "poc_kind": "framework", "matched": len(failures)}


def run_js_tests(tree: Path, project: str, runner: str, files: list[str]) -> dict[str, Any]:
    rel = [str(PurePosixPath(f).relative_to(project)) if project != "." else f for f in files]
    quoted = shlex.join(rel)
    commands = {
        "jest": f"./node_modules/.bin/jest --ci --runInBand --colors=false {quoted}",
        "vitest": f"./node_modules/.bin/vitest run --reporter=json {quoted}",
        "mocha": f"./node_modules/.bin/mocha {quoted}",
        "esmocha": f"./node_modules/.bin/esmocha {quoted}",  # mocha with ESM loading; mocha's output format
        "ava": f"./node_modules/.bin/ava {quoted}",
        "tap": f"./node_modules/.bin/tap {quoted}",
        "tape": " && ".join(f"node {shlex.quote(f)}" for f in rel) or "true",
        "node-test": f"node --test {quoted}",
    }
    script = f"cp -r /src /tmp/w && cd /tmp/w/{shlex.quote(project)} && CI=1 NO_COLOR=1 {commands[runner]}"
    name = f"gv8-js-{secrets.token_hex(6)}"
    started = time.monotonic()
    timed_out = False
    try:
        done = subprocess.run(node_container_args(name, tree) + ["timeout", "-k", "10", "900", "bash", "-c", script],
                              capture_output=True, timeout=1200, stdin=subprocess.DEVNULL)
        code, out = done.returncode, done.stdout + b"\n" + done.stderr
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], capture_output=True)
        timed_out, code, out = True, None, (exc.stdout or b"") + (exc.stderr or b"")
    text = out.decode(errors="replace")
    tail = text[-POLICY["max_output_kib"] * 1024:]
    return {"exit_code": code, "timed_out": timed_out or code == 124, "seconds": round(time.monotonic() - started, 1),
            "output_sha256": hashlib.sha256(out).hexdigest(), "analysis": verify.analyze_output(tail),
            "output_tail": tail, "tests": rel, "runner": runner}


def verify_js_family(family: dict[str, Any], out: dict[str, Any], gitdir: Path, files: list[tuple[str, str]],
                     work: Path) -> dict[str, Any]:
    fix, parent = family["fixed_revision"], family["vulnerable_revision"]
    tests = [p for s, p in files if s != "D" and JS_TEST_FILE.search(p) and "node_modules/" not in p]
    out["regression_tests"] = tests
    if not tests:
        out["verification"] = {"status": "no_regression_test", "reason": "fix_changes_no_js_test_file"}
        return out
    shutil.rmtree(work, ignore_errors=True)
    vul, fixed = work / "vulnerable", work / "fixed"
    archive(gitdir, parent, vul)
    archive(gitdir, fix, fixed)
    overlay = [p for s, p in files if JS_TEST_FILE.search(p) or "/fixtures/" in f"/{p}" or "/test/" in f"/{p}"]
    for path in overlay:
        src, dst = fixed / path, vul / path
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        elif dst.exists():
            dst.unlink()
    out["overlay"] = sorted(overlay)
    projects = {js_project(fixed, t) for t in tests}
    if None in projects or len(projects) != 1:
        out["verification"] = {"status": "incomplete", "reason": "test_project_not_unique"}
        return out
    project = projects.pop()
    runner = js_runner(fixed, project)
    out.update(project=project, runner=runner)
    if runner is None:
        out["verification"] = {"status": "incomplete", "reason": "unsupported_test_runner"}
        return out
    install_dir = "." if (fixed / "package.json").is_file() and "workspaces" in (fixed / "package.json").read_text() else project
    out["install"] = {"vulnerable": install_js(vul, install_dir), "fixed": install_js(fixed, install_dir)}
    if not all(v["ok"] for v in out["install"].values()):
        out["verification"] = {"status": "incomplete", "reason": "dependency_install_failed"}
        return out
    for tree in (vul, fixed):
        subprocess.run(["chmod", "-R", "a+rX", str(tree)], capture_output=True)
    probe(fixed)
    out["vulnerable_run"] = run_js_tests(vul, project, runner, tests)
    out["fixed_run"] = run_js_tests(fixed, project, runner, tests)
    verdict = verify.classify(out["vulnerable_run"], out["fixed_run"], "framework")
    if verdict["status"] == "verified_property_difference" and API_ERROR.search(out["vulnerable_run"]["output_tail"]):
        verdict = {"status": "incomplete", "reason": "vulnerable_failure_is_api_error", "poc_kind": "framework"}
    if runner == "vitest":
        verdict = vitest_evidence(out["vulnerable_run"], out["fixed_run"])
    out["verification"] = verdict
    return out


# ---------------------------------------------------------------------------------------------
# Python (PyPI): changed test files, wheel-only dependencies, pytest in a network-less container
# ---------------------------------------------------------------------------------------------
PY_IMAGE = "python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30"
WHEELS = common.RUNS / "wheels"
PY_TEST_FILE = re.compile(r"(^|/)(tests?|testing)/.*\.py$|(^|/)test_[^/]*\.py$|_test\.py$")
PY_API_ERROR = re.compile(r"ImportError: cannot import name|AttributeError: (?:module|type object) .* has no attribute|"
                          r"NameError: name .* is not defined|TypeError: .*unexpected keyword argument")
_REQ = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*([<>=!~][^;#]*)?")
_TOX_FACTOR = re.compile(r"^!?[\w.-]+(\s*,\s*!?[\w.-]+)*\s*:(?!//)")
_BARE_VERSION = re.compile(r"\d+(\.\d+)*")


def py_project(tree: Path, test_path: str) -> str:
    path = PurePosixPath(test_path).parent
    for candidate in [path, *path.parents]:
        if any((tree / candidate / n).is_file() for n in ("pyproject.toml", "setup.py", "setup.cfg")):
            return str(candidate)
    return "."


def py_requirements(root: Path) -> list[str]:
    """Declared runtime and test dependencies (names and specifiers only)."""
    import configparser
    import tomllib
    reqs: list[str] = []
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            doc = tomllib.loads(pyproject.read_text(errors="replace"))
            project = doc.get("project") or {}
            reqs += project.get("dependencies") or []
            for key, values in (project.get("optional-dependencies") or {}).items():
                if re.search(r"test|dev", key):
                    reqs += values
            tool = doc.get("tool") or {}
            poetry = tool.get("poetry") or {}
            for section in ("dependencies", "dev-dependencies"):
                reqs += [k for k in (poetry.get(section) or {}) if k.lower() != "python"]
            # Poetry >= 1.2 groups, PEP 735 dependency groups, PDM, uv and Hatch test/dev environments
            for name, group in (poetry.get("group") or {}).items():
                if re.search(r"test|dev", name):
                    reqs += [k for k in ((group or {}).get("dependencies") or {}) if k.lower() != "python"]
            for name, values in (doc.get("dependency-groups") or {}).items():
                if re.search(r"test|dev", name):
                    reqs += [v for v in values if isinstance(v, str)]
            for values in ((tool.get("pdm") or {}).get("dev-dependencies") or {}).values():
                reqs += [v for v in values if isinstance(v, str)]
            reqs += [v for v in ((tool.get("uv") or {}).get("dev-dependencies") or []) if isinstance(v, str)]
            for name, env in (((tool.get("hatch") or {}).get("envs")) or {}).items():
                if name in ("default", "test", "tests", "dev"):
                    reqs += [v for v in ((env or {}).get("dependencies") or []) + ((env or {}).get("extra-dependencies") or [])
                             if isinstance(v, str)]
        except (ValueError, TypeError, AttributeError):
            pass
    setup_cfg = root / "setup.cfg"
    if setup_cfg.is_file():
        cfg = configparser.ConfigParser()
        try:
            cfg.read_string(setup_cfg.read_text(errors="replace"))
            reqs += [l for l in cfg.get("options", "install_requires", fallback="").splitlines() if l.strip()]
            for key in ("test", "tests", "testing", "dev"):
                reqs += [l for l in cfg.get("options.extras_require", key, fallback="").splitlines() if l.strip()]
        except configparser.Error:
            pass
    setup_py = root / "setup.py"
    if setup_py.is_file():  # parsed, never executed
        reqs += _setup_py_requirements(setup_py.read_text(errors="replace"))
    files = (sorted(root.glob("requirements*.txt")) + sorted(root.glob("requirements/*.txt"))
             + sorted(root.glob("*-requirements.txt")) + sorted(root.glob("test*/requirements*.txt")))
    for name in files:
        reqs += [l for l in name.read_text(errors="replace").splitlines() if l.strip() and not l.strip().startswith(("-", "#"))]
    tox = root / "tox.ini"
    if tox.is_file():  # [testenv] deps, without substitutions, nested requirement files or factor conditions
        cfg = configparser.ConfigParser(interpolation=None)
        try:
            cfg.read_string(tox.read_text(errors="replace"))
            reqs += [l.strip() for l in cfg.get("testenv", "deps", fallback="").splitlines()
                     if l.strip() and not l.strip().startswith(("-", "#")) and "{" not in l
                     and not _TOX_FACTOR.match(l.strip())]  # `py38,django110: Django<1.11` is one environment's
        except configparser.Error:
            pass
    pipfile = root / "Pipfile"
    if pipfile.is_file():
        try:
            doc = tomllib.loads(pipfile.read_text(errors="replace"))
            reqs += list((doc.get("packages") or {})) + list((doc.get("dev-packages") or {}))
        except (ValueError, TypeError):
            pass
    out = []
    for r in reqs:
        m = _REQ.match(r.split(";")[0])
        if m and not _BARE_VERSION.fullmatch(r.strip()):  # e.g. requirements/python-version.txt holding `3.8`
            out.append(m.group(1) + (m.group(3) or "").strip().replace(" ", ""))
    return sorted(set(out)) + ["pytest"]


def _setup_py_requirements(text: str) -> list[str]:
    """`install_requires` / `tests_require` and the test extras of a setup.py, as string literals (a keyword argument
    or a module-level assignment). Parsed with `ast`, so implicit string concatenation and environment markers stay
    whole; a setup.py that does not parse (Python 2) falls back to whole quoted strings inside the lists."""
    import ast

    keys, extras = ("install_requires", "tests_require"), ("test", "tests", "testing", "dev")

    def strings(node: ast.AST) -> list[str]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):  # `[...] + EXTRA`: the literal parts
            return strings(node.left) + strings(node.right)
        out = []
        for element in (node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node]):
            try:  # element by element, so one computed entry does not lose the literal ones
                value = ast.literal_eval(element)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                continue
            out += [value] if isinstance(value, str) else []
        return out

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        out = []
        for block in re.findall(r"(?:install_requires|tests_require)\s*=\s*\[([^\]]*)\]", text):
            out += [a or b for a, b in re.findall(r"\"([^\"]+)\"|'([^']+)'", block)]
        return out
    out = []
    for node in ast.walk(tree):
        pairs = ([(k.arg, k.value) for k in node.keywords] if isinstance(node, ast.Call) else
                 [(t.id, node.value) for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign)
                 else [])
        for name, value in pairs:
            if name in keys:
                out += strings(value)
            elif name == "extras_require" and isinstance(value, ast.Dict):
                for key, values in zip(value.keys, value.values):
                    if isinstance(key, ast.Constant) and key.value in extras:
                        out += strings(values)
    return out


def download_wheels(requirements: list[str], dest: Path, python_version: str = "3.12") -> dict[str, Any]:
    """`pip download` of binary wheels only: no source distribution is built, so no package code runs."""
    started = time.monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    command = ["python3", "-m", "pip", "download", "-q", "--dest", str(dest), "--only-binary=:all:",
               "--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_28_x86_64", "--python-version", python_version,
               "--implementation", "cp", *requirements]
    done = subprocess.run(command, capture_output=True, timeout=1800)
    if done.returncode != 0:  # retry without version pins that have no wheels
        loose = [re.split(r"[<>=!~]", r)[0] for r in requirements]
        done = subprocess.run(command[:-len(requirements)] + loose, capture_output=True, timeout=1800)
    return {"ok": done.returncode == 0, "seconds": round(time.monotonic() - started, 1),
            "error": done.stderr.decode(errors="replace")[-400:] if done.returncode else None}


def python_container_args(name: str, tree: Path, wheels: Path) -> list[str]:
    out = node_container_args(name, tree)
    out[-1] = PY_IMAGE
    return out[:-1] + ["--mount", f"type=bind,source={wheels},target=/wheels,readonly", PY_IMAGE]


def run_py_tests(tree: Path, wheels: Path, project: str, requirements: list[str], files: list[str]) -> dict[str, Any]:
    rel = [str(PurePosixPath(f).relative_to(project)) if project != "." else f for f in files]
    quoted = shlex.join(rel)
    reqs = " ".join("'" + r.replace("'", "") + "'" for r in requirements)
    script = (f"pip install -q --no-index --find-links /wheels {reqs} >/tmp/pip.log 2>&1 || "
              f"pip install -q --no-index --find-links /wheels pytest >>/tmp/pip.log 2>&1; "
              f"cp -r /src /tmp/w && cd /tmp/w/{project} && PYTHONPATH=.:src python -m pytest -q -p no:cacheprovider "
              f"-o addopts='' {quoted}")
    name = f"gv8-py-{secrets.token_hex(6)}"
    started = time.monotonic()
    timed_out = False
    try:
        done = subprocess.run(python_container_args(name, tree, wheels) + ["timeout", "-k", "10", "900", "bash", "-c", script],
                              capture_output=True, timeout=1200, stdin=subprocess.DEVNULL)
        code, out = done.returncode, done.stdout + b"\n" + done.stderr
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], capture_output=True)
        timed_out, code, out = True, None, (exc.stdout or b"") + (exc.stderr or b"")
    text = out.decode(errors="replace")
    tail = text[-POLICY["max_output_kib"] * 1024:]
    return {"exit_code": code, "timed_out": timed_out or code == 124, "seconds": round(time.monotonic() - started, 1),
            "output_sha256": hashlib.sha256(out).hexdigest(), "analysis": verify.analyze_output(tail),
            "output_tail": tail, "tests": rel, "runner": "pytest"}


def verify_py_family(family: dict[str, Any], out: dict[str, Any], gitdir: Path, files: list[tuple[str, str]],
                     work: Path) -> dict[str, Any]:
    fix, parent = family["fixed_revision"], family["vulnerable_revision"]
    tests = [p for s, p in files if s != "D" and PY_TEST_FILE.search(p)]
    out["regression_tests"] = tests
    if not tests:
        out["verification"] = {"status": "no_regression_test", "reason": "fix_changes_no_python_test_file"}
        return out
    shutil.rmtree(work, ignore_errors=True)
    vul, fixed = work / "vulnerable", work / "fixed"
    archive(gitdir, parent, vul)
    archive(gitdir, fix, fixed)
    for path in [p for s, p in files if PY_TEST_FILE.search(p) or "/fixtures/" in f"/{p}" or "/testdata/" in f"/{p}"]:
        src, dst = fixed / path, vul / path
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        elif dst.exists():
            dst.unlink()
    projects = {py_project(fixed, t) for t in tests}
    if len(projects) != 1:
        out["verification"] = {"status": "incomplete", "reason": "test_project_not_unique"}
        return out
    project = projects.pop()
    requirements = py_requirements(fixed / project)
    wheels = WHEELS / hashlib.sha256(json.dumps(requirements).encode()).hexdigest()[:16]
    out.update(project=project, runner="pytest", requirements=len(requirements))
    out["install"] = download_wheels(requirements, wheels)
    if not out["install"]["ok"]:
        out["verification"] = {"status": "incomplete", "reason": "wheel_download_failed"}
        return out
    for tree in (vul, fixed, wheels):
        subprocess.run(["chmod", "-R", "a+rX", str(tree)], capture_output=True)
    probe(fixed)
    out["vulnerable_run"] = run_py_tests(vul, wheels, project, requirements, tests)
    out["fixed_run"] = run_py_tests(fixed, wheels, project, requirements, tests)
    verdict = verify.classify(out["vulnerable_run"], out["fixed_run"], "framework")
    if verdict["status"] == "verified_property_difference" and PY_API_ERROR.search(out["vulnerable_run"]["output_tail"]):
        verdict = {"status": "incomplete", "reason": "vulnerable_failure_is_api_error", "poc_kind": "framework"}
    out["verification"] = verdict
    return out


# ---------------------------------------------------------------------------------------------
# Runner revision 5: three states (Base, Base+Tests, Gold+Tests) and machine-readable reports
# (sentinel.garden.v8.three_state). The two-state path above stays as it was for reproducing earlier records.
# Phases: (1) the host fetches commits and downloads packages without running any code; (2) an isolated
# build container (no network, no capabilities, read-only tree) builds stale JavaScript entry points into an
# artifact directory bound by SHA-256; (3) the test container (the same isolation) runs the tests.
# ---------------------------------------------------------------------------------------------
RUNNER_REVISION_V5 = "garden-v8-regress-runners-5"
REPORT_BEGIN, REPORT_END = "@@GV8-REPORT-BEGIN@@", "@@GV8-REPORT-END@@"
ARTIFACTS_BEGIN, ARTIFACTS_END = "@@GV8-ARTIFACTS-BEGIN@@", "@@GV8-ARTIFACTS-END@@"
GO_IMAGE_VERSION = "1.27.5"  # `go version` in GO_IMAGE; the image has gcc, so cgo can run
PY_IMAGES = {  # digest-pinned, the newest version that satisfies requires-python is chosen
    "3.9": "python:3.9-slim@sha256:2d97f6910b16bd338d3060f261f53f144965f755599aab1acda1e13cf1731b1b",
    "3.10": "python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d",
    "3.11": "python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34",
    "3.12": PY_IMAGE,
}
STRUCTURED_JS = ("jest", "vitest", "mocha", "esmocha")


def report_block(out: bytes, begin: str = REPORT_BEGIN, end: str = REPORT_END) -> str | None:
    """The runner's machine-readable report printed between markers (never parsed from an output tail)."""
    text = out.decode(errors="replace")
    start = text.rfind(begin)
    stop = text.find(end, start + 1)
    return None if start < 0 or stop < 0 else text[start + len(begin):stop].strip("\n")


def _contained(args: list[str], script: str, limit: int = 900) -> tuple[int | None, bytes, bool]:
    name = args[args.index("--name") + 1]
    try:
        done = subprocess.run(args + ["timeout", "-k", "10", str(limit), "bash", "-c", script], capture_output=True,
                              timeout=limit + 300, stdin=subprocess.DEVNULL)
        return done.returncode, done.stdout + b"\n" + done.stderr, done.returncode == 124
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return None, (exc.stdout or b"") + (exc.stderr or b""), True


def _state(parser, code: int | None, out: bytes, timed_out: bool, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    report = parser(report_block(out), exit_code=code, timed_out=timed_out)
    return {"report": report, "exit_code": code, "timed_out": timed_out,
            "output_sha256": hashlib.sha256(out).hexdigest(), **(extra or {})}


def py_requires_python(root: Path) -> str | None:
    """`requires-python` (pyproject), `python_requires` (setup.cfg, or a setup.py literal)."""
    import configparser
    import tomllib

    try:
        project = tomllib.loads((root / "pyproject.toml").read_text(errors="replace")).get("project") or {}
        if project.get("requires-python"):
            return str(project["requires-python"])
    except (OSError, ValueError, TypeError):
        pass
    cfg = configparser.ConfigParser(interpolation=None)
    try:
        cfg.read_string((root / "setup.cfg").read_text(errors="replace"))
        if cfg.get("options", "python_requires", fallback=None):
            return cfg.get("options", "python_requires")
    except (OSError, configparser.Error):
        pass
    try:
        m = re.search(r"python_requires\s*=\s*[\"']([^\"']+)[\"']", (root / "setup.py").read_text(errors="replace"))
        return m.group(1) if m else None
    except OSError:
        return None


def py_project_name(root: Path) -> str | None:
    import tomllib

    try:
        name = (tomllib.loads((root / "pyproject.toml").read_text(errors="replace")).get("project") or {}).get("name")
        if name:
            return str(name)
    except (OSError, ValueError, TypeError):
        pass
    try:
        m = re.search(r"\bname\s*=\s*[\"']([^\"']+)[\"']", (root / "setup.py").read_text(errors="replace"))
        return m.group(1) if m else None
    except OSError:
        return None


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def run_py_state(tree: Path, wheels: Path, project: str, requirements: list[str], files: list[str],
                 image: str) -> dict[str, Any]:
    from sentinel.garden.v8 import three_state

    rel = [str(PurePosixPath(f).relative_to(project)) if project != "." else f for f in files]
    reqs = " ".join("'" + r.replace("'", "") + "'" for r in requirements)
    target = shlex.join(rel)
    script = (f"pip install -q --no-index --find-links /wheels {reqs} >/tmp/pip.log 2>&1 || "
              f"pip install -q --no-index --find-links /wheels pytest >>/tmp/pip.log 2>&1; "
              f"cp -r /src /tmp/w && cd /tmp/w/{shlex.quote(project)} && PYTHONPATH=.:src python -m pytest -q "
              f"-p no:cacheprovider -o addopts='' --junitxml=/tmp/report.xml {target}; code=$?; "
              f"echo '{REPORT_BEGIN}'; cat /tmp/report.xml 2>/dev/null; echo '{REPORT_END}'; exit $code")
    args = python_container_args(f"gv8-py5-{secrets.token_hex(6)}", tree, wheels)
    args[-1] = image
    code, out, timed_out = _contained(args, script)
    return _state(three_state.parse_junit, code, out, timed_out, {"tests": rel})


def go_state(tree: Path, modroot: str, packages: dict[str, list[str]], toolchain: str | None,
             cgo: bool) -> dict[str, Any]:
    from sentinel.garden.v8 import three_state

    names = sorted({t for tests in packages.values() for t in tests})
    regex = "^(" + "|".join(re.escape(n) for n in names) + ")$"
    pkgs = shlex.join("./" + str(PurePosixPath(d).relative_to(modroot)) if d != modroot else "." for d in sorted(packages))
    check = 'test "$(go env CGO_ENABLED)" = 1 || { echo CGO_UNAVAILABLE >&2; exit 97; }; ' if cgo else ""
    script = (f"cp -r /src /tmp/w && cd /tmp/w/{shlex.quote(modroot)} && {check}"
              f"echo '{REPORT_BEGIN}'; go test -json -count=1 -run '{regex}' {pkgs}; code=$?; echo '{REPORT_END}'; "
              f"exit $code")
    args = container_args(f"gv8-go5-{secrets.token_hex(6)}", tree)
    args = [a.replace("GOTOOLCHAIN=local", f"GOTOOLCHAIN={toolchain or 'local'}") for a in args]
    args[-1:-1] = ["--env", f"CGO_ENABLED={1 if cgo else 0}"]
    if (tree / modroot / "vendor" / "modules.txt").is_file():
        args = [a.replace("GOFLAGS=-mod=mod", "GOFLAGS=-mod=vendor") for a in args]
        args[-1:-1] = ["--env", "GOWORK=off"]
    code, out, timed_out = _contained(args, script, limit=600)
    return _state(three_state.parse_go_json, code, out, timed_out, {"tests": names, "cgo_unavailable": code == 97})


def js_state(tree: Path, project: str, runner: str, files: list[str]) -> dict[str, Any]:
    from sentinel.garden.v8 import three_state

    rel = [str(PurePosixPath(f).relative_to(project)) if project != "." else f for f in files]
    quoted = shlex.join(rel)
    commands = {
        "jest": f"./node_modules/.bin/jest --ci --runInBand --colors=false --json --outputFile=/tmp/report.json {quoted}",
        "vitest": f"./node_modules/.bin/vitest run --reporter=json --outputFile=/tmp/report.json {quoted}",
        "mocha": f"./node_modules/.bin/mocha --reporter json {quoted} > /tmp/report.json",
        "esmocha": f"./node_modules/.bin/esmocha --reporter json {quoted} > /tmp/report.json",
    }
    script = (f"cp -r /src /tmp/w && cd /tmp/w/{shlex.quote(project)} && CI=1 NO_COLOR=1 {commands[runner]}; code=$?; "
              f"echo '{REPORT_BEGIN}'; cat /tmp/report.json 2>/dev/null; echo '{REPORT_END}'; exit $code")
    code, out, timed_out = _contained(node_container_args(f"gv8-js5-{secrets.token_hex(6)}", tree), script)
    return _state(three_state.PARSERS[runner], code, out, timed_out, {"tests": rel, "runner": runner})


def install_js_v5(tree: Path, install_dir: str) -> dict[str, Any]:
    """Phase 1 on the host, no lifecycle script runs: npm (`ci`/`install`), pnpm (`--frozen-lockfile`) or yarn
    (`--frozen-lockfile`; Berry `--immutable --mode=skip-build`), each with scripts disabled."""
    from sentinel.garden.v8 import three_state

    root = tree / install_dir
    try:
        pkg = json.loads((root / "package.json").read_text())
    except (OSError, ValueError):
        pkg = None
    files = {p.name for p in root.iterdir()} if root.is_dir() else set()
    profile = three_state.js_package_manager(files, pkg)
    if profile["manager"] in ("npm", "npm-unlocked"):
        return {**install_js(tree, install_dir), "package_manager": profile}
    started = time.monotonic()
    env = {**os.environ, "NODE_EXTRA_CA_CERTS": "/root/.ccr/ca-bundle.crt", "COREPACK_ENABLE_DOWNLOAD_PROMPT": "0",
           "npm_config_ignore_scripts": "true", "YARN_ENABLE_SCRIPTS": "false"}
    if profile["manager"] == "pnpm":
        command = ["pnpm", "install", "--frozen-lockfile", "--ignore-scripts", "--reporter=silent"]
    elif (root / ".yarnrc.yml").is_file():
        command = ["yarn", "install", "--immutable", "--mode=skip-build"]
    else:
        command = ["yarn", "install", "--frozen-lockfile", "--ignore-scripts", "--non-interactive", "--silent"]
    done = subprocess.run(command, cwd=root, capture_output=True, timeout=1800, env=env)
    return {"ok": done.returncode == 0, "seconds": round(time.monotonic() - started, 1), "package_manager": profile,
            "error": done.stderr.decode(errors="replace")[-400:] if done.returncode else None}


def build_js_artifacts(tree: Path, project: str, entry: str, artifacts: Path) -> dict[str, Any]:
    """Phase 2: `npm run build` inside the isolated container (repository code runs only there, offline, without
    capabilities, on a copy of the read-only tree); the build output directory is streamed out as a tar archive,
    written to an artifact directory and bound by a SHA-256 manifest before it is laid into the tree."""
    out_dir = entry.split("/", 1)[0]
    script = (f"cp -r /src /tmp/w && cd /tmp/w/{shlex.quote(project)} && npm run --silent build >/tmp/build.log 2>&1; "
              f"code=$?; test -d {shlex.quote(out_dir)} || exit 98; echo '{ARTIFACTS_BEGIN}'; "
              f"tar -C . -cf - {shlex.quote(out_dir)} | base64 -w0; echo; echo '{ARTIFACTS_END}'; exit $code")
    code, out, timed_out = _contained(node_container_args(f"gv8-build5-{secrets.token_hex(6)}", tree), script)
    block = report_block(out, ARTIFACTS_BEGIN, ARTIFACTS_END)
    if code != 0 or timed_out or not block:
        return {"ok": False, "exit_code": code, "timed_out": timed_out}
    import base64
    import io

    raw = base64.b64decode(block)
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir(parents=True)
    manifest = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive_:
        for member in archive_.getmembers():
            if not member.isfile() or member.name.startswith(("/", "..")) or "/../" in member.name:
                continue
            data = archive_.extractfile(member).read()
            target = artifacts / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            manifest[member.name] = hashlib.sha256(data).hexdigest()
    (artifacts / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    destination = tree / project / out_dir
    shutil.rmtree(destination, ignore_errors=True)
    shutil.copytree(artifacts / out_dir, destination)
    return {"ok": True, "entry": entry, "files": len(manifest),
            "manifest_sha256": hashlib.sha256((artifacts / "MANIFEST.json").read_bytes()).hexdigest()}


def _overlay(fixed: Path, target: Path, paths: list[str]) -> None:
    for path in paths:
        src, dst = fixed / path, target / path
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            dst.chmod(0o644)
        elif dst.exists():
            dst.unlink()


def verify_family_v5(family: dict[str, Any], log=print) -> dict[str, Any]:
    with repository_lock(family["repository_key"]):
        return _verify_family_v5(family, log)


def _verify_family_v5(family: dict[str, Any], log) -> dict[str, Any]:
    from sentinel.garden.v8 import three_state

    fix, parent = family["fixed_revision"], family["vulnerable_revision"]
    work = ROOT / "trees-v5" / fix
    out: dict[str, Any] = {"family_id": family["family_id"], "repository_key": family["repository_key"],
                           "fixed_revision": fix, "vulnerable_revision": parent, "policy": POLICY["version"],
                           "runner_revision": RUNNER_REVISION_V5, "contract": three_state.VERSION,
                           "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    states: dict[str, dict[str, Any]] = {}
    try:
        gitdir = fetch(family["repository_key"], fix, parent)
        files = changed(gitdir, parent, fix)
        out["changed_files"] = len(files)
        shutil.rmtree(work, ignore_errors=True)
        base, base_tests, gold = work / "base", work / "base_tests", work / "gold"
        for tree, rev in ((base, parent), (base_tests, parent), (gold, fix)):
            archive(gitdir, rev, tree)
        fresh, targets = True, None
        if family["ecosystem"] == "npm":
            tests = [p for s, p in files if s != "D" and JS_TEST_FILE.search(p) and "node_modules/" not in p]
            if not tests:
                out["verification"] = {"status": "no_regression_test", "reason": "fix_changes_no_js_test_file"}
                return out
            _overlay(gold, base_tests, [p for s, p in files if JS_TEST_FILE.search(p) or "/fixtures/" in f"/{p}"
                                        or "/test/" in f"/{p}"])
            projects = {js_project(gold, t) for t in tests}
            if None in projects or len(projects) != 1:
                out["verification"] = {"status": "incomplete", "reason": "test_project_not_unique"}
                return out
            project = projects.pop()
            runner = js_runner(gold, project)
            out.update(project=project, runner=runner, image=NODE_IMAGE)
            if runner not in STRUCTURED_JS:
                out["verification"] = {"status": "incomplete", "reason": f"unstructured_report:{runner}",
                                       "contract": three_state.VERSION}
                return out
            install_dir = ("." if (gold / "package.json").is_file() and (
                "workspaces" in (gold / "package.json").read_text() or (gold / "pnpm-workspace.yaml").is_file())
                else project)
            out["install"] = {name: install_js_v5(tree, install_dir) for name, tree in
                              (("base", base), ("base_tests", base_tests), ("gold", gold))}
            if not all(v["ok"] for v in out["install"].values()):
                out["verification"] = {"status": "incomplete", "reason": "dependency_install_failed"}
                return out
            pkg = json.loads((gold / project / "package.json").read_text())
            entry = three_state.stale_dist(pkg, {str(p.relative_to(gold / project)) for p in (gold / project).rglob("*")
                                                 if p.is_file() and "node_modules" not in p.parts})
            if entry:
                if not (pkg.get("scripts") or {}).get("build"):
                    fresh = False
                else:
                    out["build"] = {name: build_js_artifacts(tree, project, entry, ROOT / "artifacts-v5" / fix / name)
                                    for name, tree in (("base", base), ("base_tests", base_tests), ("gold", gold))}
                    fresh = all(b["ok"] for b in out["build"].values())
            for tree in (base, base_tests, gold):
                subprocess.run(["chmod", "-R", "a+rX", str(tree)], capture_output=True)
            probe(gold)
            existing = [t for t in tests if (base / t).is_file()]
            states = {"base": js_state(base, project, runner, existing) if existing else None,
                      "base_tests": js_state(base_tests, project, runner, tests),
                      "gold_tests": js_state(gold, project, runner, tests)}
        elif family["ecosystem"] == "PyPI":
            tests = [p for s, p in files if s != "D" and PY_TEST_FILE.search(p)]
            if not tests:
                out["verification"] = {"status": "no_regression_test", "reason": "fix_changes_no_python_test_file"}
                return out
            _overlay(gold, base_tests, [p for s, p in files if PY_TEST_FILE.search(p) or "/fixtures/" in f"/{p}"
                                        or "/testdata/" in f"/{p}"])
            projects = {py_project(gold, t) for t in tests}
            if len(projects) != 1:
                out["verification"] = {"status": "incomplete", "reason": "test_project_not_unique"}
                return out
            project = projects.pop()
            version = three_state.python_version(py_requires_python(gold / project))
            if version is None:
                out["verification"] = {"status": "incomplete", "reason": "python_version_outside_matrix",
                                       "contract": three_state.VERSION}
                return out
            requirements = py_requirements(gold / project)
            own = py_project_name(gold / project)
            # (iv) the project itself must come from the tree, never from an installed (possibly stale) copy
            fresh = not (own and any(_canonical(re.split(r"[<>=!~\[ ]", r)[0]) == _canonical(own) for r in requirements))
            wheels = WHEELS / hashlib.sha256(json.dumps([version, requirements]).encode()).hexdigest()[:16]
            out.update(project=project, runner="pytest", python=version, image=PY_IMAGES[version],
                       requirements=len(requirements))
            out["install"] = {**download_wheels(requirements, wheels, version), "python": version}
            if not out["install"]["ok"]:
                out["verification"] = {"status": "incomplete", "reason": "wheel_download_failed"}
                return out
            for tree in (base, base_tests, gold, wheels):
                subprocess.run(["chmod", "-R", "a+rX", str(tree)], capture_output=True)
            probe(gold)
            existing = [t for t in tests if (base / t).is_file()]
            image = PY_IMAGES[version]
            states = {"base": run_py_state(base, wheels, project, requirements, existing, image) if existing else None,
                      "base_tests": run_py_state(base_tests, wheels, project, requirements, tests, image),
                      "gold_tests": run_py_state(gold, wheels, project, requirements, tests, image)}
        else:
            packages = changed_go_tests(gitdir, parent, fix, files)
            if not packages:
                out["verification"] = {"status": "no_regression_test", "reason": "fix_changes_no_go_test_function"}
                return out
            _overlay(gold, base_tests, [p for s, p in files if p.endswith("_test.go") or "/testdata/" in f"/{p}"])
            for tree in (base, base_tests):
                for d in [p for p in tree.rglob("*") if p.is_dir()]:
                    d.chmod(0o755)
            roots = {module_root(gold, d) for d in packages}
            if None in roots or len(roots) != 1:
                out["verification"] = {"status": "incomplete", "reason": "module_root_not_unique"}
                return out
            modroot = roots.pop()
            go_mod = (gold / modroot / "go.mod").read_text(errors="replace")
            toolchain = three_state.go_toolchain(go_mod, GO_IMAGE_VERSION)
            sources = {str(p.relative_to(gold)): p.read_text(errors="replace") for d in packages
                       for p in (gold / d).glob("*.go") if p.is_file()}
            cgo = bool(three_state.go_requires_cgo(sources))
            out.update(module_root=modroot, image=GO_IMAGE, toolchain=toolchain, cgo=cgo)
            out["prefetch"] = {name: prefetch_go(tree, modroot) for name, tree in (("base", base), ("gold", gold))}
            if not all(v["ok"] for v in out["prefetch"].values()):
                out["verification"] = {"status": "incomplete", "reason": "dependency_prefetch_failed"}
                return out
            if toolchain and not any(GOMODCACHE.glob(f"golang.org/toolchain@v0.0.1-{toolchain}.linux-amd64*")):
                out["verification"] = {"status": "incomplete", "reason": f"toolchain_unavailable:{toolchain}",
                                       "contract": three_state.VERSION}
                return out
            subprocess.run(["chmod", "-R", "a+rX", str(GOMODCACHE)], capture_output=True)
            states = {"base": go_state(base, modroot, packages, toolchain, cgo),
                      "base_tests": go_state(base_tests, modroot, packages, toolchain, cgo),
                      "gold_tests": go_state(gold, modroot, packages, toolchain, cgo)}
            if any(s["cgo_unavailable"] for s in states.values()):
                out["verification"] = {"status": "incomplete", "reason": "cgo_required", "contract": three_state.VERSION}
                return out
            targets = {f".{name}" for tests in packages.values() for name in tests}
        out["admission_inputs"] = {"fresh_artifacts": fresh,
                                   "target_names": sorted(targets) if targets is not None else None}
        if states["base"] is None:
            out["verification"] = {"status": "incomplete", "reason": "missing_state", "contract": three_state.VERSION}
            return out
        reports = {k: v["report"] for k, v in states.items()}
        out["verification"] = three_state.admit(reports["base"], reports["base_tests"], reports["gold_tests"],
                                                fresh_artifacts=fresh, target_names=targets)
    except verify.IsolationUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - recorded as incomplete, never promoted
        out["verification"] = {"status": "incomplete", "reason": f"processing_error:{type(exc).__name__}:{exc}"[:300]}
    finally:
        out["states"] = {k: (None if v is None else {**{x: v[x] for x in ("exit_code", "timed_out", "output_sha256")},
                                                    "report": v["report"].as_dict()})
                         for k, v in states.items()}
        out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        shutil.rmtree(work, ignore_errors=True)
    return out


# ---------------------------------------------------------------------------------------------
# One family
# ---------------------------------------------------------------------------------------------
def outcome_path(family: dict[str, Any]) -> Path:
    return ROOT / family["ecosystem"].lower() / f"{family['fixed_revision']}.json"


def verify_family(family: dict[str, Any], log=print) -> dict[str, Any]:
    with repository_lock(family["repository_key"]):
        return _verify_family(family, log)


def _verify_family(family: dict[str, Any], log) -> dict[str, Any]:
    fix, parent = family["fixed_revision"], family["vulnerable_revision"]
    work = ROOT / "trees" / fix
    out: dict[str, Any] = {"family_id": family["family_id"], "repository_key": family["repository_key"],
                           "fixed_revision": fix, "vulnerable_revision": parent, "policy": POLICY["version"],
                           "runner_revision": RUNNER_REVISION,
                           "image": GO_IMAGE, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        gitdir = fetch(family["repository_key"], fix, parent)
        files = changed(gitdir, parent, fix)
        out["changed_files"] = len(files)
        if family["ecosystem"] == "npm":
            out["image"] = NODE_IMAGE
            return verify_js_family(family, out, gitdir, files, work)
        if family["ecosystem"] == "PyPI":
            out["image"] = PY_IMAGE
            return verify_py_family(family, out, gitdir, files, work)
        tests = changed_go_tests(gitdir, parent, fix, files)
        out["regression_tests"] = tests
        if not tests:
            out["verification"] = {"status": "no_regression_test", "reason": "fix_changes_no_go_test_function"}
            return out
        shutil.rmtree(work, ignore_errors=True)
        vul, fixed = work / "vulnerable", work / "fixed"
        archive(gitdir, parent, vul)
        archive(gitdir, fix, fixed)
        overlay = [p for s, p in files if p.endswith("_test.go") or "/testdata/" in f"/{p}"]
        for path in overlay:
            src, dst = fixed / path, vul / path
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                dst.chmod(0o644)
            elif dst.exists():
                dst.unlink()
        for d in [p for p in vul.rglob("*") if p.is_dir()]:
            d.chmod(0o755)
        out["overlay"] = sorted(overlay)
        roots = {module_root(fixed, d) for d in tests}
        if None in roots or len(roots) != 1:
            out["verification"] = {"status": "incomplete", "reason": "module_root_not_unique"}
            return out
        modroot = roots.pop()
        out["module_root"] = modroot
        out["prefetch"] = {"vulnerable": prefetch_go(vul, modroot), "fixed": prefetch_go(fixed, modroot)}
        if not all(v["ok"] for v in out["prefetch"].values()):
            out["verification"] = {"status": "incomplete", "reason": "dependency_prefetch_failed"}
            return out
        subprocess.run(["chmod", "-R", "a+rX", str(GOMODCACHE)], capture_output=True)
        out["vulnerable_run"] = run_go_tests(vul, modroot, tests)
        out["fixed_run"] = run_go_tests(fixed, modroot, tests)
        out["verification"] = verify.classify(out["vulnerable_run"], out["fixed_run"], "framework")
    except verify.IsolationUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - recorded as incomplete, never promoted
        out["verification"] = {"status": "incomplete", "reason": f"processing_error:{type(exc).__name__}:{exc}"[:300]}
    finally:
        out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        shutil.rmtree(work, ignore_errors=True)  # full checkouts are only needed for execution
    return out


def public(outcome: dict[str, Any]) -> dict[str, Any]:
    keep = {k: v for k, v in outcome.items() if k not in ("vulnerable_run", "fixed_run")}
    for side in ("vulnerable_run", "fixed_run"):
        run = outcome.get(side)
        if run:
            keep[side] = {k: run[k] for k in ("exit_code", "timed_out", "seconds", "output_sha256", "tests")} | {
                "failed_test_count": len(run["analysis"]["failed_tests"]),
                "environment_markers": run["analysis"]["environment_markers"]}
    return keep


CACHE_LIMIT_GB = 12.0


def _size_gb(path: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total / 1e9


def run(ecosystem: str = "Go", workers: int = 1, limit: int | None = None, log=print) -> dict[str, Any]:
    todo = [f for f in families((ecosystem,)) if not f["excluded"] and not outcome_path(f).is_file()]

    def size(f: dict[str, Any]) -> int:
        record = common.RUNS / "trees" / f["fixed_revision"] / "acquired.json"
        try:
            return json.loads(record.read_text())["fixed"]["files"]
        except (OSError, ValueError, KeyError):
            return 10**6
    todo.sort(key=lambda f: (size(f), f["family_id"]))
    if limit is not None:
        todo = todo[:limit]
    log(f"[v8-regress] {ecosystem}: {len(todo)} fix commits to process")
    pending = Counter(f["repository_key"] for f in todo)
    lock = threading.Lock()

    def one(family: dict[str, Any]) -> None:
        started = time.time()
        outcome = verify_family(family, log)
        common.write_json(ROOT / "private" / f"{family['fixed_revision']}.json", outcome)
        common.write_json(outcome_path(family), public(outcome))
        with lock:  # disk hygiene: a repository's git cache is dropped once its last pending family is done
            pending[family["repository_key"]] -= 1
            if pending[family["repository_key"]] == 0:
                drop_repository_cache(family["repository_key"])
            for cache in (GOMODCACHE, NPM_CACHE, WHEELS):
                if cache.is_dir() and _size_gb(cache) > CACHE_LIMIT_GB:
                    subprocess.run(["chmod", "-R", "u+w", str(cache)], capture_output=True)
                    shutil.rmtree(cache, ignore_errors=True)
                    log(f"[v8-regress] cache {cache.name} exceeded {CACHE_LIMIT_GB} GB and was cleared")
        v = outcome.get("verification", {})
        log(f"[v8-regress] {family['repository_key']}@{family['fixed_revision'][:10]} {v.get('status')} "
            f"({v.get('reason')}) {time.time() - started:.0f}s")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return summary(ecosystem)


def summary(ecosystem: str = "Go") -> dict[str, Any]:
    fams = families((ecosystem,))
    outcomes = [json.loads(p.read_text()) for p in (ROOT / ecosystem.lower()).glob("*.json")]
    return {"ecosystem": ecosystem, "fix_commits": len(fams),
            "excluded": dict(Counter(f["excluded"] for f in fams if f["excluded"])),
            "processed": len(outcomes),
            "verification": dict(Counter(f"{o['verification']['status']}:{o['verification']['reason'].split(':')[0]}"
                                         for o in outcomes))}


def reclassify(log=print) -> int:
    """Re-derive every classification from the recorded output (no re-execution)."""
    changed = 0
    by_fix = {f["fixed_revision"]: f for f in families(("Go", "npm", "PyPI"))}
    for path in sorted((ROOT / "private").glob("*.json")):
        outcome = json.loads(path.read_text())
        if "vulnerable_run" not in outcome or "fixed_run" not in outcome:
            continue
        for side in ("vulnerable_run", "fixed_run"):
            outcome[side]["analysis"] = verify.analyze_output(outcome[side]["output_tail"])
        before = outcome["verification"]
        verdict = verify.classify(outcome["vulnerable_run"], outcome["fixed_run"], "framework")
        guard = PY_API_ERROR if outcome.get("runner") == "pytest" else API_ERROR
        if (outcome.get("runner") and verdict["status"] == "verified_property_difference"
                and guard.search(outcome["vulnerable_run"]["output_tail"])):
            verdict = {"status": "incomplete", "reason": "vulnerable_failure_is_api_error", "poc_kind": "framework"}
        outcome["verification"] = verdict
        changed += before.get("status") != verdict["status"]
        common.write_json(path, outcome)
        family = by_fix.get(outcome["fixed_revision"])
        if family is not None:
            common.write_json(outcome_path(family), public(outcome))
    log(f"[v8-regress] reclassified; {changed} status changes")
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v8.regress")
    parser.add_argument("command", choices=["run", "summary", "reclassify"])
    parser.add_argument("--ecosystem", default="Go")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.command == "reclassify":
        reclassify()
        result = {"Go": summary("Go"), "npm": summary("npm")}
    else:
        result = run(args.ecosystem, args.workers, args.limit) if args.command == "run" else summary(args.ecosystem)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
