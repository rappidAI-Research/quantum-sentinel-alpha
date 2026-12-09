"""Executable verification of PatchEval families in disposable, network-less containers.

Each case runs twice from the digest-pinned image: `vul-run.sh` (the PoC against the vulnerable
tree) and `fix-run.sh` (the image's original CVE fix applied, then the same PoC). Nothing from the
image runs on the host. Every container:

- has no network (`--network none`), no proxy variables, no host mounts and no Docker socket;
- drops every capability, sets `no-new-privileges`, keeps the runtime's default seccomp profile
  and runs under the daemon's user-namespace remapping (container root is an unprivileged host uid);
- is limited in CPU, memory, processes, open files, file size and wall time, and is removed.

A probe container must observe exactly that isolation before any case runs (fail closed).

Outcomes are classified conservatively. Only a test-level PoC failure on the vulnerable tree
together with a passing PoC after the original fix is a verified security-property difference;
build, import, network or patch problems are incomplete, never promoted.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import secrets
import subprocess
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

RUNTIME = "docker"
POLICY = {
    "version": "ess-verify-isolation-v1",
    "network": "none",
    # PatchEval run scripts copy PoC files with `cp -p` and patch files owned by the image's build
    # user; these four file-ownership capabilities (a subset of Docker's defaults) act only inside the
    # container's user namespace, which has no host mounts.
    "capabilities": "drop ALL, add CHOWN DAC_OVERRIDE FOWNER FSETID",
    "no_new_privileges": True,
    "seccomp": "runtime default profile",
    "user_namespace": "daemon --userns-remap (container root is an unprivileged host uid)",
    "host_mounts": "none",
    "docker_socket": "not mounted",
    "privileged": False,
    "proxy_variables": "set empty",
    "cpus": 2,
    "memory_mib": 6144,
    "pids_limit": 2048,
    "nofile": 8192,
    "file_size_mib": 2048,
    "tmpfs_tmp_mib": 2048,
    "timeout_seconds": 900,
    "max_output_kib": 512,
    "image_reference": "digest only, --pull never",
}
ADDED_CAPABILITIES = ("CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID")
EXPECTED_CAPEFF = "000000000000001b"  # bits 0 CHOWN, 1 DAC_OVERRIDE, 3 FOWNER, 4 FSETID
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "NO_PROXY", "ALL_PROXY",
                   "http_proxy", "https_proxy", "ftp_proxy", "no_proxy", "all_proxy")
PROBE = r"""set -u
echo "IFACES=$(awk -F: 'NR>2{gsub(/ /,"",$1); printf "%s,", $1}' /proc/net/dev)"
grep -E '^(CapEff|CapBnd|NoNewPrivs|Seccomp):' /proc/self/status | tr -d '\t' | sed 's/:/=/'
echo "UIDMAP=$(tr -s ' ' < /proc/self/uid_map | tr '\n' ';')"
echo "PROXY=$(env | grep -i -c -E '^(https?|ftp|all|no)_proxy=.+' || true)"
echo "SOCKET=$(ls /var/run/docker.sock /run/docker.sock 2>/dev/null | wc -l)"
echo "MOUNTS=$(awk '{print $2}' /proc/self/mounts | sort -u | tr '\n' ',')"
"""
_ALLOWED_MOUNTS = {"/", "/tmp", "/dev", "/proc", "/sys", "/etc/hostname", "/etc/hosts", "/etc/resolv.conf"}
_SYSTEM_PREFIXES = ("/dev/", "/proc/", "/sys/")
_RUNTIME_ERRORS = {125, 126, 127}

# ---------------------------------------------------------------------------------------------
# Output analysis (deterministic, conservative)
# ---------------------------------------------------------------------------------------------
ENVIRONMENT_MARKERS = {
    "go_build_failure": re.compile(r"\[build failed\]|\[setup failed\]|^# \S+\n.*\.go:\d+:\d+: ", re.M),
    "go_missing_module": re.compile(r"no required module provides package|cannot find package|go: downloading"),
    # only import failures that stop test collection or fail a test; warnings that mention a
    # missing optional module (e.g. coverage's C tracer) are not environment failures
    "python_import_failure": re.compile(r"ImportError while importing|ERROR collecting|errors? during collection|"
                                        r"^E\s+(?:ModuleNotFoundError|ImportError)\b|^(?:ModuleNotFoundError|ImportError): ",
                                        re.M),
    "syntax_error": re.compile(r"\bSyntaxError\b"),
    "js_missing_module": re.compile(r"Cannot find module|ERR_MODULE_NOT_FOUND|Test suite failed to run"),
    # external network only: name resolution or unreachable networks (loopback connection retries while a
    # test server starts are normal and not a marker)
    "network_required": re.compile(r"ENOTFOUND|EAI_AGAIN|no such host|Temporary failure in name resolution|"
                                   r"Could not resolve host|Name or service not known|[Nn]etwork is unreachable"),
    "patch_not_applied": re.compile(r"error: patch failed|patch does not apply|git apply --3way failed|"
                                    r"\.rej\b|corrupt patch"),
}
FAILED_TESTS = {
    "go": re.compile(r"^\s*--- FAIL: (\S+)", re.M),
    "pytest": re.compile(r"^FAILED (\S+)", re.M),
    "unittest": re.compile(r"^FAIL: (\S+ \([^)]+\))", re.M),
    "jest": re.compile(r"^\s*[✕×] (.+?)(?: \(\d+ ?m?s\))?$", re.M),
    "jest_header": re.compile(r"^\s*● (.+ › .+)$", re.M),
    "mocha": re.compile(r"^\s+\d+\) (.+)$", re.M),
    "tap": re.compile(r"^not ok \d+(?: -)? (.+)$", re.M),
    "ava": re.compile(r"^\s*✘ (?:\[fail\]: )?(.+)$", re.M),
    # script PoCs (no test framework) state the violated property on a FAIL: line
    "script": re.compile(r"^FAIL: (?!\S+ \()(.+)$", re.M),
}
SUMMARIES = {
    "jest": re.compile(r"^Tests:\s+(.*\d+ total)", re.M),
    "pytest": re.compile(r"^=+ (.*?(?:passed|failed|error).*?) in [\d.]+s", re.M),
    "pytest_quiet": re.compile(r"^(\d+ (?:passed|failed|errors?)\b[^\n=]*?) in [\d.]+s", re.M),
    "unittest": re.compile(r"^Ran (\d+) tests?", re.M),
    "go_ok": re.compile(r"^ok\s+\S+", re.M),
    "go_fail": re.compile(r"^FAIL\s+\S+", re.M),
    "mocha": re.compile(r"^\s+(\d+) passing", re.M),
    "node_test": re.compile(r"^# (?:pass|tests) \d+", re.M),
    "script_pass": re.compile(r"^PASS: .+$", re.M),
    "ava": re.compile(r"^\s*(\d+ (?:tests? )?(?:failed|passed))\s*$", re.M),
}
# AVA's mini reporter lists failures as "  26. title" after its counters; only trusted with a failed counter
_AVA_NUMBERED = re.compile(r"^\s{2,4}\d+\. (.+)$", re.M)
_AVA_FAILED = re.compile(r"^\s*\d+ (?:tests? )?failed\s*$", re.M)


_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")


def analyze_output(text: str) -> dict[str, Any]:
    text = _ANSI.sub("", text)
    failed = set()
    for kind, pattern in FAILED_TESTS.items():
        for match in pattern.findall(text):
            name = match.strip()
            if kind == "mocha" and ("passing" in name or "failing" in name):
                continue
            failed.add(name[:200])
    if _AVA_FAILED.search(text):
        failed |= {m.strip()[:200] for m in _AVA_NUMBERED.findall(text)}
    return {
        "environment_markers": sorted(k for k, p in ENVIRONMENT_MARKERS.items() if p.search(text)),
        "failed_tests": sorted(failed),
        "summaries": sorted({f"{k}: {m if isinstance(m, str) else m}"[:160] for k, p in SUMMARIES.items() for m in p.findall(text)}),
        "assertion_markers": bool(re.search(r"AssertionError|assert |expect\(|Expected|Received|_test\.go:\d+:|"
                                            r"Error Trace:|toBe|toEqual|not ok \d+", text)),
    }


FRAMEWORK_COMMAND = re.compile(r"\b(go test|pytest|py\.test|unittest|jest|mocha|npm (?:run )?test|node --test|tap|ava|vitest)\b")
SCRIPT_COMMAND = re.compile(r"\b(python[0-9.]*|node|go run|bash|sh)\b")
_CRASH = re.compile(r"Traceback \(most recent call last\)|^panic: |^goroutine \d+ |node:internal|^\s+at .+\(.+:\d+:\d+\)$|"
                    r"Segmentation fault|Killed|core dumped", re.M)
# markers that only matter when no test-level result exists (payloads often raise SyntaxError on purpose)
INFORMATIONAL_MARKERS = {"syntax_error"}


def poc_kind(run_command: str | None) -> str:
    if not run_command:
        return "unknown"
    if FRAMEWORK_COMMAND.search(run_command):
        return "framework"
    if SCRIPT_COMMAND.search(run_command):
        return "script"
    return "unknown"


def _tail(text: str, lines: int = 15) -> str:
    return "\n".join([line for line in text.splitlines() if line.strip()][-lines:])


def classify(vulnerable: dict[str, Any], fixed: dict[str, Any], kind: str = "framework") -> dict[str, Any]:
    """Verification status from the two runs; never promotes an incomplete case.

    Framework PoCs need a test-level failure on the vulnerable tree. Script PoCs (a PatchEval program
    whose exit status is the property check) need a controlled non-zero exit on the vulnerable tree
    (no crash, no environment marker) and exit 0 after the original fix.
    """
    v, f = vulnerable["analysis"], fixed["analysis"]
    def result(status: str, reason: str) -> dict[str, Any]:
        return {"status": status, "reason": reason, "poc_kind": kind}
    for run, side in ((vulnerable, "vulnerable"), (fixed, "fixed")):
        if run["timed_out"]:
            return result("incomplete", f"{side}_timeout")
        if run["exit_code"] in _RUNTIME_ERRORS and not run["analysis"]["summaries"]:
            return result("incomplete", f"{side}_runtime_error")
    if "patch_not_applied" in f["environment_markers"]:
        return result("incomplete", "reference_fix_not_applicable")
    if vulnerable["exit_code"] == 0:
        return result("unsupported_or_disputed", "poc_passes_on_vulnerable_tree")
    test_level = bool(v["failed_tests"]) and bool(v["summaries"] or v["assertion_markers"])
    blocking = [m for m in v["environment_markers"] if m not in INFORMATIONAL_MARKERS | {"patch_not_applied"}]
    if blocking:
        return result("incomplete", "vulnerable_run_environment_failure:" + ",".join(blocking))
    if not test_level:
        if kind != "script":
            return result("incomplete", "vulnerable_failure_not_test_level")
        text = vulnerable.get("output_tail", "")
        tail = _ANSI.sub("", _tail(text, 40))
        asserted = re.search(r"AssertionError|ERR_ASSERTION", tail)
        if vulnerable["exit_code"] is None or vulnerable["exit_code"] >= 124 or (_CRASH.search(tail) and not asserted):
            return result("incomplete", "script_poc_crashed_on_vulnerable_tree")
    fixed_blocking = [m for m in f["environment_markers"] if m not in INFORMATIONAL_MARKERS]
    if fixed["exit_code"] != 0:
        if fixed_blocking:
            return result("incomplete", "fixed_run_environment_failure:" + ",".join(fixed_blocking))
        return result("unsupported_or_disputed", "reference_fix_fails_poc")
    if set(v["failed_tests"]) & set(f["failed_tests"]):
        return result("unsupported_or_disputed", "same_tests_fail_after_fix")
    if test_level and not f["summaries"]:
        return result("incomplete", "fixed_run_without_test_summary")
    if fixed_blocking:
        return result("incomplete", "fixed_run_environment_marker:" + ",".join(fixed_blocking))
    return result("verified_property_difference",
                  "poc_fails_on_vulnerable_and_passes_after_original_fix" if test_level
                  else "script_poc_exits_nonzero_on_vulnerable_and_zero_after_original_fix")


# ---------------------------------------------------------------------------------------------
# Container execution
# ---------------------------------------------------------------------------------------------
class IsolationUnavailable(RuntimeError):
    pass


Run = Callable[..., subprocess.CompletedProcess]


def container_args(name: str, image: str, *, remove: bool = True) -> list[str]:
    p = POLICY
    return [
        RUNTIME, "run", *(["--rm"] if remove else []), "--name", name,
        "--network", "none", "--log-driver", "none",
        *[arg for var in PROXY_VARIABLES for arg in ("--env", f"{var}=")],
        "--cap-drop", "ALL", *[arg for cap in ADDED_CAPABILITIES for arg in ("--cap-add", cap)],
        "--security-opt", "no-new-privileges",
        "--pids-limit", str(p["pids_limit"]),
        "--memory", f"{p['memory_mib']}m", "--memory-swap", f"{p['memory_mib']}m",
        "--cpus", str(p["cpus"]),
        "--ulimit", f"nofile={p['nofile']}:{p['nofile']}",
        "--ulimit", f"fsize={p['file_size_mib'] * 1024 * 1024}",
        "--tmpfs", f"/tmp:rw,nosuid,nodev,exec,size={p['tmpfs_tmp_mib']}m",
        "--workdir", "/workspace", "--entrypoint", "", "--pull", "never",
        image,
    ]


def check_probe(text: str) -> list[str]:
    values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    problems = []
    interfaces = {i for i in values.get("IFACES", "").split(",") if i}
    if interfaces != {"lo"}:
        problems.append(f"network interfaces {sorted(interfaces)}")
    if values.get("CapEff") != EXPECTED_CAPEFF:
        problems.append(f"effective capabilities {values.get('CapEff')}")
    if values.get("NoNewPrivs") != "1":
        problems.append("no_new_privs not set")
    if values.get("Seccomp") != "2":
        problems.append("seccomp filter not active")
    first = values.get("UIDMAP", "").strip().split(";")[0].split()
    if len(first) != 3 or first[0] != "0" or first[1] == "0":
        problems.append(f"user namespace not remapped: {values.get('UIDMAP')!r}")
    if values.get("PROXY") != "0":
        problems.append("proxy variables present")
    if values.get("SOCKET") != "0":
        problems.append("docker socket visible")
    mounts = {m for m in values.get("MOUNTS", "").split(",") if m}
    extra = {m for m in mounts if m not in _ALLOWED_MOUNTS and not m.startswith(_SYSTEM_PREFIXES)}
    if extra:
        problems.append(f"unexpected mounts {sorted(extra)}")
    return problems


@dataclass
class Runner:
    run: Run = subprocess.run
    log: Callable[[str], None] = print
    probed: set[str] = field(default_factory=set)

    def cli(self, *args: str, timeout: int = 120, **kwargs: Any) -> subprocess.CompletedProcess:
        return self.run([RUNTIME, *args], capture_output=True, timeout=timeout, check=False, **kwargs)

    def pull(self, image: str) -> dict[str, Any]:
        if "@sha256:" not in image:
            raise ValueError("images are pulled by digest only")
        started = time.monotonic()
        done = self.cli("pull", "-q", image, timeout=1800)
        if done.returncode != 0:
            return {"ok": False, "error": done.stderr.decode(errors="replace")[-400:]}
        inspect = self.cli("image", "inspect", "--format", "{{json .RepoDigests}} {{.Size}}", image)
        digests, size = inspect.stdout.decode().strip().rsplit(" ", 1)
        if image.split("@", 1)[1] not in digests:
            raise IsolationUnavailable(f"pulled image does not carry digest {image}")
        return {"ok": True, "seconds": round(time.monotonic() - started, 1), "bytes": int(size)}

    def remove_image(self, image: str) -> None:
        """Best-effort disk cleanup: a slow or failed removal never aborts verification (the image is
        content-addressed and is removed again by the next run or by `docker image prune`)."""
        for timeout in (120, 600):
            try:
                self.cli("image", "rm", "-f", image, timeout=timeout)
                return
            except subprocess.TimeoutExpired:
                self.log(f"[ess] removing {image} timed out after {timeout} s")

    def probe(self, image: str) -> None:
        if image in self.probed:
            return
        name = f"ess-probe-{secrets.token_hex(6)}"
        done = self.run(container_args(name, image) + ["bash", "-c", PROBE], capture_output=True, timeout=120,
                        check=False, stdin=subprocess.DEVNULL)
        problems = check_probe(done.stdout.decode(errors="replace")) if done.returncode == 0 else [
            f"probe exit {done.returncode}: {done.stderr.decode(errors='replace')[-300:]}"]
        if problems:
            raise IsolationUnavailable("; ".join(problems))
        self.probed.add(image)

    def execute(self, image: str, script: str, *, keep: str | None = None) -> dict[str, Any]:
        """Run `bash <script>` in /workspace. With keep, the stopped container is left for extraction."""
        self.probe(image)
        name = keep or f"ess-run-{secrets.token_hex(6)}"
        limit = POLICY["timeout_seconds"]
        command = container_args(name, image, remove=keep is None) + [
            "timeout", "-k", "10", str(limit), "bash", "-lc", f"cd /workspace && bash {script}"]
        started = time.monotonic()
        timed_out = False
        try:
            done = self.run(command, capture_output=True, timeout=limit + 120, check=False, stdin=subprocess.DEVNULL)
            code, out = done.returncode, done.stdout + b"\n" + done.stderr
        except subprocess.TimeoutExpired as exc:
            self.cli("kill", name)
            timed_out, code = True, None
            out = (exc.stdout or b"") + (exc.stderr or b"")
        if code == 124:
            timed_out = True
        text = out.decode("utf-8", errors="replace")
        cap = POLICY["max_output_kib"] * 1024
        return {"script": script, "exit_code": code, "timed_out": timed_out,
                "seconds": round(time.monotonic() - started, 1), "output_bytes": len(out),
                "output_sha256": hashlib.sha256(out).hexdigest(), "analysis": analyze_output(text[-cap:]),
                "output_tail": text[-cap:]}

    def remove_container(self, name: str) -> None:
        self.cli("rm", "-f", name)


# ---------------------------------------------------------------------------------------------
# File extraction without executing anything from the image
# ---------------------------------------------------------------------------------------------
SOURCE_SUFFIXES = {".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".go"}
MANIFEST_NAMES = {"package.json", "go.mod", "requirements.txt", "setup.py", "setup.cfg", "pyproject.toml",
                  "Pipfile", "tsconfig.json"}
EXCLUDED_PARTS = {"node_modules", "vendor", ".git", "dist", "build", "coverage", "__pycache__", ".tox",
                  ".venv", "venv", "site-packages", "third_party", "testdata", "fixtures"}
MAX_FILE_BYTES = 1_000_000
MAX_TREE_BYTES = 400_000_000
PRIVATE_FILES = ("fix.patch", "vul-run.sh", "fix-run.sh", "prepare.sh", ".patcheval_original_head")


def _safe_relative(name: str) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return None
    return path


_LICENSE_FILE = re.compile(r"^(licen[cs]e|copying|unlicense|notice)([-._][A-Za-z0-9.-]+)?$", re.IGNORECASE)


def _keep_source(relative: PurePosixPath) -> bool:
    if len(relative.parts) == 1 and _LICENSE_FILE.match(relative.name):
        return True  # repository license and notice files (rights manifest)
    if any(part in EXCLUDED_PARTS for part in relative.parts[:-1]) or (relative.parts and relative.parts[0] == "poc"):
        return False
    return relative.suffix in SOURCE_SUFFIXES or relative.name in MANIFEST_NAMES


def is_license_file(relative: str) -> bool:
    path = PurePosixPath(relative)
    return len(path.parts) == 1 and bool(_LICENSE_FILE.match(path.name))


def extractable(relative: str) -> bool:
    """Whether a repository path is part of an extracted tree (source, manifest or root license file)."""
    path = _safe_relative(relative)
    return path is not None and _keep_source(path)


def tree_manifest(root: Path) -> dict[str, Any]:
    """Hashes of the extracted source tree; root license files are tracked separately (rights manifest)."""
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(root.rglob("*")) if p.is_file() and not is_license_file(p.relative_to(root).as_posix())}
    return {"files": len(files), "bytes": sum((root / f).stat().st_size for f in files),
            "tree_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "manifest": files}


def extract_tree(stream: io.BufferedIOBase, repo: str | None, target: Path, private: Path) -> dict[str, Any]:
    """Filter a `docker export` tar stream into source files and the case's private files.

    With `repo` None every top-level workspace directory is kept under `target/<directory>`.
    Members are read as data: no links, devices or paths outside the target are written.
    """
    target.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    total, skipped = 0, {"large": 0, "budget": 0}
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            if not member.isreg():
                continue
            name = _safe_relative(member.name.lstrip("./"))
            if name is None or name.parts[0] != "workspace":
                continue
            destination = None
            if len(name.parts) == 2 and name.parts[1] in PRIVATE_FILES:
                destination = private / name.parts[1]
            elif len(name.parts) >= 3 and name.parts[1] == "poc":
                destination = private / PurePosixPath(*name.parts[1:])
            elif len(name.parts) >= 3 and (repo is None or name.parts[1] == repo):
                relative = PurePosixPath(*name.parts[2:])
                if not _keep_source(relative):
                    continue
                if member.size > MAX_FILE_BYTES:
                    skipped["large"] += 1
                    continue
                if total + member.size > MAX_TREE_BYTES:
                    skipped["budget"] += 1
                    continue
                destination = target / (relative if repo is not None else PurePosixPath(*name.parts[1:]))
                total += member.size
            if destination is None:
                continue
            handle = archive.extractfile(member)
            raw = handle.read() if handle else b""
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
    return {"bytes": total, "skipped": skipped}


def patch_paths(patch: str) -> list[str]:
    paths = set()
    for match in re.finditer(r"^diff --git a/(\S+) b/(\S+)$", patch, re.M):
        for value in match.groups():
            safe = _safe_relative(value)
            if safe is not None:
                paths.add(safe.as_posix())
    return sorted(paths)


def repository_directory(script: str) -> str:
    match = re.search(r"^cd /workspace/([A-Za-z0-9_.-]+)\s*$", script, re.M)
    if not match:
        raise ValueError("no repository directory in the run script")
    return match.group(1)


SCRIPT_FLAGS = {
    "network_tool": re.compile(r"\b(curl|wget|git clone|pip install|npm install|go get|go mod download|yarn add)\b"),
    "privilege": re.compile(r"\b(sudo|chmod \+s|setcap|mount)\b"),
    "host_path": re.compile(r"/var/run/docker\.sock|/host\b|/proc/1/"),
}


def review_scripts(private: Path) -> dict[str, Any]:
    """Static review of the image's run scripts before execution (recorded, not trusted)."""
    review = {}
    for name in ("vul-run.sh", "fix-run.sh", "prepare.sh"):
        path = private / name
        if not path.is_file():
            review[name] = {"present": False}
            continue
        text = path.read_text(errors="replace")
        review[name] = {"present": True, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "flags": sorted(k for k, p in SCRIPT_FLAGS.items() if p.search(text))}
    return review
