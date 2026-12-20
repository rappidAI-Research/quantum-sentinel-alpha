"""P2 authorized local context: exact original file/revision, offline and read-only.

No advisory, fix, sibling or target data enters the isolated parser. A sanitized
temporary Git directory reads only the existing object store; the upstream Git
configuration, hooks, replacements and remote definitions are never loaded.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from importlib import metadata

from sentinel.data.registry import load_registry, validate_registry
from sentinel.eval.sandbox import ContainerExecutor, IsolationUnavailable
from sentinel.garden.governance import gate, load_approvals
from sentinel.garden.supervision import canonical_sha256

VERSION = "dso2-p2-same-file-context-v1"
MAX_SOURCE_BYTES = 1_000_000
_SHA = re.compile(r"[0-9a-f]{40}")
_REPOSITORY = re.compile(r"[a-z0-9_.-]+/[a-z0-9_.-]+")
_PROTECTED = ("holdout", "quarantine", "final_test", "final-test")


class ContextUnavailable(ValueError):
    """A code-free, stable reason for an uncovered case."""


class ContextIntegrityError(ValueError):
    """Hard stop: corpus corruption/provenance may not become partial coverage."""


PARSER_VERSIONS = {"tree-sitter": "0.26.0", "tree-sitter-go": "0.25.0",
                   "tree-sitter-javascript": "0.25.0", "tree-sitter-typescript": "0.23.2"}


def _prepare_parser(directory):
    """Copy already installed pinned trusted packages into the read-only mount."""
    directory = Path(directory)
    # P2 uses umask 077 for private artifacts. mkdir(mode=0755) is still
    # filtered by that umask, so explicitly grant traversal to the container's
    # unprivileged user ONLY inside this trusted-code mount. Its private parent
    # and all source/cache/output paths keep their restrictive permissions.
    directory.chmod(0o755)
    identities = {}
    for package, version in PARSER_VERSIONS.items():
        try:
            if metadata.version(package) != version:
                raise ContextUnavailable("context_parser_version_mismatch")
            module = package.replace("-", "_")
            spec = importlib.util.find_spec(module)
            if not spec or not spec.origin:
                raise ContextUnavailable("context_parser_missing")
            source = Path(spec.origin).parent
            files = sorted(p for p in source.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
            identities[package] = {"version": version, "files": {}}
            for path in files:
                if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != source.parent):
                    raise ContextUnavailable("context_parser_package_symlink")
                relative = path.relative_to(source)
                raw = path.read_bytes()
                if len(raw) > 64_000_000:
                    raise ContextUnavailable("context_parser_package_limit")
                target = directory / module / relative
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
                parent = target.parent
                while parent != directory:
                    parent.chmod(0o755)
                    parent = parent.parent
                target.write_bytes(raw)
                target.chmod(0o644)
                identities[package]["files"][relative.as_posix()] = hashlib.sha256(raw).hexdigest()
        except metadata.PackageNotFoundError as exc:
            raise ContextUnavailable("context_parser_missing") from exc
    raw = Path(__file__).parents[1].joinpath("garden/syntax.py").read_bytes()
    (directory / "_p2_syntax.py").write_bytes(raw)
    (directory / "_p2_syntax.py").chmod(0o644)
    return {"packages": identities, "garden_syntax_sha256": hashlib.sha256(raw).hexdigest()}


def _safe_path(value):
    if not isinstance(value, str) or not value or any(c in value for c in ("\\", "\x00", "\n", ":")):
        raise ContextUnavailable("invalid_source_path")
    parts = PurePosixPath(value).parts
    if value.startswith("/") or any(p in (".", "..") for p in parts) or str(PurePosixPath(value)) != value:
        raise ContextUnavailable("invalid_source_path")
    return value


def _safe_local(path, root):
    path, root = Path(path), Path(root)
    resolved_root = root.resolve()
    if any(mark in part.lower() for part in (*path.parts, *path.resolve().parts) for mark in _PROTECTED):
        raise ContextUnavailable("protected_cache_path")
    if not path.resolve().is_relative_to(resolved_root):
        raise ContextUnavailable("cache_path_escape")
    # No symlink in the cache root or a descendant may redirect object access.
    for candidate in (root, *root.parents):
        if candidate.is_symlink():
            raise ContextUnavailable("cache_symlink")
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if current.is_symlink():
            raise ContextUnavailable("cache_symlink")
    return path


class OfflineGit:
    """Read objects without opening the cached repository's config or remotes."""

    def __init__(self, path, temporary):
        self.path = Path(path)
        objects = self.path / "objects"
        if not objects.is_dir():
            raise ContextUnavailable("cached_repository_missing")
        _safe_local(objects, self.path)
        if (objects / "info" / "alternates").exists() or (objects / "info" / "http-alternates").exists():
            raise ContextUnavailable("external_object_alternates_refused")
        # A fanout directory, pack, or object symlink can escape the verified cache.
        for directory, dirs, files in os.walk(objects, followlinks=False):
            if any((Path(directory) / n).is_symlink() for n in dirs + files):
                raise ContextUnavailable("cache_object_symlink")
        self.git_dir = Path(temporary)
        (self.git_dir / "objects").mkdir()
        (self.git_dir / "refs").mkdir()
        (self.git_dir / "HEAD").write_text("ref: refs/heads/unused\n", encoding="ascii")
        (self.git_dir / "config").write_text("[core]\n\tbare = true\n\trepositoryformatversion = 0\n", encoding="ascii")
        self.environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C", "HOME": str(self.git_dir),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1", "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "false", "GIT_ALLOW_PROTOCOL": "",
            "GIT_OBJECT_DIRECTORY": str(objects.resolve()),
        }

    def _git(self, *args):
        executable = shutil.which("git")
        if not executable:
            raise ContextUnavailable("git_unavailable")
        command = [executable, "--git-dir", str(self.git_dir), "--no-replace-objects", "--literal-pathspecs", "-c", "protocol.allow=never",
                   "-c", "core.hooksPath=" + os.devnull, "-c", "core.fsmonitor=false", *args]
        try:
            done = subprocess.run(command, env=self.environment, capture_output=True, timeout=15, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ContextUnavailable("cached_object_read_failure") from exc
        if done.returncode:
            raise ContextUnavailable("cached_object_missing")
        return done.stdout

    def _object(self, kind, oid, limit):
        if not isinstance(oid, str) or not _SHA.fullmatch(oid):
            raise ContextIntegrityError("invalid_cached_object_identity")
        try:
            size = int(self._git("cat-file", "-s", oid))
        except ContextUnavailable:
            raise
        except ValueError as exc:
            raise ContextIntegrityError("cached_object_size_invalid") from exc
        if not 0 <= size <= limit:
            raise ContextUnavailable("cached_" + kind + "_size_limit")
        value = self._git("cat-file", kind, oid)
        observed = hashlib.sha1(kind.encode() + b" " + str(size).encode() + b"\0" + value).hexdigest()
        if len(value) != size or observed != oid:
            raise ContextIntegrityError("cached_" + kind + "_hash_mismatch")
        return value

    def blob(self, revision, path, limit=MAX_SOURCE_BYTES):
        if not isinstance(revision, str) or not _SHA.fullmatch(revision):
            raise ContextIntegrityError("invalid_source_revision")
        _safe_path(path)
        components = path.split("/")
        if len(components) > 64:
            raise ContextUnavailable("source_path_depth_limit")
        raw_commit = self._object("commit", revision, 256_000)
        header = raw_commit.split(b"\n\n", 1)[0].splitlines()
        trees = [line[5:] for line in header if line.startswith(b"tree ")]
        if len(trees) != 1:
            raise ContextIntegrityError("cached_commit_tree_invalid")
        try:
            oid = trees[0].decode("ascii")
        except UnicodeError as exc:
            raise ContextIntegrityError("cached_commit_tree_invalid") from exc
        # Validate every tree in the exact path chain, not only commit/blob.
        for index, component in enumerate(components):
            tree = self._object("tree", oid, 4_000_000)
            offset, entries = 0, {}
            while offset < len(tree):
                separator, end = tree.find(b" ", offset), tree.find(b"\0", offset)
                if separator < offset or end < separator or end + 21 > len(tree):
                    raise ContextIntegrityError("cached_tree_format_invalid")
                mode, name = tree[offset:separator], tree[separator + 1:end]
                if name in entries or not name or b"/" in name:
                    raise ContextIntegrityError("cached_tree_format_invalid")
                entries[name] = (mode, tree[end + 1:end + 21].hex())
                offset = end + 21
            entry = entries.get(component.encode("utf-8"))
            if entry is None:
                raise ContextUnavailable("cached_source_path_missing")
            mode, oid = entry
            if index < len(components) - 1:
                if mode != b"40000":
                    raise ContextUnavailable("source_not_regular_blob")
            elif mode not in (b"100644", b"100755"):
                raise ContextUnavailable("source_not_regular_blob")
        value = self._object("blob", oid, limit)
        if b"\x00" in value:
            raise ContextUnavailable("binary_source_refused")
        return value, oid


def _governed_source(record, manifest, approvals, sources):
    rid = record.get("record_id")
    row = manifest.get(rid)
    if not row or row.get("record_id") != rid:
        raise ContextIntegrityError("record_not_manifest_bound")
    if row.get("split") != "validation" or record.get("split") != "validation":
        raise ContextIntegrityError("nonvalidation_record_refused")
    if row.get("evaluation_role") not in (None, "retired_development") or record.get("evaluation_role") != row.get("evaluation_role"):
        raise ContextIntegrityError("protected_evaluation_role")
    if row.get("governance", {}).get("approval_status") != "training_approved" or record.get("governance", {}).get("approval_status") != "training_approved":
        raise ContextIntegrityError("record_not_approved")
    status, _ = gate(row, sources, approvals)
    if status != "training_approved":
        raise ContextIntegrityError("source_governance_refused")
    original = record["input"]
    if canonical_sha256(original) != row["supervision"]["input_sha256"]:
        raise ContextIntegrityError("original_input_hash_mismatch")
    provenance = row["provenance"]
    protected_repositories = {r["provenance"]["repository_key"] for r in manifest.values() if r.get("split") in ("holdout_reserved", "temporal_quarantine")}
    if provenance["repository_key"] in protected_repositories:
        raise ContextIntegrityError("protected_repository_refused")
    if not _REPOSITORY.fullmatch(provenance["repository_key"]):
        raise ContextIntegrityError("invalid_repository_key")
    for name in ("repository_key", "excerpt_revision", "file_path", "excerpt_file_lines", "content_sha256"):
        if record["provenance"].get(name) != provenance.get(name):
            raise ContextIntegrityError("source_provenance_mismatch")
    if original["file"] != provenance["file_path"] or hashlib.sha256(original["code"].encode()).hexdigest() != provenance["content_sha256"]:
        raise ContextIntegrityError("source_provenance_mismatch")
    _safe_path(provenance["file_path"])
    return provenance, approvals[provenance["repository_key"]]


def _analyze(payload, executor, script_directory):
    name = "qsa-p2-" + secrets.token_hex(8)
    command = executor.container_args(script_directory, name) + ["python", "-I", "-B", "/work/analyzer.py"]
    try:
        done = subprocess.run(command, input=json.dumps(payload, ensure_ascii=False), capture_output=True, text=True,
                              timeout=executor.policy.timeout_seconds, check=False)
    except subprocess.TimeoutExpired as exc:
        executor._cli("kill", name)
        raise ContextUnavailable("context_analysis_timeout") from exc
    except OSError as exc:
        raise ContextUnavailable("context_isolation_unavailable") from exc
    if done.returncode or len(done.stdout.encode()) > 300_000:
        raise ContextUnavailable("context_analysis_failure")
    try:
        value = json.loads(done.stdout)
        if set(value) != {"blocks", "missing", "method"} or not isinstance(value["blocks"], list) or len(value["blocks"]) > 8:
            raise ValueError
        if (value["method"] not in ("none", "python-ast-direct-top-level", "garden-tree-sitter-direct-top-level-candidate")
                or value["missing"] not in (None, "unsupported_language", "no_independent_definition", "source_parse_failure", "source_binding_failure")):
            raise ValueError
        if bool(value["blocks"]) == bool(value["missing"]):
            raise ValueError
        for block in value["blocks"]:
            if set(block) != {"text", "kind", "start_line", "end_line", "sha256", "removed_spans"} or block["kind"] != "same_file_direct_callee":
                raise ValueError
            if not isinstance(block["text"], str) or len(block["text"].encode()) > 32_000 or hashlib.sha256(block["text"].encode()).hexdigest() != block["sha256"]:
                raise ValueError
            a, b = block["start_line"], block["end_line"]
            if type(a) is not int or type(b) is not int or not 1 <= a <= b <= len(payload["source"].splitlines()):
                raise ValueError
            if any(a <= d and c <= b for c, d in payload["ranges"]):
                raise ValueError
            raw = "\n".join(payload["source"].splitlines()[a - 1:b]) + "\n"
            if not isinstance(block["removed_spans"], list) or len(block["removed_spans"]) > len(raw):
                raise ValueError
            reconstructed = list(raw)
            previous = 0
            for span in block["removed_spans"]:
                if not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span):
                    raise ValueError
                left, right = span
                if not previous <= left < right <= len(raw) or any(c in "\r\n" for c in raw[left:right]):
                    raise ValueError
                reconstructed[left:right] = " " * (right - left)
                previous = right
            expected = "\n".join(line.rstrip() for line in "".join(reconstructed).splitlines()).strip() + "\n"
            if block["text"] != expected:
                raise ValueError
    except (ValueError, TypeError, KeyError) as exc:
        raise ContextUnavailable("context_analysis_invalid_output") from exc
    return value


def retrieve_context(records, manifest, cache_root, *, approvals=None, registry_sources=None, executor=None):
    """Return PRIVATE candidate blocks and code-free feasibility aggregates.

    Caller must first run the existing governance/integrity verified loader.
    This function rechecks binding and authorization before any cached blob read.
    No tokenization or selection by model outcomes occurs here.
    """
    approvals = load_approvals() if approvals is None else approvals
    if registry_sources is None:
        registry = load_registry()
        validate_registry(registry)
        registry_sources = {s["source_id"]: s for s in registry["sources"]}
    executor = ContainerExecutor() if executor is None else executor
    if len({r["record_id"] for r in records}) != len(records):
        raise ContextIntegrityError("duplicate P2 context record")
    results = {}
    audit = {"version": VERSION, "policy_sha256": executor.policy.sha256(), "isolation_available": False,
             "capabilities": {
                 "definitions": "Python AST / pinned Garden tree-sitter direct same-file top-level named callee candidates; no methods, dynamic dispatch or decorated Python functions",
                 "callers": "not retrieved; no independently verified caller relation in this policy",
                 "imports_and_types": "existing baseline context retained; only types/imports visible inside retrieved function text are added; no external resolution",
                 "data_flow": "function body source supplied; no interprocedural data-flow proof",
                 "control_flow": "function body source supplied; no control-flow graph or reachability proof",
                 "validation_and_guards": "only guards visible in retrieved function bodies; no semantic protection/safety claim",
                 "cross_file_context": "unsupported and never opened",
                 "missing_context": "explicit uncovered cases; no excerpt rephrasing or oracle fallback",
             },
             "worker_sha256": hashlib.sha256(Path(__file__).with_name("_p2_context_worker.py").read_bytes()).hexdigest()}
    try:
        executor.preflight()
    except IsolationUnavailable:
        for record in records:
            results[record["record_id"]] = {"blocks": [], "missing": "context_isolation_unavailable", "method": "none"}
    else:
        audit["isolation_available"] = True
        with tempfile.TemporaryDirectory(prefix="qsa-p2-source-") as temporary:
            root = Path(temporary)
            scripts = root / "worker"
            scripts.mkdir(mode=0o755)
            scripts.chmod(0o755)  # chmod is not filtered by the private umask
            script = scripts / "analyzer.py"
            script.write_bytes(Path(__file__).with_name("_p2_context_worker.py").read_bytes())
            script.chmod(0o644)
            try:
                audit["parser_identity"] = _prepare_parser(scripts)
                probe = _analyze({"source": "function main(x) { return helper(x); }\nfunction helper(x) { return /[/*]abc[*/]/.test(x); }\n",
                                  "code": "function main(x) { return helper(x); }\n", "context": "", "language": "javascript", "ranges": [[1, 1]]}, executor, scripts)
                if not probe["blocks"] or "/[/*]abc[*/]/" not in probe["blocks"][0]["text"]:
                    raise ContextUnavailable("context_parser_probe_failure")
                audit["parser_probe_passed"] = True
            except ContextUnavailable as exc:
                audit["parser_probe_passed"] = False
                results = {r["record_id"]: {"blocks": [], "missing": str(exc), "method": "none"} for r in records}
            for index, record in enumerate(records if not results else []):
                rid = record["record_id"]
                if rid in results:
                    raise ValueError("duplicate P2 context record")
                try:
                    provenance, approval = _governed_source(record, manifest, approvals, registry_sources)
                    path = _safe_local(Path(cache_root) / provenance["repository_key"].replace("/", "__"), Path(cache_root))
                    git_directory = root / f"git-{index}"
                    git_directory.mkdir()
                    repo = OfflineGit(path, git_directory)
                    revision = provenance["excerpt_revision"]
                    license_bytes, _ = repo.blob(revision, approval["license_file"], limit=256_000)
                    license_hash = hashlib.sha256(license_bytes).hexdigest()
                    if license_hash not in {approval["license_file_sha256"], *approval.get("additional_license_file_sha256s", [])}:
                        raise ContextUnavailable("exact_revision_license_mismatch")
                    source_bytes, source_oid = repo.blob(revision, provenance["file_path"])
                    try:
                        source = source_bytes.decode("utf-8")
                    except UnicodeError as exc:
                        raise ContextUnavailable("source_not_utf8") from exc
                    payload = {"source": source, "code": record["input"]["code"], "context": record["input"]["context"],
                               "language": record["input"]["language"], "ranges": provenance["excerpt_file_lines"]}
                    value = _analyze(payload, executor, scripts)
                    if value["missing"] == "source_binding_failure":
                        raise ContextIntegrityError("pinned_source_excerpt_binding_mismatch")
                    value.update({"source_sha256": hashlib.sha256(source_bytes).hexdigest(), "source_git_blob": source_oid,
                                  "license_sha256": license_hash, "revision": revision, "file": provenance["file_path"]})
                except ContextUnavailable as exc:
                    value = {"blocks": [], "missing": str(exc), "method": "none"}
                results[rid] = value
    audit.update({"cases": len(results), "with_context": sum(bool(r["blocks"]) for r in results.values()),
                  "missing_reasons": dict(sorted(Counter(r["missing"] for r in results.values() if r["missing"]).items()))})
    return results, audit
