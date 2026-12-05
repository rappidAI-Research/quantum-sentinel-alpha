"""Private visible-code facts with public code-free feasibility aggregates.

The caller must governance-check original train/validation excerpts before this
API. No repository path, target, sibling, fix, CWE or expected label is accepted.
No local-process fallback exists. Existing P2 protocols and results are untouched.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

from sentinel.eval.dso2_p2_context import ContextUnavailable, PARSER_VERSIONS, _prepare_parser
from sentinel.eval.sandbox import ContainerExecutor, IsolationUnavailable
from sentinel.garden._v7_fact_worker import CLAIMS, FACT_VERSIONS, MAX_BATCH_BYTES, MAX_BATCH_RECORDS, MAX_FACTS, MAX_SOURCE_BYTES, UNKNOWNS, VERSION, fact_id


class FactUnavailable(ValueError):
    """Stable code-free failure, never an exception containing scanned source."""


class _TrackedExecutor:
    """V7-only cleanup around the existing probe and sequential fact containers."""

    def __init__(self, executor):
        self.executor = executor
        self.last_container = None

    def __getattr__(self, name):
        return getattr(self.executor, name)

    def container_args(self, directory, name):
        self.last_container = name
        return self.executor.container_args(directory, name)

    def preflight(self):
        self.last_container = None
        try:
            if isinstance(self.executor, ContainerExecutor):
                # The inherited probe routes its generated name through us.
                ContainerExecutor.preflight(self)
            else:
                self.executor.preflight()
        except BaseException:
            # subprocess.run kills a timed-out Docker client, not the named
            # daemon-side container. Includes interrupted and malformed probes.
            self.cleanup()
            raise
        self.last_container = None  # successful --rm probe already exited

    def cleanup(self):
        name, self.last_container = self.last_container, None
        if name is not None:
            try:
                self.executor._cli("kill", name, timeout=2)
            except (IsolationUnavailable, OSError):
                pass


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _missing(payload, reason):
    return {"version": payload.get("fact_version", VERSION), "code_sha256": _sha(payload["code"].encode()), "status": "unresolved", "facts": [],
            "relationships": [], "unknowns": [*UNKNOWNS, reason],
            "parser_proof": {"python_version": None, "engine": "none", "grammar": payload["language"]}}


def _validate_result(result, payload):
    """Bind every evidence span to untouched input without parsing on the host."""
    try:
        raw = payload["code"].encode()
        version = payload.get("fact_version", VERSION)
        if version not in FACT_VERSIONS:
            raise ValueError
        code_hash = _sha(raw)
        if set(result) != {"version", "code_sha256", "status", "facts", "relationships", "unknowns", "parser_proof"}:
            raise ValueError
        if result["version"] != version or result["code_sha256"] != code_hash or result["status"] not in {"available", "unresolved"}:
            raise ValueError
        facts = result["facts"]
        if not isinstance(facts, list) or len(facts) > MAX_FACTS or result["relationships"] != [] or result["status"] == "unresolved" and facts:
            raise ValueError
        allowed_unknowns = {*UNKNOWNS, "unsupported_language", "source_parse_failure_or_limit", "fact_limit_partial_coverage", "no_supported_syntax_facts"}
        if not isinstance(result["unknowns"], list) or not set(UNKNOWNS) <= set(result["unknowns"]) <= allowed_unknowns:
            raise ValueError
        proof = result["parser_proof"]
        if set(proof) != {"python_version", "engine", "grammar"} or proof["grammar"] != payload["language"]:
            raise ValueError
        expected_engine = "python-ast" if payload["language"] == "python" else "garden-tree-sitter" if payload["language"] in {"javascript", "typescript", "go"} else "none"
        if proof["engine"] != expected_engine or not isinstance(proof["python_version"], str) or len(proof["python_version"]) > 32:
            raise ValueError
        seen = set()
        for fact in facts:
            required = {"id", "kind", "ast_kind", "claim", "evidence", "enclosing_definition"}
            if not required <= set(fact) <= required | {"symbol", "callee_form"}:
                raise ValueError
            if fact["kind"] not in CLAIMS or fact["claim"] != CLAIMS[fact["kind"]] or not isinstance(fact["ast_kind"], str) or not fact["ast_kind"].isidentifier():
                raise ValueError
            if "symbol" in fact and (fact["kind"] != "definition" or not isinstance(fact["symbol"], str) or len(fact["symbol"].encode()) > MAX_SOURCE_BYTES):
                raise ValueError
            if "callee_form" in fact and (fact["kind"] != "call" or fact["callee_form"] not in {"bare_name", "member", "dynamic"}):
                raise ValueError
            evidence = fact["evidence"]
            if set(evidence) != {"start_byte", "end_byte", "start_line", "end_line", "sha256"}:
                raise ValueError
            a, b = evidence["start_byte"], evidence["end_byte"]
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(raw):
                raise ValueError
            raw[:a].decode("utf-8")
            raw[a:b].decode("utf-8")
            if evidence["sha256"] != _sha(raw[a:b]):
                raise ValueError
            enclosing = fact["enclosing_definition"]
            if enclosing is not None:
                if (not isinstance(enclosing, dict) or set(enclosing) != {"ast_kind", "start_byte", "end_byte"}
                    or not isinstance(enclosing["ast_kind"], str) or not enclosing["ast_kind"].isidentifier()
                    or type(enclosing["start_byte"]) is not int or type(enclosing["end_byte"]) is not int
                    or not 0 <= enclosing["start_byte"] <= a < b <= enclosing["end_byte"] <= len(raw)):
                    raise ValueError
            first = payload["start_line"] + raw[:a].count(b"\n")
            last = payload["start_line"] + raw[:b].count(b"\n") - int(raw[b - 1:b] == b"\n")
            if type(evidence["start_line"]) is not int or type(evidence["end_line"]) is not int or (evidence["start_line"], evidence["end_line"]) != (first, last):
                raise ValueError
            expected_id = fact_id(code_hash, fact["kind"], fact["ast_kind"], a, b, version=version)
            if fact["id"] != expected_id or expected_id in seen:
                raise ValueError
            seen.add(expected_id)
    except (ValueError, KeyError, TypeError, UnicodeError) as exc:
        raise FactUnavailable("fact_analysis_invalid_output") from exc
    return result


def _analyze_batch(payloads, executor, scripts):
    name = "qsa-v7-facts-" + secrets.token_hex(8)
    command = executor.container_args(scripts, name) + ["python", "-I", "-B", "/work/analyzer.py"]

    def cleanup():
        if isinstance(executor, _TrackedExecutor):
            executor.cleanup()
        else:
            try:
                executor._cli("kill", name, timeout=2)
            except (IsolationUnavailable, OSError):
                pass
    try:
        done = subprocess.run(command, input=json.dumps({"excerpts": payloads}, ensure_ascii=False), capture_output=True, text=True,
                              timeout=executor.policy.timeout_seconds, check=False)
    except BaseException as exc:
        # A stopped/failed CLI does not stop a daemon-side container. Preserve
        # user cancellation while cleaning up the exact generated container name.
        cleanup()
        if isinstance(exc, subprocess.TimeoutExpired):
            raise FactUnavailable("fact_analysis_timeout") from exc
        if isinstance(exc, (OSError, UnicodeError)):
            raise FactUnavailable("fact_isolation_unavailable") from exc
        raise
    if done.returncode:
        cleanup()
    elif isinstance(executor, _TrackedExecutor):
        executor.last_container = None  # successful --rm invocation has exited
    if done.returncode or len(done.stdout.encode()) > 8_000_000:
        raise FactUnavailable("fact_analysis_failure")
    try:
        value = json.loads(done.stdout)
        if not isinstance(value, dict) or set(value) != {"results"} or not isinstance(value["results"], list) or len(value["results"]) != len(payloads):
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise FactUnavailable("fact_analysis_invalid_output") from exc
    verified = []
    for result, payload in zip(value["results"], payloads):
        try:
            verified.append(_validate_result(result, payload))
        except FactUnavailable:
            # The batch envelope fixes row correspondence; valid siblings still
            # bind independently to their exact input hashes and byte evidence.
            # A bad envelope/count remains a whole-batch failure above. A bad
            # singleton probe remains unresolved and fails parser readiness.
            verified.append(_missing(payload, "fact_analysis_invalid_output"))
    return verified


def _analyze(payload, executor, scripts):
    return _analyze_batch([payload], executor, scripts)[0]


def _trusted_bytes(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise FactUnavailable("trusted_extractor_path_invalid")
    return path.read_bytes()


def extract_visible_facts(excerpts, *, executor=None, progress=None, time_budget_seconds=900, fact_version=VERSION):
    """Return (private_by_case, public_audit), never a security sufficiency claim.

    Each input is exactly {case_id, language, code, start_line?}. Coordinates are
    excerpt-local unless the caller supplies an original-file starting line.
    Discontiguous excerpts require separate segments; no original-file binding
    is inferred here. Parent governance owns split and original-source rights.
    V1 is the default for exact replay of existing packets. New preparations
    may explicitly select V2; existing facts or reviews are never rebound.
    """
    if type(time_budget_seconds) is not int or not 1 <= time_budget_seconds <= 1500:
        raise ValueError("invalid_fact_time_budget")
    if fact_version not in FACT_VERSIONS:
        raise ValueError("unsupported_fact_version")
    started = time.monotonic()
    payloads = {}
    for row in excerpts:
        if not isinstance(row, dict) or not {"case_id", "language", "code"} <= set(row) <= {"case_id", "language", "code", "start_line"}:
            raise ValueError("visible_only_input_required")
        case_id, language, code = row["case_id"], row["language"], row["code"]
        start = row.get("start_line", 1)
        if not isinstance(case_id, str) or not case_id or case_id in payloads:
            raise ValueError("unique_case_id_required")
        if not isinstance(language, str) or len(language) > 32 or not language.isalpha() or not isinstance(code, str) or type(start) is not int or not 1 <= start <= 10_000_000:
            raise ValueError("invalid_visible_input")
        if len(code.encode()) > MAX_SOURCE_BYTES:
            raise ValueError("visible_source_limit")
        payloads[case_id] = {"language": language, "code": code, "start_line": start}
        if fact_version != VERSION:
            payloads[case_id]["fact_version"] = fact_version
    executor = ContainerExecutor() if executor is None else executor
    if not isinstance(executor, _TrackedExecutor):
        executor = _TrackedExecutor(executor)
    worker = _trusted_bytes(Path(__file__).with_name("_v7_fact_worker.py"))
    wrapper = _trusted_bytes(__file__)
    audit = {"version": fact_version, "cases": len(payloads), "isolation_available": False,
             "parser_probe_passed": False, "worker_sha256": _sha(worker), "wrapper_sha256": _sha(wrapper),
             "parser_versions": dict(PARSER_VERSIONS), "policy_sha256": executor.policy.sha256(),
             "batch_limits": {"records": MAX_BATCH_RECORDS, "source_bytes": MAX_BATCH_BYTES},
             "batch_start_budget_seconds": time_budget_seconds,
             "cleanup_timeout_seconds": 2,
             "capabilities": {"visible_syntax": "Python AST and pinned Garden tree-sitter only",
                              "semantic_relationships": "unsupported", "context_sufficient": "not_assessed",
                              "additional_context": "not_read", "p2_context_dependency": False,
                              "same_file_exact_revision_audit": "existing P2 commit/tree/blob/license proof mechanism available; requires separate original-source authorization",
                              "cross_file_context": "not_authorized_and_not_read"}}
    results = {}
    try:
        if not getattr(executor, "isolated", False):
            raise FactUnavailable("fact_isolation_unavailable")
        executor.preflight()
        audit["isolation_available"] = True
        with tempfile.TemporaryDirectory(prefix="qsa-v7-visible-") as temporary:
            root = Path(temporary)
            root.chmod(0o700)
            scripts = root / "worker"
            scripts.mkdir(mode=0o755)
            scripts.chmod(0o755)
            worker_path = scripts / "analyzer.py"
            worker_path.write_bytes(worker)
            worker_path.chmod(0o644)
            audit["parser_identity"] = _prepare_parser(scripts)
            probes = {"python": "def f(x):\n    return x.strip()\n", "javascript": "function f(x) { return x.trim(); }",
                      "typescript": "function f(x: string) { return x.trim(); }", "go": "func f(x string) string { return strings.TrimSpace(x) }"}
            for language, code in probes.items():
                probe_payload = {"language": language, "code": code, "start_line": 1}
                if fact_version != VERSION:
                    probe_payload["fact_version"] = fact_version
                probe = _analyze(probe_payload, executor, scripts)
                if probe["status"] != "available" or not any(f["kind"] == "call" for f in probe["facts"]):
                    raise FactUnavailable("fact_parser_probe_failure")
            audit["parser_probe_passed"] = True
            batches, current, size = [], [], 0
            for case_id, payload in payloads.items():
                nbytes = len(payload["code"].encode())
                if current and (len(current) == MAX_BATCH_RECORDS or size + nbytes > MAX_BATCH_BYTES):
                    batches.append(current)
                    current, size = [], 0
                current.append((case_id, payload))
                size += nbytes
            if current:
                batches.append(current)
            audit["batch_count"] = len(batches)
            for batch in batches:
                # Never start another sandbox call after the stage budget.
                # One running call remains bounded by the existing sandbox
                # timeout (and its bounded kill cleanup).
                if time.monotonic() - started >= time_budget_seconds:
                    results.update((case_id, _missing(payload, "fact_stage_time_budget_exhausted"))
                                   for case_id, payload in payloads.items() if case_id not in results)
                    if progress is not None:
                        progress({"completed": len(results), "total": len(payloads),
                                  "available": sum(r["status"] == "available" for r in results.values())})
                    break
                try:
                    values = _analyze_batch([payload for _, payload in batch], executor, scripts)
                    results.update((case_id, value) for (case_id, _), value in zip(batch, values))
                except FactUnavailable as exc:
                    results.update((case_id, _missing(payload, str(exc))) for case_id, payload in batch)
                if progress is not None:
                    progress({"completed": len(results), "total": len(payloads),
                              "available": sum(r["status"] == "available" for r in results.values())})
    except (IsolationUnavailable, FactUnavailable, ContextUnavailable, OSError) as exc:
        reason = ("fact_isolation_unavailable" if isinstance(exc, IsolationUnavailable) else
                  "fact_trusted_mount_io_unavailable" if isinstance(exc, OSError) else str(exc))
        results = {case_id: _missing(payload, reason) for case_id, payload in payloads.items()}
    finally:
        # Also covers cancellation between subprocess completion and bookkeeping.
        executor.cleanup()
    audit["status_counts"] = dict(sorted(Counter(r["status"] for r in results.values()).items()))
    audit["fact_kind_counts"] = dict(sorted(Counter(f["kind"] for r in results.values() for f in r["facts"]).items()))
    audit["unknown_counts"] = dict(sorted(Counter(u for r in results.values() for u in r["unknowns"]).items()))
    audit["facts_available_cases"] = sum(bool(r["facts"]) for r in results.values())
    audit["context_sufficient_cases"] = None  # Availability never implies semantic sufficiency.
    return results, audit
