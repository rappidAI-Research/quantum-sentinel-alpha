"""Bounded same-file context evidence; no retrieval into Stage A model inputs.

Reuses P2's hardened local object reader, with a stricter raw-byte binding.
Unlike P2's direct-callee policy, this audits syntactic facts throughout the
approved file. Availability is never interpreted as security sufficiency.
"""
from __future__ import annotations

import hashlib
import signal
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from sentinel.data.registry import load_registry, validate_registry
from sentinel.eval import dso2_p2_context as source
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.sandbox import ContainerExecutor
from sentinel.garden.governance import gate, load_approvals
from sentinel.garden._v7_fact_worker import MAX_SOURCE_BYTES
from sentinel.garden.v7_grounding import _TrackedExecutor

VERSION = "garden-v7-same-file-facts-v1"
PER_LANGUAGE = 8


@contextmanager
def _deadline(seconds):
    """Interrupt Python traversal and blocking subprocess calls on POSIX hosts.

    A caught TimeoutError cannot clear the expired flag. Refuse unsupported
    threads or an existing alarm rather than silently running without a bound.
    """
    if (threading.current_thread() is not threading.main_thread()
            or not hasattr(signal, "setitimer") or not hasattr(signal, "ITIMER_REAL")):
        raise source.ContextUnavailable("context_deadline_unavailable")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise source.ContextUnavailable("context_deadline_already_in_use")
    state = {"expired": False, "ends": time.monotonic() + seconds}
    previous = signal.getsignal(signal.SIGALRM)

    def expired(signum, frame):
        state["expired"] = True
        raise TimeoutError("context_stage_time_budget_exhausted")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield state
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _exact_excerpt(content, code, ranges):
    """Exact LF-delimited original bytes, joining disjoint blocks with one LF.

    Original line terminators, blank lines, comments and literal contents are
    retained. No parser or normalization is needed. A cleaned excerpt requires
    separate review; it is never accepted through a lossy token comparison.
    """
    lines = content.split(b"\n")
    lines = [line + b"\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    previous, blocks = 0, []
    if not isinstance(ranges, list) or not ranges:
        raise source.ContextIntegrityError("invalid_excerpt_coordinates")
    for pair in ranges:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int for n in pair)
                or not previous < pair[0] <= pair[1] <= len(lines)):
            raise source.ContextIntegrityError("invalid_excerpt_coordinates")
        previous = pair[1]
        blocks.append(b"".join(lines[pair[0] - 1:pair[1]]))
    return b"\n".join(blocks) == code.encode("utf-8")


def select_records(records):
    """Up to 32 train records, selected without labels, CWE or model outcomes."""
    if any(r.get("split") != "train" for r in records):
        raise ValueError("context audit requires the authorized training records")
    if len({r["record_id"] for r in records}) != len(records):
        raise ValueError("duplicate context audit record")
    chosen = []
    for language in ("python", "javascript", "typescript", "go"):
        pool = [r for r in records if r["input"]["language"] == language]
        chosen.extend(sorted(pool, key=lambda r: hashlib.sha256((VERSION + "\0" + r["record_id"]).encode()).hexdigest())[:PER_LANGUAGE])
    return chosen


def authorized_source(record, manifest, approvals, sources):
    """Training equivalent of P2's validation gate, never a split relabeling."""
    row = manifest.get(record.get("record_id"))
    if (not row or row.get("record_id") != record.get("record_id")
            or row.get("split") != "train" or record.get("split") != "train"):
        raise source.ContextIntegrityError("context_record_not_training")
    if row.get("evaluation_role") not in (None, "training") or record.get("evaluation_role") != row.get("evaluation_role"):
        raise source.ContextIntegrityError("protected_context_role")
    if any(x["provenance"]["repository_key"] == row["provenance"]["repository_key"] and x.get("split") in
           ("holdout_reserved", "temporal_quarantine") for x in manifest.values()):
        raise source.ContextIntegrityError("protected_context_repository")
    approval = approvals.get(row["provenance"]["repository_key"], {})
    if (approval.get("decision") != "approved_for_training"
            or approval.get("terms_status") != "approved_for_project"
            or approval.get("redistribution_status") not in ("not_redistributed", "approved")
            or row.get("governance", {}).get("approval_status") != "training_approved"
            or record.get("governance", {}).get("approval_status") != "training_approved"
            or gate(row, sources, approvals)[0] != "training_approved"):
        raise source.ContextIntegrityError("context_source_not_approved")
    if canonical_sha256(record["input"]) != row["supervision"]["input_sha256"]:
        raise source.ContextIntegrityError("context_input_hash_mismatch")
    provenance = row["provenance"]
    for key in ("repository_key", "excerpt_revision", "file_path", "excerpt_file_lines", "content_sha256"):
        if record["provenance"].get(key) != provenance.get(key):
            raise source.ContextIntegrityError("context_provenance_mismatch")
    if (not source._REPOSITORY.fullmatch(provenance["repository_key"])
            or record["input"]["file"] != provenance["file_path"]
            or hashlib.sha256(record["input"]["code"].encode()).hexdigest() != provenance["content_sha256"]):
        raise source.ContextIntegrityError("context_source_identity_mismatch")
    source._safe_path(provenance["file_path"])
    return provenance, approvals[provenance["repository_key"]]


def audit_context(bundle, cache_root, *, approvals=None, registry_sources=None, executor=None,
                  time_budget_seconds=900):
    """Return private same-file facts and code-free feasibility aggregates.

    Source reads and extraction share a POSIX wall-time deadline; timeout cleanup
    can take at most one additional two-second container kill. No source is
    executed or parsed on the host. P2 behavior and historical results are not
    modified. A nonexact/comment-cleaned excerpt requires separate review.
    """
    from sentinel.garden.v7_grounding import extract_visible_facts

    if type(time_budget_seconds) is not int or not 1 <= time_budget_seconds <= 1500:
        raise ValueError("invalid_context_time_budget")
    records = select_records(bundle.train)
    approvals = load_approvals() if approvals is None else approvals
    if registry_sources is None:
        registry = load_registry()
        validate_registry(registry)
        registry_sources = {r["source_id"]: r for r in registry["sources"]}
    executor = _TrackedExecutor(ContainerExecutor() if executor is None else executor)
    private, payloads = {}, []
    public = {"version": VERSION, "selection": "first eight seeded hashes per language, train only, label blind",
              "selected": len(records), "eligible_train": len(bundle.train), "expanded_training_active": False,
              "context_sufficiency": "unreviewed; availability is not relevance or security evidence",
              "cross_file": "not accessed; separately scoped rights and binding required",
              "binding_method": "exact_original_line_bytes_v1", "coordinate_domain": "original_file",
              "stage_time_budget_seconds": time_budget_seconds, "cleanup_timeout_seconds": 2,
              "source_byte_limit": MAX_SOURCE_BYTES, "stage_budget_exhausted": False,
              "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    state, failure = None, None
    try:
        with _deadline(time_budget_seconds) as state:
            with tempfile.TemporaryDirectory(prefix="qsa-v7-context-") as temporary:
                root = Path(temporary)
                root.chmod(0o700)
                for index, record in enumerate(records):
                    if state["expired"] or time.monotonic() >= state["ends"]:
                        raise TimeoutError("context_stage_time_budget_exhausted")
                    rid = record["record_id"]
                    try:
                        provenance, approval = authorized_source(record, bundle.manifest, approvals, registry_sources)
                        path = source._safe_local(Path(cache_root) / provenance["repository_key"].replace("/", "__"), Path(cache_root))
                        gitdir = root / ("git-" + str(index))
                        gitdir.mkdir()
                        repo = source.OfflineGit(path, gitdir)
                        revision = provenance["excerpt_revision"]
                        license_bytes, _ = repo.blob(revision, approval["license_file"], limit=256_000)
                        license_sha = hashlib.sha256(license_bytes).hexdigest()
                        if license_sha not in {approval["license_file_sha256"], *approval.get("additional_license_file_sha256s", [])}:
                            raise source.ContextUnavailable("exact_revision_license_mismatch")
                        content, oid = repo.blob(revision, provenance["file_path"], limit=MAX_SOURCE_BYTES)
                        # Defense in depth for injected readers; OfflineGit checks
                        # the object size before allocating the blob contents.
                        if len(content) > MAX_SOURCE_BYTES:
                            raise source.ContextUnavailable("context_source_size_limit")
                        text = content.decode("utf-8")
                        if not _exact_excerpt(content, record["input"]["code"], provenance["excerpt_file_lines"]):
                            private[rid] = {"status": "unresolved_requires_review", "reason": "nonexact_excerpt_requires_review"}
                            continue
                        private[rid] = {"status": "source_verified", "revision": revision, "file": provenance["file_path"],
                                        "source_sha256": hashlib.sha256(content).hexdigest(), "source_git_blob": oid,
                                        "license_sha256": license_sha, "excerpt_ranges": provenance["excerpt_file_lines"],
                                        "coordinate_domain": "original_file", "binding_method": "exact_original_line_bytes_v1"}
                        payloads.append({"case_id": rid, "language": record["input"]["language"], "code": text, "start_line": 1})
                    except source.ContextIntegrityError as exc:
                        private[rid] = {"status": "integrity_refused", "reason": str(exc)}
                    except (source.ContextUnavailable, UnicodeError) as exc:
                        private[rid] = {"status": "unresolved", "reason": str(exc) if isinstance(exc, source.ContextUnavailable) else "source_not_utf8"}
                    except OSError:
                        if state["expired"]:
                            raise TimeoutError("context_stage_time_budget_exhausted")
                        private[rid] = {"status": "unresolved", "reason": "context_local_io_unavailable"}
                if state["expired"] or time.monotonic() >= state["ends"]:
                    raise TimeoutError("context_stage_time_budget_exhausted")
                if payloads:
                    remaining = max(1, int(state["ends"] - time.monotonic()))
                    facts, audit = extract_visible_facts(payloads, executor=executor, time_budget_seconds=remaining)
                    public["extraction"] = audit
                    for rid, packet in facts.items():
                        private[rid]["facts"] = packet
                        private[rid]["extraction_status"] = packet["status"]
                        ranges = private[rid]["excerpt_ranges"]
                        outside = [f for f in packet.get("facts", []) if all(
                            f["evidence"]["end_line"] < lo or f["evidence"]["start_line"] > hi for lo, hi in ranges)]
                        private[rid]["additional_fact_count"] = len(outside)
    except TimeoutError:
        failure = "context_stage_time_budget_exhausted"
    except source.ContextUnavailable as exc:
        failure = str(exc)
    except OSError:
        failure = "context_local_io_unavailable"
    finally:
        if state is not None and (state["expired"] or time.monotonic() >= state["ends"]):
            failure = "context_stage_time_budget_exhausted"
        if failure == "context_stage_time_budget_exhausted":
            public["stage_budget_exhausted"] = True
        # Deadline, interrupt and early-exit paths all release a live container;
        # completed --rm calls clear the tracker and incur no extra runtime call.
        executor.cleanup()
    if failure:
        public["stage_failure"] = failure
        for record in records:
            rid = record["record_id"]
            if rid not in private:
                private[rid] = {"status": "unresolved", "reason": failure}
            elif private[rid]["status"] == "source_verified" and "facts" not in private[rid]:
                private[rid].update(extraction_status="unresolved", extraction_reason=failure)
    public.update({"status_counts": dict(sorted(Counter(v["status"] for v in private.values()).items())),
                   "missing_counts": dict(sorted(Counter(v["reason"] for v in private.values() if "reason" in v).items())),
                   "with_additional_syntactic_facts": sum(v.get("additional_fact_count", 0) > 0 for v in private.values()),
                   "interpretation": "bounded training-source feasibility sample; no inference retrieval or semantic correctness established"})
    return private, public
