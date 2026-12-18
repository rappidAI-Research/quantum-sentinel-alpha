"""Independent human review and separate activation gates for Garden v7.

Review templates deliberately contain no reviewer, attestation, or approval. These
values must be supplied by the actual reviewer. Attestations are auditable records,
not a cryptographic proof of a person's identity or qualifications.

Usage::

    python -m sentinel.garden.v7_review --sidecar private/candidates.json \
      --export-form RECORD_ID --output private/blank-review.json

    python -m sentinel.garden.v7_review --sidecar private/candidates.json \
      --review-input private/human-review.json --output private/reviews-v1.json

For another record add ``--reviews private/reviews-v1.json`` and use a NEW output.
The one-review JSON has the package case's ``review_form`` fields, including its
immutable binding. The human supplies reviewer identity/type/qualification and
independence, timezone timestamp, exact REVIEW_ATTESTATION, decision, all four
checks, label status, justification, and per-claim status/justification/fact_refs.
An approve decision needs sufficient semantic roles, supported claim reviews and
label, and explicit resolution of contradictions. A no_finding approval also needs
negative_scope. Nothing here authorizes GPU execution; activation remains separate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from sentinel.garden.supervision import canonical_sha256
from sentinel.garden.v7_semantics import SemanticError, validate_sidecar, validate_structure

LEDGER_VERSION = "garden-v7-semantic-reviews-v1"
REVIEW_ATTESTATION = "I independently reviewed the visible input, original label, and each semantic claim."
ACTIVATION_ATTESTATION = "I explicitly authorize this matched Garden v7 training experiment."
CHECKS = {"input_sufficient", "label_supported", "grounded_assertions", "no_privileged_evidence"}


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def _timestamp(value: Any) -> None:
    if not isinstance(value, str):
        raise SemanticError("explicit review timestamp required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SemanticError("invalid review timestamp") from exc
    if parsed.tzinfo is None:
        raise SemanticError("review timestamp requires a timezone")


def empty_ledger(sidecar: dict[str, Any]) -> dict[str, Any]:
    validate_structure(sidecar)
    return {"schema_version": LEDGER_VERSION, "sidecar_sha256": canonical_sha256(sidecar),
            "base_data_sha256": sidecar["base_data_sha256"], "manifest_sha256": sidecar["manifest_sha256"],
            "previous_ledger_sha256": None, "reviews": []}


def review_binding(row: dict[str, Any]) -> dict[str, str]:
    return {key: row["original"][key] for key in ("record_id", "record_sha256", "input_sha256", "source_sha256")} | {
        "candidate_sha256": row["candidate"]["sha256"]}


def blank_review_form(row: dict[str, Any]) -> dict[str, Any]:
    """A bound worksheet, never an identity, attestation, or claim endorsement."""
    return {"binding": review_binding(row), "reviewer": None, "timestamp": None,
            "attestation": None, "decision": None,
            "checks": {name: "unknown" for name in sorted(CHECKS)},
            "label_status": "unverifiable", "justification": None,
            "claim_reviews": [{"claim_id": claim["claim_id"], "status": "unknown",
                               "justification": "", "fact_refs": deepcopy(claim["fact_refs"])}
                              for claim in row["semantic_claims"]],
            "dispute_resolution": None, "negative_scope": None}


def _roles_sufficient(row: dict[str, Any]) -> bool:
    roles = {c["role"] for c in row["semantic_claims"] if c["evidence_domain"] == "visible_semantics"}
    common = {"program_behavior", "decision_justification"}
    decision = row["original"]["label"]["decision"]
    needed = {"finding": {"security_precondition", "missing_protection", "cwe_justification"},
              "no_finding": {"protection"}, "abstain": {"uncertainty"}}.get(decision)
    return needed is not None and common | needed <= roles


def required_roles(decision: str) -> list[str]:
    """Authoring prompts only; role names never supply a semantic assertion."""
    specific = {"finding": ["security_precondition", "missing_protection", "cwe_justification"],
                "no_finding": ["protection"], "abstain": ["uncertainty"]}
    if decision not in specific:
        raise SemanticError("unknown original decision")
    return ["program_behavior", "decision_justification", *specific[decision]]


def validate_ledger(ledger: dict[str, Any], sidecar: dict[str, Any]) -> None:
    """Reject stale, unqualified, unsupported, or silently relabeled approvals."""
    expected = empty_ledger(sidecar)
    if not isinstance(ledger, dict) or set(ledger) != set(expected):
        raise SemanticError("invalid semantic review ledger fields")
    if any(ledger[key] != value for key, value in expected.items() if key not in {"reviews", "previous_ledger_sha256"}):
        raise SemanticError("semantic review ledger does not bind this sidecar and base")
    parent = ledger["previous_ledger_sha256"]
    if parent is not None and (not isinstance(parent, str) or len(parent) != 64 or any(c not in "0123456789abcdef" for c in parent)):
        raise SemanticError("invalid previous review ledger digest")
    if not isinstance(ledger["reviews"], list):
        raise SemanticError("reviews must be a list")
    rows = {r["original"]["record_id"]: r for r in sidecar["records"]}
    seen = set()
    fields = {"binding", "reviewer", "timestamp", "attestation", "decision", "checks", "label_status",
              "justification", "claim_reviews", "dispute_resolution", "negative_scope"}
    for review in ledger["reviews"]:
        if not isinstance(review, dict) or set(review) != fields:
            raise SemanticError("semantic review fields must be explicit and complete")
        binding = review["binding"]
        if not isinstance(binding, dict):
            raise SemanticError("invalid review binding")
        rid = binding.get("record_id")
        if rid not in rows or rid in seen:
            raise SemanticError("unknown or duplicate semantic review identity")
        seen.add(rid)
        row = rows[rid]
        if binding != review_binding(row):
            raise SemanticError("review record/source/candidate binding differs")
        reviewer = review["reviewer"]
        if (not isinstance(reviewer, dict) or set(reviewer) != {"id", "type", "independent", "qualified", "qualification"}
                or not _nonempty(reviewer["id"]) or reviewer["type"] != "human"
                or type(reviewer["independent"]) is not bool or type(reviewer["qualified"]) is not bool
                or not _nonempty(reviewer["qualification"])):
            raise SemanticError("explicit human reviewer identity and qualification required")
        _timestamp(review["timestamp"])
        if review["attestation"] != REVIEW_ATTESTATION:
            raise SemanticError("human review attestation missing")
        if review["decision"] not in {"approve", "defer", "dispute", "reject"}:
            raise SemanticError("unknown semantic review decision")
        if review["label_status"] not in {"supported", "disputed", "unverifiable"}:
            raise SemanticError("unknown label review state")
        if not _nonempty(review["justification"]):
            raise SemanticError("explicit review justification required")
        if (not isinstance(review["checks"], dict) or set(review["checks"]) != CHECKS
                or any(type(v) is not bool and v != "unknown" for v in review["checks"].values())):
            raise SemanticError("review checks must be explicit true/false/unknown")
        claims = {c["claim_id"]: c for c in row["semantic_claims"]}
        claim_reviews = review["claim_reviews"]
        if not isinstance(claim_reviews, list):
            raise SemanticError("claim reviews must be a list")
        claim_seen = set()
        for item in claim_reviews:
            if not isinstance(item, dict) or set(item) != {"claim_id", "status", "justification", "fact_refs"}:
                raise SemanticError("invalid claim review fields")
            cid = item["claim_id"]
            if cid not in claims or cid in claim_seen:
                raise SemanticError("unknown or duplicate reviewed claim")
            claim_seen.add(cid)
            if item["status"] not in {"supported", "unsupported", "contradicted", "unknown"}:
                raise SemanticError("unknown reviewed claim state")
            if not _nonempty(item["justification"]):
                raise SemanticError("each reviewed claim needs explicit justification")
            if (not isinstance(item["fact_refs"], list) or not item["fact_refs"]
                    or set(item["fact_refs"]) - set(claims[cid]["fact_refs"])):
                raise SemanticError("claim review requires bound visible fact references")
        if review["dispute_resolution"] is not None and not _nonempty(review["dispute_resolution"]):
            raise SemanticError("dispute resolution must be explicit text or null")
        if review["negative_scope"] not in {None, "verified_specific_correction", "reviewed_benign_under_assumptions", "insufficient_evidence"}:
            raise SemanticError("invalid negative scope")
        if review["decision"] == "approve":
            if reviewer["independent"] is not True or reviewer["qualified"] is not True:
                raise SemanticError("approval requires a qualified independent human reviewer")
            if any(value is not True for value in review["checks"].values()) or review["label_status"] != "supported":
                raise SemanticError("unsupported/disputed label or insufficient input cannot be approved")
            if row["candidate"]["kind"] != "semantic_explanation" or not _roles_sufficient(row):
                raise SemanticError("mechanical facts alone are not a semantic security explanation")
            if claim_seen != set(claims) or any(c["status"] != "supported" for c in claim_reviews):
                raise SemanticError("every candidate claim requires explicit supported human review")
            if row["disputed"] and review["dispute_resolution"] is None:
                raise SemanticError("contradictions require explicit adjudication")
            if row["original"]["label"]["decision"] == "no_finding":
                if review["negative_scope"] not in {"verified_specific_correction", "reviewed_benign_under_assumptions"}:
                    raise SemanticError("negative approval requires an explicit limited security scope")
            elif review["negative_scope"] is not None:
                raise SemanticError("negative scope only applies to no_finding records")


def load_ledger(path: Path | None, sidecar: dict[str, Any]) -> dict[str, Any]:
    ledger = empty_ledger(sidecar) if path is None else json.loads(path.read_text(encoding="utf-8"))
    validate_ledger(ledger, sidecar)
    return ledger


def reviewed_rows(sidecar: dict[str, Any], ledger: dict[str, Any]) -> dict[str, dict[str, Any]]:
    validate_ledger(ledger, sidecar)
    reviews = {r["binding"]["record_id"]: r for r in ledger["reviews"]}
    result = {}
    for row in sidecar["records"]:
        rid = row["original"]["record_id"]
        review = reviews.get(rid)
        status = {"approve": "approved", "defer": "pending", "dispute": "disputed", "reject": "rejected"}.get(
            review["decision"] if review else None, "disputed" if row["disputed"] else "pending")
        eligible = status == "approved"
        result[rid] = {"status": status, "evidence": row["candidate"]["text"] if eligible else None,
                       "label_status": review["label_status"] if review else "unverifiable",
                       "eligibility": {"semantic_training": eligible, "control_training": eligible},
                       "review": deepcopy(review), "original": deepcopy(row["original"])}
    return result


def _balanced_training_sample(records, side_rows, sample_size, sample_per_stratum, seed):
    """Prospective record draws; only original metadata and parser availability.

    Language turns prevent lexical starvation. Within each turn, decision counts
    take priority, then uncovered metadata categories and underused strata. Hashes
    break all remaining ties. Coverage is descriptive, not representativeness.
    """
    from sentinel.garden.analysis import source_of

    metadata = {rid: {
        "language": r["input"]["language"], "label": r["target"]["decision"],
        "source": source_of(r), "parser": side_rows[rid]["mechanical_facts"]["status"],
        "context": "present" if r["input"]["context"].strip() else "empty",
        "length": "long" if (r["input"]["code"].count("\n")
                              + int(bool(r["input"]["code"]) and not r["input"]["code"].endswith("\n"))) > 60 else "short",
    } for rid, r in records.items()}
    strata = {rid: (*m.values(), records[rid]["target"].get("cwe") or "none")
              for rid, m in metadata.items()}
    languages = sorted({m["language"] for m in metadata.values()},
                       key=lambda language: canonical_sha256({"seed": seed, "language": language}))
    selected, covered = set(), defaultdict(set)
    labels, draws = Counter(), Counter()
    while len(selected) < sample_size:
        added = False
        for language in languages:
            candidates = [rid for rid, m in metadata.items() if m["language"] == language and rid not in selected
                          and (sample_per_stratum is None or draws[strata[rid]] < sample_per_stratum)]
            if not candidates:
                continue
            def priority(rid):
                m = metadata[rid]
                categories = {(name, m[name]) for name in ("source", "parser", "context", "length")}
                return (labels[(language, m["label"])], -len(categories - covered[language]),
                        draws[strata[rid]], canonical_sha256({"seed": seed, "record_id": rid}))
            rid = min(candidates, key=priority)
            selected.add(rid)
            labels[(language, metadata[rid]["label"])] += 1
            draws[strata[rid]] += 1
            covered[language].update((name, metadata[rid][name]) for name in ("source", "parser", "context", "length"))
            added = True
            if len(selected) >= sample_size:
                break
        if not added:
            break
    return selected, metadata, len(set(strata.values()))


def _sampling_coverage(metadata, selected):
    return {name: {"available": dict(sorted(Counter(m[name] for m in metadata.values()).items())),
                   "selected": dict(sorted(Counter(metadata[rid][name] for rid in selected).items())),
                   "missing_categories": sorted({m[name] for m in metadata.values()}
                                                - {metadata[rid][name] for rid in selected})}
            for name in ("language", "label", "source", "parser", "context", "length")}


def build_review_package(sidecar: dict[str, Any], bundle: Any, *, sample_size: int = 48,
                         sample_per_stratum: int | None = None, seed: int = 0,
                         mandatory_record_ids=(), selection_policy: str = "legacy-v1") -> dict[str, Any]:
    """Private source package; mandatory contradictions can exceed the sample cap.

    Legacy v1 is preserved for frozen-packet replay, including its lexical
    stratum-order limitation. Explicit training-balanced-v2 uses language turns,
    original decision counts and metadata coverage for future training packets.
    Mandatory cases and same-split approved pair members are then added; each
    receives an independent blank review form. Historical labels and advisories
    stay in review_metadata, never model input.
    """
    validate_sidecar(sidecar, bundle, sidecar["base_data_sha256"])
    if selection_policy not in {"legacy-v1", "training-balanced-v2"}:
        raise SemanticError("unknown review selection policy")
    future = selection_policy == "training-balanced-v2"
    if type(sample_size) is not int or sample_size < 0 or type(seed) is not int:
        raise SemanticError("invalid review sampling policy")
    if sample_per_stratum is not None and (type(sample_per_stratum) is not int or sample_per_stratum < 1):
        raise SemanticError("sample_per_stratum must be positive")
    records = {r["record_id"]: r for r in [*bundle.train, *bundle.validation]}
    side_rows = {r["original"]["record_id"]: r for r in sidecar["records"]}
    if future:
        if any(r["split"] != "train" for r in bundle.train):
            raise SemanticError("future review sampling requires training records only")
        records = {r["record_id"]: r for r in bundle.train}
        side_rows = {rid: side_rows[rid] for rid in records}
    strata = defaultdict(list)
    if (not isinstance(mandatory_record_ids, (list, tuple, set, frozenset))
            or any(not isinstance(rid, str) or rid not in records for rid in mandatory_record_ids)):
        raise SemanticError("mandatory review records must be known governed identities")
    mandatory = set(mandatory_record_ids)
    mandatory_reasons = {rid: ["contradictory_code_labels"] for rid in mandatory}
    for rid, row in side_rows.items():
        record = records[rid]
        if not future:
            stratum = (record["input"]["language"], record["target"]["decision"], record["target"].get("cwe") or "none",
                       row["mechanical_facts"]["status"],
                       "context_present" if record["input"]["context"].strip() else "excerpt_only", row["candidate"]["kind"],
                       "long_or_unresolved" if row["disputed"] or row["mechanical_facts"]["status"] != "available"
                       or len(record["input"]["code"].splitlines()) > 60 else "shorter_available")
            strata[stratum].append(rid)
        if row["disputed"] or any(c["status"] in {"unsupported", "contradicted"} for c in row["semantic_claims"]):
            mandatory.add(rid)
            mandatory_reasons.setdefault(rid, []).append("unsupported_or_contradicted_claim")
    key = lambda rid: canonical_sha256({"seed": seed, "record_id": rid})
    queues = [sorted(ids, key=key) for _, ids in sorted(strata.items())]
    selected: set[str] = set()
    depth = 0
    while len(selected) < sample_size:
        added = False
        for queue in queues:
            if depth < len(queue) and (sample_per_stratum is None or depth < sample_per_stratum):
                selected.add(queue[depth]); added = True
                if len(selected) >= sample_size:
                    break
        if not added:
            break
        depth += 1
    if future:
        selected, metadata, stratum_count = _balanced_training_sample(
            records, side_rows, sample_size, sample_per_stratum, seed)
    initial_selected = set(selected)
    initial_stratified_count = len(selected)
    selected.update(mandatory)
    before_pair_closure = len(selected)
    paired: dict[tuple[str, str], set[str]] = defaultdict(set)
    for rid, record in records.items():
        if record.get("pair_id"):
            paired[(record["split"], record["pair_id"])].add(rid)
    for rid in sorted(selected):
        record = records[rid]
        if record.get("pair_id"):
            selected.update(paired[(record["split"], record["pair_id"])])
    added_pair_members = len(selected) - before_pair_closure
    cases = []
    for rid in sorted(selected, key=key):
        record, row = records[rid], side_rows[rid]
        provenance = record.get("provenance", {})
        cases.append({"binding": review_binding(row), "mandatory": rid in mandatory,
                      "mandatory_reasons": mandatory_reasons.get(rid, []),
                      "visible_input": {"file": record["input"]["file"], "language": record["input"]["language"],
                                        "context": record["input"]["context"],
                                        "numbered_source": "\n".join(f"{i} | {line}" for i, line in enumerate(record["input"]["code"].split("\n"), 1))},
                      "review_metadata": {"original": deepcopy(row["original"]),
                                          "advisory_id": provenance.get("advisory_id"),
                                          "source_approval": deepcopy(record.get("governance")),
                                          "counterpart_record_ids": sorted(other for other, value in records.items()
                                              if other != rid and record.get("pair_id") and value.get("pair_id") == record["pair_id"]
                                              and value["split"] == record["split"])},
                      "mechanical_facts": deepcopy(row["mechanical_facts"]),
                      "semantic_claims": deepcopy(row["semantic_claims"]), "candidate": deepcopy(row["candidate"]),
                      "context_assessment": deepcopy(row["context_assessment"]),
                      "review_form": blank_review_form(row)})
        if future:
            cases[-1]["sampled"] = rid in initial_selected
    package = {"schema_version": "garden-v7-review-package-v1", "sidecar_sha256": canonical_sha256(sidecar),
            "policy": {"seed": seed, "sample_size": sample_size, "sample_per_stratum": sample_per_stratum,
                       "mandatory_contradictions": len(mandatory), "mandatory_count": len(mandatory),
                       "initial_stratified_count": initial_stratified_count, "added_pair_members": added_pair_members,
                       "total_count": len(selected), "strata": len(strata),
                       "estimated_minutes_per_case": [10, 25], "workload_estimate_basis": "planning assumption, not measured"},
            "cases": cases, "historical_147_review_state": "unchanged_unresolved",
            "review_instructions": {
                "reviewer_fields": ["id", "type", "independent", "qualified", "qualification"],
                "reviewer_rule": "Actual human reviewer supplies type=human and explicit qualification/independence; never AI approval.",
                "attestation_required_from_human": REVIEW_ATTESTATION,
                "decisions": ["approve", "defer", "dispute", "reject"],
                "label_statuses": ["supported", "disputed", "unverifiable"],
                "check_values": [True, False, "unknown"],
                "claim_review_fields": ["claim_id", "status", "justification", "fact_refs"],
                "claim_review_statuses": ["supported", "unsupported", "contradicted", "unknown"],
                "timestamp_rule": "Human-supplied ISO 8601 timestamp with timezone.",
                "negative_scope_values": [None, "verified_specific_correction", "reviewed_benign_under_assumptions", "insufficient_evidence"],
                "approval_rule": "All checks true, qualified independent human, label supported, every claim supported with justification and bound facts, semantic roles complete.",
                "contradictions_rule": "Contradicted semantic claims require explicit dispute_resolution for approval; never silently relabel v6.",
                "code_label_conflict_rule": "Mandatory contradictory_code_labels flags identify potential conflicts, not verified semantic contradictions. Reconcile visible context and original labels in the review justification; defer or dispute unresolved cases. Software does not infer a resolution from matching code alone.",
                "difficulty_proxy": "Long (>60 visible lines), disputed, or parser-unresolved versus shorter available syntax; not measured semantic difficulty."}}
    if future:
        package["schema_version"] = "garden-v7-review-package-v2"
        package["policy"].update({"selection_policy": selection_policy, "split": "train",
            "sampling_unit": "record_then_same_split_pair_closure", "strata": stratum_count,
            "added_mandatory_records": before_pair_closure - initial_stratified_count,
            "initial_coverage": _sampling_coverage(metadata, initial_selected),
            "final_coverage": _sampling_coverage(metadata, selected),
            "coverage_limit": "Purposive metadata coverage; missing categories remain explicit. No annotation or model outcomes in initial draws. Repository diversity is not guaranteed; source-category coverage does not control repository concentration."})
        package["review_instructions"]["difficulty_proxy"] = (
            "Initial sampling uses parser availability, visible context and source length (>60 lines), "
            "not candidate or review outcomes; these categories do not measure semantic difficulty.")
    return package


def append_review_version(previous: dict[str, Any], review: dict[str, Any], sidecar: dict[str, Any], destination: Path) -> dict[str, Any]:
    """Publish a new ledger snapshot, hash-linked to its unchanged predecessor.

    An explicitly supplied re-review can supersede an earlier decision in the new
    snapshot. The old file is never edited; no approval fields are carried forward.
    """
    validate_ledger(previous, sidecar)
    updated = deepcopy(previous)
    rid = review.get("binding", {}).get("record_id")
    prior_review = next((r for r in previous["reviews"] if r["binding"]["record_id"] == rid), None)
    # A deferred/rejected intermediate snapshot must not silently erase the
    # dispute and let a later approval bypass adjudication. An unresolved defer
    # remains possible by retaining label_status=disputed.
    if (prior_review is not None and (prior_review["decision"] == "dispute" or prior_review["label_status"] == "disputed")
            and review.get("decision") != "dispute" and review.get("label_status") != "disputed"
            and not _nonempty(review.get("dispute_resolution"))):
        raise SemanticError("superseding a disputed review requires explicit adjudication")
    updated["reviews"] = [r for r in updated["reviews"] if r["binding"]["record_id"] != rid]
    updated["reviews"].append(deepcopy(review))
    updated["previous_ledger_sha256"] = canonical_sha256(previous)
    updated["reviews"].sort(key=lambda row: row["binding"]["record_id"])
    validate_ledger(updated, sidecar)
    publish_private_json(updated, destination)
    return updated


def publish_private_json(value: dict[str, Any], destination: Path) -> None:
    """Publish a private new version atomically; never replace an old artifact."""
    from sentinel.garden.v7_semantics import safe_local_path
    destination = safe_local_path(destination)
    if destination.is_symlink() or destination.exists():
        raise SemanticError("review versions must use a new non-symlink path")
    if any(parent.is_symlink() for parent in destination.parents):
        raise SemanticError("review output must not traverse symlinks")
    from sentinel.eval.preflight import refuse_protected
    refuse_protected(destination, [])
    payload = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix=".semantic-review-", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        # Atomic publish without replacement. Both files are on the same filesystem.
        os.link(temporary, destination, follow_symlinks=False)
    finally:
        Path(temporary).unlink(missing_ok=True)


def validate_activation_receipt(receipt: dict[str, Any], expected: dict[str, Any]) -> str:
    """Validate separately user-supplied activation; this module never creates one."""
    if not isinstance(receipt, dict) or set(receipt) != {"schema_version", "bindings", "actor", "decision", "attestation", "timestamp"}:
        raise SemanticError("invalid separate training activation receipt")
    if receipt["schema_version"] != "garden-v7-activation-v1" or receipt["bindings"] != expected or not expected:
        raise SemanticError("activation receipt does not bind the frozen experiment")
    actor = receipt["actor"]
    if not isinstance(actor, dict) or set(actor) != {"id", "type"} or actor["type"] != "human" or not _nonempty(actor["id"]):
        raise SemanticError("activation requires an explicit human actor")
    if receipt["decision"] != "activate" or receipt["attestation"] != ACTIVATION_ATTESTATION:
        raise SemanticError("explicit separate training activation is absent")
    _timestamp(receipt["timestamp"])
    return canonical_sha256(receipt)


def _read_private_json(path: Path) -> dict[str, Any]:
    from sentinel.eval.preflight import refuse_protected
    refuse_protected(path, [])
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise SemanticError("private review inputs must not traverse symlinks")
    if path.stat().st_size > 256_000_000:
        raise SemanticError("private input exceeds the bounded file size")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SemanticError("private review input must be a JSON object")
    return raw


def load_governed_sidecar(garden_config: Path, sidecar_path: Path):
    """Reload current rights and frozen data before any local annotation action."""
    from sentinel.garden import g1_regions
    from sentinel.garden.pipeline import load_config
    from sentinel.garden.v7_semantics import safe_local_path
    from sentinel.train.data import load_training_data
    safe_local_path(garden_config)
    safe_local_path(sidecar_path)
    garden = load_config(garden_config)
    safe_local_path(garden.workdir)
    safe_local_path(garden.committed_dir)
    data = load_training_data(garden_config, tasks=("detection", "patch"), retain_records=True)
    bundle = data.verified_records
    if (bundle is None or data.sha256 != g1_regions.BASE_DATA_SHA256
            or bundle.manifest_sha256 != g1_regions.BASE_MANIFEST_SHA256):
        raise SemanticError("semantic review import requires the frozen authorized full v6 cohort")
    sidecar = _read_private_json(sidecar_path)
    validate_sidecar(sidecar, bundle, data.sha256)
    return data, sidecar


def main(argv: list[str] | None = None) -> None:
    """Export a blank form or import one supplied human review after governance reload."""
    import argparse
    from sentinel.train.data import GovernanceError

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garden-config", type=Path, default=Path("configs/garden/seed_v6.yaml"))
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--review-input", type=Path)
    action.add_argument("--export-form", metavar="RECORD_ID")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        from sentinel.garden.v7_semantics import safe_local_path
        for path in (args.garden_config, args.sidecar, args.reviews, args.review_input, args.output):
            if path is not None:
                safe_local_path(path)
        _, sidecar = load_governed_sidecar(args.garden_config, args.sidecar)
        if args.export_form is not None:
            if args.reviews is not None:
                raise SemanticError("blank form export does not consume or carry forward a review ledger")
            row = next((row for row in sidecar["records"] if row["original"]["record_id"] == args.export_form), None)
            if row is None:
                raise SemanticError("blank review form requires a known governed record")
            publish_private_json(blank_review_form(row), args.output)
            print("Saved one blank private review form. Human identity, assessment and attestation remain required.")
            return
        previous = _read_private_json(args.reviews) if args.reviews else empty_ledger(sidecar)
        supplied = _read_private_json(args.review_input)
        append_review_version(previous, supplied, sidecar, args.output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, GovernanceError) as exc:
        # Paths, excerpts, annotations and reviewer identities remain private.
        parser.exit(2, f"Garden v7 review import refused ({type(exc).__name__}). No approval was generated.\n")
    print("Saved one supplied review in a new private ledger version. Training activation remains separate.")


if __name__ == "__main__":
    main()
