"""Deterministic, private semantic sidecars over governance-verified immutable records.

Syntax facts are observations, never a proof of a vulnerability or a working fix.
This module cannot approve a label or activate training. Reload the existing governed
loader before calling it; a sidecar is not an alternative source-approval mechanism.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

from sentinel.garden.supervision import canonical_sha256
from sentinel.garden._v7_fact_worker import CLAIMS, FACT_VERSIONS, VERSION as FACT_VERSION, fact_id

VERSION = "garden-v7-semantic-v2"
RENDER_VERSION = "claim-scoped-assumptions-v1"
MAX_CLAIMS = 64
MAX_CLAIM_TEXT = 8192
MAX_ASSUMPTIONS = 16
MAX_ASSUMPTION_TEXT = 2048
MAX_EVIDENCE_TEXT = 131072
DOMAINS = {"visible_syntax", "visible_semantics", "external_metadata"}
CLAIM_STATES = {"observed", "pending", "unsupported", "contradicted"}
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "data/schemas/garden_semantic.schema.json"


class SemanticError(ValueError):
    """The sidecar is stale, ungrounded, or grants authority it does not have."""


def safe_local_path(path: Path) -> Path:
    """One v7 boundary for local private inputs/outputs before any file read."""
    path = Path(path).absolute()
    if any(token in part.lower() for part in path.parts for token in ("holdout", "final-test", "final_test", "quarantine")):
        raise SemanticError("protected_path_refused")
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise SemanticError("symlink_path_refused")
    return path


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _records(bundle: Any) -> dict[str, dict[str, Any]]:
    rows = [*bundle.train, *bundle.validation]
    result = {r["record_id"]: r for r in rows}
    if len(result) != len(rows):
        raise SemanticError("duplicate governed record identity")
    return result


def source_ref(record: dict[str, Any], start_byte: int, end_byte: int) -> dict[str, Any]:
    """An exact UTF-8 byte quote in the visible inference excerpt (end exclusive)."""
    source = record["input"]["code"]
    raw = source.encode("utf-8")
    if (type(start_byte) is not int or type(end_byte) is not int
            or not 0 <= start_byte < end_byte <= len(raw)):
        raise SemanticError("source byte bounds are invalid")
    try:
        prefix, quote = raw[:start_byte].decode("utf-8"), raw[start_byte:end_byte].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SemanticError("source range splits a UTF-8 character") from exc
    return {"record_id": record["record_id"], "source_sha256": _hash(source),
            "file": record["input"]["file"], "start_byte": start_byte, "end_byte": end_byte,
            "start_line": prefix.count("\n") + 1,
            "end_line": (prefix + quote).count("\n") + 1 - int(quote.endswith("\n")),
            "quote": quote}


def original_binding(record: dict[str, Any]) -> dict[str, Any]:
    target = record["target"]
    return {"record_id": record["record_id"], "record_sha256": canonical_sha256(record),
            "input_sha256": canonical_sha256(record["input"]), "source_sha256": _hash(record["input"]["code"]),
            "target_sha256": canonical_sha256(target), "split": record["split"],
            "pair_id": record.get("pair_id"), "kind": record["kind"],
            "source_revision": record.get("provenance", {}).get("excerpt_revision"),
            "repository": record.get("provenance", {}).get("repository"),
            "label": {key: deepcopy(target.get(key)) for key in ("decision", "cwe", "start_line", "end_line", "alternate_cwes")},
            "evidence": target.get("evidence", "")}


def _mechanical(record: dict[str, Any], packet: dict[str, Any] | None) -> dict[str, Any]:
    if packet is None:
        return {"status": "unresolved", "extractor_version": None, "facts": [],
                "unknowns": ["parser_not_available"], "parser_proof": None}
    if packet.get("version") not in FACT_VERSIONS:
        raise SemanticError("unknown mechanical extractor version")
    if packet.get("code_sha256") != _hash(record["input"]["code"]):
        raise SemanticError("mechanical facts refer to another source")
    facts = []
    for fact in packet.get("facts", []):
        evidence = fact["evidence"]
        ref = source_ref(record, evidence["start_byte"], evidence["end_byte"])
        if evidence["sha256"] != _hash(ref["quote"]):
            raise SemanticError("mechanical fact quote hash mismatch")
        if (evidence["start_line"], evidence["end_line"]) != (ref["start_line"], ref["end_line"]):
            raise SemanticError("mechanical fact line/byte bounds disagree")
        facts.append({"fact_id": fact["id"], "kind": fact["kind"], "ast_kind": fact["ast_kind"],
                      "text": fact["claim"], "evidence_domain": "visible_syntax", "source": ref,
                      "details": {key: deepcopy(fact[key]) for key in ("symbol", "callee_form", "enclosing_definition") if key in fact}})
    return {"status": packet["status"], "extractor_version": packet["version"],
            "facts": sorted(facts, key=lambda x: x["fact_id"]),
            "unknowns": sorted(packet.get("unknowns", [])), "parser_proof": deepcopy(packet.get("parser_proof"))}


def _candidate(claims: list[dict[str, Any]]) -> dict[str, Any]:
    """Render claim-local qualifications and bind the complete reviewed assertions.

    V2 never carries a V1 approval forward: even a reference/role/status change
    changes the candidate digest. Assumptions are part of the actual training
    evidence, not merely review metadata. Bounds reject rather than truncate.
    """
    if not isinstance(claims, list) or len(claims) > MAX_CLAIMS:
        raise SemanticError("candidate claim count exceeds the bounded contract")
    rendered = []
    for claim in claims:
        text, assumptions = claim["text"], claim["assumptions"]
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_CLAIM_TEXT:
            raise SemanticError("candidate claim text must be nonempty and bounded")
        if (not isinstance(assumptions, list) or len(assumptions) > MAX_ASSUMPTIONS
                or any(not isinstance(a, str) or not a.strip() or len(a) > MAX_ASSUMPTION_TEXT for a in assumptions)):
            raise SemanticError("candidate assumptions must be nonempty and bounded")
        scope = "Assumptions for this claim: " + json.dumps(assumptions, ensure_ascii=False) + ". " if assumptions else ""
        rendered.append(scope + text)
    evidence = "\n".join(rendered)
    if len(evidence) > MAX_EVIDENCE_TEXT:
        raise SemanticError("candidate evidence exceeds the bounded contract")
    payload = {"text": evidence, "status": "pending",
               "claim_ids": [claim["claim_id"] for claim in claims],
               "kind": "semantic_explanation" if any(c["evidence_domain"] == "visible_semantics" for c in claims) else "mechanical_fact_inventory"}
    return {**payload, "sha256": canonical_sha256({"render_version": RENDER_VERSION,
                                                   "candidate": payload, "claims": claims})}


def build_sidecar(bundle: Any, base_data_sha256: str,
                  facts_by_record: dict[str, dict[str, Any]] | None = None,
                  *, claims_by_record: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """Construct candidates only; never copy G1 region reviews into semantic approvals.

    Callers may supply structured claims for later human review. Otherwise a short
    syntactic description is generated. All records remain pending and ineligible.
    """
    records = _records(bundle)
    facts_by_record, claims_by_record = facts_by_record or {}, claims_by_record or {}
    if (set(facts_by_record) | set(claims_by_record)) - records.keys():
        raise SemanticError("fact/claim input contains unknown governed records")
    rows = []
    for rid, record in sorted(records.items()):
        mechanics = _mechanical(record, facts_by_record.get(rid))
        if rid in claims_by_record:
            claims = deepcopy(claims_by_record[rid])
        else:
            claims = [{"claim_id": "syntax-" + fact["fact_id"], "text": fact["text"],
                       "evidence_domain": "visible_syntax", "status": "observed",
                       "role": "program_behavior", "assumptions": [],
                       "fact_refs": [fact["fact_id"]], "source_refs": [deepcopy(fact["source"])]}
                      for fact in mechanics["facts"][:3]]
        rows.append({"original": original_binding(record), "mechanical_facts": mechanics,
                     "semantic_claims": claims, "candidate": _candidate(claims),
                     "context_assessment": {"status": "unreviewed", "available": ["original_visible_input"],
                                            "unavailable": [], "sufficiency": "unknown"},
                     "label_status": "unreviewed", "review_status": "pending",
                     "disputed": any(c["status"] == "contradicted" for c in claims),
                     "eligibility": {"semantic_training": False, "control_training": False}})
    sidecar = {"schema_version": VERSION, "base_data_sha256": base_data_sha256,
               "manifest_sha256": bundle.manifest_sha256, "records": rows}
    validate_sidecar(sidecar, bundle, base_data_sha256)
    return sidecar


def validate_structure(sidecar: dict[str, Any]) -> None:
    """Validate state/authority rules even when the source bundle is not in scope."""
    import jsonschema
    try:
        jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text())).validate(sidecar)
    except jsonschema.ValidationError as exc:
        raise SemanticError("semantic sidecar schema is invalid") from exc
    versions = {row["mechanical_facts"]["extractor_version"] for row in sidecar["records"]
                if row["mechanical_facts"]["extractor_version"] is not None}
    if len(versions) > 1:
        raise SemanticError("mixed mechanical extractor versions are not supported")
    ids = set()
    for row in sidecar["records"]:
        rid = row["original"]["record_id"]
        if rid in ids:
            raise SemanticError("duplicate semantic record identity")
        ids.add(rid)
        facts = {f["fact_id"]: f for f in row["mechanical_facts"]["facts"]}
        if len(facts) != len(row["mechanical_facts"]["facts"]):
            raise SemanticError("duplicate mechanical fact identity")
        if row["mechanical_facts"]["status"] != "available" and facts:
            raise SemanticError("unresolved parser cannot supply facts")
        version = row["mechanical_facts"]["extractor_version"]
        for fact in facts.values():
            ref = fact["source"]
            expected_id = fact_id(row["original"]["source_sha256"], fact["kind"], fact["ast_kind"],
                                  ref["start_byte"], ref["end_byte"], version=version)
            if (fact["text"] != CLAIMS[fact["kind"]] or not fact["ast_kind"].isidentifier()
                    or fact["fact_id"] != expected_id or version not in FACT_VERSIONS):
                raise SemanticError("mechanical observation differs from the versioned syntax contract")
        claims = row["semantic_claims"]
        if len({c["claim_id"] for c in claims}) != len(claims):
            raise SemanticError("duplicate semantic claim identity")
        for claim in claims:
            if not claim["fact_refs"] or not claim["source_refs"]:
                raise SemanticError("every claim needs visible fact references and exact source quotes")
            if len(set(claim["fact_refs"])) != len(claim["fact_refs"]) or set(claim["fact_refs"]) - facts.keys():
                raise SemanticError("unknown or duplicate fact reference")
            for ref in claim["source_refs"]:
                if ref not in [facts[fid]["source"] for fid in claim["fact_refs"]]:
                    raise SemanticError("claim source quote is not one of its referenced facts")
            if claim["evidence_domain"] == "external_metadata":
                raise SemanticError("external metadata cannot serve as visible inference evidence")
            if claim["status"] == "observed":
                if claim["evidence_domain"] != "visible_syntax":
                    raise SemanticError("syntax facts cannot automatically establish a semantic conclusion")
                if len(claim["fact_refs"]) != 1 or claim["text"] != facts[claim["fact_refs"][0]]["text"]:
                    raise SemanticError("observed syntax claim must reproduce its mechanical observation")
        if row["candidate"] != _candidate(claims):
            raise SemanticError("candidate text/hash must exactly bind the structured claims")
        if row["disputed"] != any(c["status"] == "contradicted" for c in claims):
            raise SemanticError("contradiction must require disputed review")


def validate_sidecar(sidecar: dict[str, Any], bundle: Any, base_data_sha256: str) -> None:
    """Rebind all immutable fields and every quote to currently verified records."""
    validate_structure(sidecar)
    records = _records(bundle)
    if (sidecar["base_data_sha256"] != base_data_sha256
            or sidecar["manifest_sha256"] != bundle.manifest_sha256):
        raise SemanticError("semantic sidecar belongs to another base data or manifest")
    if {r["original"]["record_id"] for r in sidecar["records"]} != set(records):
        raise SemanticError("semantic sidecar must cover exactly the governed cohort")
    for row in sidecar["records"]:
        record = records[row["original"]["record_id"]]
        expected_original = original_binding(record)
        # Python equality treats True, 1 and 1.0 alike; immutable JSON bindings
        # must preserve the governed value's type as well as its numeric value.
        if (row["original"] != expected_original
                or canonical_sha256(row["original"]) != canonical_sha256(expected_original)):
            raise SemanticError("original record, label, evidence, or source binding changed")
        manifest = bundle.manifest[record["record_id"]]
        if manifest["supervision"]["input_sha256"] != row["original"]["input_sha256"]:
            raise SemanticError("verified manifest input binding differs")
        for fact in row["mechanical_facts"]["facts"]:
            ref = fact["source"]
            if ref != source_ref(record, ref["start_byte"], ref["end_byte"]):
                raise SemanticError("mechanical source quote/hash/location mismatch")


def sidecar_fact_version(sidecar: dict[str, Any]) -> str:
    """Select only the recorded extractor contract; never migrate old facts."""
    validate_structure(sidecar)
    versions = {row["mechanical_facts"]["extractor_version"] for row in sidecar["records"]
                if row["mechanical_facts"]["extractor_version"] is not None}
    return next(iter(versions), FACT_VERSION)


def load_sidecar(path: Path, bundle: Any, base_data_sha256: str) -> dict[str, Any]:
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    validate_sidecar(sidecar, bundle, base_data_sha256)
    return sidecar


def verify_grounding(sidecar: dict[str, Any], bundle: Any, base_data_sha256: str,
                     fresh_packets: dict[str, dict[str, Any]]) -> None:
    """Independently re-extracted parser observations must match submitted facts.

    Source hashes alone cannot authenticate that an AST observation was produced
    by the claimed parser. The governed CPU preflight supplies fresh sandbox facts.
    """
    validate_sidecar(sidecar, bundle, base_data_sha256)
    fresh = build_sidecar(bundle, base_data_sha256, fresh_packets)
    expected = {r["original"]["record_id"]: r["mechanical_facts"] for r in fresh["records"]}
    for row in sidecar["records"]:
        if row["mechanical_facts"] != expected[row["original"]["record_id"]]:
            raise SemanticError("submitted mechanical facts differ from fresh sandbox grounding")
