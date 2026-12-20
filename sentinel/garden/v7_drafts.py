"""Local, bound semantic authoring forms; no generated assertions or approvals.

The CPU preflight exports candidate-drafts.json beside review-package.json. Copy
the draft file locally, change a case's action from keep to replace, and fill its
claims using the corresponding numbered source and fact IDs in the review package.
Only replace entries are applied; untouched cases remain byte-for-byte equivalent.
Blank role prompts are not valid claims. No source quote or digest is hand-edited.

Import with::

    python -m sentinel.garden.v7_drafts --sidecar private/candidates.json \
      --drafts private/edited-drafts.json --output private/candidates-v2.json

Then rerun the CPU preflight with --sidecar private/candidates-v2.json to verify
fresh parser grounding and obtain newly bound review forms. Old forms and ledgers
must not be carried over. Human review and training activation remain separate.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from sentinel.garden.supervision import canonical_sha256
from sentinel.garden import v7_review as review
from sentinel.garden import v7_semantics as sem

VERSION = "garden-v7-local-drafts-v1"
CLAIM_FIELDS = {"claim_id", "text", "role", "assumptions", "status", "fact_refs"}


def _editable_claims(row: dict[str, Any]) -> list[dict[str, Any]]:
    claims = row["semantic_claims"]
    if row["candidate"]["kind"] == "semantic_explanation":
        return [{key: deepcopy(claim[key]) for key in CLAIM_FIELDS}
                for claim in claims if claim["evidence_domain"] == "visible_semantics"]
    return [{"claim_id": "draft-" + role, "text": "", "role": role,
             "assumptions": [], "status": "pending", "fact_refs": []}
            for role in review.required_roles(row["original"]["label"]["decision"])]


def export_drafts(sidecar: dict[str, Any], package: dict[str, Any]) -> dict[str, Any]:
    """Export only the selected review cases, with blank semantic role prompts."""
    sem.validate_structure(sidecar)
    digest = canonical_sha256(sidecar)
    if package.get("sidecar_sha256") != digest or not isinstance(package.get("cases"), list):
        raise sem.SemanticError("draft export requires this sidecar's review package")
    rows = {row["original"]["record_id"]: row for row in sidecar["records"]}
    drafts, seen = [], set()
    for case in package["cases"]:
        binding = case.get("binding")
        rid = binding.get("record_id") if isinstance(binding, dict) else None
        if rid not in rows or rid in seen or binding != review.review_binding(rows[rid]):
            raise sem.SemanticError("draft export case binding is unknown, duplicate or stale")
        seen.add(rid)
        drafts.append({"binding": deepcopy(binding), "action": "keep", "claims": _editable_claims(rows[rid])})
    return {"schema_version": VERSION, "sidecar_sha256": digest, "records": drafts}


def apply_drafts(sidecar: dict[str, Any], drafts: dict[str, Any], bundle: Any,
                 base_data_sha256: str) -> dict[str, Any]:
    """Validate bound local edits and derive quoted references and candidate hashes.

    This constructs another pending sidecar, never a ledger or a reviewer record.
    Facts, original data, and all unedited cases are preserved exactly. The later
    consolidated CPU preflight independently re-extracts mechanical observations.
    """
    sem.validate_sidecar(sidecar, bundle, base_data_sha256)
    if (not isinstance(drafts, dict) or set(drafts) != {"schema_version", "sidecar_sha256", "records"}
            or drafts["schema_version"] != VERSION or drafts["sidecar_sha256"] != canonical_sha256(sidecar)
            or not isinstance(drafts["records"], list) or len(drafts["records"]) > len(sidecar["records"])):
        raise sem.SemanticError("local drafts must bind the exact current sidecar")
    result = deepcopy(sidecar)
    rows = {row["original"]["record_id"]: row for row in result["records"]}
    seen, replaced = set(), 0
    for item in drafts["records"]:
        if not isinstance(item, dict) or set(item) != {"binding", "action", "claims"}:
            raise sem.SemanticError("invalid local draft record fields")
        binding = item["binding"]
        rid = binding.get("record_id") if isinstance(binding, dict) else None
        if rid not in rows or rid in seen or binding != review.review_binding(rows[rid]):
            raise sem.SemanticError("local draft record binding is unknown, duplicate or stale")
        seen.add(rid)
        row = rows[rid]
        if item["action"] == "keep":
            if item["claims"] != _editable_claims(row):
                raise sem.SemanticError("edited claims require an explicit replace action")
            continue
        if item["action"] != "replace":
            raise sem.SemanticError("local draft action must be keep or replace")
        if row["original"]["split"] != "train":
            raise sem.SemanticError("semantic training authoring cannot replace validation claims")
        if not isinstance(item["claims"], list) or not 1 <= len(item["claims"]) <= sem.MAX_CLAIMS:
            raise sem.SemanticError("replacement requires a bounded nonempty semantic claim list")
        facts = {fact["fact_id"]: fact for fact in row["mechanical_facts"]["facts"]}
        claims = []
        for claim in item["claims"]:
            if not isinstance(claim, dict) or set(claim) != CLAIM_FIELDS:
                raise sem.SemanticError("invalid local draft claim fields")
            refs = claim["fact_refs"]
            if (not isinstance(refs, list) or not refs
                    or any(not isinstance(fid, str) or fid not in facts for fid in refs)
                    or len(refs) != len(set(refs))):
                raise sem.SemanticError("local draft needs unique bound mechanical fact references")
            if claim["status"] not in {"pending", "unsupported", "contradicted"}:
                raise sem.SemanticError("local semantic drafts cannot supply observed or approved claims")
            claims.append({**deepcopy(claim), "evidence_domain": "visible_semantics",
                           "source_refs": [deepcopy(facts[fid]["source"]) for fid in refs]})
        row["semantic_claims"] = claims
        row["candidate"] = sem._candidate(claims)
        row["disputed"] = any(claim["status"] == "contradicted" for claim in claims)
        replaced += 1
    if not replaced:
        raise sem.SemanticError("no explicit local draft replacements supplied")
    sem.validate_sidecar(result, bundle, base_data_sha256)
    return result


def main(argv: list[str] | None = None) -> None:
    import argparse
    import sys
    from sentinel.train.data import GovernanceError

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["pilot"]:
        from sentinel.garden.v7_annotation import main as annotation_main
        annotation_main(argv[1:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garden-config", type=Path, default=Path("configs/garden/seed_v6.yaml"))
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        for path in (args.garden_config, args.sidecar, args.drafts, args.output):
            sem.safe_local_path(path)
        data, sidecar = review.load_governed_sidecar(args.garden_config, args.sidecar)
        edited = apply_drafts(sidecar, review._read_private_json(args.drafts), data.verified_records, data.sha256)
        review.publish_private_json(edited, args.output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, GovernanceError) as exc:
        parser.exit(2, f"Garden v7 local draft import refused ({type(exc).__name__}). No approval was generated.\n")
    print("Saved a new private pending sidecar. Rerun CPU preflight for fresh grounding and review forms. No approval was generated.")


if __name__ == "__main__":
    main()
