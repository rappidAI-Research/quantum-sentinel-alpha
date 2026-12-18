"""Garden v8.2 curated export: the frozen Beta-2 rows that meet the v8.2 quality rules (owner decision 2026-12-16,
data/garden/v82/owner_decision_2026-12-16.json: quality over quantity).

No row is written that is not in the frozen v8.1 export. Labels, targets and messages are never changed. Two
profiles share every selection rule (their kept rows are the same records):

- `baseline` (garden-v82-curation-1, the committed comparison baseline): a kept record changes in two metadata fields,
  both counted in selection.json: `tier` becomes "A" when execution evidence newer than the export verifies the
  family, and `pair_id` becomes null when the pair partner was excluded (the v8 contract allows complete pairs only).
- `r2` (garden-v82-curation-2, the final-pass candidate): `tier` is never rewritten. Execution evidence belongs to a
  fix (a test that fails before and passes after the fix commit), so it is family-level evidence and stays in
  selection.json; writing it into the record claimed it for each record, and contradicted the generated analyses
  of 112 semantic records ("evidence tier B/C"). Only `pair_id` changes, so every other kept line is byte-identical
  to its frozen v8.1 line. Its selection record separates direct record-level verification (none exists), family-
  level execution verification, static mechanism evidence and verification pending review.

Rules (a record leaves for every rule that applies; selection.json lists all reasons per record):

    family  rights_not_owner_approved        the repository lacks the owner's training approval
            execution_does_not_support_label the latest verifier outcome is unsupported_or_disputed
            no_execution_or_mechanism_evidence  tier C: only the advisory and the fix localize the label
            pillar_cwe                       the finding's CWE is a MITRE Pillar (CWE-284, -693, -707, ...): an
                                             uninformative category taught as the target
    unit    near_identical_code_label_conflict  the code of this (family, variant) has Jaccard >= 0.7 with code of
                                             another family that carries another decision; the other family
                                             vetoes even when it leaves for another reason, because its advisory
                                             still contradicts this label on near-identical code
            duplicate_code_across_families   identical or near-identical (Jaccard >= 0.8) code with the same
                                             decision in another family; one unit per cluster stays (the
                                             strongest evidence, then the smallest family id)
    record  v82_status:<status>              quarantined, disputed or unresolved in the v8.2 ledger (approved)
            mechanical_validation_failed
            duplicate_input                  identical messages and decision in another kept record (one stays)
            semantic_twin_excluded           a semantic record never stays without its detection twin
            empty_analysis                   a semantic record whose inputs, data flow, conditions and
                                             safeguards are all empty

    python -m sentinel.garden.v82.curate build [--profile P] [--replace]   write the export and the committed record
    python -m sentinel.garden.v82.curate verify [--profile P]              recompute; compare with the committed record
    python -m sentinel.garden.v82.curate materialize [--profile P]         write the export only on a byte-identical match
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel import strict_json
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.garden.v82 import inputs, integrity

VERSION = "sentinel-garden-v82-export-1"
PROFILES = {
    "baseline": {"rules": "garden-v82-curation-1", "dataset": "sentinel-garden-v82-curated",
                 "export_dir": "runs/garden_v82/export", "manifest": "data/garden/v82/export_manifest.json",
                 "selection": "data/garden/v82/selection.json", "promote_tier": True},
    "r2": {"rules": "garden-v82-curation-2", "dataset": "sentinel-garden-v82-curated-r2",
           "export_dir": "runs/garden_v82/export_r2", "manifest": "data/garden/v82/r2/export_manifest.json",
           "selection": "data/garden/v82/r2/selection.json", "promote_tier": False},
    # r3: r2 plus Tier C families whose Go vulndb REVIEWED report names their target function and lists their fix
    # commit (data/garden/v82/symbol_review.json). Not governed for training itself: the detection + repair export
    # built on it has its own approval (sentinel.garden.v82.detection_repair).
    "r3": {"rules": "garden-v82-curation-3", "dataset": "sentinel-garden-v82-curated-r3",
           "export_dir": "runs/garden_v82/export_r3", "manifest": "data/garden/v82/r3/export_manifest.json",
           "selection": "data/garden/v82/r3/selection.json", "promote_tier": False,
           "symbol_review": "data/garden/v82/symbol_review.json", "governed": False},
    # r4: r3 on the newer evidence record data/garden/v82/execution_v2.json (the isolated re-runs of 2026-12-17/18,
    # runner revisions 3 and 4; it never steps back from execution.json, which the committed profiles keep binding).
    # Not governed on its own, like r3.
    "r4": {"rules": "garden-v82-curation-4", "dataset": "sentinel-garden-v82-curated-r4",
           "export_dir": "runs/garden_v82/export_r4", "manifest": "data/garden/v82/r4/export_manifest.json",
           "selection": "data/garden/v82/r4/selection.json", "promote_tier": False,
           "symbol_review": "data/garden/v82/symbol_review.json", "execution": "data/garden/v82/execution_v2.json",
           "governed": False},
    # r5: r4 plus the owner's review against the property of matched Vitest assertion differences
    # (data/garden/v82/property_review_2026-12-18.json): an accepted family counts as execution-verified, with its own
    # evidence level. An owner review, not an independent label review (docs/GARDEN_V82.md § 12). Not governed on
    # its own, like r3 and r4.
    "r5": {"rules": "garden-v82-curation-5", "dataset": "sentinel-garden-v82-curated-r5",
           "export_dir": "runs/garden_v82/export_r5", "manifest": "data/garden/v82/r5/export_manifest.json",
           "selection": "data/garden/v82/r5/selection.json", "promote_tier": False,
           "symbol_review": "data/garden/v82/symbol_review.json", "execution": "data/garden/v82/execution_v2.json",
           "property_review": "data/garden/v82/property_review_2026-12-18.json", "governed": False},
}
RULES, DATASET = PROFILES["baseline"]["rules"], PROFILES["baseline"]["dataset"]  # the baseline's names (unchanged)
EXPORT_DIR, MANIFEST, SELECTION = (PROFILES["baseline"][k] for k in ("export_dir", "manifest", "selection"))
EXECUTION = "data/garden/v82/execution.json"
DECISION = "data/garden/v82/owner_decision_2026-12-16.json"
CWE_HIERARCHY = "data/garden/v81/cwe_hierarchy.json"
CONFLICT_SIMILARITY = 0.7
DUPLICATE_SIMILARITY = 0.8
EXCLUDED_STATUSES = ("quarantined", "disputed", "unresolved")
RECORD_FIELDS_CHANGED = ("tier", "pair_id")
# A Vitest verification matches named assertions that fail before and pass after the fix: evidence of a behaviour
# change that needs review against the advisory's property before it promotes a family (docs/GARDEN_V81_DATASET.md
# § 3d). It is recorded, and it neither promotes nor excludes.
PENDING_REVIEW_REASONS = ("matched_vitest_assertion_difference",)


class CurationError(RuntimeError):
    pass


def _prompt(record: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record["messages"][:-1], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _empty_analysis(record: dict[str, Any]) -> bool:
    body = json.loads(record["messages"][-1]["content"])
    return not any(body.get(k) for k in ("inputs", "data_flow", "conditions", "safeguards_observed", "safeguards_missing"))


def curate(loaded: inputs.Inputs, execution: dict[str, dict[str, Any]], pillars: set[str],
           analysis: dict[str, Any] | None = None, *, promote_tier: bool = True,
           reviewed_symbols: set[str] = frozenset(), property_reviewed: set[str] = frozenset()) -> dict[str, Any]:
    """Pure: the kept records per split (sorted by record id, metadata updated) and the selection record."""
    analysis = analysis or integrity.analyse(loaded)
    ledger = {(e["split"], e["line"]): e for e in analysis["ledger"]}
    rows = [r for r in loaded.rows]
    reasons: dict[tuple[str, int], set[str]] = defaultdict(set)
    valid = {}
    for r in rows:
        entry = ledger[(r.split, r.line)]
        if entry["evidence"]["mechanical_validation"] != "pass" or r.record is None:
            reasons[(r.split, r.line)].add("mechanical_validation_failed")
            continue
        valid[(r.split, r.line)] = r
        if entry["review_status"] in EXCLUDED_STATUSES:
            reasons[(r.split, r.line)].add(f"v82_status:{entry['review_status']}")

    # --- families -----------------------------------------------------------------------------------------------
    by_family: dict[str, list[inputs.Row]] = defaultdict(list)
    for r in valid.values():
        by_family[r.record["family_id"]].append(r)
    evidence, family_reasons = {}, defaultdict(set)
    for fid, members in by_family.items():
        reg = loaded.families.get(fid) or {}
        latest = execution.get(fid) or {"status": (reg.get("execution") or {}).get("status")}
        tier = members[0].record["tier"]
        pending = latest.get("reason") in PENDING_REVIEW_REASONS
        reviewed = pending and fid in property_reviewed  # the owner accepted it against the property
        verified = latest.get("status") == "verified_property_difference" and (not pending or reviewed)
        evidence[fid] = {"tier": "A" if verified else tier, "status": latest.get("status"),
                         **({"property_review": "owner_accepted_against_the_property"} if reviewed else
                            {"promotion": "pending review against the property"} if pending else {})}
        if (reg.get("rights") or {}).get("status") != "owner_approved":
            family_reasons[fid].add("rights_not_owner_approved")
        if latest.get("status") == "unsupported_or_disputed":
            family_reasons[fid].add("execution_does_not_support_label")
        if evidence[fid]["tier"] == "C" and fid in reviewed_symbols:
            evidence[fid]["symbol_review"] = "go_vulndb_reviewed_symbol_names_target"  # human review of the localization
        elif evidence[fid]["tier"] == "C":
            family_reasons[fid].add("no_execution_or_mechanism_evidence")
        cwes = {json.loads(m.record["control_target"]).get("cwe") for m in members
                if m.record["task"] == "detection" and m.record["decision"] == "finding"}
        if cwes & pillars:
            family_reasons[fid].add("pillar_cwe")
    for key, r in valid.items():
        reasons[key] |= family_reasons[r.record["family_id"]]
        if r.record["task"] == "semantic" and _empty_analysis(r.record):
            reasons[key].add("empty_analysis")  # known before any duplicate is chosen

    # --- units ------------------------------------------------------------------------------------------------------
    units: dict[tuple[str, str], dict[str, Any]] = {}
    for key, r in sorted(valid.items()):
        rec = r.record
        if rec["task"] != "detection":
            continue
        unit = units.setdefault((rec["family_id"], rec["variant"]), {"decision": rec["decision"], "split": r.split,
                                                                     "code": set(), "text": None})
        code = integrity.code_section(rec["messages"][-2]["content"])
        unit["code"].add(hashlib.sha256(code.encode()).hexdigest())
        unit["text"] = unit["text"] or code
    shingles = {u: integrity.shingles(e["text"]) for u, e in units.items()}
    pairs = [(a, b, s) for a, b, s in integrity.similar_pairs(shingles, CONFLICT_SIMILARITY) if a[0] != b[0]]
    owners: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for unit, entry in units.items():
        for digest in entry["code"]:
            owners[digest].add(unit)
    unit_reasons: dict[tuple[str, str], set[str]] = defaultdict(set)
    links = [(a, b, s) for a, b, s in pairs] + [(a, b, 1.0) for o in owners.values() for a in sorted(o) for b in sorted(o)
                                                 if a < b and a[0] != b[0]]
    for a, b, _ in links:
        if units[a]["decision"] != units[b]["decision"]:
            unit_reasons[a].add("near_identical_code_label_conflict")
            unit_reasons[b].add("near_identical_code_label_conflict")
    # a cluster keeps the strongest evidence, then the unit with the most records still staying, then the smallest id

    def family_out(fid: str) -> bool:
        return bool(family_reasons[fid])

    rank = {"A": 0, "B": 1, "C": 2}
    # a duplicate cluster keeps one unit that still has a record without any reason (record-level reasons such as
    # a v8.2 status are already known), so a cluster is never emptied by choosing an excluded unit
    alive = {(r.record["family_id"], r.record["variant"]) for k, r in valid.items()
             if r.record["task"] == "detection" and not reasons[k]}
    staying = Counter((r.record["family_id"], r.record["variant"]) for k, r in valid.items() if not reasons[k])
    survivors = {u for u in units if u in alive and not family_out(u[0]) and not unit_reasons[u]}
    union = integrity._UnionFind(survivors)
    for a, b, s in links:
        if a in survivors and b in survivors and units[a]["decision"] == units[b]["decision"] and s >= DUPLICATE_SIMILARITY:
            union.union(a, b)
    for group in union.groups():
        if len(group) > 1:
            keep = min(group, key=lambda u: (rank[evidence[u[0]]["tier"]], -staying[u], u[0]))
            for u in group:
                if u != keep:
                    unit_reasons[u].add("duplicate_code_across_families")
    for key, r in valid.items():
        reasons[key] |= unit_reasons[(r.record["family_id"], r.record["variant"])]

    # --- records (order matters: a duplicate is chosen only among records that would otherwise stay) -------------
    def deduplicate(task: str) -> None:
        groups: dict[tuple[str, str, str], list[tuple[str, int]]] = defaultdict(list)
        for key, r in valid.items():
            if r.record["task"] == task and not reasons[key]:
                groups[(r.split, _prompt(r.record), str(integrity._decision(r.record)))].append(key)
        for members in groups.values():
            if len(members) > 1:
                keep = min(members, key=lambda k: (rank[evidence[valid[k].record["family_id"]]["tier"]],
                                                   valid[k].record["record_id"]))
                for k in members:
                    if k != keep:
                        reasons[k].add("duplicate_input")

    deduplicate("detection")
    detection_kept = {valid[k].record["record_id"] for k in valid if not reasons[k] and valid[k].record["task"] == "detection"}
    for key, r in valid.items():
        if r.record["task"] == "semantic" and r.record["record_id"].removesuffix(integrity.SEMANTIC_SUFFIX) not in detection_kept:
            reasons[key].add("semantic_twin_excluded")
    deduplicate("semantic")

    # --- output -------------------------------------------------------------------------------------------------
    kept = {split: [] for split in ("train", "validation")}
    changed = Counter()
    kept_ids = {valid[k].record["record_id"] for k in valid if not reasons[k]}
    pair_members: dict[str, set[str]] = defaultdict(set)
    for k in valid:
        rec = valid[k].record
        if rec["record_id"] in kept_ids and rec["pair_id"] is not None:
            pair_members[rec["pair_id"]].add(rec["record_id"])
    for key, r in sorted(valid.items()):
        if reasons[key]:
            continue
        rec = dict(r.record)
        if promote_tier and evidence[rec["family_id"]]["tier"] != rec["tier"]:
            rec["tier"] = evidence[rec["family_id"]]["tier"]
            changed["tier_promoted_to_A_by_newer_execution_evidence"] += 1
        if rec["pair_id"] is not None and len(pair_members[rec["pair_id"]]) != 2:
            rec["pair_id"] = None
            changed["pair_id_cleared_partner_excluded"] += 1
        kept[r.split].append(rec)
    for split in kept:
        kept[split].sort(key=lambda rec: rec["record_id"])
    excluded = sorted(({"split": s, "line": n, "record_id": (valid.get((s, n)) or next(x for x in rows if (x.split, x.line) == (s, n))).record["record_id"]
                        if (s, n) in valid else f"{s}:{n}", "reasons": sorted(rs)} for (s, n), rs in reasons.items() if rs),
                      key=lambda e: (e["split"], e["line"]))
    return {"kept": kept, "excluded": excluded, "changed": dict(sorted(changed.items())), "evidence": evidence,
            "analysis": analysis}


def _summary(result: dict[str, Any], loaded: inputs.Inputs) -> dict[str, Any]:
    kept, excluded = result["kept"], result["excluded"]
    any_reason = Counter(r for e in excluded for r in e["reasons"])
    only = Counter(e["reasons"][0] for e in excluded if len(e["reasons"]) == 1)

    def profile(records: list[dict[str, Any]]) -> dict[str, Any]:
        detection = [r for r in records if r["task"] == "detection"]
        return {"records": dict(sorted(Counter(r["task"] for r in records).items())),
                "detection_by_decision": dict(sorted(Counter(r["decision"] for r in detection).items())),
                "detection_by_tier": dict(sorted(Counter(r["tier"] for r in detection).items())),
                "detection_by_language": dict(sorted(Counter(r["language"] for r in detection).items())),
                "families": len({r["family_id"] for r in records}),
                "repositories": len({(loaded.families.get(r["family_id"]) or {}).get("repository_key", "unregistered").lower()
                                     for r in records})}

    before = {split: [r.record for r in loaded.rows if r.split == split and r.record] for split in ("train", "validation")}
    return {"before": {s: profile(v) for s, v in before.items()}, "after": {s: profile(v) for s, v in kept.items()},
            "excluded_records": len(excluded), "records_by_reason_any": dict(sorted(any_reason.items())),
            "records_by_reason_only": dict(sorted(only.items())), "metadata_changes": result["changed"]}


def _evidence_levels(result: dict[str, Any]) -> dict[str, Any]:
    """Kept detection records by the strongest evidence that exists for them, at the level it exists."""
    out: dict[str, Any] = {}
    for split, records in result["kept"].items():
        counts = Counter()
        for r in (r for r in records if r["task"] == "detection"):
            e = result["evidence"][r["family_id"]]
            pair = "finding_or_no_finding" if r["decision"] in ("finding", "no_finding") else "abstain"
            if "property_review" in e:
                level = "family_fix_verified_owner_reviewed_property"
            elif e["status"] == "verified_property_difference" and "promotion" not in e:
                level = "family_fix_execution_verified"
            elif "promotion" in e:
                level = "family_fix_verified_pending_review"
            elif "symbol_review" in e:
                level = "family_human_reviewed_symbol_only"
            else:
                level = "family_static_mechanism_only" if r["tier"] == "B" else f"family_tier_{r['tier']}"
            counts[f"{level}/{pair}"] += 1
        out[split] = dict(sorted(counts.items()))
    out["direct_record_level_verification"] = 0
    out["note"] = ("execution evidence verifies a fix commit (a test fails before and passes after it), so it supports "
                   "the family's vulnerable/corrected pair, not each record: no record has a test bound to its own "
                   "function and rendering. Abstention items rest on their construction (an unchanged caller), which "
                   "execution does not test.")
    return out


def render(paths: inputs.Paths = inputs.Paths(), profile: str = "baseline") -> dict[str, bytes]:
    """The export files, the manifest and the selection record of a profile, byte for byte (deterministic)."""
    from sentinel.train import garden_v8

    spec = PROFILES[profile]
    loaded = inputs.load(paths)
    try:
        execution_raw = paths.path(spec.get("execution", EXECUTION)).read_bytes()
        execution = strict_json.loads(execution_raw)["families"]
        hierarchy_raw = paths.path(CWE_HIERARCHY).read_bytes()
        pillars = {cwe for cwe, e in strict_json.loads(hierarchy_raw)["entries"].items() if e.get("abstraction") == "Pillar"}
    except strict_json.StrictJSONError as exc:
        raise CurationError(f"a curation input is not strict JSON: {exc}") from exc
    decision_raw = paths.path(DECISION).read_bytes()
    reviewed: set[str] = set()
    review_raw = b""
    if spec.get("symbol_review"):
        try:
            review_raw = paths.path(spec["symbol_review"]).read_bytes()
            reviewed = set(strict_json.loads(review_raw)["families"])
        except strict_json.StrictJSONError as exc:
            raise CurationError(f"a curation input is not strict JSON: {exc}") from exc
    property_raw = b""
    property_reviewed: set[str] = set()
    if spec.get("property_review"):
        try:
            property_raw = paths.path(spec["property_review"]).read_bytes()
            property_reviewed = {f for f, d in strict_json.loads(property_raw)["families"].items()
                                 if d.get("decision") == "accepted"}
        except strict_json.StrictJSONError as exc:
            raise CurationError(f"a curation input is not strict JSON: {exc}") from exc
    result = curate(loaded, execution, pillars, promote_tier=spec["promote_tier"], reviewed_symbols=reviewed,
                    property_reviewed=property_reviewed)
    blobs: dict[str, bytes] = {}
    manifest: dict[str, Any] = {
        "version": VERSION, "dataset": spec["dataset"], "rules": spec["rules"],
        "derived_from_export_manifest_sha256": loaded.manifest_sha256,
        "inputs_sha256": {**loaded.digests, spec.get("execution", EXECUTION): hashlib.sha256(execution_raw).hexdigest(),
                          CWE_HIERARCHY: hashlib.sha256(hierarchy_raw).hexdigest(),
                          DECISION: hashlib.sha256(decision_raw).hexdigest(),
                          **({spec["symbol_review"]: hashlib.sha256(review_raw).hexdigest()} if spec.get("symbol_review") else {}),
                          **({spec["property_review"]: hashlib.sha256(property_raw).hexdigest()}
                             if spec.get("property_review") else {})},
        "files": {}, "records": {}}
    for split in ("train", "validation"):
        rows = result["kept"][split]
        garden_v8.validate_records(rows, split)  # the v8 export contract, as for every Garden export
        lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
        raw = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""  # no stray empty line
        blobs[f"{split}.jsonl"] = raw
        manifest["files"][f"{split}.jsonl"] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(rows)}
        for line, row in zip(lines, rows):
            if row["record_id"] in manifest["records"]:
                raise CurationError(f"{row['record_id']}: record id in both splits")
            manifest["records"][row["record_id"]] = hashlib.sha256(line.encode("utf-8")).hexdigest()
    selection = {"version": spec["rules"], "dataset": spec["dataset"], "owner_decision": DECISION,
                 "summary": _summary(result, loaded), "excluded": result["excluded"],
                 "family_evidence": {f: e for f, e in sorted(result["evidence"].items())}}
    if profile != "baseline":  # the baseline's committed record keeps its bytes
        selection["evidence_levels"] = _evidence_levels(result)
        selection["compared_with_baseline"] = _against_baseline(paths, manifest)
    blobs["export_manifest.json"] = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")
    blobs["selection.json"] = (json.dumps(selection, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    return blobs


def _against_baseline(paths: inputs.Paths, manifest: dict[str, Any]) -> dict[str, Any] | None:
    """The candidate against the committed baseline manifest: the same record ids, and which lines differ."""
    path = paths.path(PROFILES["baseline"]["manifest"])
    if not path.is_file():
        return None
    baseline = strict_json.loads(path.read_bytes())
    ids, base_ids = set(manifest["records"]), set(baseline["records"])
    return {"baseline_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "same_record_ids": ids == base_ids, "only_in_candidate": len(ids - base_ids),
            "only_in_baseline": len(base_ids - ids),
            "records_whose_line_differs": sum(1 for k in ids & base_ids if manifest["records"][k] != baseline["records"][k])}


def identities(paths: inputs.Paths = inputs.Paths(), profile: str = "baseline") -> dict[str, Any]:
    """Read-only audit for the governed training gate: the committed manifest of the profile reproduces from its
    inputs, and the identities of the kept train rows per task (as sentinel.sft.dataset computes them)."""
    blobs = render(paths, profile)
    committed = paths.path(PROFILES[profile]["manifest"]).read_bytes()
    if blobs["export_manifest.json"] != committed:
        raise CurationError("the curated v8.2 export does not reproduce its committed manifest")
    out: dict[str, Any] = {"manifest_sha256": hashlib.sha256(committed).hexdigest()}
    for task in ("detection", "semantic"):
        lines = [line for line in blobs["train.jsonl"].decode("utf-8").splitlines()
                 if json.loads(line)["task"] == task]
        out[f"remaining_{task}"] = len(lines)
        out[f"remaining_{task}_sha256"] = canonical_sha256([hashlib.sha256(l.encode("utf-8")).hexdigest() for l in lines])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v82.curate")
    parser.add_argument("command", choices=("build", "verify", "materialize"))
    parser.add_argument("--replace", action="store_true", help="build: replace a differing committed manifest")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="baseline")
    parser.add_argument("--root", type=Path, default=None, help=argparse.SUPPRESS)  # tests
    args = parser.parse_args(argv)
    paths = inputs.Paths() if args.root is None else inputs.Paths(root=args.root)
    spec = PROFILES[args.profile]
    try:
        blobs = render(paths, args.profile)
    except (inputs.InputError, CurationError, OSError) as exc:
        print(f"curated v8.2 export not built: {exc}", file=sys.stderr)
        return 2
    manifest, selection = paths.path(spec["manifest"]), paths.path(spec["selection"])
    same = (manifest.is_file() and manifest.read_bytes() == blobs["export_manifest.json"]
            and selection.is_file() and selection.read_bytes() == blobs["selection.json"])
    if args.command == "verify":
        print("curated v8.2 export reproduced byte for byte" if same else
              "the curated v8.2 export differs from its committed manifest or selection", file=sys.stdout if same else sys.stderr)
        return 0 if same else 1
    if args.command == "materialize" and not same:
        print("refused: the recomputed export differs from the committed manifest; nothing written", file=sys.stderr)
        return 1
    if args.command == "build" and manifest.is_file() and not same and not args.replace:
        print("refused: a committed curated manifest exists and differs; rebuild with --replace as a new decision",
              file=sys.stderr)
        return 1
    out = paths.path(spec["export_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "validation.jsonl"):
        (out / f".{name}.tmp").write_bytes(blobs[name])
        (out / f".{name}.tmp").replace(out / name)
    if args.command == "build":
        for path, name in ((manifest, "export_manifest.json"), (selection, "selection.json")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blobs[name])
    summary = json.loads(blobs["selection.json"])["summary"]
    print(json.dumps({"after": summary["after"], "excluded_records": summary["excluded_records"]}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
