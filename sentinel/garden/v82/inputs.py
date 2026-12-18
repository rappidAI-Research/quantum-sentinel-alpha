"""Inputs of the v8.2 integrity build, read strictly and normalized (no analysis here).

Every committed file and the private export are read as bytes, hashed (the digests go into manifest.json) and
parsed with `sentinel.strict_json` (duplicate keys and non-finite numbers are errors). Protected evaluation material
(cohorts, sealed commitments, holdout) is never read. Personal names in the approval files are not carried over:
the ledger records the decision's role ("owner"), license and date only.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from sentinel import strict_json
from sentinel.train.config import PROJECT_ROOT

EXPORT_FILES = ("train.jsonl", "validation.jsonl")


class InputError(RuntimeError):
    pass


@dataclass(frozen=True)
class Paths:
    """Where every input lives, relative to `root` (tests build the same layout in a temporary directory)."""

    root: Path = PROJECT_ROOT
    export_dir: str = "runs/garden_v81/export"
    export_manifest: str = "data/garden/v81/export_manifest.json"
    v8_families: str = "data/garden/v8/families.jsonl"
    v8_eval_families: str = "data/garden/v8/eval_families.json"
    v81_candidates: str = "data/garden/v81/intake/second_wave/candidates.json"
    v81_discovered: str = "data/garden/v81/intake/second_wave/discovered.json"
    v81_tier_a: str = "data/garden/v81/tier_a.json"
    approvals: str = "data/garden/approvals.yaml"
    approvals_v81: str = "data/garden/v81/approvals_v81.yaml"
    ai_review: str = "data/garden/v8/qa/review.jsonl"
    negatives_summary: str = "data/garden/v81/negatives_summary.json"
    quarantines: tuple[tuple[str, str, bool], ...] = (
        ("quarantine_v1", "data/garden/v81/quarantine_v1.json", True),               # owner-approved 2026-12-14
        ("quarantine_v1_multitask", "data/garden/v81/quarantine_v1_multitask.json", False))  # PROPOSED
    reviews_dir: str = "data/garden/v82/reviews"
    v6_manifest: str = "data/garden/seed_v6/manifest.jsonl"

    def path(self, relative: str) -> Path:
        return self.root / relative


@dataclass
class Row:
    """One physical line of the export."""

    split: str
    line: int
    sha256: str
    record: dict[str, Any] | None
    error: str | None = None


@dataclass
class Inputs:
    manifest: dict[str, Any]
    manifest_sha256: str
    files: dict[str, dict[str, Any]]          # export file -> {"sha256", "lines"}
    rows: list[Row]
    families: dict[str, dict[str, Any]]      # normalized register entry per family (see `_v8_family`, `_v81_family`)
    eval_families: list[str]
    ai_review: dict[str, dict[str, Any]]
    quarantines: list[dict[str, Any]]
    attestations: list[dict[str, Any]]
    not_in_export: dict[str, Any]
    v6_training: list[dict[str, Any]]        # E2's training-approved Garden v6 records (metadata only)
    digests: dict[str, str] = field(default_factory=dict)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class _Reader:
    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self.digests: dict[str, str] = {}

    def raw(self, relative: str, *, record: bool = True) -> bytes:
        path = self.paths.path(relative)
        if not path.is_file():
            raise InputError(f"{relative} is missing" + (" (materialize the private Beta-2 export with "
                                                         "`scripts/garden_v8_aws.sh v81-build`)" if "runs/" in relative else ""))
        data = path.read_bytes()
        if record:
            self.digests[relative] = _sha(data)
        return data

    def json(self, relative: str) -> Any:
        try:
            return strict_json.loads(self.raw(relative))
        except strict_json.StrictJSONError as exc:
            raise InputError(f"{relative}: {exc}") from exc

    def jsonl(self, relative: str) -> list[Any]:
        out = []
        for number, line in enumerate(self.raw(relative).decode("utf-8").splitlines(), 1):
            if line.strip():
                try:
                    out.append(strict_json.loads(line))
                except strict_json.StrictJSONError as exc:
                    raise InputError(f"{relative}:{number}: {exc}") from exc
        return out

    def yaml(self, relative: str) -> Any:
        return yaml.safe_load(self.raw(relative))


def _export(reader: _Reader) -> tuple[dict[str, Any], str, dict[str, dict[str, Any]], list[Row]]:
    paths = reader.paths
    manifest_raw = reader.raw(paths.export_manifest)
    try:
        manifest = strict_json.loads(manifest_raw)
    except strict_json.StrictJSONError as exc:
        raise InputError(f"{paths.export_manifest}: {exc}") from exc
    files, rows = {}, []
    for name in EXPORT_FILES:
        raw = reader.raw(f"{paths.export_dir}/{name}", record=False)  # its digest is the manifest's business
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InputError(f"{name} is not valid UTF-8 (byte {exc.start})") from exc
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        files[name] = {"sha256": _sha(raw), "lines": len(lines)}
        split = name.removesuffix(".jsonl")
        for number, line in enumerate(lines, 1):
            digest = _sha(line.encode("utf-8"))
            try:
                record = strict_json.loads(line)
                error = None if isinstance(record, dict) else "not a JSON object"
            except strict_json.StrictJSONError as exc:
                record, error = None, f"invalid JSON: {exc}"
            rows.append(Row(split, number, digest, record if error is None else None, error))
    return manifest, _sha(manifest_raw), files, rows


def _approvals(reader: _Reader) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for relative in (reader.paths.approvals, reader.paths.approvals_v81):
        for entry in reader.yaml(relative)["repositories"]:
            key = entry["repository_key"].lower()
            if key in out:
                raise InputError(f"{key} has a decision in more than one approval file")
            out[key] = {"decision": entry.get("decision"), "license": entry.get("license_spdx"),
                        "terms": entry.get("terms_status"), "redistribution": entry.get("redistribution_status"),
                        "license_file_bound": bool(entry.get("license_file_sha256")),
                        "decided_at": str(entry.get("reviewed_at")), "decided_by": "owner",
                        "file": Path(relative).name}
    return out


def _rights(repository: str, approvals: dict[str, dict[str, Any]], register_pool: str | None = None) -> dict[str, Any]:
    entry = approvals.get(repository.lower())
    approved = entry is not None and entry["decision"] == "approved_for_training"
    if register_pool is not None and (register_pool == "approved") != approved:
        status = "inconsistent"  # the family register and the approval file disagree
    else:
        status = "owner_approved" if approved else ("blocked" if entry and entry["decision"] == "blocked" else "not_approved")
    return {"status": status, **({k: entry[k] for k in ("license", "terms", "redistribution", "license_file_bound",
                                                          "decided_at", "decided_by", "file")} if entry else {})}


def _v8_family(f: dict[str, Any], approvals: dict[str, dict[str, Any]]) -> dict[str, Any]:
    verification = f.get("verification") or {}
    line_map = (f.get("rebuild") or {}).get("line_map") or {}
    return {
        "family_id": f["family_id"], "register": "garden-v8-families", "split": f["split"], "source": f["source"],
        "repository_key": f["repository_key"], "language": f["language"], "tier": f["tier"], "basis": f.get("basis"),
        "primary_cwe": f.get("primary_cwe"), "advisories": sorted(set(f.get("advisories") or [])),
        "aliases": sorted(set(f.get("advisories") or []) | set(f.get("cves") or [])),
        "fix_commits": sorted(f.get("fix_commits") or []), "fix_commit_recorded": True,
        "content_pinned": any(t.get("file_sha256") for t in line_map.get("targets") or []),
        "execution": {"kind": f.get("verification_kind"), "status": verification.get("status"),
                      "reason": verification.get("reason"), "origin": "garden-v8 register"},
        "rights": _rights(f["repository_key"], approvals, (f.get("rights") or {}).get("pool")),
    }


def _v81_family(candidate: dict[str, Any], discovered: dict[str, Any], tier_a: dict[str, dict[str, Any]],
                approvals: dict[str, dict[str, Any]]) -> dict[str, Any]:
    outcome = tier_a.get(candidate["family_id"])
    return {  # the committed intake list has no language or source per family: the records carry both
        "family_id": candidate["family_id"], "register": "garden-v81-intake", "split": "train",
        "source": None, "repository_key": discovered["repository_key"], "language": None,
        "tier": candidate["tier"], "basis": {"B": "deterministic_mechanism", "C": "advisory_localized_fix"}.get(candidate["tier"]),
        "primary_cwe": (discovered.get("cwes") or [None])[0], "advisories": [discovered["advisory"]],
        "aliases": sorted(set(discovered.get("aliases") or []) | {discovered["advisory"]}),
        # the committed candidate list names the advisory's fix commits; which one the build used is recorded
        # only in the private per-family register under runs/
        "fix_commits": sorted(discovered.get("commits") or []), "fix_commit_recorded": False, "content_pinned": False,
        "execution": ({"kind": "upstream_regression_test", "status": outcome["status"], "reason": outcome.get("reason"),
                       "origin": "garden-v81 tier_a.json (evidence only; the frozen export's tier is unchanged)"}
                      if outcome else {"kind": None, "status": "not_processed", "reason": None, "origin": None}),
        "rights": _rights(discovered["repository_key"], approvals),
    }


def load(paths: Paths = Paths()) -> Inputs:
    reader = _Reader(paths)
    manifest, manifest_sha, files, rows = _export(reader)
    approvals = _approvals(reader)
    families: dict[str, dict[str, Any]] = {}
    for f in reader.jsonl(paths.v8_families):
        families[f["family_id"]] = _v8_family(f, approvals)
    tier_a = {r["family_id"]: r for r in reader.json(paths.v81_tier_a)["rows"]}
    discovered = {c["candidate_id"]: c for c in reader.json(paths.v81_discovered)["candidates"]}
    candidates = reader.json(paths.v81_candidates)
    for c in candidates:
        if c.get("status") == "accepted":
            if c["family_id"] in families:
                raise InputError(f"{c['family_id']} is registered twice")
            families[c["family_id"]] = _v81_family(c, discovered[c["candidate_id"]], tier_a, approvals)
    ai_review = {}
    for r in reader.jsonl(paths.ai_review):
        ai_review[r["family_id"]] = {"verdict": r["verdict"], "reviewer": r["reviewer"],
                                     "reviewed_export_sha256": (r.get("reviewed_export") or {}).get("train_jsonl_sha256")}
    quarantines = []
    for name, relative, approved in paths.quarantines:
        raw = reader.raw(relative)
        doc = strict_json.loads(raw)
        quarantines.append({"name": name, "file": relative, "sha256": _sha(raw), "approved": approved,
                            "decision": doc.get("decision"), "train_sha256": doc.get("train_sha256"),
                            "groups": [sorted(g) for g in doc.get("expected_groups") or []]})
    attestations = []
    reviews = paths.path(paths.reviews_dir)
    for path in sorted(reviews.glob("*.json")) if reviews.is_dir() else []:
        attestations.append({"file": path.name, **reader.json(str(path.relative_to(paths.root)))})
    blocked = [k for k, v in approvals.items() if v["decision"] == "blocked"]
    rejected: dict[str, int] = {}
    for c in candidates:
        if c.get("status") != "accepted":
            key = f"{c.get('stage')}: {c.get('reason')}"
            rejected[key] = rejected.get(key, 0) + 1
    negatives = reader.json(paths.negatives_summary)
    v8_pending = sorted(f["family_id"] for f in reader.jsonl(paths.v8_families)
                        if (f.get("rights") or {}).get("pool") != "approved")
    not_in_export = {
        "v8_rights_pending_families": v8_pending,
        "owner_blocked_repositories": len(blocked),
        "intake_rejections_by_stage": dict(sorted(rejected.items())),
        "property_scoped_negatives_kept_apart": len(negatives.get("items") or []),
    }
    v6 = [r for r in reader.jsonl(paths.v6_manifest)
          if r.get("evaluation_role") == "training" and (r.get("governance") or {}).get("approval_status") == "training_approved"]
    eval_doc = reader.json(paths.v8_eval_families)
    return Inputs(manifest=manifest, manifest_sha256=manifest_sha, files=files, rows=rows, families=families,
                  eval_families=sorted(eval_doc["families"]), ai_review=ai_review, quarantines=quarantines,
                  attestations=attestations, not_in_export=not_in_export, v6_training=v6, digests=reader.digests)
