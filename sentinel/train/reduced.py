"""The owner-approved, pair-closed cohort for the matched DSO1 G1 experiment."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from sentinel.eval import g1_contract
from sentinel.eval.preflight import refuse_protected
from sentinel.garden import g1_regions, supervision
from sentinel.train.config import PROJECT_ROOT, TrainConfig, load_train_config
from sentinel.train.data import GovernanceError, TrainingData, _apply_regions, complete_pairs, load_training_data

ROOT = PROJECT_ROOT / "runs/eval/dso1/g1-reduced-v1"
MANIFEST = ROOT / "exclusions.json"
READINESS = ROOT / "readiness.json"
SEEDS = (1234, 2)
GARDEN = PROJECT_ROOT / "configs/garden/seed_v6.yaml"
UNRESOLVED = {
    "deletion-only or no visible changed lines": 8,
    "no approved vulnerable sibling": 21,
    "no visible changed code lines after excluding noise": 2,
}
COUNTS = {"train": {"detection": 1983, "patch": 724}, "validation": {"detection": 146, "patch": 58}}
SCHEDULE = {"steps_per_epoch": 170, "total_steps": 340}


def config_for(arm: str, seed: int) -> TrainConfig:
    if arm not in ("e2", "g1") or seed not in SEEDS:
        raise ValueError(f"unknown reduced arm {arm} seed {seed}")
    return load_train_config(PROJECT_ROOT / f"configs/train/qlora_ornith15_9b_dso1_g1_reduced_{arm}_seed{seed}.yaml")


def build_cohort(base: TrainingData) -> tuple[TrainingData, dict[str, Any]]:
    """Derive a deterministic exclusion ledger and the shared decision-first training view."""
    bundle = base.verified_records
    if (bundle is None or base.sha256 != g1_regions.BASE_DATA_SHA256
            or bundle.manifest_sha256 != g1_regions.BASE_MANIFEST_SHA256
            or base.tasks != ("detection", "patch") or base.supervision_layer or base.cohort):
        raise GovernanceError("the reduced cohort requires the complete verified Garden v6 baseline")
    _, unresolved, _ = g1_regions.derive_regions(bundle.train, bundle.manifest, {}, diagnostic=True)
    _, invalid_validation, _ = g1_regions.derive_regions(bundle.validation, bundle.manifest, {}, diagnostic=True)
    if Counter(unresolved.values()) != UNRESOLVED or invalid_validation:
        raise GovernanceError("region audit differs from the owner-approved training exclusions or has unresolved validation")
    by_id = {row["record_id"]: row for row in bundle.train}
    if any(by_id[rid]["kind"] != "post_fix" or by_id[rid]["target"]["decision"] != "no_finding" for rid in unresolved):
        raise GovernanceError("all direct exclusions must be unresolved training negatives")

    pairs = defaultdict(list)
    for row in bundle.train:
        if row.get("pair_id"):
            pairs[row["pair_id"]].append(row)
    partners = {}
    for rid in sorted(unresolved):
        siblings = [row for row in pairs.get(by_id[rid].get("pair_id"), []) if row["record_id"] != rid]
        if siblings:
            if len(siblings) != 1 or siblings[0]["kind"] != "vulnerable":
                raise GovernanceError(f"unapproved exclusion closure for training pair of {rid}")
            partners[siblings[0]["record_id"]] = rid
    excluded = set(unresolved) | partners.keys()
    retained = [row for row in bundle.train if row["record_id"] not in excluded]
    train = [sample for sample in base.train if sample["record_id"] not in excluded]
    omitted = [sample for sample in base.train if sample["record_id"] in excluded]
    if {sample["record_id"] for sample in omitted if sample["task"] == "patch"} != set(partners):
        raise GovernanceError("excluded patch examples differ from the approved pairs")
    counts = {"train": dict(Counter(sample["task"] for sample in train)),
              "validation": dict(Counter(sample["task"] for sample in base.validation))}
    if counts != COUNTS:
        raise GovernanceError(f"reduced sample counts differ from the approved experiment: {counts}")

    removed_samples: dict[str, list[dict[str, str]]] = {rid: [] for rid in excluded}
    for example in omitted:
        removed_samples[example["record_id"]].append({"task": example["task"], "sha256": supervision.canonical_sha256(example)})
    exclusions = []
    for rid in sorted(excluded):
        row = bundle.manifest[rid]
        exclusions.append({
            "record_id": rid, "pair_id": row.get("pair_id"), "reason": unresolved.get(rid, "paired_with_excluded_negative"),
            **({"trigger_record_id": partners[rid]} if rid in partners else {}),
            **{key: row["supervision"][key] for key in ("input_sha256", "target_sha256")},
            "removed_samples": removed_samples[rid],
        })
    document = {
        "version": g1_contract.REDUCED_COHORT, "base_data_sha256": base.sha256, "manifest_sha256": bundle.manifest_sha256,
        "validation_export_sha256": bundle.validation_export_sha256, "exclusions": exclusions, "sample_counts": counts,
        "ordered_training_samples_sha256": supervision.canonical_sha256([(sample["task"], sample["record_id"]) for sample in train]),
        "e2_training_sha256": supervision.canonical_sha256(train),
        "e2_validation_sha256": supervision.canonical_sha256(base.validation),
    }
    provenance = {key: value for key, value in document.items() if key != "exclusions"}
    provenance["exclusion_manifest_sha256"] = supervision.canonical_sha256(document)
    return replace(
        base, train=train, sha256=supervision.canonical_sha256(provenance), cohort=provenance,
        pairs={**complete_pairs(retained), **complete_pairs(bundle.validation)}, examples_by_task=counts,
        record_ids=tuple(sorted(row["record_id"] for row in retained + bundle.validation)),
        repositories=len({row["provenance"]["repository_key"] for row in retained + bundle.validation}),
        verified_records=replace(bundle, train=retained),
    ), document


def verify_manifest(path: Path, expected: dict[str, Any]) -> None:
    refuse_protected(path, [])
    actual = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=g1_contract.unique_fields)
    if actual != expected:
        raise GovernanceError("frozen reduced-cohort exclusion manifest differs from the verified derivation")


def load_matched_views(path: Path) -> tuple[TrainingData, TrainingData]:
    base = load_training_data(GARDEN, tasks=("detection", "patch"), retain_records=True)
    control, document = build_cohort(base)
    verify_manifest(path, document)
    candidate = _apply_regions(control, control.verified_records, None)
    return control, candidate
