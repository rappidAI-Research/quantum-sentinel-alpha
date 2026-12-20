"""Approval gates of the SFT pipeline. They add to the project's existing gates and never replace them.

- Training or evaluating the real, pinned foundation needs the owner's separate GPU approval
  (`SENTINEL_SFT_TRAIN_APPROVED=1`, `SENTINEL_SFT_EVAL_APPROVED=1`). Tests inject a small CPU model and
  never load the foundation.
- A governed dataset additionally needs its own approvals, whatever model is used. Governance is decided by
  content: a dataset containing any record of the committed Garden v8 or v8.1 exports (by line hash) trains only
  through the frozen Beta-2 manifest itself, a copy or subset is refused. Garden v8.1 Beta-2 then needs:
  - its training approval `GARDEN_V81_TRAIN_APPROVED=1`;
  - its exclusion file, pinned per task selection and re-verified against the private export with the same kept
    rows: the owner-approved quarantine v1 for `detection` (`sentinel.garden.v81.quarantine`); for
    `[detection, semantic]` the proposed extension to the six semantic siblings
    (`sentinel.garden.v81.quarantine_multitask`), which the binding sign-off below approves;
  - and `SENTINEL_SFT_DATA_BINDING` set to this run's data binding. That is the explicit sign-off of the
    new data binding that docs/GARDEN_V81_FINAL_QA.md requires before a post-quarantine run; no file in
    the repository grants it.
  The curated Garden v8.2 export (docs/GARDEN_V82.md) is governed the same way: `GARDEN_V82_TRAIN_APPROVED=1`, no
  exclusion file (its exclusions are applied by its build), a fresh `sentinel.garden.v82.curate.identities` audit
  that reproduces the committed manifest from the frozen Beta-2 export with the same kept rows per task, and the
  binding sign-off.
- Protected evaluation data is never a training source: manifests or data directories inside the v8.1 cohort
  and v8 evaluation trees are refused (paths resolved, so `./` or absolute spellings do not pass).
- Other data sources are not detected here; their rights review precedes the owner's GPU approval.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from sentinel.sft.config import SFTConfig
from sentinel.sft.dataset import Dataset

TRAIN_APPROVAL = "SENTINEL_SFT_TRAIN_APPROVED"
EVAL_APPROVAL = "SENTINEL_SFT_EVAL_APPROVED"
BINDING_APPROVAL = "SENTINEL_SFT_DATA_BINDING"
PROTECTED_DIRECTORIES = ("data/garden/v81/cohorts", "data/garden/v81/cohorts_v2", "runs/garden_v81/cohorts",
                         "runs/garden_v81/cohorts_v2", "runs/garden_v8/eval")
GARDEN_MANIFESTS = ("data/garden/v8/export_manifest.json", "data/garden/v81/export_manifest.json")
# the curated v8.2 exports rewrite `tier` and/or `pair_id` of some records, so their own line hashes count too (when
# built): the baseline (rules garden-v82-curation-1) and the candidate r2 (garden-v82-curation-2, record tiers kept)
OPTIONAL_GARDEN_MANIFESTS = ("data/garden/v82/export_manifest.json", "data/garden/v82/r2/export_manifest.json",
                             # expansion candidate X1: review-area records, never governed, so never trainable here
                             "data/garden/x1/review_manifest.json",
                             # detection + repair: its patch lines are new Garden content; r3 its detection base
                             "data/garden/v82/dr/export_manifest.json", "data/garden/v82/r3/export_manifest.json",
                             "data/garden/v82/r4/export_manifest.json", "data/garden/v82/r5/export_manifest.json")


class ApprovalRequired(PermissionError):
    pass


def _v82_manifests() -> dict[str, str]:
    """sha256 of each committed curated v8.2 manifest -> its curation profile."""
    from sentinel.garden.v82 import curate
    from sentinel.train.config import PROJECT_ROOT

    out: dict[str, str] = {}
    for profile, spec in curate.PROFILES.items():
        if not spec.get("governed", True):  # r3 trains only through the detection + repair export and its approval
            continue
        path = PROJECT_ROOT / spec["manifest"]
        if path.is_file():
            out[hashlib.sha256(path.read_bytes()).hexdigest()] = profile
    return out


def _detection_repair() -> dict[str, dict[str, Any]]:
    """The v8.2 detection + repair export (E2's two tasks), governed like the curated export it is derived from."""
    from sentinel.garden.v82 import detection_repair
    from sentinel.train.config import PROJECT_ROOT

    path = PROJECT_ROOT / detection_repair.MANIFEST
    if not path.is_file():
        return {}
    return {hashlib.sha256(path.read_bytes()).hexdigest(): {
        # its own approval: the owner's v8.2 approval covered the curated export, not the repair records derived here
        "name": "Garden v8.2 detection+repair", "approval": "GARDEN_V82_REPAIR_TRAIN_APPROVED", "variants": {
            ("detection", "patch"): {"exclusions_sha256": None, "audit": detection_repair.identities,
                                     "identities": {"detection": "remaining_detection_sha256",
                                                    "patch": "remaining_patch_sha256"}}}}}


def _governed() -> dict[str, dict[str, Any]]:
    """Per governed manifest: its approval and, per task selection, the exclusion file and its read-only audit."""
    from sentinel.garden.v81 import membership, quarantine, quarantine_multitask
    from sentinel.garden.v82 import curate

    both = {"detection": "remaining_detection_sha256", "semantic": "remaining_semantic_sha256"}

    def curated_variant(profile: str, identities: dict[str, str]) -> dict[str, Any]:
        return {"exclusions_sha256": None, "audit": lambda: curate.identities(profile=profile), "identities": identities}

    curated = {**_detection_repair(), **{sha: {
        "name": "Garden v8.2 curated" + ("" if profile == "baseline" else f" {profile}"),
        "approval": "GARDEN_V82_TRAIN_APPROVED", "variants": {
            ("detection",): curated_variant(profile, {"detection": both["detection"]}),
            ("detection", "semantic"): curated_variant(profile, both)}} for sha, profile in _v82_manifests().items()}}
    return {**curated, membership.BETA2: {"name": "Garden v8.1 Beta-2", "approval": "GARDEN_V81_TRAIN_APPROVED", "variants": {
        ("detection",): {"exclusions_sha256": quarantine.PIN, "audit": quarantine.audit,
                         "identities": {"detection": "remaining_detection_sha256"}},
        ("detection", "semantic"): {"exclusions_sha256": quarantine_multitask.PIN, "audit": quarantine_multitask.audit,
                                    "identities": {"detection": "remaining_detection_sha256",
                                                   "semantic": "remaining_semantic_sha256"}}}}}


def refuse_protected(config: SFTConfig, root: Path | None = None) -> None:
    from sentinel.train.config import PROJECT_ROOT

    root = (root or PROJECT_ROOT).resolve()
    protected = [root / p for p in PROTECTED_DIRECTORIES]
    for value in (config.data.manifest, config.data.directory):
        path = Path(value) if Path(value).is_absolute() else root / value
        resolved = path.resolve()
        if any(resolved == p or resolved.is_relative_to(p) for p in protected):
            raise ApprovalRequired("evaluation cohorts and evaluation items are never training data")


def garden_record_hashes(root: Path | None = None) -> set[str]:
    from sentinel.train.config import PROJECT_ROOT

    out: set[str] = set()
    for name in GARDEN_MANIFESTS + OPTIONAL_GARDEN_MANIFESTS:
        path = (root or PROJECT_ROOT) / name
        if name in OPTIONAL_GARDEN_MANIFESTS and not path.is_file():
            continue
        out |= set(json.loads(path.read_text(encoding="utf-8"))["records"].values())
    return out


def authorize_training(config: SFTConfig, dataset: Dataset, *, real_foundation: bool,
                       environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Raise ApprovalRequired unless every applicable approval is present; return what was checked."""
    env = os.environ if environ is None else environ
    refuse_protected(config)
    checked: dict[str, Any] = {"real_foundation": real_foundation}
    from sentinel.garden.v81 import membership

    garden = garden_record_hashes()
    if dataset.manifest_sha256 not in {membership.BETA2, *_governed()} and any(
            e.record_sha256 in garden for e in dataset.train + dataset.validation):
        raise ApprovalRequired("Garden export records train only through a governed manifest (Beta-2 or the curated "
                               "v8.2 exports) and its approvals")
    if real_foundation and env.get(TRAIN_APPROVAL) != "1":
        raise ApprovalRequired(f"training the pinned foundation needs the owner's GPU approval ({TRAIN_APPROVAL}=1)")
    governed = _governed().get(dataset.manifest_sha256)
    if governed is not None:
        if env.get(governed["approval"]) != "1":
            raise ApprovalRequired(f"{governed['name']} needs its training approval ({governed['approval']}=1)")
        variant = governed["variants"].get(config.tasks if config.data.task is not None else ())
        if variant is None:
            allowed = " or ".join(f"`{list(v) if len(v) > 1 else v[0]}`" for v in governed["variants"])
            raise ApprovalRequired(f"{governed['name']} trains {allowed}, nothing else")
        if dataset.exclusions_sha256 != variant["exclusions_sha256"]:
            if variant["exclusions_sha256"] is None:
                raise ApprovalRequired(f"{governed['name']} trains without an exclusion file: its build applies every "
                                       "exclusion")
            raise ApprovalRequired(f"{governed['name']} with tasks {list(config.tasks)} trains only with its exclusion "
                                   f"file (pinned {variant['exclusions_sha256'][:12]}…)")
        audit = variant["audit"]()
        if any(audit[key] != dataset.identity(task) for task, key in variant["identities"].items()):
            raise ApprovalRequired("the kept training rows differ from the audited quarantine result")
        if env.get(BINDING_APPROVAL) != dataset.binding_sha256:
            raise ApprovalRequired(f"the owner has not signed off this data binding ({BINDING_APPROVAL}="
                                   f"{dataset.binding_sha256})")
        checked.update(governed_dataset=governed["name"], quarantine=audit)
    checked["data_binding_sha256"] = dataset.binding_sha256
    return checked


def required_approvals(config: SFTConfig, dataset: Dataset, *, real_foundation: bool) -> dict[str, str]:
    """The owner's approvals this training run needs, as environment variable -> required value (for preflight,
    which reports them as present or missing and never sets them)."""
    needed = {TRAIN_APPROVAL: "1"} if real_foundation else {}
    governed = _governed().get(dataset.manifest_sha256)
    if governed is not None:
        needed.update({governed["approval"]: "1", BINDING_APPROVAL: dataset.binding_sha256})
    return needed


def authorize_evaluation(*, real_foundation: bool, environ: dict[str, str] | None = None) -> None:
    env = os.environ if environ is None else environ
    if real_foundation and env.get(EVAL_APPROVAL) != "1":
        raise ApprovalRequired(f"evaluating the pinned foundation needs the owner's GPU approval ({EVAL_APPROVAL}=1)")
