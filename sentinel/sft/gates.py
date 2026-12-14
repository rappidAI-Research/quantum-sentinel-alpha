"""Approval gates of the SFT pipeline. They add to the project's existing gates and never replace them.

- Training or evaluating the real, pinned foundation needs the owner's separate GPU approval
  (`SENTINEL_SFT_TRAIN_APPROVED=1`, `SENTINEL_SFT_EVAL_APPROVED=1`). Tests inject a small CPU model and
  never load the foundation.
- A governed dataset additionally needs its own approvals, whatever model is used. Governance is decided by
  content: a dataset containing any record of the committed Garden v8 or v8.1 exports (by line hash) trains only
  through the frozen Beta-2 manifest itself, a copy or subset is refused. Garden v8.1 Beta-2 then needs:
  - its training approval `GARDEN_V81_TRAIN_APPROVED=1`;
  - the owner-approved quarantine v1 as the exclusion file (pinned digest), re-verified by
    `sentinel.garden.v81.quarantine` against the private export, with the same kept rows;
  - and `SENTINEL_SFT_DATA_BINDING` set to this run's data binding. That is the explicit sign-off of the
    new data binding that docs/GARDEN_V81_FINAL_QA.md requires before a post-quarantine run; no file in
    the repository grants it.
- Protected evaluation data is never a training source: manifests or data directories inside the v8.1 cohort
  and v8 evaluation trees are refused (paths resolved, so `./` or absolute spellings do not pass).
- Other data sources are not detected here; their rights review precedes the owner's GPU approval.
"""

from __future__ import annotations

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


class ApprovalRequired(PermissionError):
    pass


def _governed() -> dict[str, dict[str, Any]]:
    from sentinel.garden.v81 import membership, quarantine

    return {membership.BETA2: {"name": "Garden v8.1 Beta-2", "approval": "GARDEN_V81_TRAIN_APPROVED",
                               "exclusions_sha256": quarantine.PIN, "audit": quarantine.audit}}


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
    for name in GARDEN_MANIFESTS:
        out |= set(json.loads(((root or PROJECT_ROOT) / name).read_text(encoding="utf-8"))["records"].values())
    return out


def authorize_training(config: SFTConfig, dataset: Dataset, *, real_foundation: bool,
                       environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Raise ApprovalRequired unless every applicable approval is present; return what was checked."""
    env = os.environ if environ is None else environ
    refuse_protected(config)
    checked: dict[str, Any] = {"real_foundation": real_foundation}
    from sentinel.garden.v81 import membership

    garden = garden_record_hashes()
    if dataset.manifest_sha256 != membership.BETA2 and any(
            e.record_sha256 in garden for e in dataset.train + dataset.validation):
        raise ApprovalRequired("Garden export records train only through the frozen Beta-2 manifest and its approvals")
    if real_foundation and env.get(TRAIN_APPROVAL) != "1":
        raise ApprovalRequired(f"training the pinned foundation needs the owner's GPU approval ({TRAIN_APPROVAL}=1)")
    governed = _governed().get(dataset.manifest_sha256)
    if governed is not None:
        if env.get(governed["approval"]) != "1":
            raise ApprovalRequired(f"{governed['name']} needs its training approval ({governed['approval']}=1)")
        if dataset.exclusions_sha256 != governed["exclusions_sha256"]:
            raise ApprovalRequired(f"{governed['name']} trains only with its owner-approved exclusion file")
        audit = governed["audit"]()
        if config.data.task != "detection" or audit["remaining_detection_sha256"] != dataset.train_identity_sha256:
            raise ApprovalRequired("the kept training rows differ from the audited quarantine result")
        if env.get(BINDING_APPROVAL) != dataset.binding_sha256:
            raise ApprovalRequired(f"the owner has not signed off this data binding ({BINDING_APPROVAL}="
                                   f"{dataset.binding_sha256})")
        checked.update(governed_dataset=governed["name"], quarantine=audit)
    checked["data_binding_sha256"] = dataset.binding_sha256
    return checked


def authorize_evaluation(*, real_foundation: bool, environ: dict[str, str] | None = None) -> None:
    env = os.environ if environ is None else environ
    if real_foundation and env.get(EVAL_APPROVAL) != "1":
        raise ApprovalRequired(f"evaluating the pinned foundation needs the owner's GPU approval ({EVAL_APPROVAL}=1)")
