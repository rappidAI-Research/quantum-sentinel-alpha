"""Shared v8 rules: split buckets, pilot exclusion, Garden evaluation-role overlap and the run layout."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.split import load_split_policy, parse_time, repository_bucket

VERSION = "sentinel-garden-v8"
RUNS = PROJECT_ROOT / "runs" / "garden_v8"
DATA = PROJECT_ROOT / "data" / "garden" / "v8"
SPLIT_POLICY = PROJECT_ROOT / "configs" / "garden" / "split_policy.yaml"
PILOT_EXCLUSIONS = PROJECT_ROOT / "data" / "ess" / "pilot_v1" / "exclusions.json"
TRAINING_ROLE = "training"


@lru_cache(maxsize=1)
def split_settings():
    return load_split_policy(SPLIT_POLICY)


@lru_cache(maxsize=1)
def pilot() -> dict[str, set[str]]:
    data = json.loads(PILOT_EXCLUSIONS.read_text())
    return {k: set(v) for k, v in data.items() if isinstance(v, list)}


def bucket(repository_key: str) -> str:
    return repository_bucket(repository_key.lower(), split_settings())


def split_for(repository_key: str, fix_committed_at: str | None) -> str:
    """train / validation / holdout_reserved / temporal_quarantine, exactly as the Garden split policy."""
    b = bucket(repository_key)
    if b in {"train", "validation"} and fix_committed_at and parse_time(fix_committed_at) >= parse_time(
            split_settings().temporal_cutoff):
        return "temporal_quarantine"
    return b


def pilot_excluded(cve: str | None, repository_key: str, commits: set[str] | frozenset = frozenset()) -> bool:
    p = pilot()
    return bool((cve and cve in p["cves"]) or repository_key.lower() in p["repositories"]
                or commits & p["fix_commits"])


# Garden v1-v5 manifests carry the split ("train") where v6 carries the evaluation role ("training")
TRAINING_ROLES = {"training", "train"}
# the non-protected evaluation side of the validation bucket (calibration and development cohorts)
VALIDATION_ROLES = {"validation", "development", "retired_development"}


def eval_role_overlap(index: dict[str, Any], identifiers: dict[str, set[str]], split: str = "train") -> list[str]:
    """Garden record roles that conflict with using a family in `split` (identifiers only).

    A training family may share identifiers only with training records. A v8 validation family may share them
    only with the validation bucket's own cohorts; training records would contaminate it and protected roles
    (final test, holdouts, quarantine, external benchmarks) are never touched.
    """
    roles = set()
    for kind, values in identifiers.items():
        table = index["records"].get(kind, {})
        for value in values:
            roles |= {role for role, _ in table.get(value, ())}
    allowed = TRAINING_ROLES if split == "train" else VALIDATION_ROLES
    return sorted(roles - allowed)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
