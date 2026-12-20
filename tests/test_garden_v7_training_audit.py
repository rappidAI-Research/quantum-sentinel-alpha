"""Synthetic CPU regressions for the v7 runtime/config readiness boundary."""
from dataclasses import replace
import hashlib

import pytest

from sentinel.train.data import GovernanceError
from sentinel.train.semantic import verify_readiness
from tests.test_garden_v7_training import governed, semantic_readiness  # noqa: F401


@pytest.mark.parametrize("field,value", [
    ("num_epochs", 1),
    ("learning_rate", 0.01),
    ("max_steps", 1),
    ("seed", 2),
    ("gradient_accumulation_steps", 8),
    ("num_epochs", 2.0),
    ("gradient_accumulation_steps", 16.0),
    ("seed", 1234.0),
])
def test_readiness_rejects_runtime_training_changes_with_stale_file_hash(semantic_readiness, field, value):
    configs, views, _, path, _, _ = semantic_readiness
    frozen = configs["candidate"]
    changed = replace(frozen, training=replace(frozen.training, **{field: value}))
    assert changed.sha256 == frozen.sha256
    with pytest.raises(GovernanceError, match="exact preflight-bound semantic configuration"):
        verify_readiness(changed, views[1], path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_readiness_accepts_equivalent_runtime_config(semantic_readiness):
    configs, views, _, path, _, _ = semantic_readiness
    frozen = configs["candidate"]
    equivalent = replace(frozen, training=replace(frozen.training))
    result = verify_readiness(equivalent, views[1], path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert result.readiness_sha256
