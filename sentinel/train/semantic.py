"""CPU-only, prospective matched semantic-target views. Preview is not training approval."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from sentinel.eval.prompt import PROMPT_VERSION
from sentinel.eval.v7_contract import MAX_NEW_TOKENS
from sentinel.garden import supervision
from sentinel.garden.v7_semantics import safe_local_path
from sentinel.train.config import SEMANTIC_LAYER, TrainConfig
from sentinel.train.data import GovernanceError, TrainingData


def apply_semantic_layer(data: TrainingData, sidecar: dict[str, Any], ledger: dict[str, Any], arm: str) -> TrainingData:
    from sentinel.garden.v7_semantics import validate_sidecar
    from sentinel.garden.v7_review import reviewed_rows, validate_ledger

    if arm not in {"control", "candidate"} or data.supervision_layer is not None or data.cohort is not None:
        raise GovernanceError("semantic views require an original E2 base and an explicit arm")
    if data.verified_records is None:
        raise GovernanceError("semantic views require governance-verified original records")
    validate_sidecar(sidecar, data.verified_records, data.sha256)
    validate_ledger(ledger, sidecar)
    reviews = reviewed_rows(sidecar, ledger)
    original = {r["record_id"]: r for r in data.verified_records.train}
    reasons = {}
    eligible = set()
    for rid in original:
        review = reviews.get(rid, {})
        flags = review.get("eligibility", {})
        if flags.get("semantic_training") is True and flags.get("control_training") is True:
            evidence = review.get("evidence")
            if not isinstance(evidence, str) or not evidence.strip():
                raise GovernanceError(f"{rid}: reviewed semantic evidence is empty")
            eligible.add(rid)
        else:
            reasons[rid] = "semantic_review_not_eligible"
    # Pair closure is based only on reviewed eligibility, never model outcomes.
    pairs: dict[str, set[str]] = {}
    for rid, pair in data.pairs.items():
        if rid in original:
            pairs.setdefault(pair, set()).add(rid)
    for members in pairs.values():
        if not members <= eligible:
            for rid in members:
                eligible.discard(rid)
                reasons[rid] = "pair_member_not_semantically_eligible"
    manifest = {
        "version": "garden-v7-matched-preview-v1", "base_data_sha256": data.sha256,
        "manifest_sha256": data.verified_records.manifest_sha256,
        "sidecar_sha256": supervision.canonical_sha256(sidecar),
        "review_sha256": supervision.canonical_sha256(ledger),
        "selected_train_record_ids": sorted(eligible),
        "excluded_train_records": [{"record_id": rid, "reason": reasons[rid]} for rid in sorted(set(original) - eligible)],
        "validation_policy": "all original validation examples and targets unchanged",
        "selection_policy": "qualified review eligibility with complete original pair closure; no model outcomes",
    }
    train = []
    for example in data.train:
        if example["record_id"] not in eligible:
            continue
        changed = copy.deepcopy(example)
        if arm == "candidate" and example["task"] == "detection":
            payload = json.loads(changed["messages"][-1]["content"])
            payload["evidence"] = reviews[example["record_id"]]["evidence"]
            changed["messages"][-1]["content"] = json.dumps(payload, ensure_ascii=False)
        train.append(changed)
    manifest["selected_train_tasks"] = [{"record_id": e["record_id"], "task": e["task"]} for e in train]
    layer = {"layer": SEMANTIC_LAYER, "prompt_version": PROMPT_VERSION, "arm": arm,
             "base_data_sha256": data.sha256, "manifest_sha256": data.verified_records.manifest_sha256,
             "sidecar_sha256": manifest["sidecar_sha256"], "review_sha256": manifest["review_sha256"],
             "cohort_sha256": supervision.canonical_sha256(manifest), "cohort_manifest": manifest,
             "status": "preview_requires_explicit_activation"}
    validation = copy.deepcopy(data.validation)
    retained = eligible | {e["record_id"] for e in validation}
    return replace(data, train=train, validation=validation,
                   record_ids=tuple(sorted(retained)),
                   repositories=len({r["provenance"]["repository_key"] for r in data.verified_records.train + data.verified_records.validation if r["record_id"] in retained}),
                   pairs={rid: pair for rid, pair in data.pairs.items() if rid in retained},
                   examples_by_task={split: {task: sum(e["task"] == task for e in rows) for task in data.tasks}
                                     for split, rows in (("train", train), ("validation", validation))},
                   sha256=supervision.canonical_sha256({"layer": layer, "tasks": data.tasks, "train": train, "validation": validation}),
                   supervision_layer=layer)


def activation_bindings(config: TrainConfig, data: TrainingData) -> dict[str, Any]:
    layer = data.supervision_layer or {}
    if layer.get("layer") != SEMANTIC_LAYER or config.data.semantic_arm != layer.get("arm"):
        raise GovernanceError("semantic activation configuration/arm mismatch")
    if not data.readiness_sha256 or not data.encoding_digests:
        raise GovernanceError("semantic activation requires the verified CPU readiness receipt")
    return {"config_sha256": config.sha256, "data_sha256": data.sha256,
            "readiness_sha256": data.readiness_sha256,
            "protocol_sha256": config.data.semantic_protocol_sha256,
            "objective_sha256": supervision.canonical_sha256(config.objective.as_dict()),
            **{key: layer[key] for key in ("arm", "base_data_sha256", "manifest_sha256", "sidecar_sha256", "review_sha256", "cohort_sha256")}}


def require_activation(config: TrainConfig, data: TrainingData, path: Path | None, expected_sha256: str | None) -> str:
    from sentinel.garden.v7_review import validate_activation_receipt

    if path is None or expected_sha256 is None:
        raise GovernanceError("Garden v7 training is disabled without an explicit immutable activation receipt")
    path = safe_local_path(path)
    if path.is_symlink() or not path.is_file():
        raise GovernanceError("activation receipt must be a regular immutable file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise GovernanceError("activation receipt bytes differ from the supplied SHA256")
    if not data.train:
        raise GovernanceError("semantic preview has no eligible training examples")
    return validate_activation_receipt(json.loads(raw), activation_bindings(config, data))


READINESS_VERSION = "garden-v7-readiness-v1"
SEQUENCE_TOKEN_LIMIT = 4096
TARGET_TOKEN_LIMIT = MAX_NEW_TOKENS


def token_budget(example: Any, sequence_limit: int = SEQUENCE_TOKEN_LIMIT) -> dict[str, Any]:
    """Exact inference-target budget, including the terminal native EOT token.

    Counting only the full training sequence misses answers that cannot fit the
    protocol's frozen generation cap. Never truncate or silently discard them.
    """
    lengths = {"prompt_tokens": example.prompt_tokens,
               "reply_tokens": len(example.input_ids) - example.prompt_tokens,
               "total_tokens": len(example.input_ids)}
    limits = {"reply_tokens": TARGET_TOKEN_LIMIT, "total_tokens": sequence_limit}
    return {**lengths, "violations": [key for key, limit in limits.items() if lengths[key] > limit]}


READINESS_CHECKS = {
    "clean_code_identity", "input_path_boundaries", "governed_original_v6", "pinned_tokenizer",
    "visible_fact_extraction", "isolated_parser_readiness", "semantic_sidecar", "semantic_review_ledger",
    "original_tokens_masks_and_parsers", "matched_cohort_preview", "reviewed_semantic_tokens", "prospective_protocol_binding",
}


def _frozen_base(data: TrainingData) -> None:
    from sentinel.garden import g1_regions

    layer = data.supervision_layer or {}
    if (layer.get("base_data_sha256") != g1_regions.BASE_DATA_SHA256
            or layer.get("manifest_sha256") != g1_regions.BASE_MANIFEST_SHA256):
        raise GovernanceError("semantic training requires the frozen original E2 data and manifest")


def readiness_view_binding(data: TrainingData, tokenizer: Any, decision_group_share: float = .2,
                           stop_ids: list[int] | None = None) -> dict[str, Any]:
    from sentinel.train.config import NORMALIZED_OBJECTIVE, ObjectiveSettings
    from sentinel.train.data import encode_all, encoding_sha256
    from sentinel.train.field_objective import audit

    _frozen_base(data)
    if not data.train:
        raise GovernanceError("readiness requires a nonempty qualified semantic cohort")
    layer = data.supervision_layer or {}
    digests = {}
    for split, examples in (("train", data.train), ("validation", data.validation)):
        encoded, dropped = encode_all(tokenizer, examples, SEQUENCE_TOKEN_LIMIT, "<|im_end|>", normalized=True)
        if dropped:
            raise GovernanceError("semantic readiness refuses overlength examples")
        if any(token_budget(example)["violations"] for example in encoded):
            raise GovernanceError("semantic readiness target exceeds the frozen 1024-token generation budget")
        if stop_ids is not None:
            for example in encoded:
                reply = example.input_ids[example.prompt_tokens:]
                if not stop_ids or not reply or reply[-1] != stop_ids[0] or set(reply[:-1]).intersection(stop_ids):
                    raise GovernanceError("semantic readiness target violates the pinned native stop contract")
        audit(encoded, decision_group_share)
        digests[split] = encoding_sha256(encoded)
    return {"data_sha256": data.sha256,
            **{key: layer[key] for key in ("arm", "base_data_sha256", "manifest_sha256", "sidecar_sha256", "review_sha256", "cohort_sha256")},
            "objective_sha256": supervision.canonical_sha256(ObjectiveSettings(normalization=NORMALIZED_OBJECTIVE, decision_group_share=decision_group_share).as_dict()),
            "token_limits": {"reply_tokens": TARGET_TOKEN_LIMIT, "total_tokens": SEQUENCE_TOKEN_LIMIT},
            "encoding_digests": digests, "train_examples": len(data.train), "validation_examples": len(data.validation)}


def _check_cpu_report(report: dict[str, Any]) -> None:
    if (not isinstance(report, dict) or report.get("version") != "garden-v7-cpu-preflight-v1"
            or report.get("technical_blockers") != [] or report.get("code", {}).get("dirty") is not False
            or any(report.get("checks", {}).get(key, {}).get("status") != "verified" for key in READINESS_CHECKS)):
        raise GovernanceError("semantic training requires the complete successful CPU preflight")


def _semantic_configs() -> dict[str, TrainConfig]:
    from sentinel.train.config import PROJECT_ROOT, load_train_config

    return {arm: load_train_config(safe_local_path(PROJECT_ROOT / f"configs/train/qlora_ornith15_9b_v7_semantic_{arm}.yaml"))
            for arm in ("control", "candidate")}


def build_readiness(views: tuple[TrainingData, TrainingData], tokenizer: Any, tokenizer_identity: dict[str, Any],
                    cpu_report: dict[str, Any]) -> dict[str, Any]:
    """Produce technical evidence only. Never creates or implies an owner activation."""
    _check_cpu_report(cpu_report)
    configs = _semantic_configs()
    if configs["control"].objective != configs["candidate"].objective:
        raise GovernanceError("matched semantic configurations use different objectives")
    arms = {}
    for arm, view in zip(("control", "candidate"), views, strict=True):
        if (view.supervision_layer or {}).get("arm") != arm:
            raise GovernanceError("readiness views must be control then candidate")
        arms[arm] = {**readiness_view_binding(view, tokenizer, configs[arm].objective.decision_group_share, tokenizer_identity["stop_ids"]),
                     "config_sha256": configs[arm].sha256}
    if arms["control"]["cohort_sha256"] != arms["candidate"]["cohort_sha256"]:
        raise GovernanceError("readiness requires exactly matched arms")
    protocol = cpu_report.get("evidence", {}).get("prospective_protocol_sha256")
    if any(config.data.semantic_protocol_sha256 != protocol for config in configs.values()):
        raise GovernanceError("CPU preflight protocol differs from the matched configurations")
    return {"schema_version": READINESS_VERSION, "cpu_report": copy.deepcopy(cpu_report),
            "cpu_report_sha256": supervision.canonical_sha256(cpu_report),
            "code_commit": cpu_report["code"]["commit"], "protocol_sha256": protocol,
            "tokenizer": copy.deepcopy(tokenizer_identity), "arms": arms}


def verify_readiness(config: TrainConfig, data: TrainingData, path: Path | None, expected_sha256: str | None,
                     project_root: Path | None = None) -> TrainingData:
    """Check every CPU binding and re-encode with the pinned offline tokenizer before weights load."""
    from sentinel.train.config import PROJECT_ROOT
    from sentinel.train.trainer import git_state
    from sentinel.eval.g1_compatibility import load_tokenizer

    if path is None or expected_sha256 is None:
        raise GovernanceError("Garden v7 training is disabled without a SHA-bound CPU readiness receipt")
    path = safe_local_path(path)
    if path.is_symlink() or not path.is_file():
        raise GovernanceError("semantic preflight must be a regular immutable file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise GovernanceError("semantic preflight bytes differ from the supplied SHA256")
    receipt = json.loads(raw)
    keys = {"schema_version", "cpu_report", "cpu_report_sha256", "code_commit", "protocol_sha256", "tokenizer", "arms"}
    if not isinstance(receipt, dict) or set(receipt) != keys or receipt["schema_version"] != READINESS_VERSION:
        raise GovernanceError("unknown semantic readiness receipt")
    _check_cpu_report(receipt["cpu_report"])
    if receipt["cpu_report_sha256"] != supervision.canonical_sha256(receipt["cpu_report"]):
        raise GovernanceError("CPU preflight report hash differs")
    current = git_state(project_root or PROJECT_ROOT)
    if (current.get("dirty") is not False or not current.get("commit")
            or receipt["code_commit"] != current["commit"] or receipt["cpu_report"]["code"]["commit"] != current["commit"]):
        raise GovernanceError("semantic readiness requires its exact clean code commit")
    protocol = safe_local_path(PROJECT_ROOT / "docs/GARDEN_V7_PROTOCOL.md")
    protocol_sha = hashlib.sha256(protocol.read_bytes()).hexdigest()
    if not (receipt["protocol_sha256"] == config.data.semantic_protocol_sha256 == protocol_sha
            == receipt["cpu_report"].get("evidence", {}).get("prospective_protocol_sha256")):
        raise GovernanceError("semantic readiness protocol differs from actual protocol bytes")
    configs = _semantic_configs()
    if set(receipt["arms"]) != {"control", "candidate"} or configs["control"].objective != configs["candidate"].objective:
        raise GovernanceError("semantic readiness requires the two matched configurations")
    for arm, current_config in configs.items():
        if receipt["arms"][arm]["config_sha256"] != current_config.sha256:
            raise GovernanceError("a matched configuration changed after preflight")
    arm = config.data.semantic_arm
    # The digest identifies the source YAML, not a possibly replaced dataclass.
    # Direct Python callers must use its actual frozen runtime settings as well.
    if (config.sha256 != configs[arm].sha256
            or supervision.canonical_sha256(config.as_dict()) != supervision.canonical_sha256(configs[arm].as_dict())):
        raise GovernanceError("use the exact preflight-bound semantic configuration")
    _frozen_base(data)
    tokenizer, identity = load_tokenizer(None, offline=True)
    if identity != receipt["tokenizer"] or identity.get("revision") != config.revision:
        raise GovernanceError("semantic readiness tokenizer contract differs")
    current_arm = {**readiness_view_binding(data, tokenizer, config.objective.decision_group_share, identity["stop_ids"]), "config_sha256": config.sha256}
    if receipt["arms"][arm] != current_arm:
        raise GovernanceError("semantic readiness data, masks or encoding digests differ")
    return replace(data, readiness_sha256=supervision.canonical_sha256(receipt), encoding_digests=current_arm["encoding_digests"])


from contextlib import contextmanager


@contextmanager
def exclusive_semantic_run(config: TrainConfig, *, resume: bool):
    """One writer for a run; completed experiments cannot be resumed or replaced."""
    import fcntl

    directory = safe_local_path(config.output_dir)
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock_path = safe_local_path(directory.parent / ("." + directory.name + ".semantic-training.lock"))
    if lock_path.is_symlink():
        raise GovernanceError("semantic training lock must not be a symlink")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise GovernanceError("another invocation owns this semantic training run") from exc
        try:
            run = safe_local_path(directory / "run.json")
            if run.is_file() and json.loads(run.read_text()).get("status") == "completed":
                raise GovernanceError("completed semantic experiments cannot be resumed or overwritten")
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
