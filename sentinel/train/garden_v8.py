"""Sentinel Garden v8 training: a detection-first primary arm and its matched control (docs/GARDEN_V8_TRAINING.md).

Both arms train from the same verified, SHA-bound v8 export (`runs/garden_v8/export`, bound by
`data/garden/v8/export_manifest.json`) on the pinned Qwen3.5-9B with the Q1 QLoRA settings. They differ in
nothing but their identity, the data arm and the objective (checked key by key):

- **primary**: detection records with their evidence-grounded targets plus the semantic-analysis records,
  each example's loss normalized over its own supervised tokens and multiplied by its tier exposure weight,
  decision-token weight 10, and the pairwise ranking loss on verified vulnerable/corrected pairs (each pair
  is one micro-batch, Training Optimization v2). Abstention records are kept.
- **control**: the same detection records with the minimal Garden-style target (`control_target`), uniform
  weights, the E2 objective (decision weight 10, no pair ranking, no semantic records). Its example list is
  the detection records repeated deterministically up to the primary arm's examples per epoch, and both arms
  run exactly the primary arm's optimizer steps. Supervised tokens are reported, not forced equal: a
  per-example normalized loss gives every example the same weight whatever its length.

Nothing is truncated. Overlength examples are counted and removed before training (so the trainer drops none);
more than 1 % in a split is refused. Every number of the plan is computed from the actual export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import yaml

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.train.config import (GARDEN_V81_CONFIGS, GARDEN_V81_EXPORTS, GARDEN_V8_CONFIGS, GARDEN_V8_MANIFEST,
                                   PROJECT_ROOT, Q1_CONFIG, TrainConfig,
                                   load_train_config)  # noqa: F401
from sentinel.train.data import (DECISION_PREFIX, IGNORE_INDEX, EncodedExample, TrainingData, encode_all,
                                 encoding_sha256, example_windows, pair_batches, with_pairs)

VERSION = "garden-v8-train-v1"
EXPORT_VERSION = "sentinel-garden-v8-export-1"
V81_EXPORT_VERSION = "sentinel-garden-v81-export-1"
V81_VERSION = "garden-v81-train-v1"
# v8.1 arms: identical to the completed v8 control configuration except these keys (sentinel.train.config)
V81_ALLOWED_DIFFERENCES = {"run_name", "output_dir", "data.garden_config", "data.garden_v8.export_dir", "data.garden_v8.arm",
                           "data.garden_v8.export", "data.garden_v8.recipe", "training.seed", "foundation"}
V81_FOUNDATIONS = {"configs/model/foundation_qwen35_9b.yaml", "configs/model/foundation.yaml"}
V81_APPROVAL = "GARDEN_V81_TRAIN_APPROVED"
V8_TRAINING_PLAN = PROJECT_ROOT / "data" / "garden" / "v8" / "training_plan.json"
ARMS = ("primary", "control")
TASKS = ("detection", "semantic")
TIERS = ("A", "B", "C")
DECISIONS = ("finding", "no_finding", "abstain")
LANGUAGES = ("python", "javascript", "typescript", "go")
MAX_DROP_FRACTION = 0.01
RECORD_KEYS = {"record_id", "family_id", "pair_id", "task", "tier", "split", "language", "variant", "decision",
               "weight", "source", "messages", "control_target"}
# Training keys that may differ from Q1: how often the run is observed and checkpointed (docs/GARDEN_V8_QA.md).
OBSERVATION_KEYS = ("eval_every_steps", "save_every_steps", "keep_last_checkpoints")
# The only configuration differences between the two arms (everything else must be identical).
ALLOWED_DIFFERENCES = ["data.garden_v8.arm", "objective", "output_dir", "run_name"]
OBJECTIVES = {
    "primary": {"decision_token_weight": 10.0, "patch_task_weight": 1.0, "pair_rank_weight": 1.0,
                "normalization": "legacy", "decision_group_share": 0.2},
    "control": {"decision_token_weight": 10.0, "patch_task_weight": 1.0, "pair_rank_weight": 0.0,
                "normalization": "legacy", "decision_group_share": 0.2},
}
# Runtime basis: the Q1 estimate (45 s per optimizer step of 16 examples), scaled linearly by the mean
# sequence length relative to the 4,096-token maximum it was quoted for (an upper-bound style estimate).
SECONDS_PER_STEP, REFERENCE_TOKENS, HOURLY_USD = 45.0, 4096, 1.861


class ExportError(ValueError):
    pass


# --------------------------------------------------------------------------------------------
# Configuration identity
# --------------------------------------------------------------------------------------------
def _flatten(document: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(document, dict):
        out: dict[str, Any] = {}
        for key, value in document.items():
            out.update(_flatten(value, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): document}


def check_config(config: TrainConfig) -> dict[str, Any]:
    """The arm's committed configuration, differing from the other arm only in ALLOWED_DIFFERENCES."""
    if config.data.garden_v8 is None:
        raise ValueError("not a Garden v8 configuration")
    arm = config.data.garden_v8["arm"]
    documents = {name: yaml.safe_load(path.read_text(encoding="utf-8")) for name, path in GARDEN_V8_CONFIGS.items()}
    flat = {name: _flatten(doc) for name, doc in documents.items()}
    changed = sorted({key.split(".")[0] if key.startswith(("objective.", "run_name", "output_dir")) else key
                      for key in set(flat["primary"]) | set(flat["control"])
                      if flat["primary"].get(key) != flat["control"].get(key)})
    if changed != ALLOWED_DIFFERENCES:
        raise ValueError(f"the Garden v8 arms may differ only in {ALLOWED_DIFFERENCES}; they differ in {changed}")
    frozen = load_train_config(GARDEN_V8_CONFIGS[arm])
    if config.sha256 != frozen.sha256 or config.as_dict() != frozen.as_dict():
        raise ValueError(f"use the exact committed Garden v8 {arm} configuration")
    if {k: v for k, v in asdict(config.objective).items()} != OBJECTIVES[arm]:
        raise ValueError(f"the Garden v8 {arm} objective differs from the frozen design")
    q1 = yaml.safe_load(Q1_CONFIG.read_text(encoding="utf-8"))
    for section in ("foundation", "quantization", "lora", "training"):
        mine, theirs = documents[arm][section], q1[section]
        if section == "training":  # observation cadence only: never the optimization itself
            mine, theirs = ({k: v for k, v in d.items() if k not in OBSERVATION_KEYS} for d in (mine, theirs))
        if mine != theirs:
            raise ValueError(f"Garden v8 {section} must equal the Q1 settings")
    for key in ("max_seq_len", "end_of_turn"):
        if documents[arm]["data"][key] != q1["data"][key]:
            raise ValueError(f"Garden v8 data.{key} must equal the Q1 settings")
    return {"arm": arm, "config_sha256": config.sha256,
            "other_arm_config_sha256": load_train_config(GARDEN_V8_CONFIGS["control" if arm == "primary" else "primary"]).sha256,
            "changed_keys": changed}


# --------------------------------------------------------------------------------------------
# Export loading and verification
# --------------------------------------------------------------------------------------------
def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _target(record: dict[str, Any], content: str, what: str) -> dict[str, Any]:
    if not content.startswith(DECISION_PREFIX):
        raise ExportError(f"{record['record_id']}: {what} does not start with the decision")
    try:
        payload = json.loads(content)
    except ValueError as exc:
        raise ExportError(f"{record['record_id']}: {what} is not JSON") from exc
    if payload.get("decision") != record["decision"]:
        raise ExportError(f"{record['record_id']}: {what} decision differs from the record")
    return payload


def validate_records(records: list[dict[str, Any]], split: str) -> None:
    ids = Counter(r.get("record_id") for r in records)
    if any(n > 1 for n in ids.values()):
        raise ExportError(f"{split}: duplicate record ids")
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if set(r) != RECORD_KEYS:
            raise ExportError(f"{r.get('record_id')}: record keys differ from the v8 export contract")
        if (r["split"] != split or r["task"] not in TASKS or r["tier"] not in TIERS or r["language"] not in LANGUAGES
                or isinstance(r["weight"], bool) or not isinstance(r["weight"], (int, float))
                or not 0 < float(r["weight"]) <= 10):
            raise ExportError(f"{r['record_id']}: invalid split, task, tier, language or weight")
        messages = r["messages"]
        if (not isinstance(messages, list) or len(messages) < 2 or messages[-1].get("role") != "assistant"
                or not all(isinstance(m.get("content"), str) for m in messages)):
            raise ExportError(f"{r['record_id']}: messages must end with the assistant target")
        if r["task"] == "detection":
            if r["decision"] not in DECISIONS:
                raise ExportError(f"{r['record_id']}: detection decision must be one of {DECISIONS}")
            _target(r, messages[-1]["content"], "target")
            if not isinstance(r["control_target"], str):
                raise ExportError(f"{r['record_id']}: detection records need the matched control target")
            _target(r, r["control_target"], "control target")
        elif r["decision"] is not None or r["control_target"] is not None or r["pair_id"] is not None:
            raise ExportError(f"{r['record_id']}: semantic records carry no decision, pair or control target")
        if r["pair_id"] is not None:
            pairs[r["pair_id"]].append(r)
    for pair_id, members in pairs.items():
        if (sorted(m["decision"] for m in members) != ["finding", "no_finding"]
                or len({m["family_id"] for m in members}) != 1):
            raise ExportError(f"{pair_id}: a pair is exactly one finding and one no_finding of one family")


def load_export(export_dir: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    """Verify file and per-record SHA-256 against the committed manifest; return records per split."""
    manifest_path = manifest_path or PROJECT_ROOT / GARDEN_V8_MANIFEST
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    if manifest.get("version") not in (EXPORT_VERSION, V81_EXPORT_VERSION) or set(manifest.get("files", {})) != {"train.jsonl", "validation.jsonl"}:
        raise ExportError("unknown Garden v8 export manifest")
    out_version = manifest["version"]
    out: dict[str, Any] = {"manifest_sha256": _sha256(raw_manifest), "splits": {}, "version": out_version,
                           "seal_sha256": manifest.get("seal_sha256")}
    seen: dict[str, str] = {}
    for name, meta in sorted(manifest["files"].items()):
        raw = (Path(export_dir) / name).read_bytes()
        if _sha256(raw) != meta["sha256"]:
            raise ExportError(f"{name} differs from the frozen export manifest")
        lines = [line for line in raw.decode("utf-8").split("\n") if line]
        if len(lines) != meta["records"]:
            raise ExportError(f"{name}: record count differs from the manifest")
        records = []
        for line in lines:
            record = json.loads(line)
            if manifest["records"].get(record["record_id"]) != _sha256(line.encode("utf-8")):
                raise ExportError(f"{record['record_id']}: record hash differs from the manifest")
            seen[record["record_id"]] = name
            records.append(record)
        split = name.removesuffix(".jsonl")
        validate_records(records, split)
        out["splits"][split] = records
    if set(seen) != set(manifest["records"]):
        raise ExportError("the manifest lists records that are not in the export")
    families = {s: {r["family_id"] for r in rows} for s, rows in out["splits"].items()}
    if families["train"] & families["validation"]:
        raise ExportError("a family is in both train and validation")
    return out


# --------------------------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------------------------
def _example(record: dict[str, Any], *, control: bool, record_id: str | None = None) -> dict[str, Any]:
    messages = [dict(m) for m in record["messages"]]
    if control:
        messages[-1] = {"role": "assistant", "content": record["control_target"]}
    return {"record_id": record_id or record["record_id"], "task": record["task"], "messages": messages,
            "weight": 1.0 if control else float(record["weight"])}


def arm_examples(export: dict[str, Any], arm: str) -> dict[str, Any]:
    """Example dicts (before encoding) and pair maps of one arm; validation is detection only in both arms."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    train, validation = export["splits"]["train"], export["splits"]["validation"]
    control = arm == "control"
    train_rows = [r for r in train if r["task"] == "detection" or not control]
    examples = {"train": [_example(r, control=control) for r in train_rows],
                "validation": [_example(r, control=control) for r in validation if r["task"] == "detection"]}
    pairs = {r["record_id"]: r["pair_id"] for r in validation if r["pair_id"]}
    if not control:
        pairs.update({r["record_id"]: r["pair_id"] for r in train if r["pair_id"]})
    return {"examples": examples, "pairs": pairs, "records": {r["record_id"]: r for r in train + validation}}


def _encode(tokenizer: Any, rows: list[dict[str, Any]], max_seq_len: int, end_of_turn: str, split: str):
    encoded, dropped = encode_all(tokenizer, rows, max_seq_len, end_of_turn)
    if rows and len(dropped) / len(rows) > MAX_DROP_FRACTION:
        raise ExportError(f"{split}: {len(dropped)} of {len(rows)} examples exceed {max_seq_len} tokens (over 1 %)")
    return encoded, dropped


def primary_steps(encoded_train: list[EncodedExample], pairs: dict[str, str], epochs: int, seed: int,
                  accumulation: int) -> int:
    """The primary arm's optimizer steps: pair micro-batches grouped into windows of >= accumulation examples."""
    tagged = with_pairs(encoded_train, pairs)
    return sum(len(example_windows(pair_batches(tagged, epoch, seed), accumulation)) for epoch in range(epochs))


def matched_control_rows(rows: list[dict[str, Any]], steps: int, epochs: int, accumulation: int,
                         seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Detection rows repeated (or subsampled) in a fixed hash order to accumulation x ceil(steps / epochs)
    examples per epoch, so the control's schedule covers exactly the primary arm's optimizer steps."""
    needed = accumulation * math.ceil(steps / epochs)
    order = sorted(rows, key=lambda r: hashlib.sha256(f"{seed}\x00garden-v8-control\x00{r['record_id']}".encode()).hexdigest())
    out = []
    for k in range(needed):
        row = order[k % len(order)]
        cycle = k // len(order)
        out.append({**row, "record_id": row["record_id"] if cycle == 0 else f"{row['record_id']}#r{cycle}"})
    return out, {"detection_records": len(rows), "examples_per_epoch": needed,
                 "full_repeats": needed // len(order), "partial_repeat_examples": needed % len(order)}


def load_arm(config: TrainConfig, tokenizer: Any, *, export_dir: Path | None = None,
             manifest_path: Path | None = None, verify_identity: bool = True) -> TrainingData:
    """The bound TrainingData of one arm (CPU): verified export, encoded once, matched schedule, digests."""
    if config.data.garden_v8["arm"] in GARDEN_V81_CONFIGS:
        return load_v81_arm(config, tokenizer, export_dir=export_dir, manifest_path=manifest_path,
                            verify_identity=verify_identity)
    identity = (check_config(config) if verify_identity
                else {"arm": config.data.garden_v8["arm"], "config_sha256": config.sha256})
    export = load_export(export_dir or PROJECT_ROOT / config.data.garden_v8["export_dir"], manifest_path)
    arm = config.data.garden_v8["arm"]
    t = config.training
    max_len, eot = config.data.max_seq_len, config.data.end_of_turn
    # the primary arm defines the schedule of both arms
    primary = arm_examples(export, "primary")
    p_train, p_dropped = _encode(tokenizer, primary["examples"]["train"], max_len, eot, "train")
    steps = primary_steps(p_train, primary["pairs"], t.num_epochs, t.seed, t.gradient_accumulation_steps)
    built = primary if arm == "primary" else arm_examples(export, "control")
    dropped_ids = set(p_dropped)
    if arm == "primary":
        train_rows = [r for r in built["examples"]["train"] if r["record_id"] not in dropped_ids]
        repeat = None
    else:
        c_rows = built["examples"]["train"]
        _, c_dropped = _encode(tokenizer, c_rows, max_len, eot, "train")
        kept = [r for r in c_rows if r["record_id"] not in set(c_dropped)]
        train_rows, repeat = matched_control_rows(kept, steps, t.num_epochs, t.gradient_accumulation_steps, t.seed)
        dropped_ids = set(c_dropped)
    v_encoded, v_dropped = _encode(tokenizer, built["examples"]["validation"], max_len, eot, "validation")
    validation_rows = [r for r in built["examples"]["validation"] if r["record_id"] not in set(v_dropped)]
    train_encoded, again = encode_all(tokenizer, train_rows, max_len, eot)
    if again:
        raise ExportError("examples were dropped after the overlength filter")
    validation_encoded, _ = encode_all(tokenizer, validation_rows, max_len, eot)
    binding = {"version": VERSION, "arm": arm, "export_manifest_sha256": export["manifest_sha256"],
               "config_sha256": identity["config_sha256"], "total_steps": steps, "primary_total_steps": steps,
               "train_examples": len(train_rows), "validation_examples": len(validation_rows),
               "dropped_overlength": {"train": sorted(dropped_ids), "validation": sorted(v_dropped)},
               **({"control_repeat": repeat} if repeat else {})}
    digests = {"train": encoding_sha256(train_encoded), "validation": encoding_sha256(validation_encoded)}
    receipt = {"binding": binding, "encoding_digests": digests, "identity": identity}
    families = {r["family_id"] for r in export["splits"]["train"]}
    tasks = ("detection", "semantic") if arm == "primary" else ("detection",)
    by_task = {task: {"train": sum(1 for r in train_rows if r["task"] == task),
                      "validation": sum(1 for r in validation_rows if r["task"] == task)} for task in tasks}
    return TrainingData(
        train=train_rows, validation=validation_rows,
        sha256=canonical_sha256({"train": train_rows, "validation": validation_rows}),
        record_ids=tuple(r["record_id"] for r in train_rows), repositories=len(families), tasks=tasks,
        examples_by_task=by_task, pairs=built["pairs"], readiness_sha256=canonical_sha256(receipt),
        encoding_digests=digests, garden_v8=binding)


# --------------------------------------------------------------------------------------------
# Garden v8.1 arms (docs/GARDEN_V81_PREREGISTRATION.md)
# --------------------------------------------------------------------------------------------
def v81_total_steps() -> int:
    """The matched compute of every v8.1 arm: the completed v8 control's optimizer steps (committed training plan)."""
    plan = json.loads(V8_TRAINING_PLAN.read_text())
    steps = plan["control"]["optimizer_steps"]
    if steps != plan["primary"]["optimizer_steps"] or not isinstance(steps, int) or steps <= 0:
        raise ExportError("the committed v8 training plan does not fix one matched step count")
    return steps


def check_v81_config(config: TrainConfig) -> dict[str, Any]:
    """A v8.1 arm is the committed v8 control configuration with only V81_ALLOWED_DIFFERENCES changed, its exact
    committed file, the control objective, a pinned foundation, and data keys matching its arm registry entry."""
    arm = config.data.garden_v8["arm"]
    path = GARDEN_V81_CONFIGS[arm]
    frozen = load_train_config(path)
    if config.sha256 != frozen.sha256 or config.as_dict() != frozen.as_dict():
        raise ValueError(f"use the exact committed Garden v8.1 configuration {path.name}")
    base = _flatten(yaml.safe_load(GARDEN_V8_CONFIGS["control"].read_text(encoding="utf-8")))
    mine = _flatten(yaml.safe_load(path.read_text(encoding="utf-8")))
    changed = {k for k in set(base) | set(mine) if base.get(k) != mine.get(k)}
    if not changed <= V81_ALLOWED_DIFFERENCES:
        raise ValueError(f"a v8.1 arm may differ from the v8 control only in {sorted(V81_ALLOWED_DIFFERENCES)}; "
                         f"it differs in {sorted(changed - V81_ALLOWED_DIFFERENCES)}")
    if mine["foundation"] not in V81_FOUNDATIONS:
        raise ValueError("a v8.1 arm uses one of the pinned foundations")
    if {k: v for k, v in asdict(config.objective).items()} != OBJECTIVES["control"]:
        raise ValueError("every v8.1 arm uses the v8 control objective (decision weight 10, no ranking)")
    return {"arm": arm, "config_sha256": config.sha256, "changed_keys": sorted(changed)}


def v81_examples(export: dict[str, Any], recipe: str) -> dict[str, Any]:
    """Detection-only examples, uniform weights, no pairs. `control`: the minimal Garden-style targets;
    `grounded`: the evidence-grounded detection targets (the D3 objective variant)."""
    train, validation = export["splits"]["train"], export["splits"]["validation"]
    control = recipe == "control"
    def ex(r):
        return {**_example(r, control=control), "weight": 1.0}
    return {"examples": {"train": [ex(r) for r in train if r["task"] == "detection"],
                         "validation": [ex(r) for r in validation if r["task"] == "detection"]},
            "pairs": {}, "records": {r["record_id"]: r for r in train + validation}}


def load_v81_arm(config: TrainConfig, tokenizer: Any, *, export_dir: Path | None = None,
                 manifest_path: Path | None = None, verify_identity: bool = True) -> TrainingData:
    from sentinel.garden.v81 import cohorts

    v8 = config.data.garden_v8
    identity = check_v81_config(config) if verify_identity else {"arm": v8["arm"], "config_sha256": config.sha256}
    seal = cohorts.load_seal()  # fails closed: no v8.1 training without a verified seal and lock
    export = load_export(export_dir or PROJECT_ROOT / v8["export_dir"],
                         manifest_path or PROJECT_ROOT / GARDEN_V81_EXPORTS[v8["export"]][0])
    expected_version = EXPORT_VERSION if v8["export"] == "v8" else V81_EXPORT_VERSION
    if export["version"] != expected_version:
        raise ExportError(f"the {v8['export']} arm needs a {expected_version} export")
    seal_sha = hashlib.sha256(cohorts.SEAL.read_bytes()).hexdigest()
    if v8["export"] == "v81" and export.get("seal_sha256") != seal_sha:
        raise ExportError("the v8.1 export was not built against the current sealed cohort (rebuild and re-freeze)")
    t = config.training
    max_len, eot = config.data.max_seq_len, config.data.end_of_turn
    steps = v81_total_steps()
    built = v81_examples(export, v8["recipe"])
    rows = built["examples"]["train"]
    _, dropped = _encode(tokenizer, rows, max_len, eot, "train")
    kept = [r for r in rows if r["record_id"] not in set(dropped)]
    train_rows, repeat = matched_control_rows(kept, steps, t.num_epochs, t.gradient_accumulation_steps, t.seed)
    _, v_dropped = _encode(tokenizer, built["examples"]["validation"], max_len, eot, "validation")
    validation_rows = [r for r in built["examples"]["validation"] if r["record_id"] not in set(v_dropped)]
    train_encoded, again = encode_all(tokenizer, train_rows, max_len, eot)
    if again:
        raise ExportError("examples were dropped after the overlength filter")
    validation_encoded, _ = encode_all(tokenizer, validation_rows, max_len, eot)
    binding = {"version": V81_VERSION, "arm": v8["arm"], "recipe": v8["recipe"], "export": v8["export"],
               "export_manifest_sha256": export["manifest_sha256"], "config_sha256": identity["config_sha256"],
               "seal_sha256": seal_sha, "seal_commitments": len(seal["confirmation_commitments"]),
               "total_steps": steps, "primary_total_steps": steps, "train_examples": len(train_rows),
               "validation_examples": len(validation_rows),
               "dropped_overlength": {"train": sorted(dropped), "validation": sorted(v_dropped)}, "control_repeat": repeat}
    digests = {"train": encoding_sha256(train_encoded), "validation": encoding_sha256(validation_encoded)}
    receipt = {"binding": binding, "encoding_digests": digests, "identity": identity}
    families = {r["family_id"] for r in export["splits"]["train"]}
    return TrainingData(
        train=train_rows, validation=validation_rows,
        sha256=canonical_sha256({"train": train_rows, "validation": validation_rows}),
        record_ids=tuple(r["record_id"] for r in train_rows), repositories=len(families), tasks=("detection",),
        examples_by_task={"detection": {"train": len(train_rows), "validation": len(validation_rows)}},
        pairs={}, readiness_sha256=canonical_sha256(receipt), encoding_digests=digests, garden_v8=binding)


# --------------------------------------------------------------------------------------------
# CPU plan: composition, tokens, exposure, loss shares, schedule and cost
# --------------------------------------------------------------------------------------------
def _cwe(record: dict[str, Any]) -> str | None:
    try:
        return json.loads(record["messages"][-1]["content"]).get("cwe")
    except (ValueError, AttributeError):
        return None


def plan(config: TrainConfig, tokenizer: Any, *, export_dir: Path | None = None,
         manifest_path: Path | None = None, verify_identity: bool = True) -> dict[str, Any]:
    data = load_arm(config, tokenizer, export_dir=export_dir, manifest_path=manifest_path,
                    verify_identity=verify_identity)
    export = load_export(export_dir or PROJECT_ROOT / config.data.garden_v8["export_dir"],
                         manifest_path or PROJECT_ROOT / config.data.garden_config)
    records = {r["record_id"]: r for rows in export["splits"].values() for r in rows}
    encoded, _ = encode_all(tokenizer, data.train, config.data.max_seq_len, config.data.end_of_turn)
    tokens = sum(len(e.input_ids) for e in encoded)
    supervised = {e.record_id: sum(1 for x in e.labels if x != IGNORE_INDEX) for e in encoded}
    def base(rid: str) -> dict[str, Any]:
        return records[rid.split("#r")[0]]
    composition: dict[str, Counter] = defaultdict(Counter)
    sup_by: dict[str, Counter] = defaultdict(Counter)
    exposure: Counter = Counter()
    weight_share: dict[str, Counter] = defaultdict(Counter)
    families_seen: Counter = Counter()
    for e in encoded:
        r = base(e.record_id)
        keys = {"task": r["task"], "tier": r["tier"], "decision": str(r["decision"]), "language": r["language"],
                "cwe": str(_cwe(r)) if r["task"] == "detection" else "n/a"}
        for k, v in keys.items():
            composition[k][v] += 1
        for k in ("task", "tier", "decision"):
            sup_by[k][keys[k]] += supervised[e.record_id]
        exposure[r["tier"]] += e.weight * supervised[e.record_id]
        # per-example normalized loss: an example's term is scaled by its weight, whatever its length. This is
        # the share of the *weights*, not of gradients (sentinel.train.v8_gradients measures those on a stand-in)
        for k in ("task", "tier", "decision", "language"):
            weight_share[k][keys[k]] += e.weight
        weight_share["task:tier"][f"{r['task']}:{r['tier']}"] += e.weight
        families_seen[r["family_id"]] += e.weight
    total_weight = sum(weight_share["task"].values()) or 1.0
    tagged = with_pairs(encoded, data.pairs) if data.garden_v8["arm"] == "primary" else encoded
    by_pair: dict[str, list[EncodedExample]] = defaultdict(list)
    for e in tagged:
        if e.pair_id:
            by_pair[e.pair_id].append(e)
    pad = sum(max(len(x.input_ids) for x in m) * 2 - sum(len(x.input_ids) for x in m) for m in by_pair.values() if len(m) == 2)
    rank_weight = Counter()
    for members in by_pair.values():
        if len(members) == 2:
            rank_weight[base(members[0].record_id)["tier"]] += (members[0].weight + members[1].weight) / 2
    steps = data.garden_v8["total_steps"]
    mean_tokens = tokens / len(encoded) if encoded else 0.0
    seconds = steps * SECONDS_PER_STEP * (mean_tokens / REFERENCE_TOKENS)
    validation_tokens = sum(len(e.input_ids) for e in encode_all(tokenizer, data.validation, config.data.max_seq_len,
                                                                  config.data.end_of_turn)[0])
    step_tokens = tokens / steps * config.training.num_epochs if steps else 0.0
    # forward-only validation versus forward + backward + recomputation (gradient checkpointing) of one step
    validation_steps = validation_tokens / (4.0 * step_tokens) if step_tokens else None
    return {
        "version": VERSION, "arm": data.garden_v8["arm"], "binding": data.garden_v8,
        "readiness_sha256": data.readiness_sha256, "encoding_digests": data.encoding_digests,
        "unique_families": {s: len({r["family_id"] for r in rows}) for s, rows in export["splits"].items()},
        "train_examples": len(encoded), "validation_examples": len(data.validation),
        "composition": {k: dict(sorted(v.items())) for k, v in composition.items()},
        "total_tokens": tokens, "supervised_tokens": sum(supervised.values()),
        "supervised_tokens_by": {k: dict(sorted(v.items())) for k, v in sup_by.items()},
        "effective_exposure_by_tier": {k: round(v, 1) for k, v in sorted(exposure.items())},
        "example_weight_share": {k: {kk: round(vv / total_weight, 4) for kk, vv in sorted(v.items())}
                                 for k, v in sorted(weight_share.items())},
        "example_weight_share_note": "shares of per-example weights, not of gradients or of losses",
        "max_family_weight_share": round(max(families_seen.values()) / total_weight, 5) if families_seen else None,
        "ranking_weight_by_tier": {k: round(v, 2) for k, v in sorted(rank_weight.items())},
        "pair_padding_fraction": round(pad / tokens, 5) if tokens else None,
        "validation": {"examples": len(data.validation), "tokens": validation_tokens,
                       "estimated_step_equivalents_per_evaluation": round(validation_steps, 2) if validation_steps else None,
                       "evaluations": steps // config.training.eval_every_steps,
                       "estimated_overhead_fraction": round(validation_steps * (steps // config.training.eval_every_steps) / steps, 3)
                       if validation_steps and steps else None,
                       "basis": "forward-only validation tokens / (4 x training tokens per step): an estimate, not a measurement"},
        "pairs_in_train": len({e.pair_id for e in with_pairs(encoded, data.pairs) if e.pair_id})
        if data.garden_v8["arm"] == "primary" else 0,
        "optimizer_steps": steps,
        "estimate": {"basis": f"{SECONDS_PER_STEP:.0f} s per step of 16 examples at {REFERENCE_TOKENS} tokens, scaled by "
                              f"mean tokens per example ({mean_tokens:.0f})",
                     "seconds": round(seconds, 1), "hours": round(seconds / 3600, 2),
                     "usd": round(seconds / 3600 * HOURLY_USD, 2),
                     "hourly_usd": HOURLY_USD},
    }


def compare_arms(tokenizer: Any, *, export_dir: Path | None = None, manifest_path: Path | None = None,
                 verify_identity: bool = True) -> dict[str, Any]:
    """The matched-control report: what actually differs between the arms, and what the comparison can isolate."""
    plans = {arm: plan(load_train_config(GARDEN_V8_CONFIGS[arm]), tokenizer, export_dir=export_dir,
                       manifest_path=manifest_path, verify_identity=verify_identity) for arm in ARMS}
    p, c = plans["primary"], plans["control"]
    def pick(key: str) -> dict[str, Any]:
        return {arm: plans[arm].get(key) for arm in ARMS}
    return {
        "version": VERSION,
        "optimizer_steps": pick("optimizer_steps"), "train_examples": pick("train_examples"),
        "examples_by_task": {arm: plans[arm]["composition"]["task"] for arm in ARMS},
        "detection_examples_by_tier": {arm: plans[arm]["composition"]["tier"] if arm == "control" else
                                       {t: n for t, n in plans[arm]["composition"]["tier"].items()} for arm in ARMS},
        "unique_training_families": pick("unique_families"),
        "control_repeats": c["binding"].get("control_repeat"),
        "supervised_tokens": pick("supervised_tokens"), "total_tokens": pick("total_tokens"),
        "supervised_tokens_by_task": {arm: plans[arm]["supervised_tokens_by"]["task"] for arm in ARMS},
        "weighting": {"primary": "per-example exposure weight: tier A 1.0, B 0.75, C 0.4; semantic 0.5 x tier",
                      "control": "uniform 1.0"},
        "example_weight_share": pick("example_weight_share"),
        "ranking": {"primary": {"pairs": p["pairs_in_train"], "weight_by_tier": p["ranking_weight_by_tier"]},
                    "control": "none (pair_rank_weight 0)"},
        "estimated_hours": {arm: plans[arm]["estimate"]["hours"] for arm in ARMS},
        "isolates": "the bundled v8 intervention: grounded targets + semantic auxiliary task + tier weighting + "
                    "tier-weighted pair ranking, at the same optimizer steps, families, inputs, decisions and runtime",
        "does_not_isolate": ["which component causes a difference (targets, semantic task, weighting, ranking)",
                             "exposure: the control repeats detection examples to fill the steps, the primary sees "
                             "semantic examples instead, so unique detection exposure per step differs",
                             "supervised tokens: per-example normalization equalizes examples, not tokens",
                             "a data-quality effect versus Garden v6/E2 (different data, steps and foundation)"],
        "plans_sha256": {arm: plans[arm]["readiness_sha256"] for arm in ARMS},
    }


def _tokenizer(config: TrainConfig, tokenizer_dir: Path | None) -> Any:
    """The pinned foundation tokenizer (offline), or a local copy of its files (tokenizer and chat template)."""
    from sentinel.eval import g1_compatibility
    tokenizer, _ = g1_compatibility.load_tokenizer(tokenizer_dir, offline=True, config=config)
    return tokenizer


DEFAULT_HOURS, CEILING_HOURS = 8.0, 12.0
LEDGERS = PROJECT_ROOT / "runs" / "garden_v8" / "ledgers"


def _graceful(seconds: float) -> None:
    """Raise KeyboardInterrupt shortly before the hard budget so the trainer checkpoints; the ledger kills at the limit."""
    import signal

    def interrupt(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, max(1.0, seconds - min(300.0, .05 * seconds)))


def main(argv: list[str] | None = None) -> int:
    import sys

    parser = argparse.ArgumentParser(prog="python -m sentinel.train.garden_v8")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "compare", "train", "_worker"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--tokenizer-dir", type=Path, help="local copy of the pinned tokenizer files (offline)")
        if name == "train":
            p.add_argument("--max-hours", type=float, default=DEFAULT_HOURS)
            p.add_argument("--hourly-usd", type=float, default=HOURLY_USD)
        if name == "_worker":
            p.add_argument("--seconds", type=float)
            p.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    config = load_train_config(args.config)
    if config.data.garden_v8 is None:
        raise SystemExit("not a Garden v8 configuration")
    arm = config.data.garden_v8["arm"]
    approval = V81_APPROVAL if arm in GARDEN_V81_CONFIGS else "GARDEN_V8_TRAIN_APPROVED"
    if args.command in ("train", "_worker") and os.environ.get(approval) != "1":
        raise SystemExit(f"Garden v8/v8.1 training requires separate owner GPU approval ({approval}=1)")
    if args.command == "plan":
        print(json.dumps(plan(config, _tokenizer(config, args.tokenizer_dir)), indent=1, sort_keys=True))
        return 0
    if args.command == "compare":
        print(json.dumps(compare_arms(_tokenizer(config, args.tokenizer_dir)), indent=1, sort_keys=True))
        return 0
    from sentinel.eval.research_budget import locked_budget

    root = LEDGERS / arm
    if arm in GARDEN_V81_CONFIGS:
        from sentinel.garden.v81 import cohorts

        if arm in cohorts.D1_ARMS:
            cohorts.require_frozen_plan(arm)  # before any budget reservation or GPU work
    if args.command == "train" and config.data.garden_v8.get("export") == "v81":
        from sentinel.garden.v81.quarantine import HOLD
        raise SystemExit(HOLD)
    if args.command == "train":
        hours = min(args.max_hours, CEILING_HOURS)
        load_arm(config, _tokenizer(config, args.tokenizer_dir))  # CPU checks before any GPU reservation
        with locked_budget(root, hours * args.hourly_usd, args.hourly_usd, hours, 60) as ledger:
            command = [sys.executable, "-B", "-m", "sentinel.train.garden_v8", "_worker", "--config", str(args.config)]
            if args.tokenizer_dir:
                command += ["--tokenizer-dir", str(args.tokenizer_dir)]
            return ledger.run(command, "training", f"{VERSION}:{arm}")
    budget = json.loads((root / "budget.json").read_text()) if (root / "budget.json").is_file() else {}
    active = budget.get("active") or {}
    if (args.seconds is None or not math.isfinite(args.seconds) or args.seconds <= 0
            or active.get("name") != f"{VERSION}:{arm}" or active.get("limit_seconds") != args.seconds):
        raise SystemExit("the Garden v8 worker runs only under its supervisor's budget reservation")
    from sentinel.train import trainer

    data = load_arm(config, _tokenizer(config, args.tokenizer_dir))
    resume = bool(trainer._checkpoints(config.output_dir)) if config.output_dir.is_dir() else False
    import signal
    _graceful(args.seconds)
    try:
        run = trainer.train(config, data, resume=resume, project_root=PROJECT_ROOT)
    except KeyboardInterrupt:
        print("Garden v8 training stopped before the budget limit; rerun the same command to resume", file=sys.stderr)
        return 3
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({"status": run.get("status"), "schedule": run.get("schedule")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
