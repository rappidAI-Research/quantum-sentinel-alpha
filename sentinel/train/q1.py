"""Q1 readiness: the frozen E2 run on the pinned official Qwen/Qwen3.5-9B, with nothing else changed.

The receipt reproduces from the governed Garden v6 export, the pinned Qwen and Ornith tokenizer files and the
committed configurations. It is deliberately not bound to a Git commit, so Step 346 can resume after a later
commit, but every other input must reproduce exactly. Each training start checks the live receipt against the
published one. Every example is encoded and audited. Overlength examples are reported and refused; nothing is
dropped silently. Any encoding difference from Ornith is reported, not hidden.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, replace
import math
from statistics import median
from typing import Any

import yaml

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.garden.g1_regions import BASE_DATA_SHA256, BASE_MANIFEST_SHA256
from sentinel.train.config import E2_CONFIG, PROJECT_ROOT, Q1_CONFIG, Q1_RUN_NAME, TrainConfig, load_train_config
from sentinel.train.data import DECISION_PREFIX, IGNORE_INDEX, TrainingData, encode_target, encoding_sha256, load_training_data
from sentinel.train.g0 import COUNTS, SCHEDULE

PROTOCOL = "q1-qwen35-e2-transfer-v1"
QWEN = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
ALLOWED_CHANGES = ["foundation", "output_dir", "run_name"]
PRIMARY_STEP, FINAL_STEP = 200, 346
# The brief's settings, checked against the frozen E2 configuration rather than trusted.
EXPECTED = {
    "quantization": {"mode": "nf4", "double_quant": True, "compute_dtype": "bfloat16"},
    "lora": {"rank": 16, "alpha": 32, "dropout": 0.05, "expected_target_count": 200},
    "training": {"seed": 1234, "learning_rate": 1e-4, "warmup_ratio": 0.03, "weight_decay": 0.0, "num_epochs": 2,
                 "max_steps": None, "micro_batch_size": 1, "gradient_accumulation_steps": 16, "max_grad_norm": 1.0,
                 "gradient_checkpointing": True},
    "data": {"garden_config": "configs/garden/seed_v6.yaml", "max_seq_len": 4096, "end_of_turn": "<|im_end|>",
             "tasks": ("detection", "patch"), "train_fraction": 1.0, "supervision_layer": None, "cohort": None},
    "objective": {"decision_token_weight": 10.0, "patch_task_weight": 1.0, "pair_rank_weight": 0.0, "normalization": "legacy"},
}


def is_q1(config: TrainConfig) -> bool:
    return config.run_name == Q1_RUN_NAME


def check_config(config: TrainConfig) -> dict[str, Any]:
    """Q1 equals the committed E2 configuration key by key, except its foundation and identity."""
    q1, e2 = (yaml.safe_load(path.read_text(encoding="utf-8")) for path in (Q1_CONFIG, E2_CONFIG))
    changed = sorted(key for key in set(q1) | set(e2) if q1.get(key) != e2.get(key))
    if changed != ALLOWED_CHANGES:
        raise ValueError(f"Q1 must equal the frozen E2 configuration except {ALLOWED_CHANGES}; it differs in {changed}")
    frozen = load_train_config(Q1_CONFIG)
    if config.sha256 != frozen.sha256 or config.as_dict() != frozen.as_dict() or not is_q1(config):
        raise ValueError("use the exact committed Q1 configuration")
    if (config.model_id, config.revision) != QWEN:
        raise ValueError("Q1 requires the pinned official Qwen/Qwen3.5-9B")
    for section, values in EXPECTED.items():
        actual = asdict(getattr(config, section))
        different = sorted(key for key, value in values.items() if actual.get(key) != value)
        if different:
            raise ValueError(f"Q1 {section} differs from the frozen E2 settings in {different}")
    return {"config_sha256": config.sha256, "e2_config_sha256": load_train_config(E2_CONFIG).sha256,
            "changed_keys": changed}


def load_data(config: TrainConfig) -> TrainingData:
    data = load_training_data(PROJECT_ROOT / config.data.garden_config, tasks=config.data.tasks, retain_records=True)
    if (data.sha256 != BASE_DATA_SHA256 or data.verified_records.manifest_sha256 != BASE_MANIFEST_SHA256
            or data.examples_by_task != COUNTS):
        raise ValueError("Q1 needs the exact governed Garden v6 corpus of E2 (2,024 detection + 734 patch)")
    return data


def token_audit(tokenizer: Any, data: TrainingData, proof: dict[str, Any], config: TrainConfig):
    """Encode every example as the trainer does; prove masks, stops, round trips and decision boundaries."""
    stops, ids = proof["stop_ids"], proof["e2_decision_token_ids"]
    prefix = list(tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])
    encoded, report = {}, {}
    for split in ("train", "validation"):
        rows, lengths, decisions, overlength = [], defaultdict(list), Counter(), []
        for example in getattr(data, split):
            row = encode_target(tokenizer, example, config.data.end_of_turn, verify_boundary=True)
            target = row.input_ids[row.prompt_tokens:]
            if len(row.input_ids) > config.data.max_seq_len:
                overlength.append(f"{row.task}:{row.record_id}")
            if (not target or target[-1] != stops[0] or set(target[:-1]).intersection(stops)
                    or row.labels != [IGNORE_INDEX] * row.prompt_tokens + target
                    or tokenizer.decode(target[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    != example["messages"][-1]["content"]):
                raise ValueError(f"{split} {row.record_id}: bad prompt mask, missing/premature stop or target round trip")
            if row.task == "detection":
                stem = tokenizer.apply_chat_template(example["messages"][:-1], tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
                if (row.decision_index != row.prompt_tokens + len(prefix) or target[len(prefix)] != ids[row.decision]
                        or list(tokenizer(stem + DECISION_PREFIX, add_special_tokens=False)["input_ids"])
                        != row.input_ids[:row.decision_index]):
                    raise ValueError(f"{split} {row.record_id}: training and scoring disagree on the decision boundary")
                decisions[row.decision] += 1
            lengths[row.task].append((len(row.input_ids), len(target)))
            rows.append(row)
        encoded[split] = rows
        report[split] = {
            "encoding_sha256": encoding_sha256(rows), "overlength": overlength, "decisions": dict(sorted(decisions.items())),
            "tasks": {task: {"count": len(values), "max_tokens": max(v[0] for v in values),
                             "median_tokens": median(v[0] for v in values), "total_tokens": sum(v[0] for v in values),
                             "supervised_tokens": sum(v[1] for v in values)} for task, values in sorted(lengths.items())},
        }
    return encoded, report


def readiness(config: TrainConfig, qwen_tokenizer_dir=None, ornith_tokenizer_dir=None) -> tuple[TrainingData, dict[str, Any]]:
    """The bound Q1 training data and its receipt (CPU; tokenizer files from the pinned cache snapshots)."""
    from sentinel.eval import g1_compatibility
    from sentinel.eval.backends import package_versions
    from sentinel.train.e2plus import exposure_at_step

    identity = check_config(config)
    data = load_data(config)
    tokenizer, proof = g1_compatibility.load_tokenizer(qwen_tokenizer_dir, offline=True, config=config)
    encoded, audit = token_audit(tokenizer, data, proof, config)
    e2 = load_train_config(E2_CONFIG)
    ornith, ornith_proof = g1_compatibility.load_tokenizer(ornith_tokenizer_dir, offline=True, config=e2)
    _, ornith_audit = token_audit(ornith, data, ornith_proof, e2)
    overlength = {split: audit[split]["overlength"] for split in audit if audit[split]["overlength"]}
    if overlength:
        raise ValueError(f"Q1 refuses to drop overlength examples (E2 kept all at 4096 tokens): {overlength}")
    comparison = {
        "decision_token_ids_equal": proof["e2_decision_token_ids"] == ornith_proof["e2_decision_token_ids"],
        "stop_ids_equal": proof["stop_ids"] == ornith_proof["stop_ids"],
        **{split: {"identical_encoding": audit[split]["encoding_sha256"] == ornith_audit[split]["encoding_sha256"],
                   "qwen_tasks": audit[split]["tasks"], "ornith_tasks": ornith_audit[split]["tasks"]} for split in audit},
    }
    per_epoch = math.ceil(len(encoded["train"]) / (config.training.micro_batch_size * config.training.gradient_accumulation_steps))
    schedule = {"steps_per_epoch": per_epoch, "total_steps": per_epoch * config.training.num_epochs}
    if schedule != SCHEDULE:
        raise ValueError(f"Q1 cannot reproduce the E2 schedule {SCHEDULE}: {schedule}")
    exposure = {str(step): exposure_at_step(encoded["train"], step, seed=config.training.seed,
                                            accumulation=config.training.gradient_accumulation_steps)
                for step in (PRIMARY_STEP, FINAL_STEP)}
    receipt = {
        "protocol": PROTOCOL, **identity, "foundation": {"model_id": config.model_id, "revision": config.revision},
        "data_sha256": data.sha256, "manifest_sha256": data.verified_records.manifest_sha256, "counts": data.examples_by_task,
        "encoding_digests": {split: audit[split]["encoding_sha256"] for split in audit},
        "token_audit": audit, "ornith_comparison": comparison, "schedule": schedule,
        "endpoints": {"primary": PRIMARY_STEP, "secondary": FINAL_STEP}, "exposure": exposure,
        "tokenizer": proof, "ornith_tokenizer": ornith_proof, "packages": package_versions(),
    }
    binding = {"protocol": PROTOCOL, "foundation": f"{config.model_id}@{config.revision}",
               "config_sha256": config.sha256, "e2_config_sha256": identity["e2_config_sha256"]}
    bound = replace(data, readiness_sha256=canonical_sha256(receipt), encoding_digests=receipt["encoding_digests"], q1=binding)
    return bound, receipt
