"""Derive G0 replies from the verified full-cohort E2 view; never edit an export."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from statistics import mean, median
from typing import Any

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.decision_scores import DECISIONS
from sentinel.eval.parse import parse_model_output
from sentinel.eval.prompt import G0_PROMPT_VERSION, PROMPT_VERSION, system_prompt
from sentinel.garden.g1_regions import BASE_DATA_SHA256, BASE_MANIFEST_SHA256
from sentinel.train.config import G0_CONFIG, G0_LAYER, PROJECT_ROOT, TrainConfig, load_train_config
from sentinel.train.data import DECISION_PREFIX, IGNORE_INDEX, GovernanceError, TrainingData, encode_target, encoding_sha256

PROTOCOL = "dso3-g0-step200-v1"
OUTPUT = PROJECT_ROOT / "runs/eval/dso3" / PROTOCOL
COUNTS = {"train": {"detection": 2024, "patch": 734}, "validation": {"detection": 146, "patch": 58}}
SCHEDULE = {"steps_per_epoch": 173, "total_steps": 346}


def derive(base: TrainingData) -> TrainingData:
    bundle = base.verified_records
    if (bundle is None or base.sha256 != BASE_DATA_SHA256 or bundle.manifest_sha256 != BASE_MANIFEST_SHA256
            or base.examples_by_task != COUNTS or base.cohort or base.supervision_layer
            or base.train_fraction != 1.0 or base.tasks != ("detection", "patch")):
        raise GovernanceError("G0 requires the complete authorized E2 Garden v6 dataset and manifest")

    def remove_evidence(examples):
        rendered = []
        for example in examples:
            if example["task"] == "patch":
                rendered.append(example)
                continue
            system, user, reply = example["messages"]
            payload = json.loads(reply["content"])
            del payload["evidence"]
            rendered.append({**example, "prompt_version": G0_PROMPT_VERSION, "render_version": G0_LAYER,
                             "messages": [{**system, "content": system_prompt(G0_PROMPT_VERSION)}, user,
                                          {**reply, "content": json.dumps(payload, ensure_ascii=False)}]})
        return rendered

    train, validation = remove_evidence(base.train), remove_evidence(base.validation)
    layer = {"layer": G0_LAYER, "prompt_version": G0_PROMPT_VERSION,
             "base_data_sha256": base.sha256, "manifest_sha256": bundle.manifest_sha256}
    return replace(base, train=train, validation=validation, supervision_layer=layer,
                   sha256=canonical_sha256({"layer": layer, "tasks": base.tasks, "train": train, "validation": validation}))


def audit_tokens(config: TrainConfig, base: TrainingData, candidate: TrainingData, tokenizer: Any,
                 identity: dict[str, Any]) -> dict[str, Any]:
    """Prove mask/decision/EOT compatibility and the actual change in legacy weight share."""
    weight = config.objective.decision_token_weight
    stops, ids = identity["stop_ids"], identity["e2_decision_token_ids"]
    prefix = tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"]
    report = {}
    for split in ("train", "validation"):
        records = {record["record_id"]: record for record in getattr(base.verified_records, split)}
        encoded, shares = [], {decision: [] for decision in DECISIONS}
        task_lengths = {task: [] for task in config.data.tasks}
        for old, new in zip(getattr(base, split), getattr(candidate, split), strict=True):
            task = old["task"]
            try:
                before = encode_target(tokenizer, old, config.data.end_of_turn, verify_boundary=True)
                after = before if task == "patch" and old == new else encode_target(
                    tokenizer, new, config.data.end_of_turn, verify_boundary=True)
                if (old["record_id"], task) != (new["record_id"], new["task"]) or (task == "patch" and old != new):
                    raise ValueError("task identity, order or patch supervision changed")
                for rendered, row in ((old, before), (new, after)):
                    target = row.input_ids[row.prompt_tokens:]
                    if (len(row.input_ids) > config.data.max_seq_len or not target or target[-1] != stops[0]
                            or set(target[:-1]).intersection(stops)
                            or row.labels != [IGNORE_INDEX] * row.prompt_tokens + target
                            or tokenizer.decode(target[:-1], skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False) != rendered["messages"][-1]["content"]):
                        raise ValueError("overlength sequence, bad prompt mask, missing/premature stop or target round-trip")
                    if task == "detection":
                        stem = tokenizer.apply_chat_template(rendered["messages"][:-1], tokenize=False,
                                                             add_generation_prompt=True, enable_thinking=False)
                        if (row.decision_index != row.prompt_tokens + len(prefix)
                                or target[len(prefix)] != ids[row.decision]
                                or tokenizer(stem + DECISION_PREFIX, add_special_tokens=False)["input_ids"]
                                != row.input_ids[:row.decision_index]):
                            raise ValueError("training and scoring disagree on the decision boundary")
                if task == "detection":
                    if (old["prompt_version"] != PROMPT_VERSION or new["prompt_version"] != G0_PROMPT_VERSION
                            or old["messages"][1] != new["messages"][1] or before.decision != after.decision):
                        raise ValueError("review prompt identity, visible input or decision changed")
                    original = json.loads(old["messages"][-1]["content"])
                    del original["evidence"]
                    if original != json.loads(new["messages"][-1]["content"]):
                        raise ValueError("CWE, localization or other output fields changed")
                    case = {"case_id": old["record_id"], **records[old["record_id"]]["input"]}
                    legacy = parse_model_output(old["messages"][-1]["content"], case)
                    ablated = parse_model_output(new["messages"][-1]["content"], case, evidence_ablated=True)
                    if legacy.error or ablated.error or ablated.prediction != legacy.prediction:
                        raise ValueError("the E2 and G0 target parsers do not reproduce the same security label")
                    n0 = len(before.input_ids) - before.prompt_tokens
                    n1 = len(after.input_ids) - after.prompt_tokens
                    shares[after.decision].append((n0, n1, weight / (n0 - 1 + weight), weight / (n1 - 1 + weight)))
                task_lengths[task].append((len(before.input_ids), len(after.input_ids),
                                           len(before.input_ids) - before.prompt_tokens,
                                           len(after.input_ids) - after.prompt_tokens))
                encoded.append(after)
            except (ValueError, KeyError, IndexError) as exc:
                raise ValueError(f"{split}/{task}: G0 token audit refused {old['record_id']}: {exc}") from exc
        report[split] = {
            "encoding_sha256": encoding_sha256(encoded),
            "tasks": {task: {"count": len(rows), "e2_max_sequence_tokens": max(row[0] for row in rows),
                             "g0_max_sequence_tokens": max(row[1] for row in rows),
                             "e2_max_target_tokens": max(row[2] for row in rows),
                             "g0_max_target_tokens": max(row[3] for row in rows),
                             "g0_total_supervised_tokens": sum(row[3] for row in rows)}
                      for task, rows in task_lengths.items() if rows},
            "decision_weight": {label: {"count": len(rows),
                                        "median_tokens_removed": median(row[0] - row[1] for row in rows),
                                        "e2_mean_share": mean(row[2] for row in rows),
                                        "g0_mean_share": mean(row[3] for row in rows),
                                        "mean_change": mean(row[3] - row[2] for row in rows)}
                                for label, rows in shares.items() if rows},
        }
    return report


def readiness(config: TrainConfig, data: TrainingData) -> tuple[TrainingData, dict[str, Any]]:
    from sentinel.eval.backends import package_versions
    from sentinel.eval.dso2_archive import commit, read
    from sentinel.eval.runner import git_state

    frozen = load_train_config(G0_CONFIG)
    if config.sha256 != frozen.sha256 or canonical_sha256(config.as_dict()) != canonical_sha256(frozen.as_dict()):
        raise GovernanceError("use the exact committed G0 runtime configuration")
    receipt = read(OUTPUT / "readiness.json")
    code = git_state()
    commit({"git": code})
    if (receipt["protocol"], receipt["git"], receipt["config_sha256"], receipt["g0_data_sha256"], receipt["layer"],
            receipt["counts"], receipt["schedule"], receipt["host"]["packages"]) != (
            PROTOCOL, code, config.sha256, data.sha256, data.supervision_layer, COUNTS, SCHEDULE, package_versions()):
        raise GovernanceError("G0 CPU readiness differs from current code, data or configuration; preserve the receipt")
    return replace(data, readiness_sha256=canonical_sha256(receipt),
                   encoding_digests={split: receipt["training_tokens"][split]["encoding_sha256"] for split in COUNTS}), receipt


def require_gpu_approval() -> None:
    if os.environ.get("G0_GPU_APPROVED") != "1":
        raise GovernanceError("G0 GPU execution requires the operator's separate G0_GPU_APPROVED=1")
