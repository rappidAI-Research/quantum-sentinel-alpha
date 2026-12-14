"""Benign synthetic fixtures for the SFT pipeline: a colour-mention classification task, a manifest in the
Garden export format, a configuration and a tiny randomly initialised Qwen3.5-architecture model (CPU)."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import yaml

from tests.train_fixtures import CharTokenizer

COLOURS = ["RED", "BLUE", "GREEN", "YELLOW", "PURPLE", "ORANGE"]  # upper case: a signal a tiny char model can learn
THINGS = ["apple", "car", "door", "kite", "boat", "lamp", "shirt", "chair"]
OTHER = ["sweet", "fast", "open", "high", "slow", "bright", "soft", "old"]
SYSTEM = {"role": "system", "content": "Answer whether the sentence names a colour."}
TARGETS = (r"^model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
           r"|mlp\.(gate_proj|up_proj|down_proj))$")
TINY_TARGETS = 25
REVISION = "0" * 40


def _record(rid: str, group: str, sentence: str, label: str) -> dict[str, Any]:
    return {"record_id": rid, "family_id": group, "task": "classify", "decision": label,
            "messages": [dict(SYSTEM), {"role": "user", "content": f"Sentence: {sentence}"},
                         {"role": "assistant", "content": json.dumps({"decision": label})}]}


def examples(n: int, offset: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        kind = ("yes", "no", "unsure")[i % 3]
        thing = rng.choice(THINGS)
        sentence = {"yes": f"the {thing} is {rng.choice(COLOURS)}", "no": f"the {thing} is {rng.choice(OTHER)}",
                    "unsure": f"the {thing} is ????"}[kind]
        out.append(_record(f"r{offset + i:04d}", f"g{(offset + i) // 2:04d}", f"{sentence} #{offset + i}", kind))
    return out


def write_dataset(root: Path, train: list[dict[str, Any]] | None = None, validation: list[dict[str, Any]] | None = None
                  ) -> Path:
    train = train if train is not None else examples(36, 0, 1)
    validation = validation if validation is not None else examples(12, 1000, 2)
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"version": "synthetic-1", "files": {}, "records": {}}
    for name, rows in (("train.jsonl", train), ("validation.jsonl", validation)):
        lines = [json.dumps(r, sort_keys=True) for r in rows]
        raw = ("\n".join(lines) + "\n").encode()
        (root / name).write_bytes(raw)
        manifest["files"][name] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(rows)}
        manifest["records"].update({r["record_id"]: hashlib.sha256(l.encode()).hexdigest() for r, l in zip(rows, lines)})
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def config_document(data_dir: Path, output_dir: Path, **training: Any) -> dict[str, Any]:
    return {
        "schema_version": "sft-1", "run_name": "synthetic-colour", "output_dir": str(output_dir),
        "model": {"model_id": "test/tiny-qwen35", "revision": REVISION,
                  "quantization": {"mode": "none", "double_quant": False, "compute_dtype": "float32"},
                  "lora": {"rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": TARGETS,
                           "expected_target_count": TINY_TARGETS},
                  "end_of_turn": "<|im_end|>"},
        "data": {"manifest": str(data_dir / "manifest.json"), "directory": str(data_dir), "train_file": "train.jsonl",
                 "validation_file": "validation.jsonl", "max_seq_len": 256, "task": "classify"},
        "training": {"seed": 7, "learning_rate": 3.0e-3, "warmup_ratio": 0.0, "weight_decay": 0.0, "num_epochs": 6,
                     "max_steps": None, "micro_batch_size": 2, "gradient_accumulation_steps": 2, "max_grad_norm": 1.0,
                     "gradient_checkpointing": False, "decision_token_weight": 1.0, "eval_every_steps": 9,
                     "save_every_steps": 9, "keep_last_checkpoints": 10, "logging_every_steps": 1, **training},
        "budget": {"max_hours": 1.0, "hourly_usd": 1.0},
        "evaluation": {"positive": "yes", "negative": "no", "abstain": "unsure"},
    }


def write_config(path: Path, document: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def tiny_model():
    import torch
    from transformers import AutoModelForCausalLM, Qwen3_5Config

    text = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "linear_num_key_heads": 2,
            "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16, "vocab_size": 256,
            "max_position_embeddings": 1024, "mtp_num_hidden_layers": 0}
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(Qwen3_5Config(text_config=text))


def tiny_loader(config):
    model = tiny_model()
    model.config._name_or_path = model.name_or_path = config.model.model_id  # as from_pretrained(model_id) names it
    return model, CharTokenizer(), {"revision": config.model.revision, "method": "test fixture, no foundation"}


SEMANTIC_SYSTEM = {"role": "system", "content": "Analyze the sentence. Reply with one JSON object."}


def semantic_twin(record: dict[str, Any]) -> dict[str, Any]:
    """The analysis record of a detection record, in the Garden v8 semantic shape (harmless colour task)."""
    label = record["decision"]
    body = {"security_property": "names a colour", "inputs": ["the sentence"], "data_flow": [], "conditions": [],
            "safeguards_observed": [], "safeguards_missing": [], "decision": label,
            "cwe": "COLOUR-1" if label == "yes" else None, "locations": [], "uncertainty": ["synthetic"]}
    return {"record_id": record["record_id"] + ":semantic", "family_id": record["family_id"], "task": "semantic",
            "decision": None, "messages": [dict(SEMANTIC_SYSTEM), dict(record["messages"][1]),
                                           {"role": "assistant", "content": json.dumps(body)}]}


def multitask_examples(n: int, offset: int, seed: int) -> list[dict[str, Any]]:
    """Detection records (with a `short` reply field, like Beta-2's control targets) each followed by its twin."""
    out = []
    for r in examples(n, offset, seed):
        r = dict(r, task="detection", short=json.dumps({"decision": r["decision"], "cwe": "COLOUR-1"}
                                                         if r["decision"] == "yes" else {"decision": r["decision"]}))
        out += [r, semantic_twin(r)]
    return out


def multitask_document(data_dir: Path, output_dir: Path, **training: Any) -> dict[str, Any]:
    doc = config_document(data_dir, output_dir, **training)
    doc["data"].update(task=["detection", "semantic"], reply={"detection": "short", "semantic": "messages"},
                       max_seq_len=512)  # the character tokenizer spends one token per character of an analysis
    return doc
