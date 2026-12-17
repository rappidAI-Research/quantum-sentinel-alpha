"""SFTConfig: the single configuration of an SFT run, loaded from one YAML file and validated strictly.

Unknown keys, wrong types and out-of-range values are errors, never defaults. The configuration digest
(SHA-256 of the file bytes) binds checkpoints and reports to exactly this file.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from sentinel.train.config import PROJECT_ROOT, LoraSettings, QuantizationSettings

SCHEMA_VERSION = "sft-1"
QUANTIZATION_MODES = ("nf4", "none")
COMPUTE_DTYPES = ("bfloat16", "float16", "float32")
REPLY_SOURCES = ("messages",)  # or the name of a record field holding the assistant reply
# Task contracts the pipeline knows (sentinel.sft.dataset): `detection` replies start with the label
# (`{"decision": "...`); `semantic` replies are the Garden v8 analysis object whose `decision` must equal the
# label of its detection twin (the record id without the `:semantic` suffix); `patch` replies are E2's repair
# contract (sentinel.eval.patch, prompt sentinel-patch-v1): one unified diff for the vulnerable excerpt of a kept
# `finding` detection twin (the record id without the `:patch` suffix).
TASKS = ("detection", "semantic", "patch")


class SFTConfigError(ValueError):
    pass


class _UniqueKeyLoader(yaml.SafeLoader):
    """yaml.safe_load keeps the last of two equal keys; a configuration must never be ambiguous."""


def _unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            hash(key)
        except TypeError:
            raise SFTConfigError(f"unhashable key (line {key_node.start_mark.line + 1})") from None
        if key in seen:
            raise SFTConfigError(f"duplicate key {key!r} (line {key_node.start_mark.line + 1})")
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


@dataclass(frozen=True)
class ModelSettings:
    model_id: str
    revision: str
    foundation_file: str | None  # pinned foundation YAML (model_id, revision, file digests); None only in tests
    quantization: QuantizationSettings
    lora: LoraSettings
    end_of_turn: str


@dataclass(frozen=True)
class DataSettings:
    manifest: str                 # committed manifest: {"files": {name: {sha256, records}}, "records": {id: sha256}}
    directory: str                # where the (possibly private) JSONL files are materialized
    train_file: str
    validation_file: str
    max_seq_len: int
    # keep only records of this task, or of these tasks (multi-task); None keeps every record as `detection`
    task: str | tuple[str, ...] | None = None
    # "messages" or a record field that replaces the assistant reply; for several tasks, one entry per task
    reply: str | dict[str, str] = "messages"
    label_field: str = "decision"
    group_field: str = "family_id"
    exclusions: str | None = None          # exclusion file (one-based physical lines of train_file)
    exclusions_sha256: str | None = None   # its pinned digest; required with `exclusions`


@dataclass(frozen=True)
class TrainingSettings:
    seed: int
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    num_epochs: int
    max_steps: int | None
    micro_batch_size: int
    gradient_accumulation_steps: int
    max_grad_norm: float
    gradient_checkpointing: bool
    decision_token_weight: float
    eval_every_steps: int
    save_every_steps: int
    keep_last_checkpoints: int
    logging_every_steps: int


@dataclass(frozen=True)
class BudgetSettings:
    max_hours: float
    hourly_usd: float


@dataclass(frozen=True)
class EvaluationSettings:
    positive: str
    negative: str
    abstain: str | None


@dataclass(frozen=True)
class SFTConfig:
    path: Path
    sha256: str
    run_name: str
    output_dir: Path
    model: ModelSettings
    data: DataSettings
    training: TrainingSettings
    budget: BudgetSettings
    evaluation: EvaluationSettings

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["path"], out["output_dir"] = str(self.path), str(self.output_dir)
        return out

    @property
    def tasks(self) -> tuple[str, ...]:
        """The selected tasks; a single-task or task-less configuration trains `detection`."""
        task = self.data.task
        return task if isinstance(task, tuple) else ("detection",) if task is None else (task,)

    def reply_source(self, task: str) -> str:
        reply = self.data.reply
        return reply[task] if isinstance(reply, dict) else reply

    @property
    def labels(self) -> tuple[str, ...]:
        e = self.evaluation
        return (e.positive, e.negative) + ((e.abstain,) if e.abstain else ())


_TOP = {"schema_version", "run_name", "output_dir", "model", "data", "training", "budget", "evaluation"}


def _keys(section: Any, name: str, required: set[str], optional: set[str] = frozenset()) -> dict[str, Any]:
    if not isinstance(section, dict):
        raise SFTConfigError(f"{name} must be a mapping")
    missing, unknown = required - set(section), set(section) - required - set(optional)
    if missing or unknown:
        raise SFTConfigError(f"{name}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return section


def _number(value: Any, name: str, *, low: float, high: float = math.inf, integer: bool = False,
            low_open: bool = False) -> Any:
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        raise SFTConfigError(f"{name} must be {'an integer' if integer else 'a number'}")
    if not math.isfinite(float(value)) or value > high or value < low or (low_open and value == low):
        raise SFTConfigError(f"{name}={value} is outside {'(' if low_open else '['}{low}, {high}]")
    return value if integer else float(value)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SFTConfigError(f"{name} must be a non-empty string")
    return value


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise SFTConfigError(f"{name} must be a lowercase SHA-256")
    return value


def _model(section: Any, root: Path) -> ModelSettings:
    from sentinel.foundation_model import load_foundation

    m = _keys(section, "model", {"quantization", "lora", "end_of_turn"}, {"foundation", "model_id", "revision"})
    if ("foundation" in m) == ("model_id" in m or "revision" in m):
        raise SFTConfigError("model: give either `foundation` (pinned file) or `model_id` + `revision` (tests)")
    if "foundation" in m:
        foundation = load_foundation(root / _text(m["foundation"], "model.foundation"))
        model_id, revision, file = foundation.model_id, foundation.revision, m["foundation"]
    else:
        model_id, revision, file = _text(m.get("model_id"), "model.model_id"), _text(m.get("revision"), "model.revision"), None
    q = _keys(m["quantization"], "model.quantization", {"mode", "double_quant", "compute_dtype"})
    if q["mode"] not in QUANTIZATION_MODES or q["compute_dtype"] not in COMPUTE_DTYPES or not isinstance(q["double_quant"], bool):
        raise SFTConfigError(f"model.quantization: mode in {QUANTIZATION_MODES}, compute_dtype in {COMPUTE_DTYPES}, double_quant bool")
    lo = _keys(m["lora"], "model.lora", {"rank", "alpha", "dropout", "target_modules", "expected_target_count"})
    lora = LoraSettings(rank=_number(lo["rank"], "lora.rank", low=1, high=1024, integer=True),
                        alpha=_number(lo["alpha"], "lora.alpha", low=1, high=4096, integer=True),
                        dropout=_number(lo["dropout"], "lora.dropout", low=0.0, high=0.5),
                        target_modules=_text(lo["target_modules"], "lora.target_modules"),
                        expected_target_count=_number(lo["expected_target_count"], "lora.expected_target_count",
                                                      low=1, integer=True))
    return ModelSettings(model_id=model_id, revision=revision, foundation_file=file,
                         quantization=QuantizationSettings(**q), lora=lora,
                         end_of_turn=_text(m["end_of_turn"], "model.end_of_turn"))


def _task(value: Any) -> str | tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value in ("semantic", "patch"):
            raise SFTConfigError(f"data.task: {value} records train only together with their detection twins")
        return _text(value, "data.task")
    if (not isinstance(value, list) or len(value) < 2 or not all(isinstance(v, str) for v in value)
            or len(set(value)) != len(value) or not all(v in TASKS for v in value)):
        raise SFTConfigError(f"data.task: one task, or a list of at least two distinct tasks of {TASKS}")
    if "detection" not in value:
        raise SFTConfigError("data.task: a multi-task configuration includes detection")
    return tuple(sorted(value, key=TASKS.index))  # one canonical order, so the order written cannot matter


def _reply(value: Any, task: Any) -> str | dict[str, str]:
    if isinstance(value, str):
        if isinstance(task, list):
            raise SFTConfigError("data.reply: several tasks need one reply source per task (a mapping)")
        return _text(value, "data.reply")
    if not isinstance(task, list) or not isinstance(value, dict) or set(value) != set(task):
        raise SFTConfigError("data.reply: a mapping is only for several tasks and needs exactly one entry per task")
    return {k: _text(v, f"data.reply.{k}") for k, v in sorted(value.items())}


def _data(section: Any) -> DataSettings:
    d = _keys(section, "data", {"manifest", "directory", "train_file", "validation_file", "max_seq_len"},
              {"task", "reply", "label_field", "group_field", "exclusions", "exclusions_sha256"})
    if ("exclusions" in d) != ("exclusions_sha256" in d):
        raise SFTConfigError("data.exclusions needs data.exclusions_sha256 (and vice versa)")
    out = DataSettings(
        manifest=_text(d["manifest"], "data.manifest"), directory=_text(d["directory"], "data.directory"),
        train_file=_text(d["train_file"], "data.train_file"), validation_file=_text(d["validation_file"], "data.validation_file"),
        max_seq_len=_number(d["max_seq_len"], "data.max_seq_len", low=16, high=131072, integer=True),
        task=_task(d.get("task")),
        reply=_reply(d.get("reply", "messages"), d.get("task")),
        label_field=_text(d.get("label_field", "decision"), "data.label_field"),
        group_field=_text(d.get("group_field", "family_id"), "data.group_field"),
        exclusions=_text(d["exclusions"], "data.exclusions") if "exclusions" in d else None,
        exclusions_sha256=_sha(d["exclusions_sha256"], "data.exclusions_sha256") if "exclusions_sha256" in d else None)
    if out.train_file == out.validation_file:
        raise SFTConfigError("train and validation files must differ")
    return out


def _training(section: Any) -> TrainingSettings:
    names = {f for f in TrainingSettings.__dataclass_fields__}
    t = _keys(section, "training", names)
    max_steps = t["max_steps"]
    out = TrainingSettings(
        seed=_number(t["seed"], "seed", low=0, high=2**32 - 1, integer=True),
        learning_rate=_number(t["learning_rate"], "learning_rate", low=0.0, high=1.0, low_open=True),
        warmup_ratio=_number(t["warmup_ratio"], "warmup_ratio", low=0.0, high=0.5),
        weight_decay=_number(t["weight_decay"], "weight_decay", low=0.0, high=1.0),
        num_epochs=_number(t["num_epochs"], "num_epochs", low=1, high=100, integer=True),
        max_steps=None if max_steps is None else _number(max_steps, "max_steps", low=1, integer=True),
        micro_batch_size=_number(t["micro_batch_size"], "micro_batch_size", low=1, high=256, integer=True),
        gradient_accumulation_steps=_number(t["gradient_accumulation_steps"], "gradient_accumulation_steps", low=1, high=4096, integer=True),
        max_grad_norm=_number(t["max_grad_norm"], "max_grad_norm", low=0.0, high=1e6, low_open=True),
        gradient_checkpointing=t["gradient_checkpointing"],
        decision_token_weight=_number(t["decision_token_weight"], "decision_token_weight", low=1.0, high=100.0),
        eval_every_steps=_number(t["eval_every_steps"], "eval_every_steps", low=1, integer=True),
        save_every_steps=_number(t["save_every_steps"], "save_every_steps", low=1, integer=True),
        keep_last_checkpoints=_number(t["keep_last_checkpoints"], "keep_last_checkpoints", low=1, high=1000, integer=True),
        logging_every_steps=_number(t["logging_every_steps"], "logging_every_steps", low=1, integer=True))
    if not isinstance(out.gradient_checkpointing, bool):
        raise SFTConfigError("training.gradient_checkpointing must be a boolean")
    return out


def load_config(path: Path | str, root: Path = PROJECT_ROOT) -> SFTConfig:
    path = Path(path)
    raw = path.read_bytes()
    document = yaml.load(raw, Loader=_UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass
    doc = _keys(document, "config", _TOP)
    if doc["schema_version"] != SCHEMA_VERSION:
        raise SFTConfigError(f"schema_version must be {SCHEMA_VERSION!r}")
    b = _keys(doc["budget"], "budget", {"max_hours", "hourly_usd"})
    e = _keys(doc["evaluation"], "evaluation", {"positive", "negative"}, {"abstain"})
    evaluation = EvaluationSettings(positive=_text(e["positive"], "evaluation.positive"),
                                    negative=_text(e["negative"], "evaluation.negative"),
                                    abstain=_text(e["abstain"], "evaluation.abstain") if e.get("abstain") else None)
    labels = [evaluation.positive, evaluation.negative] + ([evaluation.abstain] if evaluation.abstain else [])
    if len(set(labels)) != len(labels):
        raise SFTConfigError("evaluation labels must be distinct")
    output_dir = Path(_text(doc["output_dir"], "output_dir"))
    return SFTConfig(
        path=path, sha256=hashlib.sha256(raw).hexdigest(), run_name=_text(doc["run_name"], "run_name"),
        output_dir=output_dir if output_dir.is_absolute() else root / output_dir,
        model=_model(doc["model"], root), data=_data(doc["data"]), training=_training(doc["training"]),
        budget=BudgetSettings(max_hours=_number(b["max_hours"], "budget.max_hours", low=0.0, high=72.0, low_open=True),
                              hourly_usd=_number(b["hourly_usd"], "budget.hourly_usd", low=0.0, high=1000.0)),
        evaluation=evaluation)
