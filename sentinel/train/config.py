"""Training configuration: validated, hashed, and bound to the selected foundation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import MISSING, asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from sentinel.eval.g1_contract import REDUCED_COHORT, SUPERVISION_LAYER
from sentinel.foundation_model import load_foundation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train" / "qlora_ornith15_9b.yaml"
# Every linear module of the pinned foundation (scripts/inspect_foundation.py); the LoRA regex is checked against it.
LINEAR_MODULES = PROJECT_ROOT / "configs" / "train" / "ornith15_9b_linear_modules.txt"
TOP_KEYS = {"schema_version", "run_name", "foundation", "data", "quantization", "lora", "training", "output_dir"}
OPTIONAL_TOP_KEYS = {"init_adapter", "objective", "e2plus_arm"}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
SEMANTIC_LAYER = "garden-v7-semantic-evidence-v1"
NORMALIZED_OBJECTIVE = "field-mean-v1"
E2PLUS_OBJECTIVE = "decision-share-v1"
E2PLUS_ARMS = ("control", "data", "objective")
G0_LAYER = "garden-v6-g0-evidence-ablation-v1"
G0_RUN_NAME = "qsa-qlora-ornith15-9b-v6-dso3-g0"
G0_CONFIG = PROJECT_ROOT / "configs/train/qlora_ornith15_9b_v6_dso3_g0.yaml"
E2_CONFIG = PROJECT_ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml"
Q1_RUN_NAME = "qsa-qlora-qwen35-9b-v6-q1-decision_w10"
Q1_CONFIG = PROJECT_ROOT / "configs/train/qlora_qwen35_9b_v6_q1_decision_w10.yaml"
# Sentinel Garden v8 (docs/GARDEN_V8_TRAINING.md): a detection-first primary arm and its matched control,
# trained from the verified v8 export only; they differ in nothing but identity, data arm and objective.
GARDEN_V8_CONFIGS = {
    "primary": PROJECT_ROOT / "configs/train/qlora_qwen35_9b_garden_v8_primary.yaml",
    "control": PROJECT_ROOT / "configs/train/qlora_qwen35_9b_garden_v8_control.yaml",
}
GARDEN_V8_MANIFEST = "data/garden/v8/export_manifest.json"
# Garden v8.1 (docs/GARDEN_V81_PREREGISTRATION.md): every arm is the completed v8 control recipe with only its
# export, recipe, seed and (D2) foundation changed; sentinel.train.garden_v8.check_v81_config enforces this.
GARDEN_V81_MANIFEST = "data/garden/v81/export_manifest.json"
GARDEN_V81_EXPORTS = {"v8": (GARDEN_V8_MANIFEST, "runs/garden_v8/export"),
                      "v81": (GARDEN_V81_MANIFEST, "runs/garden_v81/export")}
GARDEN_V81_RECIPES = ("control", "grounded")
GARDEN_V81_CONFIGS = {
    "d1_qwen_v8_control_s2": PROJECT_ROOT / "configs/train/qlora_qwen35_9b_garden_v81_d1_v8_control_s2.yaml",
    "d1_qwen_v81_control_s1234": PROJECT_ROOT / "configs/train/qlora_qwen35_9b_garden_v81_d1_control_s1234.yaml",
    "d1_qwen_v81_control_s2": PROJECT_ROOT / "configs/train/qlora_qwen35_9b_garden_v81_d1_control_s2.yaml",
    "d2_ornith_v81_control_s1234": PROJECT_ROOT / "configs/train/qlora_ornith15_9b_garden_v81_d2_control_s1234.yaml",
    "d3_qwen_v81_grounded_s1234": PROJECT_ROOT / "configs/train/qlora_qwen35_9b_garden_v81_d3_grounded_s1234.yaml",
}


def supervision_layer_version(layer: dict[str, Any] | None) -> str | None:
    """Read current identities and the previously accepted G1 `version` spelling.

    Do not rewrite checkpoint metadata: the original spelling is provenance.
    The historical alias cannot opt a semantic sidecar into a different contract.
    """
    if layer is None:
        return None
    if not isinstance(layer, dict):
        raise ValueError("supervision contract must be an object")
    current, historical = layer.get("layer"), layer.get("version")
    if "layer" in layer and "version" in layer and current != historical:
        raise ValueError("conflicting supervision contract layer and version")
    if "layer" not in layer and historical == SUPERVISION_LAYER:
        return SUPERVISION_LAYER
    if current in (SUPERVISION_LAYER, SEMANTIC_LAYER, G0_LAYER):
        return current
    raise ValueError(f"unknown checkpoint supervision contract: {current or historical}")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DataSettings:
    garden_config: str
    max_seq_len: int
    end_of_turn: str
    tasks: tuple[str, ...] = ("detection",)  # "patch" adds verified upstream-fix patch examples (opt-in)
    # DSO1 learning curve (docs/DSO1_AUDIT.md § 8, X-L): train on this fraction of the training advisories, chosen
    # by a seeded hash of the advisory id, so both halves of a pair and its abstention stay together. Validation is
    # never subsampled. 1.0 = all training data, as in every run before.
    train_fraction: float = 1.0
    subset_seed: int = 0
    supervision_layer: str | None = None
    cohort: str | None = None
    semantic_arm: str | None = None
    semantic_protocol_sha256: str | None = None
    # Garden v8: {"export_dir": "runs/...", "arm": "primary" | "control"} (sentinel.train.garden_v8)
    garden_v8: dict[str, str] | None = None


@dataclass(frozen=True)
class QuantizationSettings:
    mode: str
    double_quant: bool
    compute_dtype: str


@dataclass(frozen=True)
class LoraSettings:
    rank: int
    alpha: int
    dropout: float
    target_modules: str
    expected_target_count: int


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
    eval_every_steps: int
    save_every_steps: int
    keep_last_checkpoints: int
    logging_every_steps: int


@dataclass(frozen=True)
class ObjectiveSettings:
    """Training Optimization v1 (docs/TRAINING_OPTIMIZATION_V1.md): how the reply tokens are weighted.

    The default objective (no `objective` section, or both weights 1.0) is the mean token loss of each
    example's reply, as in every run before. `decision_token_weight` multiplies the loss of the one token
    that decides finding / no_finding / abstain (in a typical detection reply it is about 2 % of the
    example's loss); `patch_task_weight` multiplies the whole loss of a patch example."""

    decision_token_weight: float = 1.0
    patch_task_weight: float = 1.0
    # Training Optimization v2 (docs/TRAINING_OPTIMIZATION_V2.md): weight of a pairwise ranking loss on the
    # verified vulnerable/fixed train pairs, softplus(-(s_vulnerable - s_fixed)) with s = logit(finding) -
    # logit(no) at the decision position. 0 = off. It needs micro_batch_size 1: the two halves of a pair
    # then form one micro-batch, and optimizer steps are counted in examples.
    pair_rank_weight: float = 0.0
    normalization: str = "legacy"
    # Proposed engineering default only; identical in the two prospective arms.
    decision_group_share: float = 0.2

    def is_default(self) -> bool:
        return self.normalization == "legacy" and self.decision_token_weight == 1.0 and self.patch_task_weight == 1.0 and self.pair_rank_weight == 0.0

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items()
                if not (k == "pair_rank_weight" and v == 0.0)
                and not (self.normalization == "legacy" and k in {"normalization", "decision_group_share"})}


@dataclass(frozen=True)
class InitAdapterSettings:
    """Continue from an earlier run's checkpoint adapter with a NEW optimizer and schedule (approach A).

    The checkpoint is bound to the run that wrote it: its provenance must name the pinned foundation and
    exactly `source_config_sha256` / `source_data_sha256`, its state must be at `step`, and its LoRA
    shape must equal this config's `lora` section (sentinel/train/trainer.py `check_init_adapter`)."""

    checkpoint: str  # runs/.../checkpoints/step-NNNNNN (Git-ignored)
    step: int
    source_config_sha256: str
    source_data_sha256: str


@dataclass(frozen=True)
class TrainConfig:
    path: Path
    sha256: str
    run_name: str
    model_id: str
    revision: str
    data: DataSettings
    quantization: QuantizationSettings
    lora: LoraSettings
    training: TrainingSettings
    output_dir: Path
    init_adapter: InitAdapterSettings | None = None
    objective: ObjectiveSettings | None = None
    e2plus_arm: str | None = None

    def as_dict(self) -> dict[str, Any]:
        extra: dict[str, Any] = {"init_adapter": asdict(self.init_adapter)} if self.init_adapter else {}
        if self.objective is not None:
            # pair_rank_weight is recorded only when used, so v1 configs keep their recorded settings
            extra["objective"] = self.objective.as_dict()
        if self.e2plus_arm is not None:
            extra["e2plus_arm"] = self.e2plus_arm
        return {
            **extra,
            "run_name": self.run_name,
            "model_id": self.model_id,
            "revision": self.revision,
            # the learning-curve fields are recorded only when used, so earlier configs keep their recorded settings
            "data": {k: v for k, v in asdict(self.data).items() if not (k in ("train_fraction", "subset_seed") and self.data.train_fraction == 1.0)
                     and not (k in ("supervision_layer", "cohort", "semantic_arm", "semantic_protocol_sha256", "garden_v8") and v is None)},
            "quantization": asdict(self.quantization),
            "lora": asdict(self.lora),
            "training": asdict(self.training),
            "output_dir": str(self.output_dir),
        }


def _section(document: dict[str, Any], name: str, cls: type) -> Any:
    raw = document[name]
    expected = set(cls.__dataclass_fields__)
    optional = {key for key, f in cls.__dataclass_fields__.items() if f.default is not MISSING}
    if not isinstance(raw, dict) or not expected - optional <= set(raw) <= expected:
        raise ConfigError(f"{name} must define exactly {sorted(expected - optional)}" + (f" (optional: {sorted(optional)})" if optional else ""))
    return cls(**raw)


def load_train_config(path: Path = DEFAULT_TRAIN_CONFIG) -> TrainConfig:
    data = path.read_bytes()
    document = yaml.safe_load(data)
    if not isinstance(document, dict) or not TOP_KEYS <= set(document) <= TOP_KEYS | OPTIONAL_TOP_KEYS:
        raise ConfigError(f"training config must define exactly {sorted(TOP_KEYS)} (optional: {sorted(OPTIONAL_TOP_KEYS)})")
    if document["schema_version"] != "1.0":
        raise ConfigError("unsupported training config schema_version")
    foundation = load_foundation(PROJECT_ROOT / document["foundation"])

    settings = _section(document, "data", DataSettings)
    quantization = _section(document, "quantization", QuantizationSettings)
    lora = _section(document, "lora", LoraSettings)
    training = _section(document, "training", TrainingSettings)

    if quantization.mode not in {"nf4", "none"}:
        raise ConfigError("quantization.mode must be nf4 or none")
    if quantization.compute_dtype not in {"bfloat16", "float16", "float32"}:
        raise ConfigError("quantization.compute_dtype must be bfloat16, float16 or float32")
    if isinstance(settings.tasks, list):
        settings = DataSettings(**{**asdict(settings), "tasks": tuple(settings.tasks)})
    if not settings.tasks or "detection" not in settings.tasks or not set(settings.tasks) <= {"detection", "patch"} or len(set(settings.tasks)) != len(settings.tasks):
        raise ConfigError("data.tasks must contain 'detection' and may add 'patch' (each once)")
    fraction = settings.train_fraction
    if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not 0.0 < float(fraction) <= 1.0:
        raise ConfigError("data.train_fraction must be a number in (0, 1]")
    if not isinstance(settings.subset_seed, int) or isinstance(settings.subset_seed, bool):
        raise ConfigError("data.subset_seed must be an integer")
    if float(fraction) == 1.0 and settings.subset_seed != 0:
        raise ConfigError("data.subset_seed needs data.train_fraction below 1")
    settings = DataSettings(**{**asdict(settings), "train_fraction": float(fraction)})
    if settings.max_seq_len < 256:
        raise ConfigError("data.max_seq_len must be at least 256")
    try:
        re.compile(lora.target_modules)
    except re.error as exc:
        raise ConfigError(f"lora.target_modules is not a valid regex: {exc}") from exc
    if lora.rank <= 0 or lora.alpha <= 0 or not 0.0 <= lora.dropout < 1.0 or lora.expected_target_count <= 0:
        raise ConfigError("lora.rank/alpha/expected_target_count must be positive and dropout in [0, 1)")
    positive = ("learning_rate", "num_epochs", "micro_batch_size", "gradient_accumulation_steps", "eval_every_steps", "save_every_steps", "keep_last_checkpoints", "logging_every_steps")
    if any(getattr(training, name) <= 0 for name in positive):
        raise ConfigError(f"training.{'/'.join(positive)} must be positive")
    if not 0.0 <= training.warmup_ratio < 1.0 or training.max_grad_norm <= 0:
        raise ConfigError("training.warmup_ratio must be in [0, 1) and max_grad_norm positive")
    if training.max_steps is not None and training.max_steps <= 0:
        raise ConfigError("training.max_steps must be null or positive")
    init_adapter = _section(document, "init_adapter", InitAdapterSettings) if "init_adapter" in document else None
    if init_adapter is not None:
        if not str(init_adapter.checkpoint).startswith("runs/") or not re.search(r"/checkpoints/step-\d{6}$", init_adapter.checkpoint):
            raise ConfigError("init_adapter.checkpoint must be a runs/.../checkpoints/step-NNNNNN directory")
        if init_adapter.step <= 0 or not all(_SHA256.match(str(v)) for v in (init_adapter.source_config_sha256, init_adapter.source_data_sha256)):
            raise ConfigError("init_adapter.step must be positive and the source hashes 64 lower-case hex characters")
        if int(init_adapter.checkpoint[-6:]) != init_adapter.step:
            raise ConfigError("init_adapter.step does not match the checkpoint directory name")
    objective = _section(document, "objective", ObjectiveSettings) if "objective" in document else None
    if objective is not None:
        weights = (objective.decision_token_weight, objective.patch_task_weight)
        if not all(isinstance(w, (int, float)) and not isinstance(w, bool) and 0 < float(w) <= 100 for w in weights):
            raise ConfigError("objective weights must be numbers in (0, 100]")
        pair = objective.pair_rank_weight
        if not isinstance(pair, (int, float)) or isinstance(pair, bool) or not 0 <= float(pair) <= 100:
            raise ConfigError("objective.pair_rank_weight must be a number in [0, 100]")
        if objective.normalization not in {"legacy", NORMALIZED_OBJECTIVE, E2PLUS_OBJECTIVE}:
            raise ConfigError("unknown objective normalization")
        share = objective.decision_group_share
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share < 1:
            raise ConfigError("decision_group_share must be in (0, 1)")
        if objective.normalization == "legacy" and share != 0.2:
            raise ConfigError("decision_group_share requires a normalized objective")
        if objective.normalization == NORMALIZED_OBJECTIVE and (objective.decision_token_weight != 1 or pair != 0):
            raise ConfigError("field-mean-v1 uses group shares, not token weights or pair ranking")
        objective = ObjectiveSettings(float(objective.decision_token_weight), float(objective.patch_task_weight), float(pair), objective.normalization, float(share))
        if objective.patch_task_weight != 1.0 and "patch" not in settings.tasks:
            raise ConfigError("objective.patch_task_weight needs the patch task in data.tasks")
        if objective.pair_rank_weight > 0 and training.micro_batch_size != 1:
            raise ConfigError("objective.pair_rank_weight needs training.micro_batch_size 1 (a pair forms its own micro-batch)")
    e2plus_arm = document.get("e2plus_arm")
    if "e2plus_arm" in document:
        if e2plus_arm not in E2PLUS_ARMS:
            raise ConfigError("unknown E2+ arm")
        name = f"qsa-qlora-ornith15-9b-e2plus-{e2plus_arm}"
        reference = yaml.safe_load(E2_CONFIG.read_text(encoding="utf-8"))
        expected = {**reference, "e2plus_arm": e2plus_arm, "run_name": name,
                    "output_dir": f"runs/train/{name}", "training": {**reference["training"], "max_steps": 346}}
        if e2plus_arm == "objective":
            expected["objective"] = {**reference["objective"], "normalization": E2PLUS_OBJECTIVE,
                                     "decision_group_share": 0.2}
        if json.dumps(document, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ConfigError("E2+ requires the frozen matched E2 settings and the arm-specific objective")
    elif objective is not None and objective.normalization == E2PLUS_OBJECTIVE:
        raise ConfigError("decision-share-v1 is restricted to the separate E2+ objective arm")
    if settings.garden_v8 is not None:
        v8 = settings.garden_v8
        v81 = isinstance(v8, dict) and v8.get("arm") in GARDEN_V81_CONFIGS
        if v81:
            if (set(v8) != {"export_dir", "arm", "export", "recipe"} or v8["export"] not in GARDEN_V81_EXPORTS
                    or v8["recipe"] not in GARDEN_V81_RECIPES or v8["export_dir"] != GARDEN_V81_EXPORTS[v8["export"]][1]):
                raise ConfigError("data.garden_v8 of a v8.1 arm must be {export_dir, arm, export: v8|v81, recipe: control|grounded} "
                                  "with the export's own directory")
            manifest = GARDEN_V81_EXPORTS[v8["export"]][0]
        elif (not isinstance(v8, dict) or set(v8) != {"export_dir", "arm"} or v8["arm"] not in GARDEN_V8_CONFIGS
                or not isinstance(v8["export_dir"], str) or not v8["export_dir"].startswith("runs/")):
            raise ConfigError("data.garden_v8 must be {export_dir: runs/..., arm: primary|control}")
        else:
            manifest = GARDEN_V8_MANIFEST
        if (settings.tasks != ("detection",) or settings.garden_config != manifest
                or settings.supervision_layer is not None or settings.cohort is not None or settings.train_fraction != 1.0):
            raise ConfigError("Garden v8/v8.1 trains from its bound export only (tasks [detection], the export's manifest, no other layer)")
        if objective is None or objective.normalization != "legacy" or objective.patch_task_weight != 1.0:
            raise ConfigError("Garden v8 requires an explicit legacy-normalized objective without patch weighting")
        if init_adapter is not None or e2plus_arm is not None:
            raise ConfigError("Garden v8 starts from a fresh adapter")
    if settings.cohort not in (None, REDUCED_COHORT):
        raise ConfigError("unknown data.cohort")
    if settings.supervision_layer not in (None, SUPERVISION_LAYER, SEMANTIC_LAYER, G0_LAYER):
        raise ConfigError("unknown data.supervision_layer")
    semantic = settings.supervision_layer == SEMANTIC_LAYER
    if semantic:
        if settings.semantic_arm not in {"control", "candidate"} or settings.cohort is not None:
            raise ConfigError("semantic supervision requires control/candidate arm and no G1 cohort")
        if training.seed != 1234 or objective is None or objective.normalization != NORMALIZED_OBJECTIVE:
            raise ConfigError("semantic pilot requires seed 1234 and the matched normalized objective")
        if objective.decision_group_share != 0.2:
            raise ConfigError("semantic pilot requires the frozen decision_group_share 0.2")
        if not isinstance(settings.semantic_protocol_sha256, str) or not _SHA256.fullmatch(settings.semantic_protocol_sha256):
            raise ConfigError("semantic supervision requires a frozen protocol SHA256")
        reference = yaml.safe_load((PROJECT_ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml").read_text())
        if asdict(lora) != reference["lora"] or asdict(training) != reference["training"]:
            raise ConfigError("semantic pilot requires the exact E2 LoRA modules and training schedule")
    elif settings.semantic_arm is not None or settings.semantic_protocol_sha256 is not None:
        raise ConfigError("semantic_arm requires the semantic supervision layer")
    if objective is not None and objective.normalization == NORMALIZED_OBJECTIVE and not semantic:
        raise ConfigError("field-mean-v1 is restricted to the explicitly gated semantic matched experiment")
    if settings.supervision_layer == G0_LAYER:
        # Match every declared setting, including the LoRA module list and
        # schedule. Only the supervision identity and fresh destination differ.
        reference = yaml.safe_load(E2_CONFIG.read_text(encoding="utf-8"))
        expected = {**reference, "run_name": G0_RUN_NAME, "output_dir": f"runs/train/{G0_RUN_NAME}",
                    "data": {**reference["data"], "supervision_layer": G0_LAYER}}
        if json.dumps(document, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ConfigError("G0 requires the exact E2 settings with only its supervision and output identity changed")
    elif settings.supervision_layer is not None or settings.cohort is not None:
        if (foundation.model_id != "ornith-ai/Ornith-1.5-9B"
                or foundation.revision != "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
                or settings.garden_config != "configs/garden/seed_v6.yaml" or settings.train_fraction != 1.0
                or settings.tasks != ("detection", "patch") or settings.max_seq_len != 4096
                or settings.end_of_turn != "<|im_end|>" or init_adapter is not None):
            raise ConfigError("G1 requires a fresh adapter, the pinned v6 source, both tasks and E2 sequence settings")
        if (lora.rank, lora.alpha, lora.dropout) != (16, 32, 0.05) or quantization != QuantizationSettings("nf4", True, "bfloat16"):
            raise ConfigError("G1 requires the E2 NF4/BF16 LoRA settings")
        if (training.seed not in {2, 1234} or training.learning_rate != 1e-4 or training.gradient_accumulation_steps != 16
                or training.num_epochs != 2 or training.max_steps is not None or training.micro_batch_size != 1
                or training.warmup_ratio != 0.03 or training.weight_decay != 0.0 or training.max_grad_norm != 1.0
                or not training.gradient_checkpointing or training.save_every_steps != 10
                or training.eval_every_steps != 10 or training.keep_last_checkpoints < 35
                or (not semantic and objective != ObjectiveSettings(10.0, 1.0, 0.0))
                or (semantic and objective.patch_task_weight != 1.0)):
            raise ConfigError("G1 requires the frozen E2 schedule and decision objective, with seed 1234 or 2")
    output_dir = PROJECT_ROOT / document["output_dir"]
    if not str(document["output_dir"]).startswith(("runs/", "artifacts/")):
        raise ConfigError("output_dir must be under the Git-ignored runs/ or artifacts/ directory")

    return TrainConfig(
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
        run_name=document["run_name"],
        model_id=foundation.model_id,
        revision=foundation.revision,
        data=settings,
        quantization=quantization,
        lora=lora,
        training=training,
        output_dir=output_dir,
        init_adapter=init_adapter,
        objective=objective,
        e2plus_arm=e2plus_arm,
    )


def matching_modules(pattern: str, names: list[str]) -> list[str]:
    regex = re.compile(pattern)
    return [name for name in names if regex.fullmatch(name)]
