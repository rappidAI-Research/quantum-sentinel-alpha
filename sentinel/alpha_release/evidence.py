"""Private, CPU-only verification of the full-cohort E2 checkpoint and its inputs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from sentinel.eval.backends import GenerationSettings, adapter_file_tensors, describe_adapter
from sentinel.eval.decision_scores import calibration_cases, check_calibration
from sentinel.eval.io import PROJECT_ROOT, case_set_sha256, load_jsonl, validate_cases
from sentinel.garden.pipeline import load_config
from sentinel.garden.supervision import canonical_sha256
from sentinel.hf_revision import pinned_digests
from sentinel.train.average import lora_pairs
from sentinel.train.config import load_train_config
from sentinel.train.data import load_training_data

MODEL = "Quantum Sentinel Alpha"
VERSION = "v0.1.0"
BASE = "ornith-ai/Ornith-1.5-9B"
REVISION = "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
RUN = "qsa-qlora-ornith15-9b-v6-to1-decision_w10"
RUN_PATH = Path("runs/train") / RUN
CHECKPOINT = RUN_PATH / "checkpoints/step-000200"
CALIBRATION = Path("runs/eval/to1/decision_w10/calibration") / f"{RUN}__step-000200.json"
GARDEN = Path("artifacts/garden/seed_v6")
TRAIN_CONFIG = PROJECT_ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml"
GIB = 1024**3
HEX = re.compile(r"[0-9a-f]{64}")
TOKENIZER_FILES = frozenset({"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json"})
TRAIN_EXPORTS = ("train.jsonl", "validation.jsonl", "train.chat.jsonl", "train.patch.chat.jsonl", "SHA256SUMS")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read_json(path: Path) -> dict:
    def unique(fields):
        value = dict(fields)
        require(len(fields) == len(value), "duplicate JSON field")
        return value

    value = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(value, dict), f"{path.name} must contain a JSON object")
    return value


def input_path(root: Path, relative: Path) -> Path:
    path = root / relative
    require(path.is_file() and path.resolve() == path, f"missing or redirected research input: {relative}")
    return path


def verify_foundation(directory: Path) -> dict[str, str]:
    expected = pinned_digests(BASE, REVISION)
    require(bool(expected), "pinned Ornith digests are missing")
    contents = {p.name for p in directory.iterdir()}
    require(set(expected) <= contents <= set(expected) | {".cache"}, "use a dedicated Foundation directory containing only the pinned files")
    for name, reference in expected.items():
        require(sha256(directory / name) == reference.sha256, f"wrong Foundation digest: {name}")
    config = read_json(directory / "config.json")
    require(
        config["architectures"] == ["Qwen3_5ForConditionalGeneration"]
        and config["text_config"]["model_type"] == "qwen3_5_text"
        and config["text_config"]["dtype"] == "bfloat16"
        and not config.get("quantization_config") and not config.get("auto_map"),
        "expected the pinned BF16 Ornith Qwen3.5 architecture",
    )
    index = read_json(directory / "model.safetensors.index.json")
    require(
        set(index["weight_map"].values()) == {name for name in expected if name.endswith(".safetensors")},
        "Foundation index does not match the pinned shards",
    )
    return {name: reference.sha256 for name, reference in sorted(expected.items())}


def verify_e2(root: Path, foundation: dict[str, str]) -> dict:
    config = load_train_config(TRAIN_CONFIG)
    require(
        config.run_name == RUN and config.data.train_fraction == 1
        and (config.model_id, config.revision) == (BASE, REVISION)
        and config.data.tasks == ("detection", "patch") and config.init_adapter is None
        and config.objective.decision_token_weight == 10 and config.training.seed == 1234,
        "release requires the original full-cohort E2 training config",
    )
    names = ("adapter/adapter_config.json", "adapter/adapter_model.safetensors", "provenance.json", "state.json")
    checkpoint_paths = {name: input_path(root, CHECKPOINT / name) for name in names}
    checksum_path = input_path(root, CHECKPOINT / "checksums.json")
    recorded = read_json(checksum_path)
    actual = {name: sha256(path) for name, path in checkpoint_paths.items()}
    require(all(recorded.get(name) == digest for name, digest in actual.items()), "checkpoint checksums do not match")
    require(read_json(checkpoint_paths["state.json"]).get("step") == 200, "checkpoint state is not step 200")
    adapter = checkpoint_paths["adapter/adapter_config.json"].parent
    detail = describe_adapter(adapter, BASE, REVISION)
    lora = read_json(checkpoint_paths["adapter/adapter_config.json"])
    require(
        lora.get("peft_type") == "LORA" and lora.get("task_type") == "CAUSAL_LM"
        and lora.get("r") == config.lora.rank and lora.get("lora_alpha") == config.lora.alpha
        and lora.get("lora_dropout") == config.lora.dropout and lora.get("target_modules") == config.lora.target_modules
        and lora.get("bias") == "none"
        and not any(lora.get(k) for k in (
            "use_dora", "use_rslora", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias",
            "target_parameters", "trainable_token_indices", "alora_invocation_tokens", "fan_in_fan_out",
        )),
        "PEFT config differs from the original E2 LoRA",
    )
    tensors = adapter_file_tensors(checkpoint_paths["adapter/adapter_model.safetensors"])
    pairs = lora_pairs(list(tensors))
    require(len(pairs) == config.lora.expected_target_count, "wrong number of LoRA tensor pairs")
    for left, right in pairs:
        module = left.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        a, b = tensors[left], tensors[right]
        require(
            re.fullmatch(config.lora.target_modules, module) is not None
            and all(len(t["shape"]) == 2 and t["dtype"] in {"float32", "float16", "bfloat16"} for t in (a, b))
            and a["shape"][0] == b["shape"][1] == config.lora.rank,
            "unexpected LoRA target, shape or dtype",
        )

    for name in TRAIN_EXPORTS:
        input_path(root, GARDEN / name)
    garden_config = PROJECT_ROOT / config.data.garden_config
    data = load_training_data(garden_config, tasks=config.data.tasks, workdir=root / GARDEN)
    counts = {"train": {"detection": 2024, "patch": 734}, "validation": {"detection": 146, "patch": 58}}
    require(data.examples_by_task == counts, "dataset does not match full Garden v6 counts")
    ids_sha = hashlib.sha256("\n".join(data.record_ids).encode()).hexdigest()
    provenance = {
        "base_model": BASE, "base_revision": REVISION, "config_sha256": config.sha256,
        "data_sha256": data.sha256, "record_ids_sha256": ids_sha,
    }
    require(read_json(checkpoint_paths["provenance.json"]) == provenance, "checkpoint provenance does not match E2 and Garden v6")
    run_path = input_path(root, RUN_PATH / "run.json")
    run = read_json(run_path)
    run_config = run["config"]
    # The trainer can run from a different absolute checkout. Its path fields are informational.
    settings = {key: value for key, value in config.as_dict().items() if key != "output_dir"}
    run_foundation = run["foundation"]
    historical = run_foundation["revision_verification"]["files_sha256"]
    require(
        run.get("kind") == "quantum-sentinel-alpha.qlora-run" and run["status"] == "completed"
        and run["seed"] == config.training.seed and run_config["sha256"] == config.sha256
        and all(run_config.get(k) == v for k, v in json.loads(json_bytes(settings)).items())
        and run["data"]["sha256"] == data.sha256 and run["data"]["record_ids_sha256"] == ids_sha
        and run["data"]["examples_by_task"] == counts and run["data"].get("train_fraction", 1) == 1
        and run_foundation["model_id"] == BASE and run_foundation["requested_revision"] == run_foundation["loaded_revision"] == REVISION
        and all(historical.get(name) == digest for name, digest in foundation.items()),
        "training run is inconsistent with the checkpoint, training config, data or verified Foundation",
    )
    cal_path = input_path(root, CALIBRATION)
    calibration = read_json(cal_path)
    bias = check_calibration(
        calibration, model_id=BASE, revision=REVISION, quantization="none", dtype="bfloat16",
        adapter_weights_sha256=detail["weights_sha256"],
    )
    GenerationSettings(finding_logit_bias=bias)
    selected = calibration["chosen"]
    source = calibration["cases"]
    validation = root / GARDEN / "validation.jsonl"
    require(
        type(calibration["bias"]) in (int, float) and selected["bias"] == bias
        and calibration["max_fpr"] == 0.15 and source["sha256"] == sha256(validation)
        and source["count"] == len(calibration_cases(load_jsonl(validation))),
        "calibration does not match the original Garden validation artifact and policy",
    )
    return {
        "checkpoint_step": 200, "checkpoint_files_sha256": actual, "checkpoint_checksums_sha256": sha256(checksum_path),
        "training_run_sha256": sha256(run_path), "training_git": {k: run["git"].get(k) for k in ("commit", "dirty")},
        "training_config_sha256": config.sha256, "training_data_sha256": data.sha256,
        "record_ids_sha256": ids_sha, "examples_by_task": counts,
        "calibration": {
            "bias": bias, "version": calibration["calibration_version"], "max_fpr": 0.15,
            "source_sha256": sha256(cal_path), "validation_sha256": source["sha256"], "validation_cases": source["count"],
            "adapter_sha256": detail["weights_sha256"], "scores_sha256": calibration["scores"]["sha256"],
        },
    }


def development_cases(root: Path) -> tuple[list[dict], list[dict], dict]:
    directory = GARDEN / "development"
    manifest = read_json(input_path(root, directory / "manifest.json"))
    require(manifest["dataset_id"] == "sentinel-garden-v6" and manifest["role"].startswith("development ("), "expected the Garden v6 development manifest")
    # Bind cases to the committed role allowlist before reading any development case contents.
    garden = load_config(PROJECT_ROOT / "configs/garden/seed_v6.yaml")
    tracked = load_jsonl(garden.committed_dir / "manifest.jsonl")
    allowed = {row["record_id"]: row for row in tracked if row["evaluation_role"] == "development" and row["quality"]["status"] == "accepted"}
    cases = load_jsonl(input_path(root, directory / "dev.eval_cases.jsonl"))
    require(len(cases) == len(allowed) == 239, "wrong Garden v6 development cohort size")
    validate_cases(cases)
    patches = load_jsonl(input_path(root, directory / "dev.patch_cases.jsonl"))
    for case in cases:
        row = allowed.get(case["case_id"])
        case_input = {k: case[k] for k in ("language", "file", "context", "code")}
        truth = case["ground_truth"]
        require(
            row is not None and case["source_kind"] == "development"
            and case["provenance"]["content_sha256"] == row["provenance"]["content_sha256"]
            and canonical_sha256(case_input) == row["supervision"]["input_sha256"]
            and case["expected_decision"] == row["label"]["decision"]
            and all(truth.get(k) == row["label"][k] for k in ("cwe", "start_line", "end_line"))
            and truth.get("alternate_cwes", []) == row["label"]["alternate_cwes"],
            "detection case is outside the committed development cohort",
        )
    require(len({case["case_id"] for case in patches}) == len(patches), "duplicate development patch case")
    for case in patches:
        row = allowed.get(case["case_id"])
        fixed = allowed.get(case["provenance"]["fixed_record_id"])
        require(
            row is not None and fixed is not None and row["pair_id"] == fixed["pair_id"]
            and row["supervision"]["patch_eligibility"] == "eligible"
            and canonical_sha256({k: case[k] for k in ("language", "file", "context", "code")}) == row["supervision"]["input_sha256"]
            and sha256_text(case["reference_fixed_code"]) == fixed["provenance"]["content_sha256"],
            "patch case is outside the committed development cohort",
        )
    identities = {
        name: {"count": len(rows), "cases_sha256": case_set_sha256(rows)}
        for name, rows in (("detection", cases), ("patch", patches))
    }
    for name, identity in identities.items():
        require(identity["count"] > 0 and all(manifest[name].get(k) == v for k, v in identity.items()), f"wrong development {name} case identity")
    return cases, patches, identities


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def resources(output: Path, min_ram_gib: int) -> dict:
    require(output.parent.is_dir(), "create the output parent directory before preflight")
    require(not output.exists() and not output.is_symlink(), "export destination already exists")
    disk = shutil.disk_usage(output.parent).free
    lines = Path("/proc/meminfo").read_text().splitlines()
    memory = int(next(line.split()[1] for line in lines if line.startswith("MemAvailable:"))) * 1024
    # Account for the effective limit of a Linux container if one is configured.
    cgroup = Path("/sys/fs/cgroup")
    limit_path = cgroup / "memory.max"
    if limit_path.is_file():
        limit = limit_path.read_text().strip()
        if limit != "max":
            memory = min(memory, int(limit) - int((cgroup / "memory.current").read_text()))
    require(disk >= 24 * GIB, "export volume requires 24 GiB free with Foundation already staged")
    require(memory >= min_ram_gib * GIB, f"host requires {min_ram_gib} GiB available memory")
    return {"free_disk_gib": disk / GIB, "available_ram_gib": memory / GIB}
