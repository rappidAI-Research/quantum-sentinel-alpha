"""Read-only acceptance of existing Garden v8.1 GPU qualification evidence."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from sentinel.train import trainer
from sentinel.train import v81_preflight as preflight
from sentinel.train import v81_resume as resume
from sentinel.train import v81_smoke as smoke
from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

# The first implementation that produced the observed evidence format and the audited worker receipts.
DIAGNOSTIC_COMMIT = "2f5581302b22d081ff54b04f539ec8579959aa38"
VERSION = "garden-v81-gpu-qualification-1"
CHECKS = {"completed", "pinned_revision", "resumed_from_step_1", "step_1_states_equal",
          "training_changed_the_adapter", "resumed_adapter_matches", "optimizer_state_matches", "runtime_matches_reference"}
STATE = {"adapter", "optimizer", "scheduler", "python_rng", "torch_rng", "cuda_rng", "progress"}
STEP_CHECKS = {"sample_order", "scheduled_step", "learning_rate_valid", "optimizer_step_counters"}
STEP2 = Path("checkpoints/step-000002")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(f"GPU qualification: {reason}")


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def runtime_reference():
    frozen = resume.read_json(preflight.REFERENCE)
    require(frozen.get("version") == preflight.VERSION, "unknown frozen runtime reference")
    for name, check in (("packages", preflight.check_packages), ("gpu", preflight.check_gpu),
                        ("kernels", preflight.check_cuda_kernels)):
        live = check()
        detail = live["detail"]
        if name == "packages" and isinstance(detail, dict):
            detail = detail["versions"]
        require(live["status"] == "ok" and frozen[name] == detail, f"live {name} differs from the frozen runtime")
    return frozen


def check_run_versions(versions, frozen):
    require(all(frozen["packages"].get(k) and versions.get(k) == frozen["packages"][k]
                for k in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"))
            and versions.get("gpu") == frozen["gpu"]["name"]
            and versions.get("cuda") == frozen["kernels"]["torch_cuda"], "recorded run runtime differs")


def legacy(foundation, frozen):
    arm = smoke.ARMS[foundation]
    config = load_train_config(GARDEN_V81_CONFIGS[arm])
    path = smoke.ROOT / arm / "smoke_report.json"
    old = resume.read_json(path)
    roles = {"uninterrupted", "resumed"}
    require(old["version"] == smoke.VERSION and old["foundation"] == foundation and old["arm"] == arm
            and old["pinned_revision"] == config.revision
            and old["loaded_revisions"] == dict.fromkeys(roles, config.revision)
            and old["status"] == dict.fromkeys(roles, "completed"), f"{foundation} smoke identity differs")
    check_run_versions(old["versions"], frozen)
    require(set(old["checks"]) == CHECKS and all(type(value) is bool for value in old["checks"].values()),
            f"{foundation} smoke results are incomplete")
    require(old.get("passed") is all(old["checks"].values()), f"{foundation} smoke result is inconsistent")
    return config, old, sha256(path)


def ledger_attempts():
    doc = resume.read_json(smoke.LEDGER / "budget.json")
    require(doc["version"] == 1 and math.isfinite(doc["hourly_usd"]) and doc["hourly_usd"] > 0,
            "invalid combined smoke ledger")
    return doc["attempts"]


def require_ledger_attempts(names, outcomes):
    selected = [a for a in ledger_attempts() if a.get("stage") == "smoke" and a.get("name") in names]
    require([a["name"] for a in selected] == names and [a["outcome"] for a in selected] == outcomes
            and all(math.isfinite(a["seconds"]) and 0 < a["seconds"] <= a["limit_seconds"] for a in selected),
            "missing or invalid attempts in the combined smoke ledger")
    return selected


def check_observations(home, anchor, anchor_sha, config, frozen):
    accumulation = config.training.gradient_accumulation_steps
    lr = resume.step_learning_rates(config)
    runtime = resume.runtime_settings()
    require(runtime["torch_cuda"] == frozen["kernels"]["torch_cuda"], "diagnostic CUDA version differs")
    for stage in resume.STAGES:
        for phase in ("before", "after"):
            row = resume.read_json(home / stage / f"{phase}.json")
            before = phase == "before"
            field = "exact_restore" if before else "exact_serialization"
            checks = STEP_CHECKS | {field} | (set() if before else {"adapter_moved"})
            require(row["checks"] == dict.fromkeys(checks, True)
                    and all(value is True for value in row["checks"].values())
                    and row[field] == dict.fromkeys(STATE, True) and all(value is True for value in row[field].values()),
                    f"{stage}/{phase} is missing exact restoration or serialization evidence")
            require(row["version"] == resume.VERSION and row["phase"] == phase and row["anchor_sha256"] == anchor_sha
                    and row["runtime"] == runtime and is_sha(row["sample_order_sha256"])
                    and is_sha(row["optimizer_parameter_order"]) and row["micro_batches"] == accumulation
                    and row["progress"] == {"step": 1 if before else 2, "epoch": 0,
                                             "batch_in_epoch": accumulation * (1 if before else 2)}
                    and row["learning_rate"] == row["scheduler_lr"] == [lr[phase]] * len(anchor["optimizer"]["param_groups"]),
                    f"{stage}/{phase} resume observation is misbound")
            if before:
                samples = row["sample_order_sha256"]
                parameters = row["optimizer_parameter_order"]
            else:
                require(row["sample_order_sha256"] == samples and row["optimizer_parameter_order"] == parameters,
                        f"{stage} changed samples or optimizer parameter order")


def check_completed_branch(home, stage, binding, provenance, frozen):
    directory = resume.stage_path(home, stage)
    run = resume.read_json(directory / "run.json")
    require(run["status"] == "completed" and run["state"]["step"] == 2 and run["git"] == binding["git"]
            and Path(run["resumed_from"]).resolve() == (directory / resume.STEP1).resolve()
            and run["config"]["sha256"] == provenance["config_sha256"]
            and run["foundation"]["loaded_revision"] == provenance["base_revision"]
            and run["data"]["sha256"] == provenance["data_sha256"]
            and run["data"]["readiness_sha256"] == provenance["readiness_sha256"],
            f"{stage} training receipt differs from the diagnostic binding")
    check_run_versions(run["versions"], frozen)
    checkpoint = directory / STEP2
    trainer.check_resume_provenance(checkpoint, provenance)
    stored = resume.checkpoint_state(checkpoint)
    probe = resume.checkpoint_state(home / stage / STEP2)
    require(all(resume.exact_state({k: probe[k] for k in ("adapter", "optimizer", "scheduler")}, stored).values()),
            f"{stage} completed checkpoint does not match the observed update")
    return {"run_sha256": sha256(directory / "run.json"), "checkpoint_sha256": resume.checkpoint_digest(checkpoint)}


def controlled(attempt, base, old, frozen):
    require({k for k, v in old["checks"].items() if v is False} == {"optimizer_state_matches"},
            "controlled resume cannot replace another failed Ornith criterion")
    home = resume.checkpoint_home(attempt)
    require(home.resolve() == home.absolute() and not (home / "failure.json").exists(), "invalid diagnostic directory")
    binding = resume.read_json(home / "binding.json")
    require(binding["version"] == resume.VERSION and binding["git"] == {"commit": DIAGNOSTIC_COMMIT, "dirty": False}
            and binding["hashes"]["runtime_reference"] == sha256(preflight.REFERENCE), "diagnostic Git or runtime binding differs")
    names = [f"{resume.VERSION}:{attempt}:{stage}" for stage in resume.STAGES]
    attempts = require_ledger_attempts(names, ["exit 0", "exit -9", "exit 0"])
    source = resume.history() / resume.STEP1
    anchor_hash = binding["hashes"]["source_step1"]
    for path in (source, *(resume.stage_path(home, stage) / resume.STEP1 for stage in ("reference", "recovery"))):
        require(resume.checkpoint_digest(path) == anchor_hash, "Step-1 identity differs")
    config = smoke.scratch_config(base, "uninterrupted")
    provenance = resume.read_json(source / "provenance.json")
    plan = resume.read_json(preflight.PLANS / f"{smoke.ARMS['ornith']}.json")
    scratch_binding = {**plan["binding"], "smoke": True, "smoke_version": smoke.VERSION, "total_steps": smoke.STEPS,
                       "primary_total_steps": smoke.STEPS, "train_examples": smoke.EXAMPLES,
                       "validation_examples": smoke.VALIDATION, "dropped_overlength": {"train": [], "validation": []},
                       "parent_readiness_sha256": plan["readiness_sha256"]}
    require(provenance["garden_v8"] == scratch_binding and provenance["config_sha256"] == config.sha256
            and provenance["base_model"] == base.model_id and provenance["base_revision"] == base.revision
            and provenance["objective"] == config.objective.as_dict()
            and all(is_sha(provenance[k]) for k in ("data_sha256", "record_ids_sha256"))
            and set(provenance["encoding_digests"]) == {"train", "validation"}
            and all(is_sha(v) for v in provenance["encoding_digests"].values())
            and provenance["readiness_sha256"] == json_sha256(
                {"binding": scratch_binding, "encoding_digests": provenance["encoding_digests"]}),
            "source checkpoint differs from the reviewed Ornith scratch configuration")
    anchor = resume.checkpoint_state(source)
    accumulation = config.training.gradient_accumulation_steps
    require(bool(anchor["cuda_rng"]) and resume.optimizer_steps(anchor, 1)
            and anchor["scheduler"]["last_epoch"] == 1
            and {key: anchor["progress"][key] for key in ("step", "epoch", "batch_in_epoch")}
            == {"step": 1, "epoch": 0, "batch_in_epoch": accumulation}
            and anchor["scheduler"]["_last_lr"] == [resume.step_learning_rates(config)["before"]]
            and [group["lr"] for group in anchor["optimizer"]["param_groups"]] == anchor["scheduler"]["_last_lr"],
            "invalid GPU checkpoint anchor")
    check_observations(home, anchor, anchor_hash, config, frozen)
    for stage in resume.STAGES:
        checkpoint = home / stage / STEP2
        trainer.check_resume_provenance(checkpoint, provenance)
        endpoint = resume.checkpoint_state(checkpoint)
        require(resume.optimizer_steps(endpoint, 2) and endpoint["scheduler"]["last_epoch"] == 2
                and endpoint["scheduler"]["_last_lr"] == [0.0]
                and [group["lr"] for group in endpoint["optimizer"]["param_groups"]] == [0.0]
                and {key: endpoint["progress"][key] for key in ("step", "epoch", "batch_in_epoch")}
                == {"step": 2, "epoch": 0, "batch_in_epoch": accumulation * 2}
                and endpoint["cuda_rng"] is not None and len(endpoint["cuda_rng"]) == len(anchor["cuda_rng"])
                and resume.fingerprint(endpoint["adapter"]) != resume.fingerprint(anchor["adapter"]),
                f"{stage} checkpoint does not represent the Step-2 update")
    endpoints = {stage: check_completed_branch(home, stage, binding, provenance, frozen)
                 for stage in ("reference", "recovery")}
    report = resume.report(home, persist=False)
    require(report["outcome"] == "controlled_resume_passed" and report == resume.read_json(home / "diagnostic_report.json"),
            "controlled resume result does not reproduce from checkpoints and observations")
    return {"attempt": attempt, "source_step1_sha256": anchor_hash, "binding_sha256": sha256(home / "binding.json"),
            "report_sha256": sha256(home / "diagnostic_report.json"), "ledger_attempts_sha256": json_sha256(attempts),
            "completed": endpoints}


def verify(attempt=None):
    """Preserve historical Qwen acceptance and qualify only the audited alternative Ornith resume path."""
    names = {row["name"] for row in ledger_attempts() if row["stage"] == "smoke"}
    require({f"{smoke.VERSION}:{arm}" for arm in smoke.ARMS.values()} <= names,
            "the combined smoke ledger no longer contains both original runs")
    frozen = runtime_reference()
    _, qwen, qwen_sha = legacy("qwen", frozen)
    base, ornith, ornith_sha = legacy("ornith", frozen)
    require(qwen["passed"] is True, "the original Qwen smoke must pass")
    evidence = controlled(attempt, base, ornith, frozen) if attempt is not None else None
    require(ornith["passed"] is True or evidence is not None, "pass --resume-attempt for the verified Ornith run")
    return {"version": VERSION, "runtime_sha256": sha256(preflight.REFERENCE), "qwen_smoke_sha256": qwen_sha,
            "ornith_smoke_sha256": ornith_sha, "controlled_ornith": evidence}
