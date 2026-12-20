"""One-update Ornith resume diagnostic using the original smoke checkpoint and budget ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import sys
from dataclasses import replace
from pathlib import Path

from sentinel.eval.research_budget import write_json
from sentinel.train import trainer
from sentinel.train import v81_smoke as smoke

VERSION = "garden-v81-resume-check-1"
FOUNDATION = "ornith"
STAGES = ("reference", "repeat", "recovery")
MAX_HOURS = 0.75
EXTRA_APPROVAL = "GARDEN_V81_RESUME_EXTRA_APPROVED"
STEP1 = Path("checkpoints/step-000001")
TOLERANCE = smoke.ADAPTER_TOLERANCE


def fingerprint(value) -> str:
    """Hash tensor bits, dtype and shape, with stable typed encodings for scheduler and RNG containers."""
    import torch

    def encode(node):
        if isinstance(node, torch.Tensor):
            tensor = node.detach().cpu().contiguous()
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            return ["tensor", str(tensor.dtype), list(tensor.shape), hashlib.sha256(raw).hexdigest()]
        if isinstance(node, dict):
            return ["dict", [[encode(k), encode(node[k])] for k in sorted(node, key=lambda k: (type(k).__name__, k))]]
        if isinstance(node, (tuple, list)):
            return [type(node).__name__, [encode(v) for v in node]]
        return [type(node).__name__, node]
    return hashlib.sha256(json.dumps(encode(value), allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def live_state(model, optimizer, scheduler, state):
    import torch
    from peft import get_peft_model_state_dict

    return {"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "progress": vars(state)}


def checkpoint_state(path: Path):
    import torch
    from safetensors.torch import load_file

    trainer.verify_checkpoint_files(path)
    blob = torch.load(path / "trainer_state.pt", weights_only=True, map_location="cpu")
    if set(blob) != {"optimizer", "scheduler", "python_rng", "torch_rng", "cuda_rng"}:
        raise ValueError("unexpected checkpoint state fields")
    if not blob["optimizer"]["state"]:
        raise ValueError("the checkpoint has no AdamW moments")
    return {**blob, "adapter": load_file(str(path / "adapter/adapter_model.safetensors")),
            "progress": json.loads((path / "state.json").read_bytes())}


def exact_state(reference, actual):
    return {key: key in actual and fingerprint(value) == fingerprint(actual[key])
            for key, value in reference.items()}


def runtime_settings():
    import torch

    return {"torch_cuda": torch.version.cuda, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def batch_identities(batches):
    return [[(item.task, item.record_id) for item in batch] for batch in batches]


def planned_step(config, data, progress):
    from sentinel.train.data import EncodedExample, batches

    accumulation = config.training.gradient_accumulation_steps
    if (config.objective.pair_rank_weight or progress["step"] != 1 or progress["epoch"] != 0
            or progress["batch_in_epoch"] != accumulation):
        raise ValueError("the source checkpoint is not at the matched first optimizer boundary")
    rows = [EncodedExample(r["record_id"], [], [], task=r["task"]) for r in data.train]
    epoch = batches(rows, config.training.micro_batch_size, 0, config.training.seed)
    if len(epoch) != accumulation * 2:
        raise ValueError("the smoke must have two complete accumulation windows")
    return fingerprint(batch_identities(epoch[accumulation:]))


def optimizer_steps(snapshot, expected):
    state = snapshot["optimizer"]["state"]
    return bool(state) and all(value.get("step") is not None and float(value["step"]) == expected
                              and {"exp_avg", "exp_avg_sq"} <= value.keys() for value in state.values())



def step_learning_rates(config):
    if int(smoke.STEPS * config.training.warmup_ratio) != 0:
        raise ValueError("the two-step smoke schedule must have zero warmup steps")
    return {"before": config.training.learning_rate / 2, "after": 0.0}


class StepObserver:
    def __init__(self, path, anchor, anchor_sha256, provenance, sample_sha256, learning_rates, *, crash=False):
        self.path = path
        self.anchor = anchor
        self.anchor_sha256 = anchor_sha256
        self.provenance = provenance
        self.samples = sample_sha256
        self.learning_rates = learning_rates
        self.crash = crash

    def __call__(self, phase, model, optimizer, scheduler, state, batches):
        evidence = live_state(model, optimizer, scheduler, state)
        receipt = {"version": VERSION, "phase": phase, "anchor_sha256": self.anchor_sha256,
                   "sample_order_sha256": fingerprint(batch_identities(batches)), "micro_batches": len(batches),
                   "progress": {k: getattr(state, k) for k in ("step", "epoch", "batch_in_epoch")},
                   "learning_rate": [group["lr"] for group in optimizer.param_groups],
                   "scheduler_lr": scheduler.get_last_lr(), "runtime": runtime_settings()}
        names = {id(parameter): name for name, parameter in model.named_parameters()}
        receipt["optimizer_parameter_order"] = fingerprint(
            [[names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups])
        expected_step = 1 if phase == "before" else 2
        expected_lr = [self.learning_rates[phase]] * len(optimizer.param_groups)
        receipt["checks"] = {
            "sample_order": receipt["sample_order_sha256"] == self.samples,
            "scheduled_step": state.step == evidence["scheduler"]["last_epoch"] == expected_step,
            "learning_rate_valid": bool(expected_lr) and receipt["learning_rate"] == receipt["scheduler_lr"] == expected_lr,
            "optimizer_step_counters": optimizer_steps(evidence, expected_step),
        }
        if phase == "before":
            receipt["exact_restore"] = exact_state(self.anchor, evidence)
            receipt["checks"]["exact_restore"] = all(receipt["exact_restore"].values())
        elif phase == "after" and all(receipt["checks"].values()):
            receipt["checks"]["adapter_moved"] = fingerprint(evidence["adapter"]) != fingerprint(self.anchor["adapter"])
            if not receipt["checks"]["adapter_moved"]:
                write_json(self.path / f"{phase}.json", receipt)
                raise RuntimeError("no adapter tensor changed in the observed optimizer update")
            expected = {key: fingerprint(value) for key, value in evidence.items()}
            checkpoint = trainer.save_checkpoint(model, optimizer, scheduler, state, self.path, 1, self.provenance)
            stored = checkpoint_state(checkpoint)
            receipt["exact_serialization"] = {key: digest == fingerprint(stored[key]) for key, digest in expected.items()}
            receipt["checks"]["exact_serialization"] = all(receipt["exact_serialization"].values())
            receipt["checkpoint_sha256"] = checkpoint_digest(checkpoint)
        else:
            receipt["checks"]["exact_serialization"] = False
        write_json(self.path / f"{phase}.json", receipt)
        if not all(receipt["checks"].values()):
            raise RuntimeError(f"resume diagnostic failed at {phase}: {receipt['checks']}")
        if phase == "after" and self.crash:
            # The observation is outside checkpoints/. The training branch still has only Step 1.
            os.kill(os.getpid(), signal.SIGKILL)


def checkpoint_digest(path):
    trainer.verify_checkpoint_files(path)
    return hashlib.sha256((path / trainer.CHECKSUMS).read_bytes()).hexdigest()


def compare_after(left, right):
    """Separate exact discrete state from numeric adapter and AdamW moment differences."""
    import torch

    def max_diff(a, b):
        if set(a) != set(b) or not a:
            return None
        maximum = 0.0
        for key in a:
            x, y = a[key], b[key]
            if (not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor) or x.dtype != y.dtype
                    or x.shape != y.shape or not x.numel()):
                return None
            delta = float((x.to(torch.float64) - y.to(torch.float64)).abs().max())
            if not math.isfinite(delta):
                return None
            maximum = max(maximum, delta)
        return maximum

    a, b = left["optimizer"], right["optimizer"]
    # Preserve the exact groups, counters and metadata. Compare only floating-point moments numerically.
    names = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
    moments = {name: max_diff({k: v[name] for k, v in a["state"].items() if name in v},
                              {k: v[name] for k, v in b["state"].items() if name in v})
               for name in names if name != "max_exp_avg_sq" or
               any(name in v for state in (a, b) for v in state["state"].values())}
    def discrete(state):
        return {"param_groups": state["param_groups"],
                "state": {key: {k: v for k, v in entry.items() if k not in names}
                          for key, entry in state["state"].items()}}
    exact = exact_state({key: left[key] for key in ("scheduler", "python_rng", "torch_rng", "cuda_rng", "progress")}, right)
    exact["optimizer_groups_and_steps"] = fingerprint(discrete(a)) == fingerprint(discrete(b))
    adapter = max_diff(left["adapter"], right["adapter"])
    numeric = [adapter, *moments.values()]
    return {"exact": exact, "adapter_max_abs_diff": adapter, "moment_max_abs_diff": moments,
            "tolerance": TOLERANCE, "passed": all(exact.values()) and all(x is not None and x <= TOLERANCE for x in numeric)}


def checkpoint_home(attempt):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", attempt):
        raise ValueError("invalid diagnostic attempt name")
    return smoke.ROOT / smoke.ARMS[FOUNDATION] / "resume-check" / attempt


def history():
    return smoke.ROOT / smoke.ARMS[FOUNDATION] / "uninterrupted"


def stage_path(home, stage):
    return home / ("reference-run" if stage == "reference" else "interrupted-run")


def read_json(path):
    return json.loads(path.read_bytes())


def status():
    path = smoke.LEDGER / "budget.json"
    if not path.is_file():
        raise ValueError(f"the original combined smoke ledger is missing: {path}")
    ledger = read_json(path)
    spent = sum(row["seconds"] for row in ledger["attempts"])
    remaining = max(0.0, smoke.COMBINED_HOURS * 3600 - spent)
    return {"used_seconds": spent, "remaining_original_seconds": remaining, "active": ledger["active"],
            "hourly_usd": ledger["hourly_usd"]}


def diagnostic_limit(ledger, hours, extra_hours):
    if not (math.isfinite(hours) and 0 < hours <= MAX_HOURS and math.isfinite(extra_hours)
            and 0 <= extra_hours <= MAX_HOURS):
        raise ValueError(f"each diagnostic and any approved total extension is capped at {MAX_HOURS} hours")
    if extra_hours and os.environ.get(EXTRA_APPROVAL) != "1":
        raise ValueError(f"the original allowance may only be extended with {EXTRA_APPROVAL}=1")
    ceiling = (smoke.COMBINED_HOURS + extra_hours) * 3600
    if ceiling - ledger.elapsed() < hours * 3600:
        raise ValueError("insufficient cumulative smoke budget for the requested reservation; inspect budget first")
    return min(ceiling, ledger.elapsed() + hours * 3600)


def supervise(attempt, hours, extra_hours, hourly, tokenizer_dir):
    smoke.require_approval()
    from sentinel.train.v81_preflight import REFERENCE

    home = checkpoint_home(attempt)
    if not REFERENCE.is_file():
        raise ValueError("the original frozen runtime reference is required")
    if not (smoke.LEDGER / "budget.json").is_file():
        raise ValueError("the original combined smoke ledger is required")
    with smoke.combined_budget(hourly) as ledger:
        names = {row["name"] for row in ledger.ledger["attempts"] if row["stage"] == "smoke"}
        if not {f"{smoke.VERSION}:{arm}" for arm in smoke.ARMS.values()} <= names:
            raise ValueError("the combined ledger must include both original smoke runs")
        ledger.limit_seconds = diagnostic_limit(ledger, hours, extra_hours)
        source = history() / STEP1
        anchor = checkpoint_digest(source)
        home.mkdir(parents=True, exist_ok=False)
        hashes = {"source_step1": anchor, "runtime_reference": hashlib.sha256(REFERENCE.read_bytes()).hexdigest()}
        write_json(home / "binding.json", {"version": VERSION, "hashes": hashes, "requested_hours": hours,
                                          "extra_hours": extra_hours, "git": trainer.git_state(smoke.PROJECT_ROOT)})
        for stage in STAGES[:2]:
            target = stage_path(home, stage) / STEP1
            shutil.copytree(source, target)
            if checkpoint_digest(target) != anchor:
                raise ValueError("copied checkpoint differs from its verified source")
        for stage in STAGES:
            command = [sys.executable, "-B", "-m", "sentinel.train.v81_resume", "_worker",
                       "--attempt", attempt, "--stage", stage]
            if tokenizer_dir is not None:
                command += ["--tokenizer-dir", str(tokenizer_dir)]
            code = ledger.run(command, "smoke", f"{VERSION}:{attempt}:{stage}")
            expected = -signal.SIGKILL if stage == "repeat" else 0
            if (code != expected or not all((home / stage / name).is_file()
                                           for name in ("before.json", "after.json"))):
                observations = {phase: read_json(home / stage / f"{phase}.json")
                                for phase in ("before", "after") if (home / stage / f"{phase}.json").is_file()}
                outcome = "worker_incomplete"
                if observations.get("before", {}).get("checks", {}).get("exact_restore") is False:
                    outcome = "restore_mismatch"
                elif any(value is False for value in observations.get("after", {}).get("exact_serialization", {}).values()):
                    outcome = "serialization_mismatch"
                write_json(home / "failure.json", {"stage": stage, "exit": code, "outcome": outcome})
                raise SystemExit(f"{stage} failed (exit {code}); inspect {home / stage}")
            if checkpoint_digest(source) != anchor or checkpoint_digest(stage_path(home, stage) / STEP1) != anchor:
                raise ValueError("Step 1 changed during the diagnostic")
    return report(home)


def worker(attempt, stage, tokenizer_dir, seconds):
    smoke.require_approval()
    active = read_json(smoke.LEDGER / "budget.json").get("active") if (smoke.LEDGER / "budget.json").exists() else None
    if (not active or seconds is None or active["name"] != f"{VERSION}:{attempt}:{stage}"
            or active.get("stage") != "smoke" or active["limit_seconds"] != seconds):
        raise SystemExit("the resume diagnostic worker requires the shared smoke budget reservation")
    signal.setitimer(signal.ITIMER_REAL, seconds)
    from sentinel.train import garden_v8, v81_preflight
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    arm = smoke.ARMS[FOUNDATION]
    home = checkpoint_home(attempt)
    binding = read_json(home / "binding.json")
    if (binding["git"] != trainer.git_state(smoke.PROJECT_ROOT)
            or binding["hashes"]["runtime_reference"] != hashlib.sha256(v81_preflight.REFERENCE.read_bytes()).hexdigest()):
        raise ValueError("runtime reference or commit changed")
    if stage == "reference" and not v81_preflight.run([arm], gpu=True, smoke=True)["ready"]:
        raise ValueError("the diagnostic GPU preflight failed")
    base = load_train_config(GARDEN_V81_CONFIGS[arm])
    config = replace(smoke.scratch_config(base, "uninterrupted"), output_dir=stage_path(home, stage))
    anchor_path = config.output_dir / STEP1
    anchor_hash = binding["hashes"]["source_step1"]
    if trainer._checkpoints(config.output_dir) != [anchor_path] or checkpoint_digest(anchor_path) != anchor_hash:
        raise ValueError("the diagnostic branch must contain just the identical Step-1 checkpoint")
    tokenizer = garden_v8._tokenizer(base, tokenizer_dir)
    data = smoke.scratch_data(base, tokenizer)
    expected = trainer.checkpoint_provenance(config, data)
    trainer.check_resume_provenance(anchor_path, expected)
    anchor = checkpoint_state(anchor_path)
    if not anchor["cuda_rng"]:
        raise ValueError("the source smoke checkpoint must include its CUDA RNG state")
    observer = StepObserver(home / stage, anchor, anchor_hash, expected, planned_step(config, data, anchor["progress"]),
                            step_learning_rates(config), crash=stage == "repeat")
    result = trainer.train(config, data, resume=True, project_root=smoke.PROJECT_ROOT, smoke_observer=observer)
    return 0 if result["status"] == "completed" else 3


def classify(exact_controls, numerical_control, recovered, replay):
    if not exact_controls or not all(all(result["exact"].values()) for result in (numerical_control, recovered, replay)):
        return "state_or_execution_mismatch"
    if not numerical_control["passed"]:
        return "numerical_control_exceeds_threshold"
    if not recovered["passed"] or not replay["passed"]:
        return "recovery_exceeds_threshold"
    return "controlled_resume_passed"


def report(home, *, persist=True):
    receipts = {stage: {phase: read_json(home / stage / f"{phase}.json") for phase in ("before", "after")}
                for stage in STAGES}
    hashes = read_json(home / "binding.json")["hashes"]
    snapshots = {}
    for stage, phases in receipts.items():
        for phase, receipt in phases.items():
            if (receipt["version"] != VERSION or receipt["phase"] != phase or not all(receipt["checks"].values())
                    or receipt["anchor_sha256"] != hashes["source_step1"]):
                raise ValueError(f"incomplete {stage} {phase} observation")
        checkpoint = home / stage / "checkpoints/step-000002"
        if checkpoint_digest(checkpoint) != phases["after"]["checkpoint_sha256"]:
            raise ValueError(f"{stage} endpoint no longer matches its observation")
        snapshots[stage] = checkpoint_state(checkpoint)
    exact_controls = all(receipts[stage][phase][field] == receipts["reference"][phase][field]
                         for stage in STAGES for phase in ("before", "after")
                         for field in ("runtime", "progress", "sample_order_sha256", "learning_rate", "scheduler_lr",
                                       "optimizer_parameter_order"))
    numerical_control = compare_after(snapshots["reference"], snapshots["repeat"])
    recovered = compare_after(snapshots["reference"], snapshots["recovery"])
    replay = compare_after(snapshots["repeat"], snapshots["recovery"])
    outcome = classify(exact_controls, numerical_control, recovered, replay)
    result = {"version": VERSION, "outcome": outcome, "exact_controls": exact_controls, "observations": receipts,
              "numerical_control": numerical_control, "reference_vs_recovery": recovered, "repeat_vs_recovery": replay,
              "historical_smoke_criteria_changed": False}
    if persist:
        write_json(home / "diagnostic_report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sentinel.train.v81_resume")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("budget")
    run = sub.add_parser("run")
    run.add_argument("--attempt", required=True)
    run.add_argument("--max-hours", type=float, default=MAX_HOURS)
    run.add_argument("--extra-hours", type=float, default=0.0)
    run.add_argument("--hourly-usd", type=float, default=smoke.HOURLY_USD)
    run.add_argument("--tokenizer-dir", type=Path)
    work = sub.add_parser("_worker")
    work.add_argument("--attempt", required=True)
    work.add_argument("--stage", choices=STAGES, required=True)
    work.add_argument("--tokenizer-dir", type=Path)
    work.add_argument("--seconds", type=float, required=True)
    work.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    if args.command == "_worker":
        return worker(args.attempt, args.stage, args.tokenizer_dir, args.seconds)
    if args.command == "budget":
        print(json.dumps(status(), indent=2))
        return 0
    result = supervise(args.attempt, args.max_hours, args.extra_hours, args.hourly_usd, args.tokenizer_dir)
    print(json.dumps(result, indent=2))
    return 0 if result["outcome"] == "controlled_resume_passed" else 4


if __name__ == "__main__":
    raise SystemExit(main())
