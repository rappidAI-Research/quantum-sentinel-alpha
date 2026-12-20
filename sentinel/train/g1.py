"""Pinned-tokenizer verification and the owner-run, non-updating G1 GPU smoke."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sentinel.eval.backends import package_versions
from sentinel.hf_revision import pinned_digests
from sentinel.train.config import TrainConfig
from sentinel.train.data import TrainingData, encode_all, encoding_sha256

TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt")


def verify_tokenizer_directory(path: Path, config: TrainConfig) -> None:
    expected = pinned_digests(config.model_id, config.revision) or {}
    for name in TOKENIZER_FILES:
        if (name not in expected or not (path / name).is_file()
                or hashlib.sha256((path / name).read_bytes()).hexdigest() != expected[name].sha256):
            raise ValueError(f"{name} in the tokenizer directory does not match the pinned revision")


def gpu_smoke(config: TrainConfig, data: TrainingData) -> dict[str, Any]:
    import torch

    from sentinel.eval.cache_validation import selected_kernels
    from sentinel.eval.preflight import kernels_optimized, placement
    from sentinel.train.trainer import _to_tensors, apply_lora, load_foundation_model, objective_loss, seed_everything, verify_foundation

    if data.cohort and (not data.readiness_sha256 or not data.region_budget or not data.encoding_digests):
        raise ValueError("the reduced smoke requires the frozen CPU readiness receipt")
    if not torch.cuda.is_available():
        raise RuntimeError("G1 smoke needs a CUDA GPU")
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 2**30:
        raise RuntimeError("need at least 12 GiB free before G1 NF4 loading")
    torch.cuda.reset_peak_memory_stats()
    seed_everything(config.training.seed)
    base, tokenizer = load_foundation_model(config)
    result = verify_foundation(config)
    if result["revision"] != config.revision:
        raise RuntimeError("G1 smoke loaded unexpected foundation files")
    devices = placement(base)
    if devices["offloading"] or set(devices["parameters_by_device"]) != {"cuda"}:
        raise RuntimeError(f"G1 smoke found unexpected model placement: {devices}")
    kernels = selected_kernels(base)
    if kernels_optimized(kernels) is not True or len(kernels or {}) != 4:
        raise RuntimeError("G1 smoke needs the verified optimized Gated DeltaNet kernels")

    examples, dropped = encode_all(tokenizer, data.train, config.data.max_seq_len, config.data.end_of_turn,
                                   region_budget=data.region_budget)
    if dropped:
        raise ValueError(f"G1 smoke would drop {len(dropped)} examples")
    if data.cohort:
        validation, excluded = encode_all(tokenizer, data.validation, config.data.max_seq_len, config.data.end_of_turn,
                                          region_budget=data.region_budget)
        if excluded or data.encoding_digests != {"train": encoding_sha256(examples), "validation": encoding_sha256(validation)}:
            raise ValueError("live smoke tokenization differs from the frozen CPU audit")
    model, targets = apply_lora(base, config, config.training.gradient_checkpointing)
    model.train()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    losses = {}
    for task in data.tasks:
        example = max((e for e in examples if e.task == task), key=lambda e: len(e.input_ids))
        inputs = _to_tensors([example], pad_id, model.device)
        loss = objective_loss(model, inputs, [example], config.objective)
        if not math.isfinite(float(loss.detach())):
            raise RuntimeError(f"G1 smoke: non-finite {task} loss")
        loss.backward()
        gradients = [param.grad for param in model.parameters() if param.requires_grad and param.grad is not None]
        if not gradients or not all(bool(torch.isfinite(grad).all()) for grad in gradients):
            raise RuntimeError(f"G1 smoke: missing or non-finite {task} gradients")
        losses[task] = {"tokens": len(example.input_ids), "loss": float(loss.detach())}
        model.zero_grad(set_to_none=True)
    return {"status": "passed", "optimizer_steps": 0, "data_sha256": data.sha256, "revision": config.revision,
            **({"readiness_sha256": data.readiness_sha256} if data.cohort else {}),
            "packages": package_versions(), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "lora_modules": len(targets), "tasks": losses, "kernels": kernels}


def check_gpu_smoke(path: Path, config: TrainConfig, data: TrainingData) -> None:
    import torch

    run = json.loads(path.read_text(encoding="utf-8"))
    if (run.get("status"), run.get("optimizer_steps"), run.get("data_sha256"), run.get("revision")) != (
        "passed", 0, data.sha256, config.revision,
    ):
        raise ValueError("the G1 smoke report does not match the authorized training setup")
    if data.cohort and (not data.readiness_sha256 or run.get("readiness_sha256") != data.readiness_sha256):
        raise ValueError("the G1 smoke report belongs to a different CPU readiness receipt")
    if (not torch.cuda.is_available() or run.get("gpu") != torch.cuda.get_device_name()
            or run.get("packages") != package_versions() or run.get("cuda") != torch.version.cuda):
        raise ValueError("run the G1 smoke on the current GPU and software environment")


@contextmanager
def exclusive_training_run(config: TrainConfig, *, resume: bool, experiment: str = "G1 seed") -> Iterator[None]:
    """One writer per seed, including after a hard stop that left no run.json."""
    import fcntl

    from sentinel.train.trainer import _checkpoints

    directory = config.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another invocation owns {directory}") from exc
        run = directory / "run.json"
        if run.exists() and json.loads(run.read_text(encoding="utf-8")).get("status") == "completed":
            raise ValueError(f"this {experiment} is already trained; use the evaluation stage")
        checkpoints = _checkpoints(directory)
        if checkpoints and not resume:
            raise ValueError(f"this {experiment} has a saved checkpoint; recover with --resume")
        if not checkpoints and run.exists():
            raise ValueError("this attempt has no checkpoint; archive its run directory before retrying")
        if resume and not checkpoints:
            raise ValueError(f"{directory} has no resumable optimizer checkpoint")
        yield
