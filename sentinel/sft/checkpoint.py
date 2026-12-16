"""Checkpoint management: atomic, checksummed checkpoints bound to the run's configuration and data.

Layout (the one the evaluation backends already verify, `sentinel.eval.backends.describe_adapter`):

    <output_dir>/checkpoints/step-NNNNNN/
        adapter/adapter_model.safetensors, adapter_config.json, training_run.json
        trainer_state.pt     optimizer, scheduler and RNG state (loaded with weights_only=True)
        state.json           step, epoch, position in the epoch, loss history, evaluations
        binding.json         config digest, data binding, model id and revision
        checksums.json       SHA-256 of every other file

A checkpoint becomes visible only once complete (written to `.tmp`, then renamed). Resuming verifies the
checksums and requires an identical binding; anything else is refused, never repaired.
"""

from __future__ import annotations

import json
import random
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sentinel.train.trainer import CHECKSUMS, _file_digests, save_adapter, verify_checkpoint_files

_NAME = re.compile(r"^step-\d{6}$")


class CheckpointMismatch(RuntimeError):
    pass


@dataclass
class RunState:
    step: int = 0
    epoch: int = 0
    batch_in_epoch: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    evaluations: list[dict[str, Any]] = field(default_factory=list)


def checkpoints(output_dir: Path) -> list[Path]:
    root = output_dir / "checkpoints"
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and _NAME.match(p.name) and (p / CHECKSUMS).is_file())


def save(model: Any, optimizer: Any, scheduler: Any, state: RunState, output_dir: Path, keep: int,
         binding: dict[str, Any]) -> Path:
    import torch

    path = output_dir / "checkpoints" / f"step-{state.step:06d}"
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    save_adapter(model, tmp / "adapter")
    (tmp / "adapter" / "training_run.json").write_text(json.dumps(
        {"base_model": binding["model_id"], "base_revision": binding["revision"], "pipeline": "sentinel.sft",
         "config_sha256": binding["config_sha256"], "data_binding_sha256": binding["data_binding_sha256"],
         "checkpoint_step": state.step}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
               tmp / "trainer_state.pt")
    (tmp / "state.json").write_text(json.dumps(asdict(state), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (tmp / "binding.json").write_text(json.dumps(binding, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (tmp / CHECKSUMS).write_text(json.dumps(_file_digests(tmp), indent=2, sort_keys=True), encoding="utf-8")
    if path.exists():  # a written checkpoint is never replaced
        shutil.rmtree(tmp)
        raise CheckpointMismatch(f"{path} already exists")
    tmp.rename(path)
    for old in checkpoints(output_dir)[:-keep]:
        shutil.rmtree(old)
    return path


def verify(path: Path, binding: dict[str, Any]) -> RunState:
    """Checksums and binding of a checkpoint; returns its state without loading any tensor. A damaged checkpoint is
    a CheckpointMismatch that says how to continue (it is never repaired)."""
    try:
        verify_checkpoint_files(path)
        found = json.loads((path / "binding.json").read_text(encoding="utf-8"))
        state = json.loads((path / "state.json").read_text(encoding="utf-8"))
    except (RuntimeError, ValueError, OSError) as exc:
        earlier = [p.name for p in checkpoints(path.parent.parent) if p.name < path.name]
        raise CheckpointMismatch(
            f"{path.name} is damaged ({exc}). It is never repaired: move it out of {path.parent} (keep it for "
            f"inspection) and resume again" + (f", which continues from {earlier[-1]}" if earlier else "")
            + ", or start a new run directory") from exc
    changed = sorted(k for k in set(found) | set(binding) if found.get(k) != binding.get(k))
    if changed:
        raise CheckpointMismatch(f"{path.name} was written for different {', '.join(changed)}; start a new run directory")
    return RunState(**state)


def load(model: Any, optimizer: Any, scheduler: Any, path: Path, binding: dict[str, Any]) -> RunState:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = verify(path, binding)
    set_peft_model_state_dict(model, load_file(str(path / "adapter" / "adapter_model.safetensors")))
    blob = torch.load(path / "trainer_state.pt", weights_only=True)
    optimizer.load_state_dict(blob["optimizer"])
    scheduler.load_state_dict(blob["scheduler"])
    random.setstate(blob["python_rng"])
    torch.set_rng_state(blob["torch_rng"])
    if blob["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(blob["cuda_rng"])
    return state


def final_adapter(output_dir: Path, binding: dict[str, Any]) -> Path:
    """The adapter of the completed run's last checkpoint (verified)."""
    run_file = output_dir / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8")) if run_file.is_file() else {}
    if run.get("status") != "completed":
        raise CheckpointMismatch("the run has not completed; there is no final adapter")
    path = output_dir / "checkpoints" / f"step-{run['state']['step']:06d}"
    verify(path, binding)
    return path / "adapter"
