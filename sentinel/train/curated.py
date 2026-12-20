"""Offline preflight and isolated patch-only entry point for the frozen E2 Curated extension."""
from __future__ import annotations

import argparse
from dataclasses import replace
from importlib import metadata
import json
import math
import os
from pathlib import Path
import shutil

from sentinel import strict_json
from sentinel.eval.dso2 import guard_tree
from sentinel.eval.g1_compatibility import decode, load_tokenizer
from sentinel.garden import curated_pairs, regression_pairs as rp
from sentinel.train import trainer
from sentinel.train.config import E2_CONFIG, PROJECT_ROOT, load_train_config, matching_modules
from sentinel.train.data import TrainingData, encode_target, encoding_sha256
from sentinel.train.g1 import exclusive_training_run

CONFIG = PROJECT_ROOT / "configs/train/e2_curated_patch.json"
PIN = "f035a2d01266127c25f5f23380842de031f4e516950a581e3da9a2d3455c3144"
ROOT = PROJECT_ROOT / "artifacts/garden"
MODULES = CONFIG.with_name("ornith15_9b_linear_modules.txt")


def configuration():
    spec = strict_json.loads(rp.six.checked(CONFIG, PIN))
    rp.six.checked(E2_CONFIG, spec["e2_sha256"])
    rp.six.checked(PROJECT_ROOT / "configs/model/foundation.yaml", spec["foundation_sha256"])
    base = load_train_config(E2_CONFIG)
    lines = rp.six.checked(MODULES, spec["modules_sha256"]).decode().splitlines()
    shapes = {name: int(i) + int(o) for name, i, o in
              (line.split() for line in lines if line and not line.startswith("#"))}
    names = matching_modules(base.lora.target_modules, list(shapes))
    if len(names) != base.lora.expected_target_count or base.init_adapter or base.training.max_steps:
        raise ValueError("unexpected E2 architecture or schedule")
    config = replace(base, path=CONFIG, sha256=PIN, run_name=spec["profile"],
                     output_dir=PROJECT_ROOT / spec["output_dir"],
                     data=replace(base.data, tasks=tuple(spec["tasks"]),
                                  garden_config="data/garden/regression_pairs/curated.json"),
                     objective=None, training=replace(base.training, num_epochs=spec["num_epochs"],
                                                       keep_last_checkpoints=spec["keep_last_checkpoints"]))
    return config, spec, base.lora.rank * sum(shapes[name] for name in names)


def examples(root, spec):
    if spec["curated_manifest_sha256"] != curated_pairs.PIN:
        raise ValueError("curated release drift")
    doc = curated_pairs.reference()
    first = root / "quality_repairs/internal/train.patch.chat.jsonl"
    second = root / "regression_pairs/curated.patch.chat.jsonl"
    guard_tree(first)
    guard_tree(second)
    raw = rp.six.checked(first, spec["six_sha256"])
    six = [strict_json.loads(line) for line in raw.splitlines()]
    proofs = rp.six.reference()["additions"]
    if ([x["record_id"] for x in six] != sorted(proofs) or
            any(rp.canonical_sha256(x) != proofs[x["record_id"]]["example_sha256"] for x in six)):
        raise ValueError("wrong Tier A inputs")
    rows = six + rp.read_additions(second, doc)
    rp.unique(rows)
    if len(rows) != spec["rows"] or any(
        x["training_approved"] is not True or x["split"] != "train" or x["task"] != "patch"
        or [t["role"] for t in x["messages"]] != ["system", "user", "assistant"] for x in rows
    ):
        raise ValueError("invalid private patch cohort")
    return rows


def preflight(tokenizer_dir, root=ROOT):
    cfg, spec, parameters = configuration()
    rows = examples(root, spec)
    tok, identity = load_tokenizer(tokenizer_dir, offline=True, config=cfg)
    encoded = []
    for row in rows:
        item = encode_target(tok, row, cfg.data.end_of_turn, verify_boundary=True)
        target = item.labels[item.prompt_tokens:]
        if (len(item.input_ids) > cfg.data.max_seq_len or target[-1] != identity["stop_ids"][0]
                or set(target[:-1]).intersection(tok.all_special_ids)
                or decode(tok, target[:-1]) != row["messages"][-1]["content"]
                or row["messages"][1]["content"] not in decode(tok, item.input_ids[:item.prompt_tokens])):
            raise ValueError("lossy patch encoding")
        encoded.append(item)
    digests = {"train": encoding_sha256(encoded), "validation": encoding_sha256([])}
    if digests["train"] != spec["encoding_sha256"]:
        raise ValueError("token identity mismatch")
    ids = tuple(row["record_id"] for row in rows)
    binding = rp.canonical_sha256({"rows": rows, "encoding": digests, "profile": PIN})
    repos = set(rp.sources()) | {x["repository"] for x in rp.six.inventory()}
    data = TrainingData(rows, [], binding, ids, len(repos), tasks=cfg.data.tasks,
                        examples_by_task={"train": {"patch": len(rows)}, "validation": {}},
                        encoding_digests=digests)
    t = cfg.training
    steps = math.ceil(len(rows) / (t.micro_batch_size * t.gradient_accumulation_steps))
    report = dict(rows=len(rows), validation_rows=0, repositories=len(repos), parameters_lora=parameters,
                  max_length=max(len(x.input_ids) for x in encoded),
                  tokens_per_epoch=sum(len(x.input_ids) for x in encoded),
                  supervised_per_epoch=sum(len(x.labels) - x.prompt_tokens for x in encoded),
                  steps_per_epoch=steps, total_steps=t.num_epochs * steps,
                  checkpoint_estimate_mib=round(12 * parameters / 2**20, 1),
                  checkpoint_retention=t.keep_last_checkpoints,
                  provenance=trainer.checkpoint_provenance(cfg, data))
    return cfg, data, report


def check_checkpoint(path, expected, steps):
    guard_tree(path)
    trainer.verify_checkpoint_files(path)
    trainer.check_resume_provenance(path, expected)
    required = ("trainer_state.pt", "state.json", "adapter/adapter_config.json",
                "adapter/adapter_model.safetensors", "adapter/training_run.json")
    if any(not (path / f).is_file() or not (path / f).stat().st_size for f in required):
        raise ValueError("incomplete checkpoint")
    state = strict_json.loads((path / "state.json").read_bytes())
    step = state["step"]
    if type(step) is not int or not 0 < step <= steps or path.name != f"step-{step:06d}":
        raise ValueError("invalid checkpoint step")
    meta = strict_json.loads((path / "adapter/training_run.json").read_bytes())
    if meta != trainer.curated_metadata(expected, step):
        raise ValueError("wrong adapter metadata")
    return step


def inspect_run(cfg, report):
    guard_tree(cfg.output_dir)
    paths = trainer._checkpoints(cfg.output_dir)
    directory = cfg.output_dir / "checkpoints"
    if directory.exists() and any(p not in paths and not p.name.endswith(".tmp") for p in directory.iterdir()):
        raise ValueError("unrecognized checkpoint entry")
    verified = []
    for path in paths:
        step = check_checkpoint(path, report["provenance"], report["total_steps"])
        state = strict_json.loads((path / "state.json").read_bytes())
        epoch, offset = divmod(step - 1, report["steps_per_epoch"])
        batch = min(report["rows"], (offset + 1) * cfg.training.gradient_accumulation_steps)
        positions = {(epoch, batch)}
        if batch == report["rows"]:
            positions.add((epoch + 1, 0))
        if (state["epoch"], state["batch_in_epoch"]) not in positions:
            raise ValueError("checkpoint cursor differs from E2 schedule")
        verified.append(step)
    return verified


def dependencies():
    packages = {}
    for name in ("transformers", "torch", "peft", "accelerate", "safetensors", "bitsandbytes",
                 "flash-linear-attention", "causal-conv1d"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return packages


def runtime(cfg, packages):
    missing = [k for k, v in packages.items() if not v]
    if missing:
        raise RuntimeError("missing training packages: " + ", ".join(missing))
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("NF4 training requires a BF16-capable CUDA environment")
    trainer.verify_foundation(cfg)
    return torch.cuda.mem_get_info()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "checkpoint", "runtime", "train", "resume"])
    args = parser.parse_args()
    if args.action in {"train", "resume"} and os.getenv("E2_CURATED_TRAIN_APPROVED") != "1":
        parser.error("training is disabled without explicit E2_CURATED_TRAIN_APPROVED=1")
    if args.action in {"check", "checkpoint"}:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.umask(0o077)
    cfg, data, report = preflight(Path(os.environ["SENTINEL_FOUNDATION_DIR"]))
    report["dependencies"] = dependencies()
    report["checkpoints"] = inspect_run(cfg, report)
    report["free_project_bytes"] = shutil.disk_usage(PROJECT_ROOT).free
    if args.action in {"checkpoint", "resume"} and not report["checkpoints"]:
        parser.error("no complete curated checkpoint")
    if args.action in {"runtime", "train", "resume"}:
        report["free_cuda_bytes"] = runtime(cfg, report["dependencies"])
    print(json.dumps(report, sort_keys=True))
    if args.action in {"train", "resume"}:
        resume = args.action == "resume"
        with exclusive_training_run(cfg, resume=resume, experiment=cfg.run_name):
            inspect_run(cfg, report)
            if not resume and any(p.name != "training.lock" for p in cfg.output_dir.iterdir()):
                raise ValueError("fresh output directory required")
            trainer.train(cfg, data, resume=resume, project_root=PROJECT_ROOT,
                          model_loader=lambda c: trainer.load_pinned_causal_lm(
                              c.model_id, c.revision, c.quantization, local_files_only=True))


if __name__ == "__main__":
    main()
