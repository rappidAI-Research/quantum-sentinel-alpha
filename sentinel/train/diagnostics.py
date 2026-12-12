"""Deterministic training diagnostics (CPU only, no model weights).

    python -m sentinel.train.diagnostics --config configs/train/qlora_ornith15_9b_v6.yaml \\
        [--tokenizer-dir DIR] [--log runs/train-v6.log | --run runs/train/<run>/run.json] [--window 126-175] --output report.json

Reproduces what a training run saw, from the same governance-checked data and the trainer's own
ordering (`sentinel.train.data.batches`, accumulation windows aligned to each epoch's start):
- the examples of every optimizer step, with their class (finding / no_finding / abstain / patch),
  and the class mix of any window of steps;
- the learning rate of every step (the trainer's cosine schedule with warmup);
- with `--tokenizer-dir`: how many supervised tokens each class contributes, where the decision token
  is, and how much of the training objective and of the validation loss it carries;
- with `--log` (every step) or `--run` (run.json: last 50 steps): the logged loss, gradient norm, clipped
  steps and validation results next to the reconstruction.

Nothing here trains, loads weights or reads an evaluation set.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from sentinel.train.config import NORMALIZED_OBJECTIVE, PROJECT_ROOT, load_train_config
from sentinel.train.data import DECISION_PREFIX, IGNORE_INDEX, EncodedExample, batches, example_windows, load_training_data, pair_batches, with_pairs

CLASSES = ("finding", "no_finding", "abstain", "patch")


def example_class(example: dict[str, Any]) -> str:
    """finding / no_finding / abstain for a detection example (from its reply), patch for a patch example."""
    if example.get("task", "detection") != "detection":
        return str(example["task"])
    return str(json.loads(example["messages"][-1]["content"])["decision"])


@dataclass
class OptimizerStep:
    step: int  # 1-based optimizer step
    epoch: int  # 0-based
    examples: list[tuple[str, str]] = field(default_factory=list)  # (task, record_id) in micro-batch order


def optimizer_steps(
    examples: list[EncodedExample],
    micro_batch_size: int,
    accumulation_steps: int,
    epochs: int,
    seed: int,
    max_steps: int | None = None,
    pair_mode: bool = False,
) -> list[OptimizerStep]:
    """The examples of every optimizer step, exactly as `trainer.train` groups them: per-epoch shuffle,
    accumulation windows aligned to the epoch start, a partial last window per epoch. With `pair_mode`
    (objective.pair_rank_weight > 0) a vulnerable/fixed pair is one micro-batch and steps count examples."""
    steps: list[OptimizerStep] = []
    for epoch in range(epochs):
        if pair_mode:
            micro = pair_batches(examples, epoch, seed)
            windows = example_windows(micro, accumulation_steps)
        else:
            micro = batches(examples, micro_batch_size, epoch, seed)
            windows = [(start, start + accumulation_steps) for start in range(0, len(micro), accumulation_steps)]
        for start, end in windows:
            if max_steps is not None and len(steps) >= max_steps:
                return steps
            steps.append(OptimizerStep(len(steps) + 1, epoch, [(e.task, e.record_id) for batch in micro[start:end] for e in batch]))
    return steps


def learning_rate(step: int, total_steps: int, warmup_ratio: float, peak: float) -> float:
    """Learning rate applied at optimizer step `step` (1-based): transformers' cosine schedule with linear
    warmup (`get_cosine_schedule_with_warmup`), stepped after each optimizer step."""
    current = step - 1
    warmup = int(total_steps * warmup_ratio)
    if current < warmup:
        return peak * current / max(1, warmup)
    progress = (current - warmup) / max(1, total_steps - warmup)
    return peak * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def window_mix(steps: list[OptimizerStep], classes: dict[tuple[str, str], str], first: int, last: int) -> dict[str, Any]:
    chosen = [s for s in steps if first <= s.step <= last]
    counts = Counter(classes[key] for s in chosen for key in s.examples)
    total = sum(counts.values())
    return {
        "steps": f"{first}-{last}",
        "epochs": sorted({s.epoch for s in chosen}),
        "examples": total,
        "by_class": {c: counts.get(c, 0) for c in CLASSES},
        "share": {c: round(counts.get(c, 0) / total, 3) if total else None for c in CLASSES},
    }


def decision_position(tokenizer: Any, reply_ids: list[int]) -> int | None:
    """Index (within the reply) of the token that decides finding / no_finding / abstain: the first token
    after the reply prefix `{"decision": "`, or None when the reply does not start with that prefix."""
    prefix = list(tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])
    return len(prefix) if reply_ids[: len(prefix)] == prefix and len(reply_ids) > len(prefix) else None


def token_report(tokenizer: Any, examples: list[dict[str, Any]], encoded: list[EncodedExample]) -> dict[str, Any]:
    """Supervised tokens per class, and the weight of the decision token in the objective.

    The trainer's loss is the mean over an example's supervised tokens (micro-batches of one example),
    averaged over the examples of a step; the validation loss is the token-weighted mean over all
    validation examples. Both are reported, so it is visible what each actually rewards."""
    by_class: dict[str, list[int]] = {c: [] for c in CLASSES}
    decision_tokens: dict[str, Counter[int]] = {c: Counter() for c in ("finding", "no_finding", "abstain")}
    missing_prefix = 0
    for example, enc in zip(examples, encoded):
        cls = example_class(example)
        supervised = [t for t in enc.labels if t != IGNORE_INDEX]
        by_class[cls].append(len(supervised))
        if cls in decision_tokens:
            position = decision_position(tokenizer, supervised)
            if position is None:
                missing_prefix += 1
            else:
                decision_tokens[cls][supervised[position]] += 1
    total_tokens = sum(sum(v) for v in by_class.values())
    detection = [n for c in ("finding", "no_finding", "abstain") for n in by_class[c]]
    return {
        "examples": {c: len(v) for c, v in by_class.items()},
        "median_reply_tokens": {c: median(v) if v else None for c, v in by_class.items()},
        "share_of_supervised_tokens": {c: round(sum(v) / total_tokens, 4) if total_tokens else None for c, v in by_class.items()},
        # one decisive token per detection example
        "decision_token_share_of_supervised_tokens": round(len(detection) / total_tokens, 4) if total_tokens else None,
        "decision_token_mean_weight_in_its_example": round(sum(1 / n for n in detection) / len(detection), 4) if detection else None,
        "decision_token_ids": {c: dict(v) for c, v in decision_tokens.items()},
        "detection_replies_without_decision_prefix": missing_prefix,
    }


def run_history(run: dict[str, Any], first: int, last: int, max_grad_norm: float) -> dict[str, Any]:
    """What the run logged inside the window (run.json keeps the last 50 log entries and all evaluations)."""
    history = [h for h in (run.get("state") or {}).get("history", []) if first <= h.get("step", 0) <= last]
    evaluations = (run.get("state") or {}).get("evaluations", [])
    return {
        "logged_steps": len(history),
        "loss": [h.get("loss") for h in history],
        "grad_norm": [h.get("grad_norm") for h in history],
        "clipped_steps": sum(1 for h in history if (h.get("grad_norm") or 0) > max_grad_norm),
        "validation_loss": [e for e in evaluations if first - 25 <= e["step"] <= last + 25],
    }


def run_from_log(text: str) -> dict[str, Any]:
    """The trainer's stdout log (one JSON object per optimizer step and per evaluation) as a run.json-shaped
    dict: unlike run.json, which keeps the last 50 steps, the log has every step."""
    history, evaluations = [], []
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "grad_norm" in entry:
            history.append(entry)
        elif "validation_loss" in entry:
            evaluations.append(entry)
    return {"state": {"history": history, "evaluations": evaluations}}


def report(config_path: Path, window: tuple[int, int], tokenizer_dir: Path | None = None, run_path: Path | None = None, log_path: Path | None = None,
           *, semantic_sidecar: Path | None = None, semantic_reviews: Path | None = None) -> dict[str, Any]:
    config = load_train_config(config_path)
    if config.data.cohort:
        raise ValueError("matched G1 cohort diagnostics require its frozen readiness audit")
    data = load_training_data(
        PROJECT_ROOT / config.data.garden_config,
        tasks=tuple(config.data.tasks),
        train_fraction=config.data.train_fraction,
        subset_seed=config.data.subset_seed,
        supervision_layer=config.data.supervision_layer,
        semantic_sidecar=semantic_sidecar,
        semantic_reviews=semantic_reviews,
        semantic_arm=config.data.semantic_arm,
    )
    classes = {(e.get("task", "detection"), e["record_id"]): example_class(e) for e in data.train}
    t = config.training
    # ordering needs only (task, record_id); no example is dropped at max_seq_len in the V6 data (checked with --tokenizer-dir)
    pair_mode = config.objective is not None and config.objective.pair_rank_weight > 0
    keys = with_pairs(
        [
            EncodedExample(
                record_id=e["record_id"], input_ids=[0], labels=[0], task=e.get("task", "detection"),
                decision=classes[(e.get("task", "detection"), e["record_id"])], decision_index=1,
            )
            for e in data.train
        ],
        data.pairs,
    )
    steps = optimizer_steps(keys, t.micro_batch_size, t.gradient_accumulation_steps, t.num_epochs, t.seed, t.max_steps, pair_mode)
    total = len(steps)
    # the epoch's shape comes from the uncapped first epoch, so a max_steps shorter than an epoch still reports it
    first_epoch = optimizer_steps(keys, t.micro_batch_size, t.gradient_accumulation_steps, 1, t.seed, None, pair_mode)
    per_epoch = len(first_epoch)
    first, last = window
    result: dict[str, Any] = {
        "config": str(config.path),
        "config_sha256": config.sha256,
        "data_sha256": data.sha256,
        "schedule": {
            "steps_per_epoch": per_epoch,
            "total_steps": total,
            "epoch_boundaries_after_steps": [per_epoch * (e + 1) for e in range(t.num_epochs - 1)],
            "last_window_of_epoch_micro_batches": None if pair_mode else math.ceil(len(keys) / t.micro_batch_size) - (per_epoch - 1) * t.gradient_accumulation_steps,
            "last_window_of_epoch_examples": len(first_epoch[-1].examples) if first_epoch else 0,
            "pair_mode": pair_mode,
            "learning_rate": {str(s): learning_rate(s, total, t.warmup_ratio, t.learning_rate) for s in sorted({1, first, last, *range(25, total + 1, 25), total})},
        },
        "overall_mix": window_mix(steps, classes, 1, total),
        "windows": [window_mix(steps, classes, a, min(a + 24, total)) for a in range(1, total + 1, 25)],
        "focus_window": window_mix(steps, classes, first, last),
        "focus_steps": [
            {"step": s.step, "epoch": s.epoch, **{c: sum(1 for k in s.examples if classes[k] == c) for c in CLASSES}} for s in steps if first <= s.step <= last
        ],
    }
    if tokenizer_dir is not None:
        from transformers import AutoTokenizer

        from sentinel.train.data import encode_all

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        normalized = config.objective is not None and config.objective.normalization == NORMALIZED_OBJECTIVE
        train_encoded, dropped = encode_all(tokenizer, data.train, config.data.max_seq_len, config.data.end_of_turn, normalized=normalized)
        if dropped:
            result["warning"] = f"{len(dropped)} train examples exceed max_seq_len; the reconstruction above includes them"
        validation_encoded, _ = encode_all(tokenizer, data.validation, config.data.max_seq_len, config.data.end_of_turn, normalized=normalized)
        result["tokens"] = {"train": token_report(tokenizer, data.train, train_encoded), "validation": token_report(tokenizer, data.validation, validation_encoded)}
        if normalized:
            from sentinel.train.field_objective import audit

            result["normalized_objective"] = {"train": audit(train_encoded, config.objective.decision_group_share),
                                              "validation": audit(validation_encoded, config.objective.decision_group_share)}
    if log_path is not None:
        result["run"] = run_history(run_from_log(log_path.read_text(encoding="utf-8")), first, last, t.max_grad_norm)
    elif run_path is not None:
        result["run"] = run_history(json.loads(run_path.read_text(encoding="utf-8")), first, last, t.max_grad_norm)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--window", default="126-175", help="optimizer steps to inspect, e.g. 126-175")
    parser.add_argument("--tokenizer-dir", type=Path, help="local copy of the pinned tokenizer files (token statistics)")
    parser.add_argument("--run", type=Path, help="the run's run.json (last 50 steps' loss and gradient norms, all evaluations)")
    parser.add_argument("--log", type=Path, help="the trainer's stdout log, e.g. runs/train-v6.log (every step; preferred over --run)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--semantic-sidecar", type=Path)
    parser.add_argument("--semantic-reviews", type=Path)
    args = parser.parse_args(argv)
    first, _, last = args.window.partition("-")
    result = report(args.config, (int(first), int(last)), args.tokenizer_dir, args.run, args.log,
                    semantic_sidecar=args.semantic_sidecar, semantic_reviews=args.semantic_reviews)
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    s = result["schedule"]
    print(f"{s['total_steps']} steps, {s['steps_per_epoch']} per epoch (boundary after {s['epoch_boundaries_after_steps']}), last window {s['last_window_of_epoch_examples']} examples" + (" (pairs as one micro-batch)" if s["pair_mode"] else ""))
    for row in result["windows"] + [result["focus_window"]]:
        print(f"steps {row['steps']:>9} epochs {row['epochs']}: " + ", ".join(f"{c} {row['share'][c]:.0%}" for c in CLASSES))
    if "run" in result:
        r = result["run"]
        print(f"logged steps in window: {r['logged_steps']}, clipped (grad_norm > max_grad_norm): {r['clipped_steps']}")
    if "tokens" in result:
        tr = result["tokens"]["train"]
        print(f"decision token: {tr['decision_token_share_of_supervised_tokens']:.2%} of supervised train tokens, mean weight {tr['decision_token_mean_weight_in_its_example']:.2%} inside its example")
        print("validation loss token shares: " + ", ".join(f"{c} {v:.1%}" for c, v in result["tokens"]["validation"]["share_of_supervised_tokens"].items() if v is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
