"""CPU gradient diagnostics of the Garden v8 objective (docs/GARDEN_V8_QA.md).

The production loss of one optimizer step is decomposed into its additive parts, per task:

- `detection:decision`: the decision token of detection examples (weight `decision_token_weight` inside the
  per-example normalization), times the example's exposure weight;
- `detection:other`: every other supervised token of detection examples;
- `semantic:tokens`: the semantic-analysis examples;
- `ranking`: pair_rank_weight x pair weight x the pairwise ranking loss.

The decomposition is checked against `trainer.pair_objective_loss` on the same logits (it must sum to it).
Each part's gradient is taken separately on a tiny, deterministic Qwen3.5-architecture model over real v8
optimizer steps (pair micro-batches, the trainer's division by the step's examples) at initialization and
after a short deterministic warm-up with the production objective. Reported: loss value, gradient L2 norm,
share of the summed squared norms and cosine similarity of every pair of parts.

A tiny randomly initialised model is not the 9B foundation: the numbers show how the objective's terms
compete under this weighting, not how the real model will train. Example counts or weighted token counts are
not gradient contributions; this measures the latter on a stand-in model.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sentinel.train.config import GARDEN_V8_CONFIGS, ObjectiveSettings, load_train_config
from sentinel.train.data import IGNORE_INDEX, EncodedExample, encode_all, example_windows, pair_batches, with_pairs

PARTS = ("detection:decision", "detection:other", "semantic:tokens", "ranking")


def decompose(logits: Any, batch: list[EncodedExample], objective: ObjectiveSettings, ids: dict[str, int]) -> dict[str, Any]:
    """The additive parts of `pair_objective_loss` for one micro-batch (same logits, same weights)."""
    import torch
    import torch.nn.functional as F

    from sentinel.train.trainer import pair_rank_loss

    parts: dict[str, Any] = {name: logits.new_zeros(()) for name in PARTS}
    for row, example in enumerate(batch):
        labels = torch.tensor(example.labels, device=logits.device)
        shifted = labels[1:]
        positions = (shifted != IGNORE_INDEX).nonzero(as_tuple=True)[0]
        ce = F.cross_entropy(logits[row, :len(example.labels) - 1][positions].float(), shifted[positions], reduction="none")
        weights = torch.ones_like(ce)
        decision = torch.zeros_like(ce, dtype=torch.bool)
        if objective.decision_token_weight != 1.0 and example.decision_index is not None:
            decision = positions == example.decision_index - 1
            weights[decision] = objective.decision_token_weight
        scale = example.weight * (objective.patch_task_weight if example.task == "patch" else 1.0) / weights.sum()
        if example.task == "semantic":
            parts["semantic:tokens"] = parts["semantic:tokens"] + (weights * ce).sum() * scale
        else:
            parts["detection:decision"] = parts["detection:decision"] + (weights * ce)[decision].sum() * scale
            parts["detection:other"] = parts["detection:other"] + (weights * ce)[~decision].sum() * scale
    if len(batch) == 2 and objective.pair_rank_weight:
        pair_weight = (batch[0].weight + batch[1].weight) / 2
        parts["ranking"] = objective.pair_rank_weight * pair_weight * pair_rank_loss(logits, batch, ids)
    return parts


def tiny_model(vocab: int, seed: int = 0) -> Any:
    import torch
    from transformers import AutoModelForCausalLM, Qwen3_5Config

    text = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "linear_num_key_heads": 2,
            "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
            "vocab_size": vocab, "max_position_embeddings": 8192, "mtp_num_hidden_layers": 0}
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(Qwen3_5Config(text_config=text)).float()


def compact(examples: list[EncodedExample], ids: dict[str, int]) -> tuple[list[EncodedExample], dict[str, int], int]:
    """Re-index the tokens that occur to 0..V-1 so a tiny model can carry the full Qwen vocabulary's examples."""
    from dataclasses import replace

    used = sorted({t for e in examples for t in e.input_ids} | set(ids.values()))
    index = {t: i for i, t in enumerate(used)}
    out = [replace(e, input_ids=[index[t] for t in e.input_ids],
                   labels=[IGNORE_INDEX if t == IGNORE_INDEX else index[t] for t in e.labels]) for e in examples]
    return out, {k: index[v] for k, v in ids.items()}, len(used)


def _windows(examples: list[EncodedExample], seed: int, accumulation: int, steps: int, offset: int = 0):
    micro = pair_batches(examples, 0, seed)
    windows = example_windows(micro, accumulation)
    return [micro[a:b] for a, b in windows[offset:offset + steps]]


def measure(model: Any, steps: list[list[list[EncodedExample]]], objective: ObjectiveSettings, ids: dict[str, int]) -> dict[str, Any]:
    import torch

    from sentinel.train.trainer import _to_tensors, pair_objective_loss

    params = [p for p in model.parameters() if p.requires_grad]
    values: dict[str, list[float]] = defaultdict(list)
    norms: dict[str, list[float]] = defaultdict(list)
    cosines: dict[str, list[float]] = defaultdict(list)
    max_mismatch = 0.0
    for window in steps:
        n = sum(len(b) for b in window)
        grads = {name: [torch.zeros_like(p) for p in params] for name in PARTS}
        totals = defaultdict(float)
        for batch in window:
            inputs = _to_tensors(batch, 0, "cpu")
            logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
            parts = decompose(logits, batch, objective, ids)
            reference = pair_objective_loss(lambda **_: type("O", (), {"logits": logits})(), inputs, batch, objective, ids)
            max_mismatch = max(max_mismatch, abs(float(sum(parts.values())) - float(reference)))
            for name in PARTS:
                if parts[name].requires_grad and float(parts[name].detach()) != 0.0:
                    g = torch.autograd.grad(parts[name] / n, params, retain_graph=True, allow_unused=True)
                    for acc, gi in zip(grads[name], g):
                        if gi is not None:
                            acc.add_(gi)
                totals[name] += float(parts[name].detach()) / n
        flat = {name: torch.cat([g.reshape(-1) for g in grads[name]]) for name in PARTS}
        for name in PARTS:
            values[name].append(totals[name])
            norms[name].append(float(flat[name].norm()))
        for i, a in enumerate(PARTS):
            for b in PARTS[i + 1:]:
                na, nb = flat[a].norm(), flat[b].norm()
                if na > 0 and nb > 0:
                    cosines[f"{a} | {b}"].append(float(flat[a] @ flat[b] / (na * nb)))
    squared = {name: sum(x * x for x in norms[name]) / len(norms[name]) for name in PARTS}
    total_sq = sum(squared.values()) or 1.0
    mean = lambda xs: round(sum(xs) / len(xs), 6) if xs else None  # noqa: E731
    return {"steps": len(steps), "decomposition_max_abs_error": max_mismatch,
            "loss": {k: mean(v) for k, v in values.items()},
            "grad_norm": {k: mean(v) for k, v in norms.items()},
            "grad_norm_squared_share": {k: round(v / total_sq, 4) for k, v in squared.items()},
            "cosine": {k: mean(v) for k, v in cosines.items()}}


def warm_up(model: Any, steps: list[list[list[EncodedExample]]], objective: ObjectiveSettings, ids: dict[str, int],
            lr: float = 1e-3) -> list[float]:
    import torch

    from sentinel.train.trainer import _to_tensors, pair_objective_loss

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    history = []
    for window in steps:
        n = sum(len(b) for b in window)
        total = 0.0
        for batch in window:
            loss = pair_objective_loss(model, _to_tensors(batch, 0, "cpu"), batch, objective, ids) / n
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        history.append(round(total, 5))
    return history


def run(tokenizer_dir: Path | None, *, export_dir: Path | None = None, manifest: Path | None = None,
        measure_steps: int = 6, warmup_steps: int = 40, semantic_factors: tuple[float, ...] = (1.0,),
        max_tokens: int | None = 1536) -> dict[str, Any]:
    """`semantic_factors` rescales the semantic examples' weights (1.0 = the export's own) to compare options.
    `max_tokens` keeps CPU time bounded: windows are drawn from examples up to that length (reported)."""
    import torch
    from dataclasses import replace

    from sentinel.train import garden_v8
    from sentinel.train.trainer import decision_token_ids

    torch.set_num_threads(max(1, torch.get_num_threads()))
    config = load_train_config(GARDEN_V8_CONFIGS["primary"])
    tokenizer = garden_v8._tokenizer(config, tokenizer_dir)
    data = garden_v8.load_arm(config, tokenizer, export_dir=export_dir, manifest_path=manifest)
    encoded, _ = encode_all(tokenizer, data.train, config.data.max_seq_len, config.data.end_of_turn)
    tagged = with_pairs(encoded, data.pairs)
    ids = decision_token_ids(tagged)
    if max_tokens is not None:  # a pair is kept or removed as a whole
        too_long = {e.pair_id for e in tagged if e.pair_id and len(e.input_ids) > max_tokens}
        tagged = [e for e in tagged if len(e.input_ids) <= max_tokens and e.pair_id not in too_long]
    small, small_ids, vocab = compact(tagged, ids)
    accumulation, seed = config.training.gradient_accumulation_steps, config.training.seed
    report: dict[str, Any] = {"export_manifest_sha256": data.garden_v8["export_manifest_sha256"],
                              "model": "tiny Qwen3.5 architecture (4 layers, hidden 64), compact vocabulary",
                              "vocabulary": vocab, "examples": len(small), "max_tokens": max_tokens,
                              "objective": dict(vars(config.objective)), "by_semantic_factor": {}}
    for factor in semantic_factors:
        rows = [replace(e, weight=round(e.weight * factor, 6)) if e.task == "semantic" else e for e in small]
        model = tiny_model(vocab)
        probe = _windows(rows, seed, accumulation, measure_steps)
        entry = {"initial": measure(model, probe, config.objective, small_ids)}
        entry["warmup_loss"] = warm_up(model, _windows(rows, seed, accumulation, warmup_steps, offset=measure_steps),
                                       config.objective, small_ids)
        entry["after_warmup"] = measure(model, probe, config.objective, small_ids)
        report["by_semantic_factor"][str(factor)] = entry
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.train.v8_gradients")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--measure-steps", type=int, default=6)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--semantic-factors", default="1.0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = run(args.tokenizer_dir, measure_steps=args.measure_steps, warmup_steps=args.warmup_steps,
                 semantic_factors=tuple(float(x) for x in args.semantic_factors.split(",")))
    text = json.dumps(report, indent=1, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
