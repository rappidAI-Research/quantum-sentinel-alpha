"""Evaluation: decision scoring and classification metrics.

The model is scored at the decision position: the log-probability of each label's first token after
`{"decision": "` (the same quantity as the historical decision scores, sentinel.eval.decision_scores).
The predicted label is the argmax. No generation and no threshold are tuned here.

Reported, with Wilson 95 % intervals where they are proportions:
- three-way accuracy, precision, recall, false-positive rate, abstention recall. The definitions match
  sentinel.eval.metrics: false positives only on negative cases, precision over positive and negative
  cases;
- threshold-free ROC-AUC and cross-pair AUC of log p(positive) - log p(negative) (sentinel.eval.v81_metrics);
- mean validation loss.

Not measured here: strict recall, CWE and localization. They need generated answers and the governed
cohorts. Comparisons with E2 use the Q pipeline (`python -m sentinel.eval.q eval --stage sft-ornith`), which
re-evaluates E2 Step 200 in the same runtime. A number from this module is never a comparison with E2.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from sentinel.eval import v81_metrics
from sentinel.sft.config import SFTConfig
from sentinel.train.data import EncodedExample

Z95 = 1.959964


class EvaluationError(ValueError):
    pass


def wilson(k: int, n: int, z: float = Z95) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def label_token_ids(examples: list[EncodedExample], labels: tuple[str, ...]) -> dict[str, int]:
    """One distinct first token per label, read from the encoded examples (all labels must occur)."""
    from sentinel.train.trainer import decision_token_ids

    ids = decision_token_ids(examples)
    missing = [label for label in labels if label not in ids]
    if missing:
        raise ValueError(f"labels without an encoded example: {missing}")
    return {label: ids[label] for label in labels}


def score(model: Any, examples: list[EncodedExample], groups: dict[str, str], token_ids: dict[str, int],
          pad_id: int, micro_batch_size: int) -> tuple[list[dict[str, Any]], float | None]:
    """One row per example: expected label, label log-probabilities and prediction; and the mean loss."""
    import torch

    from sentinel.train.trainer import _to_tensors, example_losses

    rows, losses = [], []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(examples), micro_batch_size):
                batch = examples[start:start + micro_batch_size]
                inputs = _to_tensors(batch, pad_id, model.device)
                logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
                losses += [float(loss) for loss, _ in example_losses(logits, inputs["labels"], batch)]
                for row, e in enumerate(batch):
                    if e.decision_index is None:
                        raise ValueError(f"{e.record_id}: no decision position (reply must start with the label)")
                    logp = torch.log_softmax(logits[row, e.decision_index - 1].float(), dim=-1)
                    lp = {label: float(logp[token]) for label, token in token_ids.items()}
                    if not all(math.isfinite(v) for v in lp.values()) or not math.isfinite(losses[-len(batch) + row]):
                        # an argmax over NaN would silently pick the first label: a broken model is an error
                        raise EvaluationError(f"{e.record_id}: non-finite model scores")
                    rows.append({"record_id": e.record_id, "family": groups[e.record_id], "expected": e.decision,
                                 "logprob": lp, "predicted": max(lp, key=lp.get)})
    finally:
        model.train(was_training)
    return rows, (sum(losses) / len(losses) if losses else None)


def mean_loss(model: Any, examples: list[EncodedExample], pad_id: int, micro_batch_size: int) -> float | None:
    """Mean per-example token loss (no scoring): the validation loss of a task without a decision position."""
    import torch

    from sentinel.train.trainer import _to_tensors, example_losses

    losses = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(examples), micro_batch_size):
                batch = examples[start:start + micro_batch_size]
                inputs = _to_tensors(batch, pad_id, model.device)
                logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
                losses += [float(loss) for loss, _ in example_losses(logits, inputs["labels"], batch)]
    finally:
        model.train(was_training)
    if not all(math.isfinite(x) for x in losses):
        raise EvaluationError("non-finite validation loss")
    return sum(losses) / len(losses) if losses else None


def validation(model: Any, examples: list[EncodedExample], groups: dict[str, str], token_ids: dict[str, int],
               pad_id: int, micro_batch_size: int, config: SFTConfig) -> dict[str, Any]:
    """The in-run evaluation: decision metrics on the detection examples; for multi-task, also the loss of every
    other task. `validation_loss` stays the detection loss, comparable with a detection-only run."""
    detection = [e for e in examples if e.task == "detection"]
    rows, loss = score(model, detection, groups, token_ids, pad_id, micro_batch_size)
    result = {"validation_loss": None if loss is None else round(loss, 5), **metrics(rows, config)}
    others = sorted({e.task for e in examples} - {"detection"})
    if others:
        result["validation_loss_by_task"] = {"detection": result["validation_loss"], **{
            task: round(mean_loss(model, [e for e in examples if e.task == task], pad_id, micro_batch_size), 5)
            for task in others}}
    return result


def metrics(rows: list[dict[str, Any]], config: SFTConfig) -> dict[str, Any]:
    e = config.evaluation
    positive = [r for r in rows if r["expected"] == e.positive]
    negative = [r for r in rows if r["expected"] == e.negative]
    abstain = [r for r in rows if e.abstain and r["expected"] == e.abstain]
    tp = sum(r["predicted"] == e.positive for r in positive)
    fp = sum(r["predicted"] == e.positive for r in negative)
    correct = sum(r["predicted"] == r["expected"] for r in rows)
    abstained = sum(r["predicted"] == e.abstain for r in abstain) if e.abstain else 0
    # AUC on the positive-vs-negative margin; v81_metrics expects the finding/no_finding vocabulary
    renamed = [{"expected": {e.positive: "finding", e.negative: "no_finding"}.get(r["expected"], "other"),
                "family": r["family"],
                "logprob": {"finding": r["logprob"][e.positive], "no_finding": r["logprob"][e.negative]}} for r in rows]
    pos_scores = [v81_metrics.score(r["logprob"]) for r in renamed if r["expected"] == "finding"]
    neg_scores = [v81_metrics.score(r["logprob"]) for r in renamed if r["expected"] == "no_finding"]

    def rate(k: int, n: int) -> dict[str, Any]:
        return {"value": round(k / n, 4) if n else None, "count": [k, n], "wilson95": wilson(k, n)}

    return {
        "cases": len(rows), "by_expected": dict(sorted(Counter(r["expected"] for r in rows).items())),
        "predicted": dict(sorted(Counter(r["predicted"] for r in rows).items())),
        "accuracy": rate(correct, len(rows)),
        "precision": rate(tp, tp + fp),
        "recall": rate(tp, len(positive)),
        "false_positive_rate": rate(fp, len(negative)),
        "abstention_recall": rate(abstained, len(abstain)) if e.abstain else None,
        # as QuickEval (sentinel.eval.metrics): precision and FPR count findings on answerable cases only, so the
        # findings predicted on abstention cases and the abstentions on answerable cases are reported separately
        "abstention_case_finding_rate": (rate(sum(r["predicted"] == e.positive for r in abstain), len(abstain))
                                         if e.abstain else None),
        "over_abstention_rate": (rate(sum(r["predicted"] == e.abstain for r in positive + negative),
                                      len(positive) + len(negative)) if e.abstain else None),
        "roc_auc": v81_metrics.roc_auc(pos_scores, neg_scores),
        "cross_pair_auc": v81_metrics.cross_pair_auc(renamed),
        "not_measured": ["strict_recall", "cwe_accuracy", "localization"],
        "basis": "decision-position argmax, no tuned threshold; not comparable with E2's calibrated generation",
    }


def evaluate_checkpoint(config: SFTConfig, path: Any, *, model_loader: Any = None,
                        environ: dict[str, str] | None = None, root: Any = None) -> dict[str, Any]:
    """Score a verified checkpoint of this run on its validation split (the training binding must match)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from sentinel.sft import checkpoint as ckpt, gates
    from sentinel.sft.dataset import load_dataset
    from sentinel.sft.model import load_foundation, with_lora
    from sentinel.sft.train import _encode, binding
    from sentinel.train.config import PROJECT_ROOT

    gates.authorize_evaluation(real_foundation=model_loader is None, environ=environ)
    dataset = load_dataset(config, root or PROJECT_ROOT)
    state = ckpt.verify(path, binding(config, dataset))
    model, tokenizer, _ = (model_loader or load_foundation)(config)
    train_examples, validation_examples, _ = _encode(tokenizer, dataset, config)
    token_ids = label_token_ids(train_examples + validation_examples, config.labels)
    model, _ = with_lora(model, config)
    set_peft_model_state_dict(model, load_file(str(path / "adapter" / "adapter_model.safetensors")))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    groups = {e.record_id: e.group for e in dataset.validation}
    result = validation(model, validation_examples, groups, token_ids, pad_id, config.training.micro_batch_size, config)
    return {"checkpoint": str(path), "step": state.step, **result}


def adapter_for_evaluation(config_path: Any, expected_model: Any) -> tuple[Any, dict[str, Any]]:
    """The completed SFT run's final adapter for an external evaluator (sentinel.eval.q): verified checkpoint,
    binding to the configuration and the data, and the same pinned base model as `expected_model`."""
    from sentinel.eval.backends import describe_adapter
    from sentinel.sft import checkpoint as ckpt
    from sentinel.sft.config import load_config
    from sentinel.sft.dataset import load_dataset
    from sentinel.sft.train import binding

    config = load_config(config_path)
    if (config.model.model_id, config.model.revision) != (expected_model.model_id, expected_model.revision):
        raise ValueError("the SFT run was trained on another base model or revision than the evaluated foundation")
    bound = binding(config, load_dataset(config))
    adapter = ckpt.final_adapter(config.output_dir, bound)
    described = describe_adapter(adapter, config.model.model_id, config.model.revision)
    state = ckpt.verify(adapter.parent, bound)
    return adapter, {k: described[k] for k in ("weights_sha256", "config_sha256", "training_run_sha256")} | {
        "checkpoint_step": state.step, "sft_config_sha256": config.sha256,
        "data_binding_sha256": bound["data_binding_sha256"]}
