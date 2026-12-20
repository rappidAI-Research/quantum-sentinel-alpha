"""Versioned per-example field means; no model, tokenizer or GPU downloads.

Decision is the E2 first distinguishing token, never its teacher-forced suffix.
Auxiliary groups share the remaining coefficient equally among present fields.
These are loss coefficients, not measurements of parameter gradients.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from sentinel.train.data import DECISION_PREFIX, IGNORE_INDEX, EncodedExample

AUXILIARY = ("cwe", "localization", "evidence", "format")


def token_groups(tokenizer: Any, reply: str, eot: str, ids: list[int], task: str,
                 decision_index: int | None) -> tuple[str, ...]:
    if task == "patch":
        return ("patch",) * len(ids)
    if task != "detection" or decision_index is None or not reply.startswith(DECISION_PREFIX):
        raise ValueError("normalized detection requires the exact decision-first boundary")
    from sentinel.eval.decision_scores import decision_token_ids

    payload = json.loads(reply)
    expected = ["decision", "cwe", "start_line", "end_line", "evidence"] if payload["decision"] == "finding" else ["decision", "evidence"]
    if list(payload) != expected or reply != json.dumps(payload, ensure_ascii=False):
        raise ValueError("normalized target must use the canonical E2 fields and rendering")
    if not isinstance(payload["evidence"], str) or not payload["evidence"].strip():
        raise ValueError("normalized evidence must be nonempty")
    proven = decision_token_ids(tokenizer)
    if ids[decision_index] != proven[payload["decision"]]:
        raise ValueError("normalized decision token does not match the proven boundary")
    try:
        encoded = tokenizer(reply + eot, add_special_tokens=False, return_offsets_mapping=True)
    except (TypeError, NotImplementedError) as exc:
        raise ValueError("normalized objective requires exact tokenizer offsets") from exc
    if list(encoded["input_ids"]) != ids or "offset_mapping" not in encoded:
        raise ValueError("normalized objective requires exact tokenizer offsets")
    offsets = encoded["offset_mapping"]
    if len(offsets) != len(ids):
        raise ValueError("token offsets do not cover the target")
    # Span includes JSON string delimiters and the space after the colon. Cross-field
    # tokens are format; no heuristic split or duplicated token supervision is used.
    spans = []
    cursor = 1
    for index, (key, value) in enumerate(payload.items()):
        if index:
            cursor += 2
        cursor += len(json.dumps(key)) + 1
        start = cursor
        cursor += 1 + len(json.dumps(value, ensure_ascii=False))
        group = "localization" if key in {"start_line", "end_line"} else key
        if group in AUXILIARY:
            spans.append((start, cursor, group))
    groups = []
    for i, raw in enumerate(offsets):
        a, b = raw
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a <= b <= len(reply + eot)):
            raise ValueError("invalid tokenizer offset")
        if a == b and not (i == len(ids) - 1 and ids[i] == tokenizer.convert_tokens_to_ids(eot)):
            raise ValueError("unmapped non-EOT token")
        group = next((name for lo, hi, name in spans if lo <= a < b <= hi), "format")
        groups.append("decision" if i == decision_index else group)
    required = {"decision", "evidence", "format"} | ({"cwe", "localization"} if payload["decision"] == "finding" else set())
    if set(groups) != required or groups.count("decision") != 1:
        raise ValueError("a required target field has no independently mapped tokens")
    return tuple(groups)


def coefficients(example: EncodedExample, share: float) -> dict[str, float]:
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share < 1:
        raise ValueError("decision group share must be in (0, 1)")
    if example.loss_groups is None or len(example.loss_groups) != len(example.labels):
        raise ValueError("missing normalized token mask")
    for index, (label, group) in enumerate(zip(example.labels, example.loss_groups)):
        if (label == IGNORE_INDEX) != (group is None) or (index == 0 and group is not None):
            raise ValueError("normalized mask disagrees with shifted supervised labels")
    counts = Counter(g for g in example.loss_groups if g is not None)
    if example.task == "patch":
        if set(counts) != {"patch"}:
            raise ValueError("invalid patch token groups")
        return {"patch": 1.0}
    if counts.get("decision") != 1 or example.decision_index is None or example.loss_groups[example.decision_index] != "decision":
        raise ValueError("invalid deciding-token group")
    present = set(counts) - {"decision"}
    required = {"evidence", "format"} | ({"cwe", "localization"} if example.decision == "finding" else set())
    if present != required:
        raise ValueError("missing or unexpected auxiliary field groups")
    return {"decision": share, **{name: (1 - share) / len(present) for name in AUXILIARY if name in present}}


def field_losses(logits: Any, labels: Any, batch: list[EncodedExample], share: float) -> list[Any]:
    import torch
    import torch.nn.functional as F

    losses = []
    for row, example in enumerate(batch):
        if labels[row, :len(example.labels)].tolist() != example.labels or (labels[row, len(example.labels):] != IGNORE_INDEX).any():
            raise ValueError("tensor labels differ from the audited token mask")
        weights = coefficients(example, share)
        terms = []
        for group, coefficient in weights.items():
            positions = [i - 1 for i, g in enumerate(example.loss_groups) if g == group]
            ce = F.cross_entropy(logits[row, positions].float(), labels[row, [i + 1 for i in positions]], reduction="mean")
            terms.append(coefficient * ce)
        losses.append(torch.stack(terms).sum())
    return losses


def audit(examples: list[EncodedExample], share: float = 0.2) -> dict[str, Any]:
    rows = []
    by_class: dict[str, dict[str, Any]] = {}
    for example in examples:
        weights = coefficients(example, share)
        counts = dict(Counter(g for g in example.loss_groups if g is not None))
        cls = example.decision if example.task == "detection" else "patch"
        acc = by_class.setdefault(cls, {"examples": 0, "tokens": Counter(), "coefficient_sums": Counter()})
        acc["examples"] += 1
        acc["tokens"].update(counts)
        acc["coefficient_sums"].update(weights)
        rows.append({"record_id": example.record_id, "task": example.task, "class": cls,
                     "decision_index": example.decision_index, "counts": counts, "coefficients": weights})
    return {"version": "field-mean-v1", "decision_group_share": share,
            "denominator": "mean tokens within group; mean present auxiliary groups; mean examples within optimizer step",
            "boundary_policy": "first distinguishing decision token; cross-field tokens and EOT are format",
            "coefficients_are_not_gradient_contributions": True,
            "by_class": {key: {"examples": value["examples"], "tokens": dict(value["tokens"]),
                               "mean_coefficients": {g: n / value["examples"] for g, n in value["coefficient_sums"].items()}}
                         for key, value in by_class.items()}, "examples": rows}
