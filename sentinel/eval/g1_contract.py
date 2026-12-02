"""Region-first review contract. Historical QuickEval contracts are separate."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

PROMPT_VERSION = "quickeval-review-region-v1"
PARSER_VERSION = "region-first-v1"
RENDER_VERSION = "detection-region-v1"
SUPERVISION_LAYER = "garden-v7-region-v1"
REDUCED_COHORT = "dso1-g1-reduced-v1"
REGION_TOKEN_LIMIT = 192
ANSWER_TOKEN_LIMIT = 384
DECISIONS = ("finding", "no_finding", "abstain")

Region = tuple[tuple[int, int], ...]
_REGION_KEY = re.compile(r'^\s*\{\s*"region"\s*:\s*')
_DECISION_STEM = re.compile(r'\s*,\s*"decision"\s*:\s*"')


@dataclass(frozen=True)
class GenerationBudget:
    region_tokens: int
    answer_tokens: int
    context_tokens: int

    def __post_init__(self) -> None:
        if (any(type(n) is not int or n <= 0 for n in (self.region_tokens, self.answer_tokens, self.context_tokens))
                or self.total >= self.context_tokens):
            raise ValueError("invalid G1 phase or context budget")

    @property
    def total(self) -> int:
        return self.region_tokens + self.answer_tokens


def measured_budget(region_max: int, answer_max: int, context: int) -> GenerationBudget:
    """Keep the original floors, add 25% headroom per phase and round up to 32 tokens."""
    def cap(maximum: int, floor: int) -> int:
        if type(maximum) is not int or maximum <= 0:
            raise ValueError("both G1 phases require complete target-length measurements")
        return max(floor, ((5 * maximum + 127) // 128) * 32)

    return GenerationBudget(cap(region_max, REGION_TOKEN_LIMIT), cap(answer_max, ANSWER_TOKEN_LIMIT), context)


def valid_span(start: Any, end: Any, lines: int | None) -> bool:
    return type(start) is int and type(end) is int and 1 <= start <= end and (lines is None or end <= lines)


def checked_regions(value: Any, lines: int | None) -> Region:
    if not isinstance(value, list) or not value:
        raise ValueError("region must be a non-empty array")
    result: list[tuple[int, int]] = []
    for span in value:
        if not isinstance(span, dict) or set(span) != {"start_line", "end_line"}:
            raise ValueError("each region requires start_line and end_line")
        start, end = span["start_line"], span["end_line"]
        if not valid_span(start, end, lines):
            raise ValueError("region has coordinates outside the excerpt or in reverse order")
        if result and start <= result[-1][1]:
            raise ValueError("region ranges must be sorted and disjoint")
        result.append((start, end))
    return tuple(result)


def region_objects(ranges: Region) -> list[dict[str, int]]:
    return [{"start_line": start, "end_line": end} for start, end in ranges]


def unique_fields(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def decision_boundary(text: str) -> tuple[str, Region] | None:
    """The actual prefix ending at the opening quote of the decision value, if present."""
    head = _REGION_KEY.match(text)
    if not head:
        return None
    try:
        value, end = json.JSONDecoder(object_pairs_hook=unique_fields).raw_decode(text, head.end())
        ranges = checked_regions(value, None)
    except ValueError:
        return None
    tail = _DECISION_STEM.match(text, end)
    return (text[:tail.end()], ranges) if tail else None


def decision_tokens(tokenizer: Any, stem: str, prefix_ids: list[int]) -> dict[str, int]:
    """Prove the decision-token boundary and all three spellings for this exact prefix."""
    tokens = {}
    for decision in DECISIONS:
        full = list(tokenizer(stem + decision + '"', add_special_tokens=False)["input_ids"])
        if full[:len(prefix_ids)] != prefix_ids or len(full) <= len(prefix_ids):
            raise ValueError("the tokenizer merges the region/decision boundary")
        tokens[decision] = full[len(prefix_ids)]
    if len(set(tokens.values())) != len(tokens):
        raise ValueError("decision values do not have distinct first tokens")
    return tokens
