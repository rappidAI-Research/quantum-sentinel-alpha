"""Strict JSON reading for data that decides labels, bindings or exclusions.

`json.loads` silently keeps the last of two equal object keys and accepts `NaN` and `Infinity`. For a training
record that means `{"decision": "finding", ..., "decision": "no_finding"}` is read as a no_finding while its line
hash still matches the manifest. Here both are errors.
"""

from __future__ import annotations

import json
import math
from typing import Any


class StrictJSONError(ValueError):
    pass


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise StrictJSONError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _nonfinite(constant: str) -> None:
    raise StrictJSONError(f"non-finite number {constant}")


def _finite(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):  # an overflowing literal such as 1e400
        raise StrictJSONError(f"non-finite number {literal}")
    return value


def loads(text: str | bytes) -> Any:
    """`json.loads` that refuses duplicate object keys and non-finite numbers (StrictJSONError, a ValueError)."""
    try:
        return json.loads(text, object_pairs_hook=_unique, parse_constant=_nonfinite, parse_float=_finite)
    except StrictJSONError:
        raise
    except ValueError as exc:
        raise StrictJSONError(str(exc)) from exc
