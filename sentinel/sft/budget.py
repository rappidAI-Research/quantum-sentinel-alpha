"""Persistent run budget: one ledger per output directory, shared by every attempt (start and resumes).

The ledger records the configured limit, every explicit extension, the seconds already spent and every attempt.
A new attempt is refused when the budget is spent, when another attempt holds the lock, when an earlier attempt
never closed its entry, or when the configuration's limit differs from the one the ledger was created with.
The owner raises a budget only with `extend` (a recorded decision with a note), never by editing the
configuration, which would also break the run's binding. The training loop asks `remaining()` after every
optimizer step and before every evaluation.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

VERSION = "sft-budget-1"


class BudgetError(RuntimeError):
    pass


class Budget:
    def __init__(self, directory: Path, max_hours: float, hourly_usd: float, clock: Callable[[], float] = time.monotonic):
        self.directory = directory
        self.path = directory / "budget.json"
        self.limit_seconds = round(max_hours * 3600.0, 3)
        self.hourly_usd = hourly_usd
        self.clock = clock
        self._lock = None
        self._started: float | None = None
        self.ledger: dict[str, Any] = {}

    def _write(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.ledger, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def __enter__(self) -> "Budget":
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = open(self.directory / "budget.lock", "w")  # noqa: SIM115 - held for the attempt
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._lock.close()
            raise BudgetError("another attempt of this run holds the budget lock") from exc
        try:
            if self.path.is_file():
                self.ledger = json.loads(self.path.read_text(encoding="utf-8"))
                if (self.ledger.get("version") != VERSION
                        or self.ledger.get("configured_limit_seconds") != self.limit_seconds):
                    raise BudgetError("the ledger's limit differs from the configuration; the budget is not changed silently")
                if self.ledger.get("active"):
                    raise BudgetError("the previous attempt did not close its ledger entry; inspect it before continuing")
            else:
                self.ledger = {"version": VERSION, "configured_limit_seconds": self.limit_seconds,
                               "limit_seconds": self.limit_seconds, "extensions": [], "hourly_usd": self.hourly_usd,
                               "spent_seconds": 0.0, "attempts": [], "active": None}
            if self.ledger["spent_seconds"] >= self.ledger["limit_seconds"]:
                raise BudgetError(f"the run's budget of {self.ledger['limit_seconds']:.0f} s is spent")
            self.ledger["active"] = {"started_at": datetime.now(timezone.utc).isoformat()}
            self._write()
        except BaseException:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            raise
        self._started = self.clock()
        return self

    def elapsed(self) -> float:
        return 0.0 if self._started is None else self.clock() - self._started

    def remaining(self) -> float:
        return self.ledger["limit_seconds"] - self.ledger["spent_seconds"] - self.elapsed()

    def close(self, status: str) -> None:
        seconds = round(self.elapsed(), 3)
        self.ledger["spent_seconds"] = round(self.ledger["spent_seconds"] + seconds, 3)
        self.ledger["attempts"].append({**(self.ledger.get("active") or {}), "seconds": seconds, "status": status})
        self.ledger["active"] = None
        self.ledger["spent_usd"] = round(self.ledger["spent_seconds"] / 3600.0 * self.hourly_usd, 4)
        self._write()

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self.ledger.get("active") is not None:
                self.close("failed" if exc_type else "closed")
        finally:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()


def _edit(directory: Path, change) -> dict[str, Any]:
    path = directory / "budget.json"
    with open(directory / "budget.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BudgetError("an attempt is running; it holds the lock") from exc
        ledger = json.loads(path.read_text(encoding="utf-8"))
        change(ledger)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return ledger


def extend(directory: Path, hours: float, note: str) -> dict[str, Any]:
    """The owner's recorded decision to raise a run's limit (e.g. after `stopped_budget`)."""
    if not math.isfinite(hours) or not 0 < hours <= 72 or not note.strip():
        raise BudgetError("give a positive extension of at most 72 h and a note")

    def change(ledger: dict[str, Any]) -> None:
        if ledger.get("active"):
            raise BudgetError("close or recover the unclosed attempt first")
        ledger["extensions"].append({"seconds": round(hours * 3600.0, 3), "note": note,
                                     "at": datetime.now(timezone.utc).isoformat()})
        ledger["limit_seconds"] = round(ledger["limit_seconds"] + hours * 3600.0, 3)

    return _edit(directory, change)


def recover(directory: Path, charge_seconds: float, note: str) -> dict[str, Any]:
    """Close an attempt that died without closing its entry (e.g. SIGKILL). The operator states how many
    seconds to charge (read from the GPU host's own records); nothing is guessed or dropped."""
    if not math.isfinite(charge_seconds) or charge_seconds < 0 or not note.strip():
        raise BudgetError("give a non-negative charge and a note")

    def change(ledger: dict[str, Any]) -> None:
        if not ledger.get("active"):
            raise BudgetError("no unclosed attempt")
        ledger["attempts"].append({**ledger["active"], "seconds": round(charge_seconds, 3), "status": "recovered",
                                   "note": note})
        ledger["spent_seconds"] = round(ledger["spent_seconds"] + charge_seconds, 3)
        ledger["spent_usd"] = round(ledger["spent_seconds"] / 3600.0 * ledger["hourly_usd"], 4)
        ledger["active"] = None

    return _edit(directory, change)
