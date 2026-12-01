"""Persistent wall-time and estimated cost limits for a DSO1 experiment."""

from __future__ import annotations

import fcntl
import json
import math
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from sentinel.eval.checkpoint import atomic_write_text
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE


class BudgetExhausted(RuntimeError):
    pass


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


class ExperimentBudget:
    """One ledger and lock across preflight, pilot, evaluation variants and resumes."""

    def __init__(self, path: Path, lock_fd: int, usd: float, hourly: float,
                 max_hours: float | None, pilot_minutes: float) -> None:
        self.path, self.lock_fd, self.hourly = path, lock_fd, hourly
        self.limit_seconds = min(usd / hourly, max_hours if max_hours is not None else math.inf) * 3600
        self.pilot_limit_seconds = pilot_minutes * 60
        if not math.isfinite(self.limit_seconds) or not math.isfinite(self.pilot_limit_seconds):
            raise ValueError("the wall-time and estimated cost limits must be finite")
        self.ledger = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else
                       {"version": 1, "hourly_usd": hourly, "attempts": [], "active": None})
        if self.ledger["version"] != 1 or self.ledger["hourly_usd"] != hourly:
            raise ValueError("the budget ledger version or hourly rate differs from the original invocation")
        if active := self.ledger["active"]:
            # When a supervisor did not close the ledger, the child kept the lock until it exited.
            # Charge the elapsed reservation, capped at its enforced watchdog limit.
            elapsed = min(active["limit_seconds"], max(0.0, time.time() - active["started_unix"]))
            self._finish(active, elapsed, "recovered interrupted reservation")

    def elapsed(self, pilot_only: bool = False) -> float:
        return sum(attempt["seconds"] for attempt in self.ledger["attempts"]
                   if not pilot_only or attempt["stage"] == "pilot")

    def available(self, stage: str) -> float:
        remaining = self.limit_seconds - self.elapsed()
        if stage == "pilot":
            remaining = min(remaining, self.pilot_limit_seconds - self.elapsed(pilot_only=True))
        return max(0.0, remaining)

    def usd(self, seconds: float) -> float:
        return self.hourly * seconds / 3600

    def _finish(self, active: dict[str, Any], elapsed: float, outcome: str) -> None:
        self.ledger["attempts"].append({**active, "seconds": elapsed, "outcome": outcome})
        self.ledger["active"] = None
        write_json(self.path, self.ledger)

    def run(self, command: list[str], stage: str, name: str) -> int:
        seconds = self.available(stage)
        if seconds < 1:
            raise BudgetExhausted(f"{stage} wall-time or estimated USD budget is exhausted")
        command += ["--seconds", str(seconds), "--elapsed-before", str(self.elapsed())]
        active = {"stage": stage, "name": name, "started_unix": time.time(), "limit_seconds": seconds}
        self.ledger["active"] = active
        write_json(self.path, self.ledger)
        start = time.monotonic()
        outcome = "launch failed"
        try:
            with subprocess.Popen(command, start_new_session=True, pass_fds=(self.lock_fd,)) as worker:
                try:
                    code = worker.wait(timeout=seconds)
                    if code == -signal.SIGALRM:
                        outcome = "budget watchdog"
                        return INCOMPLETE_EXIT_CODE
                    outcome = f"exit {code}"
                    return code
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
                    outcome = "budget watchdog"
                    return INCOMPLETE_EXIT_CODE
                except (KeyboardInterrupt, InterruptedError) as exc:
                    worker.send_signal(signal.SIGINT if isinstance(exc, KeyboardInterrupt) else signal.SIGTERM)
                    try:
                        worker.wait(timeout=min(40.0, max(0.0, seconds - (time.monotonic() - start))))
                    except (KeyboardInterrupt, InterruptedError, subprocess.TimeoutExpired):
                        worker.kill()
                        worker.wait()
                    outcome = "operator interruption"
                    return INCOMPLETE_EXIT_CODE
        finally:
            self._finish(active, time.monotonic() - start, outcome)


@contextmanager
def locked_budget(root: Path, usd: float, hourly: float, max_hours: float | None,
                  pilot_minutes: float) -> Iterator[ExperimentBudget]:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"{root} is already in use by a controlled research process") from exc
        yield ExperimentBudget(root / "budget.json", lock.fileno(), usd, hourly, max_hours, pilot_minutes)
