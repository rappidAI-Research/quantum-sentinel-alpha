"""Interruption and resource limits of an evaluation run (docs/EVAL_INFRASTRUCTURE.md §§ 3, 5).

- First Ctrl+C: stop AFTER the current case (graceful; nothing is lost).
- Second Ctrl+C, or SIGTERM (instance shutdown, `kill`): stop the current generation at the next token; that one
  partial case is discarded and generated again on resume.
- Limits (wall-clock time, generated tokens) are checked between cases: the run stops before starting a case
  that the limit no longer allows, never in the middle of one.
A stopped run is incomplete: no run artifact is written, so it can never be reported; the checkpoint resumes it.
"""

from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

INCOMPLETE_EXIT_CODE = 75  # EX_TEMPFAIL: run the same command again to resume


class EvaluationIncomplete(RuntimeError):
    """The run stopped before every case was generated. Its checkpoint holds the completed cases."""

    def __init__(self, reason: str, completed: int, total: int, checkpoint: str | None) -> None:
        self.reason, self.completed, self.total, self.checkpoint = reason, completed, total, checkpoint
        where = f"; completed cases are in {checkpoint}" if checkpoint else "; no checkpoint was kept"
        super().__init__(f"evaluation stopped ({reason}) at {completed}/{total} cases{where}")


class StopController:
    def __init__(self) -> None:
        self.reason: str | None = None
        self.abort = False
        self._notify: Callable[[str], None] = lambda message: None

    def request_stop(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason

    def request_abort(self, reason: str) -> None:
        self.request_stop(reason)
        self.abort = True

    def abort_requested(self) -> bool:
        return self.abort

    def _on_sigint(self, signum: int, frame: Any) -> None:
        if self.reason is None:
            self.request_stop("interrupted (Ctrl+C)")
            self._notify("Stopping after the current case. Press Ctrl+C again to abort it now (it is generated again on resume).")
        else:
            self.request_abort("interrupted (Ctrl+C twice)")
            self._notify("Aborting the current case.")

    def _on_sigterm(self, signum: int, frame: Any) -> None:
        self.request_abort("terminated (SIGTERM)")
        self._notify("SIGTERM: aborting the current case; completed cases are in the checkpoint.")

    @contextmanager
    def signals(self, notify: Callable[[str], None] | None = None) -> Iterator[None]:
        """Install the handlers for the case loop (main thread only), restore the previous ones afterwards."""
        if notify is not None:
            self._notify = notify
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous = {signal.SIGINT: signal.getsignal(signal.SIGINT), signal.SIGTERM: signal.getsignal(signal.SIGTERM)}
        signal.signal(signal.SIGINT, self._on_sigint)
        signal.signal(signal.SIGTERM, self._on_sigterm)
        try:
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


@dataclass(frozen=True)
class RunLimits:
    """Per invocation (session). None = no limit."""

    max_wall_seconds: float | None = None
    max_generated_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.max_wall_seconds is not None and self.max_wall_seconds <= 0:
            raise ValueError("max_wall_seconds must be positive")
        if self.max_generated_tokens is not None and self.max_generated_tokens <= 0:
            raise ValueError("max_generated_tokens must be positive")

    def exceeded(self, elapsed: float, generated_tokens: int, mean_case_seconds: float | None) -> str | None:
        """Why the next case must not start, or None. A case is not started when the time left is shorter than the
        mean case so far: the limit is a budget, so the run stops early rather than late."""
        if self.max_wall_seconds is not None:
            if elapsed >= self.max_wall_seconds:
                return f"wall-clock limit of {self.max_wall_seconds:.0f} s reached"
            if mean_case_seconds is not None and elapsed + mean_case_seconds > self.max_wall_seconds:
                return f"wall-clock limit of {self.max_wall_seconds:.0f} s: the next case would likely exceed it"
        if self.max_generated_tokens is not None and generated_tokens >= self.max_generated_tokens:
            return f"generated-token budget of {self.max_generated_tokens:,} reached"
        return None

    def as_dict(self) -> dict[str, Any]:
        return {"max_wall_seconds": self.max_wall_seconds, "max_generated_tokens": self.max_generated_tokens}
