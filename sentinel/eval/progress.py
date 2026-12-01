"""Live progress of a long evaluation (docs/EVAL_INFRASTRUCTURE.md § 4).

Two renderings of the same numbers:
- `tty`: a block redrawn in place (an interactive terminal);
- `lines`: one compact line per finished case plus a heartbeat line during long generations (tmux logs, nohup,
  pipes).
`auto` picks `tty` when the stream is a terminal. Only counts and timings are shown: never model output,
reasoning or code. The same numbers are available as a machine-readable snapshot (progress.json).
"""

from __future__ import annotations

import math
import sys
import time
from typing import Any, Callable, TextIO

PROGRESS_MODES = ("auto", "tty", "lines", "off")


def clock_text(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    seconds = int(round(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class ProgressReporter:
    def __init__(
        self,
        title: str,
        variant: str,
        total: int,
        stream: TextIO | None = None,
        mode: str = "auto",
        heartbeat_seconds: float = 60.0,
        hourly_usd: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if mode not in PROGRESS_MODES:
            raise ValueError(f"progress mode must be one of {PROGRESS_MODES}")
        self.stream = stream or sys.stderr
        if mode == "auto":
            mode = "tty" if getattr(self.stream, "isatty", lambda: False)() else "lines"
        self.mode = mode
        self.title, self.variant, self.total = title, variant, total
        self.heartbeat_seconds = heartbeat_seconds
        self.hourly_usd = hourly_usd
        self.clock = clock
        self.started = clock()
        self.done = 0
        self.resumed = 0
        self.invalid = 0
        self.session_cases = 0
        self.session_tokens = 0
        self.session_seconds = 0.0
        self.latencies: list[float] = []
        self.last_rate: float | None = None
        self.checkpoint = "not used"
        self.current: dict[str, Any] | None = None
        self._last_beat = 0.0
        self._last_draw = 0.0
        self._drawn_lines = 0
        self.status = "running"

    # -- events ------------------------------------------------------------------------------------------------

    def start(self, resumed: int, resumed_invalid: int, checkpointed: bool) -> None:
        self.started = self.clock()
        self.done = self.resumed = resumed
        self.invalid = resumed_invalid
        self.checkpoint = "on" if checkpointed else "not used"
        if self.mode == "lines":
            self._line(f"{self.title} | {self.variant}: {self.total} cases, {resumed} resumed from the checkpoint")
        self._draw(force=True)

    def case_started(self, number: int) -> None:
        self.current = {"number": number, "started": self.clock(), "tokens": 0}
        self._last_beat = self.clock()
        self._draw(force=True)

    def heartbeat(self, tokens: int) -> None:
        """Called after every decoding step; throttled here."""
        if self.current is None:
            return
        self.current["tokens"] = tokens
        now = self.clock()
        if self.mode == "tty" and now - self._last_draw >= 1.0:
            self._draw()
        elif self.mode == "lines" and now - self._last_beat >= self.heartbeat_seconds:
            self._last_beat = now
            elapsed = now - self.current["started"]
            rate = tokens / elapsed if elapsed > 0 else 0.0
            self._line(f"  case {self.current['number']}/{self.total}: {tokens:,} tokens in {clock_text(elapsed)} ({rate:.1f} tok/s), still generating")

    def case_finished(self, latency: float, tokens: int | None, invalid: bool, checkpoint_saved: bool) -> None:
        self.done += 1
        self.session_cases += 1
        self.session_seconds += latency
        self.session_tokens += tokens or 0
        self.latencies.append(latency)
        self.last_rate = (tokens or 0) / latency if latency > 0 else None
        self.invalid += int(invalid)
        if checkpoint_saved:
            self.checkpoint = f"saved ({self.done} cases)"
        self.current = None
        if self.mode == "lines":
            self._line(self.summary_line())
        self._draw(force=True)

    def finish(self, status: str) -> None:
        self.status = status
        self.current = None
        if self.mode == "lines":
            self._line(f"{self.title} | {self.variant}: {status} at {self.done}/{self.total} ({clock_text(self.clock() - self.started)})")
        else:
            self._draw(force=True)
            self.stream.write(f"{status}\n")
            self.stream.flush()

    def note(self, message: str) -> None:
        """A one-off message (e.g. a requested stop), above the live block."""
        self._clear()
        self.stream.write(message + "\n")
        self.stream.flush()
        self._drawn_lines = 0
        self._draw(force=True)

    # -- numbers -----------------------------------------------------------------------------------------------

    def mean_latency(self) -> float | None:
        return sum(self.latencies) / len(self.latencies) if self.latencies else None

    def eta(self) -> tuple[float | None, float | None, float | None]:
        """Remaining seconds from this session's mean case latency, with a 95 % interval of that mean (only from
        three cases on). It assumes the remaining cases are like the finished ones: thinking replies vary a lot."""
        remaining = self.total - self.done
        mean = self.mean_latency()
        if mean is None:
            return None, None, None
        estimate = remaining * mean
        n = len(self.latencies)
        if n < 3:
            return estimate, None, None
        sd = math.sqrt(sum((x - mean) ** 2 for x in self.latencies) / (n - 1))
        half = 1.96 * sd / math.sqrt(n)
        return estimate, remaining * max(0.0, mean - half), remaining * (mean + half)

    def snapshot(self) -> dict[str, Any]:
        elapsed = self.clock() - self.started
        estimate, low, high = self.eta()
        snapshot = {
            "title": self.title,
            "variant": self.variant,
            "status": self.status,
            "completed": self.done,
            "total": self.total,
            "percent": round(100 * self.done / self.total, 1) if self.total else None,
            "resumed": self.resumed,
            "elapsed_seconds": round(elapsed, 1),
            "session_generated_tokens": self.session_tokens,
            "session_tokens_per_second": round(self.session_tokens / self.session_seconds, 2) if self.session_seconds > 0 else None,
            "last_case_tokens_per_second": round(self.last_rate, 2) if self.last_rate is not None else None,
            "mean_case_latency_seconds": round(m, 2) if (m := self.mean_latency()) is not None else None,
            "invalid_responses": self.invalid,
            "estimated_remaining_seconds": round(estimate, 1) if estimate is not None else None,
            "estimated_remaining_interval_seconds": [round(low, 1), round(high, 1)] if low is not None and high is not None else None,
            "checkpoint": self.checkpoint,
        }
        if self.hourly_usd is not None:
            snapshot["cost_usd_so_far"] = round(elapsed / 3600 * self.hourly_usd, 2)
            snapshot["cost_usd_to_finish"] = round(estimate / 3600 * self.hourly_usd, 2) if estimate is not None else None
        return snapshot

    def block(self) -> list[str]:
        s = self.snapshot()
        estimate = clock_text(s["estimated_remaining_seconds"])
        if s["estimated_remaining_interval_seconds"]:
            low, high = s["estimated_remaining_interval_seconds"]
            estimate += f" (95 % range {clock_text(low)}-{clock_text(high)})"
        rate = f"{s['session_tokens_per_second']} tok/s" if s["session_tokens_per_second"] is not None else "-"
        if s["last_case_tokens_per_second"] is not None:
            rate += f" (last case {s['last_case_tokens_per_second']} tok/s)"
        lines = [
            f"Quantum Sentinel | {self.title}",
            self.variant,
            "",
            f"Progress: {s['completed']}/{s['total']} ({s['percent']}%)" + (f", {s['resumed']} resumed" if s["resumed"] else ""),
            f"Elapsed: {clock_text(s['elapsed_seconds'])}",
            f"Throughput: {rate}",
            f"Mean latency: {s['mean_case_latency_seconds']} s" if s["mean_case_latency_seconds"] is not None else "Mean latency: -",
            f"Generated tokens: {s['session_generated_tokens']:,}",
            f"Invalid responses: {s['invalid_responses']}",
            f"Estimated remaining: {estimate}",
        ]
        if self.hourly_usd is not None:
            to_finish = f"about USD {s['cost_usd_to_finish']} to finish" if s["cost_usd_to_finish"] is not None else "to finish: -"
            lines.append(f"Cost: USD {s['cost_usd_so_far']} so far, {to_finish}")
        lines.append(f"Checkpoint: {s['checkpoint']}")
        if self.current is not None:
            elapsed = self.clock() - self.current["started"]
            lines.append(f"Current case {self.current['number']}/{self.total}: {self.current['tokens']:,} tokens, {clock_text(elapsed)}")
        return lines

    def summary_line(self) -> str:
        s = self.snapshot()
        parts = [
            f"[{self.title} | {self.variant}] {s['completed']}/{s['total']} ({s['percent']}%)",
            f"elapsed {clock_text(s['elapsed_seconds'])}",
            f"{s['session_tokens_per_second'] if s['session_tokens_per_second'] is not None else '-'} tok/s",
            f"mean {s['mean_case_latency_seconds'] if s['mean_case_latency_seconds'] is not None else '-'} s",
            f"{s['session_generated_tokens']:,} tok",
            f"invalid {s['invalid_responses']}",
            f"ETA {clock_text(s['estimated_remaining_seconds'])}",
            f"checkpoint {s['checkpoint']}",
        ]
        if s["resumed"]:
            parts.insert(1, f"resumed {s['resumed']}")
        if self.hourly_usd is not None:
            parts.append(f"USD {s['cost_usd_so_far']}")
        return " | ".join(parts)

    # -- rendering ---------------------------------------------------------------------------------------------

    def _line(self, text: str) -> None:
        if self.mode == "off":
            return
        self.stream.write(text + "\n")
        self.stream.flush()

    def _clear(self) -> None:
        if self.mode == "tty" and self._drawn_lines:
            self.stream.write(f"\x1b[{self._drawn_lines}F\x1b[J")

    def _draw(self, force: bool = False) -> None:
        if self.mode != "tty":
            return
        now = self.clock()
        if not force and now - self._last_draw < 1.0:
            return
        self._last_draw = now
        lines = self.block()
        self._clear()
        self.stream.write("\n".join(lines) + "\n")
        self.stream.flush()
        self._drawn_lines = len(lines)
