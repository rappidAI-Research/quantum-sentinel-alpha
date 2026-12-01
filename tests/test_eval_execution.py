"""Checkpointed, resumable, budgeted evaluation runs with live progress (docs/EVAL_INFRASTRUCTURE.md §§ 2-5).
A scripted backend stands in for the model: these tests cover the execution machinery, not model numerics."""

from __future__ import annotations

import io
import json
import signal
from pathlib import Path
from typing import Any

import pytest

from sentinel.eval import runner
from sentinel.eval.backends import GenerationResult, GenerationSettings, RuntimeSettings, case_seed
from sentinel.eval.checkpoint import CorruptCheckpoint, EvalCheckpoint, IncompatibleCheckpoint, canonical_sha256
from sentinel.eval.execution import EvaluationIncomplete, RunLimits, StopController
from sentinel.eval.io import load_jsonl
from sentinel.eval.progress import ProgressReporter, clock_text
from sentinel.eval.runner import run_quickeval, validate_run_artifact

ROOT = Path(__file__).resolve().parents[1]
CASES = load_jsonl(ROOT / "eval" / "sentinelbench" / "quickeval_v1.jsonl")[:8]
PINNED = "0123456789abcdef0123456789abcdef01234567"
SAMPLED = GenerationSettings(max_new_tokens=64, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
GREEDY = GenerationSettings(max_new_tokens=64)


class Scripted:
    """Deterministic stand-in: a sampled reply depends only on the seed it was given (as torch sampling does)."""

    name = "hf"

    def __init__(self, stop_after: int | None = None, abort_at: int | None = None, gpu: str = "NVIDIA L40S", tokens: int = 10) -> None:
        self.stop_after, self.abort_at, self.gpu, self.tokens = stop_after, abort_at, gpu, tokens
        self.calls = 0
        self.seed: int | None = None
        self.seeds: list[int] = []
        self.abort_check: Any = None
        self.token_callback: Any = None
        self.controller: StopController | None = None

    def load(self) -> None:
        return None

    def reseed(self, seed: int) -> None:
        self.seed = seed
        self.seeds.append(seed)

    def set_abort_check(self, check: Any) -> None:
        self.abort_check = check

    def set_token_callback(self, callback: Any) -> None:
        self.token_callback = callback

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult:
        self.calls += 1
        if self.token_callback is not None:
            for n in range(1, self.tokens + 1):
                self.token_callback(n)
        if self.abort_at is not None and self.calls == self.abort_at and self.controller is not None:
            self.controller.request_abort("terminated (SIGTERM)")
            return GenerationResult(text='{"decision": "fin', generated_tokens=3, prompt_tokens=100, stopped=False, interrupted=True)
        decision = "finding" if (self.seed if self.seed is not None else len(messages[-1]["content"])) % 2 else "no_finding"
        if decision == "finding":
            text = json.dumps({"decision": "finding", "cwe": "CWE-89", "start_line": 1, "end_line": 1, "evidence": "x"})
        else:
            text = json.dumps({"decision": "no_finding", "evidence": "x"})
        if self.stop_after is not None and self.calls == self.stop_after and self.controller is not None:
            self.controller.request_stop("interrupted (Ctrl+C)")
        return GenerationResult(text=text, generated_tokens=self.tokens, prompt_tokens=100, stopped=True)

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "resolved_revision": PINNED,
            "loaded_dtype": "bfloat16",
            "parameter_dtypes": {"bfloat16": 100},
            "gpu_name": self.gpu,
            "cuda_version": "13.2",
            "inference_cache": {"enabled": True, "cache_implementation": None},
            "kernel_implementations": {"causal_conv1d_fn": "causal_conv1d.cpp_functions.causal_conv1d_fn"},
        }

    def peak_vram_gib(self) -> float | None:
        return 17.0


def run(backend: Scripted, checkpoint: EvalCheckpoint | None = None, generation: GenerationSettings = SAMPLED, **kwargs: Any) -> dict[str, Any]:
    stop = kwargs.pop("stop", None) or StopController()
    backend.controller = stop
    return run_quickeval(
        CASES, backend, model_id="ornith-ai/Ornith-1.5-9B", revision=PINNED, generation=generation,
        runtime=RuntimeSettings(), cases_path="quickeval_v1.jsonl", checkpoint=checkpoint, stop=stop, **kwargs,
    )


def decisions(artifact: dict[str, Any]) -> list[tuple[str, Any]]:
    return [(p["case_id"], p["prediction"]) for p in artifact["predictions"]]


# --------------------------------------------------------------------------------------------
# Resume
# --------------------------------------------------------------------------------------------


def test_a_resumed_sampled_run_equals_an_uninterrupted_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": False})  # a clean, committed tree
    uninterrupted = run(Scripted())
    first = Scripted(stop_after=3)
    checkpoint = EvalCheckpoint(tmp_path / "run.checkpoint")
    with pytest.raises(EvaluationIncomplete) as stopped:
        run(first, checkpoint)
    assert (stopped.value.completed, stopped.value.total) == (3, len(CASES))
    assert len(checkpoint.cases_path.read_text().splitlines()) == 3
    second = Scripted()
    resumed = run(second, EvalCheckpoint(tmp_path / "run.checkpoint"))
    assert second.calls == len(CASES) - 3  # completed cases are never generated again
    assert decisions(resumed) == decisions(uninterrupted)  # same per-case seeds, same random numbers
    assert first.seeds + second.seeds == [case_seed(SAMPLED.seed, c["case_id"]) for c in CASES]
    assert [p["case_id"] for p in resumed["predictions"]] == [c["case_id"] for c in CASES]  # original order
    execution = resumed["execution"]
    assert execution["resumed_cases"] == 3 and len(execution["sessions"]) == 2
    assert execution["sessions"][0]["stopped"] == "interrupted (Ctrl+C)" and execution["sessions"][1]["stopped"] is None
    assert resumed["generation"]["seed_protocol"] == "per-case-v1"
    assert resumed["efficiency"]["generated_tokens"] == 10 * len(CASES)
    assert resumed["reportable_blockers"] == uninterrupted["reportable_blockers"]
    validate_run_artifact(resumed)


def test_an_aborted_case_is_discarded_and_generated_again(tmp_path: Path) -> None:
    checkpoint = EvalCheckpoint(tmp_path / "c")
    with pytest.raises(EvaluationIncomplete, match="SIGTERM"):
        run(Scripted(abort_at=3), checkpoint)
    lines = checkpoint.cases_path.read_text().splitlines()
    assert [json.loads(line)["index"] for line in lines] == [0, 1]  # the partial third case was never written
    second = Scripted()
    artifact = run(second, EvalCheckpoint(tmp_path / "c"))
    assert second.calls == len(CASES) - 2 and decisions(artifact) == decisions(run(Scripted()))


def test_a_cut_off_last_line_is_dropped_and_regenerated(tmp_path: Path) -> None:
    checkpoint = EvalCheckpoint(tmp_path / "c")
    with pytest.raises(EvaluationIncomplete):
        run(Scripted(stop_after=2), checkpoint)
    with checkpoint.cases_path.open("a") as handle:
        handle.write('{"index": 2, "case_id": "')  # power loss mid-write
    again = EvalCheckpoint(tmp_path / "c")
    second = Scripted()
    artifact = run(second, again)
    assert again.dropped_partial_line and second.calls == len(CASES) - 2
    assert decisions(artifact) == decisions(run(Scripted()))


def _interrupted(tmp_path: Path) -> EvalCheckpoint:
    checkpoint = EvalCheckpoint(tmp_path / "c")
    with pytest.raises(EvaluationIncomplete):
        run(Scripted(stop_after=3), checkpoint)
    return checkpoint


def test_damage_before_the_last_line_refuses_the_checkpoint(tmp_path: Path) -> None:
    checkpoint = _interrupted(tmp_path)
    lines = checkpoint.cases_path.read_text().splitlines()
    lines[0] = lines[0].replace('"index":0', '"index":0,"extra":1').replace("CWE", "CWX")
    checkpoint.cases_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(CorruptCheckpoint, match="line 1 is damaged"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"))


def test_duplicate_or_misplaced_cases_refuse_the_checkpoint(tmp_path: Path) -> None:
    checkpoint = _interrupted(tmp_path)
    first = checkpoint.cases_path.read_text().splitlines()[0]
    with checkpoint.cases_path.open("a") as handle:
        handle.write(first + "\n")
    with pytest.raises(CorruptCheckpoint, match="appears twice"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"))
    entry = json.loads(first)
    entry["index"] = 5
    lines = checkpoint.cases_path.read_text().splitlines()[:-1]
    lines[0] = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    checkpoint.cases_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(CorruptCheckpoint, match="not at its position"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"))
    record = dict(entry["record"], case_id="not-a-case")
    lines[0] = json.dumps({"index": 0, "case_id": "not-a-case", "record": record, "sha256": canonical_sha256(record)})
    checkpoint.cases_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(CorruptCheckpoint, match="not in the case set"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"))


def test_other_settings_or_environment_refuse_the_checkpoint(tmp_path: Path) -> None:
    _interrupted(tmp_path)
    other = GenerationSettings(max_new_tokens=64, do_sample=True, temperature=0.7, top_p=0.95, top_k=20)
    with pytest.raises(IncompatibleCheckpoint, match="generation.temperature"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"), generation=other)
    with pytest.raises(IncompatibleCheckpoint, match="generation"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"), generation=GREEDY)
    with pytest.raises(IncompatibleCheckpoint, match="gpu_name"):
        run(Scripted(gpu="NVIDIA A100"), EvalCheckpoint(tmp_path / "c"))


def test_cases_of_an_unverified_model_are_not_reused_after_the_model_is_repaired(tmp_path: Path) -> None:
    # review round 2 (PR #24): a session whose revision verification failed is another environment
    class Unverified(Scripted):
        def describe(self) -> dict[str, Any]:
            return {**super().describe(), "resolved_revision": None}

    checkpoint = EvalCheckpoint(tmp_path / "c")
    stop = StopController()
    first = Unverified(stop_after=3)
    first.controller = stop
    with pytest.raises(EvaluationIncomplete):
        run(first, checkpoint, stop=stop)
    with pytest.raises(IncompatibleCheckpoint, match="verified_revision"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"))


def test_a_code_change_needs_a_flag_and_makes_the_run_not_reportable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": False})
    _interrupted(tmp_path)
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "b" * 40, "dirty": False})
    with pytest.raises(IncompatibleCheckpoint, match="allow-code-change-on-resume"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"))
    artifact = run(Scripted(), EvalCheckpoint(tmp_path / "c"), allow_code_change=True)
    assert artifact["execution"]["resumed_across_code_commits"] is True
    assert "run was resumed across different code commits (--allow-code-change-on-resume)" in artifact["reportable_blockers"]
    assert artifact["reportable"] is False


def test_code_provenance_survives_a_crashed_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # review round 1 (PR #24): a session killed before it could record itself still counts
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": False})
    checkpoint = _interrupted(tmp_path)
    checkpoint.sessions_path.unlink()  # as if the process had been killed (no session line)
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "b" * 40, "dirty": False})
    artifact = run(Scripted(), EvalCheckpoint(tmp_path / "c"), allow_code_change=True)
    assert artifact["execution"]["resumed_across_code_commits"] is True and artifact["reportable"] is False
    assert [s["commit"] for s in artifact["execution"]["code_states"]] == ["a" * 40, "b" * 40]


def test_cases_from_an_earlier_dirty_session_keep_the_run_unreportable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # review round 1 (PR #24): reverting uncommitted changes before the resume does not launder those cases
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": True})
    _interrupted(tmp_path)
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": False})
    artifact = run(Scripted(), EvalCheckpoint(tmp_path / "c"))
    assert artifact["execution"]["earlier_session_with_uncommitted_code"] is True
    assert "an earlier session of this run used uncommitted (or unknown) evaluation code" in artifact["reportable_blockers"]
    clean = run(Scripted())
    assert "earlier session" not in " ".join(clean["reportable_blockers"]) and clean["execution"]["earlier_session_with_uncommitted_code"] is False


def test_a_checkpoint_directory_without_manifest_is_refused(tmp_path: Path) -> None:
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "cases.jsonl").write_text("{}\n")
    with pytest.raises(CorruptCheckpoint, match="no manifest"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"))


def test_duplicate_case_ids_in_the_case_set_are_refused() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        run_quickeval(CASES + CASES[:1], Scripted(), model_id="m", revision=PINNED, generation=GREEDY, runtime=RuntimeSettings(), cases_path="x")


# --------------------------------------------------------------------------------------------
# Limits and interruption
# --------------------------------------------------------------------------------------------


def test_a_token_budget_stops_between_cases_and_the_run_resumes(tmp_path: Path) -> None:
    checkpoint = EvalCheckpoint(tmp_path / "c")
    with pytest.raises(EvaluationIncomplete, match="generated-token budget"):
        run(Scripted(), checkpoint, limits=RunLimits(max_generated_tokens=25))
    assert len(checkpoint.cases_path.read_text().splitlines()) == 3  # 30 tokens >= 25 before the fourth case
    assert run(Scripted(), EvalCheckpoint(tmp_path / "c"))["execution"]["resumed_cases"] == 3


def test_wall_clock_limit_stops_before_a_case_that_would_overrun() -> None:
    limits = RunLimits(max_wall_seconds=100)
    assert limits.exceeded(10, 0, None) is None
    assert "would likely exceed" in limits.exceeded(70, 0, 40)
    assert "reached" in limits.exceeded(100, 0, None)
    assert RunLimits().exceeded(10**9, 10**9, 10.0) is None
    with pytest.raises(ValueError):
        RunLimits(max_wall_seconds=0)


def test_ctrl_c_stops_gracefully_then_aborts_and_sigterm_aborts() -> None:
    stop, messages = StopController(), []
    before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    with stop.signals(messages.append):
        assert signal.getsignal(signal.SIGINT) == stop._on_sigint
        stop._on_sigint(signal.SIGINT, None)
        assert stop.reason == "interrupted (Ctrl+C)" and not stop.abort_requested()
        stop._on_sigint(signal.SIGINT, None)
        assert stop.abort_requested()
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before  # restored
    term = StopController()
    term._on_sigterm(signal.SIGTERM, None)
    assert term.abort_requested() and "SIGTERM" in term.reason
    assert any("Ctrl+C again" in m for m in messages)


def test_without_a_checkpoint_an_interrupted_run_says_nothing_was_kept() -> None:
    with pytest.raises(EvaluationIncomplete, match="no checkpoint was kept"):
        run(Scripted(stop_after=2))


# --------------------------------------------------------------------------------------------
# Progress
# --------------------------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_line_progress_reports_counts_rates_and_eta_but_never_output() -> None:
    clock, stream = FakeClock(), io.StringIO()
    progress = ProgressReporter("DSO1 X2'", "foundation | thinking / sampled", 10, stream=stream, mode="lines", heartbeat_seconds=30, hourly_usd=1.861, clock=clock)
    progress.start(resumed=2, resumed_invalid=1, checkpointed=True)
    for latency in (30.0, 34.0, 38.0):
        progress.case_started(progress.done + 1)
        clock.now += latency / 2
        progress.heartbeat(400)
        clock.now += latency / 2
        progress.heartbeat(800)
        progress.case_finished(latency, 800, invalid=False, checkpoint_saved=True)
    text = stream.getvalue()
    assert "5/10 (50.0%)" in text and "resumed 2" in text and "invalid 1" in text and "checkpoint saved (5 cases)" in text
    assert "still generating" in text  # heartbeat during a long case
    snapshot = progress.snapshot()
    assert snapshot["mean_case_latency_seconds"] == 34.0 and snapshot["estimated_remaining_seconds"] == 170.0
    low, high = snapshot["estimated_remaining_interval_seconds"]
    assert low < 170 < high and snapshot["session_tokens_per_second"] == round(2400 / 102, 2)
    assert snapshot["cost_usd_so_far"] == round(102 / 3600 * 1.861, 2)
    assert "decision" not in text and "CWE" not in text


def test_tty_progress_redraws_a_block() -> None:
    stream, clock = io.StringIO(), FakeClock()
    progress = ProgressReporter("DSO1 X2'", "foundation | non-thinking / greedy", 4, stream=stream, mode="tty", clock=clock)
    progress.start(0, 0, True)
    progress.case_started(1)
    clock.now += 12
    progress.case_finished(12.0, 300, invalid=True, checkpoint_saved=True)
    out = stream.getvalue()
    assert "Quantum Sentinel | DSO1 X2'" in out and "Progress: 1/4 (25.0%)" in out and "Invalid responses: 1" in out
    assert "\x1b[" in out  # redrawn in place
    assert clock_text(3725) == "01:02:05" and clock_text(None) == "--:--:--"


def test_progress_snapshot_is_written_next_to_the_checkpoint(tmp_path: Path) -> None:
    checkpoint = EvalCheckpoint(tmp_path / "c")
    progress = ProgressReporter("t", "v", len(CASES), stream=io.StringIO(), mode="lines")
    run(Scripted(), checkpoint, progress=progress)
    snapshot = json.loads(checkpoint.progress_path.read_text())
    assert snapshot["completed"] == len(CASES) and snapshot["status"] == "complete"


# --------------------------------------------------------------------------------------------
# run_model: existing artifacts, exit codes
# --------------------------------------------------------------------------------------------


def _cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: Scripted, *extra: str) -> int:
    from sentinel.eval import run_model

    cases = tmp_path / "cases.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES))
    monkeypatch.setattr(run_model, "HFBackend", lambda *a, **kw: backend)
    return run_model.main([
        "--model", "ornith-ai/Ornith-1.5-9B", "--revision", PINNED, "--cases", str(cases), "--output", str(tmp_path / "run.json"),
        "--skip-coding-regression", "--progress", "off", *extra,
    ])


def clean_tree(monkeypatch: pytest.MonkeyPatch, commit: str = "a" * 40, dirty: bool = False) -> None:
    from sentinel.eval import run_model

    state = {"commit": commit, "dirty": dirty}
    monkeypatch.setattr(runner, "git_state", lambda: state)
    monkeypatch.setattr(run_model, "git_state", lambda: state)
    monkeypatch.setattr(run_model, "current_gpu_name", lambda: "NVIDIA L40S")


def test_run_model_skips_a_matching_artifact_and_refuses_others(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    clean_tree(monkeypatch)
    first = Scripted()
    assert _cli(tmp_path, monkeypatch, first) == 0
    assert (tmp_path / "run.json").is_file() and not (tmp_path / "run.json.checkpoint").exists()
    again = Scripted()
    assert _cli(tmp_path, monkeypatch, again) == 0 and again.calls == 0
    assert "already complete" in capsys.readouterr().out
    assert _cli(tmp_path, monkeypatch, Scripted(), "--max-new-tokens", "100") == 4
    assert "other settings" in capsys.readouterr().err
    artifact = json.loads((tmp_path / "run.json").read_text())
    del artifact["execution"]  # an artifact from before checkpointed execution
    (tmp_path / "run.json").write_text(json.dumps(artifact))
    assert _cli(tmp_path, monkeypatch, Scripted()) == 4
    err = capsys.readouterr().err
    assert "before checkpointed execution" in err and "history" in err
    assert json.loads((tmp_path / "run.json").read_text()) == artifact  # kept as it was
    assert _cli(tmp_path, monkeypatch, Scripted(), "--replace-existing") == 0


def test_run_model_exits_75_when_incomplete_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _cli(tmp_path, monkeypatch, Scripted(), "--max-generated-tokens", "25") == 75
    assert not (tmp_path / "run.json").exists() and (tmp_path / "run.json.checkpoint" / "cases.jsonl").is_file()
    second = Scripted()
    assert _cli(tmp_path, monkeypatch, second) == 0 and second.calls == len(CASES) - 3
    assert json.loads((tmp_path / "run.json").read_text())["execution"]["resumed_cases"] == 3


def test_run_model_refuses_an_incompatible_checkpoint_with_exit_4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli(tmp_path, monkeypatch, Scripted(), "--max-generated-tokens", "25") == 75
    assert _cli(tmp_path, monkeypatch, Scripted(), "--max-new-tokens", "99") == 4
    assert "different settings" in capsys.readouterr().err


def test_an_artifact_of_other_code_or_another_gpu_is_not_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # review round 3 (PR #24): equal settings are not enough; a rerun must not mix variants of older code or hardware
    from sentinel.eval import run_model

    clean_tree(monkeypatch)
    assert _cli(tmp_path, monkeypatch, Scripted()) == 0
    clean_tree(monkeypatch, commit="b" * 40)
    again = Scripted()
    assert _cli(tmp_path, monkeypatch, again) == 4 and again.calls == 0
    assert "other or uncommitted evaluation code" in capsys.readouterr().err
    clean_tree(monkeypatch, dirty=True)
    assert _cli(tmp_path, monkeypatch, Scripted()) == 4
    assert "uncommitted changes" in capsys.readouterr().err
    clean_tree(monkeypatch)
    monkeypatch.setattr(run_model, "current_gpu_name", lambda: "NVIDIA A100")
    assert _cli(tmp_path, monkeypatch, Scripted()) == 4
    assert "this machine has 'NVIDIA A100'" in capsys.readouterr().err
    clean_tree(monkeypatch)
    assert _cli(tmp_path, monkeypatch, Scripted()) == 0  # same code, clean tree, same GPU: reused


def test_coding_regression_of_a_sampled_run_has_its_own_seed(tmp_path: Path) -> None:
    # review round 3 (PR #24): its answers must not depend on whether security cases were generated or restored
    class Suite:
        name = "coding-v1"

        def __init__(self) -> None:
            self.seed_at_start: int | None = None

        def preflight(self) -> None:
            return None

        def run(self, backend: Scripted) -> Any:
            self.seed_at_start = backend.seed
            return type("R", (), {"as_dict": lambda self: {"status": "not_run", "reason": "test"}})()

    class Crashing(Suite):
        def run(self, backend: Scripted) -> Any:
            raise RuntimeError("killed during the coding regression")

    fresh, resumed_suite = Suite(), Suite()
    run(Scripted(), coding_suite=fresh)
    with pytest.raises(RuntimeError, match="coding regression"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"), coding_suite=Crashing())  # every case checkpointed, no artifact
    second = Scripted()
    run(second, EvalCheckpoint(tmp_path / "c"), coding_suite=resumed_suite)
    assert second.calls == 0  # every security case restored, none generated
    expected = case_seed(SAMPLED.seed, "coding-regression:coding-v1")
    assert fresh.seed_at_start == resumed_suite.seed_at_start == expected


class GeneratingSuite:
    """A coding-regression suite that generates one answer per task, as CodingV1 does."""

    name = "coding-v1"

    def __init__(self, tasks: int = 4) -> None:
        self.tasks, self.generated, self.sigint = tasks, 0, None

    def preflight(self) -> None:
        return None

    def run(self, backend: Any) -> Any:
        self.sigint = signal.getsignal(signal.SIGINT)
        for _ in range(self.tasks):
            backend.generate([{"role": "user", "content": "write a function"}])
            self.generated += 1
        return type("R", (), {"as_dict": lambda self: {"status": "not_run", "reason": "test"}})()


def test_the_invocation_limits_also_hold_during_the_coding_regression(tmp_path: Path) -> None:
    # review round 5 (PR #24): 8 cases x 10 tokens exhaust a budget of 80, so no coding task may start; coding
    # tokens count toward the budget; a run stopped there resumes with every security case restored
    first = GeneratingSuite()
    with pytest.raises(EvaluationIncomplete, match="token budget.*during the coding regression"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"), coding_suite=first, limits=RunLimits(max_generated_tokens=80))
    assert first.generated == 0
    second = GeneratingSuite()
    with pytest.raises(EvaluationIncomplete, match="during the coding regression"):
        run(Scripted(), EvalCheckpoint(tmp_path / "c"), coding_suite=second, limits=RunLimits(max_generated_tokens=20))
    assert second.generated == 2  # 2 x 10 coding tokens use the budget of this invocation
    session = EvalCheckpoint(tmp_path / "c").sessions()[-1]
    assert session["coding_generated_tokens"] == 20 and session["generated_tokens"] == 20 and "coding regression" in session["stopped"]
    backend, last = Scripted(), GeneratingSuite()
    artifact = run(backend, EvalCheckpoint(tmp_path / "c"), coding_suite=last)
    assert backend.calls == 4 and last.generated == 4  # no security case again; the coding regression in full
    assert artifact["execution"]["resumed_cases"] == len(CASES)


def test_sigterm_during_the_coding_regression_discards_the_partial_answer(tmp_path: Path) -> None:
    stop, suite = StopController(), GeneratingSuite()
    with pytest.raises(EvaluationIncomplete, match="SIGTERM.*during the coding regression"):
        run(Scripted(abort_at=len(CASES) + 2), EvalCheckpoint(tmp_path / "c"), coding_suite=suite, stop=stop)
    assert suite.generated == 1 and suite.sigint == stop._on_sigint  # the handlers stay installed through it
    assert len(EvalCheckpoint(tmp_path / "c").cases_path.read_text().splitlines()) == len(CASES)


def test_kv_cache_mode_is_part_of_the_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _cli(tmp_path, monkeypatch, Scripted(), "--max-generated-tokens", "25") == 75
    assert _cli(tmp_path, monkeypatch, Scripted(), "--kv-cache", "off") == 4  # a run started with the cache never mixes with one without
