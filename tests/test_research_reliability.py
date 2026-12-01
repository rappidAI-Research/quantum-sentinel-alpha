"""CPU contract, stopping, and orchestration regressions for controlled DSO1."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sentinel.eval import preflight, research, runner
from sentinel.eval.checkpoint import EvalCheckpoint, IncompatibleCheckpoint
from sentinel.eval.controlled import ReasoningBudget, ThinkingTransition, generate_controlled
from sentinel.eval.dso1_audit import runs_report
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE, EvaluationIncomplete
from sentinel.eval.parse import parse_model_output
from sentinel.eval.research_budget import BudgetExhausted, locked_budget
from tests.test_eval_execution import Scripted, run

GOOD = '{"decision":"no_finding","evidence":"No unsafe operation is shown."}'
CASE = {"case_id": "sample", "code": "return 1"}


class ProtocolTokenizer:
    unk_token_id = 0

    def apply_chat_template(self, messages, *, enable_thinking, **kwargs):
        return "Assistant:\n<think>\n" + ("" if enable_thinking else "\n</think>\n\n")

    def __call__(self, text, **kwargs):
        return {"input_ids": {"<think>": [5], "</think>": [6], "</think>\n\n": [6, 7]}[text]}

    def decode(self, ids, **kwargs):
        return "".join({5: "<think>", 6: "</think>", 7: "\n\n", 8: GOOD, 9: '{"decision":'}[t] for t in ids)


class ScriptedPhases:
    _tokenizer = ProtocolTokenizer()
    _stop_ids = [3, 4]
    _generation_config = SimpleNamespace(max_new_tokens=5, eos_token_id=_stop_ids)
    _thinking_transition = ThinkingTransition.from_tokenizer(_tokenizer, _stop_ids)

    def __init__(self, tokens: list[list[int]]):
        self.tokens = iter(tokens)
        self.calls = []

    def _generation_interrupted(self):
        return False

    def _generate_sequence(self, inputs, config, token_offset=0):
        import torch

        ids = inputs["input_ids"]
        reply = next(self.tokens)
        self.calls.append((ids.tolist()[0], config.max_new_tokens, config.eos_token_id, token_offset))
        return torch.cat((ids, ids.new_tensor([reply])), dim=1)


def generate(phase_tokens: list[list[int]]) -> tuple[Any, Any, list[Any]]:
    torch = pytest.importorskip("torch")
    backend = ScriptedPhases(phase_tokens)
    result = generate_controlled(backend, {"input_ids": torch.tensor([[10, 5]])}, ReasoningBudget(3, 2))
    parsed = parse_model_output(result.text, CASE, final_only=True, generation_error=result.reasoning["failure"])
    return result, parsed, backend.calls


def test_native_and_forced_transition_have_independent_budgets_and_counts():
    natural, parsed, calls = generate([[1, 2, 6], [8, 3]])
    assert calls == [([10, 5], 3, [6, 3, 4], 0), ([10, 5, 1, 2, 6], 2, [3, 4], 3)]
    assert natural.reasoning["termination"] == "natural" and natural.reasoning["inserted_tokens"] == 0
    assert not natural.reasoning["reasoning_budget_exhausted"]
    assert parsed.prediction["decision"] == "no_finding"

    forced, parsed, calls = generate([[1, 2, 2], [8, 3]])
    assert calls[-1] == ([10, 5, 1, 2, 2, 6, 7], 2, [3, 4], 3)
    assert forced.generated_tokens == 5 and forced.reasoning["inserted_tokens"] == 2
    assert forced.reasoning["termination"] == "forced" and forced.reasoning["reasoning_budget_exhausted"]
    assert parsed.visible_output == GOOD and parsed.prediction["decision"] == "no_finding"


@pytest.mark.parametrize(("phases", "error", "counts"), [
    ([[1, 3]], "unclosed thinking block", 1),
    ([[1, 5, 6]], "nested or misplaced thinking marker", 1),
    ([[6], [3]], "missing final answer", 2),
    ([[6], [9, 3]], "invalid final JSON", 2),
    ([[6], [8, 4]], "incorrect final stop token", 2),
    ([[6], [8, 8]], "final-answer token budget exhausted", 2),
    ([[6], [5, 3]], "unexpected thinking marker in final answer", 2),
])
def test_bad_phases_remain_invalid(phases, error, counts):
    result, parsed, calls = generate(phases)
    assert len(calls) == counts and parsed.prediction["decision"] == "invalid" and error in parsed.error
    assert result.reasoning["final_budget_exhausted"] == ("budget exhausted" in error)
    assert "<think>" not in parsed.visible_output


def test_controlled_parser_rejects_prose_and_original_parser_remains_available():
    assert parse_model_output("Decision follows " + GOOD, CASE).prediction["decision"] == "no_finding"
    assert parse_model_output("Decision follows " + GOOD, CASE, final_only=True).prediction["decision"] == "invalid"
    duplicate = parse_model_output('{"decision":"finding","decision":"no_finding"}', CASE, final_only=True)
    assert duplicate.prediction["decision"] == "invalid" and "duplicate JSON" in duplicate.error


def test_invalid_marker_configuration_fails_before_generation():
    with pytest.raises(ValueError, match="turn-stop"):
        ThinkingTransition.from_tokenizer(ProtocolTokenizer(), [3, 6])
    with pytest.raises(ValueError, match="template"):
        broken = ProtocolTokenizer()
        broken.apply_chat_template = lambda *a, **k: "<think>"
        ThinkingTransition.from_tokenizer(broken, [3, 4])


def probe_pairs(per_language=6):
    return [
        {"case_id": f"{lang}-{length}-{decision}", "language": lang, "code": "x" * length,
         "pair_id": f"{lang}-{length}", "expected_decision": decision, "source_kind": "zero_shot_probe"}
        for lang in preflight.PAIRED_LANGUAGES for length in range(1, per_language + 1)
        for decision in ("finding", "no_finding")
    ]


@pytest.mark.parametrize(("size", "selected"), [(3, 24), (6, 32)])
def test_pilot_selects_equal_paired_language_strata_independent_of_order(size, selected):
    cases = probe_pairs(size)
    pilot = research.select_pilot(cases)
    assert pilot == research.select_pilot(list(reversed(cases))) and len(pilot) == selected
    for language in preflight.PAIRED_LANGUAGES:
        matched = [r for r in pilot if r["language"] == language]
        assert len(matched) == selected // 4
        assert len({len(r["code"]) for r in matched}) == selected // 8
    for finding, fixed in zip(pilot[::2], pilot[1::2]):
        assert finding["pair_id"] == fixed["pair_id"]
        assert finding["expected_decision"] == "finding" and fixed["expected_decision"] == "no_finding"
    with pytest.raises(ValueError, match="three complete"):
        research.select_pilot(probe_pairs(2))


def test_guard_refuses_a_protected_export_before_opening_it(tmp_path, monkeypatch):
    protected = tmp_path / "holdout_reserved.jsonl"
    protected.touch()
    alias = tmp_path / "probe-train.jsonl"
    alias.symlink_to(protected)
    monkeypatch.setattr(preflight, "load_jsonl", lambda _: pytest.fail("protected path must not be opened"))
    with pytest.raises(ValueError, match="reserved-holdout"):
        research.authorized_probes(alias)


def test_invalid_and_forced_futility_use_full_denominator():
    assert research.reasons_to_stop(7, 0, 316) is None
    assert research.reasons_to_stop(15, 79, 316) is None
    assert "16 invalid" in research.reasons_to_stop(16, 0, 316)
    assert "80 forced" in research.reasons_to_stop(0, 80, 316)
    assert "2 invalid" in research.reasons_to_stop(2, 0, 32)


def test_budget_ledger_caps_total_across_stages_and_resumes(tmp_path):
    with locked_budget(tmp_path, usd=4, hourly=2, max_hours=1, pilot_minutes=30) as budget:
        assert budget.available("full") == 3600 and budget.available("pilot") == 1800
        budget._finish({"stage": "pilot", "name": "B/pilot"}, 1200, "exit 0")
        budget._finish({"stage": "full", "name": "B/train"}, 2400, "exit 75")
        with pytest.raises(BudgetExhausted, match="budget is exhausted"):
            budget.run(["must-not-launch"], "full", "B/validation")
        with pytest.raises(ValueError, match="already in use"):
            with locked_budget(tmp_path, 4, 2, None, 30):
                pytest.fail("another supervisor must not start")
    with locked_budget(tmp_path, usd=5, hourly=2, max_hours=2, pilot_minutes=30) as resumed:
        assert resumed.available("full") == 3600 and resumed.available("pilot") == 600


def test_watchdog_bounds_worker_and_records_interrupted_attempt(tmp_path):
    with locked_budget(tmp_path, usd=2, hourly=1, max_hours=None, pilot_minutes=1.2 / 60) as budget:
        code = budget.run([sys.executable, "-c", "import time; time.sleep(120)"], "pilot", "B/pilot")
        assert code == INCOMPLETE_EXIT_CODE
        assert budget.ledger["active"] is None and budget.ledger["attempts"][-1]["outcome"] == "budget watchdog"


def test_pilot_failure_blocks_full_evaluation_even_when_approved(tmp_path, monkeypatch):
    cases = (probe_pairs(6) * 5)[:200]
    selection = probe_pairs(3)
    summary = {
        "cases": 24, "invalid": 2, "invalid_rate": 2 / 24, "forced": 0, "forced_rate": 0,
        "reasoning_budget_exhausted": 0, "final_budget_exhausted": 2, "tokens_per_second": 25,
        "mean_seconds": 10, "p90_seconds": 12,
        "decision_quality": {"true_positive": 3, "true_negative": 4},
    }
    artifact = {"reportable_blockers": [], "efficiency": {"model_load_seconds": 10}}
    args = SimpleNamespace(root=tmp_path, train_cases=Path("train"), approve_full=True)
    monkeypatch.setattr(research, "authorized_probes", lambda _: cases)
    monkeypatch.setattr(research, "git_state", lambda: {"commit": "a" * 40, "dirty": False})
    monkeypatch.setattr(research, "select_pilot", lambda _: selection)
    monkeypatch.setattr(research, "run_slice", lambda *a: artifact)
    monkeypatch.setattr(research, "summarize", lambda _: summary)
    monkeypatch.setattr(research, "full_evaluation", lambda *a: pytest.fail("failed pilot cannot authorize full evaluation"))
    with locked_budget(tmp_path, 2, 2, None, 30) as budget:
        assert research.workflow(args, budget) == 2
    report = json.loads((tmp_path / "pilot-report.json").read_text())
    assert report["status"] == "blocked" and report["scientific_result"] is False and len(report["problems"]) == 2


def test_full_estimate_exceeding_remaining_budget_does_not_start_a_worker(tmp_path, monkeypatch):
    train = [{"case_id": f"t{i}"} for i in range(200)]
    validation = [{"case_id": f"v{i}"} for i in range(116)]
    monkeypatch.setattr(research, "authorized_probes", lambda _: validation)
    monkeypatch.setattr(research, "unfinished", lambda _, cases, *a: len(cases))
    monkeypatch.setattr(research, "run_slice", lambda *a: pytest.fail("budget gate must run first"))
    args = SimpleNamespace(root=tmp_path, validation_cases=Path("val"))
    pilot = {"execution": {"environment": {}}, "efficiency": {"model_load_seconds": 10}}
    with locked_budget(tmp_path, 1, 10, None, 30) as budget, pytest.raises(BudgetExhausted, match="whole-experiment"):
        research.full_evaluation(args, budget, train, pilot, Path("pilot"), {"mean_seconds": 40, "p90_seconds": 80})


class ControlledScripted(Scripted):
    def generate(self, messages):
        parent = super().generate(messages)
        return replace(parent, reasoning={
            "termination": "natural", "reasoning_tokens": 6, "final_tokens": 4, "inserted_tokens": 0,
            "reasoning_budget_exhausted": False, "final_budget_exhausted": False, "end_of_turn": True, "failure": None,
        })


def test_checkpoint_resume_preserves_seeds_and_forbids_reuse_under_native_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": False})
    monkeypatch.setattr(research.ResearchMonitor, "ready", lambda *a: None)

    def pilot():
        return research.ResearchMonitor("B", "pilot", 2, 0, {})

    checkpoint = EvalCheckpoint(tmp_path / "pilot.checkpoint")
    generation = research.generation_for("B")
    first = ControlledScripted(stop_after=3)
    with pytest.raises(EvaluationIncomplete) as exc:
        run(first, checkpoint, generation, research=pilot())
    assert exc.value.completed == 3
    with pytest.raises(IncompatibleCheckpoint, match="different settings"):
        run(Scripted(), checkpoint)
    second = ControlledScripted()
    resumed = run(second, checkpoint, generation, research=pilot())
    reference = ControlledScripted()
    uninterrupted = run(reference, generation=generation, research=pilot())
    assert first.seeds + second.seeds == reference.seeds
    assert resumed["metrics"] == uninterrupted["metrics"]
    assert resumed["research"]["stage"] == "pilot" and not resumed["reportable"]
    assert resumed["execution"]["resumed_cases"] == 3
    assert all(r["reasoning"]["final_tokens"] == 4 for r in resumed["predictions"])
    research.check_case_accounting(resumed)
    saved = tmp_path / "pilot.json"
    saved.write_text(json.dumps(resumed))
    with pytest.raises(ValueError, match="exploratory pilot"):
        runs_report([], {"pilot": saved})


def test_script_dry_run_uses_separate_directory(tmp_path):
    import os
    import subprocess

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["bash", str(root / "scripts" / "dso1_gpu.sh"), "x2-controlled", "--gpu-budget-usd", "2"],
        capture_output=True, text=True, cwd=tmp_path, env={**os.environ, "DRY_RUN": "1"}, check=True,
    )
    assert "--root runs/eval/dso1/dso1-x2-controlled-v1" in result.stderr
    assert "--train-cases runs/eval/dso1/x2/probe-train.jsonl" in result.stderr
    assert "--gpu-budget-usd 2" in result.stderr and "--approve-full" not in result.stderr
    assert not list(tmp_path.iterdir())
