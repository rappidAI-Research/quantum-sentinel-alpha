"""GPU preflight and cache-equivalence tooling (docs/EVAL_INFRASTRUCTURE.md § 6). The measuring functions run
here on the tiny Qwen3.5 model on CPU; that checks the tooling, not GPU performance or bfloat16 numerics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sentinel.eval import cache_validation, preflight
from sentinel.eval.io import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
CASES = load_jsonl(ROOT / "eval" / "sentinelbench" / "quickeval_v1.jsonl")[:3]


def test_preflight_refuses_final_test_and_holdout_files(tmp_path: Path) -> None:
    for name in ("final_test.eval_cases.jsonl", "holdout_reserved.eval_cases.jsonl"):
        with pytest.raises(preflight.PreflightRefused):
            preflight.refuse_protected(tmp_path / name, CASES)
    with pytest.raises(preflight.PreflightRefused):
        preflight.refuse_protected(tmp_path / "probe.jsonl", [{**CASES[0], "source_kind": "private_holdout"}])
    preflight.refuse_protected(tmp_path / "probe-train.jsonl", CASES)


def test_without_cuda_the_preflight_reports_it_and_loads_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cases = tmp_path / "probe-train.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES))
    monkeypatch.setattr(preflight, "environment", lambda: {"cuda_available": False, "packages": {}})
    monkeypatch.setattr(preflight, "HFBackend", lambda *a, **k: pytest.fail("no model may load without CUDA"))
    code = preflight.main(["perf", "--model", "m/x", "--revision", "a" * 40, "--cases", str(cases), "--full-cases", "316", "--output", str(tmp_path / "r.json")])
    report = json.loads((tmp_path / "r.json").read_text())
    assert code == 1 and report["problems"] == ["CUDA is not available"] and report["scientific_evaluation"] is False


def test_runtime_estimate_states_its_uncertainty() -> None:
    rows = [{"latency_seconds": s, "generated_tokens": t, "prompt_tokens": 900} for s, t in ((30.0, 750), (40.0, 1000), (50.0, 1250))]
    e = preflight.estimate(rows, full_cases=316, max_new_tokens=4096, hourly_usd=1.861)
    assert e["decoding_tokens_per_second"] == 25.0 and e["mean_case_seconds"] == 40.0
    assert e["estimated_seconds"] == 12640 and e["range_seconds"] == [9480, 15800]
    assert e["worst_case_seconds"] == round(316 * 4096 / 25.0)  # every case uses the whole budget
    assert e["estimated_usd"] == round(12640 / 3600 * 1.861, 2) and "not a measurement" in e["note"].lower()


def test_kernel_and_placement_checks() -> None:
    assert preflight.kernels_optimized({"a": "fla.ops.gated_delta_rule.chunk", "b": "causal_conv1d.cpp_functions.x"}) is True
    assert preflight.kernels_optimized({"a": "transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule"}) is False
    assert preflight.kernels_optimized(None) is None


def test_measuring_and_cache_equivalence_on_the_tiny_model() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from sentinel.eval.backends import GenerationSettings
    from tests.tiny_qwen import cpu_reference_kernels, tiny_backend

    with cpu_reference_kernels():
        backend = tiny_backend(GenerationSettings(max_new_tokens=12))
        rows = preflight.measure_cases(backend, CASES)
        assert len(rows) == 3 and all(r["generated_tokens"] and r["latency_seconds"] >= 0 for r in rows)
        assert backend.inference_cache["observed"]["incremental_decoding"] is True
        assert preflight.placement(backend._model)["offloading"] is False
        comparison = preflight.compare_cache(backend, CASES, fixed_prefix_only=True, thinking_probe=True)

    assert comparison["verdict"] == "equivalent" and len(comparison["cases"]) == 4
    assert comparison["cases"][-1]["thinking"]
    for row in comparison["cases"]:
        assert max(step["max_abs"] for step in row["fixed_prefix"]) < 1e-3
    assert any("decision_margins" in step for step in comparison["cases"][0]["fixed_prefix"])


def test_logit_metrics_distinguish_tail_noise_and_decisive_changes() -> None:
    torch = pytest.importorskip("torch")
    plain = torch.full((256,), -16.0)
    plain[:3] = torch.tensor([2.0, 1.875, 0.0])
    cached = plain.clone()
    cached[100] += 1.25  # a distant tail logit is irrelevant to both top tokens and the distribution
    cached[1] += 0.25
    report = cache_validation.logit_metrics(cached, plain, "bfloat16")
    assert report["max_abs"] == 1.25 and not report["argmax_agrees"] and not report["failures"]
    assert cache_validation.logit_metrics(cached, plain, "float32")["failures"]
    cached[0] += 4.0
    report = cache_validation.logit_metrics(cached, plain, "bfloat16", {"finding": 0, "no_finding": 2})
    assert "jsd" in report["failures"] and "decision_margin:finding/no_finding" in report["failures"]
    cached[50] = float("nan")
    assert cache_validation.logit_metrics(cached, plain, "bfloat16")["failures"] == ["nonfinite_logits"]


def test_fixed_prefix_detects_wrong_recurrent_state_and_dropped_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    monkeypatch.setattr(cache_validation, "CHECKPOINTS", (0, 1, 2))

    class HistoryModel:
        drop_cache = False

        def forward(self, input_ids, use_cache, logits_to_keep, cache=None):
            length = input_ids.shape[1] + (cache.get_seq_length() if cache else 0)
            history_sum = int(input_ids.sum())  # intentionally drops recurrent history during incremental decode
            state = SimpleNamespace(get_seq_length=lambda: length) if use_cache and not self.drop_cache else None
            return SimpleNamespace(logits=torch.tensor([[[history_sum, 0.0]]]), cache=state)

        __call__ = forward

    model = HistoryModel()
    backend = SimpleNamespace(_model=model)
    prompt = torch.tensor([[2, 3]])
    rows = cache_validation.fixed_prefix(backend, prompt, [2, 4], None, None, dtype="float32")
    assert not rows[0]["failures"]
    assert all("max_abs" in row["failures"] for row in rows[1:])
    model.drop_cache = True
    with pytest.raises(RuntimeError, match="cache did not retain"):
        cache_validation.fixed_prefix(backend, prompt, [2, 4], None, None, dtype="float32")


def test_matching_invalid_or_unterminated_outputs_are_inconclusive() -> None:
    invalid = {"tokens": [1], "fields": {"decision": "invalid"}, "stop_id": None, "seconds": 0}
    assert preflight._behaviour(invalid, invalid, "bfloat16")["failures"] == ["invalid_response", "missing_stop"]
    valid = {**invalid, "fields": {"decision": "no_finding"}, "stop_id": 3}
    assert not preflight._behaviour(valid, {**valid, "tokens": [2]}, "bfloat16")["failures"]
    assert preflight._behaviour(valid, {**valid, "tokens": [2]}, "float32")["failures"] == ["fp32_tokens_changed"]


def test_paired_diagnostics_are_deterministic_and_keep_complete_pairs() -> None:
    def pair(language, pair_id, size):
        return [{"case_id": f"{pair_id}/{decision}", "language": language, "pair_id": pair_id,
                 "code": "x" * size, "expected_decision": decision, "source_kind": preflight.PROBE_SOURCE_KIND}
                for decision in ("finding", "no_finding")]

    primary = sum((pair(lang, f"{lang}-short", 5) + pair(lang, f"{lang}-long", 50)
                   for lang in preflight.PAIRED_LANGUAGES[:-1]), [])
    fallback = pair("go", "go-short", 5) + pair("go", "go-long", 50) + pair("python", "py-shorter", 1)
    selected = preflight.paired_diagnostics(primary, fallback)
    assert selected == preflight.paired_diagnostics(list(reversed(primary)), list(reversed(fallback)))
    assert [c["pair_id"] for c in selected[::2]] == ["python-short", "javascript-short", "typescript-long", "go-long"]
    assert [c["expected_decision"] for c in selected[1::2]] == ["no_finding"] * 4
    with pytest.raises(preflight.PreflightRefused, match="go"):
        preflight.paired_diagnostics(primary, [])
