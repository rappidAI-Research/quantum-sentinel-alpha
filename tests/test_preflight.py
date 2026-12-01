"""GPU preflight and cache-equivalence tooling (docs/EVAL_INFRASTRUCTURE.md § 6). The measuring functions run
here on the tiny Qwen3.5 model on CPU; that checks the tooling, not GPU performance or bfloat16 numerics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sentinel.eval import preflight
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
    from tests.tiny_qwen import tiny_backend

    backend = tiny_backend(GenerationSettings(max_new_tokens=12))
    rows = preflight.measure_cases(backend, CASES)
    assert len(rows) == 3 and all(r["generated_tokens"] and r["latency_seconds"] >= 0 for r in rows)
    assert backend.inference_cache["observed"]["incremental_decoding"] is True
    assert preflight.placement(backend._model)["offloading"] is False
    comparison = preflight.compare_cache(backend, CASES, tolerance=preflight.LOGIT_TOLERANCE["float32"])
    assert comparison["verdict"] == "equivalent" and comparison["identical"] == 3
    assert all(r["same_decision_cwe_lines"] and r["same_stop_behaviour"] and r["max_abs_logit_difference"] < 1e-3 for r in comparison["cases"])


def test_a_near_tie_needs_the_chosen_tokens_tied_and_the_logits_within_tolerance() -> None:
    # review round 2 (PR #24): uncached [10, 9.9, 0] vs cached [10, 9.9, 20]: the leaders tie, but the cached run
    # chose token 2, twenty logits away -> material, not a near-tie
    torch = pytest.importorskip("torch")
    plain = torch.tensor([[10.0, 9.9, 0.0]])
    cached = torch.tensor([[10.0, 9.9, 20.0]])
    verdict = preflight.classify_divergence([2], [0], cached, plain, tolerance=0.5)
    assert verdict["classification"] == "material divergence" and verdict["chosen_token_gap_uncached"] == 10.0
    tie_cached = torch.tensor([[9.95, 10.0, 0.0]])  # a real tie between the two chosen tokens, logits within tolerance
    assert preflight.classify_divergence([1], [0], tie_cached, plain, tolerance=0.5)["classification"] == "near-tie divergence"
    same_tokens_far_logits = torch.tensor([[10.0, 9.9, 3.0]])
    assert preflight.classify_divergence([0], [0], same_tokens_far_logits, plain, tolerance=0.5)["classification"] == "material divergence"
    assert preflight.classify_divergence([0], [0], plain + 0.01, plain, tolerance=0.5)["classification"] == "identical"
