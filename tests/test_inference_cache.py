"""Inference cache (docs/EVAL_INFRASTRUCTURE.md § 1) on the real transformers Qwen3.5 code path: a tiny random
model on CPU, float32, PyTorch reference kernels. This verifies the implementation (configuration, hybrid cache,
isolation, equivalence of cached and uncached decoding); it is NOT GPU / bfloat16 / foundation evidence, which
`python -m sentinel.eval.preflight cache-equivalence` provides on the GPU machine."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from sentinel.eval.backends import (  # noqa: E402
    GenerationSettings,
    UnsupportedCacheConfiguration,
    case_seed,
    configure_inference_cache,
    kernel_implementations,
)
from tests.tiny_qwen import cpu_reference_kernels, tiny_backend, tiny_model  # noqa: E402

@pytest.fixture(autouse=True)
def _cpu_reference_dispatch():
    with cpu_reference_kernels():
        yield


MESSAGES = [{"role": "system", "content": "review"}, {"role": "user", "content": "def f(x):\n    return eval(x)"}]
OTHER = [{"role": "system", "content": "review"}, {"role": "user", "content": "func g(p *int) { *p = 1 }"}]


def test_auto_enables_the_cache_for_generation_only() -> None:
    backend = tiny_backend()
    cache = backend.inference_cache
    assert cache["requested"] == "auto" and cache["enabled"] and cache["default_cache_supported"]
    assert cache["model_config_use_cache"] is False and cache["cache_implementation"] is None  # nothing forced
    assert backend._generation_config.use_cache is True
    assert backend._model.config.use_cache is False  # training and teacher-forced scoring keep the model config


def test_off_disables_it_and_on_refuses_a_model_without_a_cache() -> None:
    assert tiny_backend(kv_cache="off")._generation_config.use_cache is False

    class NoCache(torch.nn.Module):
        config = type("C", (), {"use_cache": False})()

        @classmethod
        def _supports_default_dynamic_cache(cls) -> bool:
            return False

    class Config:
        use_cache = True
        cache_implementation = None

    with pytest.raises(UnsupportedCacheConfiguration, match="--kv-cache off"):
        configure_inference_cache(NoCache(), Config(), "on")
    assert configure_inference_cache(NoCache(), Config(), "auto")["enabled"] is False
    with pytest.raises(ValueError, match="kv_cache"):
        configure_inference_cache(NoCache(), Config(), "always")


def test_first_generation_proves_the_hybrid_cache_is_used() -> None:
    backend = tiny_backend()
    backend.generate(MESSAGES)
    observed = backend.inference_cache["observed"]
    assert observed["incremental_decoding"] is True and observed["decode_step_input_lengths"] == [1]
    assert observed["cache_class"] == "DynamicCache"
    # Qwen3.5: key/value layers for full attention, recurrent state for Gated DeltaNet
    assert set(observed["cache_layer_classes"]) == {"DynamicLayer", "LinearAttentionLayer"}
    plain = tiny_backend(kv_cache="off")
    plain.generate(MESSAGES)
    assert plain.inference_cache["observed"]["incremental_decoding"] is False and plain.inference_cache["observed"]["cache_class"] is None


def test_a_cache_that_is_configured_but_not_used_is_an_error() -> None:
    backend = tiny_backend()
    backend._generation_config.use_cache = False  # e.g. a transformers change that ignores the setting
    with pytest.raises(UnsupportedCacheConfiguration, match="did not use the cache"):
        backend.generate(MESSAGES)


def test_cached_and_uncached_greedy_decoding_agree() -> None:
    model = tiny_model()
    cached, plain = tiny_backend(model=model), tiny_backend(model=model, kv_cache="off")
    for messages in (MESSAGES, OTHER):
        a, b = cached.generate(messages), plain.generate(messages)
        assert (a.text, a.generated_tokens, a.stopped) == (b.text, b.generated_tokens, b.stopped)


def test_step_logits_of_cached_decoding_match_a_full_forward_pass() -> None:
    """Prefill + incremental steps (chunked and recurrent Gated-DeltaNet kernels, cached key/values) give the same
    logits as one uncached forward pass over the whole sequence, within float32 accuracy."""
    backend = tiny_backend()
    tokenizer, model = backend._tokenizer, backend._model
    inputs = tokenizer(tokenizer.apply_chat_template(MESSAGES), return_tensors="pt")
    config = backend._generation_config
    with torch.inference_mode():
        out = model.generate(**inputs, generation_config=config, return_dict_in_generate=True, output_logits=True)
        full = model(input_ids=out.sequences, use_cache=False).logits[0]
    prompt = inputs["input_ids"].shape[1]
    steps = torch.stack([step[0] for step in out.logits])
    reference = full[prompt - 1 : prompt - 1 + len(steps)]
    assert torch.allclose(steps, reference, atol=1e-4, rtol=1e-4), float((steps - reference).abs().max())


def test_no_cache_state_leaks_between_cases() -> None:
    model = tiny_model()
    backend = tiny_backend(model=model)
    first = backend.generate(MESSAGES)
    backend.generate(OTHER)
    again = backend.generate(MESSAGES)
    fresh = tiny_backend(model=model).generate(MESSAGES)
    assert first.text == again.text == fresh.text


def test_sampled_cases_reproduce_from_their_per_case_seed_in_any_order() -> None:
    generation = GenerationSettings(max_new_tokens=16, do_sample=True, temperature=1.0, top_k=50)
    backend = tiny_backend(generation)
    model = backend._model

    def run(order: list[tuple[str, list[dict[str, str]]]]) -> dict[str, str]:
        out = {}
        for case_id, messages in order:
            backend.reseed(case_seed(generation.seed, case_id))
            out[case_id] = backend.generate(messages).text
        return out

    forward = run([("a", MESSAGES), ("b", OTHER)])
    backward = run([("b", OTHER), ("a", MESSAGES)])
    assert forward == backward  # a resumed run (any subset, any order) draws the same numbers per case
    fresh = tiny_backend(generation, model=model)
    fresh.reseed(case_seed(generation.seed, "b"))
    assert fresh.generate(OTHER).text == forward["b"]  # also in a new process-like backend


def test_abort_ends_generation_at_the_next_token_and_marks_the_result() -> None:
    backend = tiny_backend(GenerationSettings(max_new_tokens=64))
    seen: list[int] = []
    backend.set_token_callback(seen.append)
    backend.set_abort_check(lambda: len(seen) >= 3)
    result = backend.generate(MESSAGES)
    assert result.interrupted and result.generated_tokens <= 4
    assert seen[:3] == [1, 2, 3]  # counts only: the heartbeat never sees text


def test_stopped_means_ended_on_a_stop_token_not_on_the_budget() -> None:
    model = tiny_model()
    unbounded = tiny_backend(GenerationSettings(max_new_tokens=6), model=model)
    unbounded._stop_ids, unbounded._generation_config.eos_token_id = [], []  # nothing can stop it
    budget = unbounded.generate(MESSAGES)
    tokens = [int(t) for t in budget.text.split()]
    assert budget.generated_tokens == 6 and budget.stopped is False
    stop_at = next(i for i, t in enumerate(tokens) if t not in tokens[:i] and i >= 1)
    stopping = tiny_backend(GenerationSettings(max_new_tokens=6), model=model)
    stopping._stop_ids, stopping._generation_config.eos_token_id = [tokens[stop_at]], [tokens[stop_at]]
    ended = stopping.generate(MESSAGES)
    assert ended.stopped is True and ended.text.split() == [str(t) for t in tokens[:stop_at]]  # nothing after the stop


def test_kernel_resolution_and_versions_are_recorded() -> None:
    from sentinel.eval.cache_validation import selected_kernels

    backend = tiny_backend()
    described = backend.describe()
    implementations = selected_kernels(backend._model)
    assert implementations and set(implementations) == {"torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"}
    assert described["kernel_implementations"] == kernel_implementations(backend._model)
    assert described["package_versions"]["transformers"] and "flash-linear-attention" in described["package_versions"]
    assert described["inference_cache"]["requested"] == "auto"


def test_teacher_forced_paths_never_build_a_cache(monkeypatch: Any) -> None:
    """The finding-bias prefix check and decision scoring run one forward pass with use_cache=False."""
    from sentinel.eval import decision_scores as ds

    backend = tiny_backend()
    calls: list[Any] = []
    original = backend._model.forward

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs.get("use_cache"))
        return original(*args, **kwargs)

    monkeypatch.setattr(backend._model, "forward", spy)
    backend._biased_decision_prefix(torch.tensor([[5, 6, 7]]))
    case = {"case_id": "c", "language": "python", "file": "a.py", "code": "eval(x)\n", "context": None}
    scored = ds.HFDecisionScorer(backend)(case)
    assert set(scored["logprob"]) == {"finding", "no_finding", "abstain"}
    assert len(calls) == 2 and all(flag is False for flag in calls)


def test_a_checkpointed_sampled_thinking_run_resumes_to_the_uninterrupted_result(tmp_path: Any) -> None:
    """End to end on the real HFBackend generation path: thinking + sampling + cache, aborted mid-reply (SIGTERM
    semantics), resumed by a new backend. Every case's RAW reply (the visible part of an unfinished thinking reply is
    empty, so the stored output alone would prove nothing) equals the uninterrupted run's, and the artifact validates."""
    from pathlib import Path

    from sentinel.eval.backends import HFBackend, RuntimeSettings
    from sentinel.eval.checkpoint import EvalCheckpoint
    from sentinel.eval.execution import EvaluationIncomplete, StopController
    from sentinel.eval.io import load_jsonl
    from sentinel.eval.runner import run_quickeval, validate_run_artifact
    from tests.tiny_qwen import CharTokenizer

    cases = load_jsonl(Path(__file__).resolve().parents[1] / "eval" / "sentinelbench" / "quickeval_v1.jsonl")[:5]
    generation = GenerationSettings(max_new_tokens=20, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, enable_thinking=True)
    model = tiny_model()

    class Loaded(HFBackend):
        def __init__(self, raw: dict[str, str], abort_on_call: int | None = None, stop: Any = None) -> None:
            super().__init__("tiny/qwen3_5", None, RuntimeSettings(device="cpu", dtype="float32"), generation)
            self.raw, self.calls, self.abort_on_call, self.stop = raw, 0, abort_on_call, stop

        def load(self) -> None:  # the tiny model instead of a download; configured exactly as load() does
            self._model, self._tokenizer = model, CharTokenizer()
            self._configure_generation(model)

        def generate(self, messages: Any) -> Any:
            self.calls += 1
            if self.calls == self.abort_on_call:  # SIGTERM in the middle of this reply
                self.set_token_callback(lambda tokens: self.stop.request_abort("terminated (SIGTERM)") if tokens >= 4 else None)
            result = super().generate(messages)
            if not result.interrupted:
                self.raw[messages[-1]["content"]] = result.text
            return result

    def run(b: Loaded, checkpoint: Any = None, stop: Any = None) -> dict[str, Any]:
        return run_quickeval(cases, b, model_id="tiny/qwen3_5", revision=None, generation=generation, runtime=b.runtime,
                             cases_path="quickeval", checkpoint=checkpoint, stop=stop)

    reference_raw: dict[str, str] = {}
    run(Loaded(reference_raw))
    assert len(set(reference_raw.values())) == len(cases)  # distinct sampled replies: the comparison is not vacuous
    stop, resumed_raw = StopController(), {}
    first = Loaded(resumed_raw, abort_on_call=3, stop=stop)
    with pytest.raises(EvaluationIncomplete, match="SIGTERM"):
        run(first, EvalCheckpoint(tmp_path / "c"), stop)
    assert len((tmp_path / "c" / "cases.jsonl").read_text().splitlines()) == 2  # the aborted third reply is not kept
    second = Loaded(resumed_raw)
    resumed = run(second, EvalCheckpoint(tmp_path / "c"))
    assert second.calls == len(cases) - 2
    assert resumed_raw == reference_raw  # each case drew exactly the random numbers of the uninterrupted run
    assert resumed["execution"]["resumed_cases"] == 2 and resumed["runtime"]["inference_cache"]["observed"]["incremental_decoding"]
    validate_run_artifact(resumed)


def test_cpu_reference_scope_overrides_resolved_cuda_wrappers_and_restores_them(monkeypatch):
    from functools import wraps
    from inspect import unwrap

    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from sentinel.eval.cache_validation import selected_kernels

    legacy = hasattr(qwen, "torch_causal_conv1d_update")
    names = ("causal_conv1d_fn", "causal_conv1d_update")
    simulated = {}
    for name in names:
        original = getattr(qwen, name)

        @wraps(unwrap(original) if original else qwen.torch_causal_conv1d_update)
        def cuda_only(*args, **kwargs):
            raise RuntimeError("Expected x.is_cuda() to be true, but got false.")

        simulated[name] = cuda_only
        monkeypatch.setattr(qwen, name, cuda_only)

    with cpu_reference_kernels():
        patched = selected_kernels(tiny_model())
        assert len(patched) == 4 and all(fn.startswith(("torch.", "transformers.")) for fn in patched.values())
        assert tiny_backend(GenerationSettings(max_new_tokens=3)).generate(MESSAGES).generated_tokens
        if legacy:
            assert qwen.causal_conv1d_fn is None
    assert all(getattr(qwen, name) is fn for name, fn in simulated.items())
