"""Numerical diagnostics for Qwen3.5's attention and recurrent inference state."""

from __future__ import annotations

import inspect
import math
from contextlib import contextmanager, ExitStack
from itertools import combinations
from typing import Any
from unittest.mock import patch

from sentinel.eval.backends import _base_model, kernel_implementations

# Sample after prefill, around the convolution window, and after sustained recurrent decoding.
CHECKPOINTS = (0, 1, 2, 4, 8, 16, 24, 32, 48)
_KERNEL_NAMES = (
    "causal_conv1d_fn", "causal_conv1d_update",
    "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
)
# These are diagnostic guardrails in log units (JSD uses natural logs), set before GPU validation.
LIMITS = {
    "float32": {"max_abs": 1e-3},
    "bfloat16": {"centered_rms": 0.25, "jsd": 0.005, "margin": math.log(2)},
    "float16": {"centered_rms": 0.10, "jsd": 0.0025, "margin": math.log(1.5)},
}


@contextmanager
def reference_kernels(model: Any = None):
    """Select the upstream PyTorch implementations for one test or a reference preflight."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    with ExitStack() as stack:
        if hasattr(qwen, "torch_causal_conv1d_update"):
            # Earlier 5.x Transformers resolve kernels once into each layer's attributes.
            if model is None:  # CPU test scope, before tiny models are constructed
                for name in ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
                             "fused_recurrent_gated_delta_rule"):
                    stack.enter_context(patch.object(qwen, name, None))
            else:
                layers = [layer for layer in model.modules() if isinstance(layer, qwen.Qwen3_5GatedDeltaNet)]
                if not layers:
                    raise RuntimeError("no Qwen3.5 recurrent layers found")
                for layer in layers:
                    stack.enter_context(patch.object(layer, "causal_conv1d_fn", None))
                    stack.enter_context(patch.object(layer, "causal_conv1d_update", qwen.torch_causal_conv1d_update))
                    stack.enter_context(patch.object(layer, "chunk_gated_delta_rule", qwen.torch_chunk_gated_delta_rule))
                    stack.enter_context(patch.object(layer, "recurrent_gated_delta_rule", qwen.torch_recurrent_gated_delta_rule))
        else:
            # In current Transformers the dispatch is in module-level wrappers, including when CUDA packages
            # were imported before the test. The scope restores the exact callables on exit.
            for name in _KERNEL_NAMES:
                stack.enter_context(patch.object(qwen, name, inspect.unwrap(getattr(qwen, name))))
        yield


def selected_kernels(model: Any) -> dict[str, str] | None:
    """Resolve the diagnostic paths without changing the existing run fingerprint."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    selected = kernel_implementations(model)
    if selected and len(selected) == len(_KERNEL_NAMES):
        return selected
    layer = next((item for item in model.modules() if isinstance(item, qwen.Qwen3_5GatedDeltaNet)), None)
    if layer is None:
        return None
    if hasattr(qwen, "torch_causal_conv1d_update"):
        functions = (layer.causal_conv1d_fn or layer.conv1d.forward, layer.causal_conv1d_update,
                     layer.chunk_gated_delta_rule, layer.recurrent_gated_delta_rule)
    else:
        functions = tuple(getattr(qwen, name) for name in _KERNEL_NAMES)
    return {name: (selected or {}).get(name, f"{fn.__module__}.{fn.__qualname__}")
            for name, fn in zip(_KERNEL_NAMES, functions)}


@contextmanager
def strict_fp32(enabled: bool):
    if not enabled:
        yield
        return
    import torch

    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    previous = torch.get_float32_matmul_precision(), cudnn.allow_tf32
    try:
        matmul.allow_tf32 = False
        cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(previous[0])
        cudnn.allow_tf32 = previous[1]


def logit_metrics(cached: Any, plain: Any, dtype: str, decision_ids: dict[str, int] | None = None) -> dict[str, Any]:
    import torch

    limits = LIMITS[dtype]
    cached, plain = cached.float(), plain.float()
    if not bool((torch.isfinite(cached).all() & torch.isfinite(plain).all()).item()):
        return {"failures": ["nonfinite_logits"]}

    delta = cached - plain
    absolute = delta.abs()
    cached_logp, plain_logp = cached.log_softmax(0), plain.log_softmax(0)
    mixture = torch.logaddexp(cached_logp, plain_logp) - math.log(2)
    jsd = ((cached_logp.exp() * (cached_logp - mixture)).sum()
           + (plain_logp.exp() * (plain_logp - mixture)).sum()) / 2
    k = min(5, cached.numel())
    cached_top, plain_top = cached.topk(k).indices, plain.topk(k).indices
    a, b = int(cached.argmax()), int(plain.argmax())
    gap_cached, gap_plain = float(cached[a] - cached[b]), float(plain[b] - plain[a])
    metrics = {
        "max_abs": float(absolute.max()),
        "mean_abs": float(absolute.mean()),
        "rms": float(delta.square().mean().sqrt()),
        "centered_rms": float((delta - delta.mean()).square().mean().sqrt()),
        "p99_abs": float(torch.quantile(absolute, 0.99)),
        "jsd": max(0.0, float(jsd)),
        "top_k": k,
        "top_k_overlap": float((cached_top[:, None] == plain_top).any(dim=1).float().mean()),
        "argmax_agrees": a == b,
        "chosen_token_gap_cached": gap_cached,
        "chosen_token_gap_uncached": gap_plain,
    }
    failures = [name for name in ("max_abs", "centered_rms", "jsd") if name in limits and metrics[name] > limits[name]]
    margin_limit = limits.get("margin", limits.get("max_abs", 0.0))
    if a != b and (dtype == "float32" or max(gap_cached, gap_plain) > margin_limit):
        failures.append("argmax_changed")
    if decision_ids:
        margins = {}
        for (left, i), (right, j) in combinations(decision_ids.items(), 2):
            c, p = float(cached[i] - cached[j]), float(plain[i] - plain[j])
            margins[f"{left}/{right}"] = {"cached": c, "uncached": p}
            if abs(c - p) > (2 * limits["max_abs"] if dtype == "float32" else margin_limit):
                failures.append(f"decision_margin:{left}/{right}")
        metrics["decision_margins"] = margins
    return {**metrics, "failures": failures}


def fixed_prefix(backend: Any, prompt: Any, suffix: list[int], decision_step: int | None,
                 decision_ids: dict[str, int] | None, *, dtype: str) -> list[dict[str, Any]]:
    """Compare exact matching input histories, advancing one fresh hybrid cache by one token per step."""
    import torch

    steps = set(CHECKPOINTS) | ({decision_step} if decision_step is not None else set())
    if len(suffix) < max(steps):
        raise ValueError("fixed diagnostic continuation is shorter than its checkpoints")
    model = backend._model
    parameters = inspect.signature(_base_model(model).forward).parameters
    cache_key = "cache" if "cache" in parameters else "past_key_values"
    full = torch.cat((prompt, prompt.new_tensor([suffix])), dim=1)
    length = prompt.shape[1]

    with torch.inference_mode():
        cached = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        rows = []
        for step in range(max(steps) + 1):
            state = getattr(cached, cache_key, None)
            if state is None or state.get_seq_length() != length + step:
                raise RuntimeError(f"cache did not retain the expected prefix at step {step}")
            if step in steps:
                plain = model(input_ids=full[:, :length + step], use_cache=False, logits_to_keep=1)
                metrics = logit_metrics(cached.logits[0, -1], plain.logits[0, -1], dtype,
                                        decision_ids if step == decision_step else None)
                rows.append({"step": step, **metrics})
            if step < max(steps):
                cached = model(input_ids=full[:, length + step:length + step + 1],
                               use_cache=True, logits_to_keep=1, **{cache_key: state})
    return rows
