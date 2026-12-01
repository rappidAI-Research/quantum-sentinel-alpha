"""Bounded GPU preflight before expensive evaluations (docs/EVAL_INFRASTRUCTURE.md § 6). Never a scientific result.

    python -m sentinel.eval.preflight perf --model M --revision R --cases <file> [generation flags] \
        --case-limit 4 --full-cases 316 [--gpu-hourly-usd 1.861] --output report.json
    python -m sentinel.eval.preflight cache-equivalence --model M --revision R --cases <file> --case-limit 4 \
        [generation flags] --output report.json

`perf` checks CUDA, the GPU and its free memory, library and kernel versions, which Gated-DeltaNet / causal-conv1d
implementations transformers resolved, CPU offloading, the pinned revision and the effective inference cache;
then it times the model load, a warm-up and the first `--case-limit` cases of the case file (file order: a
predetermined subset), with the exact generation settings of the planned run, and estimates the full run.

`cache-equivalence` generates the same cases with and without the inference cache (greedy) and compares the
step logits (within a tolerance for the dtype), the tokens, and the parsed decision, CWE, lines, validity and stop
behaviour. A divergence is classified as a near-tie (the two best tokens were within the tolerance where they
split) or a material difference, which must be investigated before trusting cached results.

Both refuse final-test and reserved-holdout files. Neither writes a run artifact.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from sentinel.eval.backends import (
    DTYPES,
    KV_CACHE_MODES,
    QUANTIZATION_MODES,
    GenerationSettings,
    HFBackend,
    RuntimeSettings,
    kernel_implementations,
    package_versions,
)
from sentinel.eval.io import load_jsonl
from sentinel.eval.parse import parse_model_output
from sentinel.eval.prompt import PROMPT_VERSION, build_messages

PREFLIGHT_VERSION = "1"
PROTECTED_NAMES = ("final_test", "holdout_reserved", "holdout")
# Step-logit tolerance per dtype: one bfloat16 ulp near |logit| 10-30 is 0.06-0.125, and accumulation over 32
# layers by different kernels (chunked prefill vs recurrent decode) adds to it.
LOGIT_TOLERANCE = {"bfloat16": 0.5, "float16": 0.1, "float32": 1e-3}


class PreflightRefused(ValueError):
    pass


def refuse_protected(path: Path, cases: list[dict[str, Any]]) -> None:
    if any(name in path.name for name in PROTECTED_NAMES) or any(c.get("source_kind") == "private_holdout" for c in cases):
        raise PreflightRefused(f"{path} holds final-test or reserved-holdout cases: preflight uses authorized diagnostic cases only")


def environment() -> dict[str, Any]:
    """CUDA, GPU, memory and optional kernel packages (import-tested, not just installed)."""
    info: dict[str, Any] = {"packages": package_versions()}
    for module in ("fla", "causal_conv1d"):
        try:
            importlib.import_module(module)
            info[f"{module}_import"] = "ok"
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            info[f"{module}_import"] = f"{type(exc).__name__}: {exc}"[:300] if importlib.util.find_spec(module) else "not installed"
    try:
        import torch
    except ImportError:
        info["cuda_available"] = False
        return info
    info["cuda_available"] = torch.cuda.is_available()
    info["torch_cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        info["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "count": torch.cuda.device_count(),
            "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "total_gib": round(total / 2**30, 2),
            "free_gib_before_load": round(free / 2**30, 2),
        }
    return info


def placement(model: Any) -> dict[str, Any]:
    """Where the parameters are: a model partly on CPU or disk (accelerate offloading) is far slower."""
    devices: dict[str, int] = {}
    for parameter in model.parameters():
        devices[parameter.device.type] = devices.get(parameter.device.type, 0) + int(parameter.numel())
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    device_map = getattr(base, "hf_device_map", None) or {}
    offloaded = sorted({str(v) for v in device_map.values() if str(v) in {"cpu", "disk"}})
    return {"parameters_by_device": devices, "offloaded_to": offloaded, "offloading": bool(offloaded) or "meta" in devices or ("cpu" in devices and len(devices) > 1)}


def kernels_optimized(implementations: dict[str, str] | None) -> bool | None:
    if not implementations:
        return None
    return all(not impl.startswith("transformers.") for impl in implementations.values())


def warmup(backend: HFBackend, tokens: int = 8) -> float:
    """One short generation (compiles kernels, allocates the cache); timed separately from the cases."""
    import torch

    config = copy.deepcopy(backend._generation_config)
    config.max_new_tokens = tokens
    config.do_sample = False
    config.temperature = config.top_p = config.top_k = None
    inputs = backend._tokenizer("Warm-up.", return_tensors="pt", add_special_tokens=False).to(backend._model.device)
    start = time.perf_counter()
    with torch.inference_mode():
        backend._model.generate(**inputs, generation_config=config)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - start


def measure_cases(backend: HFBackend, cases: list[dict[str, Any]], prompt_version: str = PROMPT_VERSION) -> list[dict[str, Any]]:
    """Generate each case as run_model would and record timing and output health (no text is kept)."""
    from sentinel.eval.backends import case_seed

    rows = []
    for case in cases:
        if backend.generation.do_sample:
            backend.reseed(case_seed(backend.generation.seed, case["case_id"], backend.generation.seed_protocol))
        start = time.perf_counter()
        result = backend.generate(build_messages(case, prompt_version))
        latency = time.perf_counter() - start
        parsed = parse_model_output(result.text, case)
        rows.append(
            {
                "case_id": case["case_id"],
                "latency_seconds": round(latency, 3),
                "prompt_tokens": result.prompt_tokens,
                "generated_tokens": result.generated_tokens,
                "tokens_per_second": round(result.generated_tokens / latency, 2) if result.generated_tokens and latency > 0 else None,
                "stopped_on_end_of_turn": result.stopped,
                "hit_token_budget": bool(result.generated_tokens is not None and result.generated_tokens >= backend.generation.max_new_tokens),
                "decision": parsed.prediction["decision"],
                "invalid": parsed.prediction["decision"] == "invalid",
            }
        )
    return rows


def estimate(rows: list[dict[str, Any]], full_cases: int, max_new_tokens: int, hourly_usd: float | None) -> dict[str, Any]:
    """Runtime of the full run from the preflight cases. With a handful of cases the mean is uncertain: the report
    gives the range from the fastest and slowest preflight case and a worst case in which every case uses the
    whole token budget at the measured decoding speed."""
    latencies = [r["latency_seconds"] for r in rows]
    tokens = sum(r["generated_tokens"] or 0 for r in rows)
    seconds = sum(latencies)
    rate = tokens / seconds if seconds > 0 else None
    mean = statistics.mean(latencies) if latencies else None
    out: dict[str, Any] = {
        "preflight_cases": len(rows),
        "full_cases": full_cases,
        "decoding_tokens_per_second": round(rate, 2) if rate else None,
        "mean_case_seconds": round(mean, 2) if mean is not None else None,
        "estimated_seconds": round(mean * full_cases, 0) if mean is not None else None,
        "range_seconds": [round(min(latencies) * full_cases, 0), round(max(latencies) * full_cases, 0)] if latencies else None,
        "worst_case_seconds": round(full_cases * max_new_tokens / rate, 0) if rate else None,
        "note": "an estimate from few cases; thinking replies vary widely in length. Not a measurement of the full run.",
    }
    if hourly_usd is not None and mean is not None:
        out["estimated_usd"] = round(mean * full_cases / 3600 * hourly_usd, 2)
        out["worst_case_usd"] = round(out["worst_case_seconds"] / 3600 * hourly_usd, 2) if out["worst_case_seconds"] else None
    return out


# --------------------------------------------------------------------------------------------
# Cache equivalence
# --------------------------------------------------------------------------------------------


def _generate_with_logits(backend: HFBackend, case: dict[str, Any], use_cache: bool, prompt_version: str) -> dict[str, Any]:
    import torch

    rendered = backend._tokenizer.apply_chat_template(
        build_messages(case, prompt_version), tokenize=False, add_generation_prompt=True, enable_thinking=backend.generation.enable_thinking
    )
    inputs = backend._tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(backend._model.device)
    config = copy.deepcopy(backend._generation_config)
    config.use_cache = use_cache
    config.do_sample = False
    config.temperature = config.top_p = config.top_k = None
    config.return_dict_in_generate = True
    config.output_logits = True
    start = time.perf_counter()
    with torch.inference_mode():
        out = backend._model.generate(**inputs, generation_config=config)
    seconds = time.perf_counter() - start
    prompt = int(inputs["input_ids"].shape[1])
    tokens = [int(t) for t in out.sequences[0, prompt:].tolist()]
    logits = torch.stack([step[0].float().cpu() for step in out.logits]) if out.logits else torch.empty(0)
    from sentinel.eval.backends import truncate_at_stop

    answer = truncate_at_stop(tokens, backend._stop_ids)
    text = backend._tokenizer.decode(answer, skip_special_tokens=True)
    if rendered.rstrip().endswith("<think>"):
        text = "<think>" + text
    parsed = parse_model_output(text, case)
    return {"tokens": tokens, "logits": logits, "parsed": parsed.prediction, "stopped": len(answer) < len(tokens), "seconds": seconds, "input_ids": out.sequences}


def _finding_fields(prediction: dict[str, Any]) -> dict[str, Any]:
    finding = prediction.get("finding") or {}
    return {"decision": prediction.get("decision"), "cwe": finding.get("cwe"), "start_line": finding.get("start_line"), "end_line": finding.get("end_line")}


def classify_divergence(cached_tokens: list[int], plain_tokens: list[int], cached_logits: Any, plain_logits: Any, tolerance: float) -> dict[str, Any]:
    """How a cached and an uncached greedy reply relate.

    - identical: same tokens, and every step logit within `tolerance`;
    - near-tie divergence: the replies split at step t, every step logit up to and including t is within
      `tolerance`, and the two tokens the runs chose at t (not just any two leaders) are within `tolerance` of
      each other in BOTH runs' logits: a numerical tie that rounding can flip;
    - material divergence: anything else, including identical tokens with step logits beyond the tolerance."""
    common = 0
    for a, b in zip(cached_tokens, plain_tokens):
        if a != b:
            break
        common += 1
    diverged = cached_tokens != plain_tokens
    steps = min(common + 1, len(cached_logits), len(plain_logits))
    max_diff = float((cached_logits[:steps] - plain_logits[:steps]).abs().max()) if steps else 0.0
    logits_ok = max_diff <= tolerance
    gap_plain = gap_cached = None
    if diverged and common < min(len(cached_logits), len(plain_logits), len(cached_tokens), len(plain_tokens)):
        a, b = cached_tokens[common], plain_tokens[common]
        gap_plain = abs(float(plain_logits[common][a] - plain_logits[common][b]))
        gap_cached = abs(float(cached_logits[common][a] - cached_logits[common][b]))
    if not diverged:
        classification = "identical" if logits_ok else "material divergence"
    elif logits_ok and gap_plain is not None and gap_plain <= tolerance and gap_cached is not None and gap_cached <= tolerance:
        classification = "near-tie divergence"
    else:
        classification = "material divergence"
    return {
        "classification": classification,
        "first_divergence_step": common if diverged else None,
        "chosen_token_gap_uncached": round(gap_plain, 5) if gap_plain is not None else None,
        "chosen_token_gap_cached": round(gap_cached, 5) if gap_cached is not None else None,
        "max_abs_logit_difference": round(max_diff, 6),
        "argmax_agreement_before_divergence": bool((cached_logits[:common].argmax(-1) == plain_logits[:common].argmax(-1)).all()) if common else True,
    }


def compare_cache(backend: HFBackend, cases: list[dict[str, Any]], tolerance: float, prompt_version: str = PROMPT_VERSION) -> dict[str, Any]:
    """Greedy generation with and without the inference cache, case by case."""
    rows = []
    for case in cases:
        cached = _generate_with_logits(backend, case, True, prompt_version)
        plain = _generate_with_logits(backend, case, False, prompt_version)
        verdict = classify_divergence(cached["tokens"], plain["tokens"], cached["logits"], plain["logits"], tolerance)
        same_fields = _finding_fields(cached["parsed"]) == _finding_fields(plain["parsed"])
        rows.append(
            {
                "case_id": case["case_id"],
                **verdict,
                "tokens_cached": len(cached["tokens"]),
                "tokens_uncached": len(plain["tokens"]),
                "same_decision_cwe_lines": same_fields,
                "same_validity": (cached["parsed"]["decision"] == "invalid") == (plain["parsed"]["decision"] == "invalid"),
                "same_stop_behaviour": cached["stopped"] == plain["stopped"],
                "fields_cached": _finding_fields(cached["parsed"]),
                "fields_uncached": _finding_fields(plain["parsed"]),
                "seconds_cached": round(cached["seconds"], 2),
                "seconds_uncached": round(plain["seconds"], 2),
            }
        )
    material = [r["case_id"] for r in rows if r["classification"] == "material divergence"]
    return {
        "tolerance": tolerance,
        "cases": rows,
        "identical": sum(r["classification"] == "identical" for r in rows),
        "near_tie_divergences": sum(r["classification"] == "near-tie divergence" for r in rows),
        "material": material,
        "same_parsed_fields": sum(r["same_decision_cwe_lines"] for r in rows),
        "verdict": "equivalent" if not material else "investigate",
    }


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("perf", "cache-equivalence"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--adapter", type=Path)
        p.add_argument("--cases", type=Path, required=True)
        p.add_argument("--case-limit", type=int, default=4, help="the first N cases of the file (a predetermined subset)")
        p.add_argument("--max-new-tokens", type=int, default=384)
        p.add_argument("--enable-thinking", action="store_true")
        p.add_argument("--do-sample", action="store_true")
        p.add_argument("--temperature", type=float)
        p.add_argument("--top-p", type=float)
        p.add_argument("--top-k", type=int)
        p.add_argument("--generation-seed", type=int, default=0)
        p.add_argument("--dtype", choices=DTYPES, default="bfloat16")
        p.add_argument("--quantization", choices=QUANTIZATION_MODES, default="none")
        p.add_argument("--device", default="cuda")
        p.add_argument("--kv-cache", choices=KV_CACHE_MODES, default="auto")
        p.add_argument("--output", type=Path, required=True)
        if name == "perf":
            p.add_argument("--full-cases", type=int, required=True, help="cases of the planned run, for the runtime estimate")
            p.add_argument("--gpu-hourly-usd", type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cases = load_jsonl(args.cases)
    refuse_protected(args.cases, cases)
    cases = cases[: args.case_limit]
    if args.command == "cache-equivalence" and args.do_sample:
        print("cache-equivalence compares greedy decoding; --do-sample is ignored for it", file=sys.stderr)
    generation = GenerationSettings(
        max_new_tokens=args.max_new_tokens,
        enable_thinking=args.enable_thinking,
        do_sample=args.do_sample and args.command == "perf",
        temperature=args.temperature if args.command == "perf" else None,
        top_p=args.top_p if args.command == "perf" else None,
        top_k=args.top_k if args.command == "perf" else None,
        seed=args.generation_seed,
    )
    runtime = RuntimeSettings(device=args.device, dtype=args.dtype, quantization=args.quantization, kv_cache=args.kv_cache)
    report: dict[str, Any] = {
        "kind": "quantum-sentinel-alpha.performance-preflight" if args.command == "perf" else "quantum-sentinel-alpha.cache-equivalence",
        "preflight_version": PREFLIGHT_VERSION,
        "scientific_evaluation": False,
        "model": {"id": args.model, "revision": args.revision, "adapter": str(args.adapter) if args.adapter else None},
        "cases": {"path": str(args.cases), "first": len(cases)},
        "generation": generation.as_dict(),
        "runtime": runtime.as_dict(),
        "environment": environment(),
    }
    problems: list[str] = []
    if not report["environment"].get("cuda_available") and args.device.startswith("cuda"):
        problems.append("CUDA is not available")
        return _finish(args.output, report, problems)
    backend = HFBackend(args.model, args.revision, runtime, generation, adapter=args.adapter)
    start = time.perf_counter()
    backend.load()
    report["model_load_seconds"] = round(time.perf_counter() - start, 2)
    described = backend.describe()
    report["revision"] = {"verified": described.get("resolved_revision"), "matches": described.get("resolved_revision") == args.revision}
    implementations = kernel_implementations(backend._model)
    report["kernels"] = {"implementations": implementations, "optimized": kernels_optimized(implementations)}
    report["placement"] = placement(backend._model)
    report["warmup_seconds"] = round(warmup(backend), 3)
    if not report["revision"]["matches"]:
        problems.append("the loaded files are not the pinned revision")
    if report["kernels"]["optimized"] is False:
        problems.append("transformers resolved the PyTorch reference kernels, not flash-linear-attention / causal-conv1d")
    if report["placement"]["offloading"]:
        problems.append(f"parameters are offloaded ({report['placement']['offloaded_to'] or report['placement']['parameters_by_device']})")
    if args.command == "perf":
        rows = measure_cases(backend, cases)
        report["inference_cache"] = backend.inference_cache
        report["cases_measured"] = rows
        report["estimate"] = estimate(rows, args.full_cases, args.max_new_tokens, args.gpu_hourly_usd)
        cache = backend.inference_cache or {}
        if args.kv_cache != "off" and not (cache.get("observed") or {}).get("incremental_decoding"):
            problems.append("the inference cache was not used during decoding")
        if any(r["invalid"] for r in rows):
            problems.append(f"{sum(r['invalid'] for r in rows)} invalid replies in the preflight cases")
        if any(r["hit_token_budget"] for r in rows):
            problems.append(f"{sum(r['hit_token_budget'] for r in rows)} replies hit the token budget (truncated)")
        report["peak_vram_gib"] = backend.peak_vram_gib()
    else:
        tolerance = LOGIT_TOLERANCE[args.dtype]
        report["comparison"] = compare_cache(backend, cases, tolerance)
        if report["comparison"]["verdict"] != "equivalent":
            problems.append(f"material cache/no-cache differences in {report['comparison']['material']}")
    return _finish(args.output, report, problems)


def _finish(output: Path, report: dict[str, Any], problems: list[str]) -> int:
    from sentinel.eval.checkpoint import atomic_write_text

    report["problems"] = problems
    report["status"] = "ok" if not problems else "attention"
    atomic_write_text(output, json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    print(f"{report['kind']}: {report['status']} -> {output}")
    gpu = (report["environment"].get("gpu") or {})
    print(f"  GPU {gpu.get('name')} {gpu.get('free_gib_before_load')} / {gpu.get('total_gib')} GiB free; kernels optimized: {(report.get('kernels') or {}).get('optimized')}")
    if "estimate" in report:
        e = report["estimate"]
        print(f"  {e['decoding_tokens_per_second']} tok/s, mean case {e['mean_case_seconds']} s; full run about {_hours(e['estimated_seconds'])} (range {_hours((e['range_seconds'] or [None])[0])}-{_hours((e['range_seconds'] or [None, None])[-1])}, worst case {_hours(e['worst_case_seconds'])})")
    if "comparison" in report:
        c = report["comparison"]
        print(f"  cache vs no cache: {c['identical']} identical, {c['near_tie_divergences']} near-tie divergences, material: {c['material'] or 'none'}; parsed fields equal in {c['same_parsed_fields']}/{len(c['cases'])}")
    for problem in problems:
        print(f"  attention: {problem}", file=sys.stderr)
    return 0 if not problems else 1


def _hours(seconds: float | None) -> str:
    return "-" if seconds is None or not math.isfinite(seconds) else f"{seconds / 3600:.1f} h"


if __name__ == "__main__":
    raise SystemExit(main())
