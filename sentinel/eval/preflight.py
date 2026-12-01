"""Bounded GPU preflight before expensive evaluations (docs/EVAL_INFRASTRUCTURE.md § 6). Never a scientific result.

    python -m sentinel.eval.preflight perf --model M --revision R --cases <file> [generation flags] \
        --case-limit 4 --full-cases 316 [--gpu-hourly-usd 1.861] --output report.json
    python -m sentinel.eval.preflight cache-equivalence --model M --revision R --cases <file> --case-limit 4 \
        [generation flags] --output report.json

`perf` checks CUDA, the GPU and its free memory, library and kernel versions, which Gated-DeltaNet / causal-conv1d
implementations transformers resolved, CPU offloading, the pinned revision and the effective inference cache;
then it times the model load, a warm-up and the first `--case-limit` cases of the case file (file order: a
predetermined subset), with the exact generation settings of the planned run, and estimates the full run.

`cache-equivalence` replays identical token prefixes through one-token cached decoding and full uncached
forwards. Its separate greedy comparison checks whether valid decisions and stopping survive free-running
decoding, where a near-tie can send the two replies down different paths.

Both refuse final-test and reserved-holdout files. Neither writes a run artifact.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from sentinel.eval.backends import (
    DTYPES,
    KV_CACHE_MODES,
    QUANTIZATION_MODES,
    GenerationSettings,
    HFBackend,
    RuntimeSettings,
    package_versions,
    truncate_at_stop,
)
from sentinel.eval.cache_validation import CHECKPOINTS, LIMITS, fixed_prefix, reference_kernels, selected_kernels, strict_fp32
from sentinel.eval.decision_scores import PROBE_SOURCE_KIND, decision_token_ids
from sentinel.eval.io import load_jsonl
from sentinel.train.data import DECISION_PREFIX
from sentinel.eval.parse import parse_model_output
from sentinel.eval.prompt import PROMPT_VERSION, build_messages

PREFLIGHT_VERSION = "2"
PROTECTED_NAMES = ("final_test", "final-test", "holdout_reserved", "holdout")
PAIRED_LANGUAGES = ("python", "javascript", "typescript", "go")
MAX_DIAGNOSTIC_PROMPT_TOKENS = 4096
FIXED_CONTINUATION = " Review the supplied source and check the available context before reporting evidence."


class PreflightRefused(ValueError):
    pass


def refuse_protected(path: Path, cases: list[dict[str, Any]]) -> None:
    paths = (*path.parts, *path.resolve().parts)
    if any(name in part.lower() for part in paths for name in PROTECTED_NAMES) or any(
        c.get("source_kind") == "private_holdout" for c in cases
    ):
        raise PreflightRefused(f"{path} holds final-test or reserved-holdout cases: preflight uses authorized diagnostic cases only")


def read_cases(path: Path) -> list[dict[str, Any]]:
    refuse_protected(path, [])  # reject protected filenames and symlinks before opening them
    cases = load_jsonl(path)
    refuse_protected(path, cases)
    return cases


def paired_diagnostics(primary: list[dict[str, Any]], fallback: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One complete pair per language. Prefer train and choose by input length, without model outcomes."""
    pools = []
    for source in (primary, fallback):
        pairs: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        for case in source:
            if case.get("source_kind") != PROBE_SOURCE_KIND:
                raise PreflightRefused("paired diagnostics require authorized zero-shot probe exports")
            if case.get("pair_id") and case["expected_decision"] in ("finding", "no_finding"):
                pairs.setdefault((case["language"], case["pair_id"]), {})[case["expected_decision"]] = case
        pools.append(pairs)
    selection = []
    for index, language in enumerate(PAIRED_LANGUAGES):
        candidates = [(pid, pair) for (lang, pid), pair in pools[0].items() if lang == language and len(pair) == 2]
        if not candidates:
            candidates = [(pid, pair) for (lang, pid), pair in pools[1].items() if lang == language and len(pair) == 2]
        if not candidates:
            raise PreflightRefused(f"no complete authorized diagnostic pair for {language}")
        direction = 1 if index < 2 else -1
        _, pair = min(candidates, key=lambda item: (direction * sum(len(c["code"]) for c in item[1].values()), item[0]))
        selection.extend(pair[label] for label in ("finding", "no_finding"))
    return selection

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
    return all(not impl.startswith(("transformers.", "torch.")) for impl in implementations.values())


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


def _encode(backend: HFBackend, case: dict[str, Any], thinking: bool, prompt_version: str) -> tuple[str, Any]:
    rendered = backend._tokenizer.apply_chat_template(
        build_messages(case, prompt_version), tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    inputs = backend._tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    if inputs["input_ids"].shape[1] > MAX_DIAGNOSTIC_PROMPT_TOKENS:
        raise PreflightRefused(f"{case['case_id']} exceeds the {MAX_DIAGNOSTIC_PROMPT_TOKENS}-token diagnostic prompt bound")
    return rendered, inputs.to(backend._model.device)


def _greedy(backend: HFBackend, case: dict[str, Any], rendered: str, inputs: Any, use_cache: bool) -> dict[str, Any]:
    import torch

    config = copy.deepcopy(backend._generation_config)
    config.use_cache = use_cache
    config.do_sample = False
    config.temperature = config.top_p = config.top_k = None
    start = time.perf_counter()
    with torch.inference_mode():
        output = backend._model.generate(**inputs, generation_config=config)
    tokens = output[0, inputs["input_ids"].shape[1]:].tolist()
    seconds = time.perf_counter() - start
    answer = truncate_at_stop(tokens, backend._stop_ids)
    response = backend._tokenizer.decode(answer, skip_special_tokens=True)
    if rendered.rstrip().endswith("<think>"):
        response = "<think>" + response
    parsed = parse_model_output(response, case).prediction
    stop_id = tokens[len(answer)] if len(answer) < len(tokens) else None
    return {"tokens": tokens, "fields": _finding_fields(parsed), "stop_id": stop_id, "seconds": seconds}


def _finding_fields(prediction: dict[str, Any]) -> dict[str, Any]:
    finding = prediction.get("finding") or {}
    return {"decision": prediction.get("decision"), "cwe": finding.get("cwe"), "start_line": finding.get("start_line"), "end_line": finding.get("end_line")}


def _behaviour(cached: dict[str, Any], plain: dict[str, Any], dtype: str) -> dict[str, Any]:
    a, b = cached["tokens"], plain["tokens"]
    first = next((index for index, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) if a != b else None
    both_valid = all(result["fields"]["decision"] in ("finding", "no_finding", "abstain") for result in (cached, plain))
    same_stop = cached["stop_id"] == plain["stop_id"]
    same_fields = cached["fields"] == plain["fields"]
    failures = []
    if not both_valid:
        failures.append("invalid_response")
    if cached["stop_id"] is None or plain["stop_id"] is None:
        failures.append("missing_stop")
    if not same_stop:
        failures.append("stop_token_changed")
    if not same_fields:
        failures.append("parsed_fields_changed")
    if dtype == "float32" and first is not None:
        failures.append("fp32_tokens_changed")
    return {
        "tokens_cached": len(a), "tokens_uncached": len(b), "first_divergence_step": first,
        "both_valid": both_valid, "same_stop_behaviour": same_stop, "same_decision_cwe_lines": same_fields,
        "stop_token_cached": cached["stop_id"], "stop_token_uncached": plain["stop_id"],
        "fields_cached": cached["fields"], "fields_uncached": plain["fields"],
        "seconds_cached": round(cached["seconds"], 2), "seconds_uncached": round(plain["seconds"], 2),
        "failures": failures,
    }


def compare_cache(backend: HFBackend, cases: list[dict[str, Any]], prompt_version: str = PROMPT_VERSION,
                  *, fixed_prefix_only: bool = False, thinking_probe: bool = False) -> dict[str, Any]:
    """Record fixed-prefix metrics and, separately, decisions and stops from greedy completions."""
    dtype = backend.runtime.dtype
    tokenizer = backend._tokenizer
    decision_ids = decision_token_ids(tokenizer)
    decision_prefix = tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"]
    suffix = tokenizer(FIXED_CONTINUATION * 6, add_special_tokens=False)["input_ids"][: max(CHECKPOINTS)]
    rows = []
    for case in cases:
        rendered, inputs = _encode(backend, case, backend.generation.enable_thinking, prompt_version)
        # A forced decision anchor measures relative scores without relying on what greedy happened to emit.
        anchor = [] if backend.generation.enable_thinking else decision_prefix
        checkpoints = fixed_prefix(backend, inputs["input_ids"], (anchor + suffix)[:max(CHECKPOINTS)],
                                   len(anchor) or None, decision_ids, dtype=dtype)
        row = {"case_id": case["case_id"], "language": case["language"], "prompt_tokens": int(inputs["input_ids"].shape[1]),
               "fixed_prefix": checkpoints}
        if not fixed_prefix_only:
            cached = _greedy(backend, case, rendered, inputs, True)
            plain = _greedy(backend, case, rendered, inputs, False)
            row["behaviour"] = _behaviour(cached, plain, dtype)
        rows.append(row)
    if thinking_probe:
        # Longest rendered prompt, with a deterministic tie-break. Fixed replay under the thinking template
        # exercises the recurrent state beyond the opener. The sampled perf-B check observes a full reply.
        case = max(zip(cases, rows), key=lambda pair: (pair[1]["prompt_tokens"], pair[0]["case_id"]))[0]
        _, inputs = _encode(backend, case, True, prompt_version)
        rows.append({"case_id": case["case_id"], "language": case["language"], "thinking": True,
                     "prompt_tokens": int(inputs["input_ids"].shape[1]),
                     "fixed_prefix": fixed_prefix(backend, inputs["input_ids"], suffix, None, None, dtype=dtype)})
    numerical_failure = [r["case_id"] for r in rows if any(step["failures"] for step in r["fixed_prefix"])]
    behaviour_failure = [r["case_id"] for r in rows if r.get("behaviour", {}).get("failures")]
    return {
        "limits": LIMITS[dtype], "mode": "fixed-prefix-only" if fixed_prefix_only else "fixed-prefix-and-greedy",
        "cases": rows, "numerical_failures": numerical_failure, "behaviour_failures": behaviour_failure,
        "verdict": "investigate" if numerical_failure else "inconclusive" if behaviour_failure else "equivalent",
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
        if name == "cache-equivalence":
            p.add_argument("--paired-diagnostics", action="store_true", help="one complete authorized pair per language")
            p.add_argument("--fallback-cases", type=Path, help="authorized validation probe export for languages absent from train")
            p.add_argument("--reference-kernels", action="store_true", help="explicitly use PyTorch kernels for this comparison")
            p.add_argument("--fixed-prefix-only", action="store_true", help="omit free-running output checks in reference runs")
            p.add_argument("--thinking-probe", action="store_true", help="also replay the longest case with the thinking template")
        if name == "perf":
            p.add_argument("--full-cases", type=int, required=True, help="cases of the planned run, for the runtime estimate")
            p.add_argument("--gpu-hourly-usd", type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.case_limit < 1:
        parser.error("--case-limit must be positive")
    is_comparison = args.command == "cache-equivalence"
    reference = is_comparison and args.reference_kernels
    if is_comparison and args.fallback_cases and not args.paired_diagnostics:
        parser.error("--fallback-cases requires --paired-diagnostics")
    try:
        cases = read_cases(args.cases)
        if is_comparison and args.paired_diagnostics:
            fallback = read_cases(args.fallback_cases) if args.fallback_cases else []
            cases = paired_diagnostics(cases, fallback)
        else:
            cases = cases[: args.case_limit]
        if args.adapter and any(case.get("source_kind") == PROBE_SOURCE_KIND for case in cases):
            raise PreflightRefused("zero-shot diagnostics must run on the foundation")
        if not cases:
            raise PreflightRefused("the diagnostic subset is empty")
    except (OSError, ValueError) as exc:
        return _finish(args.output, {"kind": "quantum-sentinel-alpha.preflight", "preflight_version": PREFLIGHT_VERSION,
                                    "scientific_evaluation": False, "environment": {}}, [str(exc)])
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
        "cases": {
            "path": str(args.cases), "count": len(cases), "case_ids": [c["case_id"] for c in cases],
            "content_sha256": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
            "selection": "paired-language-context-v1" if is_comparison and args.paired_diagnostics else "first",
            "fallback_path": str(args.fallback_cases) if is_comparison and args.fallback_cases else None,
        },
        "generation": generation.as_dict(),
        "runtime": runtime.as_dict(),
        "environment": environment(),
    }
    problems: list[str] = []
    if not report["environment"].get("cuda_available") and args.device.startswith("cuda"):
        problems.append("CUDA is not available")
        return _finish(args.output, report, problems)
    backend = HFBackend(args.model, args.revision, runtime, generation, adapter=args.adapter)
    try:
        with strict_fp32(args.dtype == "float32"):
            start = time.perf_counter()
            backend.load()
            report["model_load_seconds"] = round(time.perf_counter() - start, 2)
            with reference_kernels(backend._model) if reference else nullcontext():
                _check(backend, args, cases, report, problems, reference)
    except (RuntimeError, ValueError) as exc:
        problems.append(f"{type(exc).__name__}: {exc}")
    return _finish(args.output, report, problems)


def _check(backend: HFBackend, args: argparse.Namespace, cases: list[dict[str, Any]], report: dict[str, Any],
           problems: list[str], reference: bool) -> None:
    described = backend.describe()
    resolved = described.get("resolved_revision")
    report["revision"] = {"verified": resolved, "matches": resolved == args.revision}
    implementations = selected_kernels(backend._model)
    optimized = kernels_optimized(implementations)
    report["kernels"] = {"implementations": implementations, "optimized": optimized,
                         "requested": "pytorch-reference" if reference else "optimized"}
    report["placement"] = placement(backend._model)
    report["tf32_disabled"] = args.dtype == "float32"
    if not report["revision"]["matches"]:
        problems.append("the loaded files are not the pinned revision")
    if reference and (len(implementations or {}) != 4 or optimized is not False
                      or not all(impl.startswith(("transformers.", "torch.")) for impl in implementations.values())):
        problems.append("could not verify the PyTorch reference kernels")
    if not reference and args.device.startswith("cuda") and (optimized is not True or len(implementations or {}) != 4):
        problems.append("could not verify all four optimized Qwen3.5 kernel implementations")
    if report["placement"]["offloading"] or (args.device.startswith("cuda") and
                                              set(report["placement"]["parameters_by_device"]) != {"cuda"}):
        problems.append(f"unexpected model placement: {report['placement']}")
    if problems:
        return
    if args.command == "perf":
        report["warmup_seconds"] = round(warmup(backend), 3)
        rows = measure_cases(backend, cases)
        report["inference_cache"] = backend.inference_cache
        report["cases_measured"] = rows
        report["estimate"] = estimate(rows, args.full_cases, args.max_new_tokens, args.gpu_hourly_usd)
        cache = backend.inference_cache or {}
        if args.kv_cache != "off" and not (cache.get("observed") or {}).get("incremental_decoding"):
            problems.append("the inference cache was not used during decoding")
        if any(r["invalid"] for r in rows):
            problems.append(f"{sum(r['invalid'] for r in rows)} invalid replies in the preflight cases")
        if any(not r["stopped_on_end_of_turn"] for r in rows):
            problems.append("one or more replies did not stop on an end-of-turn token")
        if not report["estimate"]["decoding_tokens_per_second"]:
            problems.append("no positive throughput measurement")
    else:
        comparison = compare_cache(backend, cases, fixed_prefix_only=args.fixed_prefix_only, thinking_probe=args.thinking_probe)
        report["comparison"] = comparison
        if comparison["numerical_failures"]:
            problems.append(f"fixed-prefix numerical differences in {comparison['numerical_failures']}")
        if comparison["behaviour_failures"]:
            problems.append(f"free-running validation inconclusive in {comparison['behaviour_failures']}")
    report["peak_vram_gib"] = backend.peak_vram_gib()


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
        print(f"  {c['mode']}: {c['verdict']}; {len(c['cases'])} diagnostic rows")
    for problem in problems:
        print(f"  attention: {problem}", file=sys.stderr)
    return 0 if not problems else 1


def _hours(seconds: float | None) -> str:
    return "-" if seconds is None or not math.isfinite(seconds) else f"{seconds / 3600:.1f} h"


if __name__ == "__main__":
    raise SystemExit(main())
