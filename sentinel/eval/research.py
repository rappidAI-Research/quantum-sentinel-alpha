"""Managed DSO1 controlled-reasoning pilot and explicitly approved evaluation."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import signal
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from jsonschema.exceptions import ValidationError

from sentinel.eval.backends import GenerationSettings, HFBackend, RuntimeSettings
from sentinel.eval.cache_validation import selected_kernels
from sentinel.eval.checkpoint import CheckpointError, EvalCheckpoint, atomic_write_text, canonical_sha256
from sentinel.eval.controlled import ReasoningBudget
from sentinel.eval.decision_scores import PROBE_SOURCE_KIND
from sentinel.eval.dso1_audit import environment_signature, runs_report, wilson
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE, EvaluationIncomplete, RunLimits, StopController
from sentinel.eval.io import case_set_sha256, validate_cases
from sentinel.eval.metrics import score
from sentinel.eval.preflight import PAIRED_LANGUAGES, environment, kernels_optimized, placement, read_cases
from sentinel.eval.progress import ProgressReporter
from sentinel.eval.prompt import PROMPT_VERSION
from sentinel.eval.research_budget import BudgetExhausted, ExperimentBudget, locked_budget, write_json
from sentinel.eval.run_model import reuse_problem
from sentinel.eval.runner import evaluation_fingerprint, execution_environment, git_state, load_artifact
from sentinel.eval.runner import run_quickeval, write_artifact
from sentinel.foundation_model import load_foundation

EXPERIMENT = "dso1-x2-controlled-v1"
POLICY = "operational-v1"
TOTAL_PER_VARIANT = 316
INVALID_PERCENT = 5
FORCED_PERCENT = 25
SPLIT_CASES = {"train": 200, "validation": 116}
SAMPLING = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20}
MIN_FREE_GIB = 22
CONTROL_SECONDS_PER_CASE = 384 / 20
PILOT_MINUTES = 45


def authorized_probes(path: Path) -> list[dict[str, Any]]:
    cases = read_cases(path)
    validate_cases(cases)
    if not cases or any(case.get("source_kind") != PROBE_SOURCE_KIND for case in cases):
        raise ValueError(f"{path} must be an existing authorized zero-shot probe export")
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError(f"{path} contains duplicate case IDs")
    return cases


def select_pilot(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One pair from each length stratum, three or four pairs per language."""
    pairs: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for case in cases:
        if case.get("pair_id") and case["expected_decision"] in ("finding", "no_finding"):
            halves = pairs.setdefault((case["language"], case["pair_id"]), {})
            if case["expected_decision"] in halves:
                raise ValueError(f"duplicate half in pair {case['pair_id']}")
            halves[case["expected_decision"]] = case
    by_language = {
        language: sorted(
            ((pid, p) for (lang, pid), p in pairs.items() if lang == language and len(p) == 2),
            key=lambda item: (sum(len(c["code"]) + len(c.get("context") or "") for c in item[1].values()), item[0]),
        )
        for language in PAIRED_LANGUAGES
    }
    per_language = min(4, *(len(pairs) for pairs in by_language.values()))
    if per_language < 3:
        raise ValueError("pilot requires at least three complete training-probe pairs per language")
    selection = []
    for stratum in range(per_language):
        for language, ordered in by_language.items():
            low, high = len(ordered) * stratum // per_language, len(ordered) * (stratum + 1) // per_language
            _, pair = min(ordered[low:high], key=lambda item: hashlib.sha256(
                f"{EXPERIMENT}:{language}:{item[0]}".encode()
            ).hexdigest())
            selection.extend(pair[label] for label in ("finding", "no_finding"))
    return selection


def generation_for(variant: str) -> GenerationSettings:
    if variant == "B":
        budgets = ReasoningBudget()
        return GenerationSettings(enable_thinking=True, controlled_reasoning=budgets,
                                  max_new_tokens=budgets.reasoning_tokens + budgets.final_tokens, **SAMPLING)
    return GenerationSettings(**(SAMPLING if variant == "C" else {}))


def reasons_to_stop(invalid: int, forced: int, planned: int) -> str | None:
    """A cap is unreachable when even perfect remaining responses cannot meet it."""
    for name, count, percent in (("invalid responses", invalid, INVALID_PERCENT), ("forced reasoning exits", forced, FORCED_PERCENT)):
        maximum = planned * percent // 100
        if count > maximum:
            return f"operational futility: {count} {name}; at most {maximum}/{planned} permitted even if all remaining cases pass"
    return None


def host_ready() -> None:
    facts = environment()
    if not facts.get("cuda_available"):
        raise RuntimeError("CUDA unavailable; verify the AWS GPU environment")
    if missing := [name for name in ("fla", "causal_conv1d") if facts.get(f"{name}_import") != "ok"]:
        raise RuntimeError(f"optimized kernel imports failed: {missing}; inspect the environment")
    if facts["gpu"]["free_gib_before_load"] < MIN_FREE_GIB:
        raise RuntimeError(f"less than {MIN_FREE_GIB} GiB GPU memory free before BF16 load")


def live_readiness(backend: HFBackend, expected_environment: dict[str, Any] | None) -> None:
    """Cheap current-host verification. The existing v2 cache numerics remain a separate check."""
    facts = backend.describe()
    if facts.get("resolved_revision") != backend.revision or facts.get("loaded_dtype") != "bfloat16":
        raise RuntimeError("loaded foundation revision or BF16 dtype differs from the planned run")
    devices = placement(backend._model)
    if devices["offloading"] or set(devices["parameters_by_device"]) != {"cuda"}:
        raise RuntimeError(f"unexpected offloading or placement: {devices}")
    kernels = selected_kernels(backend._model)
    if kernels_optimized(kernels) is not True or len(kernels or {}) != 4:
        raise RuntimeError("could not verify all four optimized convolution and Gated DeltaNet kernel paths")
    if expected_environment is not None and execution_environment(backend) != expected_environment:
        raise RuntimeError("the loaded environment differs from the accepted pilot; check CUDA, kernels, cache and revision")

    config = copy.deepcopy(backend._generation_config)
    config.max_new_tokens, config.min_new_tokens = 3, 2
    config.do_sample = False
    config.temperature = config.top_p = config.top_k = None
    inputs = backend._tokenizer("Readiness check.", return_tensors="pt", add_special_tokens=False).to(backend._model.device)
    backend._generate_sequence(inputs, config)
    if not ((backend.inference_cache or {}).get("observed") or {}).get("incremental_decoding"):
        raise RuntimeError("native incremental inference cache could not be observed")
    print(f"Technical preflight passed ({facts.get('gpu_name')}, pinned BF16, optimized kernels, incremental cache)", flush=True)


class ResearchMonitor:
    def __init__(self, variant: str, split: str, rate: float, elapsed_before: float,
                 prior: dict[str, int], expected_environment: dict[str, Any] | None = None,
                 projected_case_seconds: float | None = None) -> None:
        self.metadata = {"id": EXPERIMENT, "stage": "pilot" if split == "pilot" else "full",
                         "variant": variant, "split": split, "policy": POLICY}
        self.rate, self.elapsed_before, self.prior = rate, elapsed_before, prior
        self.expected_environment = expected_environment
        self.projected_case_seconds = projected_case_seconds
        self.started = time.monotonic()
        self.done = self.invalid = self.forced = self.exhausted = 0

    def ready(self, backend: HFBackend) -> None:
        live_readiness(backend, self.expected_environment)

    def restore(self, rows: list[dict[str, Any]]) -> None:
        if rows:
            print(f"Restored {len(rows)} completed cases from the checkpoint.", flush=True)
        for row in rows:
            self._count(row)

    def _count(self, record: dict[str, Any]) -> None:
        self.done += 1
        self.invalid += record["prediction"]["decision"] == "invalid"
        self.forced += (record.get("reasoning") or {}).get("termination") == "forced"
        self.exhausted += bool(record["generation_status"]["budget_exhausted"])

    def futility(self) -> str | None:
        if self.metadata["stage"] == "full" and self.metadata["variant"] == "B":
            return reasons_to_stop(self.prior["b_invalid"] + self.invalid, self.prior["b_forced"] + self.forced, TOTAL_PER_VARIANT)
        return None

    def record(self, record: dict[str, Any]) -> None:
        self._count(record)
        if self.metadata["stage"] == "full":
            done = self.prior["done"] + self.done
            invalid = self.prior["invalid"] + self.invalid
            exhausted = self.prior["exhausted"] + self.exhausted
            elapsed = self.elapsed_before + time.monotonic() - self.started
            remaining_b = TOTAL_PER_VARIANT - self.prior["b_done"] - (self.done if self.metadata["variant"] == "B" else 0)
            remaining_controls = 3 * TOTAL_PER_VARIANT - done - remaining_b
            projected = remaining_b * (self.projected_case_seconds or 0) + remaining_controls * CONTROL_SECONDS_PER_CASE
            print(f"  experiment {done}/{3 * TOTAL_PER_VARIANT} cases | invalid {invalid} ({invalid / done:.1%})"
                  f" | token budgets exhausted {exhausted} | elapsed {elapsed / 60:.1f} min"
                  f" | estimated remaining USD {projected * self.rate / 3600:.2f}", flush=True)


def summarize(artifact: dict[str, Any]) -> dict[str, Any]:
    rows = artifact["predictions"]
    count = len(rows)
    latencies = sorted(row["latency_seconds"] for row in rows)
    decisions = artifact["metrics"]
    reasoning = [row["reasoning"] for row in rows]
    invalid = decisions["invalid_predictions"]
    forced = sum(item["termination"] == "forced" for item in reasoning)
    exhausted = sum(item["reasoning_budget_exhausted"] for item in reasoning)
    final_exhausted = sum(item["final_budget_exhausted"] for item in reasoning)
    total_seconds = sum(latencies)
    prompt_lengths = [row["prompt_tokens"] for row in rows]
    return {
        "cases": count, "invalid": invalid, "invalid_rate": invalid / count,
        "valid_structured_replies": count - invalid, "structured_output_valid_rate": (count - invalid) / count,
        "forced": forced, "forced_rate": forced / count,
        "reasoning_budget_exhausted": exhausted, "reasoning_budget_exhaustion_rate": exhausted / count,
        "final_budget_exhausted": final_exhausted, "final_budget_exhaustion_rate": final_exhausted / count,
        "reasoning_tokens": sum(item["reasoning_tokens"] for item in reasoning),
        "final_tokens": sum(item["final_tokens"] for item in reasoning),
        "inserted_tokens": sum(item["inserted_tokens"] for item in reasoning),
        "prompt_tokens": {"min": min(prompt_lengths), "median": statistics.median(prompt_lengths), "max": max(prompt_lengths)},
        "mean_reasoning_tokens": statistics.mean(item["reasoning_tokens"] for item in reasoning),
        "mean_final_tokens": statistics.mean(item["final_tokens"] for item in reasoning),
        "max_reasoning_tokens": max(item["reasoning_tokens"] for item in reasoning),
        "max_final_tokens": max(item["final_tokens"] for item in reasoning),
        "end_of_turn": sum(item["end_of_turn"] for item in reasoning),
        "natural_closures": sum(item["termination"] == "natural" for item in reasoning),
        "unclosed": sum(item["termination"] == "unclosed" for item in reasoning),
        "tokens_per_second": sum(row["generated_tokens"] for row in rows) / total_seconds if total_seconds else 0,
        "mean_seconds": statistics.mean(latencies), "median_seconds": statistics.median(latencies),
        "p90_seconds": latencies[math.ceil(0.9 * count) - 1], "max_seconds": latencies[-1],
        "decision_quality": {
            "recall": decisions["recall"], "false_positive_rate": decisions["false_positive_rate"],
            "true_positive": decisions["true_positive"], "true_negative": decisions["true_negative"],
            "recall_wilson_95": wilson(decisions["true_positive"], decisions["positive_cases"]),
            "fpr_wilson_95": wilson(decisions["false_positive"], decisions["negative_cases"]),
        },
    }


def pilot_problems(summary: dict[str, Any], artifact: dict[str, Any]) -> list[str]:
    reasons = [blocker for blocker in artifact["reportable_blockers"]
               if not blocker.startswith("representative pilot for generation reliability")]
    if summary["cases"] not in (24, 32):
        reasons.append("the representative pilot must finish all 24 or 32 cases")
    if reason := reasons_to_stop(summary["invalid"], summary["forced"], summary["cases"]):
        reasons.append(reason)
    if summary["reasoning_budget_exhausted"] > summary["cases"] * FORCED_PERCENT // 100:
        reasons.append("reasoning-budget exhaustion exceeds 25%")
    if summary["final_budget_exhausted"] > summary["cases"] * INVALID_PERCENT // 100:
        reasons.append("final-answer budget exhaustion exceeds 5%")
    if summary["tokens_per_second"] <= 0 or summary["mean_seconds"] <= 0:
        reasons.append("pilot throughput or latency could not be measured")
    if not all(summary["decision_quality"][name] for name in ("true_positive", "true_negative")):
        reasons.append("pilot produced no true positive or no true negative")
    return reasons


def check_case_accounting(artifact: dict[str, Any]) -> None:
    for row in artifact["predictions"]:
        if "generation_status" not in row:
            raise ValueError("managed generation status is missing from an artifact")
        if artifact["research"]["variant"] == "B":
            reasoning = row.get("reasoning")
            if not reasoning or row["generated_tokens"] != reasoning["reasoning_tokens"] + reasoning["final_tokens"]:
                raise ValueError("missing or inconsistent two-phase token accounting")


def slice_fingerprint(cases: list[dict[str, Any]], variant: str, split: str) -> dict[str, Any]:
    metadata = ResearchMonitor(variant, split, 0, 0, {}).metadata
    generation = generation_for(variant)
    foundation = load_foundation()
    runtime = RuntimeSettings()
    backend = HFBackend(foundation.model_id, foundation.revision, runtime, generation)
    return evaluation_fingerprint(cases, backend, model_id=foundation.model_id, revision=foundation.revision,
                                  generation=generation, runtime=runtime, prompt_version=PROMPT_VERSION,
                                  calibration=None, coding_suite=None, research=metadata)


def slice_artifact(path: Path, cases: list[dict[str, Any]], variant: str, split: str,
                   expected_environment: dict[str, Any] | None = None) -> dict[str, Any]:
    artifact = load_artifact(path)
    fingerprint = slice_fingerprint(cases, variant, split)
    why = reuse_problem(artifact, canonical_sha256(fingerprint), git_state(), "hf")
    rows = artifact["predictions"]
    if (artifact.get("research") != fingerprint["research"] or artifact["generation"] != fingerprint["generation"]
            or artifact["execution"]["fingerprint"] != fingerprint or artifact["contract"] != fingerprint["contract"]
            or artifact["cases"]["sha256"] != case_set_sha256(cases)
            or [(row["case_id"], row["expected_decision"]) for row in rows] !=
               [(case["case_id"], case["expected_decision"]) for case in cases]):
        raise ValueError(f"{path}: unexpected protocol, split or case set; preserved")
    if why:
        raise ValueError(f"{path}: {why}; preserved. Use a matching clean checkout and GPU environment.")
    if expected_environment is not None and artifact["execution"]["environment"] != expected_environment:
        raise ValueError(f"{path}: execution environment differs from the accepted pilot")
    check_case_accounting(artifact)
    if artifact["metrics"] != score(cases, [row["prediction"] for row in rows]).as_dict():
        raise ValueError(f"{path}: recorded metrics disagree with the predictions; preserved")
    return artifact


def worker(args: argparse.Namespace) -> int:
    signal.setitimer(signal.ITIMER_REAL, args.seconds)  # independently bound an orphaned child
    foundation = load_foundation()
    if (foundation.model_id, foundation.revision) != (
        "ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
    ):
        raise ValueError(f"{EXPERIMENT} requires the original pinned Ornith-1.5-9B foundation")
    cases = authorized_probes(args.cases)
    generation = generation_for(args.variant)
    runtime = RuntimeSettings()
    backend = HFBackend(foundation.model_id, foundation.revision, runtime, generation)
    expected = load_artifact(args.pilot)["execution"]["environment"] if args.pilot else None
    monitor = ResearchMonitor(args.variant, args.split, args.hourly, args.elapsed_before, json.loads(args.prior),
                              expected_environment=expected, projected_case_seconds=args.projected_case_seconds)
    checkpoint = EvalCheckpoint(args.output.with_name(args.output.name + ".checkpoint"))
    progress = ProgressReporter(EXPERIMENT, f"{args.split} / {args.variant}", len(cases), mode="lines", hourly_usd=args.hourly)
    host_ready()
    artifact = run_quickeval(cases, backend, model_id=foundation.model_id, revision=foundation.revision,
                             generation=generation, runtime=runtime, cases_path=str(args.cases),
                             checkpoint=checkpoint, progress=progress, stop=StopController(),
                             limits=RunLimits(max_wall_seconds=args.seconds), research=monitor)
    check_case_accounting(artifact)
    if args.output.exists():
        raise ValueError(f"output already exists and is preserved: {args.output}")
    write_artifact(args.output, artifact)
    print(f"Validated artifact saved at {args.output}. Checkpoint retained.", flush=True)
    return 0


def run_slice(args: argparse.Namespace, budget: ExperimentBudget, path: Path, cases_path: Path,
              cases: list[dict[str, Any]], variant: str, split: str, prior: dict[str, int],
              pilot: Path | None = None, expected: dict[str, Any] | None = None,
              projected_case_seconds: float = 0.0) -> dict[str, Any]:
    if not path.exists():
        stage = "pilot" if split == "pilot" else "full"
        print(f"Starting {stage} {variant}/{split} ({len(cases)} cases, {budget.available(stage) / 60:.1f} min left)", flush=True)
        command = [
            sys.executable, "-m", "sentinel.eval.research", "_slice", "--output", str(path),
            "--cases", str(cases_path), "--variant", variant, "--split", split,
            "--hourly", str(args.hourly), "--prior", json.dumps(prior),
            "--projected-case-seconds", str(projected_case_seconds),
        ]
        if pilot is not None:
            command += ["--pilot", str(pilot)]
        code = budget.run(command, stage, f"{variant}/{split}")
        if code == INCOMPLETE_EXIT_CODE:
            raise BudgetExhausted(
                f"{variant}/{split} stopped early ({budget.ledger['attempts'][-1]['outcome']}); "
                f"completed cases retained in {path.name}.checkpoint. See the preceding stop reason before resuming."
            )
        if code:
            raise RuntimeError(f"{variant}/{split} failed (exit {code}); inspect the error above. Completed cases are retained.")
    else:
        print(f"Verifying completed {variant}/{split} at {path}", flush=True)
    return slice_artifact(path, cases, variant, split, expected)


def unfinished(path: Path, cases: list[dict[str, Any]], variant: str, split: str,
               expected: dict[str, Any]) -> int:
    if path.exists():
        artifact = slice_artifact(path, cases, variant, split, expected)
        if not artifact["reportable"]:
            raise ValueError(f"{path} failed provenance checks: {artifact['reportable_blockers']}")
        return 0
    checkpoint = EvalCheckpoint(path.with_name(path.name + ".checkpoint"))
    if not checkpoint.exists():
        return len(cases)
    manifest = json.loads(checkpoint.manifest_path.read_text(encoding="utf-8"))
    required = canonical_sha256(slice_fingerprint(cases, variant, split))
    if (manifest.get("fingerprint_sha256") != required or manifest.get("git_commit") != git_state()["commit"]
            or manifest.get("environment") not in (None, expected)):
        raise ValueError(f"{checkpoint.directory} differs from the planned fingerprint, code or environment; preserved")
    return len(cases) - len(checkpoint.inspect_cases(cases))


def full_evaluation(args: argparse.Namespace, budget: ExperimentBudget, train: list[dict[str, Any]],
                    pilot: dict[str, Any], pilot_path: Path, summary: dict[str, Any]) -> None:
    sets = {"train": train, "validation": authorized_probes(args.validation_cases)}
    if any(len(sets[split]) != size for split, size in SPLIT_CASES.items()):
        raise ValueError(f"full evaluation requires the original training and validation probe counts {SPLIT_CASES}")
    if {r["case_id"] for r in train} & {r["case_id"] for r in sets["validation"]}:
        raise ValueError("the training and validation probes overlap")
    expected = pilot["execution"]["environment"]
    per_case = max(summary["mean_seconds"], summary["p90_seconds"]) * 1.15
    startup = max(60.0, pilot["efficiency"]["model_load_seconds"])
    plan = [(variant, split, args.root / f"{split}-{variant}.json") for variant in ("B", "A", "C") for split in sets]
    remaining = {}
    for variant, split, path in plan:
        count = unfinished(path, sets[split], variant, split, expected)
        remaining[path] = 0.0 if path.exists() else startup + count * (per_case if variant == "B" else CONTROL_SECONDS_PER_CASE)
    remaining_seconds = sum(remaining.values())
    print(f"Full-evaluation estimate for remaining cases: {remaining_seconds / 3600:.2f} h"
          f" / USD {budget.usd(remaining_seconds):.2f}; available USD {budget.usd(budget.available('full')):.2f}", flush=True)
    if remaining_seconds > budget.available("full"):
        raise BudgetExhausted("remaining evaluation estimate exceeds the whole-experiment time or USD budget; no additional cases started")

    prior = dict.fromkeys(("done", "invalid", "exhausted", "b_done", "b_invalid", "b_forced"), 0)
    by_split: dict[str, dict[str, Path]] = {split: {} for split in sets}
    diagnostics = {}
    for variant, split, path in plan:
        before = reasons_to_stop(prior["b_invalid"], prior["b_forced"], TOTAL_PER_VARIANT)
        if before:
            raise EvaluationIncomplete(before, prior["b_done"], TOTAL_PER_VARIANT, str(args.root))
        if not path.exists() and sum(remaining.values()) > budget.available("full"):
            raise BudgetExhausted("actual worker time has made the remaining estimate exceed the budget; checkpoints retained")
        source = args.train_cases if split == "train" else args.validation_cases
        artifact = run_slice(args, budget, path, source, sets[split], variant, split, prior,
                             pilot_path, expected, per_case)
        remaining.pop(path)
        if not artifact["reportable"] or environment_signature(artifact) != environment_signature(pilot):
            raise ValueError(f"{path} does not pass full-evaluation provenance checks; it is preserved")
        invalid = artifact["metrics"]["invalid_predictions"]
        count = len(artifact["predictions"])
        prior["done"] += count
        prior["invalid"] += invalid
        prior["exhausted"] += sum(row["generation_status"]["budget_exhausted"] for row in artifact["predictions"])
        if variant == "B":
            measured = summarize(artifact)
            diagnostics[split] = measured
            prior["b_done"] += count
            prior["b_invalid"] += invalid
            prior["b_forced"] += measured["forced"]
        by_split[split][variant] = path

    reports = {}
    for split, runs in by_split.items():
        reports[split] = runs_report(sets[split], {
            "A_non_thinking_greedy": runs["A"],
            "C_non_thinking_sampled": runs["C"],
            "B_controlled_reasoning": runs["B"],
        })
    write_json(args.root / "report.json", {
        "experiment_id": EXPERIMENT, "stage": "full", "policy": POLICY,
        "g2_authorized": False, "comparisons": reports, "controlled_diagnostics": diagnostics,
        "case_totals": prior, "basis": "owner-approved controlled intervention",
        "worker_seconds": budget.elapsed(), "estimated_worker_usd": budget.usd(budget.elapsed()),
    })
    print(f"Complete scientific comparisons saved at {args.root / 'report.json'}.", flush=True)


def workflow(args: argparse.Namespace, budget: ExperimentBudget) -> int:
    state = git_state()
    if not state["commit"] or state["dirty"] is not False:
        raise ValueError("run the controlled experiment from a clean, committed checkout")
    train = authorized_probes(args.train_cases)
    if len(train) != SPLIT_CASES["train"]:
        raise ValueError(f"expected {SPLIT_CASES['train']} authorized training-probe cases")
    selection = select_pilot(train)
    selection_path = args.root / "pilot-cases.jsonl"
    content = "".join(json.dumps(case, sort_keys=True, ensure_ascii=False) + "\n" for case in selection)
    if selection_path.exists():
        if selection_path.read_text(encoding="utf-8") != content:
            raise ValueError(f"{selection_path} differs from the deterministic selection; preserved")
    else:
        atomic_write_text(selection_path, content)

    pilot_path = args.root / "pilot.json"
    pilot = run_slice(args, budget, pilot_path, selection_path, selection, "B", "pilot", {})
    summary = summarize(pilot)
    problems = pilot_problems(summary, pilot)
    conservative_seconds = (TOTAL_PER_VARIANT * (max(summary["mean_seconds"], summary["p90_seconds"]) * 1.15
                            + 2 * CONTROL_SECONDS_PER_CASE) + 6 * max(60.0, pilot["efficiency"]["model_load_seconds"]))
    likely_seconds = TOTAL_PER_VARIANT * summary["mean_seconds"]
    write_json(args.root / "pilot-report.json", {
        "experiment_id": EXPERIMENT, "stage": "pilot", "policy": POLICY, "scientific_result": False,
        "status": "blocked" if problems else "passed", "problems": problems,
        "selection_sha256": case_set_sha256(selection), "metrics_exploratory": summary,
        "cases_by_language": {language: sum(case["language"] == language for case in selection)
                              for language in PAIRED_LANGUAGES},
        "planning_estimate": {
            "bounded_variant_mean_seconds": likely_seconds, "bounded_variant_mean_usd": budget.usd(likely_seconds),
            "all_variants_conservative_seconds": conservative_seconds,
            "all_variants_conservative_usd": budget.usd(conservative_seconds),
            "fits_remaining_budget_from_start": conservative_seconds <= budget.available("full"),
        },
        "worker_seconds": budget.elapsed(pilot_only=True),
        "estimated_worker_usd": budget.usd(budget.elapsed(pilot_only=True)),
    })
    print(f"Pilot {'blocked' if problems else 'passed'}: {summary['cases']} cases, {summary['invalid_rate']:.1%} invalid,"
          f" {summary['forced_rate']:.1%} forced, {summary['tokens_per_second']:.2f} tok/s.", flush=True)
    if problems:
        print("\n".join(f"  {problem}" for problem in problems), file=sys.stderr)
        return 2
    if args.approve_full:
        full_evaluation(args, budget, train, pilot, pilot_path, summary)
    else:
        print(f"Exploratory report: {args.root / 'pilot-report.json'}."
              f" Full evaluation awaits explicit owner approval and budget.", flush=True)
    return 0


def positive(value: str) -> float:
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return out


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cases", type=Path, required=True)
    parser.add_argument("--validation-cases", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu-budget-usd", required=True, type=positive, help="estimated cumulative budget including pilot")
    parser.add_argument("--hourly", type=positive, default=1.861)
    parser.add_argument("--max-hours", type=positive, help="additional cumulative wall-time ceiling")
    parser.add_argument("--pilot-minutes", type=positive, default=PILOT_MINUTES, help="cumulative pilot wall-time ceiling")
    parser.add_argument("--approve-full", action="store_true", help="owner approval to attempt full controlled evaluation after gates")
    return parser


def _worker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    for name in ("cases", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--variant", choices=("A", "B", "C"), required=True)
    parser.add_argument("--split", choices=("pilot", "train", "validation"), required=True)
    for name in ("seconds", "hourly"):
        parser.add_argument(f"--{name}", type=positive, required=True)
    for name in ("elapsed-before", "projected-case-seconds"):
        parser.add_argument(f"--{name}", type=float, required=True)
    parser.add_argument("--prior", required=True)
    return parser


def _terminated(signum: int, frame: Any) -> None:
    raise InterruptedError("terminated by operator")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv and argv[0] == "_slice":
            return worker(_worker_parser().parse_args(argv[1:]))
        args = _parser().parse_args(argv)
        if args.root.resolve().name != EXPERIMENT:
            raise ValueError(f"output directory must be named {EXPERIMENT}")
        signal.signal(signal.SIGTERM, _terminated)
        with locked_budget(args.root, args.gpu_budget_usd, args.hourly, args.max_hours, args.pilot_minutes) as budget:
            return workflow(args, budget)
    except (BudgetExhausted, EvaluationIncomplete, KeyboardInterrupt, InterruptedError) as exc:
        print(f"{exc or 'operator interruption'}; no full scientific result was produced for this attempt.", file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except (CheckpointError, ImportError, OSError, RuntimeError, ValidationError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
