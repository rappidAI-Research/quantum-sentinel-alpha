"""CPU audit of the frozen G1 training views and inference prompt sets."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sentinel.eval import g1_contract as contract
from sentinel.eval.backends import package_versions, stop_token_ids
from sentinel.eval.decision_scores import decision_token_ids
from sentinel.eval.g1_backend import RegionBoundary
from sentinel.eval.parse import parse_model_output, parse_region_output
from sentinel.eval.patch import parse_patch
from sentinel.eval.prompt import PROMPT_VERSION, build_messages
from sentinel.train import reduced
from sentinel.train.data import DECISION_PREFIX, TrainingData, encode_target, encoding_sha256, region_weight_report
from sentinel.train.g1 import TOKENIZER_FILES, verify_tokenizer_directory

AUDIT_VERSION = "g1-reduced-cpu-compatibility-v1"
REQUIRED_PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "flash-linear-attention", "causal-conv1d")


def load_tokenizer(tokenizer_dir: Path | None) -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    config = reduced.config_for("g1", 1234)
    if tokenizer_dir is None:
        paths = [Path(hf_hub_download(config.model_id, name, revision=config.revision)) for name in TOKENIZER_FILES]
        tokenizer_dir = paths[0].parent
        if any(path.parent != tokenizer_dir for path in paths):
            raise ValueError("pinned tokenizer files were not resolved from one snapshot")
    verify_tokenizer_directory(tokenizer_dir, config)
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    model_config = AutoConfig.from_pretrained(str(tokenizer_dir), local_files_only=True)
    # AutoModelForCausalLM loads the text config. The outer multimodal config has a different EOS.
    text_config = model_config.get_text_config()
    eos = GenerationConfig.from_model_config(text_config).eos_token_id
    stops = stop_token_ids(tokenizer, eos)
    if tokenizer(config.data.end_of_turn, add_special_tokens=False)["input_ids"] != [stops[0]]:
        raise ValueError("configured end of turn is not the native single-token stop")
    context = text_config.max_position_embeddings
    return tokenizer, {"revision": config.revision, "context_tokens": context, "stop_ids": stops,
                       "e2_decision_token_ids": decision_token_ids(tokenizer)}


def decode(tokenizer: Any, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def audit_split(tokenizer: Any, samples: list[dict[str, Any]], records: list[dict[str, Any]],
                end_of_turn: str, sequence_limit: int, stops: list[int]) -> dict[str, Any]:
    by_id = {record["record_id"]: record for record in records}
    sizes: dict[str, dict[str, int]] = {}
    old_limits = Counter(region=0, answer=0, either=0)
    phases = {"region": 0, "answer": 0, "targets_measured": 0}
    decision_ids: dict[str, int] = {}
    issues: dict[str, list[str]] = {}
    encoded_targets = []
    for example in samples:
        task, rid = example["task"], example["record_id"]
        record = by_id[rid]
        try:
            encoded = encode_target(tokenizer, example, end_of_turn, verify_boundary=True)
        except ValueError as exc:
            issues.setdefault(str(exc), []).append(f"{task}:{rid}")
            continue
        encoded_targets.append(encoded)
        reply = encoded.input_ids[encoded.prompt_tokens:]
        stats = sizes.setdefault(task, {"measured": 0, "max_prompt_tokens": 0, "max_target_tokens": 0,
                                        "max_sequence_tokens": 0, "above_sequence_limit": 0})
        stats["measured"] += 1
        stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], encoded.prompt_tokens)
        stats["max_target_tokens"] = max(stats["max_target_tokens"], len(reply))
        stats["max_sequence_tokens"] = max(stats["max_sequence_tokens"], len(encoded.input_ids))
        if len(encoded.input_ids) > sequence_limit:
            stats["above_sequence_limit"] += 1
            issues.setdefault("complete training or validation sequence exceeds limit", []).append(f"{task}:{rid}")
        if encoded.region_first_lengths is not None:
            region, answer = encoded.region_first_lengths
            phases["region"], phases["answer"] = max(phases["region"], region), max(phases["answer"], answer)
            phases["targets_measured"] += 1
            old_limits["region"] += region > contract.REGION_TOKEN_LIMIT
            old_limits["answer"] += answer > contract.ANSWER_TOKEN_LIMIT
            old_limits["either"] += region > contract.REGION_TOKEN_LIMIT or answer > contract.ANSWER_TOKEN_LIMIT
        try:
            if not reply or reply[-1] != stops[0] or set(reply[:-1]).intersection(stops):
                raise ValueError("target has a missing native end of turn or a premature stop token")
            text = decode(tokenizer, reply[:-1])
            if text != example["messages"][-1]["content"]:
                raise ValueError("target does not round-trip through the pinned tokenizer")
            if task == "patch":
                parse_patch(text, record["input"]["file"])
                continue
            if encoded.decision_index is None:
                raise ValueError("detection target lacks its decision token")
            case = {"case_id": rid, **record["input"]}
            if encoded.region_first_lengths is not None:
                boundary = RegionBoundary(tokenizer, encoded.prompt_tokens, stops)
                region = encoded.region_first_lengths[0]
                for token in reply[:region]:
                    if boundary.observe(token):
                        break
                parsed = parse_region_output(text, case)
                if (boundary.ids is None or len(boundary.tokens) != region or boundary.ranges != parsed.region
                        or boundary.ids.get(encoded.decision) != reply[region]):
                    raise ValueError("G1 inference stopper, parser and supervised decision boundary disagree")
                if decision_ids and decision_ids != boundary.ids:
                    raise ValueError("G1 boundary changes the decision IDs across target stems")
                decision_ids = boundary.ids
            else:
                parsed = parse_model_output(text, case)
                decision_ids = decision_token_ids(tokenizer) if not decision_ids else decision_ids
                if encoded.input_ids[encoded.decision_index] != decision_ids.get(encoded.decision):
                    raise ValueError("E2 scoring and supervised decision token disagree")
            if parsed.error or parsed.prediction["decision"] != record["target"]["decision"]:
                raise ValueError("decoded detection target fails the evaluation parser")
        except ValueError as exc:
            issues.setdefault(str(exc), []).append(f"{task}:{rid}")
    return {"samples": len(samples), "tasks": sizes, "max_phase_tokens": phases, "above_old_phase_limits": dict(old_limits),
            "decision_token_ids": decision_ids, "decision_weight": region_weight_report(encoded_targets, 10.0),
            "encoding_sha256": encoding_sha256(encoded_targets),
            "issues": {reason: {"count": len(ids), "record_ids": ids} for reason, ids in sorted(issues.items())}}


def evaluation_prompts(tokenizer: Any, cases: list[dict[str, Any]], budget: contract.GenerationBudget | None) -> dict[str, int]:
    def prompt_len(case: dict[str, Any], version: str) -> int:
        prompt = tokenizer.apply_chat_template(build_messages(case, version), tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        if prompt.rstrip().endswith("<think>"):
            raise ValueError("evaluation chat template opened thinking")
        return len(tokenizer(prompt, add_special_tokens=False)["input_ids"])

    e2_prefix = len(tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])
    return {"cases": len(cases),
            "max_e2_scoring_tokens": max(prompt_len(case, PROMPT_VERSION) for case in cases) + e2_prefix,
            "max_g1_prompt_tokens": max(prompt_len(case, contract.PROMPT_VERSION) for case in cases),
            "reserved_g1_output_tokens": budget.total if budget else 0,
            "max_g1_generation_tokens": len(cases) * budget.total if budget else 0}


def budget_for(report: dict[str, Any]) -> contract.GenerationBudget:
    g1 = report["arms"]["g1"]
    return contract.measured_budget(max(split["max_phase_tokens"]["region"] for split in g1.values()),
                                    max(split["max_phase_tokens"]["answer"] for split in g1.values()),
                                    report["tokenizer"]["context_tokens"])


def verify_report(report: dict[str, Any], cohort: dict[str, Any], evaluation: dict[str, Any]) -> contract.GenerationBudget:
    config = reduced.config_for("g1", 1234)
    if report["version"] != AUDIT_VERSION or report["blockers"] != [] or report["tokenizer"]["revision"] != config.revision:
        raise ValueError("the reduced preflight lacks a passing pinned CPU compatibility audit")
    if report["host"]["foundation_revision"] != config.revision or any(not report["host"]["packages"].get(name) for name in REQUIRED_PACKAGES):
        raise ValueError("the CPU audit has no proof of the required cached foundation and packages")
    budget = budget_for(report)
    if report["generation_budget"] != asdict(budget) or set(report["evaluation"]) != set(evaluation):
        raise ValueError("the frozen G1 phase budget differs from its CPU measurements")
    for arm in ("e2", "g1"):
        decision_ids = (report["tokenizer"]["e2_decision_token_ids"] if arm == "e2"
                        else report["arms"][arm]["train"]["decision_token_ids"])
        for split, counts in cohort["sample_counts"].items():
            summary = report["arms"][arm][split]
            if (summary["samples"] != sum(counts.values()) or summary["issues"]
                    or set(decision_ids) != set(contract.DECISIONS) or summary["decision_token_ids"] != decision_ids
                    or len(summary["encoding_sha256"]) != 64
                    or set(summary["tasks"]) != set(counts)
                    or any(summary["tasks"][task]["measured"] != count
                           or summary["tasks"][task]["max_sequence_tokens"] > config.data.max_seq_len
                           for task, count in counts.items())
                    or (arm == "g1" and summary["max_phase_tokens"]["targets_measured"] != counts["detection"])):
                raise ValueError("CPU audit does not cover the frozen matched training views")
    for split, cohort_view in evaluation.items():
        stats = report["evaluation"][split]
        if (stats["cases"] != len(cohort_view.cases) or stats["reserved_g1_output_tokens"] != budget.total
                or stats["max_g1_generation_tokens"] != len(cohort_view.cases) * budget.total
                or max(stats["max_e2_scoring_tokens"], stats["max_g1_prompt_tokens"] + budget.total) > budget.context_tokens):
            raise ValueError("CPU audit does not cover the frozen evaluation context")
    return budget


def audit_host() -> tuple[dict[str, Any], list[str]]:
    """Verify installed package metadata and pinned cache bytes without loading a model or CUDA."""
    from sentinel.hf_revision import RevisionUnverified, verify_loaded_revision

    config = reduced.config_for("g1", 1234)
    packages = package_versions()
    result: dict[str, Any] = {"packages": packages, "foundation_revision": None, "cached_file_count": 0}
    blockers = [f"required GPU-run package metadata missing: {name}" for name in REQUIRED_PACKAGES if not packages.get(name)]
    try:
        verified = verify_loaded_revision(config.model_id, config.revision)
        result.update(foundation_revision=verified["revision"], cached_file_count=len(verified["files_sha256"]))
    except (OSError, ValueError, RevisionUnverified) as exc:
        blockers.append(f"pinned foundation cache: {exc}")
    return result, blockers


def audit(control: TrainingData, candidate: TrainingData, cohorts: dict[str, Any], tokenizer_dir: Path | None) -> dict[str, Any]:
    tokenizer, identity = load_tokenizer(tokenizer_dir)
    report: dict[str, Any] = {"version": AUDIT_VERSION, "tokenizer": identity, "arms": {}, "evaluation": {}, "blockers": []}
    for arm, view in (("e2", control), ("g1", candidate)):
        config = reduced.config_for(arm, 1234)
        report["arms"][arm] = {}
        for split in ("train", "validation"):
            summary = audit_split(tokenizer, getattr(view, split), getattr(view.verified_records, split),
                                  config.data.end_of_turn, config.data.max_seq_len, identity["stop_ids"])
            report["arms"][arm][split] = summary
            if summary["issues"]:
                report["blockers"].append(f"{arm}/{split}: token, boundary or target compatibility errors")
            if arm == "g1" and summary["max_phase_tokens"]["targets_measured"] != view.examples_by_task[split]["detection"]:
                report["blockers"].append(f"{arm}/{split}: incomplete phase measurements")
    try:
        budget = budget_for(report)
    except ValueError as exc:
        report["blockers"].append(str(exc))
        budget = None
    report["generation_budget"] = asdict(budget) if budget else None
    for name, cohort in cohorts.items():
        try:
            stats = evaluation_prompts(tokenizer, cohort.cases, budget)
            report["evaluation"][name] = stats
            if max(stats["max_e2_scoring_tokens"], stats["max_g1_prompt_tokens"] + stats["reserved_g1_output_tokens"]) > identity["context_tokens"]:
                report["blockers"].append(f"{name}: prompt and reserved output exceed the pinned text context")
        except ValueError as exc:
            report["blockers"].append(f"{name}: {exc}")
    report["host"], host_blockers = audit_host()
    report["blockers"].extend(host_blockers)
    return report
