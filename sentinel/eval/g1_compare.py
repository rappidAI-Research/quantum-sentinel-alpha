"""Frozen G1 step-200 comparison against seed-matched historical decision scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from jsonschema.exceptions import ValidationError

from sentinel.eval import g1_contract as contract
from sentinel.eval.backends import GenerationSettings, describe_adapter
from sentinel.eval.checkpoint import atomic_write_text, canonical_sha256
from sentinel.eval.decision_scores import calibration_cases, finding_score
from sentinel.eval.dso1_audit import pair_scores
from sentinel.eval.io import PROJECT_ROOT, case_set_sha256, case_set_summary, validate_cases
from sentinel.eval.metrics import SCORER_VERSION, score
from sentinel.eval.parse import parse_region_output
from sentinel.eval.preflight import refuse_protected
from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
from sentinel.eval.runner import load_artifact
from sentinel.garden import g1_regions, supervision
from sentinel.train import reduced
from sentinel.train.config import load_train_config
from sentinel.train.data import TrainingData, VerifiedRecords, load_training_data

GARDEN = PROJECT_ROOT / "configs/garden/seed_v6.yaml"
WORK = PROJECT_ROOT / "artifacts/garden/seed_v6"
OUTPUT = PROJECT_ROOT / "runs/eval/dso1/g1"
STEP = 200
EXPLORATORY_STEP = 340
REDUCED_STEPS = (STEP, EXPLORATORY_STEP)
SEEDS = (1234, 2)
SPLIT_COUNTS = {"development": (239, 92), "validation": (146, 58)}
PROTOCOL = "dso1-g1-step200-v1"
REDUCED_PROTOCOL = "dso1-g1-reduced-step200-v2"
EXPLORATORY_PROTOCOL = "dso1-g1-reduced-step340-exploratory-v1"
MIN_ORDERING_GAIN_POINTS = 8
MAX_SPLIT_AUC_LOSS = 0.01
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 1234


@dataclass(frozen=True)
class Cohort:
    name: str
    path: Path
    source_sha256: str
    cases: list[dict[str, Any]]


def config_for(seed: int, *, legacy: bool = False, matched: bool = False):
    if seed not in SEEDS:
        raise ValueError(f"G1 seed must be one of {SEEDS}")
    if matched:
        return reduced.config_for("e2" if legacy else "g1", seed)
    suffix = "v7_dso1_g1_seed" + str(seed)
    if legacy:
        suffix = "v6_to1_decision_w10" if seed == 1234 else "v6_dso1_seed2"
    return load_train_config(PROJECT_ROOT / f"configs/train/qlora_ornith15_9b_{suffix}.yaml")


def load_data(reviews: Path | None, *, legacy: bool = False, cohort_manifest: Path | None = None) -> TrainingData:
    if cohort_manifest is not None:
        if reviews is not None:
            raise ValueError("the matched cohort cannot consume a review ledger")
        control, candidate = reduced.load_matched_views(cohort_manifest)
        return control if legacy else candidate
    data = load_training_data(GARDEN, tasks=("detection", "patch"), retain_records=True,
                              supervision_layer=None if legacy else contract.SUPERVISION_LAYER, region_reviews=reviews)
    identity = data.sha256 if legacy else data.supervision_layer["base_data_sha256"]
    if identity != g1_regions.BASE_DATA_SHA256:
        raise ValueError("the approved Garden v6 dataset differs from the E2 cohort")
    return data


def complete_pairs(cases: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    index: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for case in cases:
        if case.get("pair_id"):
            index[case["pair_id"]][case["expected_decision"]] = case
    return [(pair["finding"], pair["no_finding"]) for _, pair in sorted(index.items())
            if set(pair) == {"finding", "no_finding"}]


def read_cohort(bundle: VerifiedRecords, name: str) -> Cohort:
    if name == "validation":
        path = WORK / "validation.jsonl"
        cases = calibration_cases(bundle.validation)
        source_sha = bundle.validation_export_sha256
    elif name == "development":
        path = WORK / "development/dev.eval_cases.jsonl"
        refuse_protected(path, [])
        raw = path.read_bytes()
        cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
        refuse_protected(path, cases)
        source_sha = hashlib.sha256(raw).hexdigest()
        approved = {rid for rid, row in bundle.manifest.items()
                    if row.get("evaluation_role") == "development" and row["quality"]["status"] == "accepted"}
        if {c["case_id"] for c in cases} != approved or any(c["source_kind"] != "development" for c in cases):
            raise ValueError("the development export differs from the committed, accepted evaluation cohort")
        for case in cases:
            row = bundle.manifest[case["case_id"]]
            visible = {key: case[key] for key in ("language", "file", "context", "code")}
            truth, label = case["ground_truth"], row["label"]
            upstream, provenance = case["provenance"]["upstream"], row["provenance"]
            if (supervision.canonical_sha256(visible) != row["supervision"]["input_sha256"]
                    or case["expected_decision"] != label["decision"] or case.get("pair_id") != row.get("pair_id")
                    or any(truth.get(key) != label.get(key) for key in ("cwe", "start_line", "end_line"))
                    or truth.get("alternate_cwes", []) != label.get("alternate_cwes", [])
                    or upstream["repository"] != provenance["repository"] or upstream["revision"] != provenance["excerpt_revision"]
                    or upstream["source_id"] != provenance["code_source_id"] or upstream["file"] != provenance["file_path"]
                    or case["provenance"]["content_sha256"] != provenance["content_sha256"]):
                raise ValueError(f"unverified development case {case['case_id']}")
    else:
        raise ValueError(f"unknown G1 cohort {name!r}")
    try:
        validate_cases(cases)
    except ValidationError as exc:
        # A jsonschema traceback can contain the entire private case. The audit needs only the failed rule.
        raise ValueError(f"{name} case schema validation failed at {exc.json_path} ({exc.validator})") from None
    if (len(cases), len(complete_pairs(cases))) != SPLIT_COUNTS[name]:
        raise ValueError(f"{name} must contain {SPLIT_COUNTS[name][0]} cases and {SPLIT_COUNTS[name][1]} complete pairs")
    return Cohort(name, path, source_sha, cases)


def reference_file(seed: int, split: str, run_name: str) -> Path:
    directory = (PROJECT_ROOT / "runs/eval/to1/decision_w10" if seed == 1234
                 else PROJECT_ROOT / "runs/eval/dso1/seed2")
    subdirectory = "dev-bf16" if split == "development" else "cal-bf16"
    return directory / subdirectory / f"{run_name}__step-{STEP:06d}.json"


def _legacy_rows(document: dict[str, Any], cohort: Cohort) -> list[dict[str, Any]]:
    provenance = document["cases"]
    kind = "development" if cohort.name == "development" else "calibration"
    if (provenance["kind"], provenance["sha256"], provenance["count"]) != (kind, cohort.source_sha256, len(cohort.cases)):
        raise ValueError(f"scores do not bind to the exact {cohort.name} case export")
    indexed = {row["case_id"]: row for row in document["rows"]}
    if len(indexed) != len(document["rows"]) or set(indexed) != {case["case_id"] for case in cohort.cases}:
        raise ValueError("score rows are incomplete or duplicated")
    for case in cohort.cases:
        row = indexed[case["case_id"]]
        if (row["expected"], row["language"], row["pair_id"], row["cwe"]) != (
            case["expected_decision"], case["language"], case.get("pair_id"), case["ground_truth"]["cwe"]
        ):
            raise ValueError("score labels or pair identities differ")
        if (set(row["logprob"]) != set(contract.DECISIONS)
                or not all(type(v) in (float, int) and math.isfinite(v) for v in row["logprob"].values())):
            raise ValueError("score row has missing or non-finite decision logits")
    return [indexed[case["case_id"]] for case in cohort.cases]


def evaluation_protocol(matched: bool, step: int) -> str:
    if step == STEP:
        return REDUCED_PROTOCOL if matched else PROTOCOL
    if matched and step == EXPLORATORY_STEP:
        return EXPLORATORY_PROTOCOL
    raise ValueError(f"checkpoint step {step} is not available for this G1 protocol")


def evaluation_output(matched: bool, step: int) -> Path:
    protocol = evaluation_protocol(matched, step)
    if protocol == EXPLORATORY_PROTOCOL:
        return reduced.ROOT / f"exploratory-step-{step:06d}"
    return reduced.ROOT if matched else OUTPUT


def _pinned_checkpoint(seed: int, data: TrainingData, *, legacy: bool = False,
                       step: int = STEP) -> tuple[Path, dict[str, Any]]:
    from sentinel.train.trainer import check_resume_provenance, checkpoint_provenance, verify_checkpoint_files

    evaluation_protocol(bool(data.cohort), step)
    config = config_for(seed, legacy=legacy, matched=bool(data.cohort))
    directory = config.output_dir / f"checkpoints/step-{step:06d}"
    run = json.loads((config.output_dir / "run.json").read_text(encoding="utf-8"))
    state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    if (run["status"] != "completed" or run["seed"] != seed or run["config"]["sha256"] != config.sha256
            or run["data"]["sha256"] != data.sha256 or state["step"] != step):
        raise ValueError(f"step-{step} checkpoint is not from the completed frozen seed-{seed} run")
    if data.cohort:
        if not data.readiness_sha256 or not data.region_budget:
            raise ValueError("matched checkpoint requires the frozen CPU readiness receipt")
        if (run["data"].get("cohort") != data.cohort or run["schedule"] != reduced.SCHEDULE
                or run["state"]["step"] != reduced.SCHEDULE["total_steps"]
                or run["data"].get("readiness_sha256") != data.readiness_sha256):
            raise ValueError("run cohort, readiness or completed optimizer schedule differs from the matched experiment")
        verify_checkpoint_files(directory)
    elif not (directory / "checksums.json").is_file():
        raise ValueError(f"expected a checksummed adapter in {directory}")
    check_resume_provenance(directory, checkpoint_provenance(config, data))
    path = directory / "adapter"
    identity = describe_adapter(path, config.model_id, config.revision)
    if data.cohort:
        attached = identity.get("training_run") or {}
        if (attached.get("cohort"), attached.get("data_sha256"), attached.get("prompt_version"), attached.get("readiness_sha256")) != (
            data.cohort, data.sha256, PROMPT_VERSION if legacy else contract.PROMPT_VERSION, data.readiness_sha256,
        ):
            raise ValueError("adapter metadata differs from the frozen reduced arm")
    return path, identity


def summaries(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    index = {row["case_id"]: row for row in rows}
    pairs = complete_pairs(cases)
    valid = [row for row in rows if row["logprob"] is not None]
    differences = [
        None if any(index[case["case_id"]]["logprob"] is None for case in pair)
        else finding_score(index[pair[0]["case_id"]]) - finding_score(index[pair[1]["case_id"]])
        for pair in pairs
    ]
    wins = sum(margin is not None and margin > 0 for margin in differences)
    ties = sum(margin == 0 for margin in differences if margin is not None)
    all_scored = len(valid) == len(cases)
    pair_summary = pair_scores(rows, {}) if all_scored else {}
    return {
        "cases": len(cases), "scored": len(valid), "coverage": len(valid) / len(cases),
        "missing_reasons": dict(Counter(row.get("missing") or "unspecified" for row in rows if row["logprob"] is None)),
        "pairs": len(pairs), "strict_wins": wins, "ties": ties, "unscored_pairs": differences.count(None),
        "strict_ordering": wins / len(pairs) if pairs and None not in differences else None,
        "matched_pair_auc": pair_summary.get("auc_within_pairs_only"),
        "cross_pair_auc": pair_summary.get("auc_cross_pairs"),
    }


def _read_reference(seed: int, cohort: Cohort, checkpoint: Path, identity: dict[str, Any], path: Path,
                    matched_provenance: dict[str, Any] | None = None, *,
                    tokenizer_proof: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config_for(seed, legacy=True, matched=matched_provenance is not None)
    raw = path.read_bytes()
    doc = json.loads(raw)
    model, backend = doc["model"], doc.get("backend") or {}
    adapter = model["adapter"] or {}
    if (doc["scores_version"] != "1" or (model["id"], model["revision"], model["quantization"], model["dtype"]) !=
            (cfg.model_id, cfg.revision, "none", "bfloat16")
            or Path(adapter["path"]).parts[-4:] != checkpoint.parts[-4:]
            or adapter["base_revision"] != cfg.revision or not (adapter.get("verification") or {}).get("ok")
            or adapter["adapter_model_sha256"] != identity["weights_sha256"]
            or backend.get("resolved_revision", cfg.revision) != cfg.revision):
        step = matched_provenance["checkpoint_step"] if matched_provenance is not None else STEP
        raise ValueError(f"{path} is not the verified BF16 E2 seed-{seed} step-{step} artifact")
    if matched_provenance is not None:
        if (doc.get("matched") != matched_provenance or backend.get("resolved_revision") != cfg.revision
                or backend.get("loaded_dtype") != "bfloat16"):
            raise ValueError(f"{path} differs from the frozen matched E2 score provenance")
        if tokenizer_proof is None or doc.get("decision_token_ids") != tokenizer_proof["e2_decision_token_ids"]:
            raise ValueError(f"{path} does not contain the frozen E2 decision token IDs")
        verify_artifact_stops(path, backend, tokenizer_proof)
    rows = _legacy_rows(doc, cohort)
    metrics = summaries(rows, cohort.cases)
    if matched_provenance is None and seed == 1234:
        expected = {"development": (72, 0.8424, 0.7305), "validation": (45, 0.8362, 0.7184)}[cohort.name]
        observed = (metrics["strict_wins"], metrics["matched_pair_auc"], metrics["cross_pair_auc"])
        if observed != expected:
            raise ValueError(f"{cohort.name} E2 step-200 scores differ from the frozen reference measurements")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "metrics": metrics, "rows": rows,
            "runtime": backend, "adapter_sha256": identity["weights_sha256"]}


def _reference_entry(seed: int, cohort: Cohort, checkpoint: Path, identity: dict[str, Any]) -> dict[str, Any]:
    cfg = config_for(seed, legacy=True)
    return _read_reference(seed, cohort, checkpoint, identity, reference_file(seed, cohort.name, cfg.run_name))


def reduced_reference_path(seed: int, split: str, step: int = STEP) -> Path:
    return evaluation_output(True, step) / f"e2-seed{seed}-{split}-scores.json"


def reduced_reference_provenance(seed: int, cohort: Cohort, data: TrainingData, receipt: dict[str, Any],
                                 step: int = STEP) -> dict[str, Any]:
    return {
        "protocol": evaluation_protocol(True, step), "checkpoint_step": step, "seed": seed, "split": cohort.name,
        "cohort_manifest_sha256": data.cohort["exclusion_manifest_sha256"],
        "readiness_sha256": canonical_sha256(receipt), "data_sha256": data.sha256,
        "cases_sha256": case_set_sha256(cohort.cases), "scoring": "e2-teacher-forced-bf16-v1",
    }


def reduced_reference(seed: int, cohort: Cohort, control: TrainingData, receipt: dict[str, Any],
                      step: int = STEP) -> dict[str, Any]:
    if not control.cohort or control.supervision_layer:
        raise ValueError("matched scoring requires the reduced decision-first E2 control")
    adapter, identity = _pinned_checkpoint(seed, control, legacy=True, step=step)
    return _read_reference(seed, cohort, adapter, identity, reduced_reference_path(seed, cohort.name, step),
                           reduced_reference_provenance(seed, cohort, control, receipt, step),
                           tokenizer_proof=receipt["token_audit"]["tokenizer"])


_REFERENCE_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError)


def reference_documents(bundle: VerifiedRecords, data: TrainingData | None = None, *,
                        diagnostic: bool = False) -> tuple[dict[str, Cohort], dict[int, Any]]:
    cohorts, errors = {}, {}
    for split in SPLIT_COUNTS:
        try:
            cohorts[split] = read_cohort(bundle, split)
        except _REFERENCE_ERRORS as exc:
            if not diagnostic:
                raise
            errors[split] = {"error": str(exc)}
    # The receipt binds v1 score artifacts to the train-manifest config and actual adapter weights.
    if data is None or data.supervision_layer:
        data = TrainingData([], [], g1_regions.BASE_DATA_SHA256,
                            tuple(sorted(row["record_id"] for row in bundle.train + bundle.validation)), 0)
    references = {}
    for seed in SEEDS:
        items = dict(errors)
        try:
            checkpoint, identity = _pinned_checkpoint(seed, data, legacy=True)
        except _REFERENCE_ERRORS as exc:
            if not diagnostic:
                raise
            items.update({split: {"error": str(exc)} for split in cohorts})
        else:
            for split, cohort in cohorts.items():
                try:
                    items[split] = _reference_entry(seed, cohort, checkpoint, identity)
                except _REFERENCE_ERRORS as exc:
                    if not diagnostic:
                        raise
                    items[split] = {"error": str(exc)}
        references[seed] = items
    return cohorts, references


def _reference_summary(documents: dict[int, Any]) -> dict[str, Any]:
    return {str(seed): {split: row if "error" in row else {key: row[key] for key in ("sha256", "metrics", "adapter_sha256")}
                        for split, row in parts.items()} for seed, parts in documents.items()}


def reference_summary(bundle: VerifiedRecords) -> dict[str, Any]:
    return _reference_summary(reference_documents(bundle, diagnostic=True)[1])


def receipt_for(data: TrainingData, cohorts: dict[str, Cohort], references: dict[int, Any]) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL, "checkpoint_step": STEP, "data_sha256": data.sha256,
        "supervision": data.supervision_layer,
        "cohorts": {name: {"source_sha256": cohort.source_sha256, "cases_sha256": case_set_sha256(cohort.cases)}
                    for name, cohort in cohorts.items()},
        "references": _reference_summary(references),
    }


def reduced_receipt_for(data: TrainingData, cohorts: dict[str, Cohort], arm_data_sha256: dict[str, str],
                        token_audit: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol": REDUCED_PROTOCOL, "checkpoint_step": STEP, "training_cohort": data.cohort,
        "optimizer_schedule": reduced.SCHEDULE,
        "arm_data_sha256": arm_data_sha256,
        "token_audit": token_audit,
        "adoption_policy": {
            "minimum_ordering_gain_points": MIN_ORDERING_GAIN_POINTS, "maximum_split_auc_loss": MAX_SPLIT_AUC_LOSS,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
            "minimum_paired_ci_lower_bound_exclusive": 0.0, "required_seeds": list(SEEDS),
            "requires_full_scores": True, "ties_count_as_strict_wins": False,
        },
        "config_sha256": {f"{arm}-seed{seed}": reduced.config_for(arm, seed).sha256
                          for arm in ("e2", "g1") for seed in SEEDS},
        "cohorts": {name: {"source_sha256": cohort.source_sha256, "cases_sha256": case_set_sha256(cohort.cases)}
                    for name, cohort in cohorts.items()},
    }


def check_receipt(path: Path, data: TrainingData) -> dict[str, Any]:
    bundle = data.verified_records
    if bundle is None:
        raise ValueError("G1 needs the original, verified training and validation records")
    refuse_protected(path, [])
    actual = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=contract.unique_fields)
    if data.cohort:
        from sentinel.eval.g1_compatibility import verify_report

        hashes = actual.get("arm_data_sha256")
        arm = "g1" if data.supervision_layer else "e2"
        if (not isinstance(hashes, dict) or set(hashes) != {"e2", "g1"} or hashes[arm] != data.sha256
                or not all(isinstance(digest, str) and len(digest) == 64 for digest in hashes.values())):
            raise ValueError(f"{arm.upper()} training view differs from the frozen readiness receipt")
        if "token_audit" not in actual:
            raise ValueError("run the reduced CPU preflight to freeze the measured token budget")
        cohorts = {name: read_cohort(bundle, name) for name in SPLIT_COUNTS}
        verify_report(actual["token_audit"], data.cohort, cohorts)
        expected = reduced_receipt_for(data, cohorts, hashes, actual["token_audit"])
    else:
        cohorts, references = reference_documents(bundle, data)
        expected = receipt_for(data, cohorts, references)
    if actual != expected:
        raise ValueError("G1 receipt differs from the verified cohort, splits or comparison policy")
    return actual


def bind_readiness(data: TrainingData, receipt: dict[str, Any]) -> TrainingData:
    if not data.cohort:
        return data
    budget = contract.GenerationBudget(**receipt["token_audit"]["generation_budget"])
    arm = "g1" if data.supervision_layer else "e2"
    digests = {split: summary["encoding_sha256"] for split, summary in receipt["token_audit"]["arms"][arm].items()}
    return replace(data, region_budget=budget, readiness_sha256=canonical_sha256(receipt), encoding_digests=digests)


def generation_for(receipt: dict[str, Any], bias: float = 0.0) -> GenerationSettings:
    budget = contract.GenerationBudget(**receipt["token_audit"]["generation_budget"]) if receipt.get("protocol") == REDUCED_PROTOCOL else None
    return GenerationSettings(max_new_tokens=budget.total if budget else contract.REGION_TOKEN_LIMIT + contract.ANSWER_TOKEN_LIMIT,
                              region_first_budget=budget, finding_logit_bias=bias)


def verify_artifact_stops(path: Path, runtime: dict[str, Any], tokenizer_proof: dict[str, Any]) -> None:
    actual = (runtime.get("effective_generation_config") or {}).get("eos_token_id")
    expected = tokenizer_proof["stop_ids"]
    if actual != expected:
        raise ValueError(f"{path} effective stop token IDs differ from the frozen CPU audit: expected {expected}, got {actual}")


def generated_provenance(seed: int, cohort: Cohort, data: TrainingData, receipt: dict[str, Any], mode: str,
                         step: int = STEP) -> dict[str, Any]:
    protocol = evaluation_protocol(bool(data.cohort), step)
    return {"protocol": protocol, "seed": seed, "split": cohort.name, "mode": mode,
            "readiness_sha256": canonical_sha256(receipt), "data_sha256": data.sha256,
            **({"checkpoint_step": step} if protocol == EXPLORATORY_PROTOCOL else {})}


def model_run(path: Path, cohort: Cohort, seed: int, data: TrainingData,
              receipt: dict[str, Any], mode: str = "greedy", *, step: int = STEP) -> dict[str, Any]:
    try:
        artifact = load_artifact(path)
    except ValidationError as exc:
        raise ValueError(f"{path}: run schema validation failed at {exc.json_path} ({exc.validator})") from None
    matched = bool(data.cohort)
    config = config_for(seed, matched=True) if matched else config_for(seed)
    adapter, identity = _pinned_checkpoint(seed, data, step=step)
    execution = artifact.get("execution") or {}
    fingerprint = execution.get("fingerprint") or {}
    expected = generated_provenance(seed, cohort, data, receipt, mode, step)
    expected_contract = {"prompt_version": contract.PROMPT_VERSION, "prompt_sha256": prompt_sha256(contract.PROMPT_VERSION),
                         "parser_version": contract.PARSER_VERSION, "scorer_version": SCORER_VERSION}
    runtime, model = artifact["runtime"], artifact["model"]
    actual_adapter = model.get("adapter") or {}
    case_sha = case_set_sha256(cohort.cases)
    if (fingerprint.get("g1") != expected or execution.get("fingerprint_sha256") != canonical_sha256(fingerprint)
            or not artifact["reportable"] or artifact["cases"]["sha256"] != case_sha
            or any(artifact["cases"][key] != value for key, value in case_set_summary(cohort.cases).items())
            or fingerprint.get("cases") != {"sha256": case_sha, "count": len(cohort.cases)}
            or artifact["contract"] != expected_contract or fingerprint.get("contract") != expected_contract
            or artifact["generation"] != fingerprint.get("generation") or artifact.get("calibration") != fingerprint.get("calibration")
            or (model["id"], model["revision"], model["backend"]) != (config.model_id, config.revision, "hf")
            or (runtime["dtype"], runtime.get("loaded_dtype"), runtime["quantization"]) != ("bfloat16", "bfloat16", "none")
            or runtime.get("resolved_revision") != config.revision or not (runtime.get("adapter_verification") or {}).get("ok")
            or actual_adapter.get("config_sha256") != identity["config_sha256"]
            or actual_adapter.get("weights_sha256") != identity["weights_sha256"]
            or Path(actual_adapter.get("path", "")).parts[-4:] != adapter.parts[-4:]):
        raise ValueError(f"{path} is not a compatible, verified seed-{seed} G1 artifact")
    if matched:
        verify_artifact_stops(path, runtime, receipt["token_audit"]["tokenizer"])
    bias = artifact["generation"].get("finding_logit_bias", 0.0)
    expected_generation = generation_for(receipt, bias if mode == "calibrated" else 0.0).as_dict()
    if artifact["generation"] != expected_generation or bool(artifact.get("calibration")) != (mode == "calibrated"):
        raise ValueError("G1 generation or calibration provenance differs from the frozen protocol")
    predictions = artifact["predictions"]
    if [(row["case_id"], row["expected_decision"]) for row in predictions] != [
        (case["case_id"], case["expected_decision"]) for case in cohort.cases
    ] or artifact["metrics"] != score(cohort.cases, [row["prediction"] for row in predictions]).as_dict():
        raise ValueError("G1 case order or generated metrics do not match the expected cohort")
    for row, case in zip(predictions, cohort.cases, strict=True):
        trace = row.get("region_first")
        if (not trace or row["generated_tokens"] != trace["region_tokens"] + trace["answer_tokens"]
                or (trace["logprob"] is None) != bool(trace["missing_score_reason"])
                or (trace["logprob"] is not None and not all(math.isfinite(v) for v in trace["logprob"].values()))):
            raise ValueError("G1 result has incomplete or inconsistent decision-boundary provenance")
        if matched:
            parsed = parse_region_output(row["output"], case, generation_error=trace["failure"])
            if (parsed.prediction != row["prediction"] or parsed.evidence != row["evidence"]
                    or (contract.region_objects(parsed.region) if parsed.region else None) != trace["parsed_region"]):
                raise ValueError("stored G1 response does not reproduce its parsed prediction")
            if trace["logprob"] is not None:
                ranges = contract.checked_regions(trace["ranges"], len(case["code"].splitlines()))
                if parsed.region is not None and parsed.region != ranges:
                    raise ValueError("scored G1 region differs from the parsed response")
    return artifact


def generated_rows(artifact: dict[str, Any], cases: list[dict[str, Any]], *,
                   round_for_ranking: bool = True) -> list[dict[str, Any]]:
    rows = []
    for case, row in zip(cases, artifact["predictions"], strict=True):
        trace = row["region_first"]
        logprob = trace["logprob"]
        # Match the historical score export precision for ranking. Keep raw logits for validation bias.
        if round_for_ranking and logprob is not None:
            logprob = {decision: round(value, 6) for decision, value in logprob.items()}
        rows.append({"case_id": case["case_id"], "expected": case["expected_decision"], "pair_id": case.get("pair_id"),
                     "decision": row["prediction"]["decision"], "logprob": logprob, "missing": trace["missing_score_reason"]})
    return rows


def interval(groups: list[list[list[int]]], *, replicates: int = BOOTSTRAP_REPLICATES) -> list[float]:
    """Resample paired differences within split; groups are singleton pairs or repository clusters."""
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(replicates):
        sample = [delta for group in groups for _ in group for delta in rng.choice(group)]
        draws.append(sum(sample) / len(sample))
    draws.sort()
    return [draws[int(replicates * 0.025)], draws[math.ceil(replicates * 0.975) - 1]]


def adoption(reference: dict[str, list[dict[str, Any]]], candidate: dict[str, list[dict[str, Any]]],
             cohorts: dict[str, Cohort], regions: dict[str, dict[str, int]]) -> dict[str, Any]:
    split_metrics, differences, clusters, parity = {}, [], [], []
    for name, cohort in cohorts.items():
        ref, new = reference[name], candidate[name]
        baseline, g1 = summaries(ref, cohort.cases), summaries(new, cohort.cases)
        split_metrics[name] = {"reference": baseline, "g1": g1}
        if g1["coverage"] < 1:
            continue
        indexes = [{row["case_id"]: finding_score(row) for row in rows} for rows in (ref, new)]
        delta_rows, by_repo = [], defaultdict(list)
        for finding, fixed in complete_pairs(cohort.cases):
            f, n = finding["case_id"], fixed["case_id"]
            old, changed = (int(scores[f] > scores[n]) for scores in indexes)
            delta = changed - old
            delta_rows.append([delta])
            repository = finding["provenance"]["upstream"]["repository"].lower()
            by_repo[repository].append(delta)
            if (regions[name].get(f) and regions[name].get(f) == regions[name].get(n)):
                parity.append(delta)
        differences.append(delta_rows)
        clusters.append(list(by_repo.values()))

    if len(differences) != len(cohorts):
        return {"passed": False, "status": "inconclusive_missing_scores", "splits": split_metrics}

    deltas = [delta for rows in differences for (delta,) in rows]
    delta = sum(deltas) / len(deltas)
    ci = interval(differences)
    auc = {name: round(values["g1"]["cross_pair_auc"] - values["reference"]["cross_pair_auc"], 4)
           for name, values in split_metrics.items()}
    passed = (100 * sum(deltas) >= MIN_ORDERING_GAIN_POINTS * len(deltas) and ci[0] > 0
              and all(d >= -MAX_SPLIT_AUC_LOSS for d in auc.values()))
    return {
        "passed": passed, "status": "passed" if passed else "threshold_not_met", "splits": split_metrics,
        "combined_pairs": len(deltas), "strict_ordering_improvement": delta, "paired_95_ci": ci,
        "repository_cluster_95_ci": interval(clusters), "cross_pair_auc_change": auc,
        "equal_predicted_region_count_sensitivity": {"pairs": len(parity), "ordering_improvement": sum(parity) / len(parity) if parity else None},
    }


def _verified_targets(cohort: Cohort, bundle: VerifiedRecords, reviews: Path | None, base_sha: str) -> dict[str, contract.Region]:
    if cohort.name == "validation":
        reviewed = g1_regions.load_reviews(reviews, base_sha, bundle.manifest_sha256)
        targets, _, _ = g1_regions.derive_regions(bundle.validation, bundle.manifest, reviewed)
        return {rid: candidate.ranges for rid, candidate in targets.items()}
    targets = {}
    for case in cohort.cases:
        rid = case["case_id"]
        row = bundle.manifest[rid]
        if case["expected_decision"] in ("finding", "abstain"):
            example = {"record_id": rid, "split": "validation", "localization": row["localization"],
                       "input": {"code": case["code"]}, "target": {"decision": case["expected_decision"], **case["ground_truth"]}}
            try:
                targets[rid] = g1_regions.region_candidate(example, row).ranges
            except g1_regions.RegionTargetError:
                continue
    for positive, negative in complete_pairs(cohort.cases):
        row = bundle.manifest[positive["case_id"]]
        if row["supervision"]["patch_eligibility"] == "eligible":
            try:
                candidate = g1_regions.fixed_region(positive["code"], negative["code"], negative["language"])
                targets[negative["case_id"]] = candidate.ranges
            except g1_regions.RegionTargetError:
                continue
    return targets


def overlap_report(artifact: dict[str, Any], cohort: Cohort, targets: dict[str, contract.Region]) -> dict[str, Any]:
    accumulated: dict[str, list[float]] = defaultdict(list)
    valid = Counter()
    for case, row in zip(cohort.cases, artifact["predictions"], strict=True):
        truth = targets.get(case["case_id"])
        if not truth:
            continue
        candidate = row["region_first"]["ranges"]
        try:
            actual = contract.checked_regions(candidate, len(case["code"].splitlines())) if candidate else ()
        except ValueError:
            actual = ()
        label = case["expected_decision"]
        want = {line for start, end in truth for line in range(start, end + 1)}
        found = {line for start, end in actual for line in range(start, end + 1)}
        valid[label] += bool(found)
        accumulated[label].append(len(want & found) / len(want | found))
    return {"target_coverage": len(targets) / len(cohort.cases), "by_label": {
        label: {"verified_targets": len(values), "valid_region_predictions": valid[label], "mean_line_iou": sum(values) / len(values)}
        for label, values in sorted(accumulated.items())
    }}


def report(data: TrainingData, cohorts: dict[str, Cohort], references: dict[int, Any], receipt: dict[str, Any],
           reviews: Path | None) -> dict[str, Any]:
    seeds = {}
    output = reduced.ROOT if data.cohort else OUTPUT
    bundle = data.verified_records
    for seed in SEEDS:
        generated, scored, sizes = {}, {}, {}
        for split, cohort in cohorts.items():
            run = model_run(output / f"seed{seed}-{split}.json", cohort, seed, data, receipt)
            scored[split] = generated_rows(run, cohort.cases)
            sizes[split] = {row["case_id"]: len(row["region_first"]["ranges"] or []) for row in run["predictions"]}
            targets = _verified_targets(cohort, bundle, reviews, data.supervision_layer["base_data_sha256"])
            generated[split] = {"metrics": run["metrics"], "region_overlap": overlap_report(run, cohort, targets),
                                "actual_runtime": run["runtime"]}
        calibrated_path = output / f"seed{seed}-calibrated.json"
        if calibrated_path.exists():
            from sentinel.eval.g1_evaluate import calibration_provenance, choose_calibration

            val = model_run(output / f"seed{seed}-validation.json", cohorts["validation"], seed, data, receipt)
            chosen = choose_calibration(val, cohorts["validation"])
            path = output / f"seed{seed}-calibration.json"
            raw = path.read_bytes()
            if json.loads(raw) != chosen:
                raise ValueError("the calibrated output is not bound to the recorded validation scores")
            dev = cohorts["development"]
            calibrated = model_run(calibrated_path, dev, seed, data, receipt, "calibrated")
            if calibrated["calibration"] != calibration_provenance(path, raw, chosen):
                raise ValueError("the calibrated output used different validation provenance")
            generated["development_calibrated"] = {"metrics": calibrated["metrics"],
                                                 "validation_operating_point": chosen["validation_operating_point"]}
        decision = adoption({split: doc["rows"] for split, doc in references[seed].items()}, scored, cohorts, sizes)
        seeds[str(seed)] = {
            **decision, "generated": generated,
            "reference_runtime": {split: doc["runtime"] for split, doc in references[seed].items()},
        }
    return {"protocol": REDUCED_PROTOCOL if data.cohort else PROTOCOL,
            **({"matched_reference": "reduced-e2", "exclusion_manifest_sha256": data.cohort["exclusion_manifest_sha256"],
                "reference_artifacts": _reference_summary(references)} if data.cohort else {}),
            "both_seeds_meet_preregistered_thresholds": all(seed["passed"] for seed in seeds.values()),
            "seeds": seeds, "checkpoint_step": STEP, "minimum_combined_gain": MIN_ORDERING_GAIN_POINTS / 100,
            "maximum_split_auc_loss": MAX_SPLIT_AUC_LOSS,
            "reference_receipt_sha256": canonical_sha256(receipt)}


def exploratory_report(seed: int, data: TrainingData, cohorts: dict[str, Cohort], references: dict[str, Any],
                       receipt: dict[str, Any]) -> dict[str, Any]:
    step = EXPLORATORY_STEP
    output = evaluation_output(bool(data.cohort), step)
    splits = {}
    for name, cohort in cohorts.items():
        run = model_run(output / f"seed{seed}-{name}.json", cohort, seed, data, receipt, step=step)
        targets = _verified_targets(cohort, data.verified_records, None, data.supervision_layer["base_data_sha256"])
        splits[name] = {
            "e2_scores": references[name]["metrics"], "e2_artifact_sha256": references[name]["sha256"],
            "g1_scores": summaries(generated_rows(run, cohort.cases), cohort.cases),
            "g1_generated": run["metrics"], "g1_region_overlap": overlap_report(run, cohort, targets),
            "g1_artifact_sha256": canonical_sha256(run),
        }
    return {"protocol": EXPLORATORY_PROTOCOL, "checkpoint_step": step, "seed": seed,
            "reference_receipt_sha256": canonical_sha256(receipt), "splits": splits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("references", "report"))
    parser.add_argument("--region-reviews", type=Path)
    parser.add_argument("--readiness", type=Path, default=OUTPUT / "readiness.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "adoption.json")
    args = parser.parse_args()
    try:
        data = load_data(args.region_reviews)
        cohorts, references = reference_documents(data.verified_records, data)
        receipt = receipt_for(data, cohorts, references)
        if args.stage == "references":
            print(json.dumps(receipt, indent=2, sort_keys=True))
            if args.readiness.exists() and json.loads(args.readiness.read_text(encoding="utf-8")) != receipt:
                raise ValueError("a different readiness receipt already exists; preserve it and verify the discrepancy")
            atomic_write_text(args.readiness, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        else:
            if check_receipt(args.readiness, data) != receipt:
                raise ValueError("the accepted readiness receipt does not match the current inputs")
            result = report(data, cohorts, references, receipt, args.region_reviews)
            if args.output.exists() and json.loads(args.output.read_text(encoding="utf-8")) != result:
                raise ValueError("a different G1 comparison report already exists; preserved")
            atomic_write_text(args.output, json.dumps(result, indent=2, sort_keys=True) + "\n")
            print(f"{args.output}: both seeds pass = {result['both_seeds_meet_preregistered_thresholds']}")
    except _REFERENCE_ERRORS as exc:
        parser.exit(2, f"G1 comparison refused: {exc}\n")


if __name__ == "__main__":
    main()
