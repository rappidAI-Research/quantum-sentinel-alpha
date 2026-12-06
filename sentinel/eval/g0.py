"""DSO3 G0: CPU readiness and the fixed step-200 comparison against original E2."""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from sentinel.eval import decision_scores as scores, dso2, dso2_archive as archive, dso2_history
from sentinel.eval import g1_compare as compare, g1_compatibility, patch, runner
from sentinel.eval.backends import GenerationSettings, RuntimeSettings
from sentinel.eval.checkpoint import EvalCheckpoint, canonical_sha256
from sentinel.eval.coding_regression import CodingV1, coding_contract_sha256, tasks_sha256
from sentinel.eval.dso2_p2 import calibration_inputs
from sentinel.eval.execution import EvaluationIncomplete, INCOMPLETE_EXIT_CODE, RunLimits
from sentinel.eval.g1_backend import MatchedHFBackend
from sentinel.eval.io import case_set_sha256, load_jsonl
from sentinel.eval.metrics import score
from sentinel.eval.parse import parse_model_output
from sentinel.eval.preflight import placement
from sentinel.eval.progress import ProgressReporter
from sentinel.eval.prompt import G0_PROMPT_VERSION, PROMPT_VERSION, build_messages, prompt_sha256
from sentinel.garden import supervision
from sentinel.garden.v7_review import publish_private_json
from sentinel.train import g0
from sentinel.train.config import E2_CONFIG, G0_CONFIG, load_train_config
from sentinel.train.data import DECISION_PREFIX

STEP = 200
SEED = 1234
MAX_FPR = .15
ANSWER_TOKENS = 384  # the historical E2 generation cap, even for the shorter G0 contract
PATCH_TOKENS = 1024
RUNTIME = RuntimeSettings(kv_cache="on")  # both auxiliary-control arms use the same native cache


def development_patches(development, manifest):
    """Reconstruct only the accepted development patches, from manifest-bound originals."""
    directory = development.path.parent
    records = load_jsonl(archive.safe_path(directory / "records.jsonl"))
    ids = {case["case_id"] for case in development.cases}
    if len(records) != len(ids) or {r["record_id"] for r in records} != ids:
        raise ValueError("development patch records differ from the verified development cohort")
    for row in records:
        frozen = manifest[row["record_id"]]
        binding = frozen["supervision"]
        if (row["evaluation_role"] != "development"
                or any(row.get(k) != frozen.get(k) for k in ("split", "kind", "group_id", "pair_id"))
                or any(canonical_sha256(row[key]) != binding[f"{key}_sha256"] for key in ("input", "target"))):
            raise ValueError("development patch input/target provenance differs")
    cases = supervision.patch_cases(records)
    expected = {rid for rid in ids if manifest[rid]["supervision"]["patch_eligibility"] == "eligible"}
    if (not cases or {case["case_id"] for case in cases} != expected
            or any(canonical_sha256(supervision.patch_chat_example(case))
                   != manifest[case["case_id"]]["supervision"]["patch_example_sha256"] for case in cases)
            or cases != load_jsonl(archive.safe_path(directory / "dev.patch_cases.jsonl"))):
        raise ValueError("development patch export differs from the verified original pairs")
    return cases


def inputs() -> dict[str, Any]:
    print("G0: verifying full Garden v6 governance, both evaluation splits and the original E2 step 200", flush=True)
    config = load_train_config(G0_CONFIG)
    base = compare.load_data(None, legacy=True)
    data = g0.derive(base)
    cohorts = {split: compare.read_cohort(base.verified_records, split) for split in compare.SPLIT_COUNTS}
    e2 = load_train_config(E2_CONFIG)
    archive.safe_path(e2.output_dir / "run.json")
    dso2.guard_tree(e2.output_dir / "checkpoints/step-000200")
    adapter, identity = compare._pinned_checkpoint(SEED, base, legacy=True, step=STEP)
    reference = {}
    for split, cohort in cohorts.items():
        path = compare.reference_file(SEED, split, e2.run_name)
        document = archive.read(path)
        verified = compare._read_reference(SEED, cohort, adapter, identity, path)
        reference[split] = {**verified, "rows": dso2.verify_score_semantics(document, cohort),
                            "decision_token_ids": document["decision_token_ids"]}
    val_path = compare.reference_file(SEED, "validation", e2.run_name)
    calibration = calibration_inputs(e2, identity, val_path)
    if calibration["reference_sha256"] != reference["validation"]["sha256"]:
        raise ValueError("historical E2 calibration source changed during validation")
    directory = val_path.parent.parent
    gen_path = directory / "runs" / f"{e2.run_name}__step-000200-calibrated.json"
    generated = dso2_history.generated(gen_path, cohorts["development"], e2, base, cohorts["validation"], directory)
    dev = generated["document"]
    if (generated["step"] != STEP or not dev.get("calibration") or dev["contract"]["prompt_version"] != PROMPT_VERSION
            or (dev["runtime"]["dtype"], dev["runtime"]["quantization"]) != ("bfloat16", "none")
            or runner.decoding_policy(dev["generation"]) != GenerationSettings(max_new_tokens=ANSWER_TOKENS).as_dict()
            or dev["calibration"]["sha256"] != calibration["calibration_sha256"]):
        raise ValueError("the primary historical reference needs the original calibrated E2 BF16 generation contract")
    cached = (dev["runtime"].get("inference_cache") or {}).get("enabled")
    if cached is None and dev["runtime"].get("kv_cache") is None:
        cached = False  # pre-cache TO1 artifacts: pinned text config use_cache=false
    if type(cached) is not bool:
        raise ValueError("cannot establish the historical E2 generation cache setting")
    stops = dev["runtime"]["effective_generation_config"]["eos_token_id"]
    e2_stops = stops if isinstance(stops, list) else [stops]
    patches = development_patches(cohorts["development"], base.verified_records.manifest)
    coding = CodingV1()
    binding = {
        "cohorts": {name: {"source_sha256": c.source_sha256, "cases_sha256": case_set_sha256(c.cases),
                           "cases": len(c.cases), "pairs": len(compare.complete_pairs(c.cases))}
                    for name, c in cohorts.items()},
        "historical_e2": {"config_sha256": e2.sha256, "adapter_sha256": identity["weights_sha256"],
                          "adapter_config_sha256": identity["config_sha256"],
                          "scores_sha256": {name: r["sha256"] for name, r in reference.items()},
                          "generation_sha256": generated["sha256"], "calibration_sha256": calibration["calibration_sha256"],
                          "effective_stop_ids": e2_stops, "cache_enabled": cached},
        "patch": {"cases": len(patches), "cases_sha256": case_set_sha256(patches), "max_new_tokens": PATCH_TOKENS},
        "coding": {"tasks": len(coding.tasks), "tasks_sha256": tasks_sha256(coding.tasks),
                   "contract_sha256": coding_contract_sha256(coding.executor.describe()), "max_new_tokens": ANSWER_TOKENS},
    }
    return {"config": config, "base": base, "data": data, "cohorts": cohorts, "reference": reference,
            "e2_adapter": adapter, "e2_identity": identity, "e2_generation": dev, "patches": patches, "coding": coding,
            "binding": binding}


def audit_inference(tokenizer, identity, work, versions=(PROMPT_VERSION, G0_PROMPT_VERSION)):
    """Check actual prompts, including the forced prefix, and untranslated task budgets."""
    prefix = tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"]

    def length(messages, reserved, decision=False):
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if rendered.rstrip().endswith("<think>") or (decision and
                tokenizer(rendered + DECISION_PREFIX, add_special_tokens=False)["input_ids"] != ids + prefix):
            raise ValueError("evaluation chat template or decision-prefix boundary differs")
        if len(ids) + reserved > identity["context_tokens"]:
            raise ValueError("evaluation prompt plus reserved output exceeds the pinned context")
        return len(ids)

    report = {
        split: {version: max(length(build_messages(c, version), ANSWER_TOKENS, decision=True) for c in cohort.cases)
                for version in versions}
        for split, cohort in work["cohorts"].items()
    }
    report["patch_max_prompt_tokens"] = max(length(patch.build_patch_messages(c), PATCH_TOKENS) for c in work["patches"])
    from sentinel.eval.coding_regression import CODING_SYSTEM_PROMPT
    report["coding_max_prompt_tokens"] = max(length([{"role": "system", "content": CODING_SYSTEM_PROMPT},
                                                    {"role": "user", "content": t["prompt"]}], ANSWER_TOKENS)
                                             for t in work["coding"].tasks)
    return report


def preflight(tokenizer_dir: Path | None) -> None:
    code = runner.git_state()
    archive.commit({"git": code})
    work = inputs()
    cfg, data = work["config"], work["data"]
    print("G0: checking the cached tokenizer, both full target views, decision masks and evaluation prompts", flush=True)
    tokenizer, identity = g1_compatibility.load_tokenizer(tokenizer_dir, offline=True)
    native = identity["stop_ids"]
    if (work["binding"]["historical_e2"]["effective_stop_ids"] not in (native[:1], native)
            or any(r["decision_token_ids"] != identity["e2_decision_token_ids"] for r in work["reference"].values())):
        raise ValueError("historical E2 decision/stop tokens do not match the pinned tokenizer")
    training = g0.audit_tokens(cfg, work["base"], data, tokenizer, identity)
    evaluation = audit_inference(tokenizer, identity, work)
    if max(s["tasks"]["detection"]["g0_max_target_tokens"] for s in training.values()) > ANSWER_TOKENS:
        raise ValueError("a G0 reference answer does not fit the historical generation budget")
    print("G0: verifying cached foundation bytes, package metadata, Docker isolation and checkpoint space", flush=True)
    host, blockers = g1_compatibility.audit_host()
    if blockers:
        raise ValueError("; ".join(blockers))
    work["coding"].preflight()
    # Verify the same offline patch scorer (and local grammar packages) on
    # the reference patches before spending GPU time. Never execute a patch.
    patch.run_patch_eval(work["patches"], patch.ReferenceBackend(work["patches"]))
    checkpoint = work["e2_adapter"].parent
    checkpoint_bytes = sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file())
    required = checkpoint_bytes * 36 + 2 * 2**30  # 35 checkpoints, staging/final adapter and margin
    if not cfg.output_dir.exists() and shutil.disk_usage(cfg.output_dir.parent if cfg.output_dir.parent.exists() else cfg.path).free < required:
        raise ValueError(f"G0 needs at least {required / 2**30:.1f} GiB free for checkpoints and the final adapter")
    receipt = {"protocol": g0.PROTOCOL, "git": code, "config_sha256": cfg.sha256, "g0_data_sha256": data.sha256,
               "layer": data.supervision_layer, "counts": g0.COUNTS, "schedule": g0.SCHEDULE,
               "tokenizer": identity, "training_tokens": training, "evaluation_tokens": evaluation,
               "binding": work["binding"], "host": host, "checkpoint_planning_bytes": required}
    publish_once(g0.OUTPUT / "readiness.json", receipt)
    print(json.dumps({"status": "CPU ready", **receipt}, indent=2, sort_keys=True))
    print(f"G0 CPU preflight passed: {g0.OUTPUT / 'readiness.json'}. No weights loaded and no GPU work started.")


def publish_once(path: Path, payload: dict[str, Any]) -> None:
    archive.safe_path(path)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if path.exists():
        if canonical_sha256(archive.read(path)) != canonical_sha256(payload):
            raise ValueError(f"{path.name} differs from the requested G0 artifact; original preserved")
    else:
        publish_private_json(payload, path)


def candidate_checkpoint(config, data, receipt):
    from sentinel.train.trainer import check_resume_provenance, checkpoint_provenance, verify_checkpoint_files
    from sentinel.eval.backends import describe_adapter

    directory = config.output_dir / "checkpoints/step-000200"
    dso2.guard_tree(directory)
    run = archive.read(config.output_dir / "run.json")
    state = archive.read(directory / "state.json")
    if (archive.commit(run) != receipt["git"]["commit"] or run["status"] != "completed"
            or run["config"]["sha256"] != config.sha256 or run["seed"] != SEED or run["schedule"] != g0.SCHEDULE
            or run["state"]["step"] != g0.SCHEDULE["total_steps"] or state["step"] != STEP
            or run["data"]["sha256"] != data.sha256 or run["data"]["readiness_sha256"] != data.readiness_sha256
            or run["data"]["encoding_digests"] != data.encoding_digests
            or run["foundation"]["loaded_revision"] != config.revision):
        raise ValueError("G0 evaluation needs step 200 of the completed, readiness-bound full-cohort run")
    verify_checkpoint_files(directory)
    check_resume_provenance(directory, checkpoint_provenance(config, data))
    path = directory / "adapter"
    identity = describe_adapter(path, config.model_id, config.revision)
    meta = identity["training_run"]
    if (meta["checkpoint_step"], meta["data_sha256"], meta["prompt_version"], meta["patch_prompt_version"],
            meta["readiness_sha256"], meta["supervision_layer"], meta["encoding_digests"], meta["objective"]) != (
            STEP, data.sha256, G0_PROMPT_VERSION, patch.PATCH_PROMPT_VERSION, data.readiness_sha256, data.supervision_layer,
            data.encoding_digests, config.objective.as_dict()):
        raise ValueError("G0 step-200 adapter metadata differs from the frozen run")
    return path, identity


class G0Backend(MatchedHFBackend):
    """Use the verified EOS path; reproduce the archived E2 stop policy for detection."""
    label = "G0"

    def __init__(self, config, adapter, runtime, generation, tokens, effective_stops):
        super().__init__(config.model_id, config.revision, runtime, generation, adapter=adapter)
        self.expected_stop_ids = tokens["stop_ids"]
        self.expected_decision_ids = tokens["e2_decision_token_ids"]
        if effective_stops not in (self.expected_stop_ids[:1], self.expected_stop_ids):
            raise ValueError("unknown historical stop policy")
        self.effective_stops = effective_stops
        self.loaded = False

    def _resolve_stop_ids(self, model):
        super()._resolve_stop_ids(model)  # checks inherited and nested text config against the CPU proof
        return self.effective_stops

    def load(self):
        if self.loaded:
            return
        super().load()
        from sentinel.eval.cache_validation import selected_kernels
        from sentinel.eval.preflight import kernels_optimized
        self.verify_decision_ids(f"{self.label} evaluation", scores.decision_token_ids(self._tokenizer), self.expected_decision_ids)
        info, devices, kernels = self.describe(), placement(self._model), selected_kernels(self._model)
        dtypes = info["foundation_parameter_dtypes"]
        if (info["resolved_revision"] != self.revision or info["loaded_dtype"] != "bfloat16"
                or not info["adapter_verification"]["ok"] or not dtypes.get("bfloat16")
                or any(k != "bfloat16" and k.startswith(("float", "bfloat")) for k in dtypes)
                or devices["offloading"] or set(devices["parameters_by_device"]) != {"cuda"}
                or len(kernels or {}) != 4 or kernels_optimized(kernels) is not True):
            raise ValueError(f"{self.label} evaluation requires verified BF16 LoRA, GPU placement and optimized kernels")
        self.loaded = True


def score_document(backend, cohort, identity):
    backend.load()
    scorer = scores.HFDecisionScorer(backend, prompt_version=G0_PROMPT_VERSION)
    rows = scores.score_rows(cohort.cases, scorer)
    return {"scores_version": scores.SCORES_VERSION, "cases": {
                "path": str(cohort.path), "sha256": cohort.source_sha256, "count": len(cohort.cases),
                "kind": "calibration" if cohort.name == "validation" else "development"},
            "model": {"id": backend.model_id, "revision": backend.revision, "dtype": "bfloat16", "quantization": "none",
                      "adapter": {"adapter_model_sha256": identity["weights_sha256"]}},
            "prompt_sha256": prompt_sha256(G0_PROMPT_VERSION), "decision_token_ids": scorer.ids,
            "summary": scores.summarize(rows), "rows": rows, "backend": backend.describe()}


def pilot_report(reference, candidate, cohorts, e2_generation, g0_generation):
    comparisons = {}
    for split, cohort in cohorts.items():
        old, new = reference[split]["rows"], candidate[split]
        a, b = compare.summaries(old, cohort.cases), compare.summaries(new, cohort.cases)
        if a["coverage"] != 1.0 or b["coverage"] != 1.0 or a["cross_pair_auc"] is None or b["cross_pair_auc"] is None:
            raise ValueError("G0 pilot needs complete uncalibrated scores and pair coverage")
        auc_delta = round(b["cross_pair_auc"] - a["cross_pair_auc"], 4)
        order_delta = b["strict_wins"] - a["strict_wins"]
        old_margin = {row["case_id"]: scores.finding_score(row) for row in old}
        new_margin = {row["case_id"]: scores.finding_score(row) for row in new}
        pairs = [(p["case_id"], n["case_id"]) for p, n in compare.complete_pairs(cohort.cases)]
        changes = [[int(new_margin[p] > new_margin[n]) - int(old_margin[p] > old_margin[n])] for p, n in pairs]
        comparisons[split] = {"e2": a, "g0": b, "cross_pair_auc_delta": auc_delta,
                              "strict_ordering_delta_points": 100 * order_delta / len(pairs),
                              "ordering_paired_95": compare.interval([changes]),
                              "auc_pass": auc_delta >= -.01, "ordering_pass": 100 * order_delta >= -3 * len(pairs)}
    original, ablated = e2_generation["metrics"], g0_generation["metrics"]
    strict = ablated["strict_recall"] >= original["strict_recall"]
    return {"protocol": g0.PROTOCOL, "seed": SEED, "step": STEP, "adoption": "not established (one seed)",
            "pilot_gates_pass": strict and all(c["auc_pass"] and c["ordering_pass"] for c in comparisons.values()),
            "ranking_uncalibrated": comparisons, "strict_recall_pass": strict,
            "combined_strict_ordering": {arm: sum(c[arm]["strict_wins"] for c in comparisons.values())
                                         / sum(c[arm]["pairs"] for c in comparisons.values()) for arm in ("e2", "g0")},
            "calibrated_development": {"e2": original, "g0": ablated,
                "decision_counts": {
                    arm: dict(sorted(Counter(row["prediction"]["decision"] for row in doc["predictions"]).items()))
                    for arm, doc in (("e2", e2_generation), ("g0", g0_generation))},
                "g0_budget_exhausted": sum(row["generation_status"]["budget_exhausted"] for row in g0_generation["predictions"])}}


def evaluate(hourly: float, max_seconds: float) -> None:
    g0.require_gpu_approval()
    if not math.isfinite(hourly) or hourly <= 0 or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("GPU rate and evaluation time limit must be finite and positive")
    work = inputs()
    cfg = work["config"]
    data, ready = g0.readiness(cfg, work["data"])
    if work["binding"] != ready["binding"]:
        raise ValueError("evaluation inputs changed since G0 CPU preflight")
    adapter, identity = candidate_checkpoint(cfg, data, ready)
    dso2.guard_tree(g0.OUTPUT)
    # One writer; process deadlines (including the auxiliary evaluations) are
    # applied by dso1_gpu.sh.
    with (g0.OUTPUT / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _evaluate(work, data, ready, adapter, identity, hourly, max_seconds)


def _evaluate(work, data, ready, adapter, identity, hourly, max_seconds):
    cfg, cohorts, coding = work["config"], work["cohorts"], work["coding"]
    binding = {"readiness_sha256": data.readiness_sha256, "g0_weights_sha256": identity["weights_sha256"],
               "g0_adapter_config_sha256": identity["config_sha256"],
               "g0_training_run_sha256": identity["training_run_sha256"]}

    def stage(name, produce, verify):
        path = g0.OUTPUT / f"{name}.json"
        if path.exists():
            saved = archive.read(path)
            if saved["binding"] != binding or canonical_sha256(saved["result"]) != saved["result_sha256"]:
                raise ValueError(f"{name} has incompatible or damaged G0 evidence; preserved")
            verify(saved["result"])
            print(f"G0: verified existing {name}", flush=True)
            return saved["result"]
        print(f"G0: {name}", flush=True)
        result = produce()
        verify(result)
        publish_once(path, {"binding": binding, "result_sha256": canonical_sha256(result), "result": result})
        return result

    coding.preflight()
    e2 = ready["binding"]["historical_e2"]
    tokens = ready["tokenizer"]
    runtime = RuntimeSettings(kv_cache="on" if e2["cache_enabled"] else "off")
    backend = G0Backend(cfg, adapter, runtime, GenerationSettings(max_new_tokens=ANSWER_TOKENS),
                        tokens, e2["effective_stop_ids"])
    documents, rows = {}, {}

    def verify_scores(document, cohort):
        rows[cohort.name] = dso2.verify_score_semantics(document, cohort)
        if (document["prompt_sha256"] != prompt_sha256(G0_PROMPT_VERSION)
                or document["decision_token_ids"] != tokens["e2_decision_token_ids"]
                or document["model"]["adapter"]["adapter_model_sha256"] != identity["weights_sha256"]):
            raise ValueError("G0 score contract differs from the authorized step-200 adapter")

    for split in ("validation", "development"):
        cohort = cohorts[split]
        documents[split] = stage(f"{split}-scores", lambda: score_document(backend, cohort, identity),
                                 lambda result: verify_scores(result, cohort))
    calibration = scores.calibration_document(documents["validation"], MAX_FPR)
    bias = scores.check_calibration(calibration, model_id=cfg.model_id, revision=cfg.revision,
                                    quantization="none", dtype="bfloat16", adapter_weights_sha256=identity["weights_sha256"])
    calibration["scores"] = {"path": "validation-scores.json", "sha256": archive.digest(g0.OUTPUT / "validation-scores.json")}
    cal_path = g0.OUTPUT / "calibration.json"
    publish_once(cal_path, calibration)
    cal = {"path": str(cal_path), "sha256": archive.digest(cal_path),
           **{k: calibration[k] for k in ("calibration_version", "bias", "max_fpr", "cases")}}
    generation = GenerationSettings(max_new_tokens=ANSWER_TOKENS, finding_logit_bias=bias)
    backend.generation = generation
    if backend.loaded:
        backend._configure_generation(backend._model)
    dev = cohorts["development"]
    directory = archive.safe_path(g0.OUTPUT / "development.checkpoint")
    expected_fingerprint = runner.evaluation_fingerprint(
        dev.cases, backend, model_id=cfg.model_id, revision=cfg.revision, generation=generation, runtime=runtime,
        prompt_version=G0_PROMPT_VERSION, calibration=cal, coding_suite=None)

    def verify_generation(generated):
        runner.validate_run_artifact(generated)
        if (not generated["reportable"] or runner.reportability_blockers(generated, True)
                or generated["git"] != ready["git"]
                or generated["execution"]["fingerprint"] != expected_fingerprint
                or generated["execution"]["fingerprint_sha256"] != canonical_sha256(expected_fingerprint)
                or generated["contract"] != expected_fingerprint["contract"] or generated["generation"] != generation.as_dict()
                or generated["cases"]["sha256"] != case_set_sha256(dev.cases) or generated["calibration"] != cal):
            raise ValueError("G0 generated evaluation or runtime is not reportable for the frozen inputs")
        preds = []
        for case, row in zip(dev.cases, generated["predictions"], strict=True):
            pred = parse_model_output(row["output"], case, evidence_ablated=True).prediction
            if (pred != row["prediction"] or row["evidence"] is not None
                    or (row["case_id"], row["expected_decision"]) != (case["case_id"], case["expected_decision"])):
                raise ValueError("G0 generated record does not reproduce under the frozen parser")
            preds.append(pred)
        if generated["metrics"] != score(dev.cases, preds).as_dict():
            raise ValueError("G0 generated metrics differ from the parsed predictions")

    generated = stage("development-generated", lambda: runner.run_quickeval(
        dev.cases, backend, model_id=cfg.model_id, revision=cfg.revision, generation=generation, runtime=runtime,
        cases_path=str(dev.path), prompt_version=G0_PROMPT_VERSION, calibration=cal, checkpoint=EvalCheckpoint(directory),
        progress=ProgressReporter("DSO3 G0", "step 200 calibrated", len(dev.cases), hourly_usd=hourly),
        limits=RunLimits(max_wall_seconds=max_seconds)), verify_generation)
    del backend
    release_gpu()
    report = pilot_report(work["reference"], rows, cohorts, work["e2_generation"], generated)
    report["calibration"] = {"e2_bias": work["e2_generation"]["calibration"]["bias"], "g0_bias": bias,
                             "validation_fpr_ceiling": MAX_FPR, "g0_chosen": calibration["chosen"]}
    report["auxiliary_regressions"] = {}
    for arm, path in (("e2", work["e2_adapter"]), ("g0", adapter)):
        arm_backend = G0Backend(cfg, path, RUNTIME, GenerationSettings(max_new_tokens=PATCH_TOKENS),
                                tokens, tokens["stop_ids"])
        def patch_result():
            arm_backend.load()
            return patch.run_patch_eval(work["patches"], arm_backend)
        def verify_patch(result):
            if ([r["case_id"] for r in result["scores"]] != [c["case_id"] for c in work["patches"]]
                    or patch.summarize([patch.PatchScore(**r) for r in result["scores"]], work["patches"])
                    != {key: result[key] for key in patch.summarize([])}):
                raise ValueError("patch regression membership or aggregates differ")
        patch_run = stage(f"{arm}-patch", patch_result, verify_patch)
        def coding_result():
            arm_backend.generation = GenerationSettings(max_new_tokens=ANSWER_TOKENS)
            arm_backend.load()
            arm_backend._configure_generation(arm_backend._model)
            return coding.run(arm_backend).as_dict()
        def verify_coding(result):
            tasks = result["details"]["tasks"]
            frozen = ready["binding"]["coding"]
            if (set(tasks) != {t["task_id"] for t in coding.tasks} or result["tasks"] != frozen["tasks"]
                    or result["suite_sha256"] != frozen["tasks_sha256"] or result["contract_sha256"] != frozen["contract_sha256"]
                    or result["passed"] != sum(t["passed"] is True for t in tasks.values())
                    or result["pass_rate"] != result["passed"] / result["tasks"] or result["status"] != "completed"):
                raise ValueError("coding regression membership, isolation contract or aggregates differ")
        coding_run = stage(f"{arm}-coding", coding_result, verify_coding)
        report["auxiliary_regressions"][arm] = {
            "patch": {key: value for key, value in patch_run.items() if key != "scores"},
            "coding": {key: coding_run[key] for key in ("status", "tasks", "passed", "pass_rate", "suite_sha256", "contract_sha256")},
        }
        del arm_backend, patch_result, coding_result
        release_gpu()
    e2_aux, g0_aux = (report["auxiliary_regressions"][arm] for arm in ("e2", "g0"))
    report["auxiliary_regressions"]["g0_minus_e2"] = {
        "patch": {key: g0_aux["patch"][key] - e2_aux["patch"][key]
                  for key in ("well_formed_rate", "applies_rate", "syntax_ok_rate", "exact_match_rate",
                              "normalized_match_rate", "touches_span_rate")},
        "coding_pass_count": g0_aux["coding"]["passed"] - e2_aux["coding"]["passed"],
    }
    report["bindings"] = {**binding, **work["binding"]}
    publish_once(g0.OUTPUT / "shareable.json", report)
    print(f"G0 pilot complete: {g0.OUTPUT / 'shareable.json'}, gates pass={report['pilot_gates_pass']}; adoption not established.")


def release_gpu() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    cpu = sub.add_parser("preflight", help="offline CPU audit; no model construction")
    cpu.add_argument("--tokenizer-dir", type=Path)
    gpu = sub.add_parser("evaluate", help="authorized, bounded step-200 evaluation")
    gpu.add_argument("--gpu-hourly-usd", type=float, default=1.861)
    gpu.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        if args.stage == "preflight":
            preflight(args.tokenizer_dir)
        else:
            evaluate(args.gpu_hourly_usd, args.max_seconds)
    except EvaluationIncomplete as exc:
        print(f"{exc}; rerun the same approved stage to resume", file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except KeyboardInterrupt:
        print("G0 interrupted; completed artifacts and case checkpoints remain available", file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except dso2.ERRORS as exc:
        print(f"G0 {args.stage} refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
