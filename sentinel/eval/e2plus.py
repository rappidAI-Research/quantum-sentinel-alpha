"""One governed E2+ Step-200 evaluation, with resumable cases and a shared budget."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

from sentinel.eval import decision_scores as scores, dso2, dso2_archive as archive, g0, g1_compare as compare
from sentinel.eval import g1_compatibility, patch, runner
from sentinel.eval.backends import GenerationSettings, RuntimeSettings, describe_adapter, package_versions
from sentinel.eval.checkpoint import EvalCheckpoint, canonical_sha256
from sentinel.eval.coding_regression import CodingV1, coding_contract_sha256, tasks_sha256
from sentinel.eval.execution import EvaluationIncomplete, INCOMPLETE_EXIT_CODE, RunLimits, StopController
from sentinel.eval.io import case_set_sha256
from sentinel.eval.metrics import score
from sentinel.eval.parse import parse_model_output
from sentinel.eval.progress import ProgressReporter
from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
from sentinel.eval.research_budget import locked_budget
from sentinel.garden.e2plus import SHA256
from sentinel.garden.v7_review import publish_private_json
from sentinel.garden.v7_semantics import safe_local_path
from sentinel.train import e2plus as training
from sentinel.train.config import PROJECT_ROOT

VERSION = "e2plus-step200-evaluation-v1"
ROOT = PROJECT_ROOT / "runs/eval/e2plus-v2"
ARMS = {"primary": ("control", "data"), "objective": ("data", "objective")}
RUNTIME = RuntimeSettings(dtype="bfloat16", quantization="none", kv_cache="on")
FPR_CAP = .15
CEILING_HOURS = 5.0
GATES = {"recall_gain_min": .08, "max_fpr_increase": .02, "max_absolute_dev_fpr": .20,
         "max_cross_pair_auc_loss": .01, "max_ordering_loss": .03, "max_strict_recall_loss": 0.0,
         "max_invalid_rate": .02, "max_coding_tasks_lost": 1, "max_patch_application_loss": .05}


def root_for(mode, digest):
    if mode not in ARMS or not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError("use an exact frozen E2+ readiness hash and known evaluation mode")
    return safe_local_path(ROOT / mode / digest)


def _publish(path, value):
    path = safe_local_path(path)
    if path.exists():
        if archive.read(path) != value:
            raise ValueError(f"{path.name} does not match the immutable evaluation binding")
    else:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        publish_private_json(value, path)


def candidate_checkpoint(config, data, receipt, step=training.PRIMARY_STEP):
    from sentinel.train.trainer import checkpoint_provenance, check_resume_provenance, verify_checkpoint_files

    if step not in (training.PRIMARY_STEP, training.FINAL_STEP):
        raise ValueError("only the primary Step-200 and final Step-346 checkpoints can be evaluated")
    label = "primary" if step == training.PRIMARY_STEP else f"Step-{step}"
    directory = config.output_dir / f"checkpoints/step-{step:06d}"
    dso2.guard_tree(directory)
    verify_checkpoint_files(directory)
    check_resume_provenance(directory, checkpoint_provenance(config, data))

    run = archive.read(config.output_dir / "run.json")
    state = archive.read(directory / "state.json")
    schedule = receipt["plan"]["optimizer"]
    completed = run["status"] == "completed" and run["state"]["step"] == schedule["steps"]
    paused = (step == training.PRIMARY_STEP and run["status"] == "paused"
              and run["state"]["step"] == run.get("stop_at_step") == step
              and run.get("endpoint_checkpoint") == str(directory))
    if (archive.commit(run) != receipt["git"]["commit"] or not (completed or paused)
            or run["config"]["sha256"] != config.sha256 or run["seed"] != config.training.seed
            or run["schedule"] != {"steps_per_epoch": schedule["steps_per_epoch"], "total_steps": schedule["steps"]}
            or state["step"] != step
            or run["data"]["sha256"] != data.sha256 or run["data"]["readiness_sha256"] != data.readiness_sha256
            or run["data"]["e2plus"] != data.e2plus or run["data"]["encoding_digests"] != data.encoding_digests
            or run["foundation"]["loaded_revision"] != config.revision):
        raise ValueError(f"expected a completed or explicitly paused matched E2+ run and its exact {label} checkpoint")
    adapter = directory / "adapter"
    identity = describe_adapter(adapter, config.model_id, config.revision)
    meta = identity.get("training_run")
    expected = {"checkpoint_step": step, "config_sha256": config.sha256, "data_sha256": data.sha256,
                "prompt_version": PROMPT_VERSION, "patch_prompt_version": patch.PATCH_PROMPT_VERSION,
                "readiness_sha256": data.readiness_sha256, "e2plus": data.e2plus,
                "encoding_digests": data.encoding_digests, "objective": config.objective.as_dict()}
    if not meta or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Step-{step} adapter metadata differs from the frozen matched E2+ arm")
    return adapter, {k: identity[k] for k in ("weights_sha256", "config_sha256", "training_run_sha256")}


def _limits(hourly, hours, usd):
    if any(type(x) not in {int, float} or not math.isfinite(x) or x <= 0 for x in (hourly, hours, usd)):
        raise ValueError("evaluation budget and hourly price must be finite and positive")
    if hours > CEILING_HOURS:
        raise ValueError(f"E2+ evaluation is capped at {CEILING_HOURS:g} h across both arms and all attempts")
    return {"hourly_usd": hourly, "max_hours": hours, "max_usd": usd}


def inputs(path, digest, mode, budget):
    if mode == "objective":
        require_primary_advancement(digest)
    views, receipt = training.load_frozen(path, digest)
    authored = receipt.get("version") == training.AUTHORED_VERSION
    if mode == "objective" and authored:
        raise ValueError("authored qualification covers only the matched control and data comparison")
    configs, adapters, identities = {}, {}, {}
    for arm in ARMS[mode]:
        config = configs[arm] = training.config_for(arm, authored=authored)
        data = training.bound_arm(arm, views, receipt, digest)
        adapters[arm], identities[arm] = candidate_checkpoint(config, data, receipt)
    if len({v["weights_sha256"] for v in identities.values()}) != 2:
        raise ValueError("comparison requires two different checkpoint weight files")
    bundle = views["control"].verified_records
    cohorts = {split: compare.read_cohort(bundle, split) for split in compare.SPLIT_COUNTS}
    patches = g0.development_patches(cohorts["development"], bundle.manifest)
    coding = CodingV1()
    tokenizer, tokens = g1_compatibility.load_tokenizer(
        safe_local_path(Path(receipt["local_inputs"]["tokenizer_dir"])), offline=True)
    lengths = g0.audit_inference(tokenizer, tokens, {"cohorts": cohorts, "patches": patches, "coding": coding},
                                 versions=(PROMPT_VERSION,))
    identity = {
        "version": VERSION, "mode": mode, "readiness_sha256": digest, "git": receipt["git"],
        "primary_step": training.PRIMARY_STEP, "seed": configs[ARMS[mode][0]].training.seed,
        "arms": {arm: {**identities[arm], "training_config_sha256": configs[arm].sha256,
                       "data_sha256": views["control" if arm == "control" else "data"].sha256}
                 for arm in ARMS[mode]},
        "cohorts": {name: {"content_sha256": case_set_sha256(c.cases), "source_sha256": c.source_sha256,
                           "count": len(c.cases)} for name, c in cohorts.items()},
        "patch": {"content_sha256": case_set_sha256(patches), "count": len(patches), "max_tokens": g0.PATCH_TOKENS},
        "coding": {"tasks_sha256": tasks_sha256(coding.tasks), "count": len(coding.tasks),
                   "contract_sha256": coding_contract_sha256(coding.executor.describe()), "max_tokens": g0.ANSWER_TOKENS},
        "prompt_version": PROMPT_VERSION, "runtime": RUNTIME.as_dict(),
        "decoding": GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS).as_dict(),
        "tokenizer": tokens, "prompt_limits": lengths, "packages": package_versions(),
        "validation_only_calibration_cap": FPR_CAP, "budget": budget, "primary_advancement_gates": GATES,
    }
    return identity, configs, adapters, cohorts, patches, coding, receipt["plan"]["views"]


def _stage(path, binding, produce, verify):
    path = safe_local_path(path)
    if path.exists():
        doc = archive.read(path)
        if doc["binding_sha256"] != binding or doc["result_sha256"] != canonical_sha256(doc["result"]):
            raise ValueError(f"{path.name} does not bind to these evaluation inputs; original preserved")
        result = doc["result"]
    else:
        result = produce()
        verify(result)
        _publish(path, {"binding_sha256": binding, "result_sha256": canonical_sha256(result), "result": result})
        return result
    verify(result)
    return result


def _collect(directory, ident, cases, backend, stop, deadline, produce, verify):
    dso2.guard_tree(directory)
    checkpoint = EvalCheckpoint(directory)
    known = checkpoint.open(ident, cases, runner.git_state())
    print(f"E2+ {directory.name}: {len(known)}/{len(cases)} complete", flush=True)
    backend.load()
    checkpoint.check_environment(runner.execution_environment(backend))
    ordered = []
    for index, case in enumerate(cases):
        row = known.get(case["case_id"])
        if row is None:
            if stop.reason or time.monotonic() >= deadline:
                raise EvaluationIncomplete(stop.reason or "E2+ shared time budget", len(known), len(cases), str(directory))
            row = produce(case)
            verify(case, row)
            checkpoint.append(index, row)
            known[case["case_id"]] = row
            if len(known) % 32 == 0:
                print(f"E2+ {directory.name}: {len(known)}/{len(cases)} complete", flush=True)
        else:
            verify(case, row)
        ordered.append(row)
    return ordered


def _score_case(case, row):
    from sentinel.eval.dso2_analysis import validate_logits

    truth = {"case_id": case["case_id"], "expected": case["expected_decision"], "language": case["language"],
             "pair_id": case.get("pair_id"), "cwe": case["ground_truth"].get("cwe"),
             "source": (case.get("provenance", {}).get("upstream") or {}).get("source_id")}
    if any(row.get(k) != v for k, v in truth.items()):
        raise ValueError("resumed score differs from verified evaluation case")
    validate_logits(row["logprob"])
    if (row["decision"] not in scores.DECISIONS
            or max(row["logprob"].values()) - row["logprob"][row["decision"]] > 1.1e-6
            or not all(type(row[k]) is bool for k in ("prefix_greedy", "greedy_in_decisions"))):
        raise ValueError("resumed score differs from the recorded decision logits")


def _generation_metrics(doc, cohort, verify_binding=None):
    if verify_binding is not None:
        verify_binding(doc)
    predictions = doc["predictions"]
    for row, case in zip(predictions, cohort.cases, strict=True):
        parsed = parse_model_output(row["output"], case)
        if (row["case_id"], row["expected_decision"], row["prediction"]) != (
                case["case_id"], case["expected_decision"], parsed.prediction):
            raise ValueError("generated prediction does not reproduce under the original E2 parser")
    recomputed = score(cohort.cases, [r["prediction"] for r in predictions]).as_dict()
    if doc["metrics"] != recomputed:
        raise ValueError("generated metrics differ from verified E2 replies")
    return recomputed


def _evaluation_arm(root, plan, arm, cfg, adapter, cohorts, patch_cases, coding, stop, deadline, backend_factory=None,
                    environment="matched-environment.json", extra_generation=()):
    """`backend_factory` (Q0/Q1) may load a foundation without an adapter; E2+ uses the G0 backend. Arms of one
    foundation share `environment`; arms of different foundations record their own (Q compares them).
    `extra_generation` (Garden v8): further cohorts that also get calibrated generated replies."""
    path = root / arm
    binding = canonical_sha256(plan)
    tokens = plan["tokenizer"]
    generation = GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS)
    backend = (backend_factory or g0.G0Backend)(cfg, adapter, RUNTIME, generation, tokens, tokens["stop_ids"])
    backend.label = f"E2+ {arm}"
    backend.set_abort_check(stop.abort_requested)
    backend.load()
    env = runner.execution_environment(backend)
    _publish(root / environment, env)
    expected_weight = plan["arms"][arm]["weights_sha256"]
    if (backend.adapter_info or {}).get("weights_sha256") != expected_weight:
        raise ValueError("adapter bytes changed since opening the evaluation plan")
    scorer = scores.HFDecisionScorer(backend, prompt_version=PROMPT_VERSION)
    documents, rows_by_split = {}, {}
    for split, cohort in cohorts.items():
        cases_id = {"path": str(cohort.path), "sha256": cohort.source_sha256, "count": len(cohort.cases),
                    "kind": "calibration" if split == "validation" else "development"}
        # Bind the actual verified scoring shape, not generated response metrics.
        def produce():
            rows = _collect(path / f"{split}-scores.checkpoint", {"binding": binding, "stage": split, "arm": arm},
                            cohort.cases, backend, stop, deadline,
                            lambda case: scores.score_rows([case], scorer)[0], _score_case)
            return {"scores_version": scores.SCORES_VERSION, "cases": cases_id, "rows": rows,
                    "model": {"id": cfg.model_id, "revision": cfg.revision, "dtype": "bfloat16", "quantization": "none",
                              "adapter": {"adapter_model_sha256": expected_weight}},
                    "prompt_sha256": prompt_sha256(PROMPT_VERSION), "decision_token_ids": scorer.ids,
                    "summary": scores.summarize(rows)}

        def verify(doc):
            if (doc["cases"] != cases_id or doc["decision_token_ids"] != tokens["e2_decision_token_ids"]
                    or doc["model"]["adapter"]["adapter_model_sha256"] != expected_weight
                    or doc["model"]["id"] != cfg.model_id or doc["model"]["revision"] != cfg.revision
                    or (doc["model"]["dtype"], doc["model"]["quantization"]) != ("bfloat16", "none")
                    or doc["prompt_sha256"] != prompt_sha256(PROMPT_VERSION)):
                raise ValueError("score artifact violates the frozen E2+ decision contract")
            rows_by_split[split] = dso2.verify_score_semantics(doc, cohort)

        documents[split] = _stage(path / f"{split}-scores.json", binding, produce, verify)
    calibration = scores.calibration_document(documents["validation"], FPR_CAP)
    bias = scores.check_calibration(calibration, model_id=cfg.model_id, revision=cfg.revision,
                                    quantization="none", dtype="bfloat16", adapter_weights_sha256=expected_weight)
    calibration["validation_score_sha256"] = archive.digest(path / "validation-scores.json")
    cal_path = path / "calibration.json"
    _publish(cal_path, calibration)
    cal = {"path": str(cal_path), "sha256": archive.digest(cal_path),
           **{k: calibration[k] for k in ("calibration_version", "bias", "max_fpr", "cases")}}
    generation = GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS, finding_logit_bias=bias)
    backend.generation = generation
    backend._configure_generation(backend._model)

    def generated_on(split):
        """Calibrated greedy replies on one cohort (development; Garden v8 adds its own case sets)."""
        cohort = cohorts[split]
        fingerprint = runner.evaluation_fingerprint(cohort.cases, backend, model_id=cfg.model_id, revision=cfg.revision,
                                                    generation=generation, runtime=RUNTIME, prompt_version=PROMPT_VERSION,
                                                    calibration=cal, coding_suite=None)

        def verify_generation(doc):
            runner.validate_run_artifact(doc)
            if (not doc["reportable"] or runner.reportability_blockers(doc, True)
                    or doc["git"] != plan["git"] or doc["calibration"] != cal
                    or doc["execution"]["fingerprint"] != fingerprint
                    or doc["execution"]["fingerprint_sha256"] != canonical_sha256(fingerprint)):
                raise ValueError("generation does not match the frozen E2+ inputs and runtime")
            return _generation_metrics(doc, cohort)

        def generate():
            remaining = deadline - time.monotonic()
            if stop.reason or remaining <= 0:
                raise EvaluationIncomplete(stop.reason or "E2+ shared time budget", 0, len(cohort.cases), str(path))
            return runner.run_quickeval(
                cohort.cases, backend, model_id=cfg.model_id, revision=cfg.revision, generation=generation, runtime=RUNTIME,
                cases_path=str(cohort.path), prompt_version=PROMPT_VERSION, calibration=cal,
                checkpoint=EvalCheckpoint(safe_local_path(path / f"{split}-generated.checkpoint")),
                stop=stop, limits=RunLimits(max_wall_seconds=remaining),
                progress=ProgressReporter("E2+", arm, len(cohort.cases), hourly_usd=plan["budget"]["hourly_usd"]))

        return _stage(path / f"{split}-generated.json", binding, generate, verify_generation)

    generated = generated_on("development")
    generated_extra = {split: generated_on(split) for split in extra_generation}
    backend.generation = GenerationSettings(max_new_tokens=g0.PATCH_TOKENS)
    backend._configure_generation(backend._model)

    def verify_patch(case, row):
        if row["case_id"] != case["case_id"] or row["score"] != asdict(patch.score_patch(case, row["output"])):
            raise ValueError("resumed patch score differs from the preserved patch and original case")

    def generate_patch(case):
        result = backend.generate(patch.build_patch_messages(case))
        if result.interrupted:
            raise EvaluationIncomplete(stop.reason or "interrupted patch generation", 0, len(patch_cases), str(path))
        return {"case_id": case["case_id"], "output": result.text, "score": asdict(patch.score_patch(case, result.text))}

    private_patches = _collect(path / "patch.checkpoint", {"binding": binding, "arm": arm, "stage": "patch"},
                               patch_cases, backend, stop, deadline, generate_patch, verify_patch)
    patch_result = patch.summarize([patch.PatchScore(**r["score"]) for r in private_patches], patch_cases)
    backend.generation = GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS)
    backend._configure_generation(backend._model)
    expected_coding = plan["coding"]

    def before_coding():
        if stop.reason or time.monotonic() >= deadline:
            raise EvaluationIncomplete(stop.reason or "E2+ shared time budget", 0, len(coding.tasks), str(path))

    def after_coding(result, _seconds):
        if result.interrupted:
            raise EvaluationIncomplete(stop.reason or "interrupted coding generation", 0, len(coding.tasks), str(path))

    def verify_coding(result):
        detail = result["details"]["tasks"]
        if (set(detail) != {t["task_id"] for t in coding.tasks} or result["tasks"] != expected_coding["count"]
                or result["suite_sha256"] != expected_coding["tasks_sha256"] or result["contract_sha256"] != expected_coding["contract_sha256"]
                or result["passed"] != sum(r["passed"] is True for r in detail.values())
                or result["pass_rate"] != result["passed"] / result["tasks"] or result["status"] != "completed"):
            raise ValueError("coding regression membership, isolation contract or aggregates differ")

    coded = _stage(path / "coding.json", binding,
                   lambda: coding.run(runner._GuardedBackend(backend, before_coding, after_coding)).as_dict(), verify_coding)
    return {"generated": generated, "ranking": rows_by_split, **({"generated_extra": generated_extra} if extra_generation else {}),
            "calibration": {"bias": bias, "validation_choice": calibration["chosen"], "cap": FPR_CAP},
            "patch": {k: v for k, v in patch_result.items() if k != "scores"},
            "coding": {k: coded[k] for k in ("tasks", "passed", "pass_rate", "suite_sha256", "contract_sha256")}}


def _paired(cases, left, right):
    wanted = {"recall": [], "strict_recall": [], "fpr": [], "accuracy": []}
    predictions = [left["predictions"], right["predictions"]]
    for case, a, b in zip(cases, *predictions, strict=True):
        truth = case["expected_decision"]
        if a["case_id"] != case["case_id"] or b["case_id"] != case["case_id"]:
            raise ValueError("paired generation membership differs")
        old, new = a["prediction"], b["prediction"]
        decided = int(new["decision"] == "finding") - int(old["decision"] == "finding")
        wanted["accuracy"].append([int(new["decision"] == truth) - int(old["decision"] == truth)])
        if truth == "no_finding":
            wanted["fpr"].append([decided])
        elif truth == "finding":
            wanted["recall"].append([decided])
            want = int(score([case], [new]).strict_recall == 1) - int(score([case], [old]).strict_recall == 1)
            wanted["strict_recall"].append([want])
    return {k: {"rows": len(v), "delta": sum(r[0] for r in v) / len(v),
                "paired_95": compare.interval([v])} for k, v in wanted.items() if v}


def recall_at_fpr(rows, target=FPR_CAP):
    """Interpolate tie-grouped ROC points at the exact same FPR for both arms.

    This is a label-dependent score diagnostic, never an operating threshold.
    Abstention ground truth is excluded; abstain remains a decision competitor.
    """
    groups = {}
    for row in rows:
        if row["expected"] not in {"finding", "no_finding"}:
            continue
        lp = row["logprob"]
        margin = lp["finding"] - max(lp["no_finding"], lp["abstain"])
        counts = groups.setdefault(margin, Counter())
        counts[row["expected"]] += 1
    positives = sum(c["finding"] for c in groups.values())
    negatives = sum(c["no_finding"] for c in groups.values())
    if not positives or not negatives:
        raise ValueError("fixed-FPR score diagnostics require both binary classes")
    tp = fp = 0
    for margin in sorted(groups, reverse=True):
        counts = groups[margin]
        next_fp, next_tp = fp + counts["no_finding"], tp + counts["finding"]
        if next_fp / negatives > target:
            fraction = (target * negatives - fp) / (next_fp - fp)
            return (tp + fraction * (next_tp - tp)) / positives
        tp, fp = next_tp, next_fp
    return tp / positives


def _ranking(cohort, old, new):
    summary = [compare.summaries(rows, cohort.cases) for rows in (old, new)]
    if not all(s["coverage"] == 1 and s["cross_pair_auc"] is not None and s["strict_ordering"] is not None
               for s in summary):
        raise ValueError("comparison requires complete case and pair score coverage")
    margins = [{r["case_id"]: scores.finding_score(r) for r in rows} for rows in (old, new)]
    differences = []
    for v, f in compare.complete_pairs(cohort.cases):
        i, j = v["case_id"], f["case_id"]
        differences.append([int(margins[1][i] > margins[1][j]) - int(margins[0][i] > margins[0][j])])
    diagnostic = []
    for rows in (old, new):
        point = scores.best_bias(rows, FPR_CAP)
        diagnostic.append(None if point is None else {k: point[k] for k in ("recall", "false_positive_rate")})
    return {"control": summary[0], "candidate": summary[1],
            "cross_pair_auc_delta": round(summary[1]["cross_pair_auc"] - summary[0]["cross_pair_auc"], 4),
            "strict_ordering_delta": sum(x[0] for x in differences) / len(differences),
            "ordering_paired_95": compare.interval([differences]),
            "same_fpr_ceiling_score_diagnostic": diagnostic,
            "recall_at_exact_matched_fpr": {"fpr": FPR_CAP, "control": recall_at_fpr(old),
                                            "candidate": recall_at_fpr(new), "method": "tie-grouped ROC interpolation"},
            "diagnostic_only_not_used_for_calibration": True}


def report(plan, cohorts, runs, exposure):
    baseline, candidate = ARMS[plan["mode"]]
    old, new = runs[baseline], runs[candidate]
    ranking = {name: _ranking(c, old["ranking"][name], new["ranking"][name]) for name, c in cohorts.items()}
    paired = _paired(cohorts["development"].cases, old["generated"], new["generated"])
    a, b = old["generated"]["metrics"], new["generated"]["metrics"]
    passed = {
        "recall": paired["recall"]["delta"] >= GATES["recall_gain_min"] and paired["recall"]["paired_95"][0] > 0,
        "controlled_fpr": paired["fpr"]["delta"] <= GATES["max_fpr_increase"]
                         and b["false_positive_rate"] <= GATES["max_absolute_dev_fpr"],
        "strict_recall": b["strict_recall"] >= a["strict_recall"] - GATES["max_strict_recall_loss"],
        "ranking": all(s["cross_pair_auc_delta"] >= -GATES["max_cross_pair_auc_loss"]
                       and s["strict_ordering_delta"] >= -GATES["max_ordering_loss"] for s in ranking.values()),
        "validity": b["invalid_rate"] <= GATES["max_invalid_rate"],
        "regressions": new["coding"]["passed"] >= old["coding"]["passed"] - GATES["max_coding_tasks_lost"]
                       and new["patch"]["applies_rate"] >= old["patch"]["applies_rate"] - GATES["max_patch_application_loss"],
    }
    return {"status": "completed", "protocol": VERSION, "readiness_sha256": plan["readiness_sha256"],
            "plan_sha256": canonical_sha256(plan), "arms": [baseline, candidate], "step": training.PRIMARY_STEP,
            "ranking_uncalibrated": ranking, "generation_development_paired": paired,
            "arms_report": {arm: {**{k: r[k] for k in ("calibration", "patch", "coding")},
                                 "development_generation": r["generated"]["metrics"],
                                 "decisions": dict(Counter(x["prediction"]["decision"] for x in r["generated"]["predictions"]))}
                            for arm, r in runs.items()},
            "cpu_audited_exposures": {arm: exposure["control" if arm == "control" else "data"]["checkpoint_exposure"]
                                      for arm in (baseline, candidate)},
            "primary_gate_pass": plan["mode"] == "primary" and all(passed.values()),
            "prospective_primary_gates": GATES, "gate_checks": passed if plan["mode"] == "primary" else None,
            "interpretation": "single-seed pilot, not model adoption; patch metrics do not establish security"}


def require_primary_advancement(digest):
    root = root_for("primary", digest)
    if not (root / "shareable.json").is_file() or not (root / "plan.json").is_file():
        raise ValueError("the separate objective arm requires a completed advancing data pilot")
    plan = archive.read(root / "plan.json")
    saved = archive.read(root / "shareable.json")
    result = saved.get("result") or {}
    if (plan.get("readiness_sha256") != digest or plan.get("version") != VERSION or plan.get("mode") != "primary"
            or saved.get("binding_sha256") != canonical_sha256(plan) or result.get("plan_sha256") != saved["binding_sha256"]
            or saved.get("result_sha256") != canonical_sha256(result) or result.get("readiness_sha256") != digest
            or result.get("status") != "completed" or result.get("primary_gate_pass") is not True
            or set(result.get("gate_checks") or {}) != {"recall", "controlled_fpr", "strict_recall", "ranking", "validity", "regressions"}
            or not all(v is True for v in result["gate_checks"].values())):
        raise ValueError("the separate objective arm requires a complete, bound primary result that clears all advancement gates")


def _work(args, root, budget):
    plan, config, adapters, cohorts, patches, coding, exposure = inputs(args.readiness, args.readiness_sha256, args.mode, budget)
    coding.preflight()
    _publish(root / "plan.json", plan)
    if args.stage == "preflight":
        print(json.dumps({"status": "CPU evaluation plan verified", "plan_sha256": canonical_sha256(plan),
                          "cohorts": plan["cohorts"], "patch": plan["patch"]["count"], "coding": plan["coding"]["count"],
                          "software_budget": budget}, sort_keys=True))
        return
    stop = StopController()
    runs = {}
    deadline = args.started + args.seconds
    with stop.signals(print):
        for arm in ARMS[args.mode]:
            if stop.reason or time.monotonic() >= deadline:
                raise EvaluationIncomplete(stop.reason or "E2+ shared time budget", len(runs), len(ARMS[args.mode]), str(root))
            runs[arm] = _evaluation_arm(root, plan, arm, config[arm], adapters[arm], cohorts, patches, coding, stop, deadline)
            g0.release_gpu()
    result = report(plan, cohorts, runs, exposure)
    _publish(root / "shareable.json", {"binding_sha256": canonical_sha256(plan), "result": result,
                                       "result_sha256": canonical_sha256(result)})
    print(f"E2+ evaluation complete: {root / 'shareable.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "evaluate", "_worker"))
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--readiness-sha256", required=True)
    parser.add_argument("--mode", choices=ARMS, default="primary")
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--max-hours", type=float, default=CEILING_HOURS)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    try:
        cap = args.hourly_usd * args.max_hours if args.max_usd is None else args.max_usd
        budget = _limits(args.hourly_usd, args.max_hours, cap)
        root = root_for(args.mode, args.readiness_sha256)
        if args.stage == "preflight":
            _work(args, root, budget)
            return 0
        if os.environ.get("E2PLUS_EVAL_APPROVED") != "1":
            raise ValueError("E2+ evaluation requires distinct GPU approval")
        if args.mode == "objective" and os.environ.get("E2PLUS_OBJECTIVE_APPROVED") != "1":
            raise ValueError("the objective evaluation requires its own separate approval")
        if args.stage == "evaluate":
            dso2.guard_tree(root)
            if not (root / "plan.json").is_file():
                raise ValueError("run the separate evaluation CPU preflight before GPU execution")
            plan = archive.read(root / "plan.json")
            if plan.get("budget") != budget or plan.get("readiness_sha256") != args.readiness_sha256:
                raise ValueError("evaluation budget or cohort differs from the verified CPU plan")
            if (root / "shareable.json").is_file():
                complete = archive.read(root / "shareable.json")
                if (complete.get("binding_sha256") != canonical_sha256(plan)
                        or complete.get("result_sha256") != canonical_sha256(complete.get("result"))):
                    raise ValueError("saved report does not match the immutable plan")
                print(f"E2+ evaluation already complete: {root / 'shareable.json'}")
                return 0
            with locked_budget(root, cap, args.hourly_usd, args.max_hours, 60) as ledger:
                command = [sys.executable, "-B", "-m", "sentinel.eval.e2plus", "_worker", "--readiness", str(args.readiness),
                           "--readiness-sha256", args.readiness_sha256, "--mode", args.mode,
                           "--hourly-usd", str(args.hourly_usd), "--max-hours", str(args.max_hours), "--max-usd", str(cap)]
                return ledger.run(command, "evaluation", VERSION)
        args.started = time.monotonic()
        if (args.seconds is None or not math.isfinite(args.seconds) or not 0 < args.seconds <= min(
                args.max_hours, cap / args.hourly_usd) * 3600 or args.elapsed_before is None
                or not math.isfinite(args.elapsed_before) or args.elapsed_before < 0):
            raise ValueError("invalid experiment budget reservation")
        # A worker cannot bypass the persistent budget with a direct CLI call.
        active = (archive.read(root / "budget.json").get("active") or {})
        if active.get("stage") != "evaluation" or active.get("name") != VERSION or active.get("limit_seconds") != args.seconds:
            raise ValueError("evaluation worker has no active supervisor reservation")
        signal.setitimer(signal.ITIMER_REAL, args.seconds)
        try:
            _work(args, root, budget)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return 0
    except EvaluationIncomplete as exc:
        print(str(exc), file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        parser.exit(2, f"E2+ evaluation refused: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
