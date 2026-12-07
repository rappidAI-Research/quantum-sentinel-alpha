"""Exploratory E2+ Step-346 evaluation and the consolidated Step-200/Step-346 comparison.

Step 200 stays the only primary endpoint. This protocol re-verifies the completed primary evaluation
read-only and evaluates the final Step-346 checkpoints of the same matched runs. It uses identical
cohorts, prompts, runtime, metrics and validation-only calibration. It then compares five checkpoints:
historical E2 Step 200, and E2+ Control and Data at Steps 200 and 346. It never changes the primary gate
result and never authorizes the objective arm. Every Development-based diagnostic is exploratory, and
no threshold is chosen on Development.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

from sentinel.eval import decision_scores as scores, dso2, dso2_archive as archive, e2plus, g0, g1_compare as compare
from sentinel.eval import g1_compatibility, runner
from sentinel.eval.backends import GenerationSettings, package_versions
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.coding_regression import CodingV1, coding_contract_sha256, tasks_sha256
from sentinel.eval.execution import EvaluationIncomplete, INCOMPLETE_EXIT_CODE, StopController
from sentinel.eval.io import case_set_sha256
from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
from sentinel.eval.research_budget import locked_budget
from sentinel.garden.e2plus import SHA256
from sentinel.garden.v7_semantics import safe_local_path
from sentinel.train import e2plus as training

VERSION = "e2plus-step346-exploratory-evaluation-v1"
MODE = "exploratory-step346"
STEP = training.FINAL_STEP
ARMS = e2plus.ARMS["primary"]
APPROVAL = "E2PLUS_STEP346_APPROVED"
# Plan fields that must equal the primary Step-200 evaluation plan exactly.
SHARED = ("seed", "cohorts", "patch", "coding", "prompt_version", "runtime", "decoding", "tokenizer",
          "prompt_limits", "validation_only_calibration_cap")
FPR_TARGETS = [.05, .10, .15, .20]
VALIDATION_CAPS = [.05, .10, .15, .20, .25]
BIAS_OFFSETS = [-1.0, -.5, -.25, .25, .5, 1.0]
CHECKPOINTS = ("historical_e2_step200", "control_step200", "control_step346", "data_step200", "data_step346")
NOTES = [
    "Step 200 is the only primary endpoint; its failed gate result is copied unchanged and is not re-decided.",
    "This exploratory protocol neither replaces the primary gate nor authorizes the objective training arm.",
    "Calibration uses each checkpoint's own Validation scores only; Development never selects a threshold.",
    "Development threshold sensitivity, matched-FPR recall and the recall decomposition are exploratory, "
    "label-dependent diagnostics.",
    "Single seed: differences between checkpoints are not model adoption evidence.",
]


def root_for(digest):
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError("use the exact frozen E2+ readiness hash")
    return safe_local_path(e2plus.ROOT / MODE / digest)


def _staged(path, binding):
    doc = archive.read(safe_local_path(path))
    if doc.get("binding_sha256") != binding or doc.get("result_sha256") != canonical_sha256(doc.get("result")):
        raise ValueError(f"{path.name} does not bind to its evaluation plan")
    return doc["result"]


# --------------------------------------------------------------------------------------------
# Read-only verification of completed arms, the primary evaluation and historical E2
# --------------------------------------------------------------------------------------------


def read_arm(root, plan, arm, cfg, cohorts):
    """Re-verify one completed arm's immutable scores, calibration, generation and coding on CPU."""
    binding, path = canonical_sha256(plan), root / arm
    dso2.guard_tree(path)
    weight, tokens = plan["arms"][arm]["weights_sha256"], plan["tokenizer"]
    documents, rows = {}, {}
    for split, cohort in cohorts.items():
        doc = documents[split] = _staged(path / f"{split}-scores.json", binding)
        cases = {"path": str(cohort.path), "sha256": cohort.source_sha256, "count": len(cohort.cases),
                 "kind": "calibration" if split == "validation" else "development"}
        model = doc["model"]
        if (doc["cases"] != cases or doc["decision_token_ids"] != tokens["e2_decision_token_ids"]
                or model["adapter"]["adapter_model_sha256"] != weight
                or (model["id"], model["revision"]) != (cfg.model_id, cfg.revision)
                or (model["dtype"], model["quantization"]) != ("bfloat16", "none")
                or doc["prompt_sha256"] != prompt_sha256(PROMPT_VERSION)):
            raise ValueError(f"{arm} {split} scores violate the frozen E2+ decision contract")
        rows[split] = dso2.verify_score_semantics(doc, cohort)
    calibration = scores.calibration_document(documents["validation"], e2plus.FPR_CAP)
    calibration["validation_score_sha256"] = archive.digest(path / "validation-scores.json")
    cal_path = path / "calibration.json"
    if archive.read(cal_path) != calibration:
        raise ValueError(f"{arm} calibration does not reproduce from its own validation scores")
    bias = scores.check_calibration(calibration, model_id=cfg.model_id, revision=cfg.revision, quantization="none",
                                    dtype="bfloat16", adapter_weights_sha256=weight)
    cal = {"path": str(cal_path), "sha256": archive.digest(cal_path),
           **{k: calibration[k] for k in ("calibration_version", "bias", "max_fpr", "cases")}}
    generated = _staged(path / "development-generated.json", binding)
    runner.validate_run_artifact(generated)
    execution = generated["execution"]
    fingerprint = execution["fingerprint"]
    if (not generated["reportable"] or runner.reportability_blockers(generated, True)
            or generated["git"] != plan["git"] or generated["calibration"] != cal or fingerprint["calibration"] != cal
            or execution["fingerprint_sha256"] != canonical_sha256(fingerprint)
            or fingerprint["model"]["adapter_weights_sha256"] != weight or fingerprint["runtime"] != plan["runtime"]
            or generated["generation"] != fingerprint["generation"]
            or fingerprint["generation"] != GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS,
                                                               finding_logit_bias=bias).as_dict()):
        raise ValueError(f"{arm} generation does not match its frozen inputs, calibration and runtime")
    metrics = e2plus._generation_metrics(generated, cohorts["development"])
    coded = _staged(path / "coding.json", binding)
    detail, expected = coded["details"]["tasks"], plan["coding"]
    if (len(detail) != expected["count"] or coded["tasks"] != expected["count"]
            or coded["suite_sha256"] != expected["tasks_sha256"] or coded["contract_sha256"] != expected["contract_sha256"]
            or coded["passed"] != sum(r["passed"] is True for r in detail.values())
            or coded["pass_rate"] != coded["passed"] / coded["tasks"] or coded["status"] != "completed"):
        raise ValueError(f"{arm} coding regression membership, isolation contract or aggregates differ")
    return {"rows": rows, "generated": generated, "metrics": metrics,
            "calibration": {"bias": bias, "validation_choice": calibration["chosen"], "cap": e2plus.FPR_CAP},
            "coding": {k: coded[k] for k in ("tasks", "passed", "pass_rate", "suite_sha256", "contract_sha256")}}


def verified_primary(digest, cohorts, configs, identities, audited_views):
    """The completed primary Step-200 evaluation, re-verified read-only; nothing is written there.

    Its whole report, including the failed gate result, must reproduce from the verified staged artifacts.
    """
    root = e2plus.root_for("primary", digest)
    dso2.guard_tree(root)
    plan = archive.read(root / "plan.json")
    saved = archive.read(root / "shareable.json")
    result = saved.get("result") or {}
    binding = canonical_sha256(plan)
    if (plan.get("version") != e2plus.VERSION or plan.get("mode") != "primary" or plan.get("readiness_sha256") != digest
            or saved.get("binding_sha256") != binding or saved.get("result_sha256") != canonical_sha256(result)
            or result.get("plan_sha256") != binding or result.get("status") != "completed"
            or result.get("step") != training.PRIMARY_STEP or result.get("arms") != list(ARMS)
            or type(result.get("primary_gate_pass")) is not bool):
        raise ValueError("Step 346 requires the complete, bound primary Step-200 evaluation")
    if plan["arms"] != identities:
        raise ValueError("Step-200 adapters differ from the primary evaluation plan")
    runs = {}
    for arm in ARMS:
        run = runs[arm] = read_arm(root, plan, arm, configs[arm], cohorts)
        reported = result["arms_report"][arm]
        if (reported["development_generation"] != run["metrics"] or reported["calibration"] != run["calibration"]
                or reported["coding"] != run["coding"]):
            raise ValueError("the primary report differs from its verified Step-200 artifacts")
        run["patch"] = reported["patch"]
    replay = {arm: {"generated": r["generated"], "ranking": r["rows"], "calibration": r["calibration"],
                    "patch": r["patch"], "coding": r["coding"]} for arm, r in runs.items()}
    if e2plus.report(plan, cohorts, replay, audited_views) != result:
        raise ValueError("the primary Step-200 result does not reproduce from its verified artifacts")
    return {"plan": plan, "result": result, "runs": runs, "plan_sha256": binding,
            "shareable_sha256": archive.digest(root / "shareable.json")}


def historical_e2(cohorts):
    """The original E2 Step-200 scores, validation calibration and calibrated generation (CPU, read-only)."""
    print("E2+ Step 346: verifying the historical E2 Step-200 reference", flush=True)
    try:
        work = g0.inputs()
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        raise ValueError(f"the historical E2 Step-200 reference is unavailable or changed: {detail}") from exc
    for split, cohort in cohorts.items():
        old = work["cohorts"][split]
        if ([c["case_id"] for c in old.cases] != [c["case_id"] for c in cohort.cases]
                or (old.source_sha256, case_set_sha256(old.cases)) != (cohort.source_sha256, case_set_sha256(cohort.cases))):
            raise ValueError("historical E2 cohorts differ from the E2+ evaluation cohorts")
    e2 = g0.load_train_config(g0.E2_CONFIG)
    calibration = g0.calibration_inputs(e2, work["e2_identity"], compare.reference_file(g0.SEED, "validation", e2.run_name))
    binding, generated = work["binding"]["historical_e2"], work["e2_generation"]
    if (calibration["calibration_sha256"] != binding["calibration_sha256"]
            or generated["generation"].get("finding_logit_bias", 0.0) != calibration["bias"]):
        raise ValueError("historical E2 calibration differs from its calibrated generation")
    run = {"rows": {split: work["reference"][split]["rows"] for split in cohorts}, "generated": generated,
           "metrics": generated["metrics"],
           "calibration": {"bias": calibration["bias"], "validation_choice": calibration["calibration"]["chosen"],
                           "cap": calibration["calibration"]["max_fpr"]}}
    return {"run": run, "base": work["base"], "config": e2,
            "binding": {**binding, "run_name": e2.run_name, "seed": g0.SEED, "step": g0.STEP,
                        "decoding": runner.decoding_policy(generated["generation"])}}


# --------------------------------------------------------------------------------------------
# Optimizer exposure by supervised decision (CPU, from the frozen views and the E2 epoch order)
# --------------------------------------------------------------------------------------------


def _decision(example):
    if example["task"] != "detection":
        return "patch"
    return json.loads(example["messages"][-1]["content"])["decision"]


def decision_exposure(train, step, *, seed, accumulation):
    """Examples seen by `step`, by slot scope, task and supervised decision (mirrors `exposure_at_step`)."""
    from sentinel.train.data import batches

    rows = [SimpleNamespace(record_id=x["record_id"], task=x["task"], decision=_decision(x)) for x in train]
    if not rows or step < 1:
        raise ValueError("exposure requires a nonempty view and a positive checkpoint step")
    remaining, counts = step, Counter()
    for epoch in range(math.ceil(step / math.ceil(len(rows) / accumulation))):
        observed = batches(rows, 1, epoch, seed)[:remaining * accumulation]
        for (row,) in observed:
            scope = "extra_slot" if row.record_id.startswith("e2plus-slot-") else "original_slot"
            counts[f"{scope}/{row.task}/{row.decision}"] += 1
        remaining -= math.ceil(len(observed) / accumulation)
    if remaining:
        raise ValueError("unable to reproduce the optimizer exposure")
    return dict(sorted(counts.items()))


def _exposure_summary(counts, train, step, accumulation):
    detection = Counter()
    for key, n in counts.items():
        _, task, decision = key.split("/")
        if task == "detection":
            detection[decision] += n
    total = sum(detection.values())
    per_epoch = math.ceil(len(train) / accumulation)
    return {"step": step, "examples_per_epoch": len(train), "steps_per_epoch": per_epoch,
            "epochs": round(step / per_epoch, 4), "examples": counts,
            "detection_decisions": dict(sorted(detection.items())),
            "detection_decision_share": {d: round(n / total, 4) for d, n in sorted(detection.items())}}


def exposure(views, receipt, configs, historical):
    """What each checkpoint was trained on by its step; E2+ counts are checked against the audited receipt."""
    result = {}
    for cfg in (*configs.values(), historical["config"]):
        if (cfg.training.micro_batch_size, cfg.training.gradient_accumulation_steps) != (1, 16):
            raise ValueError("exposure reconstruction requires micro-batch 1 and accumulation 16")
    e2 = historical["config"]
    base = historical["base"].train
    result["historical_e2_step200"] = _exposure_summary(
        decision_exposure(base, g0.STEP, seed=e2.training.seed, accumulation=16), base, g0.STEP, 16)
    for arm in ARMS:
        train = views["control" if arm == "control" else "data"].train
        audited = receipt["plan"]["views"]["control" if arm == "control" else "data"]["checkpoint_exposure"]
        for step in (training.PRIMARY_STEP, STEP):
            counts = decision_exposure(train, step, seed=configs[arm].training.seed, accumulation=16)
            by_task = Counter()
            for key, n in counts.items():
                by_task[key.rsplit("/", 1)[0]] += n
            if dict(by_task) != {k: v["examples"] for k, v in audited[str(step)].items()}:
                raise ValueError("decision exposure differs from the CPU-audited optimizer exposure")
            result[f"{arm}_step{step}"] = _exposure_summary(counts, train, step, 16)
    result["method"] = ("E2 epoch order (seed, epoch, task, record ID); E2+ counts equal the frozen receipt's audited "
                        "exposure; historical E2 is reconstructed from its committed configuration")
    return result


# --------------------------------------------------------------------------------------------
# Diagnostics (decision scores and generated replies)
# --------------------------------------------------------------------------------------------


def _margin(row):
    """The operational finding margin: finding against the stronger competing decision."""
    lp = row["logprob"]
    return lp["finding"] - max(lp["no_finding"], lp["abstain"])


def _quantiles(values):
    if not values:
        return None
    values = sorted(values)

    def at(p):
        x = p * (len(values) - 1)
        low, high = math.floor(x), math.ceil(x)
        return values[low] + (values[high] - values[low]) * (x - low)

    return {"n": len(values), "mean": round(sum(values) / len(values), 4),
            **{name: round(at(p), 4) for name, p in (("min", 0), ("p10", .1), ("p25", .25), ("median", .5),
                                                     ("p75", .75), ("p90", .9), ("max", 1))}}


def _rates(rows, bias):
    """Unrounded score-implied recall and FPR when `bias` is added to the finding log-probability."""
    positives = [r for r in rows if r["expected"] == "finding"]
    negatives = [r for r in rows if r["expected"] == "no_finding"]
    if not positives or not negatives:
        raise ValueError("score-implied rates require both binary classes")
    return (sum(scores.with_bias(r, bias) == "finding" for r in positives) / len(positives),
            sum(scores.with_bias(r, bias) == "finding" for r in negatives) / len(negatives))


def _point(rows, bias):
    m = scores.decision_metrics([{**r, "biased": scores.with_bias(r, bias)} for r in rows], key="biased")
    return {"bias": round(bias, 4),
            **{k: m[k] for k in ("recall", "false_positive_rate", "precision", "decision_accuracy", "abstention_recall")}}


def _confusion(pairs):
    return {f"{a}->{b}": n for (a, b), n in sorted(Counter(pairs).items())}


def _losses(pairs):
    """`pairs` are (expected, predicted); where missed findings go, and how often abstain is chosen."""
    findings = [p for e, p in pairs if e == "finding"]
    share = (lambda n: round(n / len(findings), 4)) if findings else (lambda _: None)
    return {"cases": len(pairs), "abstain_rate": round(sum(p == "abstain" for _, p in pairs) / len(pairs), 4),
            "finding_to_abstain": share(findings.count("abstain")),
            "finding_to_no_finding": share(findings.count("no_finding")),
            "finding_to_invalid": share(sum(p not in scores.DECISIONS for p in findings)),
            "confusion": _confusion(pairs)}


def score_distribution(rows):
    result = {}
    for label in scores.DECISIONS:
        group = [r for r in rows if r["expected"] == label]
        result[label] = {
            "cases": len(group),
            "operational_margin": _quantiles([_margin(r) for r in group]),
            "finding_minus_no_finding": _quantiles([scores.finding_score(r) for r in group]),
            "mean_decision_probability": {d: round(sum(math.exp(r["logprob"][d]) for r in group) / len(group), 4)
                                          for d in scores.DECISIONS} if group else None}
    return result


def threshold_sensitivity(validation, development, bias):
    caps = {}
    for cap in VALIDATION_CAPS:
        chosen = scores.best_bias(validation, cap)
        caps[f"{cap:.2f}"] = None if chosen is None else {
            "bias": chosen["bias"], "validation": _point(validation, chosen["bias"]),
            "development_exploratory": _point(development, chosen["bias"])}
    return {"selected_on": "validation only", "calibrated_bias": bias, "by_validation_fpr_cap": caps,
            "around_calibrated_bias": [{"offset": d, "validation": _point(validation, bias + d),
                                        "development_exploratory": _point(development, bias + d)}
                                       for d in BIAS_OFFSETS]}


def ranking(rows, cohort):
    summary = compare.summaries(rows, cohort.cases)
    positives = [r for r in rows if r["expected"] == "finding"]
    negatives = [r for r in rows if r["expected"] == "no_finding"]
    return {**{k: summary[k] for k in ("cross_pair_auc", "matched_pair_auc", "strict_ordering", "strict_wins", "pairs")},
            "binary_auc_operational_margin": scores.roc_auc([_margin(r) for r in positives], [_margin(r) for r in negatives]),
            "binary_auc_finding_minus_no_finding": scores.roc_auc([scores.finding_score(r) for r in positives],
                                                                  [scores.finding_score(r) for r in negatives])}


def generation_agreement(rows, bias, generated):
    """Teacher-forced decision at the calibrated bias versus the generated reply's parsed decision."""
    implied = {r["case_id"]: scores.with_bias(r, bias) for r in rows}
    pairs = [(implied[p["case_id"]], p["prediction"]["decision"]) for p in generated["predictions"]]
    recall, fpr = _rates(rows, bias)
    return {"cases": len(pairs), "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4),
            "score_implied_to_generated": _confusion(pairs),
            "score_implied": {"recall": round(recall, 4), "false_positive_rate": round(fpr, 4)},
            "generated": {k: generated["metrics"][k] for k in ("recall", "false_positive_rate", "invalid_rate")},
            "prefix_greedy_share": round(sum(r["prefix_greedy"] for r in rows) / len(rows), 4),
            "greedy_in_decisions_share": round(sum(r["greedy_in_decisions"] for r in rows) / len(rows), 4)}


def checkpoint_diagnostics(run, cohorts, reference_fpr):
    bias = run["calibration"]["bias"]
    validation, development = run["rows"]["validation"], run["rows"]["development"]
    generated = run["generated"]
    metrics = run["metrics"]
    targets = sorted({*FPR_TARGETS, round(reference_fpr, 4)})
    return {
        "score_distributions": {split: score_distribution(rows) for split, rows in run["rows"].items()},
        "abstention": {**{f"{split}_scores": {"argmax": _losses([(r["expected"], scores.with_bias(r, 0.0)) for r in rows]),
                                              "calibrated": _losses([(r["expected"], scores.with_bias(r, bias)) for r in rows])}
                          for split, rows in run["rows"].items()},
                       "development_generated": _losses([(p["expected_decision"], p["prediction"]["decision"])
                                                         for p in generated["predictions"]])},
        "validation_threshold_sensitivity": threshold_sensitivity(validation, development, bias),
        "validation_to_development": {
            "validation_score_implied": _point(validation, bias), "development_score_implied": _point(development, bias),
            "development_generated": {k: metrics[k] for k in ("recall", "false_positive_rate", "precision")}},
        "recall_at_matched_fpr": {split: {f"{t:.4f}": round(e2plus.recall_at_fpr(rows, t), 4) for t in targets}
                                  for split, rows in run["rows"].items()},
        "ranking": {split: ranking(rows, cohorts[split]) for split, rows in run["rows"].items()},
        "score_implied_vs_generated": generation_agreement(development, bias, generated),
    }


def headline(run, cohorts):
    m = run["metrics"]
    return {"development_generation": {"accuracy": m["decision_accuracy"], "precision": m["precision"],
                                       "recall": m["recall"], "false_positive_rate": m["false_positive_rate"],
                                       "strict_recall": m["strict_recall"], "invalid_rate": m["invalid_rate"],
                                       "explicit_abstention_recall": m["explicit_abstention_recall"],
                                       "over_abstention_rate": m["over_abstention_rate"]},
            "cross_pair_auc": {split: compare.summaries(rows, cohorts[split].cases)["cross_pair_auc"]
                               for split, rows in run["rows"].items()},
            "recall_at_fpr_0.15": {split: round(e2plus.recall_at_fpr(rows, e2plus.FPR_CAP), 4)
                                   for split, rows in run["rows"].items()},
            "calibration": run["calibration"], "patch": run.get("patch"), "coding": run.get("coding")}


def compare_runs(cohorts, reference, comparison):
    ranked = {}
    for split, cohort in cohorts.items():
        r = e2plus._ranking(cohort, reference["rows"][split], comparison["rows"][split])
        r["reference"], r["comparison"] = r.pop("control"), r.pop("candidate")
        matched = r["recall_at_exact_matched_fpr"]
        matched["reference"], matched["comparison"] = matched.pop("control"), matched.pop("candidate")
        ranked[split] = r
    return {"generation_development_paired": e2plus._paired(cohorts["development"].cases, reference["generated"],
                                                            comparison["generated"]),
            "ranking_uncalibrated": ranked}


def decomposition(reference, comparison):
    """Exact additive split of the Development generated-recall difference (exploratory, label-dependent).

    generation_and_parsing: generated recall minus teacher-forced score-implied recall at the same validation
    bias, relative to the reference. operating_point: recall moved by where each validation-chosen bias lands
    on Development, measured against recall at the reference's score-implied Development FPR.
    ranking_at_matched_fpr: recall difference at that same FPR (interpolated tie-grouped ROC).
    """
    target = _rates(reference["rows"]["development"], reference["calibration"]["bias"])[1]
    parts = {}
    for name, run in (("reference", reference), ("comparison", comparison)):
        rows = run["rows"]["development"]
        recall, fpr = _rates(rows, run["calibration"]["bias"])
        parts[name] = {"generated_recall": run["metrics"]["recall"],
                       "generated_fpr": run["metrics"]["false_positive_rate"],
                       "score_implied_recall": recall, "score_implied_fpr": fpr,
                       "recall_at_reference_score_fpr": e2plus.recall_at_fpr(rows, target)}
    r, c = parts["reference"], parts["comparison"]
    components = {
        "generation_and_parsing": (c["generated_recall"] - c["score_implied_recall"])
                                  - (r["generated_recall"] - r["score_implied_recall"]),
        "operating_point": (c["score_implied_recall"] - c["recall_at_reference_score_fpr"])
                           - (r["score_implied_recall"] - r["recall_at_reference_score_fpr"]),
        "ranking_at_matched_fpr": c["recall_at_reference_score_fpr"] - r["recall_at_reference_score_fpr"],
    }
    total = c["generated_recall"] - r["generated_recall"]
    if not math.isclose(sum(components.values()), total, abs_tol=1e-9):
        raise ValueError("recall decomposition is not additive")
    return {"matched_development_fpr": round(target, 4), "total_generated_recall_delta": round(total, 4),
            "components": {k: round(v, 4) for k, v in components.items()},
            "largest_component": max(components, key=lambda k: abs(components[k])),
            "parts": {name: {k: round(v, 4) for k, v in p.items()} for name, p in parts.items()},
            "exploratory": True}


def recall_regression(plan, runs, diagnostics, historical, exposures):
    e2 = runs["historical_e2_step200"]
    names = [name for name in CHECKPOINTS[1:] if name in runs]
    return {
        "question": "Why is E2+ Control Step-200 generated Development recall below historical E2 Step 200?",
        "decomposition_versus_historical_e2": {name: decomposition(e2, runs[name]) for name in names},
        "generation_settings": {
            "historical_e2": {"kv_cache_enabled": historical["binding"]["cache_enabled"],
                              "stop_ids": historical["binding"]["effective_stop_ids"],
                              "decoding": historical["binding"]["decoding"]},
            "e2plus": {"runtime": plan["runtime"], "stop_ids": plan["tokenizer"]["stop_ids"], "decoding": plan["decoding"]},
            "score_implied_vs_generated_agreement": {name: diagnostics[name]["score_implied_vs_generated"]["agreement"]
                                                     for name in ("historical_e2_step200", *names)}},
        "calibration_transfer": {name: diagnostics[name]["validation_to_development"]
                                 for name in ("historical_e2_step200", *names)},
        "exposure_detection_decision_share": {name: exposures[name]["detection_decision_share"]
                                              for name in ("historical_e2_step200", *names) if name in exposures},
        "reading_guide": [
            "generation_and_parsing near zero: KV-cache, stop-token and parser differences do not explain the gap.",
            "operating_point: recall moved because the validation-chosen bias lands at a lower or higher "
            "Development FPR than the reference's; compare calibration_transfer.",
            "ranking_at_matched_fpr: recall difference at the same Development FPR; with similar AUC this is small.",
            "Data exposure is not separately identifiable with one seed; a uniform shift of all score distributions "
            "together with different decision exposure shares points to a prior shift, not ranking loss.",
        ],
    }


def report(plan, cohorts, primary, historical, exposures, final=None):
    runs = {"historical_e2_step200": historical["run"], "control_step200": primary["runs"]["control"],
            "data_step200": primary["runs"]["data"]}
    if final is not None:
        runs.update(control_step346=final["control"], data_step346=final["data"])
    order = [name for name in CHECKPOINTS if name in runs]
    reference_fpr = historical["run"]["metrics"]["false_positive_rate"]
    diagnostics = {name: checkpoint_diagnostics(runs[name], cohorts, reference_fpr) for name in order}
    e2 = runs["historical_e2_step200"]
    comparisons = {"versus_historical_e2_step200": {name: compare_runs(cohorts, e2, runs[name]) for name in order[1:]}}
    if final is not None:
        comparisons["step346_versus_step200"] = {arm: compare_runs(cohorts, runs[f"{arm}_step200"], runs[f"{arm}_step346"])
                                                 for arm in ARMS}
        comparisons["data_versus_control_step346_no_gates"] = compare_runs(cohorts, runs["control_step346"],
                                                                           runs["data_step346"])
    gate = primary["result"]
    return {
        "status": "completed" if final is not None else "step200-diagnostics",
        "protocol": VERSION, "classification": "exploratory", "readiness_sha256": plan["readiness_sha256"],
        "plan_sha256": canonical_sha256(plan),
        "git": {"training_and_readiness": plan["training_git"]["commit"], "step200_evaluation": primary["plan"]["git"]["commit"],
                "this_evaluation": plan["git"]["commit"]},
        "packages_identical_to_step200": plan["step200"]["packages_identical"],
        "primary_endpoint": {"step": training.PRIMARY_STEP, "primary_gate_pass": gate["primary_gate_pass"],
                             "gate_checks": gate["gate_checks"], "plan_sha256": primary["plan_sha256"],
                             "shareable_sha256": primary["shareable_sha256"], "unchanged_by_this_protocol": True},
        "authorizes": {"replaces_primary_gate": False, "objective_training_arm": False,
                       "deployment_threshold_from_development": False},
        "checkpoints": {name: headline(runs[name], cohorts) for name in order},
        "diagnostics": diagnostics, "comparisons": comparisons,
        "control_recall_regression": recall_regression(plan, runs, diagnostics, historical, exposures),
        "exposure": exposures, "notes": NOTES,
    }


# --------------------------------------------------------------------------------------------
# Plan, GPU work and CLI
# --------------------------------------------------------------------------------------------


def inputs(path, digest, budget):
    views, receipt, evaluation_git = training.load_frozen_for_evaluation(path, digest)
    if receipt.get("version") != training.AUTHORED_VERSION:
        raise ValueError("the Step-346 evaluation covers only the authored-v2 matched control and data runs")
    configs, adapters, final, step200 = {}, {}, {}, {}
    for arm in ARMS:
        config = configs[arm] = training.config_for(arm, authored=True)
        data = training.bound_arm(arm, views, receipt, digest)
        bound = {"training_config_sha256": config.sha256, "data_sha256": views["control" if arm == "control" else "data"].sha256}
        _, identity = e2plus.candidate_checkpoint(config, data, receipt)
        adapters[arm], last = e2plus.candidate_checkpoint(config, data, receipt, step=STEP)
        step200[arm], final[arm] = {**identity, **bound}, {**last, **bound}
    if len({v["weights_sha256"] for v in (*final.values(), *step200.values())}) != 4:
        raise ValueError("the Step-200 and Step-346 checkpoints must be four different weight files")
    bundle = views["control"].verified_records
    cohorts = {split: compare.read_cohort(bundle, split) for split in compare.SPLIT_COUNTS}
    patches = g0.development_patches(cohorts["development"], bundle.manifest)
    coding = CodingV1()
    tokenizer, tokens = g1_compatibility.load_tokenizer(
        safe_local_path(Path(receipt["local_inputs"]["tokenizer_dir"])), offline=True)
    lengths = g0.audit_inference(tokenizer, tokens, {"cohorts": cohorts, "patches": patches, "coding": coding},
                                 versions=(PROMPT_VERSION,))
    shared = {
        "seed": configs["control"].training.seed,
        "cohorts": {name: {"content_sha256": case_set_sha256(c.cases), "source_sha256": c.source_sha256,
                           "count": len(c.cases)} for name, c in cohorts.items()},
        "patch": {"content_sha256": case_set_sha256(patches), "count": len(patches), "max_tokens": g0.PATCH_TOKENS},
        "coding": {"tasks_sha256": tasks_sha256(coding.tasks), "count": len(coding.tasks),
                   "contract_sha256": coding_contract_sha256(coding.executor.describe()), "max_tokens": g0.ANSWER_TOKENS},
        "prompt_version": PROMPT_VERSION, "runtime": e2plus.RUNTIME.as_dict(),
        "decoding": GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS).as_dict(),
        "tokenizer": tokens, "prompt_limits": lengths, "validation_only_calibration_cap": e2plus.FPR_CAP,
    }
    primary = verified_primary(digest, cohorts, configs, step200, receipt["plan"]["views"])
    if any(primary["plan"][key] != value for key, value in shared.items()):
        raise ValueError("Step-346 cohorts, prompts, runtime or calibration differ from the primary Step-200 evaluation")
    historical = historical_e2(cohorts)
    exposures = exposure(views, receipt, configs, historical)
    packages = package_versions()
    plan = {
        "version": VERSION, "mode": MODE, "classification": "exploratory", "readiness_sha256": digest,
        # `git` is this evaluation's code commit, as in the primary plan; the frozen readiness commit is
        # also the commit of every training invocation (checked against each run.json).
        "git": evaluation_git, "training_git": receipt["git"], "step": STEP, "primary_step": training.PRIMARY_STEP,
        "arms": final, **shared, "packages": packages,
        "step200": {"plan_sha256": primary["plan_sha256"], "shareable_sha256": primary["shareable_sha256"],
                    "arms": step200, "evaluation_git": primary["plan"]["git"],
                    "packages_identical": primary["plan"]["packages"] == packages},
        "historical_e2": historical["binding"], "budget": budget,
        "diagnostic_constants": {"fpr_targets": FPR_TARGETS, "validation_caps": VALIDATION_CAPS,
                                 "bias_offsets": BIAS_OFFSETS},
        "authorizes": {"replaces_primary_gate": False, "objective_training_arm": False},
    }
    return plan, configs, adapters, cohorts, patches, coding, primary, historical, exposures


def _work(args, root, budget):
    plan, configs, adapters, cohorts, patches, coding, primary, historical, exposures = inputs(
        args.readiness, args.readiness_sha256, budget)
    coding.preflight()
    e2plus._publish(root / "plan.json", plan)
    binding = canonical_sha256(plan)
    if args.stage == "preflight":
        diagnostics = report(plan, cohorts, primary, historical, exposures)
        e2plus._publish(root / "step200-diagnostics.json", {"binding_sha256": binding, "result": diagnostics,
                                                            "result_sha256": canonical_sha256(diagnostics)})
        print(json.dumps({"status": "CPU Step-346 plan verified", "plan_sha256": binding,
                          "training_git": plan["training_git"]["commit"], "evaluation_git": plan["git"]["commit"],
                          "step200_diagnostics": str(root / "step200-diagnostics.json"),
                          "packages_identical_to_step200": plan["step200"]["packages_identical"],
                          "software_budget": budget}, sort_keys=True))
        return
    stop = StopController()
    runs = {}
    deadline = args.started + args.seconds
    with stop.signals(print):
        for arm in ARMS:
            if stop.reason or time.monotonic() >= deadline:
                raise EvaluationIncomplete(stop.reason or "E2+ Step-346 shared time budget", len(runs), len(ARMS), str(root))
            runs[arm] = e2plus._evaluation_arm(root, plan, arm, configs[arm], adapters[arm], cohorts, patches, coding,
                                               stop, deadline)
            g0.release_gpu()
    final = {arm: {**read_arm(root, plan, arm, configs[arm], cohorts), "patch": runs[arm]["patch"]} for arm in ARMS}
    result = report(plan, cohorts, primary, historical, exposures, final)
    e2plus._publish(root / "shareable.json", {"binding_sha256": binding, "result": result,
                                              "result_sha256": canonical_sha256(result)})
    print(f"E2+ Step-346 evaluation complete: {root / 'shareable.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "evaluate", "_worker"))
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--readiness-sha256", required=True)
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--max-hours", type=float, default=e2plus.CEILING_HOURS)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    try:
        cap = args.hourly_usd * args.max_hours if args.max_usd is None else args.max_usd
        budget = e2plus._limits(args.hourly_usd, args.max_hours, cap)
        root = root_for(args.readiness_sha256)
        if args.stage == "preflight":
            _work(args, root, budget)
            return 0
        if os.environ.get(APPROVAL) != "1":
            raise ValueError(f"the exploratory Step-346 evaluation requires its own GPU approval ({APPROVAL}=1)")
        if args.stage == "evaluate":
            dso2.guard_tree(root)
            if not (root / "plan.json").is_file():
                raise ValueError("run the separate Step-346 CPU preflight before GPU execution")
            plan = archive.read(root / "plan.json")
            if plan.get("budget") != budget or plan.get("readiness_sha256") != args.readiness_sha256:
                raise ValueError("evaluation budget or readiness differs from the verified CPU plan")
            if (root / "shareable.json").is_file():
                complete = archive.read(root / "shareable.json")
                if (complete.get("binding_sha256") != canonical_sha256(plan)
                        or complete.get("result_sha256") != canonical_sha256(complete.get("result"))):
                    raise ValueError("saved report does not match the immutable plan")
                print(f"E2+ Step-346 evaluation already complete: {root / 'shareable.json'}")
                return 0
            with locked_budget(root, cap, args.hourly_usd, args.max_hours, 60) as ledger:
                command = [sys.executable, "-B", "-m", "sentinel.eval.e2plus_step346", "_worker",
                           "--readiness", str(args.readiness), "--readiness-sha256", args.readiness_sha256,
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
        parser.exit(2, f"E2+ Step-346 evaluation refused: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
