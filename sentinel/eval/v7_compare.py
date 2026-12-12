"""CPU-only, prospective matched v7 comparison; never an automatic advancement decision.

CLI cases are reconstructed through the original governed v6 loader. Generated
metrics are recomputed from parsed answers, never copied from artifact summaries.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel.eval.backends import GenerationSettings, RuntimeSettings
from sentinel.eval.compare import comparability
from sentinel.eval.g1_compare import Cohort, complete_pairs, interval, read_cohort, summaries, SPLIT_COUNTS
from sentinel.eval.io import case_set_sha256, validate_cases, validate_predictions
from sentinel.eval.metrics import score
from sentinel.eval.metrics import SCORER_VERSION
from sentinel.eval.parse import parse_model_output
from sentinel.eval.parse import PARSER_VERSION
from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
from sentinel.eval.runner import load_artifact, reportability_blockers
from sentinel.eval.v7_contract import VERSION, calibration_contract, settings, validate_training
from sentinel.garden import g1_regions
from sentinel.garden.supervision import canonical_sha256


def _training(artifact: dict[str, Any]) -> dict[str, Any]:
    return artifact["model"]["adapter"]["training_run"]


def readiness(control: dict[str, Any], candidate: dict[str, Any], cohort: Cohort) -> None:
    """Refuse unmatched experiments before computing any scientific delta."""
    problems, _ = comparability(control, candidate)
    if problems:
        raise ValueError("unmatched evaluation contracts: " + "; ".join(problems))
    expected_labels = {"development": {"finding": 113, "no_finding": 99, "abstain": 27},
                       "validation": {"finding": 70, "no_finding": 58, "abstain": 18}}
    if (cohort.name not in expected_labels or Counter(c["expected_decision"] for c in cohort.cases) != expected_labels[cohort.name]
            or len(complete_pairs(cohort.cases)) != SPLIT_COUNTS[cohort.name][1]):
        raise ValueError("semantic comparison requires every original case, label and complete pair")
    training = [_training(a) for a in (control, candidate)]
    from sentinel.train.semantic import _semantic_configs
    configs = _semantic_configs()
    for arm, artifact, meta in zip(("control", "candidate"), (control, candidate), training):
        validate_training(meta)
        settings(meta, GenerationSettings(**artifact["generation"]),
                 RuntimeSettings(**{k: artifact["runtime"][k] for k in ("device", "dtype", "quantization", "kv_cache")}))
        if not artifact["reportable"] or reportability_blockers(artifact, True):
            raise ValueError(f"{arm} is not a verified reportable model evaluation")
        layer = meta["supervision_layer"]
        if layer["arm"] != arm or layer["base_data_sha256"] != g1_regions.BASE_DATA_SHA256 or layer["manifest_sha256"] != g1_regions.BASE_MANIFEST_SHA256:
            raise ValueError("v7 requires the original frozen base and ordered control/candidate arms")
        contract = meta["semantic_evaluation"]
        if artifact["contract"] != {"prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(PROMPT_VERSION),
                                    "parser_version": PARSER_VERSION, "scorer_version": SCORER_VERSION}:
            raise ValueError("semantic evaluation does not use the frozen current prompt/parser/scorer")
        if contract["config_sha256"] != configs[arm].sha256 or contract["protocol_sha256"] != configs[arm].data.semantic_protocol_sha256:
            raise ValueError("semantic comparison differs from the frozen arm configuration/protocol")
        if (meta["base_model"] != configs[arm].model_id or meta["base_revision"] != configs[arm].revision
                or artifact["model"]["id"] != configs[arm].model_id or artifact["model"]["revision"] != configs[arm].revision):
            raise ValueError("semantic comparison foundation differs from the pinned arm configuration")
        if meta["checkpoint_step"] != contract["primary_step"]:
            raise ValueError("primary v7 comparison requires each predeclared two-epoch endpoint")
        if artifact["cases"]["sha256"] != case_set_sha256(cohort.cases):
            raise ValueError("evaluation does not cover the exact verified original cases")
        if cohort.name == "validation" and (contract["validation_cases_sha256"] != case_set_sha256(cohort.cases)
                                              or contract["validation_source_sha256"] != cohort.source_sha256):
            raise ValueError("validation provenance differs from the frozen original export")
    a, b = training
    for key in ("base_model", "base_revision", "objective", "decision_token_ids", "readiness_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"matched semantic {key} differs")
    for key in ("base_data_sha256", "manifest_sha256", "sidecar_sha256", "review_sha256", "cohort_sha256", "cohort_manifest"):
        if a["supervision_layer"][key] != b["supervision_layer"][key]:
            raise ValueError(f"matched semantic {key} differs")
    for key in ("version", "protocol_sha256", "primary_step", "validation_source_sha256", "validation_cases_sha256", "validation_rows_sha256", "validation_score_rows_sha256", "validation_count"):
        if a["semantic_evaluation"][key] != b["semantic_evaluation"][key]:
            raise ValueError(f"matched semantic evaluation {key} differs")
    if bool(control.get("calibration")) != bool(candidate.get("calibration")):
        raise ValueError("compare both uncalibrated or both independently calibrated arms")
    if control["git"]["commit"] != candidate["git"]["commit"]:
        raise ValueError("matched semantic evaluations must use the same clean evaluation code")
    for key in ("device", "dtype", "quantization", "loaded_dtype", "effective_generation_config", "gpu_name", "cuda_version",
                "torch_version", "transformers_version", "fla_kernels", "causal_conv1d_kernels", "kv_cache", "kernel_implementations"):
        if control["runtime"].get(key) != candidate["runtime"].get(key):
            raise ValueError(f"matched semantic runtime {key} differs")
    packages = [(a.get("execution") or {}).get("fingerprint", {}).get("packages") for a in (control, candidate)]
    if packages[0] != packages[1]:
        raise ValueError("matched semantic package versions differ")


def parsed_predictions(artifact: dict[str, Any], cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = artifact["predictions"]
    index = {r["case_id"]: r for r in rows}
    if len(index) != len(rows) or set(index) != {c["case_id"] for c in cases}:
        raise ValueError("generated outputs have missing, duplicated or unknown cases")
    predictions = []
    for case in cases:
        row = index[case["case_id"]]
        if row["expected_decision"] != case["expected_decision"]:
            raise ValueError("generated output labels differ from the governed cases")
        status = row.get("generation_status")
        if not isinstance(status, dict) or type(status.get("stopped")) is not bool:
            raise ValueError("semantic generated output lacks native-stop provenance")
        tokens = row.get("generated_tokens")
        if (type(tokens) is not int or not 1 <= tokens <= 1024
                or status.get("budget_exhausted") is not (not status["stopped"] and tokens == 1024)
                or type(row.get("prompt_tokens")) is not int or row["prompt_tokens"] < 1):
            raise ValueError("semantic generation token accounting exceeds or contradicts its frozen budget")
        parsed = parse_model_output(row["output"], case)
        if parsed.prediction != row["prediction"] or parsed.evidence != row.get("evidence"):
            raise ValueError("stored semantic prediction differs from its reparsed generated answer")
        predictions.append(parsed.prediction)
    validate_predictions(predictions)
    if score(cases, predictions).as_dict() != artifact["metrics"]:
        raise ValueError("recorded generated metrics differ from recomputed original-case metrics")
    return predictions


def generated_comparison(cases: list[dict[str, Any]], control: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired case/cluster intervals for the prespecified generated decision endpoints."""
    metrics = [score(cases, predictions).as_dict() for predictions in (control, candidate)]
    per_case = [{p["case_id"]: score([case], [p]).as_dict() for case, p in zip(cases, predictions, strict=True)}
                for predictions in (control, candidate)]
    fixed_denominators = {"recall": "finding", "strict_recall": "finding", "false_positive_rate": "no_finding",
                          "explicit_abstention_recall": "abstain", "abstention_case_finding_rate": "abstain",
                          "invalid_rate": None, "decision_accuracy": None}
    uncertainty = {}
    for metric, expected in fixed_denominators.items():
        differences, repositories = [], defaultdict(list)
        for case in cases:
            if expected is not None and case["expected_decision"] != expected:
                continue
            rid = case["case_id"]
            delta = per_case[1][rid][metric] - per_case[0][rid][metric]
            differences.append([delta])
            repositories[case["provenance"]["upstream"]["repository"].lower()].append(delta)
        uncertainty[metric] = {"paired_95_ci": interval([differences]) if differences else None,
                               "repository_cluster_95_ci": interval([list(repositories.values())]) if differences else None,
                               "denominator": len(differences), "repositories": len(repositories)}
    pair_uncertainty = {}
    for metric, strict in (("pair_accuracy", False), ("strict_pair_accuracy", True)):
        differences, repositories = [], defaultdict(list)
        indexes = [{p["case_id"]: p for p in predictions} for predictions in (control, candidate)]
        for positive, negative in complete_pairs(cases):
            correct = []
            for n, index in enumerate(indexes):
                hit = bool(per_case[n][positive["case_id"]]["strict_recall"]) if strict else index[positive["case_id"]]["decision"] == "finding"
                correct.append(int(hit and index[negative["case_id"]]["decision"] == "no_finding"))
            delta = correct[1] - correct[0]
            differences.append([delta])
            repositories[positive["provenance"]["upstream"]["repository"].lower()].append(delta)
        pair_uncertainty[metric] = {"paired_95_ci": interval([differences]) if differences else None,
                                    "repository_cluster_95_ci": interval([list(repositories.values())]) if differences else None,
                                    "pairs": len(differences)}
    for metric in metrics:
        metric["conditional_strict_recall"] = (metric["strict_recall"] * metric["positive_cases"] / metric["true_positive"]
                                                 if metric["true_positive"] else None)
    return {"control": metrics[0], "candidate": metrics[1],
            "delta": {k: metrics[1][k] - v for k, v in metrics[0].items()
                      if isinstance(v, (int, float)) and isinstance(metrics[1][k], (int, float))},
            "uncertainty": {**uncertainty, **pair_uncertainty},
            "confusion": {arm: {f"{e}->{p}": sum(c["expected_decision"] == e and r["decision"] == p for c, r in zip(cases, predictions, strict=True))
                                for e in ("finding", "no_finding", "abstain") for p in ("finding", "no_finding", "abstain", "invalid")}
                          for arm, predictions in (("control", control), ("candidate", candidate))}}


def _scores(document: dict[str, Any], artifact: dict[str, Any], cohort: Cohort) -> list[dict[str, Any]]:
    if (document.get("scores_version") != "1"
            or document.get("semantic_contract") != calibration_contract(artifact["model"]["adapter"])
            or document["cases"].get("case_set_sha256") != case_set_sha256(cohort.cases)
            or document.get("decision_token_ids") != _training(artifact)["decision_token_ids"]
            or document["model"].get("id") != artifact["model"]["id"]
            or document["model"].get("revision") != artifact["model"]["revision"]
            or (document["model"].get("adapter") or {}).get("adapter_model_sha256") != artifact["model"]["adapter"]["weights_sha256"]
            or not ((document["model"].get("adapter") or {}).get("verification") or {}).get("ok")
            or (document.get("backend") or {}).get("resolved_revision") != artifact["model"]["revision"]
            or (document.get("backend") or {}).get("loaded_dtype") != "bfloat16"
            or (document.get("git") or {}).get("commit") != artifact["git"]["commit"]
            or (document.get("git") or {}).get("dirty") is not False
            or document["model"].get("dtype") != "bfloat16" or document["model"].get("quantization") != "none"):
        raise ValueError("semantic score provenance differs from the generated adapter/cases/tokens")
    source = document["cases"]
    kind = "calibration" if cohort.name == "validation" else "development"
    if (source.get("kind"), source.get("sha256"), source.get("count")) != (kind, cohort.source_sha256, len(cohort.cases)):
        raise ValueError("semantic score source differs from the exact governed export")
    index = {r["case_id"]: r for r in document["rows"]}
    if len(index) != len(document["rows"]) or set(index) != {c["case_id"] for c in cohort.cases}:
        raise ValueError("score rows are incomplete or duplicated; missing scores need explicit rows")
    for case in cohort.cases:
        row = index[case["case_id"]]
        if (row["expected"], row["language"], row["pair_id"], row["cwe"]) != (
                case["expected_decision"], case["language"], case.get("pair_id"), case["ground_truth"]["cwe"]):
            raise ValueError("score labels or pair identities differ")
        if row.get("logprob") is None:
            if not isinstance(row.get("missing"), str) or not row["missing"].strip():
                raise ValueError("missing semantic scores require an explicit reason")
        elif (set(row["logprob"]) != {"finding", "no_finding", "abstain"}
                or not all(type(v) in (float, int) and math.isfinite(v) and v <= 0 for v in row["logprob"].values())):
            raise ValueError("score row has invalid decision log probabilities")
    from sentinel.eval.v7_contract import verify_score_semantics
    verify_score_semantics(document, cohort)
    return [index[c["case_id"]] for c in cohort.cases]


def score_uncertainty(cases: list[dict[str, Any]], control: list[dict[str, Any]], candidate: list[dict[str, Any]], *, draws: int = 10000) -> dict[str, Any]:
    """Paired bootstrap of score AUC, preserving vulnerable/fixed twins as units."""
    from sentinel.eval.decision_scores import finding_score

    indexes = [{r["case_id"]: r for r in rows} for rows in (control, candidate)]
    pairs = complete_pairs(cases)
    paired = {c["case_id"] for pair in pairs for c in pair}
    units = [list(pair) for pair in pairs] + [[c] for c in cases if c["case_id"] not in paired]
    encoded, clusters = [], defaultdict(list)
    for unit in units:
        repositories = {c["provenance"]["upstream"]["repository"].lower() for c in unit}
        if len(repositories) != 1:
            raise ValueError("matched pair spans repositories; cluster sensitivity is undefined")
        scores = [(c["expected_decision"], *(finding_score(index[c["case_id"]]) for index in indexes)) for c in unit]
        encoded.append(scores)
        clusters[next(iter(repositories))].append(scores)

    def statistics(sample):
        result = []
        for arm in (1, 2):
            positives = [r[arm] for unit in sample for r in unit if r[0] == "finding"]
            negatives = sorted(r[arm] for unit in sample for r in unit if r[0] == "no_finding")
            wins = sum((bisect.bisect_left(negatives, p) + bisect.bisect_right(negatives, p)) / 2 for p in positives)
            twins = [(unit[0][arm], unit[1][arm]) for unit in sample if len(unit) == 2]
            matched = sum(1 if p > n else .5 if p == n else 0 for p, n in twins)
            count = len(positives) * len(negatives)
            result.append((wins / count if count else None,
                           (wins - matched) / (count - len(twins)) if count > len(twins) else None,
                           matched / len(twins) if twins else None,
                           sum(p > n for p, n in twins) / len(twins) if twins else None))
        return [b - a if a is not None and b is not None else None for a, b in zip(*result)]

    names = ("global_auc", "cross_pair_auc", "matched_pair_auc", "strict_ordering")
    result = {name: {"delta": value} for name, value in zip(names, statistics(encoded))}
    for method, groups in (("paired_95_ci", [[u] for u in encoded]), ("repository_cluster_95_ci", list(clusters.values()))):
        rng = random.Random(1234)
        samples = [[] for _ in names]
        for _ in range(draws):
            selected = [u for _ in groups for u in rng.choice(groups)]
            for bucket, value in zip(samples, statistics(selected)):
                if value is not None:
                    bucket.append(value)
        for name, bucket in zip(names, samples):
            bucket.sort()
            result[name][method] = ([bucket[int(draws * .025)], bucket[int(draws * .975) - 1]] if len(bucket) == draws else None)
            result[name][method + "_undefined_draws"] = draws - len(bucket)
    return result


def build_report(control: dict[str, Any], candidate: dict[str, Any], cohort: Cohort,
                 control_scores: dict[str, Any] | None = None, candidate_scores: dict[str, Any] | None = None) -> dict[str, Any]:
    validate_cases(cohort.cases)
    readiness(control, candidate, cohort)
    predictions = [parsed_predictions(a, cohort.cases) for a in (control, candidate)]
    generated = generated_comparison(cohort.cases, *predictions)
    decision_scores: dict[str, Any] = {"status": "missing", "reason": "generated answers do not establish decision-score AUC"}
    if (control_scores is None) != (candidate_scores is None):
        raise ValueError("provide decision scores for both matched arms or neither")
    if control_scores is not None:
        from sentinel.eval.decision_scores import decision_metrics, finding_score, roc_auc
        rows = [_scores(doc, artifact, cohort) for doc, artifact in ((control_scores, control), (candidate_scores, candidate))]
        complete = all(r.get("logprob") is not None for arm in rows for r in arm)
        decision_scores = {"status": "available" if complete else "incomplete_scores", "control": summaries(rows[0], cohort.cases), "candidate": summaries(rows[1], cohort.cases),
                           "uncertainty": score_uncertainty(cohort.cases, *rows) if complete else None}
        for arm, scored in zip(("control", "candidate"), rows):
            decision_scores[arm]["global_auc"] = roc_auc([finding_score(r) for r in scored if r["expected"] == "finding"],
                                                          [finding_score(r) for r in scored if r["expected"] == "no_finding"]) if complete else None
            decision_scores[arm]["token_decisions"] = decision_metrics([{**r, "decision": r["decision"] if r.get("logprob") is not None else "invalid"} for r in scored])
    return {"version": VERSION, "split": cohort.name, "cases_sha256": case_set_sha256(cohort.cases),
            "protocol_sha256": _training(control)["semantic_evaluation"]["protocol_sha256"],
            "arms": {arm: {"weights_sha256": a["model"]["adapter"]["weights_sha256"],
                            "training_run_sha256": a["model"]["adapter"]["training_run_sha256"]}
                     for arm, a in (("control", control), ("candidate", candidate))},
            "mode": "calibrated" if control.get("calibration") else "uncalibrated",
            "bootstrap": {"draws": 10000, "seed": 1234, "paired": True, "repository_cluster_sensitivity": True},
            "generated": generated, "decision_scores": decision_scores,
            "advancement": {"status": "not_established", "missing": ["independent evidence-correctness adjudication",
                "approved patch/general-coding regression review", *(["complete decision scores and AUC uncertainty"] if decision_scores["status"] != "available" else []), "owner scientific review"],
                "validation_limit": "calibrated validation is in-sample; development is reused research evidence"}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "development"), required=True)
    parser.add_argument("--control-scores", type=Path)
    parser.add_argument("--candidate-scores", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from sentinel.train.data import load_training_data
    from sentinel.eval.g1_compare import GARDEN
    from sentinel.garden.v7_semantics import safe_local_path
    from sentinel.garden.v7_review import publish_private_json

    paths = [safe_local_path(p) for p in (args.control, args.candidate)]
    data = load_training_data(GARDEN, tasks=("detection", "patch"), retain_records=True)
    if data.sha256 != g1_regions.BASE_DATA_SHA256:
        raise ValueError("comparison requires the frozen original governed v6 data")
    cohort = read_cohort(data.verified_records, args.split)
    optional = [json.loads(safe_local_path(p).read_text()) if p else None for p in (args.control_scores, args.candidate_scores)]
    report = build_report(*(load_artifact(p) for p in paths), cohort, *optional)
    publish_private_json(report, safe_local_path(args.output))
    print(json.dumps({"status": "comparison_written", "advancement": "not_established", "sha256": canonical_sha256(report)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
