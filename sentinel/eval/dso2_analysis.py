"""Deterministic CPU statistics over verified DSO2 archives; no model imports."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from statistics import mean, median
from typing import Any

from sentinel.eval import decision_scores as scores, dso1_audit as audit, g1_compare as compare
from sentinel.eval import g1_contract as contract
from sentinel.eval.calibration import decision_distribution
from sentinel.eval.metrics import accepted_cwes, score, _line_overlap

DECISIONS = (*scores.DECISIONS, "invalid")
FPR_LEVELS = (0.01, 0.05, 0.10, 0.15, 0.20)
LANGUAGES = {"python", "javascript", "typescript", "go"}
BOOTSTRAPS = 2000


def ratio(n, d):
    return n / d if d else None


def distribution(values):
    ordered = sorted(values)
    return {"n": len(values), "mean": mean(values) if values else None,
            "median": median(values) if values else None,
            "p90": ordered[math.ceil(0.9 * len(values)) - 1] if values else None,
            "min": ordered[0] if values else None, "max": ordered[-1] if values else None}


def confusion(rows):
    matrix = {label: dict.fromkeys(DECISIONS, 0) for label in scores.DECISIONS}
    for row in rows:
        matrix[row["expected"]][row["decision"]] += 1
    p, n, a = (sum(matrix[label].values()) for label in scores.DECISIONS)
    tp, fp = matrix["finding"]["finding"], matrix["no_finding"]["finding"]
    correct = sum(matrix[label][label] for label in scores.DECISIONS)
    return {"n": len(rows), "positive": p, "negative": n, "abstain": a, "matrix": matrix,
            "tp": tp, "fp": fp, "fn": p - tp, "tn": matrix["no_finding"]["no_finding"],
            "accuracy": ratio(correct, len(rows)), "recall": ratio(tp, p), "fpr": ratio(fp, n),
            "precision": ratio(tp, tp + fp), "f1": ratio(2 * tp, 2 * tp + fp + p - tp),
            "invalid": sum(matrix[label]["invalid"] for label in scores.DECISIONS),
            "abstention_recall": ratio(matrix["abstain"]["abstain"], a),
            "abstention_case_finding_rate": ratio(matrix["abstain"]["finding"], a),
            "small_class_support": p < 20 or n < 20,
            "recall_wilson_95": audit.wilson(tp, p), "fpr_wilson_95": audit.wilson(fp, n)}


def validate_logits(logprob):
    if (not isinstance(logprob, dict) or set(logprob) != set(scores.DECISIONS)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v > 1e-6 for v in logprob.values())):
        raise ValueError("invalid decision log probabilities")


def token_rows(rows):
    result = []
    for row in rows:
        logprob = row["logprob"]
        if logprob is not None:
            validate_logits(logprob)
        result.append({**row, "decision": max(scores.DECISIONS, key=logprob.get) if logprob else "invalid"})
    return result


def curves(rows):
    """Empirical tied thresholds. These do not select a deployment threshold."""
    binary = [r for r in rows if r["expected"] in ("finding", "no_finding")]
    valid = [r for r in binary if r["logprob"] is not None]
    positive = sum(r["expected"] == "finding" for r in valid)
    negative = len(valid) - positive
    groups = defaultdict(Counter)
    for row in valid:
        groups[scores.finding_score(row)][row["expected"]] += 1
    points = [{"threshold": None, "tp": 0, "fp": 0, "recall": 0., "fpr": 0., "precision": None}]
    tp = fp = 0
    ap = 0.
    for threshold, counts in sorted(groups.items(), reverse=True):
        tp += counts["finding"]
        fp += counts["no_finding"]
        precision = tp / (tp + fp)
        ap += counts["finding"] * precision / positive if positive else 0.
        points.append({"threshold": threshold, "tp": tp, "fp": fp, "recall": ratio(tp, positive),
                       "fpr": ratio(fp, negative), "precision": precision})
    full = len(valid) == len(binary)
    auc = scores.roc_auc([scores.finding_score(r) for r in valid if r["expected"] == "finding"],
                         [scores.finding_score(r) for r in valid if r["expected"] == "no_finding"])
    return {"binary_cases": len(binary), "scored": len(valid), "full_coverage": full,
            "global_auc": auc if full else None, "average_precision": ap if full and positive and negative else None,
            "scored_subset_auc": auc, "scored_subset_average_precision": ap if positive and negative else None,
            "recall_at_fpr": {str(fpr): audit.recall_at_fpr(valid, fpr) if full else None for fpr in FPR_LEVELS},
            "scored_subset_curve": points, "threshold_policy": "retrospective empirical curve, no deployment selection"}


def conditional_confidence(rows):
    bins = [[] for _ in range(10)]
    brier = []
    for row in rows:
        if row["logprob"] is None:
            continue
        probabilities = decision_distribution(row["logprob"])
        decision = max(scores.DECISIONS, key=probabilities.get)
        confidence = probabilities[decision]
        bins[min(9, int(confidence * 10))].append((confidence, int(decision == row["expected"])))
        brier.append(sum((value - (key == row["expected"])) ** 2 for key, value in probabilities.items()))
    populated = [{"lower": index / 10, "upper": (index + 1) / 10, "n": len(values),
                  "confidence": mean(v[0] for v in values), "accuracy": mean(v[1] for v in values)}
                 for index, values in enumerate(bins) if values]
    return {"interpretation": "conditional on three tokens, uncalibrated; not probability of a real vulnerability",
            "scored": len(brier), "brier_three_class": mean(brier) if brier else None,
            "ece_10_equal_width": ratio(sum(b["n"] * abs(b["confidence"] - b["accuracy"]) for b in populated), len(brier)),
            "bins": populated}


def features(cases, manifest):
    result = {}
    pair_cwe = {case["pair_id"]: case["ground_truth"].get("cwe") for case in cases
                if case.get("pair_id") and case["expected_decision"] == "finding"}
    for case in cases:
        rid = case["case_id"]
        row = manifest[rid]
        context = case.get("context", "")
        length = len(case["code"].splitlines())
        upstream = case["provenance"]["upstream"]
        cwe = case["ground_truth"].get("cwe")
        associated = pair_cwe.get(case.get("pair_id"), cwe)
        result[rid] = {"language": case["language"] if case["language"] in LANGUAGES else "other",
                       "source": upstream["source_id"], "repository": upstream["repository"].lower(),
                       "advisory": row["provenance"].get("advisory_id") or row.get("group_id") or rid,
                       "cwe": cwe if isinstance(cwe, str) and re.fullmatch(r"CWE-\d{1,5}", cwe) else "none",
                       "paired_cwe": associated if isinstance(associated, str) and re.fullmatch(r"CWE-\d{1,5}", associated) else "none",
                       "length": "1-20" if length <= 20 else "21-60" if length <= 60 else "61-160" if length <= 160 else "161+",
                       "context": "withheld_definitions" if audit.withheld_names(context) else "present" if context.strip() else "empty",
                       "kind": row["kind"], "lines": length}
    return result


def grouped(rows, metadata):
    result = {}
    for key in ("language", "source", "repository", "advisory", "cwe", "paired_cwe", "length", "context", "kind"):
        groups = defaultdict(list)
        for row in rows:
            groups[str(metadata[row["case_id"]][key])].append(row)
        result[key] = {value: confusion(members) for value, members in sorted(groups.items())}
    return result


def score_report(rows, cases, metadata):
    valid = [r for r in rows if r["logprob"] is not None]
    summary = compare.summaries(rows, cases)
    # A missing-score reason can contain arbitrary exception text; never export it.
    summary["missing_reasons"] = {"absent_boundary_score": sum(summary["missing_reasons"].values())}
    return {"decision_procedure": "three-token argmax of archived scores; deterministic tie order",
            "decisions": confusion(token_rows(rows)), "scores": summary,
            "ranking": curves(rows), "conditional_confidence": conditional_confidence(rows),
            "margin_by_label": {label: distribution([scores.finding_score(r) for r in valid if r["expected"] == label])
                                for label in scores.DECISIONS},
            "by": grouped(token_rows(rows), metadata)}


def pair_states(rows, cases):
    index = {r["case_id"]: r for r in rows}
    result = {}
    for positive, negative in compare.complete_pairs(cases):
        p, n = index[positive["case_id"]], index[negative["case_id"]]
        margin = scores.finding_score(p) - scores.finding_score(n) if p["logprob"] is not None and n["logprob"] is not None else None
        result[positive["pair_id"]] = {"positive_id": positive["case_id"], "negative_id": negative["case_id"],
            "margin": margin, "strict_win": int(margin > 0) if margin is not None else None,
            "decision_pair": p["decision"] + "/" + n["decision"],
            "both_correct": p["decision"] == "finding" and n["decision"] == "no_finding"}
    return result


def paired_comparison(before, after, cases, metadata):
    ids = [c["case_id"] for c in cases]
    if [r["case_id"] for r in before] != ids or [r["case_id"] for r in after] != ids:
        raise ValueError("paired comparison requires identical case order")
    transitions, clusters, blocks = Counter(), defaultdict(list), defaultdict(list)
    private, margins = [], []
    for case, a, b in zip(cases, before, after, strict=True):
        rid = case["case_id"]
        old, new = a["decision"] == a["expected"], b["decision"] == b["expected"]
        transitions[f"{int(old)}->{int(new)}"] += 1
        delta = int(new) - int(old)
        clusters[metadata[rid]["repository"]].append(delta)
        blocks[case.get("pair_id") or rid].append(delta)
        shift = scores.finding_score(b) - scores.finding_score(a) if a["logprob"] is not None and b["logprob"] is not None else None
        if shift is not None:
            margins.append(shift)
        private.append({"case_id": rid, "expected": a["expected"], "before": a["decision"], "after": b["decision"],
                        "correctness_delta": delta, "score_change": shift})
    old_pairs, new_pairs = pair_states(before, cases), pair_states(after, cases)
    differences, repositories, pair_transitions = [], defaultdict(list), Counter()
    for key, a in old_pairs.items():
        b = new_pairs[key]
        pair_transitions[a["decision_pair"] + "->" + b["decision_pair"]] += 1
        if a["strict_win"] is not None and b["strict_win"] is not None:
            delta = b["strict_win"] - a["strict_win"]
            differences.append([delta])
            repositories[metadata[a["positive_id"]]["repository"]].append(delta)
    complete = len(differences) == len(old_pairs)
    return {"n": len(cases), "correctness_transitions": dict(transitions), "margin_shift": distribution(margins),
            "accuracy_change": ratio(sum(r["correctness_delta"] for r in private), len(cases)),
            "pair_block_accuracy_95": compare.interval([list(blocks.values())], replicates=BOOTSTRAPS) if blocks else None,
            "repository_accuracy_95": compare.interval([list(clusters.values())], replicates=BOOTSTRAPS) if len(clusters) > 1 else None,
            "repository_count": len(clusters), "pairs": len(old_pairs), "scored_pairs": len(differences),
            "pair_outcome_transitions": dict(pair_transitions),
            "strict_ordering_change": mean(x[0] for x in differences) if differences and complete else None,
            "paired_ordering_95": compare.interval([differences], replicates=BOOTSTRAPS) if differences and complete else None,
            "repository_ordering_95": compare.interval([list(repositories.values())], replicates=BOOTSTRAPS) if complete and len(repositories) > 1 else None,
            "uncertainty": "exploratory percentile intervals; no multiplicity correction; singleton repository intervals unavailable",
            "private_cases": private}


def region_geometry(region, lines):
    spans = [end - start + 1 for start, end in region]
    return {"count": len(region), "covered_lines": sum(spans), "coverage": sum(spans) / lines,
            "max_span": max(spans), "first_fraction": (region[0][0] - 1) / lines}


def region_report(cases, targets, artifact=None):
    records = {r["case_id"]: r for r in artifact["predictions"]} if artifact else {}
    labels = {}
    for label in scores.DECISIONS:
        selected = [c for c in cases if c["expected_decision"] == label]
        tg, gg, overlaps, correct, margins = [], [], [], [], defaultdict(list)
        tc, gc = Counter(), Counter()
        target_spans, generated_spans = [], []
        for case in selected:
            rid, lines = case["case_id"], len(case["code"].splitlines())
            truth = targets.get(rid)
            if truth:
                tg.append(region_geometry(truth, lines))
                tc[str(len(truth))] += 1
                target_spans.extend(end - start + 1 for start, end in truth)
            if rid not in records:
                continue
            row = records[rid]
            trace = row["region_first"]
            try:
                predicted = contract.checked_regions(trace["ranges"], lines) if trace["ranges"] else ()
            except ValueError:
                predicted = ()
            gc[str(len(predicted))] += 1
            if predicted:
                gg.append(region_geometry(predicted, lines))
                generated_spans.extend(end - start + 1 for start, end in predicted)
            if truth:
                want = {x for a, b in truth for x in range(a, b + 1)}
                found = {x for a, b in predicted for x in range(a, b + 1)}
                overlaps.append(len(want & found) / len(want | found))
                correct.append(int(row["prediction"]["decision"] == label))
            if trace["logprob"] is not None:
                margins[str(len(predicted))].append(scores.finding_score(trace))
        fields = ("count", "covered_lines", "coverage", "max_span", "first_fraction")
        labels[label] = {"cases": len(selected), "targets": len(tg), "target_count": dict(tc), "generated_count": dict(gc),
            "target_geometry": {k: distribution([g[k] for g in tg]) for k in fields},
            "generated_geometry": {k: distribution([g[k] for g in gg]) for k in fields},
            "target_span_lengths": distribution(target_spans), "generated_span_lengths": distribution(generated_spans),
            "line_iou": distribution(overlaps), "within_class_overlap_correctness_pearson": audit._pearson(overlaps, correct),
            "overlap_if_correct": distribution([v for v, ok in zip(overlaps, correct) if ok]),
            "overlap_if_wrong": distribution([v for v, ok in zip(overlaps, correct) if not ok]),
            "margin_by_generated_region_count": {n: distribution(v) for n, v in sorted(margins.items())}}
    return {"target_coverage": ratio(len(targets), len(cases)), "by_label": labels,
            "interpretation": "descriptive class-conditional association; target geometry uses privileged supervision"}


def generated_report(artifact, cases, metadata):
    predictions = [r["prediction"] for r in artifact["predictions"]]
    metric = score(cases, predictions).as_dict()
    rows = [{"case_id": c["case_id"], "expected": c["expected_decision"], "decision": p["decision"]}
            for c, p in zip(cases, predictions, strict=True)]
    quality, cwe_errors = Counter(), Counter()
    location_start, location_end = [], []
    predicted_cwe = defaultdict(Counter)
    for case, prediction in zip(cases, predictions, strict=True):
        finding = prediction.get("finding")
        if finding:
            cwe_label = finding["cwe"] if re.fullmatch(r"CWE-\d{1,5}", finding["cwe"]) else "other"
            predicted_cwe[case["expected_decision"]][cwe_label] += 1
        if case["expected_decision"] != "finding" or prediction["decision"] != "finding":
            continue
        truth, finding = case["ground_truth"], prediction["finding"]
        cwe = finding["cwe"] in accepted_cwes(truth)
        located = _line_overlap(truth["start_line"], truth["end_line"], finding["start_line"], finding["end_line"]) > 0
        quality[f"cwe_{int(cwe)}_location_{int(located)}"] += 1
        if not cwe:
            expected_cwe = truth["cwe"] if re.fullmatch(r"CWE-\d{1,5}", truth["cwe"]) else "other"
            cwe_errors[expected_cwe + "->" + cwe_label] += 1
        location_start.append(finding["start_line"] - truth["start_line"])
        location_end.append(finding["end_line"] - truth["end_line"])
    runtime = {}
    for key in ("latency_seconds", "generated_tokens", "prompt_tokens"):
        values = [r[key] for r in artifact["predictions"] if type(r.get(key)) in (int, float) and math.isfinite(r[key]) and r[key] >= 0]
        runtime[key] = distribution(values)
    for key in ("region_tokens", "answer_tokens"):
        runtime[key] = distribution([r["region_first"][key] for r in artifact["predictions"] if r.get("region_first")])
    measured = [r for r in artifact["predictions"] if all(type(r.get(key)) in (int, float)
                and math.isfinite(r[key]) and r[key] >= 0 for key in ("latency_seconds", "generated_tokens"))]
    runtime["paired_timing_token_cases"] = len(measured)
    runtime["generation_tokens_per_second"] = (ratio(sum(r["generated_tokens"] for r in measured),
        sum(r["latency_seconds"] for r in measured)) if len(measured) == len(artifact["predictions"]) else None)
    metric["by_language"] = {k: v for k, v in metric["by_language"].items() if k in LANGUAGES}
    return {"decisions": confusion(rows), "metrics": metric, "true_positive_quality": dict(quality),
            "predicted_cwe_by_expected_class": {k: dict(v) for k, v in predicted_cwe.items()},
            "true_positive_cwe_errors": dict(cwe_errors),
            "true_positive_start_offset": distribution(location_start),
            "true_positive_end_offset": distribution(location_end),
            "conditional_strict_recall": ratio(quality["cwe_1_location_1"], metric["true_positive"]),
            "by": grouped(rows, metadata), "runtime": runtime}


def case_diagnostics(doc, cases, metadata):
    result = []
    for case, row in zip(cases, doc["predictions"], strict=True):
        prediction = row["prediction"]
        truth, finding = case["ground_truth"], prediction.get("finding")
        result.append({"case_id": case["case_id"], "expected": case["expected_decision"], "actual": prediction["decision"],
            "correct": case["expected_decision"] == prediction["decision"], "metadata": metadata[case["case_id"]],
            "cwe_correct": finding["cwe"] in accepted_cwes(truth) if finding and truth.get("cwe") else None,
            "line_overlap": _line_overlap(truth["start_line"], truth["end_line"], finding["start_line"], finding["end_line"])
                            if finding and truth.get("start_line") is not None else None})
    return result
