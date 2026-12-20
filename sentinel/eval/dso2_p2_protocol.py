"""Frozen P2 selection and CPU statistics; no source access or model loading."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from sentinel.eval import decision_scores as scores, dso2_analysis as analysis
from sentinel.eval import dso2_p1_protocol as p1, g1_compare as compare

VERSION = "dso2-p2-semantic-context-v1"
CONDITIONS = ("original", "relevant", "irrelevant")
POLICY = {
    "version": VERSION, "selection_seed": p1.SEED, "pairs": 24, "abstentions": 16,
    "conditions": list(CONDITIONS), "step": 200, "seed": 1234,
    "adapter": "original-full-cohort-e2", "precision": "bfloat16", "thinking": False,
    "added_context_tokens": 1024, "context_match": "exact added token count",
    "context_coverage_minimum": .8, "coverage_each_binary_class": True,
    "max_seconds": 7200, "load_reserve_seconds": 1200, "timing_safety_factor": 1.25,
    "timing_probe_cases": 8, "unexpected_missing_ceiling": .05, "stop_after_outputs": 20,
    "bootstrap_replicates": 2000, "bootstrap_seed": 1234,
    "score_precision_decimals": 6, "calibration": "unchanged original E2 validation calibration",
    "ranking_margin": "logprob(finding) - logprob(no_finding)",
    "decision": "three-token argmax with original finding bias; not parsed generation",
    "min_recall_improvement": .10, "max_fpr_increase": .02,
    "both_controls_required": True, "advancement_requires_complete_scores": True,
    "full_answer_checks": False,
}


def select(cases):
    """The already frozen P1 algorithm, without looking at outcomes or retrieval success."""
    return p1.select(cases)


def context_coverage(cases, ready_ids):
    """Joint relevant+matched-control availability, assessed before scoring or selection changes."""
    ready = set(ready_ids)
    identifiers = {c["case_id"] for c in cases}
    if not ready <= identifiers:
        raise ValueError("context coverage contains foreign cases")
    groups = {"all": cases, **{label: [c for c in cases if c["expected_decision"] == label]
                               for label in scores.DECISIONS}}
    result = {}
    for label, group in groups.items():
        available = sum(c["case_id"] in ready for c in group)
        required = math.ceil(POLICY["context_coverage_minimum"] * len(group))
        result[label] = {"available": available, "total": len(group), "required": required,
                         "fraction": analysis.ratio(available, len(group))}
    result["passed"] = all(result[label]["total"] and result[label]["available"] >= result[label]["required"]
                           for label in ("all", "finding", "no_finding"))
    return result


def _contrast(before, after, cases, metadata):
    paired = analysis.paired_comparison(before, after, cases, metadata)
    paired.pop("private_cases")
    # Abstention targets describe withheld information. Context can legitimately
    # change answerability: their correctness is never an advancement endpoint.
    paired["accuracy_interpretation"] = "descriptive against unchanged labels; abstention answerability may change"
    for label, name in (("finding", "recall"), ("no_finding", "fpr")):
        subset = [(c, a, b) for c, a, b in zip(cases, before, after, strict=True)
                  if c["expected_decision"] == label]
        complete = all(a["logprob"] is not None and b["logprob"] is not None for _, a, b in subset)
        deltas, repositories = [], defaultdict(list)
        lower, upper = [], []
        for case, old, new in subset:
            a = int(old["decision"] == "finding") if old["logprob"] is not None else None
            b = int(new["decision"] == "finding") if new["logprob"] is not None else None
            lower.append((b if b is not None else 0) - (a if a is not None else 1))
            upper.append((b if b is not None else 1) - (a if a is not None else 0))
            if a is not None and b is not None:
                deltas.append(b - a)
                repositories[metadata[case["case_id"]]["repository"]].append(b - a)
        n = len(subset)
        paired[name] = {
            "n": n, "paired_scored": len(deltas), "net_additional_findings": sum(deltas) if complete else None,
            "change": analysis.ratio(sum(deltas), n) if complete else None,
            "bounds": [analysis.ratio(sum(lower), n), analysis.ratio(sum(upper), n)],
            "paired_95": compare.interval([[[d] for d in deltas]], replicates=POLICY["bootstrap_replicates"])
                         if complete and deltas else None,
            "repository_95": compare.interval([list(repositories.values())], replicates=POLICY["bootstrap_replicates"])
                             if complete and len(repositories) > 1 else None,
            "repository_count": len(repositories),
        }
    return paired


def summarize(rows, cases, metadata, bias):
    """Public aggregate only; all selected cases remain in every condition denominator."""
    if type(bias) not in (int, float) or not math.isfinite(bias):
        raise ValueError("original calibration bias must be finite")
    by_id = {c["case_id"]: c for c in cases}
    if len(by_id) != len(cases) or any(c["expected_decision"] not in scores.DECISIONS for c in cases):
        raise ValueError("duplicate cases or invalid labels")
    observed = {}
    for row in rows:
        key = (row["source_case_id"], row["condition"])
        if key[0] not in by_id or key[1] not in CONDITIONS or key in observed:
            raise ValueError("foreign or duplicated P2 observation")
        if row["logprob"] is not None:
            analysis.validate_logits(row["logprob"])
        observed[key] = row
    result = {
        "protocol": VERSION, "scheduled": len(cases) * len(CONDITIONS), "recorded": len(rows),
        "complete": len(rows) == len(cases) * len(CONDITIONS),
        "calibration_bias": bias, "decision_procedure": POLICY["decision"],
        "ranking_margin": POLICY["ranking_margin"], "conditions": {}, "contrasts": {},
        "generated_response_metrics": {"status": "not measured", "strict_recall": None,
                                       "reason": "teacher-forced scores contain no generated CWE, localization or evidence"},
        "validation_limitation": "same validation pool used for original calibration and prior research; no independent confirmation",
        "abstention_interpretation": "unchanged historical labels; newly supplied facts may legitimately change answerability",
    }
    aggregates = {}
    for condition in CONDITIONS:
        per_case, latencies, prompt_lengths = [], [], []
        for case in cases:
            row = observed.get((case["case_id"], condition))
            raw = row["logprob"] if row else None
            logprob = {d: round(raw[d], POLICY["score_precision_decimals"]) for d in scores.DECISIONS} if raw else None
            per_case.append({"case_id": case["case_id"], "pair_id": case.get("pair_id"),
                             "expected": case["expected_decision"], "logprob": logprob,
                             "missing": None if logprob else "missing_score",
                             "decision": scores.with_bias({"logprob": logprob}, bias) if logprob else "invalid"})
            for name, sink in (("latency_seconds", latencies), ("prompt_tokens", prompt_lengths)):
                if row is not None and row.get(name) is not None:
                    value = row[name]
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError("invalid P2 runtime measurement")
                    sink.append(value)
        decisions = analysis.confusion(per_case)
        ordering = compare.summaries(per_case, cases)
        available = [r for r in per_case if r["logprob"] is not None]
        complete = len(available) == len(cases)
        auc = scores.roc_auc([scores.finding_score(r) for r in available if r["expected"] == "finding"],
                             [scores.finding_score(r) for r in available if r["expected"] == "no_finding"])
        bounds = {}
        for label, name in (("finding", "recall"), ("no_finding", "fpr")):
            subset = [r for r in per_case if r["expected"] == label]
            flags = sum(r["decision"] == "finding" for r in subset)
            missing = sum(r["logprob"] is None for r in subset)
            bounds[name] = [analysis.ratio(flags, len(subset)), analysis.ratio(flags + missing, len(subset))]
        result["conditions"][condition] = {
            "decisions": decisions, "score_coverage": len(available) / len(cases) if cases else None,
            "missing_score_bounds": bounds, "ranking": ordering,
            "global_auc": auc if complete else None, "available_score_auc_descriptive": auc,
            "latency_seconds": analysis.distribution(latencies), "prompt_tokens": analysis.distribution(prompt_lengths),
            "global_argmax_in_decisions": dict(Counter(
                str(observed[(c["case_id"], condition)].get("greedy_in_decisions",
                    observed[(c["case_id"], condition)].get("global_argmax_in_decisions", "not_recorded")))
                for c in cases if (c["case_id"], condition) in observed)),
            "forced_prefix_would_be_greedy": dict(Counter(
                str(observed[(c["case_id"], condition)].get("prefix_greedy", "not_recorded"))
                for c in cases if (c["case_id"], condition) in observed)),
        }
        aggregates[condition] = per_case
    labels = Counter(c["expected_decision"] for c in cases)
    design_complete = (labels == {"finding": 24, "no_finding": 24, "abstain": 16}
                       and len(compare.complete_pairs(cases)) == POLICY["pairs"])
    full_scores = all(r["logprob"] is not None for rs in aggregates.values() for r in rs) and bool(cases)
    gates = {}
    for control in ("original", "irrelevant"):
        contrast = _contrast(aggregates[control], aggregates["relevant"], cases, metadata)
        result["contrasts"]["relevant_minus_" + control] = contrast
        recall, fpr = contrast["recall"], contrast["fpr"]
        # Integer cross multiplication avoids percentage rounding at the gate.
        count_gate = (recall["net_additional_findings"] is not None and fpr["net_additional_findings"] is not None
                      and 100 * recall["net_additional_findings"] >= 10 * recall["n"]
                      and 100 * fpr["net_additional_findings"] <= 2 * fpr["n"])
        gates[control] = {"point_estimates": bool(count_gate),
                          "paired_recall_interval_above_zero": bool(recall["paired_95"] and recall["paired_95"][0] > 0)}
    passed = design_complete and full_scores and all(all(g.values()) for g in gates.values())
    result["advancement"] = {
        "passed": passed, "complete_frozen_design": design_complete, "complete_scores": full_scores,
        "controls": gates, "recall_net_findings_required": math.ceil(.1 * labels["finding"]),
        "fpr_net_findings_allowed": math.floor(.02 * labels["no_finding"]),
        "decision": "eligible for owner-reviewed independent confirmation" if passed else "do not advance from this pilot",
        "limitation": "observed FPR ceiling is not a statistical guarantee of <=2 percentage points population harm; no adoption claim",
    }
    return result
