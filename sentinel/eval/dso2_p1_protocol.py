"""Frozen, outcome-blind P1 selection, interventions and paired CPU analysis."""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from statistics import mean

from sentinel.eval import dso2_analysis as analysis, g1_compare as compare, g1_contract as contract
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.decision_scores import finding_score

VERSION = "dso2-p1-region-mechanism-v1"
SEED = 20261203
CONDITIONS = ("autonomous", "oracle", "random", "geometry_random", "static", "whole")
PRIVILEGED = ("oracle", "geometry_random")
POLICY = {"version": VERSION, "selection_seed": SEED, "pairs": 24, "abstentions": 16,
          "steps": [200, 340], "primary_step": 200, "random_draws": 3,
          "conditions": list(CONDITIONS), "max_seconds": 10800, "load_reserve_seconds": 1200,
          "timing_safety_factor": 1.25, "missing_score_ceiling": .05, "stop_after_outputs": 20,
          "timing_probe_cases": 8, "bootstrap_replicates": 2000, "bootstrap_seed": 1234,
          "score_precision_decimals": 6, "full_answer_checks": False,
          "scoring": "same uncensored three-token log probabilities; no calibration; average draw margins per case",
          "random_region_length": "ceil(visible_lines/5), minimum 1; one region",
          "static_rule_version": "visible-calls-v1"}


def key(*parts):
    return canonical_sha256([SEED, *parts])


def balanced(items, count, identity, language):
    """One slot per language in sorted cycles; exhausted quotas redistribute."""
    pools = defaultdict(list)
    for item in items:
        pools[language(item)].append(item)
    for pool in pools.values():
        pool.sort(key=lambda item: key("selection", identity(item)))
    chosen = []
    while len(chosen) < count and any(pools.values()):
        for name in sorted(pools):
            if pools[name] and len(chosen) < count:
                chosen.append(pools[name].pop(0))
    return chosen


def select(cases):
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("duplicate pilot input cases")
    if any(c["source_kind"] != "calibration" for c in cases):
        raise ValueError("P1 accepts only governance-verified validation cases")
    pairs = compare.complete_pairs(cases)
    if any(a["language"] != b["language"] for a, b in pairs):
        raise ValueError("pair language mismatch")
    pairs = balanced(pairs, POLICY["pairs"], lambda p: p[0]["pair_id"], lambda p: p[0]["language"])
    abstain = balanced([c for c in cases if c["expected_decision"] == "abstain"], POLICY["abstentions"],
                       lambda c: c["case_id"], lambda c: c["language"])
    blocks = [list(pair) for pair in pairs] + [[case] for case in abstain]
    blocks.sort(key=lambda block: key("order", block[0].get("pair_id") or block[0]["case_id"]))
    return [case for block in blocks for case in block]


def stem(ranges):
    return json.dumps({"region": contract.region_objects(ranges)}, separators=(",", ":"))[:-1] + ',"decision":"'


def randomized(case_id, lines, condition, draw, oracle=None):
    rng = random.Random(key("regions", case_id, condition, draw))
    if condition == "random":
        length = max(1, math.ceil(lines / 5))
        start = rng.randrange(1, lines - length + 2)
        return ((start, start + length - 1),)
    if condition != "geometry_random" or not oracle:
        raise ValueError("unknown random-region condition or absent oracle")
    lengths = [end - start + 1 for start, end in oracle]
    slack = lines - sum(lengths)
    if slack < 0:
        raise ValueError("infeasible oracle geometry")
    # Uniform weak composition of free lines into k+1 gaps (stars and bars).
    bars = sorted(rng.sample(range(slack + len(lengths)), len(lengths)))
    gaps = [b - a - 1 for a, b in zip([-1, *bars], bars + [slack + len(lengths)])]
    start, ranges = 1, []
    for length, gap in zip(lengths, gaps):
        start += gap
        ranges.append((start, start + length - 1))
        start += length
    return tuple(ranges)


def interventions(cases, targets, proposals):
    rows = []
    for case in cases:
        rid, lines = case["case_id"], len(case["code"].splitlines())
        oracle = contract.checked_regions(contract.region_objects(targets[rid]), lines)
        for condition in CONDITIONS:
            for draw in range(3 if condition in ("random", "geometry_random") else 1):
                reason, ranges = None, None
                if condition == "oracle":
                    ranges = oracle
                elif condition in ("random", "geometry_random"):
                    ranges = randomized(rid, lines, condition, draw, oracle)
                elif condition == "whole":
                    ranges = ((1, lines),)
                elif condition == "static":
                    proposal = proposals[rid]
                    ranges, reason = proposal["ranges"], proposal["missing"]
                if ranges is not None:
                    ranges = contract.checked_regions(contract.region_objects(ranges), lines)
                rows.append({"source_case_id": rid, "condition": condition, "draw": draw,
                             "ranges": contract.region_objects(ranges) if ranges else None,
                             "planned_missing": reason, "privileged": condition in PRIVILEGED})
    return rows


def schedule(interventions):
    result = []
    for step in POLICY["steps"]:
        # Counterbalance conditions within each case; identical across checkpoints.
        order = {rid: i for i, rid in enumerate(dict.fromkeys(r["source_case_id"] for r in interventions))}
        for row in sorted(interventions, key=lambda r: (order[r["source_case_id"]],
                key("condition-order", r["source_case_id"], r["condition"], r["draw"]))):
            result.append({**row, "step": step,
                           "case_id": key(VERSION, step, row["source_case_id"], row["condition"], row["draw"])})
    return result


def summarize(rows, jobs, cases, metadata):
    """Random draws average WITHIN case; missing outputs never disappear."""
    indexed = {r["case_id"]: r for r in rows}
    if len(indexed) != len(rows) or not set(indexed) <= {j["case_id"] for j in jobs}:
        raise ValueError("duplicated or foreign pilot observations")
    result = {"version": VERSION, "complete": len(rows) == len(jobs), "conditions": {}, "contrasts": {},
              "procedure": POLICY["scoring"], "adoption_decision": "not an adoption evaluation",
              "generated_response_metrics": "not measured; token decisions do not supply CWE/localization/evidence",
              "secondary_inference": "descriptive intervals only; no multiplicity-adjusted significance claims"}
    aggregates = {}
    for step in POLICY["steps"]:
        for condition in CONDITIONS:
            per_case, matrix, missing, timings, tokens = {}, defaultdict(float), Counter(), [], []
            prefix_tokens, global_choices = [], []
            count = 3 if condition in ("random", "geometry_random") else 1
            for case in cases:
                rid, expected = case["case_id"], case["expected_decision"]
                selected = [j for j in jobs if j["step"] == step and j["condition"] == condition and j["source_case_id"] == rid]
                if len(selected) != count:
                    raise ValueError("pilot schedule does not cover all frozen draws")
                margins, predictions = [], []
                for job in selected:
                    row = indexed.get(job["case_id"])
                    logits = row.get("logprob") if row else None
                    decision = "invalid"
                    if logits is not None:
                        analysis.validate_logits(logits)
                        decision = max(contract.DECISIONS, key=logits.get)
                        margins.append(finding_score({"logprob": {k: round(v, 6) for k, v in logits.items()}}))
                        global_choices.append(row["greedy_in_decisions"])
                    else:
                        missing[(row or {}).get("missing") or "not_completed"] += 1
                    predictions.append(decision)
                    matrix[expected, decision] += 1 / count
                    if row and row.get("latency_seconds") is not None and not job["planned_missing"]:
                        timings.append(row["latency_seconds"])
                        tokens.append(row["generated_tokens"])
                        prefix_tokens.append(row["region_prefix_tokens"])
                per_case[rid] = {"margin": mean(margins) if len(margins) == count else None,
                    "finding": predictions.count("finding") / count, "abstain": predictions.count("abstain") / count,
                    "correct": predictions.count(expected) / count, "missing": predictions.count("invalid") / count}
            pair_values, ties = {}, 0
            for positive, negative in compare.complete_pairs(cases):
                a, b = per_case[positive["case_id"]]["margin"], per_case[negative["case_id"]]["margin"]
                pair_values[positive["pair_id"]] = int(a > b) if a is not None and b is not None else None
                ties += int(a == b) if a is not None and b is not None else 0
            n_pairs, n_scored = len(pair_values), sum(v is not None for v in pair_values.values())
            wins = sum(v or 0 for v in pair_values.values())
            totals = Counter(c["expected_decision"] for c in cases)
            name = f"{step}/{condition}"
            result["conditions"][name] = {
                "privileged": condition in PRIVILEGED, "cases": len(cases), "scheduled_scores": len(cases) * count,
                "missing_scores": dict(missing), "score_coverage": 1 - sum(missing.values()) / (len(cases) * count),
                "matrix_expected_counts_across_draws": {label: {pred: matrix[label, pred] for pred in analysis.DECISIONS} for label in contract.DECISIONS},
                "recall": analysis.ratio(matrix["finding", "finding"], totals["finding"]),
                "fpr": analysis.ratio(matrix["no_finding", "finding"], totals["no_finding"]),
                "recall_missing_upper": analysis.ratio(matrix["finding", "finding"] + matrix["finding", "invalid"], totals["finding"]),
                "fpr_missing_upper": analysis.ratio(matrix["no_finding", "finding"] + matrix["no_finding", "invalid"], totals["no_finding"]),
                "abstention_recall": analysis.ratio(matrix["abstain", "abstain"], totals["abstain"]),
                "pairs": n_pairs, "scored_pairs": n_scored, "ties": ties,
                "strict_ordering": analysis.ratio(wins, n_pairs) if n_scored == n_pairs else None,
                "strict_ordering_missing_bounds": [analysis.ratio(wins, n_pairs), analysis.ratio(wins + n_pairs - n_scored, n_pairs)],
                "latency_seconds": analysis.distribution(timings), "generated_tokens": analysis.distribution(tokens),
                "region_prefix_tokens": analysis.distribution(prefix_tokens),
                "generation_tokens_per_second": analysis.ratio(sum(tokens), sum(timings)),
                "global_argmax_in_decisions": analysis.ratio(sum(global_choices), len(global_choices)),
                "global_argmax_measured_scores": len(global_choices)}
            aggregates[name] = per_case, pair_values
        for newer, older in (("oracle", "geometry_random"), ("geometry_random", "random"), ("static", "autonomous"), ("oracle", "autonomous")):
            a, pa = aggregates[f"{step}/{older}"]
            b, pb = aggregates[f"{step}/{newer}"]
            differences, clusters = [], defaultdict(list)
            for positive, _ in compare.complete_pairs(cases):
                pid = positive["pair_id"]
                if pa[pid] is not None and pb[pid] is not None:
                    delta = pb[pid] - pa[pid]
                    differences.append([delta])
                    clusters[metadata[positive["case_id"]]["repository"]].append(delta)
            complete = len(differences) == len(pa)
            contrast = {"primary": step == 200 and (newer, older) == ("oracle", "geometry_random"),
                "paired_scores_complete": complete, "paired_pairs": len(differences), "total_pairs": len(pa),
                "ordering_difference": mean(v[0] for v in differences) if differences and complete else None,
                "paired_ordering_95": compare.interval([differences], replicates=2000) if differences and complete else None,
                "repository_ordering_95": compare.interval([list(clusters.values())], replicates=2000) if complete and len(clusters) > 1 else None,
                "repositories": len(clusters)}
            for label, metric in (("finding", "recall"), ("no_finding", "fpr"), ("abstain", "abstention_recall")):
                field = "abstain" if label == "abstain" else "finding"
                chosen = [c for c in cases if c["expected_decision"] == label]
                deltas = [[b[c["case_id"]][field] - a[c["case_id"]][field]] for c in chosen]
                all_valid = all(not a[c["case_id"]]["missing"] and not b[c["case_id"]]["missing"] for c in chosen)
                contrast[metric] = {"n": len(chosen), "complete": all_valid,
                    "difference": mean(d[0] for d in deltas) if deltas and all_valid else None,
                    "paired_95": compare.interval([deltas], replicates=2000) if deltas and all_valid else None}
            result["contrasts"][f"{step}/{newer}-minus-{older}"] = contrast
    return result
