"""Train-only shortcut probes; no source strings or learned vocabulary are exported."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from itertools import combinations

from sentinel.eval.dso2_analysis import confusion, distribution, ratio, region_geometry, scores
from sentinel.garden import code

FEATURE_SETS = ("geometry", "metadata", "lexical", "structural")


def geometry_features(region, lines):
    g = region_geometry(region, lines)
    return {f"count={min(g['count'], 5)}", f"covered_log2={int(math.log2(g['covered_lines']))}",
            f"coverage_decile={min(9, int(g['coverage'] * 10))}", f"first_quartile={min(3, int(g['first_fraction'] * 4))}"}


def case_features(case, meta, region, mode):
    if mode == "geometry":
        return geometry_features(region, meta["lines"]) if region else None
    if mode == "metadata":
        return {key + "=" + str(meta[key]) for key in ("language", "source", "length", "context")}
    if mode == "lexical":
        tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\d+|[^\s\w]", case["code"])
        return {"h" + str(int.from_bytes(hashlib.sha256(token.encode()).digest()[:2], "big") % 512) for token in tokens}
    tokens = Counter(re.findall(r"\b(?:if|else|for|while|return|try|except|catch|import|func|def|function)\b|==|!=|<=|>=|&&|\|\|", case["code"]))
    return {"length=" + meta["length"], *(name + "=" + str(min(count, 5)) for name, count in tokens.items())}


def components(metadata):
    parent = {}

    def root(item):
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for row in metadata.values():
        a, b = root("r:" + row["repository"]), root("a:" + row["advisory"])
        parent[max(a, b)] = min(a, b)
    return {rid: root("r:" + row["repository"]) for rid, row in metadata.items()}


def predict(fit, test):
    classes = Counter(row["expected"] for row in fit)
    vocab = sorted(set().union(*(row["features"] for row in fit)))
    frequency = {label: Counter(feature for row in fit if row["expected"] == label for feature in row["features"])
                 for label in scores.DECISIONS}
    results = []
    for row in test:
        logprob = {}
        for label in scores.DECISIONS:
            logprob[label] = math.log((classes[label] + 1) / (len(fit) + 3))
            for feature in vocab:
                probability = (frequency[label][feature] + 1) / (classes[label] + 2)
                logprob[label] += math.log(probability if feature in row["features"] else 1 - probability)
        results.append({"case_id": row["case_id"], "expected": row["expected"],
                        "decision": max(scores.DECISIONS, key=logprob.get)})
    return results


def baseline_summary(rows, eligible, total):
    metric = confusion(rows)
    recalls = [ratio(metric["matrix"][label][label], sum(metric["matrix"][label].values())) for label in scores.DECISIONS]
    present = [v for v in recalls if v is not None]
    return {**metric, "macro_class_recall": sum(present) / len(present) if present else None,
            "eligible": eligible, "total": total, "excluded_or_unscored": total - len(rows)}


def baselines(sets, metadata, targets):
    train = sets["train"]
    groups = components({rid: meta for split in metadata.values() for rid, meta in split.items()})
    train_groups = {groups[c["case_id"]] for c in train}
    result = {}
    for mode in FEATURE_SETS:
        prepared = {}
        for split, cases in sets.items():
            prepared[split] = []
            for case in cases:
                rid = case["case_id"]
                values = case_features(case, metadata[split][rid], targets[split].get(rid), mode)
                if values is not None:
                    prepared[split].append({"case_id": rid, "expected": case["expected_decision"], "features": values})
        fitting = prepared["train"]
        folds = {rid: int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 for rid, group in groups.items()}
        oof = []
        for fold in range(5):
            fit = [row for row in fitting if folds[row["case_id"]] != fold]
            held = [row for row in fitting if folds[row["case_id"]] == fold]
            if fit and held:
                oof.extend(predict(fit, held))
        external = {}
        for split in ("validation", "development"):
            test = [row for row in prepared[split] if groups[row["case_id"]] not in train_groups]
            external[split] = baseline_summary(predict(fitting, test) if fitting else [], len(test), len(sets[split]))
        result[mode] = {"train_grouped_oof": baseline_summary(oof, len(fitting), len(train)), "external": external,
                        "fit_cases": len(fitting), "fit_groups": len(train_groups),
                        "privileged_target_features": mode == "geometry"}
    return {"method": "Laplace-smoothed presence Naive Bayes; 5 repository/advisory-component folds; no tuning",
            "interpretation": "exploratory shortcut probes; geometry is oracle-only; metadata includes discovery source",
            "probes": result}


def duplicate_report(sets):
    exact, normalized, buckets = defaultdict(list), defaultdict(list), defaultdict(list)
    shingles, labels = {}, {}
    totals = Counter()
    for split, cases in sets.items():
        for case in cases:
            key = (split, case["case_id"])
            language, text = case["language"], case["code"]
            exact[(language, hashlib.sha256(text.encode()).hexdigest())].append(key)
            normalized[(language, code.normalized_sha256(language, text))].append(key)
            tokens = re.findall(r"\w+|[^\s\w]", text)
            grams = {hashlib.sha256("\0".join(tokens[i:i+5]).encode()).digest()[:8] for i in range(max(0, len(tokens) - 4))}
            shingles[key] = grams
            labels[key] = case["expected_decision"]
            for part in sorted(grams)[:4]:
                buckets[(language, part)].append(key)
            totals[split] += 1
    candidates = {tuple(sorted(pair)) for group in buckets.values() for pair in combinations(group, 2)}
    near, conflicts = Counter(), 0
    for a, b in sorted(candidates):
        left, right = shingles[a], shingles[b]
        if min(len(left), len(right)) < 0.85 * max(len(left), len(right)):
            continue
        if len(left & right) / len(left | right) >= 0.85:
            near[a[0] + "/" + b[0]] += 1
            conflicts += labels[a] != labels[b]

    def summarize(groups):
        counts, contradictory = Counter(), 0
        for members in groups.values():
            for a, b in combinations(members, 2):
                counts["/".join(sorted((a[0], b[0])))] += 1
                contradictory += labels[a] != labels[b]
        return {"pair_counts": dict(counts), "different_labels": contradictory}

    return {"cases": dict(totals), "exact_code": summarize(exact), "normalized_code": summarize(normalized),
            "near_duplicate_candidates": len(candidates), "near_duplicate_pairs": dict(near),
            "near_duplicate_different_labels": conflicts,
            "method": "same-language 5-token shingles; 4 bottom-hash candidates; Jaccard >= 0.85; approximate recall",
            "interpretation": "similar code with different labels requires context review; no labels repaired"}


def dataset_report(sets, metadata, targets, bundle):
    report = {}
    for split, cases in sets.items():
        rows = [metadata[split][c["case_id"]] for c in cases]
        concentration = {}
        for key in ("repository", "advisory", "source"):
            counts = Counter(row[key] for row in rows)
            concentration[key] = {"groups": len(counts), "largest_share": ratio(max(counts.values(), default=0), len(rows)),
                                  "top5_share": ratio(sum(sorted(counts.values(), reverse=True)[:5]), len(rows))}
        evidence = Counter(str(bundle.manifest[c["case_id"]]["label"].get("evidence_source") or "unknown") for c in cases)
        report[split] = {"n": len(cases), "labels": dict(Counter(c["expected_decision"] for c in cases)),
                         "languages": dict(Counter(r["language"] for r in rows)),
                         "sources": dict(Counter(r["source"] for r in rows)), "kinds": dict(Counter(r["kind"] for r in rows)),
                         "contexts": dict(Counter(r["context"] for r in rows)), "evidence_sources": dict(evidence),
                         "concentration": concentration, "code_lines": distribution([r["lines"] for r in rows]),
                         "resolved_regions": len(targets[split])}
    report["overlap"] = {a + "/" + b: {
        key: len({r[key] for r in metadata[a].values()} & {r[key] for r in metadata[b].values()})
        for key in ("repository", "advisory")} for a, b in combinations(sets, 2)}
    report["semantic_adjudication"] = {"status": "unavailable", "reason": "metadata and similarity cannot establish semantic correctness or visible sufficiency"}
    return report
