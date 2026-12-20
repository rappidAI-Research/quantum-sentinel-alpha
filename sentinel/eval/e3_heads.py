"""E3-A/B heads and metrics on CPU: grouped cross-validation, validation-only thresholds and paired intervals.

Every head scores one code example at a time. The pair objective uses only verified vulnerable/fixed
twins: it asks a vulnerable function to score above its own fix. It never pulls unrelated examples with the
same label together.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import random

from sentinel.eval import decision_scores as scores, g1_compare as compare
from sentinel.eval.e3_features import complete_pairs

DECISIONS = scores.DECISIONS
FINDING, NO_FINDING = DECISIONS.index("finding"), DECISIONS.index("no_finding")
LINEAR_L2 = [1e-4, 1e-3, 1e-2, 1e-1]
DECAY = [1e-3, 1e-2]
OBJECTIVES = {"classification": 0.0, "classification_pair": 1.0}
HIDDEN = 64
STEPS = 200
LEARNING_RATE = 1e-3
DROPOUT = 0.1
FPR_TARGETS = [.05, .10, .15]
CAP = .15
REPLICATES = 2000
SEED = 1234
CV_METRICS = ("cross_pair_auc", "recall_at_fpr_0.15", "roc_auc")


def r4(value):
    return None if value is None else round(value, 4)


# --------------------------------------------------------------------------------------------
# Threshold-free discrimination (weights support the paired cluster bootstrap)
# --------------------------------------------------------------------------------------------


def finding_score(row):
    return row["logprob"]["finding"] - row["logprob"]["no_finding"]


def margin(row):
    lp = row["logprob"]
    return lp["finding"] - max(lp["no_finding"], lp["abstain"])


def _one(_row):
    return 1


def _u(pos, neg):
    """Mann-Whitney U of (score, weight) lists with ties counted half."""
    events = sorted([(s, 0, w) for s, w in neg if w] + [(s, 1, w) for s, w in pos if w])
    u = below = 0.0
    i = 0
    while i < len(events):
        j, wp, wn = i, 0.0, 0.0
        while j < len(events) and events[j][0] == events[i][0]:
            if events[j][1]:
                wp += events[j][2]
            else:
                wn += events[j][2]
            j += 1
        u += wp * (below + 0.5 * wn)
        below += wn
        i = j
    return u, sum(w for _, w in pos), sum(w for _, w in neg)


def _binary(rows, weight):
    pos = [(finding_score(r), weight(r)) for r in rows if r["expected"] == "finding"]
    neg = [(finding_score(r), weight(r)) for r in rows if r["expected"] == "no_finding"]
    return pos, neg


def roc_auc(rows, weight=_one):
    u, wp, wn = _u(*_binary(rows, weight))
    return u / (wp * wn) if wp and wn else None


def cross_pair_auc(rows, weight=_one):
    """Finding over no_finding cases, excluding each vulnerable case's own fixed twin (the DSO1 definition)."""
    u, wp, wn = _u(*_binary(rows, weight))
    twins = defaultdict(dict)
    for row in rows:
        if row.get("pair_id") and row["expected"] in ("finding", "no_finding"):
            twins[row["pair_id"]][row["expected"]] = row
    twin_u = twin_w = 0.0
    for pair in twins.values():
        if len(pair) == 2:
            v, f = pair["finding"], pair["no_finding"]
            w = weight(v) * weight(f)
            a, b = finding_score(v), finding_score(f)
            twin_w += w
            twin_u += w * (1.0 if a > b else 0.5 if a == b else 0.0)
    denominator = wp * wn - twin_w
    return (u - twin_u) / denominator if denominator > 0 else None


def recall_at_fpr(rows, target, weight=_one):
    """Tie-grouped ROC interpolation at an exact FPR on the operational margin (as `e2plus.recall_at_fpr`)."""
    groups = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        if row["expected"] in ("finding", "no_finding"):
            groups[margin(row)][row["expected"] == "no_finding"] += weight(row)
    positives = sum(g[0] for g in groups.values())
    negatives = sum(g[1] for g in groups.values())
    if not positives or not negatives:
        return None
    tp = fp = 0.0
    for value in sorted(groups, reverse=True):
        p, n = groups[value]
        next_tp, next_fp = tp + p, fp + n
        if next_fp / negatives > target:
            return (tp + (target * negatives - fp) / (next_fp - fp) * (next_tp - tp)) / positives
        tp, fp = next_tp, next_fp
    return tp / positives


def average_precision(rows):
    groups = defaultdict(lambda: [0, 0])
    for row in rows:
        if row["expected"] in ("finding", "no_finding"):
            groups[finding_score(row)][row["expected"] == "no_finding"] += 1
    positives = sum(g[0] for g in groups.values())
    if not positives:
        return None
    tp = fp = 0
    ap = 0.0
    for value in sorted(groups, reverse=True):
        p, n = groups[value]
        tp, fp = tp + p, fp + n
        if p:
            ap += p / positives * tp / (tp + fp)
    return ap


def discrimination(rows):
    return {"cross_pair_auc": cross_pair_auc(rows), "recall_at_fpr_0.15": recall_at_fpr(rows, CAP), "roc_auc": roc_auc(rows)}


# --------------------------------------------------------------------------------------------
# Rows, thresholds and full evaluation
# --------------------------------------------------------------------------------------------


def rows_for(examples, logprobs):
    return [{"case_id": e["id"], "expected": e["expected"], "language": e["language"], "pair_id": e["pair_id"],
             "cwe": e["cwe"], "source": e["source"], "logprob": {d: float(v) for d, v in zip(DECISIONS, lp)},
             "prefix_greedy": True, "greedy_in_decisions": True} for e, lp in zip(examples, logprobs, strict=True)]


def validation_bias(rows, cap=CAP):
    """E2's calibration rule without the generation clamp: maximum recall with FPR <= cap, chosen on Validation."""
    candidates = sorted({0.0, *(max(r["logprob"]["no_finding"], r["logprob"]["abstain"]) - r["logprob"]["finding"] + 1e-6
                               for r in rows)})
    best = None
    for bias in candidates:
        m = scores.decision_metrics([{**r, "biased": scores.with_bias(r, bias)} for r in rows], key="biased")
        if m["false_positive_rate"] is None or m["false_positive_rate"] > cap:
            continue
        key = (m["recall"] or 0.0, m["decision_accuracy"] or 0.0, -abs(bias))
        if best is None or key > best[0]:
            best = (key, bias)
    if best is None:
        raise ValueError("no validation threshold satisfies the FPR cap")
    return best[1]


def evaluate(rows, cases, bias):
    from sentinel.garden.audit import family_of

    decided = [{**r, "decision": scores.with_bias(r, bias)} for r in rows]
    m = scores.decision_metrics(decided)
    precision, recall = m["precision"], m["recall"]
    summary = compare.summaries(decided, cases)
    languages = {}
    for language in sorted({r["language"] for r in rows}):
        subset = [r for r in decided if r["language"] == language]
        part = scores.decision_metrics(subset)
        languages[language] = {"cases": part["cases"], "recall": part["recall"], "false_positive_rate": part["false_positive_rate"],
                               "roc_auc": r4(roc_auc(subset))}
    findings = [{**r, "family": family_of(r.get("cwe"))} for r in decided if r["expected"] == "finding"]
    return {
        "finding_bias": bias, "threshold_selected_on": "validation", "accuracy": m["decision_accuracy"],
        "precision": precision, "recall": recall,
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0,
        "false_positive_rate": m["false_positive_rate"], "abstention_recall": m["abstention_recall"],
        "predicted": m["predicted"], "roc_auc": r4(roc_auc(rows)), "pr_auc": r4(average_precision(rows)),
        "cross_pair_auc": summary["cross_pair_auc"], "matched_pair_auc": summary["matched_pair_auc"],
        "strict_ordering": summary["strict_ordering"],
        "recall_at_fpr": {f"{t:.2f}": r4(recall_at_fpr(rows, t)) for t in FPR_TARGETS},
        "by_language": languages, "findings_by_cwe_family": scores.breakdown(findings, "family"),
        "by_source": scores.breakdown(decided, "source"),
    }


def _quantile(values, q):
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def paired_intervals(cases, reference, candidate, replicates=None, seed=None):
    """Candidate minus reference, with a cluster bootstrap over complete pairs and single cases."""
    replicates, seed = REPLICATES if replicates is None else replicates, SEED if seed is None else seed
    pairs = defaultdict(set)
    for case in cases:
        if case.get("pair_id") and case["expected_decision"] in ("finding", "no_finding"):
            pairs[case["pair_id"]].add(case["expected_decision"])
    unit_of = {c["case_id"]: f"pair:{c['pair_id']}" if len(pairs.get(c.get("pair_id"), ())) == 2 else f"case:{c['case_id']}"
               for c in cases}
    if [r["case_id"] for r in reference] != [r["case_id"] for r in candidate] or set(unit_of) != {r["case_id"] for r in reference}:
        raise ValueError("paired intervals need the same cases in the same order")
    units = sorted(set(unit_of.values()))
    metrics = {"cross_pair_auc": cross_pair_auc, "roc_auc": roc_auc,
               "recall_at_fpr_0.15": lambda rows, weight=_one: recall_at_fpr(rows, CAP, weight)}
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(replicates):
        counts = Counter(rng.choice(units) for _ in units)

        def weight(row):
            return counts.get(unit_of[row["case_id"]], 0)

        for name, metric in metrics.items():
            a, b = metric(reference, weight), metric(candidate, weight)
            if a is not None and b is not None:
                draws[name].append(b - a)
    result = {}
    for name, metric in metrics.items():
        values = sorted(draws[name])
        delta = metric(candidate) - metric(reference)
        result[name] = {"delta": r4(delta), "ci95": [r4(_quantile(values, .025)), r4(_quantile(values, .975))],
                        "replicates": len(values), "ci_excludes_zero": bool(values) and (_quantile(values, .025) > 0 or _quantile(values, .975) < 0)}
    return result


# --------------------------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------------------------


def spec_id(spec):
    return json.dumps(spec, sort_keys=True)


def label_tensor(rows):
    import torch

    return torch.tensor([DECISIONS.index(r["expected"]) for r in rows], dtype=torch.long)


def standardizer(x):
    import torch

    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False)
    return mean, torch.where(std > 1e-6, std, torch.ones_like(std))


def build_head(spec, width):
    import torch

    nn = torch.nn
    if spec["head"] == "linear":
        return nn.Linear(width, len(DECISIONS))
    if spec["head"] == "mlp":
        return nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(width, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, len(DECISIONS)))
    if spec["head"] == "projected":
        return nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(width, HIDDEN, bias=False), nn.LayerNorm(HIDDEN),
                             nn.Linear(HIDDEN, len(DECISIONS)))
    raise ValueError(f"unknown head {spec['head']!r}")


def pair_loss(logits, pairs):
    """Each verified vulnerable example above its own fix on the finding-minus-no_finding logit."""
    import torch.nn.functional as F

    s = logits[:, FINDING] - logits[:, NO_FINDING]
    return F.softplus(-(s[pairs[:, 0]] - s[pairs[:, 1]])).mean()


def fit_head(spec, x, labels, pairs, seed):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    model = build_head(spec, x.shape[1])
    if spec["head"] == "linear":
        optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=200, history_size=20,
                                      line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), labels) + spec["l2"] * model.weight.pow(2).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
    else:
        weight = OBJECTIVES[spec["objective"]] if spec["head"] == "projected" else 0.0
        index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=spec["decay"])
        model.train()
        for _ in range(STEPS):
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, labels)
            if weight and len(index):
                loss = loss + weight * pair_loss(logits, index)
            loss.backward()
            optimizer.step()
    model.eval()
    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise ValueError("nonfinite head parameters")
    return model


def predict(model, x):
    import torch

    with torch.no_grad():
        return torch.log_softmax(model(x), dim=-1)


def cross_validate(specs, x, rows, folds, check=lambda: None, seed=None):
    """Out-of-fold discrimination per spec; one standardization per fold, shared by every spec."""
    seed = SEED if seed is None else seed
    labels = label_tensor(rows)
    results = {spec_id(s): [] for s in specs}
    for k in sorted(set(folds.values())):
        train = [i for i, r in enumerate(rows) if folds[r["id"]] != k]
        test = [i for i, r in enumerate(rows) if folds[r["id"]] == k]
        mean, scale = standardizer(x[train])
        xt, xv = (x[train] - mean) / scale, (x[test] - mean) / scale
        pairs = complete_pairs([rows[i] for i in train])
        for spec in specs:
            check()
            model = fit_head(spec, xt, labels[train], pairs, seed + k)
            held_out = rows_for([rows[i] for i in test], predict(model, xv).tolist())
            results[spec_id(spec)].append(discrimination(held_out))
    return {key: summarize_folds(values) for key, values in results.items()}


def fixed_scores_cv(logprobs, rows, folds):
    """Fold metrics of an untrained score (the decision-logit baseline) on the same folds."""
    values = []
    for k in sorted(set(folds.values())):
        test = [i for i, r in enumerate(rows) if folds[r["id"]] == k]
        values.append(discrimination(rows_for([rows[i] for i in test], [logprobs[i] for i in test])))
    return summarize_folds(values)


def summarize_folds(values):
    mean = {}
    for metric in CV_METRICS:
        present = [v[metric] for v in values if v[metric] is not None]
        mean[metric] = r4(sum(present) / len(present)) if present else None
    return {"folds": [{k: r4(v) for k, v in fold.items()} for fold in values], "mean": mean}


def cv_key(result, order=0):
    m = result["mean"]
    return (m["cross_pair_auc"] or 0.0, m["recall_at_fpr_0.15"] or 0.0, m["roc_auc"] or 0.0, -order)


def refit(spec, x_train, rows, seed=None):
    """Standardize on all training examples and fit once; returns (model, mean, scale)."""
    seed = SEED + 100 if seed is None else seed
    mean, scale = standardizer(x_train)
    model = fit_head(spec, (x_train - mean) / scale, label_tensor(rows), complete_pairs(rows), seed)
    return model, mean, scale


def head_state(model, mean, scale):
    state = {f"head.{k}": v.detach().contiguous() for k, v in model.state_dict().items()}
    return {**state, "standardize.mean": mean.contiguous(), "standardize.scale": scale.contiguous()}
