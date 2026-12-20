"""Surface features and CPU baselines for pair-structured detection items (Garden v8.1 Phase A3).

Every scorer returns a number where *higher means "more likely vulnerable"*. They read only the
model-visible fields (code, context, file) and never a label, so they measure how much of a cohort's
ranking signal is reachable without any understanding of program semantics.

Metrics match sentinel.ess.ess1 exactly (ties count 0.5): matched-pair AUC (vulnerable vs corrected of the
same family), cross-pair AUC (vulnerable vs corrected of different families) and ROC AUC.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable

GUARD = re.compile(r"^\s*(?:\}\s*)?(?:if|elif|else\s+if|unless|switch|case|guard|when|match)\b|\?\s*[^:]+:|\bassert\b")
EXIT = re.compile(r"\b(?:throw|raise|panic\s*\(|abort\s*\(|os\.Exit|process\.exit|return\s+(?:err\b|nil,\s*\w*[Ee]rr|false\b|None\b|null\b|-1\b))")
SAFEGUARD = re.compile(r"(?i)(saniti[sz]|escap|validat|verif|check|allow|deny|forbid|permi|authori[sz]|authent|limit|max|clean|"
                       r"normali[sz]|quote|encod|safe|trust|whitelist|blacklist|blocklist|strict|secur|restrict|clamp|bound)")
SINK = re.compile(r"(?i)\b(exec\w*|eval|system|spawn\w*|popen|subprocess|shell|query|raw|sql|open|readfile\w*|writefile\w*|"
                  r"redirect|innerhtml|html|render\w*|template|unmarshal\w*|deserializ\w*|pickle|loads|yaml|request\w*|fetch|"
                  r"http\w*|join|resolve|command|unlink|remove|rename|chmod|send\w*|write\w*|url\w*|path\w*)\b")
COMMENT = re.compile(r"^\s*(?:#|//|/\*|\*|--|\"\"\"|''')")
SECURITY_WORDS = re.compile(r"(?i)\b(secur\w*|vulnerab\w*|attack\w*|malicious|saniti[sz]\w*|escap\w*|inject\w*|travers\w*|"
                            r"xss|csrf|ssrf|cve|exploit\w*|unsafe|untrusted|validat\w*)\b")
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\S")


def features(code: str, context: str | None = None) -> dict[str, float]:
    lines = code.split("\n")
    comment = [l for l in lines if COMMENT.match(l)]
    body = [l for l in lines if not COMMENT.match(l)]
    text = "\n".join(body)
    return {
        "code_lines": float(len(lines)),
        "code_chars": float(len(code)),
        "blank_lines": float(sum(not l.strip() for l in lines)),
        "guards": float(sum(bool(GUARD.search(l)) for l in body)),
        "exits": float(len(EXIT.findall(text))),
        "safeguard_words": float(len(SAFEGUARD.findall(text))),
        "sink_words": float(len(SINK.findall(text))),
        "comment_security_words": float(sum(len(SECURITY_WORDS.findall(l)) for l in comment)),
        "context_chars": float(len(context or "")),
    }


# higher = "more likely vulnerable" under the shortcut hypothesis named by the key
SCORERS: dict[str, Callable[[dict[str, float]], float]] = {
    "shorter_is_vulnerable": lambda f: -f["code_lines"],
    "fewer_guards_is_vulnerable": lambda f: -f["guards"],
    "fewer_exits_is_vulnerable": lambda f: -f["exits"],
    "fewer_safeguard_words_is_vulnerable": lambda f: -f["safeguard_words"],
    "more_sink_words_is_vulnerable": lambda f: f["sink_words"],
    "fewer_comment_security_words_is_vulnerable": lambda f: -f["comment_security_words"],
    "fewer_blank_lines_is_vulnerable": lambda f: -f["blank_lines"],
}


def _wins(a: float, b: float) -> float:
    return 1.0 if a > b else 0.5 if a == b else 0.0


def pair_metrics(items: list[dict[str, Any]], scores: dict[str, float]) -> dict[str, Any]:
    """items: {item_id, family_id, decision}; finding vs no_finding only (abstain items are ignored)."""
    pos = [i for i in items if i["decision"] == "finding" and i["item_id"] in scores]
    neg = [i for i in items if i["decision"] == "no_finding" and i["item_id"] in scores]
    by_family: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for i in pos + neg:
        by_family[i["family_id"]][i["decision"]].append(i["item_id"])
    matched = [_wins(scores[v], scores[n]) for f in by_family.values() for v in f["finding"] for n in f["no_finding"]]
    cross = total = 0.0
    neg_scores = sorted(scores[n["item_id"]] for n in neg)
    # cross-pair AUC = all-pairs AUC minus same-family pairs, computed exactly in O(n log n)
    import bisect
    all_wins = 0.0
    for v in pos:
        s = scores[v["item_id"]]
        lo, hi = bisect.bisect_left(neg_scores, s), bisect.bisect_right(neg_scores, s)
        all_wins += lo + 0.5 * (hi - lo)
    same_wins = sum(matched)
    same_pairs = len(matched)
    total = len(pos) * len(neg) - same_pairs
    cross = (all_wins - same_wins) / total if total else None
    return {"positives": len(pos), "negatives": len(neg), "families": len(by_family),
            "matched_pair_auc": sum(matched) / len(matched) if matched else None,
            "cross_pair_auc": cross,
            "roc_auc": all_wins / (len(pos) * len(neg)) if pos and neg else None}


def scorer_table(items: list[dict[str, Any]], feats: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {name: pair_metrics(items, {k: fn(f) for k, f in feats.items()}) for name, fn in SCORERS.items()}


# ---------------------------------------------------------------------------------------------
# Learned surface baselines (trained on one cohort, applied to another; or family-grouped CV)
# ---------------------------------------------------------------------------------------------
def fold_of(family_id: str, folds: int = 5) -> int:
    return int(hashlib.sha256(f"gv81-fold:{family_id}".encode()).hexdigest(), 16) % folds


class NaiveBayes:
    """Multinomial naive Bayes (vulnerable vs corrected) over code and context tokens, Laplace smoothing."""

    def __init__(self) -> None:
        self.counts = {"finding": Counter(), "no_finding": Counter()}

    @staticmethod
    def tokens(item: dict[str, Any]) -> Counter:
        return Counter(TOKEN.findall(item["code"] + "\n" + (item.get("context") or "")))

    def fit(self, rows: Iterable[tuple[dict[str, Any], str]]) -> "NaiveBayes":
        for item, decision in rows:
            if decision in self.counts:
                self.counts[decision].update(self.tokens(item))
        vocab = set(self.counts["finding"]) | set(self.counts["no_finding"])
        self.totals = {k: sum(v.values()) + len(vocab) + 1 for k, v in self.counts.items()}
        return self

    def score(self, item: dict[str, Any]) -> float:
        s = 0.0
        for tok, n in self.tokens(item).items():
            s += n * (math.log((self.counts["finding"][tok] + 1) / self.totals["finding"])
                      - math.log((self.counts["no_finding"][tok] + 1) / self.totals["no_finding"]))
        return s


class Logistic:
    """L2-regularized logistic regression on standardized log1p surface features (plain gradient descent)."""

    def __init__(self, keys: list[str], l2: float = 1e-2, steps: int = 400, lr: float = 0.5) -> None:
        self.keys, self.l2, self.steps, self.lr = keys, l2, steps, lr

    def _x(self, f: dict[str, float]) -> list[float]:
        return [(math.log1p(max(f[k], 0.0)) - self.mu[i]) / self.sd[i] for i, k in enumerate(self.keys)]

    def fit(self, rows: list[tuple[dict[str, float], int]]) -> "Logistic":
        raw = [[math.log1p(max(f[k], 0.0)) for k in self.keys] for f, _ in rows]
        n = len(raw)
        self.mu = [sum(r[i] for r in raw) / n for i in range(len(self.keys))]
        self.sd = [math.sqrt(sum((r[i] - self.mu[i]) ** 2 for r in raw) / n) or 1.0 for i in range(len(self.keys))]
        xs = [self._x(f) for f, _ in rows]
        ys = [y for _, y in rows]
        self.w, self.b = [0.0] * len(self.keys), 0.0
        for _ in range(self.steps):
            gw, gb = [0.0] * len(self.keys), 0.0
            for x, y in zip(xs, ys):
                z = self.b + sum(wi * xi for wi, xi in zip(self.w, x))
                p = 1 / (1 + math.exp(-max(min(z, 30), -30)))
                for i, xi in enumerate(x):
                    gw[i] += (p - y) * xi
                gb += p - y
            self.w = [wi - self.lr * (g / n + self.l2 * wi) for wi, g in zip(self.w, gw)]
            self.b -= self.lr * gb / n
        return self

    def score(self, f: dict[str, float]) -> float:
        return self.b + sum(wi * xi for wi, xi in zip(self.w, self._x(f)))


FEATURE_KEYS = ["code_lines", "code_chars", "blank_lines", "guards", "exits", "safeguard_words", "sink_words",
                "comment_security_words", "context_chars"]


def grouped_cv(items: list[dict[str, Any]], inputs: dict[str, dict[str, Any]], feats: dict[str, dict[str, float]],
               folds: int = 5) -> dict[str, Any]:
    """Family-grouped cross-validation of the lexical and surface models within one cohort."""
    labelled = [i for i in items if i["decision"] in ("finding", "no_finding")]
    nb_scores: dict[str, float] = {}
    lr_scores: dict[str, float] = {}
    for k in range(folds):
        train = [i for i in labelled if fold_of(i["family_id"], folds) != k]
        test = [i for i in labelled if fold_of(i["family_id"], folds) == k]
        if not train or not test:
            continue
        nb = NaiveBayes().fit((inputs[i["item_id"]], i["decision"]) for i in train)
        lr = Logistic(FEATURE_KEYS).fit([(feats[i["item_id"]], int(i["decision"] == "finding")) for i in train])
        for i in test:
            nb_scores[i["item_id"]] = nb.score(inputs[i["item_id"]])
            lr_scores[i["item_id"]] = lr.score(feats[i["item_id"]])
    return {"lexical_naive_bayes": pair_metrics(items, nb_scores), "surface_logistic": pair_metrics(items, lr_scores)}


def transfer(train_items, train_inputs, train_feats, targets: dict[str, tuple]) -> dict[str, Any]:
    """Fit on one cohort (e.g. v8 train), score other cohorts (frozen v8 validation, ESS)."""
    labelled = [i for i in train_items if i["decision"] in ("finding", "no_finding")]
    nb = NaiveBayes().fit((train_inputs[i["item_id"]], i["decision"]) for i in labelled)
    lr = Logistic(FEATURE_KEYS).fit([(train_feats[i["item_id"]], int(i["decision"] == "finding")) for i in labelled])
    out = {}
    for name, (items, inputs, feats) in targets.items():
        out[name] = {"lexical_naive_bayes": pair_metrics(items, {k: nb.score(v) for k, v in inputs.items()}),
                     "surface_logistic": pair_metrics(items, {k: lr.score(v) for k, v in feats.items()})}
    out["surface_logistic_weights"] = dict(zip(FEATURE_KEYS, [round(w, 3) for w in lr.w]))
    return out
