"""ESS-1: does realistically obtainable program context improve detection without leaking the answer?

Matched design: the same frozen pilot families and items under conditions A (isolated excerpt),
B (reconstructed context), C (context plus deterministic facts) and D (oracle context, diagnostic).
Arms: Ornith E2 Step 200 (primary), Qwen Q1 Step 200 and Step 346. A teacher model is prepared
but needs its own approval (provider, cost and data authorization).

Model-visible inputs are rebuilt from digest-pinned images and checked against committed hashes.
Every GPU run needs `ESS1_GPU_APPROVED=1` and runs under a persistent wall-time and cost ledger.
The criteria below are frozen in `PREREGISTRATION` before any inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel.ess import corpus
from sentinel.eval.io import PROJECT_ROOT

VERSION = "ess1-context-utility-v1"
DATA = PROJECT_ROOT / "data" / "ess" / "pilot_v1"
RUNS = PROJECT_ROOT / "runs" / "ess"
INPUTS = RUNS / "pilot_v1" / "inputs"
OUT = RUNS / "ess1"
ARMS = ("ornith_e2_step200", "qwen_q1_step200", "qwen_q1_step346")
PRIMARY_ARM = "ornith_e2_step200"
APPROVAL = "ESS1_GPU_APPROVED"
TEACHER_APPROVAL = "ESS1_TEACHER_APPROVED"
DEFAULT_HOURS, CEILING_HOURS = 3.0, 5.0
BOOTSTRAP_REPS, BOOTSTRAP_SEED = 2000, 20261208
MATCHED_FPRS = (0.05, 0.10, 0.15)
PREREGISTRATION = {
    "version": VERSION,
    "frozen_before_inference": True,
    "status": "exploratory pilot; underpowered for small effects; no hyperparameter or training decision is automatic",
    "unit": "vulnerability family (one CVE); vulnerable/corrected/insufficient variants are grouped",
    "conditions": {"A_isolated": "function under analysis only",
                   "B_context": "deterministic, label-blind reconstructed context (imports, constants, callees, callers)",
                   "C_context_facts": "B plus deterministic program-analysis facts and declared dependencies",
                   "D_oracle_context": "diagnostic upper bound: units touched by the fix plus B; never a primary result"},
    "primary_arm": PRIMARY_ARM,
    "primary_contrast": "C_context_facts minus A_isolated",
    "secondary_contrasts": ["B_context minus A_isolated", "C_context_facts minus B_context",
                            "D_oracle_context minus A_isolated (diagnostic)"],
    "primary_source": "teacher-forced decision scores (threshold-free); generated decisions are reported separately",
    "matched_fpr": 0.10,
    "advancement_signal": {
        "cross_pair_auc_gain": 0.05,
        "recall_at_matched_fpr_gain": 0.10,
        "max_unsupported_claim_rate_increase": 0.05,
        "consistency": "at least 60% of families with a non-negative change of the pair margin, and a positive "
                       "cross-pair AUC change in every language with at least 5 families",
        "replication": "the primary contrast also has a positive cross-pair AUC change on qwen_q1_step200",
        "rule": "all criteria on the primary arm; reported with family-cluster bootstrap 95% intervals",
    },
    "on_failure": "a missed signal is reported as such; it does not trigger more training",
    "uncertainty": f"paired family-cluster percentile bootstrap, {BOOTSTRAP_REPS} resamples, seed {BOOTSTRAP_SEED}",
    "baselines": ["code length (lines) of the function under analysis", "total prompt length (tokens)",
                  "lexical naive Bayes over code tokens, leave-one-family-out"],
    "contamination": "PatchEval cases and their upstream fixes are public; foundation pretraining may include them",
}


# ---------------------------------------------------------------------------------------------
# Corpus access
# ---------------------------------------------------------------------------------------------
def canonical(item: dict[str, Any]) -> str:
    keys = ("item_id", "condition", "language", "file", "context", "code")
    return json.dumps({k: item[k] for k in keys}, sort_keys=True, ensure_ascii=False)


def load_labels() -> dict[str, dict[str, Any]]:
    rows = [json.loads(l) for l in (DATA / "labels.jsonl").read_text().splitlines() if l.strip()]
    return {r["item_id"]: r for r in rows}


def load_inputs(condition: str, inputs_dir: Path = INPUTS) -> list[dict[str, Any]]:
    manifest = json.loads((DATA / "inputs_manifest.json").read_text())
    expected = manifest["conditions"][condition]
    path = inputs_dir / f"{condition}.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    got = {r["item_id"]: hashlib.sha256(canonical(r).encode()).hexdigest() for r in rows}
    if got != expected:
        raise ValueError(f"{path} differs from the frozen inputs manifest; rebuild with `ess materialize`")
    return rows


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def finding_score(lp: dict[str, float]) -> float:
    return lp["finding"] - lp["no_finding"]


def margin(lp: dict[str, float]) -> float:
    return lp["finding"] - max(lp["no_finding"], lp["abstain"])


def abstain_margin(lp: dict[str, float]) -> float:
    return lp["abstain"] - max(lp["finding"], lp["no_finding"])


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def score_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: {family, expected, logprob}; vulnerable = finding, corrected = no_finding, insufficient = abstain."""
    pos = [r for r in rows if r["expected"] == "finding"]
    neg = [r for r in rows if r["expected"] == "no_finding"]
    absn = [r for r in rows if r["expected"] == "abstain"]
    by_family = defaultdict(dict)
    for r in rows:
        by_family[r["family"]][r["expected"]] = r
    pairs = [(f["finding"], f["no_finding"]) for f in by_family.values() if "finding" in f and "no_finding" in f]
    wins = total = 0.0
    for v in pos:
        for n in neg:
            if v["family"] == n["family"]:
                continue
            a, b = finding_score(v["logprob"]), finding_score(n["logprob"])
            wins += 1.0 if a > b else 0.5 if a == b else 0.0
            total += 1
    out = {
        "families": len(by_family), "positives": len(pos), "negatives": len(neg), "abstain_items": len(absn),
        "roc_auc": _auc([finding_score(r["logprob"]) for r in pos], [finding_score(r["logprob"]) for r in neg]),
        "cross_pair_auc": wins / total if total else None,
        "matched_pair_auc": (sum(1.0 if finding_score(v["logprob"]) > finding_score(f["logprob"]) else 0.5
                                 if finding_score(v["logprob"]) == finding_score(f["logprob"]) else 0.0
                                 for v, f in pairs) / len(pairs)) if pairs else None,
        "strict_pair_ordering": (sum(margin(v["logprob"]) > 0 >= margin(f["logprob"]) for v, f in pairs) / len(pairs))
        if pairs else None,
        "pr_auc": _average_precision([(finding_score(r["logprob"]), 1) for r in pos] +
                                     [(finding_score(r["logprob"]), 0) for r in neg]),
        "argmax": _argmax_metrics(rows),
    }
    for t in MATCHED_FPRS:
        out[f"recall_at_fpr_{t:.2f}"] = recall_at_fpr([margin(r["logprob"]) for r in pos],
                                                      [margin(r["logprob"]) for r in neg], t)
    if absn:
        others = [abstain_margin(r["logprob"]) for r in pos + neg]
        out["abstain_auc"] = _auc([abstain_margin(r["logprob"]) for r in absn], others)
    return out


def recall_at_fpr(pos: list[float], neg: list[float], target: float) -> float | None:
    """Tie-grouped ROC interpolation at an exact FPR (as sentinel.eval.e3_heads.recall_at_fpr)."""
    if not pos or not neg:
        return None
    groups = defaultdict(lambda: [0, 0])
    for s in pos:
        groups[s][0] += 1
    for s in neg:
        groups[s][1] += 1
    tp = fp = 0
    for value in sorted(groups, reverse=True):
        p, n = groups[value]
        if (fp + n) / len(neg) > target:
            return (tp + (target * len(neg) - fp) / n * p) / len(pos) if n else tp / len(pos)
        tp, fp = tp + p, fp + n
    return tp / len(pos)


def _average_precision(scored: list[tuple[float, int]]) -> float | None:
    positives = sum(label for _, label in scored)
    if not positives:
        return None
    ap, tp, seen = 0.0, 0, 0
    for score, group in _groups(scored):
        p = sum(group)
        seen += len(group)
        tp += p
        ap += p * (tp / seen)
    return ap / positives


def _groups(scored):
    ordered = sorted(scored, key=lambda x: -x[0])
    i = 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        yield ordered[i][0], [label for _, label in ordered[i:j]]
        i = j


def _argmax_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    decided = [{**r, "decision": max(r["logprob"], key=r["logprob"].get)} for r in rows]
    return decision_metrics(decided)


def decision_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in rows if r["expected"] == "finding"]
    neg = [r for r in rows if r["expected"] == "no_finding"]
    absn = [r for r in rows if r["expected"] == "abstain"]
    tp = sum(r["decision"] == "finding" for r in pos)
    fp = sum(r["decision"] == "finding" for r in neg)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / len(pos) if pos else None
    return {
        "items": len(rows), "accuracy": sum(r["decision"] == r["expected"] for r in rows) / len(rows) if rows else None,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision and recall else 0.0 if precision is not None else None,
        "false_positive_rate": fp / len(neg) if neg else None,
        "abstention_recall": sum(r["decision"] == "abstain" for r in absn) / len(absn) if absn else None,
        "over_abstention": sum(r["decision"] == "abstain" for r in pos + neg) / len(pos + neg) if pos + neg else None,
        "invalid_rate": sum(r["decision"] == "invalid" for r in rows) / len(rows) if rows else None,
    }


_IDENT = re.compile(r"`([^`]{2,80})`|\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\(?)")
_WORDS = set("""the a an and or of to in on for with from by is are be this that it its as at not no only when
which while where into function code line lines input user value data request call calls called passed path file
argument arguments parameter parameters return returns variable string command query sql shell url html attacker
controlled untrusted without validation sanitization sanitized escaping escaped check checks vulnerable vulnerability
injection traversal directory redirect open cross site scripting xss csrf ssrf may can could allows allow leads""".split())


def unsupported_claims(evidence: str | None, visible: str) -> dict[str, Any]:
    """Identifier-like tokens of the evidence that do not occur in the model-visible input."""
    if not evidence:
        return {"checked": 0, "unsupported": 0}
    names = set()
    for quoted, bare in _IDENT.findall(evidence):
        token = (quoted or bare).rstrip("(")
        if quoted or ("_" in token or "." in token or any(c.isupper() for c in token[1:]) or bare.endswith("(")):
            if token.lower() not in _WORDS and len(token) >= 3:
                names.add(token)
    missing = {n for n in names if n not in visible and n.split(".")[-1] not in visible}
    return {"checked": len(names), "unsupported": len(missing)}


def generation_metrics(rows: list[dict[str, Any]], labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """rows: {item_id, family, expected, decision, cwe, start_line, end_line, evidence, visible}."""
    base = decision_metrics(rows)
    tps = [r for r in rows if r["expected"] == "finding" and r["decision"] == "finding"]
    def overlaps(r):
        spans = labels[r["item_id"]].get("localization") or []
        return r.get("start_line") is not None and any(r["start_line"] <= b and a <= r["end_line"] for a, b in spans)
    def cwe_ok(r):
        lab = labels[r["item_id"]]
        return r.get("cwe") in {lab.get("cwe"), *lab.get("alternate_cwes", [])}
    positives = sum(r["expected"] == "finding" for r in rows)
    claims = [unsupported_claims(r.get("evidence"), r.get("visible", "")) for r in rows if r["decision"] != "invalid"]
    checked = sum(c["checked"] for c in claims)
    return {**base,
            "strict_recall": sum(overlaps(r) and cwe_ok(r) for r in tps) / positives if positives else None,
            "localization_accuracy": sum(overlaps(r) for r in tps) / len(tps) if tps else None,
            "cwe_accuracy": sum(cwe_ok(r) for r in tps) / len(tps) if tps else None,
            "evidence_identifiers_checked": checked,
            "unsupported_claim_rate": sum(c["unsupported"] for c in claims) / checked if checked else None}


def _bootstrap(families: list[str], statistic, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED):
    rng = random.Random(seed)
    values = []
    for _ in range(reps):
        sample = [rng.choice(families) for _ in families]
        value = statistic(sample)
        if value is not None:
            values.append(value)
    if len(values) < reps * 0.9:
        return None
    values.sort()
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]


def contrast(rows_by_condition: dict[str, list[dict[str, Any]]], a: str, b: str, metric: str) -> dict[str, Any]:
    """Paired family-cluster bootstrap of metric(b) - metric(a)."""
    fam = sorted({r["family"] for r in rows_by_condition[a]})
    index = {c: defaultdict(list) for c in (a, b)}
    for c in (a, b):
        for r in rows_by_condition[c]:
            index[c][r["family"]].append(r)
    def value(condition, sample):
        rows = []
        for k, f in enumerate(sample):
            rows += [{**r, "family": f"{f}#{k}"} for r in index[condition][f]]
        return score_metrics(rows)[metric]
    def statistic(sample):
        x, y = value(a, sample), value(b, sample)
        return None if x is None or y is None else y - x
    point = statistic(fam)
    return {"contrast": f"{b} - {a}", "metric": metric, "estimate": point, "ci95": _bootstrap(fam, statistic)}


def family_changes(rows_by_condition: dict[str, list[dict[str, Any]]], a: str, b: str) -> dict[str, Any]:
    def pair_margin(rows):
        out = {}
        by = defaultdict(dict)
        for r in rows:
            by[r["family"]][r["expected"]] = r
        for f, d in by.items():
            if "finding" in d and "no_finding" in d:
                out[f] = finding_score(d["finding"]["logprob"]) - finding_score(d["no_finding"]["logprob"])
        return out
    ma, mb = pair_margin(rows_by_condition[a]), pair_margin(rows_by_condition[b])
    common = sorted(set(ma) & set(mb))
    deltas = {f: mb[f] - ma[f] for f in common}
    flips_up = sum(ma[f] <= 0 < mb[f] for f in common)
    flips_down = sum(mb[f] <= 0 < ma[f] for f in common)
    return {"families": len(common), "non_negative_share": sum(d >= 0 for d in deltas.values()) / len(common) if common else None,
            "ordering_gained": flips_up, "ordering_lost": flips_down, "deltas": deltas}


# ---------------------------------------------------------------------------------------------
# CPU baselines (actual results available before any GPU work)
# ---------------------------------------------------------------------------------------------
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\S")


def lexical_scores(items: list[dict[str, Any]], labels: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Leave-one-family-out multinomial naive Bayes (vulnerable vs corrected) over code tokens."""
    rows = [(i, labels[i["item_id"]]) for i in items if labels[i["item_id"]]["decision"] in ("finding", "no_finding")]
    tokens = {i["item_id"]: Counter(_TOKEN.findall(i["code"] + "\n" + (i["context"] or ""))) for i, _ in rows}
    scores = {}
    for item, label in rows:
        train = [(i, l) for i, l in rows if l["family_id"] != label["family_id"]]
        counts = {"finding": Counter(), "no_finding": Counter()}
        for i, l in train:
            counts[l["decision"]].update(tokens[i["item_id"]])
        vocab = set(counts["finding"]) | set(counts["no_finding"])
        totals = {k: sum(v.values()) + len(vocab) + 1 for k, v in counts.items()}
        s = 0.0
        import math
        for tok, n in tokens[item["item_id"]].items():
            s += n * (math.log((counts["finding"][tok] + 1) / totals["finding"])
                      - math.log((counts["no_finding"][tok] + 1) / totals["no_finding"]))
        scores[item["item_id"]] = s
    return scores


def baselines(budget: corpus.Budget | None = None) -> dict[str, Any]:
    labels = load_labels()
    result = {}
    for condition in corpus.CONDITIONS:
        items = load_inputs(condition)
        rows = [i for i in items if labels[i["item_id"]]["decision"] in ("finding", "no_finding")]
        def as_rows(score):
            return [{"family": labels[i["item_id"]]["family_id"], "expected": labels[i["item_id"]]["decision"],
                     "logprob": {"finding": score(i), "no_finding": 0.0, "abstain": -1e9}} for i in rows]
        lex = lexical_scores(items, labels)
        entries = {
            "code_lines_shorter_is_vulnerable": as_rows(lambda i: -len(i["code"].split("\n"))),
            "prompt_chars_shorter_is_vulnerable": as_rows(lambda i: -len(i["code"]) - len(i["context"] or "")),
            "lexical_naive_bayes_lofo": as_rows(lambda i: lex[i["item_id"]]),
        }
        if budget is not None:
            entries["prompt_tokens_shorter_is_vulnerable"] = as_rows(lambda i: -budget.tokens(i))
        result[condition] = {name: {k: v for k, v in score_metrics(r).items() if k in
                                    ("families", "roc_auc", "cross_pair_auc", "matched_pair_auc", "recall_at_fpr_0.10")}
                             for name, r in entries.items()}
    return result


# ---------------------------------------------------------------------------------------------
# GPU runs (approval and budget gated)
# ---------------------------------------------------------------------------------------------
def _backend(arm: str):
    """(backend, config, identity) of a historical arm, resolved exactly as the Q pipeline resolves it:
    E2 Step 200 through `g1_compare` (as `sentinel.eval.g0.inputs`), Q1 through `q.q1_checkpoint`."""
    from sentinel.eval import dso2, e2plus, g0, g1_compare, g1_compatibility, q
    from sentinel.eval import dso2_archive as archive
    from sentinel.eval.runner import GenerationSettings
    from sentinel.train.config import load_train_config

    foundation, source = q.ARMS[arm]
    cfg = load_train_config(q.FOUNDATIONS[foundation])
    if source[0] == "e2":
        archive.safe_path(cfg.output_dir / "run.json")
        dso2.guard_tree(cfg.output_dir / f"checkpoints/step-{g0.STEP:06d}")
        base = g1_compare.load_data(None, legacy=True)
        adapter, identity = g1_compare._pinned_checkpoint(g0.SEED, base, legacy=True, step=g0.STEP)
    elif source[0] == "q1":
        _, data, _ = q.q1_readiness()
        adapter, identity = q.q1_checkpoint(cfg, data, source[1])
    else:
        raise ValueError(f"{arm} is not a historical arm (Garden v8 arms resolve in sentinel.eval.garden_v8_eval)")
    tokenizer, proof = g1_compatibility.load_tokenizer(None, offline=True, config=cfg)
    generation = GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS)
    backend = q.QBackend(cfg, adapter, e2plus.RUNTIME, generation, proof, proof["stop_ids"])
    backend.label = f"ESS-1 {arm}"
    return backend, cfg, identity


def run_arm(arm: str, conditions: tuple[str, ...] = corpus.CONDITIONS, log=print, *, inputs_dir: Path | None = None,
            out_root: Path | None = None, loader=None, manifest: Path | None = None, backend_factory=None,
            arms: tuple[str, ...] = ARMS) -> Path:
    """Teacher-forced scores and greedy replies of one arm, resumable per item. Garden v8 reuses this loop for
    its frozen validation families and v8 arms (`out_root`, `loader`, `manifest`, `backend_factory`, `arms`)."""
    if os.environ.get(APPROVAL) != "1" and backend_factory is None:
        raise SystemExit(f"ESS-1 GPU inference needs {APPROVAL}=1 (separate approval)")
    if arm not in arms:
        raise SystemExit(f"unknown arm {arm}")
    from sentinel.eval import decision_scores as scores
    from sentinel.eval.parse import parse_model_output
    from sentinel.eval.prompt import PROMPT_VERSION, build_messages, prompt_sha256

    backend, cfg, identity = (backend_factory or _backend)(arm)
    backend.load()
    scorer = scores.HFDecisionScorer(backend, prompt_version=PROMPT_VERSION)
    out = (out_root or OUT) / arm
    out.mkdir(parents=True, exist_ok=True)
    header = {"version": VERSION, "arm": arm, "model_id": cfg.model_id, "revision": cfg.revision,
              "adapter_weights_sha256": identity.get("weights_sha256"), "prompt_sha256": prompt_sha256(PROMPT_VERSION),
              "decision_token_ids": scorer.ids, "inputs_manifest_sha256": hashlib.sha256(
                  (manifest or DATA / "inputs_manifest.json").read_bytes()).hexdigest(), "thinking": "disabled",
              "decoding": "greedy", "max_new_tokens": backend.generation.max_new_tokens}
    meta = out / "run.json"
    if meta.exists() and json.loads(meta.read_text()) != header:
        raise SystemExit(f"{meta} belongs to another configuration; move it aside instead of overwriting")
    meta.write_text(json.dumps(header, indent=1, sort_keys=True))
    for condition in conditions:
        path = out / f"{condition}.jsonl"
        done = {json.loads(l)["item_id"] for l in path.read_text().splitlines()} if path.exists() else set()
        for item in (loader(condition) if loader is not None else load_inputs(condition, inputs_dir or INPUTS)):
            if item["item_id"] in done:
                continue
            case = {"case_id": item["item_id"], **{k: item[k] for k in ("language", "file", "context", "code")}}
            scored = scorer(case)
            result = backend.generate(build_messages(case, PROMPT_VERSION))
            if result.interrupted:
                raise SystemExit("generation interrupted; rerun the same command to resume")
            parsed = parse_model_output(result.text, case)
            finding = parsed.prediction.get("finding") or {}
            row = {"item_id": item["item_id"], "condition": condition, "logprob": scored["logprob"],
                   "prefix_greedy": scored["prefix_greedy"], "decision": parsed.prediction["decision"],
                   "cwe": finding.get("cwe"), "start_line": finding.get("start_line"), "end_line": finding.get("end_line"),
                   "evidence": parsed.evidence, "output_sha256": hashlib.sha256(result.text.encode()).hexdigest()}
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        log(f"[ess1] {arm} {condition} complete")
    return out


def report(arms: tuple[str, ...] = ARMS, inputs_dir: Path | None = None) -> dict[str, Any]:
    labels = load_labels()
    visible = {c: {i["item_id"]: (i["code"] + "\n" + (i["context"] or "")) for i in load_inputs(c, inputs_dir or INPUTS)}
               for c in corpus.CONDITIONS}
    result = {"version": VERSION, "preregistration": PREREGISTRATION, "arms": {}}
    for arm in arms:
        out = OUT / arm
        if not (out / "run.json").exists():
            continue
        by_condition = {}
        generated = {}
        for condition in corpus.CONDITIONS:
            path = out / f"{condition}.jsonl"
            if not path.exists():
                continue
            rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            expected = {r["item_id"] for r in rows}
            if expected != set(visible[condition]):
                continue  # incomplete condition: reported as missing
            by_condition[condition] = [{"family": labels[r["item_id"]]["family_id"],
                                        "expected": labels[r["item_id"]]["decision"], "logprob": r["logprob"],
                                        "language": labels[r["item_id"]]["language"]} for r in rows]
            generated[condition] = generation_metrics(
                [{**r, "family": labels[r["item_id"]]["family_id"], "expected": labels[r["item_id"]]["decision"],
                  "visible": visible[condition][r["item_id"]]} for r in rows], labels)
        arm_result = {"scores": {c: score_metrics(r) for c, r in by_condition.items()}, "generated": generated,
                      "contrasts": [], "families": {}, "by_language": {}}
        for b in ("B_context", "C_context_facts", "D_oracle_context"):
            if "A_isolated" in by_condition and b in by_condition:
                for metric in ("cross_pair_auc", "recall_at_fpr_0.10", "matched_pair_auc", "strict_pair_ordering"):
                    arm_result["contrasts"].append(contrast(by_condition, "A_isolated", b, metric))
                changes = family_changes(by_condition, "A_isolated", b)
                arm_result["families"][b] = {k: v for k, v in changes.items() if k != "deltas"}
                for language in sorted({r["language"] for r in by_condition["A_isolated"]}):
                    sub = {c: [r for r in by_condition[c] if r["language"] == language] for c in ("A_isolated", b)}
                    fa, fb = score_metrics(sub["A_isolated"]), score_metrics(sub[b])
                    arm_result["by_language"].setdefault(b, {})[language] = {
                        "families": fa["families"],
                        "cross_pair_auc_change": None if fa["cross_pair_auc"] is None or fb["cross_pair_auc"] is None
                        else fb["cross_pair_auc"] - fa["cross_pair_auc"]}
        result["arms"][arm] = arm_result
    result["advancement"] = advancement(result)
    return result


def advancement(result: dict[str, Any]) -> dict[str, Any]:
    rule = PREREGISTRATION["advancement_signal"]
    primary = result["arms"].get(PRIMARY_ARM)
    if not primary or "C_context_facts" not in primary["scores"] or "A_isolated" not in primary["scores"]:
        return {"status": "not_evaluated"}
    def est(arm, metric):
        for c in arm["contrasts"]:
            if c["contrast"] == "C_context_facts - A_isolated" and c["metric"] == metric:
                return c["estimate"]
        return None
    auc, rec = est(primary, "cross_pair_auc"), est(primary, "recall_at_fpr_0.10")
    unsupported = [primary["generated"].get(c, {}).get("unsupported_claim_rate") for c in ("A_isolated", "C_context_facts")]
    langs = primary["by_language"].get("C_context_facts", {})
    replication = result["arms"].get("qwen_q1_step200")
    checks = {
        "cross_pair_auc_gain": auc is not None and auc >= rule["cross_pair_auc_gain"],
        "recall_at_matched_fpr_gain": rec is not None and rec >= rule["recall_at_matched_fpr_gain"],
        "unsupported_claims": None not in unsupported and unsupported[1] - unsupported[0] <= rule["max_unsupported_claim_rate_increase"],
        "consistency": (primary["families"].get("C_context_facts", {}).get("non_negative_share") or 0) >= 0.6
        and all(v["cross_pair_auc_change"] is not None and v["cross_pair_auc_change"] > 0
                for v in langs.values() if v["families"] >= 5),
        "replication": bool(replication) and (est(replication, "cross_pair_auc") or 0) > 0,
    }
    return {"status": "signal" if all(checks.values()) else "no_signal", "checks": checks,
            "estimates": {"cross_pair_auc_gain": auc, "recall_at_fpr_0.10_gain": rec}}


# ---------------------------------------------------------------------------------------------
# Teacher arm: prepared locally, never sent without separate approval
# ---------------------------------------------------------------------------------------------
# list prices per million tokens (input, output) at preparation time, for the estimate only
TEACHER_PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0)}
TEACHER_OUTPUT_TOKENS = 400  # decision JSON with evidence; thinking output is billed on top for these models
BATCH_DISCOUNT = 0.5


def teacher_requests(budget: corpus.Budget) -> dict[str, Any]:
    """Write the teacher prompts (public upstream code only, identical to the local arms) and estimate cost.

    Nothing is uploaded here. Sending them needs ESS1_TEACHER_APPROVED=1 plus a separately approved provider,
    model and data authorization; Garden code never enters these requests.
    """
    from sentinel.eval.prompt import PROMPT_VERSION, build_messages
    out = OUT / "teacher"
    out.mkdir(parents=True, exist_ok=True)
    rows, tokens = [], 0
    for condition in corpus.CONDITIONS:
        for item in load_inputs(condition):
            messages = build_messages(item, PROMPT_VERSION)
            n = budget.tokens(item)
            tokens += n
            rows.append({"custom_id": f"{condition}:{item['item_id']}", "system": messages[0]["content"],
                         "messages": messages[1:], "prompt_tokens_local_tokenizer": n})
    (out / "requests.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    output = len(rows) * TEACHER_OUTPUT_TOKENS
    estimate = {model: {"standard_usd": round(tokens / 1e6 * i + output / 1e6 * o, 2),
                        "batch_usd": round((tokens / 1e6 * i + output / 1e6 * o) * BATCH_DISCOUNT, 2)}
                for model, (i, o) in TEACHER_PRICES.items()}
    return {"requests": len(rows), "prompt_tokens_local_tokenizer": tokens, "assumed_output_tokens": output,
            "note": "the provider's tokenizer can count differently; thinking tokens are extra", "estimate": estimate,
            "approval": TEACHER_APPROVAL, "path": str(out / "requests.jsonl")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.ess.ess1")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("baselines")
    run = sub.add_parser("run")
    run.add_argument("--arm", required=True, choices=ARMS)
    run.add_argument("--max-hours", type=float, default=DEFAULT_HOURS)
    run.add_argument("--hourly-usd", type=float, default=1.861)
    sub.add_parser("report")
    sub.add_parser("protocol")
    sub.add_parser("teacher-requests")
    args = parser.parse_args(argv)
    if args.command == "protocol":
        print(json.dumps(PREREGISTRATION, indent=1))
    elif args.command == "teacher-requests":
        tok = os.environ.get("ESS_TOKENIZER_JSON")
        if not tok:
            raise SystemExit("set ESS_TOKENIZER_JSON to the pinned foundation tokenizer.json")
        print(json.dumps(teacher_requests(corpus.Budget(Path(tok))), indent=1))
    elif args.command == "baselines":
        tok = os.environ.get("ESS_TOKENIZER_JSON")
        print(json.dumps(baselines(corpus.Budget(Path(tok)) if tok else None), indent=1))
    elif args.command == "run":
        from sentinel.eval.research_budget import locked_budget
        hours = min(args.max_hours, CEILING_HOURS)
        root = OUT / "ledgers" / args.arm
        root.mkdir(parents=True, exist_ok=True)
        with locked_budget(root, hours * args.hourly_usd, args.hourly_usd, hours, 60):
            run_arm(args.arm)
    elif args.command == "report":
        result = report()
        path = OUT / "shareable.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        public = json.loads(json.dumps(result))
        for arm in public["arms"].values():
            for b in arm["families"].values():
                b.pop("deltas", None)
        path.write_text(json.dumps(public, indent=1, sort_keys=True))
        print(json.dumps(public["advancement"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
