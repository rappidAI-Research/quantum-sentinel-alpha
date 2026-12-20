"""E3-D2: extended structured thinking, with a 1024-token reasoning budget instead of 256 and Validation first.

Everything except the reasoning budget is identical to E3-D: the historical E2 Step-200 adapter (verified
BF16), the E3-D structured prompt, greedy decoding with the verified KV cache, the separate 256-token
final-answer budget and the decision-prefix score. There is no 512-token step. Validation runs first.
Development runs only if the pre-registered continuation rule holds on the Validation report, and that
decision is frozen in `continuation.json` before any Development generation. The completed E3-D evaluation
and the historical E2 artifacts are read only. Reasoning and answer texts stay private on AWS; the
shareable files hold aggregates only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
import time

from sentinel.eval import decision_scores as scores, e3_features as features, e3_heads as heads, e3d
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.train.config import PROJECT_ROOT

VERSION = "e3d2-extended-thinking-v1"
ROOT = PROJECT_ROOT / "runs/eval/e3/d2-v1"
APPROVAL = "E3D2_GPU_APPROVED"
REASONING_TOKENS = 1024
FINAL_TOKENS = e3d.FINAL_TOKENS
E3D_BUDGETS = {"reasoning_tokens": 256, "final_tokens": 256}
SPLITS = ("validation", "development")
DEFAULT_HOURS = {"validation": 3.0, "development": 4.0}
CEILING_HOURS = 4.0
# Pre-registered: Development runs only if, on Validation, reasoning usually completes naturally and at
# least one effect against the direct E2 score is large enough to be worth a transfer check.
CONTINUATION = {"min_natural_termination": .5, "min_cross_pair_auc_gain": .01, "min_recall_at_fpr_0.15_gain": .03,
                "min_uncertain_net_recall": .03, "max_uncertain_net_false_positive_rate": .02}
GENERATED_KEYS = ("decision_accuracy", "precision", "recall", "f1", "false_positive_rate", "strict_recall",
                  "invalid_rate", "explicit_abstention_recall")
_MARK = r"(?:[-*•]\s+|\d+[.)]\s*|#{1,6}\s*)?"
_EMPH = r"(?:\*\*|__|\*|_)?"


# --------------------------------------------------------------------------------------------
# Reasoning completion, structure, cost and generated answers
# --------------------------------------------------------------------------------------------


def tolerant_fields(text):
    """The five labeled lines, allowing list markers, headings, emphasis and any letter case."""
    found = {field: bool(re.search(rf"(?im)^\s*{_MARK}{_EMPH}\s*{re.escape(field)}\s*{_EMPH}\s*:", text))
             for field in e3d.FIELDS}
    stated = re.search(rf"(?im)^\s*{_MARK}{_EMPH}\s*Decision\s*{_EMPH}\s*:\s*{_EMPH}\s*[\"'`]?\s*(finding|no[_ ]finding|abstain)\b", text)
    return {"fields": found, "complete": all(found.values()),
            "stated_decision": stated.group(1).lower().replace(" ", "_") if stated else None}


def termination(row):
    return "failure" if row["failure"] else "forced" if row["reasoning_budget_exhausted"] else "natural"


def _share(flags):
    flags = list(flags)
    return heads.r4(sum(bool(f) for f in flags) / len(flags)) if flags else None


def distribution(values):
    values = sorted(values)
    if not values:
        return None

    def at(q):
        return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]

    return {"mean": heads.r4(sum(values) / len(values)), "median": at(.5), "p90": at(.9), "max": values[-1]}


def completion(rows, scored):
    """Natural termination, forced transitions, failures and structure (strict E3-D parser and tolerant)."""
    kinds = Counter(termination(r) for r in rows)
    tolerant = [tolerant_fields(r["reasoning_text"]) for r in rows]
    return {
        "natural_termination": heads.r4(kinds["natural"] / len(rows)),
        "forced_transition": heads.r4(kinds["forced"] / len(rows)), "failure": heads.r4(kinds["failure"] / len(rows)),
        "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
        "structure_complete_strict": _share(r["structure"]["complete"] for r in rows),
        "structure_complete_tolerant": _share(t["complete"] for t in tolerant),
        "field_presence_tolerant": {f: _share(t["fields"][f] for t in tolerant) for f in e3d.FIELDS},
        "stated_decision_present": _share(t["stated_decision"] is not None for t in tolerant),
        "stated_matches_final_answer": _share(t["stated_decision"] == r["final_decision"] for t, r in zip(tolerant, rows)),
        "stated_matches_scored_decision": _share(t["stated_decision"] == s for t, s in zip(tolerant, scored)),
        "final_answer_valid": _share(r["final_valid"] for r in rows),
        "final_budget_exhausted": _share(r["final_budget_exhausted"] for r in rows),
    }


def cost(rows):
    return {"reasoning_tokens": distribution([r["reasoning_tokens"] for r in rows]),
            "final_tokens": distribution([r["final_tokens"] for r in rows]),
            "generated_tokens": distribution([r["reasoning_tokens"] + r["inserted_tokens"] + r["final_tokens"] for r in rows]),
            "seconds": distribution([r["seconds"] for r in rows]),
            "reasoning_cap_reached": _share(r["reasoning_tokens"] >= REASONING_TOKENS for r in rows)}


def generated_metrics(cases, rows):
    """QuickEval metrics of the unbiased greedy final answers (complete CWE and location outputs)."""
    from sentinel.eval.metrics import score
    from sentinel.eval.parse import parse_model_output

    predictions = [parse_model_output(r["final_text"], c).prediction for r, c in zip(rows, cases, strict=True)]
    metrics = score(cases, predictions).as_dict()
    return {k: metrics[k] for k in GENERATED_KEYS}


def _units(cases):
    pairs = {}
    for case in cases:
        if case.get("pair_id") and case["expected_decision"] in ("finding", "no_finding"):
            pairs.setdefault(case["pair_id"], set()).add(case["expected_decision"])
    return {c["case_id"]: f"pair:{c['pair_id']}" if len(pairs.get(c.get("pair_id"), ())) == 2 else f"case:{c['case_id']}"
            for c in cases}


def _decision_rates(rows, weight):
    def rate(subset, hit):
        total = sum(weight(r) for r in subset)
        return sum(weight(r) for r in subset if hit(r)) / total if total else None

    return {"recall": rate([r for r in rows if r["expected"] == "finding"], lambda r: r["decision"] == "finding"),
            "false_positive_rate": rate([r for r in rows if r["expected"] == "no_finding"], lambda r: r["decision"] == "finding"),
            "accuracy": rate(rows, lambda r: r["decision"] == r["expected"])}


def paired_decisions(cases, reference, candidate, replicates=None, seed=None):
    """Candidate minus reference decision rates with the same cluster bootstrap as `e3_heads.paired_intervals`."""
    replicates, seed = heads.REPLICATES if replicates is None else replicates, heads.SEED if seed is None else seed
    unit_of = _units(cases)
    if [r["case_id"] for r in reference] != [r["case_id"] for r in candidate] or set(unit_of) != {r["case_id"] for r in reference}:
        raise ValueError("paired decisions need the same cases in the same order")
    units = sorted(set(unit_of.values()))
    rng = random.Random(seed)
    draws = {k: [] for k in ("recall", "false_positive_rate", "accuracy")}
    for _ in range(replicates):
        counts = Counter(rng.choice(units) for _ in units)

        def weight(row):
            return counts.get(unit_of[row["case_id"]], 0)

        a, b = _decision_rates(reference, weight), _decision_rates(candidate, weight)
        for key in draws:
            if a[key] is not None and b[key] is not None:
                draws[key].append(b[key] - a[key])
    point_a, point_b = _decision_rates(reference, lambda _: 1), _decision_rates(candidate, lambda _: 1)
    result = {}
    for key, values in draws.items():
        values.sort()
        low, high = heads._quantile(values, .025), heads._quantile(values, .975)
        result[key] = {"delta": heads.r4(point_b[key] - point_a[key]), "ci95": [heads.r4(low), heads.r4(high)],
                       "ci_excludes_zero": low > 0 or high < 0}
    return result


# --------------------------------------------------------------------------------------------
# Reports and the continuation rule
# --------------------------------------------------------------------------------------------


def _reasoning_rows(examples, generated):
    return heads.rows_for(examples, [[g["logprob"][d] for d in scores.DECISIONS] for g in generated])


def split_report(examples, cases, direct, extended, previous, historical_generation=None):
    """Per split: E2 direct, E3-D2 and E3-D side by side with Validation-only thresholds and paired intervals."""
    new, old = e3d.report(examples, direct, extended), e3d.report(examples, direct, previous)
    result = {"thresholds": {"e3d2": new["thresholds"], "e3d": old["thresholds"]}}
    for split in examples:
        identity = [{"case_id": r["id"], "pair_id": r["pair_id"], "expected_decision": r["expected"]} for r in examples[split]]
        new_rows, old_rows = _reasoning_rows(examples[split], extended[split]), _reasoning_rows(examples[split], previous[split])
        decided = {
            "direct": [{**r, "decision": scores.with_bias(r, new["thresholds"]["direct"])} for r in direct[split]],
            "e3d2": [{**r, "decision": scores.with_bias(r, new["thresholds"]["reasoning"])} for r in new_rows],
            "e3d": [{**r, "decision": scores.with_bias(r, old["thresholds"]["reasoning"])} for r in old_rows],
            "e3d2_uncertain": e3d.combine(direct[split], new["thresholds"]["direct"], new_rows, new["thresholds"]["reasoning"],
                                          new["thresholds"]["uncertainty_band"]),
        }
        by_termination = {}
        for kind in ("natural", "forced", "failure"):
            subset = [row for row, g in zip(new_rows, extended[split]) if termination(g) == kind]
            by_termination[kind] = {"cases": len(subset), **({k: heads.r4(v) for k, v in heads.discrimination(subset).items()}
                                                            if subset else {})}
        part = new[split]
        result[split] = {
            "direct_e2": part["direct"],
            "e3d2": {key: part[key] for key in ("reasoning", "reasoning_on_uncertain", "incremental_versus_direct", "validity")},
            "e3d": {key: old[split][key] for key in ("reasoning", "reasoning_on_uncertain", "incremental_versus_direct",
                                                     "validity", "cost_per_case")},
            "paired": {"e3d2_minus_direct": part["paired_reasoning_minus_direct"],
                       "e3d2_minus_e3d": heads.paired_intervals(identity, old_rows, new_rows),
                       "decisions_e3d2_minus_direct": paired_decisions(identity, decided["direct"], decided["e3d2"]),
                       "decisions_e3d2_minus_e3d": paired_decisions(identity, decided["e3d"], decided["e3d2"]),
                       "decisions_e3d2_uncertain_minus_direct": paired_decisions(identity, decided["direct"], decided["e3d2_uncertain"])},
            "completion": completion(extended[split], [r["decision"] for r in decided["e3d2"]]),
            "completion_e3d_strict": {"natural_termination": heads.r4(sum(termination(g) == "natural" for g in previous[split]) / len(previous[split])),
                                      "structure_complete_strict": _share(g["structure"]["complete"] for g in previous[split])},
            "by_termination": by_termination,
            "cost": cost(extended[split]),
            "generated_final_answers_unbiased_greedy": generated_metrics(cases[split], extended[split]),
        }
        if split == "development" and historical_generation is not None:
            result[split]["historical_e2_calibrated_generation"] = {k: historical_generation[k] for k in GENERATED_KEYS
                                                                    if k in historical_generation}
    return result


def continuation(validation):
    """The pre-registered Development decision from the Validation part of `split_report`."""
    paired = validation["paired"]["e3d2_minus_direct"]
    uncertain = validation["e3d2"]["incremental_versus_direct"]["reasoning_on_uncertain"]
    gains = {"cross_pair_auc": paired["cross_pair_auc"]["delta"], "recall_at_fpr_0.15": paired["recall_at_fpr_0.15"]["delta"],
             "uncertain_net_recall": uncertain["net_recall"], "uncertain_net_false_positive_rate": uncertain["net_false_positive_rate"]}
    signals = {"cross_pair_auc": gains["cross_pair_auc"] >= CONTINUATION["min_cross_pair_auc_gain"],
               "recall_at_fpr_0.15": gains["recall_at_fpr_0.15"] >= CONTINUATION["min_recall_at_fpr_0.15_gain"],
               "uncertain_only": (gains["uncertain_net_recall"] >= CONTINUATION["min_uncertain_net_recall"]
                                  and gains["uncertain_net_false_positive_rate"] <= CONTINUATION["max_uncertain_net_false_positive_rate"])}
    natural = validation["completion"]["natural_termination"]
    return {"rule": CONTINUATION, "natural_termination": natural, "gains": gains, "signals": signals,
            "justified": natural >= CONTINUATION["min_natural_termination"] and any(signals.values())}


# --------------------------------------------------------------------------------------------
# Inputs (CPU), the completed E3-D reference and the approved GPU stages
# --------------------------------------------------------------------------------------------


def _read_cases(path, binding):
    rows = {}
    if not path.exists():
        return rows
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines) - 1:
                continue  # an interrupted final append
            raise
        if row["binding"] != binding:
            raise ValueError(f"{path.name} belongs to another plan")
        rows[row["result"]["case_id"]] = row["result"]
    return rows


def e3d_reference(examples, cohorts, historical):
    """The completed E3-D evaluation, read only: same prompt, budgets 256/256, cohorts and E2 reference."""
    from sentinel.eval import dso2_archive as archive
    from sentinel.garden.v7_semantics import safe_local_path

    root = safe_local_path(e3d.ROOT)
    plan, saved = archive.read(root / "plan.json"), archive.read(root / "shareable.json")
    binding, result = canonical_sha256(plan), saved.get("result") or {}
    if (plan.get("version") != e3d.VERSION or plan.get("prompt_sha256") != e3d.PROMPT_SHA256
            or plan.get("budgets") != E3D_BUDGETS or plan.get("decoding") != "greedy"
            or plan.get("cohorts") != cohorts or plan.get("historical_e2") != historical
            or saved.get("binding_sha256") != binding or saved.get("result_sha256") != canonical_sha256(result)
            or result.get("plan_sha256") != binding):
        raise ValueError("the completed E3-D evaluation is missing or not bound to the same prompt, budgets and cohorts")
    rows = _read_cases(root / "cases.jsonl", binding)
    missing = [e["id"] for split in examples for e in examples[split] if e["id"] not in rows]
    if missing:
        raise ValueError(f"the E3-D evaluation lacks {len(missing)} cases")
    return {"plan_sha256": binding, "shareable_sha256": archive.digest(root / "shareable.json"), "result": result,
            "rows": {split: [rows[e["id"]] for e in examples[split]] for split in examples}}


def inputs(tokenizer_dir, hourly):
    from sentinel.eval import g0, g1_compatibility, runner
    from sentinel.eval.controlled import ThinkingTransition
    from sentinel.garden.v7_semantics import safe_local_path

    git = runner.git_state()
    if not git["commit"] or git["dirty"] is not False:
        raise ValueError("E3-D2 requires a clean committed checkout")
    work = g0.inputs()  # governed cohorts and the verified historical E2 Step 200; no protected split
    tokenizer, tokens = g1_compatibility.load_tokenizer(safe_local_path(Path(tokenizer_dir)), offline=True)
    transition = ThinkingTransition.from_tokenizer(tokenizer, tokens["stop_ids"])
    examples = {s: [features.case_example(c, s) for c in work["cohorts"][s].cases] for s in SPLITS}
    longest = max(len(tokenizer(tokenizer.apply_chat_template(e3d.messages(c), tokenize=False, add_generation_prompt=True,
                                                               enable_thinking=True), add_special_tokens=False)["input_ids"])
                  for s in SPLITS for c in work["cohorts"][s].cases)
    if longest + REASONING_TOKENS + len(transition.forced_suffix) + FINAL_TOKENS > tokens["context_tokens"]:
        raise ValueError("a prompt with both budgets does not fit the pinned context")
    reference = e3d_reference(examples, work["binding"]["cohorts"], work["binding"]["historical_e2"])
    estimate = {}
    for split in SPLITS:
        measured = reference["result"][split]["cost_per_case"]
        rate = (measured["reasoning_tokens"] + measured["final_tokens"]) / measured["seconds"]
        hours = len(examples[split]) * (REASONING_TOKENS + len(transition.forced_suffix) + FINAL_TOKENS) / rate / 3600 + .1
        estimate[split] = {"cases": len(examples[split]), "e3d_measured_tokens_per_second": heads.r4(rate),
                           "upper_bound_hours": round(hours, 2), "upper_bound_usd": round(hours * hourly, 2),
                           "default_budget_hours": DEFAULT_HOURS[split],
                           "default_budget_covers_upper_bound": hours <= DEFAULT_HOURS[split]}
    plan = {"version": VERSION, "git": git, "e2_adapter_weights_sha256": work["e2_identity"]["weights_sha256"],
            "prompt": {"e3d_prompt_sha256": e3d.PROMPT_SHA256, "unchanged_from_e3d": True},
            "budgets": {"reasoning_tokens": REASONING_TOKENS, "final_tokens": FINAL_TOKENS, "e3d": E3D_BUDGETS},
            "decoding": "greedy with the verified KV cache, as E3-D", "uncertain_share": e3d.UNCERTAIN_SHARE,
            "cohorts": work["binding"]["cohorts"], "historical_e2": work["binding"]["historical_e2"], "tokenizer": tokens,
            "transition": {"opener": transition.opener, "closer": transition.closer, "forced_suffix": list(transition.forced_suffix)},
            "e3d_reference": {"plan_sha256": reference["plan_sha256"], "shareable_sha256": reference["shareable_sha256"]},
            "order": "validation first; development only if continuation.json is justified", "continuation_rule": CONTINUATION,
            "hourly_usd": hourly, "estimate": estimate, "ceiling_hours_per_split": CEILING_HOURS}
    return {"plan": plan, "examples": examples, "work": work, "transition": transition, "tokens": tokens, "reference": reference}


def generate(root, state, split, check):
    """Resumable per-case generation; complete splits never load the model."""
    from sentinel.eval import e3, g0

    binding = canonical_sha256(state["plan"])
    path = root / split / "cases.jsonl"
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    done = _read_cases(path, binding)
    cases = state["work"]["cohorts"][split].cases
    if any(c["case_id"] not in done for c in cases):
        tokens = state["tokens"]
        backend = e3.E3Backend(g0.load_train_config(g0.E2_CONFIG), state["work"]["e2_adapter"], tokens)
        backend.load()
        if backend.adapter_info["weights_sha256"] != state["plan"]["e2_adapter_weights_sha256"]:
            raise ValueError("E2 adapter bytes changed since the CPU plan")
        pad = backend._tokenizer.pad_token_id if backend._tokenizer.pad_token_id is not None else tokens["stop_ids"][0]
        with path.open("a", encoding="utf-8") as stream:
            for index, case in enumerate(cases):
                if case["case_id"] in done:
                    continue
                check(index, len(cases))
                done[case["case_id"]] = e3d.reason(backend._model, backend._tokenizer, state["transition"], tokens["stop_ids"],
                                                   tokens["e2_decision_token_ids"], case, reasoning_tokens=REASONING_TOKENS,
                                                   final_tokens=FINAL_TOKENS, pad_id=pad, keep_text=True)
                stream.write(json.dumps({"binding": binding, "result": done[case["case_id"]]}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                if (index + 1) % 16 == 0:
                    print(f"E3-D2 {split}: {sum(c['case_id'] in done for c in cases)}/{len(cases)}", flush=True)
        backend = None
        g0.release_gpu()
    return [done[c["case_id"]] for c in cases]


def _direct(state, splits):
    return {s: heads.rows_for(state["examples"][s], [[r["logprob"][d] for d in scores.DECISIONS]
                                                     for r in state["work"]["reference"][s]["rows"]]) for s in splits}


def _publish_result(path, binding, result):
    from sentinel.eval import e2plus

    e2plus._publish(path, {"binding_sha256": binding, "result": result, "result_sha256": canonical_sha256(result)})


def justified(root, binding):
    from sentinel.eval import dso2_archive as archive

    path = root / "continuation.json"
    if not path.is_file():
        return False
    decision = archive.read(path)
    return decision.get("plan_sha256") == binding and decision.get("justified") is True


def _work(args, root, check):
    from sentinel.eval import e2plus

    state = inputs(args.tokenizer_dir, args.hourly_usd)
    plan, binding = state["plan"], canonical_sha256(state["plan"])
    e2plus._publish(root / "plan.json", plan)
    if args.stage == "preflight":
        print(json.dumps({"status": "E3-D2 CPU plan verified", "plan_sha256": binding, "estimate": plan["estimate"],
                          "e3d_reference": plan["e3d_reference"]}, sort_keys=True))
        return
    examples, cases = state["examples"], {s: state["work"]["cohorts"][s].cases for s in SPLITS}
    previous = state["reference"]["rows"]
    if args.split == "validation":
        extended = {"validation": generate(root, state, "validation", check)}
        report = split_report({"validation": examples["validation"]}, cases, _direct(state, ["validation"]), extended,
                              {"validation": previous["validation"]})
        decision = continuation(report["validation"])
        result = {"status": "validation-complete", "protocol": VERSION, "plan_sha256": binding,
                  "e3d_reference": plan["e3d_reference"], **report, "continuation": decision}
        _publish_result(root / "validation-shareable.json", binding, result)
        e2plus._publish(root / "continuation.json", {"plan_sha256": binding, **decision,
                                                     "validation_result_sha256": canonical_sha256(result)})
        print(f"E3-D2 Validation complete; continuation justified: {decision['justified']}")
        return
    if not justified(root, binding):
        raise ValueError("Development needs a completed Validation stage whose continuation.json is justified")
    extended = {"validation": generate(root, state, "validation", lambda *_: None),
                "development": generate(root, state, "development", check)}
    report = split_report(examples, cases, _direct(state, SPLITS), extended, previous, state["work"]["e2_generation"]["metrics"])
    result = {"status": "completed", "protocol": VERSION, "plan_sha256": binding, "e3d_reference": plan["e3d_reference"],
              **report, "development_is_exploratory": True, "generated_reasoning_is_not_ground_truth": True}
    _publish_result(root / "shareable.json", binding, result)
    print(f"E3-D2 complete: {root / 'shareable.json'}")


def _hours(args):
    """Per-split wall time for this invocation; the split's ledger enforces it across all attempts."""
    hours = DEFAULT_HOURS[args.split] if args.max_hours is None else args.max_hours
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (hours, args.hourly_usd)):
        raise ValueError("budget values must be finite and positive")
    if hours > CEILING_HOURS:
        raise ValueError(f"each E3-D2 split is capped at {CEILING_HOURS:g} h")
    return hours


def main(argv=None):
    from sentinel.eval import dso2, dso2_archive as archive
    from sentinel.eval.execution import EvaluationIncomplete, INCOMPLETE_EXIT_CODE, StopController
    from sentinel.eval.research_budget import locked_budget
    from sentinel.garden.v7_semantics import safe_local_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "_worker"))
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--max-hours", type=float, help="this split's wall-time cap across attempts (default 3 h / 4 h)")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    try:
        root = safe_local_path(ROOT)
        if args.stage == "preflight":
            if not math.isfinite(args.hourly_usd) or args.hourly_usd <= 0:
                raise ValueError("the hourly price must be finite and positive")
            _work(args, root, None)
            return 0
        if os.environ.get(APPROVAL) != "1":
            raise ValueError(f"E3-D2 GPU generation requires its own approval ({APPROVAL}=1)")
        if args.split is None:
            raise ValueError("choose --split validation or --split development")
        hours = _hours(args)
        cap = hours * args.hourly_usd
        if args.stage == "run":
            dso2.guard_tree(root)
            if not (root / "plan.json").is_file():
                raise ValueError("run the E3-D2 CPU preflight before GPU execution")
            plan = archive.read(root / "plan.json")
            if plan.get("hourly_usd") != args.hourly_usd:
                raise ValueError("the hourly price differs from the verified CPU plan")
            if args.split == "development" and not justified(root, canonical_sha256(plan)):
                raise ValueError("Development needs a completed Validation stage whose continuation.json is justified")
            final = root / ("validation-shareable.json" if args.split == "validation" else "shareable.json")
            if final.is_file():
                print(f"E3-D2 {args.split} already complete: {final}")
                return 0
            with locked_budget(root / args.split, cap, args.hourly_usd, hours, 60) as ledger:
                command = [sys.executable, "-B", "-m", "sentinel.eval.e3d2", "_worker", "--split", args.split,
                           "--tokenizer-dir", str(args.tokenizer_dir), "--hourly-usd", str(args.hourly_usd),
                           "--max-hours", str(hours)]
                return ledger.run(command, "evaluation", f"{VERSION}:{args.split}")
        started = time.monotonic()
        if (args.seconds is None or not math.isfinite(args.seconds) or not 0 < args.seconds <= hours * 3600
                or args.elapsed_before is None or not math.isfinite(args.elapsed_before) or args.elapsed_before < 0):
            raise ValueError("invalid experiment budget reservation")
        active = archive.read(root / args.split / "budget.json").get("active") or {}
        if (active.get("stage") != "evaluation" or active.get("name") != f"{VERSION}:{args.split}"
                or active.get("limit_seconds") != args.seconds):
            raise ValueError("E3-D2 worker has no active supervisor reservation")
        stop, deadline = StopController(), started + args.seconds

        def check(done, total):
            if stop.reason or time.monotonic() >= deadline:
                raise EvaluationIncomplete(stop.reason or "E3-D2 time budget", done, total, str(root / args.split))

        signal.setitimer(signal.ITIMER_REAL, args.seconds)
        try:
            with stop.signals(print):
                _work(args, root, check)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return 0
    except EvaluationIncomplete as exc:
        print(str(exc), file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        parser.exit(2, f"E3-D2 refused: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
