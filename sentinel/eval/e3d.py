"""E3-D: bounded structured security reasoning before the decision (prepared; separately approved).

Greedy, short, structured reasoning in the native thinking block has five labeled lines: inputs and trust
boundaries, security conditions, visible evidence, missing context and decision. A hard reasoning budget and
a reserved final-answer budget apply. The classification decision is the decision-token score after the
reasoning, read at the same decision prefix as the direct E2 score, so both are compared on equal terms. The
generated final answer measures validity. Modes are direct, reasoning-assisted, and reasoning only on cases
whose direct score is near the Validation threshold. Generated reasoning is never used as ground truth.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

from sentinel.eval import decision_scores as scores, e3_features as features, e3_heads as heads
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.prompt import PROMPT_VERSION, SYSTEM_PROMPT_V2, build_messages
from sentinel.train.config import PROJECT_ROOT
from sentinel.train.data import DECISION_PREFIX

VERSION = "e3d-structured-reasoning-v1"
ROOT = PROJECT_ROOT / "runs/eval/e3/d-v1"
APPROVAL = "E3D_GPU_APPROVED"
REASONING_TOKENS = 256
FINAL_TOKENS = 256
UNCERTAIN_SHARE = .30
FIELDS = ("Inputs and trust boundaries", "Security conditions", "Visible evidence", "Missing context", "Decision")
_DIRECT = "Reply with a single JSON object and nothing else: no markdown, no reasoning steps."
STRUCTURED = (
    "First reason briefly in the thinking block, using only the visible code and context, in exactly these five lines:\n"
    "Inputs and trust boundaries: <which inputs reach the code and whether they are attacker-controlled, or \"not visible\">\n"
    "Security conditions: <the conditions under which this would be exploitable>\n"
    "Visible evidence: <the specific visible lines that support or refute it>\n"
    "Missing context: <what is not provided and would change the answer, or \"none\">\n"
    "Decision: <finding, no_finding or abstain>\n"
    "Keep it short. Then reply with a single JSON object and nothing else: no markdown."
)
if _DIRECT not in SYSTEM_PROMPT_V2:
    raise RuntimeError("the E2 review prompt changed; E3-D must be re-derived")
SYSTEM = SYSTEM_PROMPT_V2.replace(_DIRECT, STRUCTURED)
PROMPT_SHA256 = hashlib.sha256(f"{VERSION}\x00{PROMPT_VERSION}\x00{SYSTEM}".encode()).hexdigest()


def messages(case):
    return [{"role": "system", "content": SYSTEM}, build_messages(case, PROMPT_VERSION)[1]]


def structured_fields(text):
    """Which of the five labeled lines are present (each must start a line), and the stated decision."""
    found = {field: bool(re.search(rf"(?m)^\s*{re.escape(field)}\s*:", text)) for field in FIELDS}
    stated = re.search(r"(?m)^\s*Decision\s*:\s*\"?(finding|no_finding|abstain)\b", text)
    return {"fields": found, "complete": all(found.values()), "stated_decision": stated.group(1) if stated else None}


# --------------------------------------------------------------------------------------------
# Bounded generation (model-agnostic; GPU only with approval)
# --------------------------------------------------------------------------------------------


def _greedy(model, ids, budget, stops, pad_id):
    import torch

    tensor = torch.tensor([ids], device=next(model.parameters()).device)
    with torch.inference_mode():
        # The pinned foundation ships use_cache=false; greedy decoding must use the verified KV cache explicitly.
        out = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), max_new_tokens=budget, do_sample=False,
                             eos_token_id=list(stops), pad_token_id=pad_id, use_cache=True)
    return out[0, len(ids):].tolist()


def _decision_logprobs(model, ids, decision_ids):
    import torch

    tensor = torch.tensor([ids], device=next(model.parameters()).device)
    with torch.inference_mode():
        out = model(input_ids=tensor, use_cache=False, **features._keep_last(model))
    logprobs = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
    values = {d: float(logprobs[decision_ids[d]]) for d in scores.DECISIONS}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite decision log-probability after reasoning")
    return values


def reason(model, tokenizer, transition, stop_ids, decision_ids, case, reasoning_tokens=REASONING_TOKENS,
           final_tokens=FINAL_TOKENS, pad_id=0, keep_text=False):
    """One case: bounded reasoning, decision score at the decision prefix, then a separately budgeted answer.

    `keep_text` (E3-D2) also returns the private reasoning and answer text; E3-D rows are unchanged without it.
    """
    started = time.monotonic()
    rendered = tokenizer.apply_chat_template(messages(case), tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt = list(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    reasoning = _greedy(model, prompt, reasoning_tokens, [transition.closer, *stop_ids], pad_id)
    natural = bool(reasoning) and reasoning[-1] == transition.closer
    failure = None
    if any(t in stop_ids for t in reasoning) or transition.opener in reasoning or transition.closer in reasoning[:-1]:
        failure = "turn stop or misplaced thinking marker inside the reasoning"
    if len(reasoning) > reasoning_tokens:
        raise ValueError("reasoning exceeded its budget")
    inserted = list(transition.forced_suffix[1:]) if natural else list(transition.forced_suffix)
    context = prompt + reasoning + inserted
    prefix = list(tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])
    logprob = _decision_logprobs(model, context + prefix, decision_ids)
    answer = _greedy(model, context, final_tokens, stop_ids, pad_id)
    stopped = bool(answer) and answer[-1] in stop_ids
    text = tokenizer.decode(answer[:-1] if stopped else answer, skip_special_tokens=False).strip()
    thought = tokenizer.decode(reasoning[:-1] if natural else reasoning, skip_special_tokens=False)
    from sentinel.eval.parse import parse_model_output

    parsed = parse_model_output(text, case)
    extra = {"reasoning_text": thought, "final_text": text} if keep_text else {}
    return {**extra, "case_id": case["case_id"], "logprob": logprob, "final_decision": parsed.prediction["decision"],
            "final_valid": parsed.prediction["decision"] != "invalid" and stopped, "structure": structured_fields(thought),
            "reasoning_tokens": len(reasoning), "inserted_tokens": len(inserted), "final_tokens": len(answer),
            "reasoning_budget_exhausted": not natural and failure is None, "final_budget_exhausted": not stopped,
            "failure": failure, "seconds": round(time.monotonic() - started, 3)}


# --------------------------------------------------------------------------------------------
# Modes and metrics (CPU)
# --------------------------------------------------------------------------------------------


def _decided(rows, bias):
    return [{**r, "decision": scores.with_bias(r, bias)} for r in rows]


def uncertainty_band(direct_validation, bias, share=UNCERTAIN_SHARE):
    """Half-width around the direct Validation threshold that holds `share` of Validation cases."""
    distances = sorted(abs(heads.margin(r) + bias) for r in direct_validation)
    return distances[min(len(distances) - 1, max(0, math.ceil(share * len(distances)) - 1))]


def combine(direct, direct_bias, reasoning, reasoning_bias, band):
    """Reasoning decides only where the direct score is within the band; elsewhere the direct decision stands."""
    rows = []
    for d, r in zip(direct, reasoning, strict=True):
        if d["case_id"] != r["case_id"]:
            raise ValueError("direct and reasoning rows differ")
        uncertain = abs(heads.margin(d) + direct_bias) <= band
        rows.append({**d, "decision": scores.with_bias(r, reasoning_bias) if uncertain else scores.with_bias(d, direct_bias),
                     "uncertain": uncertain})
    return rows


def incremental(direct, other):
    """Flips relative to direct: recall gained/lost and false alarms added/removed."""
    flips = Counter()
    for d, o in zip(direct, other, strict=True):
        if d["expected"] == "finding":
            flips["true_positive_gained"] += d["decision"] != "finding" and o["decision"] == "finding"
            flips["true_positive_lost"] += d["decision"] == "finding" and o["decision"] != "finding"
        elif d["expected"] == "no_finding":
            flips["false_alarm_added"] += d["decision"] != "finding" and o["decision"] == "finding"
            flips["false_alarm_removed"] += d["decision"] == "finding" and o["decision"] != "finding"
    positives = sum(r["expected"] == "finding" for r in direct)
    negatives = sum(r["expected"] == "no_finding" for r in direct)
    return {**dict(flips), "net_recall": heads.r4((flips["true_positive_gained"] - flips["true_positive_lost"]) / positives),
            "net_false_positive_rate": heads.r4((flips["false_alarm_added"] - flips["false_alarm_removed"]) / negatives)}


def _decision_summary(rows):
    m = scores.decision_metrics(rows)
    p, r = m["precision"], m["recall"]
    return {"accuracy": m["decision_accuracy"], "precision": p, "recall": r,
            "f1": round(2 * p * r / (p + r), 4) if p and r else 0.0, "false_positive_rate": m["false_positive_rate"],
            "abstention_recall": m["abstention_recall"]}


def report(examples, direct, generated):
    """`direct`/`generated` per split; thresholds and the uncertainty band come from Validation only."""
    reasoning = {s: heads.rows_for(examples[s], [[g["logprob"][d] for d in scores.DECISIONS] for g in generated[s]]) for s in examples}
    direct_bias, reasoning_bias = heads.validation_bias(direct["validation"]), heads.validation_bias(reasoning["validation"])
    band = uncertainty_band(direct["validation"], direct_bias)
    cases = {s: [{"case_id": r["id"], "pair_id": r["pair_id"], "expected_decision": r["expected"]} for r in rows]
             for s, rows in examples.items()}
    result = {"thresholds": {"direct": direct_bias, "reasoning": reasoning_bias, "uncertainty_band": band,
                             "uncertain_share_on_validation": UNCERTAIN_SHARE, "selected_on": "validation"}}
    for split in examples:
        d, r = _decided(direct[split], direct_bias), _decided(reasoning[split], reasoning_bias)
        mixed = combine(direct[split], direct_bias, reasoning[split], reasoning_bias, band)
        rows = generated[split]
        uncertain = [g for g, m in zip(rows, mixed) if m["uncertain"]]
        cost = {key: heads.r4(sum(g[key] for g in rows) / len(rows)) for key in ("reasoning_tokens", "final_tokens", "seconds")}
        result[split] = {
            "direct": heads.evaluate(direct[split], cases[split], direct_bias),
            "reasoning": heads.evaluate(reasoning[split], cases[split], reasoning_bias),
            "reasoning_on_uncertain": {**_decision_summary(mixed), "uncertain_cases": len(uncertain)},
            "incremental_versus_direct": {"reasoning": incremental(d, r), "reasoning_on_uncertain": incremental(d, mixed)},
            "paired_reasoning_minus_direct": heads.paired_intervals(cases[split], direct[split], reasoning[split]),
            "validity": {"final_answer_valid": heads.r4(sum(g["final_valid"] for g in rows) / len(rows)),
                         "structure_complete": heads.r4(sum(g["structure"]["complete"] for g in rows) / len(rows)),
                         "stated_matches_final": heads.r4(sum(g["structure"]["stated_decision"] == g["final_decision"] for g in rows) / len(rows)),
                         "reasoning_budget_exhausted": heads.r4(sum(g["reasoning_budget_exhausted"] for g in rows) / len(rows)),
                         "final_budget_exhausted": heads.r4(sum(g["final_budget_exhausted"] for g in rows) / len(rows)),
                         "failures": dict(Counter(g["failure"] for g in rows if g["failure"]))},
            "cost_per_case": {**cost, "reasoning_on_uncertain_reasoning_tokens":
                              heads.r4(sum(g["reasoning_tokens"] + g["final_tokens"] for g in uncertain) / len(rows))},
        }
    result["development_is_exploratory"] = True
    result["generated_reasoning_is_not_ground_truth"] = True
    return result


# --------------------------------------------------------------------------------------------
# Plan, approved GPU run and CLI
# --------------------------------------------------------------------------------------------


def inputs(tokenizer_dir, hourly):
    from sentinel.eval import g0, g1_compatibility, runner
    from sentinel.eval.controlled import ThinkingTransition
    from sentinel.garden.v7_semantics import safe_local_path

    git = runner.git_state()
    if not git["commit"] or git["dirty"] is not False:
        raise ValueError("E3-D requires a clean committed checkout")
    work = g0.inputs()
    tokenizer, tokens = g1_compatibility.load_tokenizer(safe_local_path(Path(tokenizer_dir)), offline=True)
    transition = ThinkingTransition.from_tokenizer(tokenizer, tokens["stop_ids"])
    examples = {s: [features.case_example(c, s) for c in work["cohorts"][s].cases] for s in ("validation", "development")}
    longest = max(len(tokenizer(tokenizer.apply_chat_template(messages(c), tokenize=False, add_generation_prompt=True,
                                                               enable_thinking=True), add_special_tokens=False)["input_ids"])
                  for s in examples for c in work["cohorts"][s].cases)
    if longest + REASONING_TOKENS + len(transition.forced_suffix) + FINAL_TOKENS > tokens["context_tokens"]:
        raise ValueError("a prompt with both budgets does not fit the pinned context")
    cases = sum(len(v) for v in examples.values())
    hours = cases * (REASONING_TOKENS + FINAL_TOKENS) / 30 / 3600 + 0.15  # planning: ~30 generated tokens/s, one load
    plan = {"version": VERSION, "git": git, "prompt_sha256": PROMPT_SHA256, "budgets": {"reasoning_tokens": REASONING_TOKENS,
            "final_tokens": FINAL_TOKENS}, "uncertain_share": UNCERTAIN_SHARE, "decoding": "greedy",
            "cohorts": work["binding"]["cohorts"], "historical_e2": work["binding"]["historical_e2"], "tokenizer": tokens,
            "transition": {"opener": transition.opener, "closer": transition.closer, "forced_suffix": list(transition.forced_suffix)},
            "estimate": {"cases": cases, "upper_bound_hours": round(hours, 2), "upper_bound_usd": round(hours * hourly, 2)}}
    return plan, examples, work, transition, tokens


def main(argv=None):
    from sentinel.eval import e2plus, e3, g0
    from sentinel.eval.execution import EvaluationIncomplete, INCOMPLETE_EXIT_CODE, StopController
    from sentinel.garden.v7_semantics import safe_local_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run"))
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--max-hours", type=float, default=3.0)
    args = parser.parse_args(argv)
    try:
        if args.stage == "run" and os.environ.get(APPROVAL) != "1":
            raise ValueError(f"E3-D GPU generation requires its own approval ({APPROVAL}=1)")
        if not 0 < args.max_hours <= 4:
            raise ValueError("E3-D is capped at 4 h")
        root = safe_local_path(ROOT)
        plan, examples, work, transition, tokens = inputs(args.tokenizer_dir, args.hourly_usd)
        plan["budget"] = {"hourly_usd": args.hourly_usd, "max_hours": args.max_hours}
        e2plus._publish(root / "plan.json", plan)
        if args.stage == "preflight":
            print(json.dumps({"status": "E3-D CPU plan verified", "plan_sha256": canonical_sha256(plan), **plan["estimate"]}))
            return 0
        binding = canonical_sha256(plan)
        store = root / "cases.jsonl"
        done = {}
        if store.exists():
            for line in store.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["binding"] != binding:
                    raise ValueError("saved E3-D cases belong to another plan")
                done[row["result"]["case_id"]] = row["result"]
        backend = e3.E3Backend(g0.load_train_config(g0.E2_CONFIG), work["e2_adapter"], tokens)
        backend.load()
        stop, deadline = StopController(), time.monotonic() + args.max_hours * 3600
        pad = backend._tokenizer.pad_token_id if backend._tokenizer.pad_token_id is not None else tokens["stop_ids"][0]
        with stop.signals(print), store.open("a", encoding="utf-8") as stream:
            for split in ("validation", "development"):
                for index, case in enumerate(work["cohorts"][split].cases):
                    if case["case_id"] in done:
                        continue
                    if stop.reason or time.monotonic() >= deadline:
                        raise EvaluationIncomplete(stop.reason or "E3-D time budget", index, len(examples[split]), str(store))
                    done[case["case_id"]] = reason(backend._model, backend._tokenizer, transition, tokens["stop_ids"],
                                                   tokens["e2_decision_token_ids"], case, pad_id=pad)
                    stream.write(json.dumps({"binding": binding, "result": done[case["case_id"]]}) + "\n")
                    stream.flush()
        direct = {s: heads.rows_for(examples[s], [[r["logprob"][d] for d in scores.DECISIONS] for r in work["reference"][s]["rows"]])
                  for s in examples}
        generated = {s: [done[r["id"]] for r in examples[s]] for s in examples}
        result = {"protocol": VERSION, "plan_sha256": binding, **report(examples, direct, generated)}
        e2plus._publish(root / "shareable.json", {"binding_sha256": binding, "result": result, "result_sha256": canonical_sha256(result)})
        print(f"E3-D complete: {root / 'shareable.json'}")
        return 0
    except EvaluationIncomplete as exc:
        print(str(exc), file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        parser.exit(2, f"E3-D refused: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
