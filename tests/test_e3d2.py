"""E3-D2: exact thinking termination and forced transitions, structure parsing, the Validation-first
continuation rule, the read-only E3-D reference and the GPU gates."""
import json
from types import SimpleNamespace

import pytest

from sentinel.eval import decision_scores as scores, e3_heads as heads, e3d, e3d2
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.train.data import DECISION_PREFIX
from tests.test_e3 import _row

STRUCTURED = ("**Inputs and trust boundaries:** the request body\n2. Security conditions: unsanitized SQL\n"
              "- Visible evidence: line 4 concatenates\n### Missing context: none\n**Decision:** finding\n")
FINAL = '{"decision": "no_finding", "evidence": "the query is parameterized"}'


class Tokenizer:
    """Invertible character tokenizer with the thinking generation prompt (ids are code points)."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert not tokenize and add_generation_prompt and enable_thinking
        return f"system\nuser:{messages[1]['content']}\nassistant:<think>\n"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def _model(scripts):
    torch = pytest.importorskip("torch")

    class Scripted(torch.nn.Module):
        """generate() replays scripted tokens up to the budget and the first stop; forward() records inputs."""

        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.scripts, self.forwards, self.budgets = list(scripts), [], []

        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, eos_token_id, pad_token_id, use_cache):
            assert do_sample is False and use_cache is True
            self.budgets.append(max_new_tokens)
            out = []
            for token in self.scripts.pop(0)[:max_new_tokens]:
                out.append(token)
                if token in eos_token_id:
                    break
            return torch.cat([input_ids, torch.tensor([out], dtype=input_ids.dtype)], dim=1)

        def forward(self, input_ids, use_cache=False, logits_to_keep=None):
            self.forwards.append(input_ids[0].tolist())
            logits = torch.zeros(1, input_ids.shape[1], 128)
            logits[0, -1, ord("f")] = 2.0
            return SimpleNamespace(logits=logits)

    return Scripted()


CASE = {"case_id": "c", "language": "python", "file": "a.py", "context": None, "code": "q = request.body\nrun(q)",
        "expected_decision": "finding", "ground_truth": {"cwe": "CWE-89", "start_line": 2, "end_line": 2}}


def _reason(model, budget=e3d2.REASONING_TOKENS):
    from sentinel.eval.controlled import ThinkingTransition

    transition = ThinkingTransition(opener=1, closer=2, forced_suffix=(2, 10, 10))
    tokenizer = Tokenizer()
    return e3d.reason(model, tokenizer, transition, [3], scores.decision_token_ids(tokenizer), CASE,
                      reasoning_tokens=budget, final_tokens=e3d2.FINAL_TOKENS, keep_text=True), transition, tokenizer


def test_natural_thinking_termination_keeps_the_closer_and_appends_only_the_rest_of_the_transition():
    model = _model([[ord(c) for c in STRUCTURED] + [2, 99], [ord(c) for c in FINAL] + [3]])
    result, transition, tokenizer = _reason(model)
    assert model.budgets == [1024, 256]  # separate reasoning and final-answer budgets
    assert e3d2.termination(result) == "natural" and result["reasoning_tokens"] == len(STRUCTURED) + 1
    assert result["inserted_tokens"] == len(transition.forced_suffix) - 1 and result["reasoning_text"] == STRUCTURED
    prefix = [ord(c) for c in DECISION_PREFIX]
    assert model.forwards[0][-len(prefix) - 3:] == [2, 10, 10] + prefix  # closer, rest of the transition, decision prefix
    assert result["final_valid"] and result["final_decision"] == "no_finding" and not result["final_budget_exhausted"]
    assert not result["structure"]["complete"]  # E3-D's strict parser rejects markdown labels
    tolerant = e3d2.tolerant_fields(result["reasoning_text"])
    assert tolerant["complete"] and tolerant["stated_decision"] == "finding"


def test_exhausted_reasoning_inserts_the_full_forced_transition_and_both_caps_hold():
    model = _model([[ord("x")] * 1500, [ord("y")] * 400])
    result, transition, _ = _reason(model)
    assert e3d2.termination(result) == "forced" and result["reasoning_tokens"] == 1024
    assert result["inserted_tokens"] == len(transition.forced_suffix)
    prefix = [ord(c) for c in DECISION_PREFIX]
    assert model.forwards[0][-len(prefix) - 4:] == [ord("x"), 2, 10, 10] + prefix
    assert result["final_tokens"] == 256 and result["final_budget_exhausted"] and not result["final_valid"]


def test_a_turn_stop_inside_the_reasoning_is_a_failure_not_a_natural_end():
    model = _model([[ord("x")] * 5 + [3], [3]])
    result, _, _ = _reason(model)
    assert e3d2.termination(result) == "failure" and result["failure"] and not result["reasoning_budget_exhausted"]


def test_structure_parsers():
    assert e3d.structured_fields("Inputs and trust boundaries: a\nSecurity conditions: b\nVisible evidence: c\n"
                                 "Missing context: d\nDecision: no_finding")["complete"]
    loose = e3d2.tolerant_fields("1) inputs and trust boundaries: a\n* SECURITY CONDITIONS: b\n__Visible evidence__: c\n"
                                 "missing context: none\nDecision: no finding")
    assert loose["complete"] and loose["stated_decision"] == "no_finding"
    partial = e3d2.tolerant_fields("I think the inputs and trust boundaries are unclear. Decision: maybe")
    assert not partial["complete"] and partial["stated_decision"] is None
    assert not any(partial["fields"].values())  # a label must start a line


def _validation(natural=.6, auc=0.0, recall=0.0, uncertain=0.0, uncertain_fpr=0.0):
    return {"completion": {"natural_termination": natural},
            "paired": {"e3d2_minus_direct": {"cross_pair_auc": {"delta": auc}, "recall_at_fpr_0.15": {"delta": recall}}},
            "e3d2": {"incremental_versus_direct": {"reasoning_on_uncertain": {"net_recall": uncertain,
                                                                              "net_false_positive_rate": uncertain_fpr}}}}


def test_pre_registered_continuation_rule():
    assert e3d2.continuation(_validation(auc=.01))["justified"]
    assert e3d2.continuation(_validation(recall=.03))["justified"]
    assert e3d2.continuation(_validation(uncertain=.03, uncertain_fpr=.02))["justified"]
    assert not e3d2.continuation(_validation(natural=.49, auc=.2))["justified"]
    assert not e3d2.continuation(_validation(auc=.009, recall=.029))["justified"]
    assert not e3d2.continuation(_validation(uncertain=.1, uncertain_fpr=.03))["justified"]


def _synthetic():
    examples, cases, direct, extended, previous = {}, {}, {}, {}, {}
    for split in ("validation", "development"):
        rows = []
        for p in range(8):
            rows += [_row(f"{split}-v{p}", split, "finding", f"{split}-p{p}"), _row(f"{split}-f{p}", split, "no_finding", f"{split}-p{p}")]
        rows += [_row(f"{split}-a{i}", split, "abstain") for i in range(3)]
        examples[split] = rows
        cases[split] = [{"case_id": r["id"], "language": r["language"], "file": "app.py", "context": None, "code": r["code"],
                         "expected_decision": r["expected"], "pair_id": r["pair_id"],
                         "ground_truth": {"cwe": "CWE-89", "start_line": 1, "end_line": 1} if r["expected"] == "finding"
                         else {"cwe": None, "start_line": None, "end_line": None}} for r in rows]
        signal = {"finding": 1.0, "no_finding": -1.0, "abstain": 0.0}
        direct[split] = heads.rows_for(rows, [[.3 * signal[r["expected"]] + (i % 4 - 1.5) * .4, 0, -1] for i, r in enumerate(rows)])

        def generated(i, r, natural, strength):
            reply = {"decision": r["expected"], "evidence": "x"}
            if r["expected"] == "finding":
                reply.update(cwe="CWE-89", start_line=1, end_line=1)
            return {"case_id": r["id"], "logprob": {"finding": strength * signal[r["expected"]] + (i % 3 - 1) * .2,
                                                    "no_finding": 0.0, "abstain": -1.0},
                    "final_decision": r["expected"], "final_valid": True, "structure": {"complete": False, "stated_decision": None},
                    "reasoning_text": STRUCTURED, "final_text": json.dumps(reply), "reasoning_tokens": 300 if natural else 1024,
                    "inserted_tokens": 2 if natural else 3, "final_tokens": 40, "seconds": 30.0,
                    "reasoning_budget_exhausted": not natural, "final_budget_exhausted": False, "failure": None}

        extended[split] = [generated(i, r, i % 4 != 0, 1.0) for i, r in enumerate(rows)]
        previous[split] = [{k: v for k, v in generated(i, r, False, .4).items() if k not in ("reasoning_text", "final_text")}
                           for i, r in enumerate(rows)]
    return examples, cases, direct, extended, previous


def test_report_compares_e2_e3d_and_e3d2_without_private_text(monkeypatch):
    monkeypatch.setattr(heads, "REPLICATES", 30)
    examples, cases, direct, extended, previous = _synthetic()
    validation_only = e3d2.split_report({"validation": examples["validation"]}, cases, {"validation": direct["validation"]},
                                        {"validation": extended["validation"]}, {"validation": previous["validation"]})
    decision = e3d2.continuation(validation_only["validation"])
    assert decision["natural_termination"] == .7368 and decision["justified"]
    report = e3d2.split_report(examples, cases, direct, extended, previous,
                               {"decision_accuracy": .6025, "precision": .7581, "recall": .4159, "strict_recall": .1416})
    part = report["development"]
    assert part["completion"]["structure_complete_tolerant"] == 1.0 and part["completion"]["structure_complete_strict"] == 0.0
    assert part["cost"]["reasoning_tokens"]["max"] == 1024 and part["cost"]["reasoning_cap_reached"] == .2632
    assert part["generated_final_answers_unbiased_greedy"]["recall"] == 1.0
    assert part["historical_e2_calibrated_generation"]["strict_recall"] == .1416
    assert set(part["paired"]) == {"e3d2_minus_direct", "e3d2_minus_e3d", "decisions_e3d2_minus_direct",
                                   "decisions_e3d2_minus_e3d", "decisions_e3d2_uncertain_minus_direct"}
    assert part["paired"]["e3d2_minus_e3d"]["cross_pair_auc"]["delta"] >= 0
    assert set(part["by_termination"]) == {"natural", "forced", "failure"}
    assert report["thresholds"]["e3d2"]["selected_on"] == "validation"
    text = json.dumps(report)
    assert "request body" not in text and "unsanitized" not in text and "parameterized" not in text


def test_e3d_reference_is_read_only_and_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(e3d, "ROOT", tmp_path / "d-v1")
    examples, *_ , previous = _synthetic()
    plan = {"version": e3d.VERSION, "prompt_sha256": e3d.PROMPT_SHA256, "budgets": e3d2.E3D_BUDGETS, "decoding": "greedy",
            "cohorts": {"c": 1}, "historical_e2": {"h": 1}}
    binding = canonical_sha256(plan)
    result = {"plan_sha256": binding, "validation": {}}
    root = tmp_path / "d-v1"
    root.mkdir()
    (root / "plan.json").write_text(json.dumps(plan))
    (root / "shareable.json").write_text(json.dumps({"binding_sha256": binding, "result": result,
                                                     "result_sha256": canonical_sha256(result)}))
    (root / "cases.jsonl").write_text("".join(json.dumps({"binding": binding, "result": r}) + "\n"
                                              for split in previous for r in previous[split]))
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    reference = e3d2.e3d_reference(examples, {"c": 1}, {"h": 1})
    assert [r["case_id"] for r in reference["rows"]["development"]] == [e["id"] for e in examples["development"]]
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    with pytest.raises(ValueError, match="not bound"):
        e3d2.e3d_reference(examples, {"c": 2}, {"h": 1})
    (root / "cases.jsonl").write_text("".join(json.dumps({"binding": binding, "result": r}) + "\n" for r in previous["validation"]))
    with pytest.raises(ValueError, match="lacks"):
        e3d2.e3d_reference(examples, {"c": 1}, {"h": 1})


def test_gpu_stages_need_approval_and_development_needs_a_justified_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(e3d2, "ROOT", tmp_path / "d2")
    monkeypatch.setattr(e3d2, "inputs", lambda *_: pytest.fail("unapproved run read inputs"))
    monkeypatch.delenv(e3d2.APPROVAL, raising=False)
    monkeypatch.setenv("E3D_GPU_APPROVED", "1")  # the E3-D approval does not cover E3-D2
    with pytest.raises(SystemExit) as exc:
        e3d2.main(["run", "--split", "validation", "--tokenizer-dir", str(tmp_path)])
    assert exc.value.code == 2 and not (tmp_path / "d2").exists()
    monkeypatch.setenv(e3d2.APPROVAL, "1")
    root = tmp_path / "d2"
    root.mkdir()
    plan = {"hourly_usd": 1.861}
    (root / "plan.json").write_text(json.dumps(plan))
    import sentinel.eval.research_budget as research_budget
    monkeypatch.setattr(research_budget, "locked_budget", lambda *_: pytest.fail("development opened a budget"))
    with pytest.raises(SystemExit) as exc:
        e3d2.main(["run", "--split", "development", "--tokenizer-dir", str(tmp_path)])
    assert exc.value.code == 2
    (root / "continuation.json").write_text(json.dumps({"plan_sha256": canonical_sha256(plan), "justified": False}))
    with pytest.raises(SystemExit) as exc:
        e3d2.main(["run", "--split", "development", "--tokenizer-dir", str(tmp_path)])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        e3d2.main(["_worker", "--split", "validation", "--tokenizer-dir", str(tmp_path), "--seconds", "60", "--elapsed-before", "0"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        e3d2.main(["run", "--split", "validation", "--tokenizer-dir", str(tmp_path), "--max-hours", "5"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        e3d2.main(["run", "--split", "validation", "--tokenizer-dir", str(tmp_path), "--hourly-usd", "2.5"])
    assert exc.value.code == 2  # the hourly price is bound to the plan
