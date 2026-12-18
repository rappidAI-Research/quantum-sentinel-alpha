"""E3-C (discriminative continuation) and E3-D (bounded structured reasoning) on CPU with the tiny Qwen3.5 model."""
import json
import math

import pytest

from sentinel.eval import decision_scores as scores, e3_features as features, e3_heads as heads
from sentinel.eval.prompt import PROMPT_VERSION
from tests.test_e3 import OffsetTokenizer, _row

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("safetensors")
pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from sentinel.train import e3c  # noqa: E402
from sentinel.train.data import EncodedExample  # noqa: E402
from tests.tiny_qwen import cpu_reference_kernels, tiny_model  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_reference_dispatch():
    with cpu_reference_kernels():
        yield


def _lora_model(seed=0):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    config = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.1, target_modules=["q_proj", "v_proj", "down_proj"],
                        init_lora_weights=False)  # nonzero, like a trained E2 adapter
    return get_peft_model(tiny_model(seed), config)


def _encoded(tokenizer, row):
    layout = features.prompt_layout(tokenizer, row)
    reply = tokenizer(json.dumps({"decision": row["expected"]}) + "|")["input_ids"]
    prefix = features.decision_prefix(tokenizer)
    example = EncodedExample(row["id"], layout["input_ids"] + reply, [-100] * layout["prompt_tokens"] + reply,
                             task="detection", decision=row["expected"], decision_index=layout["prompt_tokens"] + len(prefix),
                             pair_id=row["pair_id"], prompt_tokens=layout["prompt_tokens"])
    return example, layout


def _data():
    tokenizer = OffsetTokenizer()
    rows = []
    for p in range(2):
        rows += [_row(f"v{p}", "train", "finding", f"p{p}", code=f"q{p} = req()\nexec(q{p})"),
                 _row(f"f{p}", "train", "no_finding", f"p{p}", code=f"q{p} = req()\nsafe(q{p})")]
    rows += [_row("s0", "train", "abstain", code="call(other)"), _row("s1", "train", "finding", code="eval(x)")]
    encoded, layouts = zip(*(_encoded(tokenizer, r) for r in rows))
    layouts = {r["id"]: layout for r, layout in zip(rows, layouts)}
    validation = [_row(f"val-{r['id']}", "validation", r["expected"], r["pair_id"] and f"val-{r['pair_id']}", code=r["code"] + "\n")
                  for r in rows]
    layouts.update({r["id"]: features.prompt_layout(tokenizer, r) for r in validation})
    pairs = [(rows[v]["id"], rows[f]["id"]) for v, f in features.complete_pairs(rows)]
    head_state = {"standardize.mean": torch.zeros(64), "standardize.scale": torch.ones(64),
                  "head.weight": torch.randn(3, 64, generator=torch.Generator().manual_seed(1)) * .05, "head.bias": torch.zeros(3)}
    setting = {"layer_index": 3, "pooling": "code_mean", "pair_weight": 1.0, "generative_weight": 1.0, "decision_token_weight": 10.0}
    return list(encoded), layouts, validation, pairs, head_state, setting


def test_e3c_registers_only_lora_and_head_and_gradients_reach_both():
    encoded, layouts, validation, pairs, head_state, setting = _data()
    model, head = _lora_model(), e3c.make_head(head_state)
    optimizer = e3c.optimizer_for(model, head, e3c.SCHEDULE)
    assert {g["name"] for g in optimizer.param_groups} == {"lora", "head"}
    assert not any(p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    units = e3c.training_units(encoded, pairs)
    assert [len(b) for _, b in units] == [2, 2, 1, 1] and units[0][1][0].decision == "finding"
    loss, parts = e3c.unit_loss(model, head, units[0][1], [layouts[e.record_id] for e in units[0][1]], setting, 0)
    assert set(parts) == {"classification", "pair", "generative"} and math.isfinite(float(loss.detach()))
    loss.backward()
    norms = e3c.gradient_norms(model, head)
    assert norms["lora"] > 0 and norms["head"] > 0 and norms["lora_tensors_with_gradient"] > 0
    single = units[-1][1]
    _, parts = e3c.unit_loss(model, head, single, [layouts[e.record_id] for e in single], setting, 0)
    assert "pair" not in parts
    leaked = next(p for n, p in model.named_parameters() if "lora_" not in n)
    leaked.requires_grad_(True)
    with pytest.raises(ValueError, match="only LoRA"):
        e3c.optimizer_for(model, head, e3c.SCHEDULE)
    stray = torch.optim.AdamW([{"params": e3c.trainable_lora(_lora_model()) or [], "name": "lora"}])
    with pytest.raises(ValueError):
        e3c.check_registration(_lora_model(), head, stray)


def test_e3c_training_representation_is_the_inference_representation():
    encoded, layouts, validation, pairs, head_state, setting = _data()
    model, head = _lora_model(), e3c.make_head(head_state)
    model.eval()
    batch = e3c.training_units(encoded, pairs)[0][1]
    from sentinel.train.trainer import _to_tensors

    inputs = _to_tensors(batch, 0, "cpu")
    with torch.no_grad():
        out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], output_hidden_states=True, use_cache=False)
        trained = torch.log_softmax(head(e3c.representations(out.hidden_states, setting, [layouts[e.record_id] for e in batch])), -1)
    rows = [{**_row(e.record_id, "train", e.decision, e.pair_id), "id": e.record_id} for e in batch]
    scored = e3c.score_rows(model, head, rows, layouts, setting)
    for row, values in zip(scored, trained.tolist()):
        assert all(math.isclose(row["logprob"][d], v, abs_tol=1e-4) for d, v in zip(scores.DECISIONS, values))


def _train(output, check=lambda: None):
    encoded, layouts, validation, pairs, head_state, setting = _data()
    schedule = {**e3c.SCHEDULE, "max_steps": 4, "warmup_steps": 1, "examples_per_step": 2, "save_every": 2}
    torch.manual_seed(5)
    model, head = _lora_model(), e3c.make_head(head_state)
    provenance = {"version": e3c.VERSION, "arm": "classification_pair", "init_adapter_weights_sha256": "e" * 64,
                  "e3ab_shareable_sha256": "a" * 64, "head_source": e3c.HEAD_SOURCE, "representation": "late.code_mean",
                  "base_model": "tiny/qwen3_5", "base_revision": None}
    selection = e3c.run_training(model, head, e3c.training_units(encoded, pairs), layouts, validation, setting, schedule,
                                 output, provenance, 0, check)
    return selection, model, head


def test_e3c_checkpoints_are_checksummed_selected_on_validation_and_resume_exactly(tmp_path):
    from peft import get_peft_model_state_dict
    from sentinel.train.trainer import verify_checkpoint_files

    straight, model, head = _train(tmp_path / "straight")
    assert [e["step"] for e in straight["evaluations"]] == [2, 4] and straight["selected_step"] in (2, 4)
    checkpoint = tmp_path / "straight/checkpoints/step-000004"
    verify_checkpoint_files(checkpoint)
    state = json.loads((checkpoint / "state.json").read_text())
    assert all(h["gradient_norms"]["lora"] > 0 and h["gradient_norms"]["head"] > 0 for h in state["history"])
    meta = json.loads((checkpoint / "adapter/training_run.json").read_text())
    assert meta["prompt_version"] == PROMPT_VERSION and meta["checkpoint_step"] == 4
    assert meta["e3c"]["init_adapter_weights_sha256"] == "e" * 64

    calls = {"n": 0}

    def interrupt():
        calls["n"] += 1
        if calls["n"] == 4:  # units: 1 per step for Steps 1-2, two singles in Step 3
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _train(tmp_path / "resumed", interrupt)
    assert [p.name for p in (tmp_path / "resumed/checkpoints").iterdir()] == ["step-000002"]
    resumed, again, again_head = _train(tmp_path / "resumed")
    assert resumed == straight
    expected, actual = get_peft_model_state_dict(model), get_peft_model_state_dict(again)
    assert all(torch.equal(expected[k], actual[k]) for k in expected)
    assert all(torch.equal(a, b) for a, b in zip(head.state_dict().values(), again_head.state_dict().values()))
    (checkpoint / "head.safetensors").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="modified"):
        verify_checkpoint_files(checkpoint)


def test_e3c_gpu_work_needs_separate_approval(monkeypatch, tmp_path):
    monkeypatch.delenv(e3c.APPROVAL, raising=False)
    monkeypatch.setattr(e3c, "prepare", lambda *_: pytest.fail("unapproved training read inputs"))
    for stage in ("train", "evaluate"):
        with pytest.raises(SystemExit) as exc:
            e3c.main([stage, "--arm", "classification", "--e3ab-shareable-sha256", "a" * 64, "--tokenizer-dir", str(tmp_path)])
        assert exc.value.code == 2


# --------------------------------------------------------------------------------------------
# E3-D
# --------------------------------------------------------------------------------------------


class ThinkingTokenizer(OffsetTokenizer):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert not tokenize and add_generation_prompt and enable_thinking
        return f"system\nuser:{messages[1]['content']}\nassistant:<"

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def test_e3d_reasoning_respects_both_budgets_and_scores_at_the_decision_prefix():
    from sentinel.eval import e3d
    from sentinel.eval.controlled import ThinkingTransition

    tokenizer, model = ThinkingTokenizer(), tiny_model()
    transition = ThinkingTransition(opener=1, closer=2, forced_suffix=(2, 14, 14))
    case = {"case_id": "c", "language": "python", "file": "a.py", "context": None, "code": "eval(x)",
            "expected_decision": "finding", "ground_truth": {"cwe": "CWE-95", "start_line": 1, "end_line": 1}}
    decision_ids = scores.decision_token_ids(tokenizer)
    result = e3d.reason(model, tokenizer, transition, [3], decision_ids, case, reasoning_tokens=5, final_tokens=7)
    assert result["reasoning_tokens"] <= 5 and result["final_tokens"] <= 7
    assert result["inserted_tokens"] in (2, 3) and set(result["logprob"]) == set(scores.DECISIONS)
    assert all(math.isfinite(v) for v in result["logprob"].values())
    assert result["final_decision"] in (*scores.DECISIONS, "invalid") and isinstance(result["final_valid"], bool)
    assert "Decision: <finding, no_finding or abstain>" in e3d.SYSTEM and "no reasoning steps" not in e3d.SYSTEM
    parsed = e3d.structured_fields("Inputs and trust boundaries: x\nSecurity conditions: y\nVisible evidence: line 1\n"
                                   "Missing context: none\nDecision: finding")
    assert parsed["complete"] and parsed["stated_decision"] == "finding"


def test_e3d_modes_use_validation_thresholds_and_report_incremental_effects():
    from sentinel.eval import e3d

    examples = {}
    for split in ("validation", "development"):
        rows = []
        for p in range(8):
            rows += [_row(f"{split}-v{p}", split, "finding", f"{split}-p{p}"), _row(f"{split}-f{p}", split, "no_finding", f"{split}-p{p}")]
        rows += [_row(f"{split}-a{i}", split, "abstain") for i in range(3)]
        examples[split] = rows
    direct, generated = {}, {}
    for split, rows in examples.items():
        values, outputs = [], []
        for i, r in enumerate(rows):
            truth = {"finding": .4, "no_finding": -.4, "abstain": 0.0}[r["expected"]]
            values.append([truth + (i % 5 - 2) * .3, 0.0, -1.0])
            outputs.append({"case_id": r["id"], "logprob": {"finding": 2 * truth + (i % 3 - 1) * .2, "no_finding": 0.0, "abstain": -1.0},
                            "final_decision": r["expected"], "final_valid": True,
                            "structure": {"complete": True, "stated_decision": r["expected"], "fields": {}},
                            "reasoning_tokens": 100, "final_tokens": 40, "seconds": 2.0,
                            "reasoning_budget_exhausted": False, "final_budget_exhausted": False, "failure": None})
        direct[split] = heads.rows_for(rows, values)
        generated[split] = outputs
    original = heads.REPLICATES
    heads.REPLICATES = 20
    try:
        result = e3d.report(examples, direct, generated)
    finally:
        heads.REPLICATES = original
    assert result["thresholds"]["selected_on"] == "validation" and result["thresholds"]["uncertainty_band"] >= 0
    for split in examples:
        part = result[split]
        assert part["reasoning"]["cross_pair_auc"] >= part["direct"]["cross_pair_auc"]
        assert 0 < part["reasoning_on_uncertain"]["uncertain_cases"] <= len(examples[split])
        assert set(part["incremental_versus_direct"]) == {"reasoning", "reasoning_on_uncertain"}
        assert part["validity"]["structure_complete"] == 1.0 and part["cost_per_case"]["reasoning_tokens"] == 100
