"""E3-A/B: metrics against the reference implementations, folds, prompt layout, extraction on the real
Qwen3.5 code path, heads and the complete frozen-selection workflow on CPU fixtures."""
from collections import Counter
import json
import math
import random

import pytest

from sentinel.eval import decision_scores as scores, e2plus, e3_features as features, e3_heads as heads
from sentinel.eval import g1_compare as compare, g1_compatibility
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.prompt import PROMPT_VERSION, build_messages
from tests.test_g0 import bundle, original_e2, verified  # noqa: F401  pytest fixtures


class OffsetTokenizer:
    """Character tokenizer with offsets. The default ids fit the tiny model's vocabulary; `shift=3` reproduces
    the governed-data fixture tokenizer's decision-token ids."""

    def __init__(self, shift=None):
        self.shift = shift

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return f"system\nuser:{messages[1]['content']}\nassistant:"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        encoded = {"input_ids": [4 + ord(c) % 120 if self.shift is None else self.shift + ord(c) for c in text]}
        if return_offsets_mapping:
            encoded["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return encoded


def _row(rid, split, expected, pair=None, language="python", code=None):
    case = {"case_id": rid, "language": language, "file": "app.py", "context": None,
            "code": code or f"def handler_{rid}(value):\n    return run(value)"}
    return {"id": rid, "split": split, "messages": build_messages(case, PROMPT_VERSION), "code": case["code"],
            "expected": expected, "language": language, "pair_id": pair, "cwe": "CWE-89" if expected == "finding" else None,
            "source": "fixture"}


def _scored(rows, values):
    return heads.rows_for(rows, [[f, n, a] for f, n, a in values])


def _random_rows(seed=7, pairs=12, singles=10):
    rng = random.Random(seed)
    rows = []
    for p in range(pairs):
        rows += [_row(f"v{p}", "development", "finding", f"p{p}"), _row(f"f{p}", "development", "no_finding", f"p{p}")]
    rows += [_row(f"s{i}", "development", ["finding", "no_finding", "abstain"][i % 3]) for i in range(singles)]
    values = [[rng.choice([-1.0, -.5, 0.0, .5]) + (1 if r["expected"] == "finding" else 0) * rng.random(),
               rng.choice([-1.0, -.5, 0.0]), rng.uniform(-3, 0)] for r in rows]
    return rows, _scored(rows, values)


def _cases(rows):
    return [{"case_id": r["id"], "pair_id": r["pair_id"], "expected_decision": r["expected"]} for r in rows]


def test_metrics_match_the_historical_definitions_and_accept_cluster_weights():
    rows, scored = _random_rows()
    summary = compare.summaries([{**r, "decision": "finding"} for r in scored], _cases(rows))
    assert round(heads.cross_pair_auc(scored), 4) == summary["cross_pair_auc"]
    positives = [scores.finding_score(r) for r in scored if r["expected"] == "finding"]
    negatives = [scores.finding_score(r) for r in scored if r["expected"] == "no_finding"]
    assert round(heads.roc_auc(scored), 4) == scores.roc_auc(positives, negatives)
    for target in (.05, .1, .15, .5):
        assert math.isclose(heads.recall_at_fpr(scored, target), e2plus.recall_at_fpr(scored, target))
    double = lambda _row: 2  # noqa: E731
    assert math.isclose(heads.cross_pair_auc(scored, double), heads.cross_pair_auc(scored))
    assert math.isclose(heads.recall_at_fpr(scored, .15, double), heads.recall_at_fpr(scored, .15))
    perfect = _scored(rows[:4], [[1, 0, -5], [0, 1, -5], [2, 0, -5], [0, 2, -5]])
    assert heads.average_precision(perfect) == 1.0 and heads.cross_pair_auc(perfect) == 1.0
    same = heads.paired_intervals(_cases(rows), scored, scored, replicates=40)
    assert all(v["delta"] == 0 and v["ci95"] == [0, 0] and not v["ci_excludes_zero"] for v in same.values())


def test_validation_threshold_maximizes_recall_within_the_fpr_cap():
    rows, scored = _random_rows(seed=3, pairs=20, singles=0)
    bias = heads.validation_bias(scored, .15)
    chosen = scores.decision_metrics([{**r, "d": scores.with_bias(r, bias)} for r in scored], key="d")
    assert chosen["false_positive_rate"] <= .15
    for other in sorted({max(r["logprob"]["no_finding"], r["logprob"]["abstain"]) - r["logprob"]["finding"] + 1e-6 for r in scored}):
        m = scores.decision_metrics([{**r, "d": scores.with_bias(r, other)} for r in scored], key="d")
        if m["false_positive_rate"] <= .15:
            assert m["recall"] <= chosen["recall"]
    result = heads.evaluate(scored, _cases(rows), bias)
    assert result["false_positive_rate"] == chosen["false_positive_rate"] and set(result["recall_at_fpr"]) == {"0.05", "0.10", "0.15"}
    assert 0 <= result["f1"] <= 1 and result["threshold_selected_on"] == "validation"


class _Base:
    def __init__(self, manifest):
        self.verified_records = type("Bundle", (), {"manifest": manifest})()


def test_related_examples_share_one_fold_and_pairs_are_never_split():
    rows, manifest = [], {}
    for i in range(30):
        pair = f"p{i // 2}" if i < 20 else None
        rows.append(_row(f"r{i}", "train", "finding" if i % 2 == 0 else "no_finding", pair))
        manifest[f"r{i}"] = {"group_id": f"g{i // 2}", "pair_id": pair,
                             "provenance": {"advisory_id": f"a{i // 4}", "repository_key": "big/repo" if i >= 26 else f"repo{i}"}}
    groups = features.components(_Base(manifest), rows)
    folds = features.assign_folds(groups)
    summary = features.fold_summary(rows, folds, groups)
    assert len({folds[f"r{i}"] for i in (26, 27, 28, 29)}) == 1  # one repository
    assert all(folds[f"r{2 * p}"] == folds[f"r{2 * p + 1}"] for p in range(10))
    assert folds["r0"] == folds["r3"]  # advisory a0 joins pairs p0 and p1
    assert summary["components"] == len(groups) and sum(sum(v.values()) for v in summary["folds"].values()) == 30
    folds["r1"] = (folds["r0"] + 1) % features.FOLDS
    with pytest.raises(ValueError, match="split across folds"):
        features.fold_summary(rows, folds, groups)


def test_prompt_layout_marks_exactly_the_numbered_code():
    tokenizer = OffsetTokenizer()
    row = _row("case", "validation", "finding", code="x = input()\neval(x)")
    layout = features.prompt_layout(tokenizer, row)
    rendered = tokenizer.apply_chat_template(row["messages"])
    start, end = layout["code"]
    assert rendered[start:end] == "1 | x = input()\n2 | eval(x)"
    assert layout["input_ids"] == tokenizer(rendered)["input_ids"] and layout["prompt_tokens"] == len(rendered)
    assert features.lexical_counts(row) and len(features.length_values(row, layout)) == 3
    broken = {**row, "code": "something else"}
    with pytest.raises(ValueError, match="numbered code"):
        features.prompt_layout(tokenizer, broken)

    class Trimming(OffsetTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return f"system\nuser:{messages[1]['content'].rstrip()}\nassistant:"

    padded = _row("pad", "validation", "finding", code="x = input()   ")
    start, end = features.prompt_layout(Trimming(), padded)["code"]
    assert Trimming().apply_chat_template(padded["messages"])[start:end] == "1 | x = input()"


torch_only = pytest.mark.skipif(not __import__("importlib").util.find_spec("torch"), reason="torch is not installed")


@torch_only
def test_prompt_states_ignore_the_decision_prefix_and_shards_are_immutable(tmp_path):
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    pytest.importorskip("safetensors")
    import torch
    from tests.tiny_qwen import cpu_reference_kernels, tiny_model

    tokenizer, model = OffsetTokenizer(), tiny_model()
    rows = [_row(f"c{i}", "validation", "finding", code=f"y{i} = f(x)\nz = y{i}") for i in range(3)]
    layouts = {r["id"]: features.prompt_layout(tokenizer, r) for r in rows}
    prefix = features.decision_prefix(tokenizer)
    decision_ids = scores.decision_token_ids(tokenizer)
    with cpu_reference_kernels():
        values, decision = features.forward_features(model, layouts["c0"], prefix, decision_ids, 4)
        ids = torch.tensor([layouts["c0"]["input_ids"]])
        with torch.inference_mode():
            alone = model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
            full = model(input_ids=torch.tensor([layouts["c0"]["input_ids"] + prefix]), use_cache=False).logits[0, -1]
        start, end = layouts["c0"]["code"]
        assert set(values) == set(features.representation_names())
        assert torch.allclose(values["late.last_prompt_token"], alone[3][0, -1], atol=1e-5)
        assert torch.allclose(values["final.code_mean"], alone[4][0, start:end].mean(0), atol=1e-5)
        expected = torch.log_softmax(full.float(), -1)
        assert torch.allclose(decision, torch.stack([expected[decision_ids[d]] for d in scores.DECISIONS]), atol=1e-5)

        store = features.FeatureStore(tmp_path, "plan-a")
        backend = type("B", (), {"_model": model})()
        features.extract_split(store, "foundation", backend, rows, layouts, prefix, decision_ids, lambda *_: None)
        loaded = store.load("foundation", "validation", rows)
        assert loaded["decision_logprobs"].shape == (3, 3) and loaded["mid.code_mean"].shape == (3, 64)
        assert torch.allclose(loaded["late.last_prompt_token"][0], values["late.last_prompt_token"])
        original = features.forward_features
        features.forward_features = lambda *_: pytest.fail("a complete shard was recomputed")
        try:
            features.extract_split(store, "foundation", backend, rows, layouts, prefix, decision_ids, lambda *_: None)
        finally:
            features.forward_features = original
    with pytest.raises(ValueError, match="does not bind"):
        features.FeatureStore(tmp_path, "plan-b").load("foundation", "validation", rows)
    with pytest.raises(ValueError, match="immutable"):
        store.write("foundation", "validation", 0, ["c0"], {"x": torch.zeros(1)})


def _synthetic(width=6, seed=0):
    import torch

    rng = random.Random(seed)
    examples = {}
    for split, pairs, extra in (("train", 40, 30), ("validation", 14, 10), ("development", 16, 10)):
        rows = []
        for p in range(pairs):
            rows += [_row(f"{split}-v{p}", split, "finding", f"{split}-p{p}"), _row(f"{split}-f{p}", split, "no_finding", f"{split}-p{p}")]
        rows += [_row(f"{split}-s{i}", split, ["finding", "no_finding", "abstain"][i % 3], language=["go", "python"][i % 2])
                 for i in range(extra)]
        examples[split] = rows
    layouts = {r["id"]: {"input_ids": [1] * (20 + len(r["code"])), "prompt_tokens": 20 + len(r["code"]), "code": [1, 5]}
               for rows in examples.values() for r in rows}
    folds = {}
    for i, row in enumerate(examples["train"]):
        folds[row["id"]] = (int(row["pair_id"].split("p")[-1]) if row["pair_id"] else i) % features.FOLDS
    tensors = {}
    for model, strength in (("e2_step200", 1.5), ("foundation", .8)):
        for split, rows in examples.items():
            shared = {r["pair_id"]: [rng.gauss(0, 1) for _ in range(width)] for r in rows if r["pair_id"]}
            data = {}
            for rep in features.representation_names():
                signal = strength if rep == "late.code_mean" else 0.1
                values = []
                for r in rows:
                    base = shared.get(r["pair_id"]) or [rng.gauss(0, 1) for _ in range(width)]
                    label = {"finding": 1.0, "no_finding": -1.0, "abstain": 0.0}[r["expected"]]
                    values.append([b + (signal * label if j == 0 else 0) + rng.gauss(0, .5) for j, b in enumerate(base)])
                data[rep] = torch.tensor(values)
            noisy = [[.6 * {"finding": 1, "no_finding": -1, "abstain": 0}[r["expected"]] + rng.gauss(0, 1), 0.0, -1.0] for r in rows]
            data["decision_logprobs"] = torch.log_softmax(torch.tensor(noisy), -1)
            data["prompt_tokens"] = torch.tensor([layouts[r["id"]]["prompt_tokens"] for r in rows])
            tensors[(model, split)] = data
    return examples, layouts, folds, tensors


@torch_only
def test_complete_e3_workflow_freezes_selection_before_development_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    from sentinel.eval import e3

    monkeypatch.setattr(heads, "STEPS", 25)
    monkeypatch.setattr(heads, "REPLICATES", 30)
    examples, layouts, folds, tensors = _synthetic()
    plan = {"version": e3.VERSION, "git": {"commit": "a" * 40, "dirty": False}}
    store = features.FeatureStore(tmp_path / "features", canonical_sha256(plan))
    for (model, split), data in tensors.items():
        rows = examples[split]
        for i in range(0, len(rows), features.SHARD_SIZE):
            store.write(model, split, i, [r["id"] for r in rows[i:i + features.SHARD_SIZE]],
                        {k: v[i:i + features.SHARD_SIZE] for k, v in data.items()})
    historical = {split: heads.rows_for(examples[split], tensors[("e2_step200", split)]["decision_logprobs"].tolist())
                  for split in ("validation", "development")}
    state = {"plan": plan, "examples": examples, "layouts": layouts, "folds": folds, "historical": historical}
    calls = []
    e3.analysis(tmp_path, state, store, lambda *a: calls.append(a))
    selection = json.loads((tmp_path / "selection.json").read_text())
    shared = json.loads((tmp_path / "shareable.json").read_text())["result"]
    assert calls and selection["frozen_before_development"] and "development" not in json.dumps(selection["advancement"])
    assert set(selection["primaries"]) == {"e3a/e2_step200", "e3a/foundation", "e3b/e2_step200", "e3b/foundation"}
    assert selection["candidates"]["e3a_linear/e2_step200"]["input"]["representation"] == "late.code_mean"
    assert all(set(a["meets"]) == set(e3.TARGETS) for a in selection["advancement"].values())
    assert shared["scope"]["weights_changed"] is False
    assert shared["historical_e2_reference"]["extracted_decision_logit_consistency"]["validation"]["max_abs_logprob_difference"] == 0
    assert set(shared["development_exploratory"]) == set(selection["candidates"])
    assert set(shared["e3b_pair_objective"]) == {"e2_step200", "foundation"}
    assert "case_id" not in json.dumps(shared) and "train-v0" not in json.dumps(shared)
    assert sorted(p.name for p in (tmp_path / "heads").iterdir())
    # A resumed CPU stage reproduces the immutable selection and report exactly.
    e3.analysis(tmp_path, state, store, lambda *_: None)
    tampered = {**selection, "primaries": {**selection["primaries"], "e3a/foundation": "e3a_linear/foundation"
                                           if selection["primaries"]["e3a/foundation"] != "e3a_linear/foundation" else "e3a_mlp/foundation"}}
    (tmp_path / "selection.json").write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="frozen selection differs"):
        e3.analysis(tmp_path, state, store, lambda *_: None)


@torch_only
def test_heads_fit_the_signal_and_the_pair_objective_orders_twins():
    import torch

    examples, _, folds, tensors = _synthetic(seed=2)
    rows = examples["train"]
    x = tensors[("e2_step200", "train")]["late.code_mean"]
    mean, scale = heads.standardizer(x)
    z = (x - mean) / scale
    labels = heads.label_tensor(rows)
    pairs = features.complete_pairs(rows)
    index = torch.tensor(pairs)
    losses = {}
    for objective in heads.OBJECTIVES:
        model = heads.fit_head({"head": "projected", "objective": objective, "decay": 1e-3}, z, labels, pairs, 1)
        with torch.no_grad():
            losses[objective] = float(heads.pair_loss(model(z), index))
    assert losses["classification_pair"] < losses["classification"]
    linear = heads.fit_head({"head": "linear", "l2": 1e-3}, z, labels, pairs, 1)
    assert heads.cross_pair_auc(heads.rows_for(rows, heads.predict(linear, z).tolist())) > .9
    cv = heads.cross_validate([{"head": "linear", "l2": 1e-2}], x, rows, folds)
    (result,) = cv.values()
    assert len(result["folds"]) == features.FOLDS and result["mean"]["cross_pair_auc"] > .7


def test_e3_gpu_run_needs_its_own_approval_and_plan(tmp_path, monkeypatch):
    from sentinel.eval import e3

    monkeypatch.setattr(e3, "ROOT", tmp_path / "e3")
    monkeypatch.setattr(e3, "inputs", lambda *_: pytest.fail("unapproved run read inputs"))
    monkeypatch.delenv(e3.APPROVAL, raising=False)
    monkeypatch.setenv("E2PLUS_EVAL_APPROVED", "1")
    with pytest.raises(SystemExit) as exc:
        e3.main(["run", "--tokenizer-dir", str(tmp_path)])
    assert exc.value.code == 2 and not (tmp_path / "e3").exists()
    monkeypatch.setenv(e3.APPROVAL, "1")
    monkeypatch.setattr(e3, "locked_budget", lambda *_: pytest.fail("budget opened without a plan"))
    with pytest.raises(SystemExit) as exc:
        e3.main(["run", "--tokenizer-dir", str(tmp_path)])
    assert exc.value.code == 2
    (tmp_path / "e3").mkdir()
    (tmp_path / "e3/budget.json").write_text(json.dumps({"version": 1, "hourly_usd": 1.861, "attempts": [], "active": None}))
    with pytest.raises(SystemExit) as exc:
        e3.main(["_worker", "--tokenizer-dir", str(tmp_path), "--seconds", "60", "--elapsed-before", "0"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        e3.main(["preflight", "--tokenizer-dir", str(tmp_path), "--max-hours", "5"])
    assert exc.value.code == 2


def test_cpu_plan_uses_the_governed_loader_and_exact_prompts(bundle, monkeypatch, tmp_path):
    from sentinel.eval import e3

    old, base, *_ = bundle
    tokenizer = OffsetTokenizer(shift=3)
    proof = {**old["proof"], "context_tokens": 100_000, "e2_decision_token_ids": scores.decision_token_ids(tokenizer)}
    assert proof["e2_decision_token_ids"] == old["proof"]["e2_decision_token_ids"]
    monkeypatch.setattr(g1_compatibility, "load_tokenizer", lambda *_a, **_k: (tokenizer, proof))
    state = e3.inputs(tmp_path, e3._limits(1.861, 3, 5.583))
    plan = state["plan"]
    train = state["examples"]["train"]
    assert len(train) == base.examples_by_task["train"]["detection"] and plan["data"]["train_detection_examples"] == len(train)
    chats = {c["record_id"]: c["messages"][:2] for c in base.train if c["task"] == "detection"}
    assert all(row["messages"] == chats[row["id"]] for row in train)
    assert plan["layouts"]["train"]["count"] == len(train) and plan["estimate"]["planned_hours"] > 0
    assert set(plan["folds"]) >= {"folds", "components", "assignment_sha256"}
    assert Counter(r["expected"] for r in train) == Counter(plan["data"]["train_labels"])
    assert json.loads(json.dumps(plan)) == plan  # immutable publication compares the JSON form
