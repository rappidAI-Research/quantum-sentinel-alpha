"""Garden v8 objective on CPU: the production loss functions and the real training loop on a tiny,
randomly initialised Qwen3.5-architecture model (tests/test_train_smoke.py), fed by a synthetic v8 export.

Covered: mixed single/pair micro-batch accumulation equals the per-example reference gradient (padding and
masks included), the pair ranking term carries the pair's tier weight, ranking never touches the abstain
logit and uses exactly the evaluation score, and an interrupted run resumes to the same adapter."""
import dataclasses
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from safetensors.torch import load_file  # noqa: E402

from sentinel.train import garden_v8, trainer  # noqa: E402
from sentinel.train.config import ObjectiveSettings  # noqa: E402
from sentinel.train.data import IGNORE_INDEX, EncodedExample, encode_all, example_windows, pair_batches, with_pairs  # noqa: E402
from tests.test_garden_v8_train import _config, _families, write_export  # noqa: E402
from tests.test_train_smoke import TINY_TARGETS, tiny_model  # noqa: E402
from tests.train_fixtures import CharTokenizer  # noqa: E402

PRIMARY = ObjectiveSettings(10.0, 1.0, 1.0)


@pytest.fixture(autouse=True)
def verified_files(monkeypatch):
    from sentinel.eval import cache_validation, preflight

    monkeypatch.setattr(trainer, "verify_foundation",
                        lambda config: {"revision": config.revision, "method": "test", "files_sha256": {}})
    # the tiny CPU model stands in for the GPU placement and kernel checks (as in tests/test_q.py)
    monkeypatch.setattr(preflight, "placement", lambda _: {"parameters_by_device": {"cuda": 1}, "offloading": False})
    monkeypatch.setattr(cache_validation, "selected_kernels", lambda _: dict.fromkeys("abcd", "synthetic.optimized"))


def _arm(tmp_path: Path, arm: str = "primary", accumulation: int = 4, **training):
    base = _config(arm)
    config = dataclasses.replace(
        base,
        quantization=dataclasses.replace(base.quantization, mode="none", compute_dtype="float32"),
        lora=dataclasses.replace(base.lora, expected_target_count=TINY_TARGETS),
        training=dataclasses.replace(base.training, gradient_accumulation_steps=accumulation, num_epochs=1,
                                     gradient_checkpointing=False, learning_rate=1e-3, **training),
        output_dir=tmp_path / "run")
    train, validation = _families(n_train=6, n_validation=2)
    manifest = write_export(tmp_path / "export", train, validation)
    data = garden_v8.load_arm(config, CharTokenizer(), export_dir=tmp_path / "export", manifest_path=manifest,
                              verify_identity=False)
    return config, data


def _encoded(config, data):
    encoded, dropped = encode_all(CharTokenizer(), data.train, config.data.max_seq_len, config.data.end_of_turn)
    assert not dropped
    return with_pairs(encoded, data.pairs)


def _reference_loss(model, example: EncodedExample, decision_weight: float):
    """One example alone (no padding): its decision-weighted, per-example normalized token loss."""
    ids = torch.tensor([example.input_ids])
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]
    labels = torch.tensor(example.labels)
    total, weight_sum = 0.0, 0.0
    for position in range(1, len(example.labels)):
        if example.labels[position] == IGNORE_INDEX:
            continue
        w = decision_weight if position == example.decision_index else 1.0
        total = total + w * torch.nn.functional.cross_entropy(logits[position - 1:position], labels[position:position + 1])
        weight_sum += w
    return total / weight_sum, logits


def test_mixed_pair_and_single_micro_batches_accumulate_to_the_per_example_reference(tmp_path):
    config, data = _arm(tmp_path)
    examples = _encoded(config, data)
    ids = trainer.decision_token_ids(examples)
    micro = pair_batches(examples, 0, config.training.seed)
    windows = example_windows(micro, config.training.gradient_accumulation_steps)
    start, end = next(w for w in windows if {len(b) for b in micro[w[0]:w[1]]} == {1, 2})
    window = micro[start:end]
    n = sum(len(b) for b in window)
    model = tiny_model(config.revision).float()

    model.zero_grad()
    for batch in window:  # the trainer's path: padded micro-batches, each divided by the step's examples
        inputs = trainer._to_tensors(batch, 0, "cpu")
        (trainer.pair_objective_loss(model, inputs, batch, PRIMARY, ids) / n).backward()
    production = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    model.zero_grad()
    total = 0.0
    for batch in window:  # reference: every example on its own, no padding
        parts = [_reference_loss(model, e, PRIMARY.decision_token_weight) for e in batch]
        total = total + sum(loss * e.weight for (loss, _), e in zip(parts, batch))
        if len(batch) == 2:
            (_, lv), (_, lf) = parts
            v, f = batch
            margin = ((lv[v.decision_index - 1, ids["finding"]] - lv[v.decision_index - 1, ids["no_finding"]])
                      - (lf[f.decision_index - 1, ids["finding"]] - lf[f.decision_index - 1, ids["no_finding"]]))
            total = total + (v.weight + f.weight) / 2 * torch.nn.functional.softplus(-margin)
    (total / n).backward()
    reference = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    assert production.keys() == reference.keys() and production
    for key in production:
        assert torch.allclose(production[key], reference[key], atol=1e-6, rtol=1e-4), key


def test_ranking_term_carries_the_pair_tier_weight_and_is_unchanged_at_weight_one():
    logits = torch.randn(2, 6, 11, generator=torch.Generator().manual_seed(1))
    labels = torch.full((2, 6), IGNORE_INDEX)
    labels[0, 3:] = torch.tensor([3, 4, 5])
    labels[1, 4:] = torch.tensor([7, 8])
    model = lambda **kw: type("Out", (), {"logits": logits})()  # noqa: E731
    inputs = {"input_ids": torch.zeros(2, 6, dtype=torch.long), "attention_mask": torch.ones(2, 6), "labels": labels}
    pair = [EncodedExample("v", [0] * 6, labels[0].tolist(), decision="finding", decision_index=3, pair_id="p"),
            EncodedExample("f", [0] * 6, labels[1].tolist(), decision="no_finding", decision_index=4, pair_id="p")]
    ids = {"finding": 1, "no_finding": 2, "abstain": 9}
    rank = float(trainer.pair_rank_loss(logits, pair, ids))
    def ranking_part(batch):
        return float(trainer.pair_objective_loss(model, inputs, batch, PRIMARY, ids)
                     - trainer.pair_objective_loss(model, inputs, batch, ObjectiveSettings(10.0, 1.0, 0.0), ids))
    assert ranking_part(pair) == pytest.approx(rank)  # weight 1.0: every run before Garden v8
    tier_c = [dataclasses.replace(e, weight=0.4) for e in pair]
    assert ranking_part(tier_c) == pytest.approx(0.4 * rank)


def test_ranking_uses_the_evaluation_score_and_never_moves_the_abstain_logit():
    logits = torch.randn(2, 6, 11, generator=torch.Generator().manual_seed(2), requires_grad=True)
    pair = [EncodedExample("v", [0] * 6, [IGNORE_INDEX] * 6, decision="finding", decision_index=3, pair_id="p"),
            EncodedExample("f", [0] * 6, [IGNORE_INDEX] * 6, decision="no_finding", decision_index=4, pair_id="p")]
    ids = {"finding": 1, "no_finding": 2, "abstain": 9}
    logprob = torch.log_softmax(logits.detach(), dim=-1)
    for row, e in enumerate(pair):  # sentinel.eval.decision_scores.finding_score = logprob(finding) - logprob(no)
        score = logprob[row, e.decision_index - 1, 1] - logprob[row, e.decision_index - 1, 2]
        assert float(trainer.decision_margin(logits.detach(), row, e, ids)) == pytest.approx(float(score), abs=1e-5)
    trainer.pair_rank_loss(logits, pair, ids).backward()
    assert float(logits.grad[:, :, ids["abstain"]].abs().sum()) == 0.0
    assert float(logits.grad[0, 2, ids["finding"]]) < 0 < float(logits.grad[1, 3, ids["finding"]])


def _adapter(path: Path) -> dict:
    return load_file(str(path / "adapter" / "adapter_model.safetensors"))


def test_interrupted_v8_run_resumes_to_the_same_adapter(tmp_path, monkeypatch):
    def loader(config):
        return tiny_model(config.revision), CharTokenizer()

    config, data = _arm(tmp_path / "a", save_every_steps=1, eval_every_steps=1000, keep_last_checkpoints=3)
    total = data.garden_v8["total_steps"]
    assert total >= 3
    straight = trainer._train(config, data, model_loader=loader, log=lambda _: None)
    assert straight["status"] == "completed" and straight["state"]["step"] == total

    second, data2 = _arm(tmp_path / "b", save_every_steps=1, eval_every_steps=1000, keep_last_checkpoints=3)
    assert data2.encoding_digests == data.encoding_digests
    last = {"step": 0}

    def log(line):
        if line.startswith('{"step"'):
            last["step"] = json.loads(line)["step"]

    real = trainer.pair_objective_loss

    def interrupt(*args):
        if last["step"] == 2:
            raise KeyboardInterrupt
        return real(*args)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "pair_objective_loss", interrupt)
        with pytest.raises(KeyboardInterrupt):
            trainer._train(second, data2, model_loader=loader, log=log)
    run = json.loads((second.output_dir / "run.json").read_text())
    assert run["status"] == "interrupted" and run["interrupt_checkpoint"].endswith("step-000002")
    resumed = trainer._train(second, data2, resume=True, model_loader=loader, log=lambda _: None)
    assert resumed["status"] == "completed" and resumed["state"]["step"] == total
    a, b = _adapter(config.output_dir), _adapter(second.output_dir)
    assert a.keys() == b.keys()
    for key in a:
        assert torch.allclose(a[key], b[key], atol=1e-6), key
