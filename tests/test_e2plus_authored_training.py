"""Qualification and endpoint regressions using synthetic CPU-only fixtures."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from sentinel.eval import cache_validation, e2plus as evaluation, preflight
from sentinel.garden import e2plus_authored as authored, e2plus_qualification as qualification, render
from sentinel.garden.supervision import canonical_sha256
from sentinel.garden.v7_review import publish_private_json
from sentinel.train import e2plus, trainer
from sentinel.train.data import EncodedExample, TrainingData, VerifiedRecords, encoding_sha256
from tests.test_e2plus import REVIEW_TIME, _base_pair, _encoded

FIXTURE_HUMAN = {"id": "test-only fixture identity", "type": "human"}


@pytest.fixture
def authored_review(tmp_path, monkeypatch):
    # The ledger and owner entry are test inputs for a fabricated family, never
    # a review or authorization of any committed corpus record.
    family = "qualification-fixture"
    cases = {
        "finding": "def inspect_stamp(page):\n    return page['name']\n",
        "corrected": "def inspect_stamp(page):\n    return page['name'] if page['signed'] else None\n",
        "hard_negative": "def names(catalog):\n    return [page['name'] for page in catalog if page['signed']]\n",
        "abstain": "def listing(document):\n    return current_policy(document)\n",
    }
    candidate = {
        "family": {"split": "candidate_train"},
        "members": {
            role: {
                "id": f"test-only-{role}", "pair_id": family if role in {"finding", "corrected"} else None,
                "input": {"file": "stamps.py", "language": "python", "code": code, "context": "Catalog policy."},
                "target": {"decision": authored.ROLES[role], "evidence": "Sample fixture policy disposition."}
                | ({"cwe": "CWE-754", "start_line": 2, "end_line": 2} if role == "finding" else {}),
            }
            for role, code in cases.items()
        },
    }
    proof = tmp_path / "test-proof.json"
    publish_private_json({"test_only": True}, proof)
    binding = {"manifest_sha256": "a" * 64, "verification_sha256": e2plus.file_sha256(proof)}
    row = {"family_id": family, "binding_sha256": canonical_sha256(candidate), "status": "pending"}
    blank = {"version": qualification.VERSION, "bindings": binding, "reviews": [row]}
    package = {"version": qualification.VERSION, "bindings": binding, "ledger": blank,
               "families": {family: candidate}}
    reviews = deepcopy(blank)
    reviews["reviews"][0].update(
        status="accepted", actor=FIXTURE_HUMAN, timestamp=REVIEW_TIME, attestation=qualification.REVIEW_ATTESTATION,
        assessment={role: {**member["target"], "anchors": [[2, 2]]}
                    for role, member in candidate["members"].items()},
    )
    ledger_path = tmp_path / "test-review.json"
    publish_private_json(reviews, ledger_path)
    authorization = {"version": qualification.VERSION, "decision": qualification.AUTHORIZE,
                     "bindings": {**binding, "reviews_sha256": e2plus.file_sha256(ledger_path)},
                     "actor": FIXTURE_HUMAN, "timestamp": REVIEW_TIME}
    approval_path = tmp_path / "test-authorization.json"
    publish_private_json(authorization, approval_path)
    monkeypatch.setattr(e2plus, "authored_package", lambda _: package)
    return package, reviews, authorization, proof, ledger_path, approval_path


def test_authored_frozen_receipt_matches_each_decision_and_rejects_v1(authored_review, monkeypatch, tmp_path):
    package, _, _, proof, reviews, authorization = authored_review
    pair = _base_pair("python", 0)
    standalone = [
        {"record_id": f"baseline-{decision}", "kind": "synthetic", "pair_id": None,
         "input": {"language": "python", "file": "original.py", "context": "", "code": code},
         "target": {"decision": decision, "evidence": "Fixture-only E2 reference behavior."}}
        for decision, code in (("no_finding", "def score(k):\n    return min(k, 5)\n"),
                               ("abstain", "def format_status(p):\n    return rules.lookup(p)\n"))
    ]
    originals = pair + standalone
    patch = {"record_id": "original-patch", "task": "patch",
             "messages": [{"role": "assistant", "content": "unchanged patch fixture"}]}
    chats = [render.to_chat_example(row) for row in originals]
    counts = {"train": {"detection": len(originals), "patch": 1}, "validation": {"detection": 1, "patch": 0}}
    base = TrainingData(chats + [patch], [chats[0]], "synthetic-base", tuple(row["record_id"] for row in originals),
                        4, examples_by_task=counts, verified_records=VerifiedRecords(originals, [], {}, "m", "v"))
    monkeypatch.setattr(e2plus, "_freeze_git", lambda: {"commit": "f" * 40, "dirty": False})
    monkeypatch.setattr(e2plus, "load_base", lambda: base)
    monkeypatch.setattr(e2plus, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(e2plus, "encode", lambda _, examples: [_encoded(row) for row in examples])
    out = tmp_path / "authored-readiness.json"
    e2plus.main(["authored-freeze", "--verification", str(proof), "--reviews", str(reviews),
                 "--authorization", str(authorization), "--tokenizer-dir", str(tmp_path), "--out", str(out)])
    frozen_sha = e2plus.file_sha256(out)
    control, data = [e2plus.load_arm(e2plus.config_for(arm, authored=True), out, frozen_sha)
                     for arm in ("control", "data")]
    assert data.e2plus["authored_manifest_sha256"] == package["bindings"]["manifest_sha256"]
    assert data.train[:len(base.train)] == control.train[:len(base.train)] == base.train
    assert data.validation == control.validation == base.validation
    assert len(data.train) == len(control.train) == len(base.train) + 4
    assert [_encoded(row).decision for row in data.train] == [_encoded(row).decision for row in control.train]
    assert data.encoding_digests.keys() == {"train", "validation"}
    with pytest.raises(ValueError, match="configuration for this readiness"):
        e2plus.load_arm(e2plus.config_for("data"), out, frozen_sha)
    with pytest.raises(ValueError, match="only the matched control and data"):
        e2plus.config_for("objective", authored=True)
    reviews.write_text(reviews.read_text() + "\n")
    with pytest.raises(ValueError, match="separate owner authorization"):
        e2plus.load_frozen(out, frozen_sha)


@pytest.mark.parametrize("change", ["pending", "no-owner", "machine-review", "evaluation", "incomplete", "label"])
def test_failed_authored_qualification_admits_zero_records(change, authored_review):
    package, ledger, owner, *_ = authored_review
    review = ledger["reviews"][0]
    if change == "pending":
        review["status"] = "pending"
    elif change == "no-owner":
        owner = {}
    elif change == "machine-review":
        review["actor"] = {"type": "automation", "id": "test-fixture"}
    elif change == "evaluation":
        review["family_id"] = "redaction-state"
    elif change == "incomplete":
        del review["assessment"]["abstain"]
    else:
        review["assessment"]["finding"]["cwe"] = "CWE-20"
    with pytest.raises(ValueError):
        qualification.qualify(package, ledger, owner, (owner.get("bindings") or {}).get("reviews_sha256", ""))


def test_authored_qualification_refuses_unisolated_proof():
    with pytest.raises(ValueError, match="isolated property verification"):
        qualification.prepare({"isolation": "bounded trusted local processes"}, "c" * 64)


def test_step_200_runs_full_schedule_resume_and_refuses_corrupt_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    e2plus_config = e2plus.config_for("data", authored=True)
    model_path = tmp_path / "synthetic-cpu-model"
    small = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=1, name_or_path=str(model_path))
    small.save_pretrained(model_path)
    config = replace(
        e2plus_config, output_dir=tmp_path / "paused", model_id=str(model_path),
        lora=replace(e2plus_config.lora, rank=2, expected_target_count=7),
        quantization=replace(e2plus_config.quantization, mode="none", compute_dtype="float32"),
        training=replace(e2plus_config.training, gradient_accumulation_steps=1, gradient_checkpointing=False,
                         save_every_steps=100, eval_every_steps=100),
    )

    def loader(_):
        model = LlamaForCausalLM(LlamaConfig.from_pretrained(model_path))
        model.name_or_path = str(model_path)
        return model, SimpleNamespace(pad_token_id=0, eos_token_id=2)

    rows = [EncodedExample(f"fixture-{i}", [1, (i % 7) + 3, 10, 11, 2], [-100, -100, 10, 11, 2],
                           task="detection", prompt_tokens=2, decision_index=2, decision="finding")
            for i in range(180)]
    validation = rows[:1]
    digests = {name: encoding_sha256(examples) for name, examples in (("train", rows), ("validation", validation))}
    data = TrainingData(rows, validation, "a" * 64, tuple(row.record_id for row in rows), 1,
                        readiness_sha256="b" * 64, encoding_digests=digests,
                        e2plus={"arm": "data", "authored_manifest_sha256": "c" * 64})

    monkeypatch.setenv("E2PLUS_GPU_APPROVED", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(e2plus, "load_arm", lambda *_: data)
    monkeypatch.setattr(trainer, "git_state", lambda _: {"commit": "f" * 40, "dirty": False})
    monkeypatch.setattr(trainer, "encode_all", lambda _tok, examples, *_args, **_kw: (examples, []))
    monkeypatch.setattr(preflight, "placement", lambda _: {"parameters_by_device": {"cuda": 1}, "offloading": False})
    monkeypatch.setattr(cache_validation, "selected_kernels", lambda _: dict.fromkeys("abcd", "synthetic.optimized"))

    options = dict(model_loader=loader, revision_verifier=lambda cfg: {"revision": cfg.revision},
                   project_root=e2plus.PROJECT_ROOT, log=lambda _: None)
    baseline = replace(config, output_dir=tmp_path / "uninterrupted")
    paused = trainer.train(config, None, stop_at_step=200, **options)
    full = trainer.train(baseline, None, **options)
    assert paused["status"] == "paused" and paused["state"]["step"] == 200
    assert paused["schedule"] == full["schedule"] == {"steps_per_epoch": 180, "total_steps": 346}
    receipt = {"git": paused["git"], "plan": {"optimizer": {"steps_per_epoch": 180, "steps": 346}}}
    adapter, identity = evaluation.candidate_checkpoint(config, data, receipt)
    reference = baseline.output_dir / "checkpoints/step-000200/adapter/adapter_model.safetensors"
    assert (adapter / "adapter_model.safetensors").read_bytes() == reference.read_bytes()
    assert not (config.output_dir / "adapter").exists()

    state = adapter.parent / "trainer_state.pt"
    body = state.read_bytes()
    state.write_bytes(body + b"bad checkpoint")
    with pytest.raises(RuntimeError, match="modified after it was written"):
        trainer.train(config, None, resume=True, **{**options, "model_loader": lambda _: pytest.fail("weight load on corruption")})
    state.write_bytes(body)

    objective = trainer.objective_loss
    step = 200

    def interrupt_after_a_few_updates(*args):
        if step == 203:
            raise KeyboardInterrupt
        return objective(*args)

    def observe(line):
        nonlocal step
        if line.startswith("{"):
            step = json.loads(line)["step"]

    with monkeypatch.context() as interrupted:
        interrupted.setattr(trainer, "objective_loss", interrupt_after_a_few_updates)
        with pytest.raises(KeyboardInterrupt):
            trainer.train(config, None, resume=True, **{**options, "log": observe})
    failed = json.loads((config.output_dir / "run.json").read_text())
    assert failed["status"] == "interrupted" and failed["state"]["step"] == 203
    assert failed["interrupt_checkpoint"] == str(adapter.parent)
    with pytest.raises(ValueError, match="explicitly paused"):
        evaluation.candidate_checkpoint(config, data, receipt)

    resumed = trainer.train(config, None, resume=True, **options)
    assert resumed["status"] == "completed" and resumed["state"]["step"] == 346
    assert resumed["resumed_from"] == str(adapter.parent)
    assert evaluation.candidate_checkpoint(config, data, receipt) == (adapter, identity)
    from_resume = load_file(str(config.output_dir / "adapter/adapter_model.safetensors"))
    from_full = load_file(str(baseline.output_dir / "adapter/adapter_model.safetensors"))
    assert set(from_resume) == set(from_full)
    assert all(torch.equal(value, from_full[key]) for key, value in from_resume.items())
    assert resumed["state"]["history"][-1]["learning_rate"] == full["state"]["history"][-1]["learning_rate"]
