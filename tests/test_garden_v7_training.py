"""CPU contract regressions: synthetic examples/reviews, never real approval or training."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sentinel.garden import supervision
from sentinel.garden.v7_review import CHECKS, REVIEW_ATTESTATION, empty_ledger, review_binding
from sentinel.garden.v7_semantics import build_sidecar
from sentinel.train import data as train_data
from sentinel.train.config import NORMALIZED_OBJECTIVE, SEMANTIC_LAYER, ObjectiveSettings, load_train_config
from sentinel.train.data import GovernanceError, encode_all, encode_target, load_training_data, pad_batch
from sentinel.train.field_objective import audit, coefficients, field_losses
from sentinel.train.semantic import apply_semantic_layer, require_activation
from sentinel.train.trainer import checkpoint_provenance, objective_loss, supervision_prompt_version, train
from tests.train_fixtures import CharTokenizer, GardenWorkdir, approved_registry

ROOT = Path(__file__).resolve().parents[1]


class OffsetTokenizer(CharTokenizer):
    def decode(self, ids, **kwargs):
        return "".join("<|im_end|>" if token == 2 else chr(token - 3) for token in ids)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        result = super().__call__(text, add_special_tokens)
        if return_offsets_mapping:
            offsets, i = [], 0
            while i < len(text):
                end = i + (len("<|im_end|>") if text.startswith("<|im_end|>", i) else 1)
                offsets.append((i, end))
                i = end
            result["offset_mapping"] = offsets
        return result


def example(decision="finding", evidence="The visible call uses the input."):
    payload = {"decision": decision}
    if decision == "finding":
        payload.update(cwe="CWE-89", start_line=2, end_line=3)
    payload["evidence"] = evidence
    return {"record_id": "synthetic", "task": "detection", "prompt_version": "quickeval-review-v2",
            "messages": [{"role": "system", "content": "Review the source"}, {"role": "user", "content": "source"},
                         {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)}]}


@pytest.mark.parametrize("decision", ["finding", "no_finding", "abstain"])
def test_evidence_tokens_do_not_dilute_decision_coefficient_or_local_logit_gradient(decision):
    torch = pytest.importorskip("torch")
    gradients = []
    for evidence in ("short", "Unicode: ä and escaped \"quote\". " * 20):
        enc = encode_target(OffsetTokenizer(), example(decision, evidence), "<|im_end|>", normalized=True)
        weights = coefficients(enc, 0.2)
        assert weights["decision"] == 0.2 and sum(weights.values()) == pytest.approx(1)
        assert weights["evidence"] == pytest.approx(0.2 if decision == "finding" else 0.4)
        assert all(g is None for g in enc.loss_groups[:enc.prompt_tokens])
        assert enc.loss_groups[enc.decision_index] == "decision"
        logits = torch.zeros(1, len(enc.labels), 256, requires_grad=True)
        labels = torch.tensor([enc.labels])
        loss = field_losses(logits, labels, [enc], 0.2)[0]
        loss.backward()
        gradients.append(logits.grad[0, enc.decision_index - 1].clone())
        assert loss.item() == pytest.approx(float(torch.log(torch.tensor(256.0))))
        assert audit([enc])["by_class"][decision]["mean_coefficients"]["decision"] == 0.2
    assert torch.equal(*gradients)  # logit-local derivative, NOT the shared-model gradient.


def test_legacy_loss_dilution_is_preserved_and_normalized_loss_routes_correctly():
    torch = pytest.importorskip("torch")
    from sentinel.train.trainer import example_losses
    shares = []
    for text in ("short", "long " * 40):
        enc = encode_target(OffsetTokenizer(), example(evidence=text), "<|im_end|>", normalized=True)
        logits = torch.zeros(1, len(enc.labels), 256, requires_grad=True)
        inputs = {k: torch.tensor(v) for k, v in pad_batch([enc], 0).items()}
        legacy = example_losses(logits, inputs["labels"], [enc], 10)[0][0]
        legacy.backward()
        shares.append(float(-logits.grad[0, enc.decision_index - 1, enc.input_ids[enc.decision_index]]))
        model = lambda **kwargs: SimpleNamespace(logits=logits)
        normalized = objective_loss(model, inputs, [enc], ObjectiveSettings(normalization=NORMALIZED_OBJECTIVE))
        assert normalized.item() == pytest.approx(float(torch.log(torch.tensor(256.0))))
    assert shares[1] < shares[0]


def test_normalized_masks_fail_closed_on_missing_fields_offsets_and_wrong_boundary():
    with pytest.raises(ValueError, match="round-trip|exact tokenizer offsets"):
        encode_target(CharTokenizer(), example(), "<|im_end|>", normalized=True)
    with pytest.raises(ValueError, match="nonempty"):
        encode_target(OffsetTokenizer(), example(evidence=""), "<|im_end|>", normalized=True)
    enc = encode_target(OffsetTokenizer(), example(), "<|im_end|>", normalized=True)
    groups = list(enc.loss_groups)
    groups[enc.decision_index] = "format"
    with pytest.raises(ValueError, match="deciding"):
        coefficients(replace(enc, loss_groups=tuple(groups)), 0.2)
    reordered = example()
    payload = json.loads(reordered["messages"][-1]["content"])
    reordered["messages"][-1]["content"] = json.dumps({"evidence": payload.pop("evidence"), **payload})
    with pytest.raises(ValueError, match="decision-first"):
        encode_target(OffsetTokenizer(), reordered, "<|im_end|>", normalized=True)


@pytest.fixture
def governed(monkeypatch):
    garden = GardenWorkdir().write()
    monkeypatch.setattr(train_data, "load_registry", approved_registry)
    data = load_training_data(garden.config_path, approvals=garden.approvals, tasks=("detection", "patch"), retain_records=True)
    yield garden, data
    garden.cleanup()


def synthetic_reviewed_sidecar(data):
    # The worker is invoked only on synthetic test source; no private repository code.
    from sentinel.garden._v7_fact_worker import analyze
    packets = {r["record_id"]: analyze({"code": r["input"]["code"], "language": "python", "start_line": 1})
               for r in data.verified_records.train + data.verified_records.validation}
    skeleton = build_sidecar(data.verified_records, data.sha256, packets)
    claims = {}
    for row in skeleton["records"]:
        syntax = row["semantic_claims"][0]
        roles = ["program_behavior", "decision_justification"]
        roles += {"finding": ["security_precondition", "missing_protection", "cwe_justification"],
                  "no_finding": ["protection"], "abstain": ["uncertainty"]}[row["original"]["label"]["decision"]]
        claims[row["original"]["record_id"]] = [{**copy.deepcopy(syntax), "claim_id": f"synthetic-{role}",
            "text": f"Synthetic {role} assertion for testing.", "evidence_domain": "visible_semantics", "status": "pending", "role": role}
            for role in roles]
    sidecar = build_sidecar(data.verified_records, data.sha256, packets, claims_by_record=claims)
    ledger = empty_ledger(sidecar)
    for row in sidecar["records"]:
        if row["original"]["split"] != "train":
            continue
        ledger["reviews"].append({"binding": review_binding(row), "reviewer": {
            "id": "synthetic-test-reviewer", "type": "human", "independent": True, "qualified": True, "qualification": "Synthetic fixture only"},
            "timestamp": "2026-12-03T00:00:00Z", "attestation": REVIEW_ATTESTATION, "decision": "approve",
            "checks": {name: True for name in CHECKS}, "label_status": "supported", "justification": "Synthetic fixture, not real approval",
            "claim_reviews": [{"claim_id": c["claim_id"], "status": "supported", "justification": "Synthetic fixture", "fact_refs": c["fact_refs"]}
                              for c in row["semantic_claims"]], "dispute_resolution": None,
            "negative_scope": "verified_specific_correction" if row["original"]["label"]["decision"] == "no_finding" else None})
    return sidecar, ledger


def test_governed_sidecar_render_masks_objective_checkpoint_identity_chain(governed, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    garden, data = governed
    before = {p.name: p.read_bytes() for p in garden.workdir.iterdir() if p.is_file()}
    sidecar, ledger = synthetic_reviewed_sidecar(data)
    control = apply_semantic_layer(data, sidecar, ledger, "control")
    candidate = apply_semantic_layer(data, sidecar, ledger, "candidate")
    assert control.train == data.train and control.validation == candidate.validation == data.validation
    assert candidate.pairs == control.pairs == data.pairs
    assert candidate.supervision_layer["cohort_sha256"] == control.supervision_layer["cohort_sha256"]
    for original, changed in zip(control.train, candidate.train):
        assert original["messages"][:-1] == changed["messages"][:-1]
        if original["task"] == "patch":
            assert original == changed
        else:
            old = json.loads(original["messages"][-1]["content"])
            new = json.loads(changed["messages"][-1]["content"])
            assert old.pop("evidence") != new.pop("evidence")
            assert old == new
    encoded, dropped = encode_all(OffsetTokenizer(), candidate.train, 20000, "<|im_end|>", normalized=True)
    assert not dropped and {e.task for e in encoded} == {"detection", "patch"}
    for enc in encoded:
        logits = torch.zeros(1, len(enc.labels), 256)
        assert torch.isfinite(field_losses(logits, torch.tensor([enc.labels]), [enc], 0.2)[0])
    assert before == {p.name: p.read_bytes() for p in garden.workdir.iterdir() if p.is_file()}
    config = load_train_config(ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml")
    config = replace(config, data=replace(config.data, supervision_layer=SEMANTIC_LAYER, semantic_arm="candidate", semantic_protocol_sha256="f" * 64),
                     objective=ObjectiveSettings(normalization=NORMALIZED_OBJECTIVE), output_dir=tmp_path / "unused")
    provenance = checkpoint_provenance(config, candidate)
    assert provenance["objective"]["normalization"] == NORMALIZED_OBJECTIVE
    assert supervision_prompt_version(provenance["supervision_layer"]) == "quickeval-review-v2"
    with pytest.raises(GovernanceError, match="disabled"):
        train(config, candidate, model_loader=lambda _: pytest.fail("model load before activation"))
    assert not config.output_dir.exists()
    from sentinel.eval.parse import parse_model_output
    records = {r["record_id"]: r for r in garden.train}
    for item in candidate.train:
        if item["task"] == "detection":
            parsed = parse_model_output(item["messages"][-1]["content"], {"case_id": item["record_id"], **records[item["record_id"]]["input"]})
            assert parsed.prediction["decision"] == records[item["record_id"]]["target"]["decision"]


def test_pending_preview_and_pair_closure_never_drop_validation(governed):
    _, data = governed
    sidecar, ledger = synthetic_reviewed_sidecar(data)
    pending = apply_semantic_layer(data, sidecar, empty_ledger(sidecar), "candidate")
    assert pending.train == [] and pending.validation == data.validation
    pair_id = next(iter(data.pairs.values()))
    member = next(rid for rid, pair in data.pairs.items() if pair == pair_id)
    ledger["reviews"] = [r for r in ledger["reviews"] if r["binding"]["record_id"] != member]
    view = apply_semantic_layer(data, sidecar, ledger, "candidate")
    assert not any(e["record_id"] in {rid for rid, pair in data.pairs.items() if pair == pair_id} for e in view.train)
    assert view.validation == data.validation
    assert any(r["reason"] == "pair_member_not_semantically_eligible" for r in view.supervision_layer["cohort_manifest"]["excluded_train_records"])


def test_legacy_configuration_serialization_and_unknown_layer_dispatch(tmp_path):
    config = load_train_config(ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml")
    assert config.as_dict()["objective"] == {"decision_token_weight": 10.0, "patch_task_weight": 1.0}
    assert "semantic_arm" not in config.as_dict()["data"]
    with pytest.raises(ValueError, match="unknown checkpoint"):
        supervision_prompt_version({"layer": "unknown"})
    document = yaml.safe_load(config.path.read_text())
    document["data"].update(supervision_layer=SEMANTIC_LAYER, semantic_arm="candidate", semantic_protocol_sha256="a" * 64)
    document["objective"] = {"normalization": NORMALIZED_OBJECTIVE, "decision_group_share": 0.2}
    path = tmp_path / "draft.yaml"
    path.write_text(yaml.safe_dump(document))
    assert load_train_config(path).objective.normalization == NORMALIZED_OBJECTIVE
    document["training"]["seed"] = 2
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="seed 1234"):
        load_train_config(path)


def test_normalized_accumulation_is_example_mean_in_unequal_and_partial_windows():
    torch = pytest.importorskip("torch")
    from sentinel.train.trainer import normalized_microbatch_scale
    examples = [encode_target(OffsetTokenizer(), example(decision=d), "<|im_end|>", normalized=True)
                for d in ("finding", "no_finding", "abstain")]
    parameter = torch.tensor(0.3, requires_grad=True)
    losses = []
    for multiplier, enc in enumerate(examples, 1):
        logits = torch.zeros(1, len(enc.labels), 256)
        logits[:, :, 0] = parameter * multiplier
        losses.append(field_losses(logits, torch.tensor([enc.labels]), [enc], 0.2)[0])
    expected = torch.stack(losses).mean()
    expected_grad = torch.autograd.grad(expected, parameter, retain_graph=True)[0]
    micro = [examples[:2], examples[2:]]
    accumulated = torch.stack(losses[:2]).mean() * normalized_microbatch_scale(micro, 0, 16)
    accumulated += losses[2] * normalized_microbatch_scale(micro, 1, 16)
    actual_grad = torch.autograd.grad(accumulated, parameter)[0]
    assert torch.allclose(actual_grad, expected_grad)
    assert normalized_microbatch_scale(micro, 0, 16) == pytest.approx(2 / 3)
    assert normalized_microbatch_scale(micro, 1, 1) == 1


def test_tokenizer_boundary_merging_and_unmapped_tokens_are_rejected():
    class Merged(OffsetTokenizer):
        def __call__(self, text, **kwargs):
            value = super().__call__(text, **kwargs)
            if '<assistant>{"decision"' in text:
                value["input_ids"] = value["input_ids"][:-1]
            return value
    with pytest.raises(ValueError, match="merges the assistant boundary"):
        encode_target(Merged(), example(), "<|im_end|>", normalized=True)

    class Unmapped(OffsetTokenizer):
        def __call__(self, text, **kwargs):
            value = super().__call__(text, **kwargs)
            if kwargs.get("return_offsets_mapping"):
                value["offset_mapping"][2] = (0, 0)
            return value
    with pytest.raises(ValueError, match="unmapped"):
        encode_target(Unmapped(), example(), "<|im_end|>", normalized=True)


def test_checkpoint_writer_preserves_semantic_identity_and_token_masks(governed, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from sentinel.train import trainer
    from sentinel.eval.backends import describe_adapter
    _, base = governed
    sidecar, ledger = synthetic_reviewed_sidecar(base)
    candidate = apply_semantic_layer(base, sidecar, ledger, "candidate")
    config = load_train_config(ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml")
    config = replace(config, data=replace(config.data, supervision_layer=SEMANTIC_LAYER, semantic_arm="candidate", semantic_protocol_sha256="f" * 64),
                     objective=ObjectiveSettings(normalization=NORMALIZED_OBJECTIVE))
    encoded, _ = encode_all(OffsetTokenizer(), candidate.train, 20000, "<|im_end|>", normalized=True)
    candidate = replace(candidate, encoding_digests={"train": train_data.encoding_sha256(encoded), "validation": "a" * 64}, activation_sha256="b" * 64,
                        readiness_sha256="c" * 64)
    provenance = checkpoint_provenance(config, candidate)
    # Metadata plumbing fixture only: production validation is always the 146 original cases.
    provenance["semantic_evaluation"]["validation_count"] = 146
    provenance["decision_token_ids"] = trainer.semantic_decision_token_ids(OffsetTokenizer(), encoded)
    def fake_adapter(model, directory):
        directory.mkdir(parents=True)
        (directory / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": config.model_id, "revision": config.revision}))
        (directory / "adapter_model.safetensors").write_bytes(b"synthetic metadata fixture; not model weights")
        return []
    monkeypatch.setattr(trainer, "save_adapter", fake_adapter)
    empty_state = SimpleNamespace(state_dict=lambda: {})
    path = trainer.save_checkpoint(None, empty_state, empty_state, trainer.RunState(step=provenance["semantic_evaluation"]["primary_step"]), tmp_path, 1, provenance)
    trainer.verify_checkpoint_files(path)
    trainer.check_resume_provenance(path, provenance)
    identity = describe_adapter(path / "adapter", config.model_id, config.revision)["training_run"]
    assert identity["prompt_version"] == "quickeval-review-v2"
    assert identity["supervision_layer"]["layer"] == SEMANTIC_LAYER
    assert identity["objective"]["normalization"] == NORMALIZED_OBJECTIVE
    assert identity["encoding_digests"] == candidate.encoding_digests
    assert identity["activation_sha256"] == "b" * 64
    changed = {**provenance, "objective": {**provenance["objective"], "decision_group_share": .3}}
    with pytest.raises(RuntimeError, match="objective"):
        trainer.check_resume_provenance(path, changed)


def test_loader_dispatches_semantic_explicitly_and_receipt_changes_fail_closed(governed, tmp_path):
    from sentinel.garden.v7_review import ACTIVATION_ATTESTATION
    from sentinel.train.semantic import activation_bindings
    garden, base = governed
    sidecar, ledger = synthetic_reviewed_sidecar(base)
    side_path, ledger_path = tmp_path / "sidecar.json", tmp_path / "reviews.json"
    side_path.write_text(json.dumps(sidecar)); ledger_path.write_text(json.dumps(ledger))
    data = load_training_data(garden.config_path, approvals=garden.approvals, tasks=("detection", "patch"),
                              supervision_layer=SEMANTIC_LAYER, semantic_sidecar=side_path, semantic_reviews=ledger_path, semantic_arm="candidate")
    assert data.supervision_layer["layer"] == SEMANTIC_LAYER and data.region_budget is None
    config = load_train_config(ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml")
    config = replace(config, data=replace(config.data, supervision_layer=SEMANTIC_LAYER, semantic_arm="candidate", semantic_protocol_sha256="a" * 64),
                     objective=ObjectiveSettings(normalization=NORMALIZED_OBJECTIVE))
    data = replace(data, readiness_sha256="e" * 64, encoding_digests={"train": "f" * 64, "validation": "d" * 64})
    receipt = {"schema_version": "garden-v7-activation-v1", "bindings": activation_bindings(config, data),
               "actor": {"id": "synthetic-test-owner", "type": "human"}, "decision": "activate", "attestation": ACTIVATION_ATTESTATION,
               "timestamp": "2026-12-03T00:00:00Z"}
    path = tmp_path / "synthetic-activation.json"
    path.write_text(json.dumps(receipt))
    raw_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert require_activation(config, data, path, raw_sha) == supervision.canonical_sha256(receipt)
    with pytest.raises(GovernanceError, match="bytes differ"):
        require_activation(config, data, path, "0" * 64)
    with pytest.raises(ValueError, match="bind"):
        require_activation(replace(config, objective=ObjectiveSettings(normalization=NORMALIZED_OBJECTIVE, decision_group_share=.3)), data, path, raw_sha)


def test_semantic_activation_cannot_overwrite_historical_output(governed, tmp_path, monkeypatch):
    from sentinel.garden.v7_review import ACTIVATION_ATTESTATION
    from sentinel.train.semantic import activation_bindings
    _, base = governed
    sidecar, ledger = synthetic_reviewed_sidecar(base)
    data = apply_semantic_layer(base, sidecar, ledger, "candidate")
    data = replace(data, readiness_sha256="e" * 64, encoding_digests={"train": "f" * 64, "validation": "d" * 64})
    # This test isolates the output guard; full readiness refusal is tested below.
    monkeypatch.setattr("sentinel.train.semantic.verify_readiness", lambda *a, **k: data)
    config = load_train_config(ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml")
    destination = tmp_path / "existing-run"
    destination.mkdir()
    marker = destination / "run.json"
    marker.write_text('{"historical": true}')
    config = replace(config, data=replace(config.data, supervision_layer=SEMANTIC_LAYER, semantic_arm="candidate", semantic_protocol_sha256="a" * 64),
                     objective=ObjectiveSettings(normalization=NORMALIZED_OBJECTIVE), output_dir=destination)
    receipt = {"schema_version": "garden-v7-activation-v1", "bindings": activation_bindings(config, data),
               "actor": {"id": "synthetic-test-owner", "type": "human"}, "decision": "activate", "attestation": ACTIVATION_ATTESTATION,
               "timestamp": "2026-12-03T00:00:00Z"}
    path = tmp_path / "synthetic-activation.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="fresh empty"):
        train(config, data, semantic_approval=path, semantic_approval_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              model_loader=lambda _: pytest.fail("model load before output guard"))
    assert marker.read_text() == '{"historical": true}'


def test_semantic_full_decision_space_is_not_limited_to_selected_classes():
    from sentinel.train.trainer import semantic_decision_token_ids
    tokenizer = OffsetTokenizer()
    encoded = [encode_target(tokenizer, example(d), "<|im_end|>", normalized=True) for d in ("finding", "no_finding")]
    ids = semantic_decision_token_ids(tokenizer, encoded)
    assert set(ids) == {"finding", "no_finding", "abstain"}
    changed_ids = list(encoded[0].input_ids)
    changed_ids[encoded[0].decision_index] = ids["abstain"]
    with pytest.raises(ValueError, match="complete E2"):
        semantic_decision_token_ids(tokenizer, [replace(encoded[0], input_ids=changed_ids)])


def test_semantic_lock_refuses_second_writer_and_completed_resume(tmp_path):
    from sentinel.train.semantic import exclusive_semantic_run
    config = load_train_config(ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml")
    config = replace(config, output_dir=tmp_path / "run")
    with exclusive_semantic_run(config, resume=False):
        with pytest.raises(GovernanceError, match="another invocation"):
            with exclusive_semantic_run(config, resume=False):
                pytest.fail("concurrent writer acquired lock")
    config.output_dir.mkdir()
    (config.output_dir / "run.json").write_text('{"status":"completed"}')
    with pytest.raises(GovernanceError, match="completed"):
        with exclusive_semantic_run(config, resume=True):
            pytest.fail("completed experiment resumed")


@pytest.fixture
def semantic_readiness(governed, monkeypatch, tmp_path):
    from sentinel.garden import g1_regions
    from sentinel.train import semantic
    from sentinel.train.trainer import semantic_decision_token_ids
    _, base = governed
    sidecar, ledger = synthetic_reviewed_sidecar(base)
    views = tuple(apply_semantic_layer(base, sidecar, ledger, arm) for arm in ("control", "candidate"))
    # Synthetic fixture identities only; production checks retain the frozen E2 constants.
    monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", base.sha256)
    monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", base.verified_records.manifest_sha256)
    protocol_sha = hashlib.sha256((ROOT / "docs/GARDEN_V7_PROTOCOL.md").read_bytes()).hexdigest()
    reference = load_train_config(ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml")
    configs = {arm: replace(reference, sha256=("1" if arm == "control" else "2") * 64,
                           data=replace(reference.data, supervision_layer=SEMANTIC_LAYER, semantic_arm=arm, semantic_protocol_sha256=protocol_sha),
                           objective=ObjectiveSettings(normalization=NORMALIZED_OBJECTIVE), output_dir=tmp_path / arm)
               for arm in ("control", "candidate")}
    monkeypatch.setattr(semantic, "_semantic_configs", lambda: configs)
    code = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr("sentinel.train.trainer.git_state", lambda root: code)
    tokenizer = OffsetTokenizer()
    identity = {"revision": reference.revision, "context_tokens": 4096, "stop_ids": [2],
                "e2_decision_token_ids": semantic_decision_token_ids(tokenizer, [])}
    monkeypatch.setattr("sentinel.eval.g1_compatibility.load_tokenizer", lambda *a, **k: (tokenizer, identity))
    report = {"version": "garden-v7-cpu-preflight-v1", "technical_blockers": [], "code": dict(code),
              "checks": {name: {"status": "verified"} for name in semantic.READINESS_CHECKS},
              "evidence": {"prospective_protocol_sha256": protocol_sha}}
    receipt = semantic.build_readiness(views, tokenizer, identity, report)
    path = tmp_path / "synthetic-readiness.json"
    path.write_text(json.dumps(receipt))
    return configs, views, receipt, path, code, identity


def test_readiness_binds_clean_code_protocol_both_configs_and_exact_masks(semantic_readiness):
    from sentinel.train.semantic import verify_readiness
    configs, views, receipt, path, code, identity = semantic_readiness
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    bound = verify_readiness(configs["candidate"], views[1], path, digest)
    assert bound.readiness_sha256 == supervision.canonical_sha256(receipt)
    assert bound.encoding_digests == receipt["arms"]["candidate"]["encoding_digests"]
    code["dirty"] = True
    with pytest.raises(GovernanceError, match="clean code"):
        verify_readiness(configs["candidate"], views[1], path, digest)
    code["dirty"] = False
    code["commit"] = "b" * 40
    with pytest.raises(GovernanceError, match="clean code"):
        verify_readiness(configs["candidate"], views[1], path, digest)
    code["commit"] = "a" * 40
    previous = configs["control"]
    configs["control"] = replace(previous, sha256="3" * 64)
    with pytest.raises(GovernanceError, match="matched configuration changed"):
        verify_readiness(configs["candidate"], views[1], path, digest)
    configs["control"] = previous
    identity["stop_ids"] = [99]
    with pytest.raises(GovernanceError, match="tokenizer contract"):
        verify_readiness(configs["candidate"], views[1], path, digest)


@pytest.mark.parametrize("mutation", ["mask", "source", "report", "protocol", "base"])
def test_readiness_rejects_mutated_receipts_and_unfrozen_base(semantic_readiness, mutation):
    from sentinel.train.semantic import verify_readiness
    configs, views, receipt, path, _, _ = semantic_readiness
    if mutation == "mask":
        receipt["arms"]["candidate"]["encoding_digests"]["train"] = "f" * 64
    elif mutation == "source":
        receipt["arms"]["candidate"]["sidecar_sha256"] = "f" * 64
    elif mutation == "report":
        receipt["cpu_report"]["checks"]["isolated_parser_readiness"]["status"] = "rejected"
        receipt["cpu_report_sha256"] = supervision.canonical_sha256(receipt["cpu_report"])
    elif mutation == "protocol":
        receipt["protocol_sha256"] = "f" * 64
    else:
        layer = {**views[1].supervision_layer, "base_data_sha256": "f" * 64}
        views = (views[0], replace(views[1], supervision_layer=layer))
    path.write_text(json.dumps(receipt))
    with pytest.raises(GovernanceError):
        verify_readiness(configs["candidate"], views[1], path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_incomplete_preflight_cannot_issue_readiness(semantic_readiness):
    from sentinel.train.semantic import build_readiness
    configs, views, receipt, _, _, identity = semantic_readiness
    report = copy.deepcopy(receipt["cpu_report"])
    report["technical_blockers"] = ["semantic_sidecar"]
    with pytest.raises(GovernanceError, match="complete successful CPU"):
        build_readiness(views, OffsetTokenizer(), identity, report)
    with pytest.raises(GovernanceError, match="disabled"):
        train(configs["candidate"], views[1], model_loader=lambda _: pytest.fail("loaded model before readiness"))


@pytest.mark.parametrize("task", ["detection", "patch"])
def test_normalized_targets_reject_embedded_native_stop_tokens(task):
    value = example(evidence="The text contains <|im_end|> inside a JSON string.")
    if task == "patch":
        value["task"] = "patch"
        value["messages"][-1]["content"] = '+print("<|im_end|>")\n'
    with pytest.raises(ValueError, match="premature"):
        encode_target(OffsetTokenizer(), value, "<|im_end|>", normalized=True)


def test_normalized_digest_binds_actual_supervised_labels():
    enc = encode_target(OffsetTokenizer(), example(), "<|im_end|>", normalized=True)
    changed = list(enc.labels)
    changed[enc.decision_index] += 1
    assert train_data.encoding_sha256([enc]) != train_data.encoding_sha256([replace(enc, labels=changed)])


def test_legacy_g1_version_alias_is_read_only_and_semantic_alias_is_refused():
    from sentinel.eval.g1_contract import SUPERVISION_LAYER, PROMPT_VERSION as REGION_PROMPT
    from sentinel.train.config import supervision_layer_version
    legacy = {"version": SUPERVISION_LAYER, "test": "synthetic"}
    before = copy.deepcopy(legacy)
    assert supervision_layer_version(legacy) == SUPERVISION_LAYER
    assert supervision_prompt_version(legacy) == REGION_PROMPT
    assert legacy == before
    assert supervision_layer_version({"layer": SUPERVISION_LAYER, "version": SUPERVISION_LAYER}) == SUPERVISION_LAYER
    for invalid in ({"version": SEMANTIC_LAYER}, {"version": "unrecognized"},
                    {"layer": SEMANTIC_LAYER, "version": SUPERVISION_LAYER},
                    {"layer": SUPERVISION_LAYER, "version": SEMANTIC_LAYER}):
        with pytest.raises(ValueError, match="conflicting|unknown"):
            supervision_prompt_version(invalid)


@pytest.mark.parametrize("boundary", ["garden_config", "sidecar", "reviews", "workdir", "committed_dir"])
@pytest.mark.parametrize("attack", ["parent_symlink", "protected"])
def test_semantic_loader_rejects_paths_before_any_governance_read(tmp_path, monkeypatch, boundary, attack):
    real = tmp_path / "real"
    real.mkdir()
    if attack == "parent_symlink":
        parent = tmp_path / "alias"
        parent.symlink_to(real, target_is_directory=True)
    else:
        parent = tmp_path / "holdout_reserved"
    bad = parent / "input.json"
    config_path, sidecar, reviews = (tmp_path / name for name in ("garden.yaml", "sidecar.json", "reviews.json"))
    workdir, committed = tmp_path / "work", tmp_path / "committed"
    if boundary == "garden_config": config_path = bad
    elif boundary == "sidecar": sidecar = bad
    elif boundary == "reviews": reviews = bad
    elif boundary == "workdir": workdir = bad
    else: committed = bad
    def config_read(path):
        if boundary in {"garden_config", "sidecar", "reviews"}:
            pytest.fail("opened garden config before rejecting semantic input boundary")
        return SimpleNamespace(workdir=workdir, committed_dir=committed)
    monkeypatch.setattr(train_data, "load_config", config_read)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("opened governance input before boundary check"))
    with pytest.raises(ValueError, match="symlink_path_refused|protected_path_refused"):
        load_training_data(config_path, tasks=("detection", "patch"), supervision_layer=SEMANTIC_LAYER,
                           semantic_sidecar=sidecar, semantic_reviews=reviews, semantic_arm="candidate")


@pytest.mark.parametrize("entry", ["activation", "readiness", "run_output"])
@pytest.mark.parametrize("attack", ["parent_symlink", "protected"])
def test_semantic_receipts_and_output_reject_parent_boundaries_before_io(tmp_path, monkeypatch, entry, attack):
    from sentinel.train.semantic import exclusive_semantic_run, verify_readiness
    real = tmp_path / "real"
    real.mkdir()
    parent = tmp_path / ("alias" if attack == "parent_symlink" else "final_test")
    if attack == "parent_symlink": parent.symlink_to(real, target_is_directory=True)
    bad = parent / "input.json"
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("opened receipt before boundary check"))
    monkeypatch.setattr(Path, "mkdir", lambda *a, **k: pytest.fail("wrote output before boundary check"))
    with pytest.raises(ValueError, match="symlink_path_refused|protected_path_refused"):
        if entry == "activation": require_activation(None, None, bad, "0" * 64)
        elif entry == "readiness": verify_readiness(None, None, bad, "0" * 64)
        else:
            with exclusive_semantic_run(SimpleNamespace(output_dir=bad), resume=False):
                pytest.fail("entered run before boundary check")


def test_readiness_rejects_answer_over_generation_cap_even_when_training_sequence_fits(semantic_readiness):
    from sentinel.train.semantic import readiness_view_binding, token_budget
    _, views, _, _, _, _ = semantic_readiness
    view = copy.deepcopy(views[1])
    example_row = next(row for row in view.train if row["task"] == "detection")
    payload = json.loads(example_row["messages"][-1]["content"])
    payload["evidence"] = "x" * 1000  # Valid parser length; JSON fields add tokens.
    example_row["messages"][-1]["content"] = json.dumps(payload)
    encoded = encode_target(OffsetTokenizer(), example_row, "<|im_end|>", normalized=True)
    assert token_budget(encoded)["reply_tokens"] > 1024
    assert token_budget(encoded)["total_tokens"] < 4096
    with pytest.raises(GovernanceError, match="1024-token generation budget"):
        readiness_view_binding(view, OffsetTokenizer())


def test_only_normalized_targets_reject_non_stop_special_token_ids():
    tokenizer = OffsetTokenizer()
    tokenizer.all_special_ids = [2, ord("!") + 3]  # Synthetic reserved control ID.
    ordinary = example(evidence="Visible behavior.")
    controlled = example(evidence="Visible ! behavior.")
    encode_target(tokenizer, ordinary, "<|im_end|>", normalized=True)
    encode_target(tokenizer, controlled, "<|im_end|>", normalized=False)  # Legacy contract unchanged.
    with pytest.raises(ValueError, match="normalized_target_contains_control_special_token"):
        encode_target(tokenizer, controlled, "<|im_end|>", normalized=True)
