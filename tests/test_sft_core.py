"""SFT pipeline without torch: configuration validation, dataset verification and integrity checks,
exclusions, approval gates and the budget ledger (runs in the main CI job)."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from sentinel.sft import gates
from sentinel.sft.budget import Budget, BudgetError, extend, recover, summary as budget_summary
from sentinel.sft.config import SFTConfigError, load_config
from sentinel.sft.dataset import DataIntegrityError, load_dataset
from tests import sft_fixtures as f


def _setup(tmp_path, train=None, validation=None, **data):
    f.write_dataset(tmp_path / "data", train, validation)
    doc = f.config_document(tmp_path / "data", tmp_path / "run")
    doc["data"].update(data)
    return load_config(f.write_config(tmp_path / "c.yaml", doc)), doc


def test_valid_configuration_loads_and_is_bound_to_its_bytes(tmp_path):
    config, doc = _setup(tmp_path)
    assert config.labels == ("yes", "no", "unsure") and config.model.foundation_file is None
    assert config.sha256 == hashlib.sha256((tmp_path / "c.yaml").read_bytes()).hexdigest()


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(extra=1), "unknown"),
    (lambda d: d["training"].pop("seed"), "missing"),
    (lambda d: d["training"].update(learning_rate=0.0), "outside"),
    (lambda d: d["training"].update(num_epochs=True), "integer"),
    (lambda d: d["data"].update(exclusions="x.json"), "exclusions_sha256"),
    (lambda d: d["evaluation"].update(abstain="yes"), "distinct"),
    (lambda d: d["model"].update(foundation="configs/model/foundation.yaml"), "either"),
    (lambda d: d["model"]["quantization"].update(mode="int3"), "quantization"),
    (lambda d: d.update(schema_version="sft-0"), "schema_version"),
])
def test_invalid_configurations_are_refused(tmp_path, mutate, message):
    doc = f.config_document(tmp_path / "data", tmp_path / "run")
    mutate(doc)
    with pytest.raises(SFTConfigError, match=message):
        load_config(f.write_config(tmp_path / "c.yaml", doc))


def test_the_pinned_foundation_file_supplies_model_and_revision(tmp_path):
    doc = f.config_document(tmp_path / "data", tmp_path / "run")
    del doc["model"]["model_id"], doc["model"]["revision"]
    doc["model"]["foundation"] = "configs/model/foundation.yaml"
    config = load_config(f.write_config(tmp_path / "c.yaml", doc))
    assert config.model.model_id == "ornith-ai/Ornith-1.5-9B"
    assert config.model.revision == "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"


def test_dataset_is_verified_and_bound(tmp_path):
    config, _ = _setup(tmp_path)
    data = load_dataset(config)
    assert len(data.train) == 36 and len(data.validation) == 12
    assert data.report["labels"]["train"] == {"no": 12, "unsure": 12, "yes": 12}
    assert data.report["groups"]["train"] == 18 and data.report["train_exact_repeats"] == 0
    again = load_dataset(config)
    assert again.binding_sha256 == data.binding_sha256


@pytest.mark.parametrize("damage, message", [
    (lambda p: p.write_bytes(p.read_bytes().replace(b"apple", b"aqple", 1)), "manifest"),
    (lambda p: p.write_bytes(p.read_bytes() + b'{"record_id": "x"}\n'), "manifest"),
])
def test_changed_data_is_refused(tmp_path, damage, message):
    config, _ = _setup(tmp_path)
    damage(tmp_path / "data" / "train.jsonl")
    with pytest.raises(DataIntegrityError, match=message):
        load_dataset(config)


def test_contradictory_labels_fail_closed_until_a_reviewed_exclusion(tmp_path):
    train = f.examples(36, 0, 1)
    twin = json.loads(json.dumps(train[0]))
    twin.update(record_id="r9999", decision="no")
    twin["messages"][-1]["content"] = json.dumps({"decision": "no"})
    config, doc = _setup(tmp_path, train=train + [twin])
    with pytest.raises(DataIntegrityError, match="different labels"):
        load_dataset(config)
    train_sha = json.loads((tmp_path / "data" / "manifest.json").read_text())["files"]["train.jsonl"]["sha256"]
    exclusion = tmp_path / "exclusion.json"
    exclusion.write_text(json.dumps({"train_sha256": train_sha, "lines": [1, 37]}))  # symmetric, as quarantine v1
    doc["data"].update(exclusions=str(exclusion), exclusions_sha256=hashlib.sha256(exclusion.read_bytes()).hexdigest())
    config = load_config(f.write_config(tmp_path / "c.yaml", doc))
    data = load_dataset(config)
    assert data.excluded_lines == (1, 37) and len(data.train) == 35
    assert data.report["removed"]["train"] == {"excluded": 2}
    doc["data"]["exclusions_sha256"] = "0" * 64
    with pytest.raises(DataIntegrityError, match="pinned digest"):
        load_dataset(load_config(f.write_config(tmp_path / "c.yaml", doc)))


def test_leakage_between_splits_is_refused(tmp_path):
    train, validation = f.examples(36, 0, 1), f.examples(12, 1000, 2)
    validation[0] = dict(validation[0], family_id=train[0]["family_id"])
    config, _ = _setup(tmp_path, train=train, validation=validation)
    with pytest.raises(DataIntegrityError, match="groups occur in both splits"):
        load_dataset(config)
    copy = dict(train[3], record_id="r5000", family_id="g9000")
    config, _ = _setup(tmp_path, train=train, validation=f.examples(12, 1000, 2) + [copy])
    with pytest.raises(DataIntegrityError, match="both train and validation"):
        load_dataset(config)


def test_a_reply_that_does_not_state_the_label_is_refused(tmp_path):
    train = f.examples(36, 0, 1)
    train[0] = dict(train[0], decision="no" if train[0]["decision"] != "no" else "yes")
    config, _ = _setup(tmp_path, train=train)
    with pytest.raises(DataIntegrityError, match="does not state"):
        load_dataset(config)


def test_task_filter_and_reply_field(tmp_path):
    train = f.examples(36, 0, 1) + [dict(f.examples(1, 500, 3)[0], task="semantic")]
    config, _ = _setup(tmp_path, train=train)
    assert load_dataset(config).report["removed"]["train"] == {"other_task": 1}
    rows, held_out = f.examples(36, 0, 1), f.examples(12, 1000, 2)
    for r in rows + held_out:
        r["short"] = json.dumps({"decision": r["decision"]})
    config, _ = _setup(tmp_path, train=rows, validation=held_out, reply="short")
    assert load_dataset(config).train[0].messages[-1]["content"] == rows[0]["short"]
    del held_out[0]["short"]
    config, _ = _setup(tmp_path, train=rows, validation=held_out, reply="short")
    with pytest.raises(DataIntegrityError, match="not text"):
        load_dataset(config)


def test_real_foundation_and_governed_data_need_owner_approvals(tmp_path, monkeypatch):
    config, _ = _setup(tmp_path)
    data = load_dataset(config)
    with pytest.raises(gates.ApprovalRequired, match=gates.TRAIN_APPROVAL):
        gates.authorize_training(config, data, real_foundation=True, environ={})
    assert gates.authorize_training(config, data, real_foundation=True, environ={gates.TRAIN_APPROVAL: "1"})
    assert gates.authorize_training(config, data, real_foundation=False, environ={})  # synthetic data, tiny model
    # Beta-2: every approval is needed, whatever model is used
    from sentinel.garden.v81 import membership, quarantine
    beta = replace(data, manifest_sha256=membership.BETA2)
    with pytest.raises(gates.ApprovalRequired, match="GARDEN_V81_TRAIN_APPROVED"):
        gates.authorize_training(config, beta, real_foundation=False, environ={})
    env = {"GARDEN_V81_TRAIN_APPROVED": "1"}
    with pytest.raises(gates.ApprovalRequired, match="nothing else"):  # `classify` is no Beta-2 task selection
        gates.authorize_training(config, beta, real_foundation=False, environ=env)
    detection = replace(config, data=replace(config.data, task="detection"))
    with pytest.raises(gates.ApprovalRequired, match="exclusion"):
        gates.authorize_training(detection, beta, real_foundation=False, environ=env)
    beta = replace(beta, exclusions_sha256=quarantine.PIN)
    monkeypatch.setattr(quarantine, "audit", lambda: {"remaining_detection_sha256": "0" * 64})
    with pytest.raises(gates.ApprovalRequired, match="audited quarantine"):
        gates.authorize_training(detection, beta, real_foundation=False, environ=env)
    monkeypatch.setattr(quarantine, "audit", lambda: {"remaining_detection_sha256": beta.train_identity_sha256})
    with pytest.raises(gates.ApprovalRequired, match=gates.BINDING_APPROVAL):
        gates.authorize_training(detection, beta, real_foundation=False, environ=env)
    checked = gates.authorize_training(detection, beta, real_foundation=False,
                                       environ={**env, gates.BINDING_APPROVAL: beta.binding_sha256})
    assert checked["governed_dataset"] == "Garden v8.1 Beta-2"


def test_multi_task_beta2_needs_the_extended_exclusion_and_both_audited_identities(tmp_path, monkeypatch):
    from sentinel.garden.v81 import membership, quarantine, quarantine_multitask
    config, _ = _setup(tmp_path)
    multi = replace(config, data=replace(config.data, task=("detection", "semantic")))
    data = replace(load_dataset(config), manifest_sha256=membership.BETA2, exclusions_sha256=quarantine.PIN,
                   task_identities={"detection": "d" * 64, "semantic": "s" * 64})
    env = {"GARDEN_V81_TRAIN_APPROVED": "1"}
    with pytest.raises(gates.ApprovalRequired, match="exclusion file"):  # v1 alone would keep the semantic conflicts
        gates.authorize_training(multi, data, real_foundation=False, environ=env)
    data = replace(data, exclusions_sha256=quarantine_multitask.PIN)
    monkeypatch.setattr(quarantine_multitask, "audit", lambda: {"remaining_detection_sha256": "d" * 64,
                                                                "remaining_semantic_sha256": "x" * 64})
    with pytest.raises(gates.ApprovalRequired, match="audited quarantine"):
        gates.authorize_training(multi, data, real_foundation=False, environ=env)
    monkeypatch.setattr(quarantine_multitask, "audit", lambda: {"remaining_detection_sha256": "d" * 64,
                                                                "remaining_semantic_sha256": "s" * 64})
    checked = gates.authorize_training(multi, data, real_foundation=False,
                                       environ={**env, gates.BINDING_APPROVAL: data.binding_sha256})
    assert checked["quarantine"]["remaining_semantic_sha256"] == "s" * 64


def test_the_proposed_extension_is_bound_to_quarantine_v1():
    """CI check of the committed proposal: v1's groups unchanged and first, the six sibling lines added, not approved."""
    from sentinel.garden.v81 import quarantine, quarantine_multitask
    from sentinel.train.config import PROJECT_ROOT
    raw = (PROJECT_ROOT / "data/garden/v81/quarantine_v1_multitask.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == quarantine_multitask.PIN
    doc, v1 = json.loads(raw), json.loads((PROJECT_ROOT / "data/garden/v81/quarantine_v1.json").read_text())
    assert doc["base_policy_sha256"] == quarantine.PIN and doc["training_approved"] is False
    assert doc["expected_groups"][:3] == v1["expected_groups"] and doc["train_sha256"] == v1["train_sha256"]
    assert doc["expected_groups"][3:] == [[n + 1 for n in g] for g in v1["expected_groups"]]  # each sibling follows


def test_protected_cohorts_are_never_training_data(tmp_path):
    config, _ = _setup(tmp_path)
    data = load_dataset(config)
    protected = replace(config, data=replace(config.data, manifest="data/garden/v81/cohorts/calibration_manifest.json"))
    with pytest.raises(gates.ApprovalRequired, match="never training data"):
        gates.authorize_training(protected, data, real_foundation=False, environ={})


def test_budget_ledger_spans_attempts_and_refuses_when_spent(tmp_path):
    now = [0.0]
    clock = lambda: now[0]  # noqa: E731
    with Budget(tmp_path, max_hours=60 / 3600, hourly_usd=3.6, clock=clock) as budget:
        now[0] = 30.0
        assert budget.remaining() == 30.0
        budget.close("stopped_budget")
    ledger = json.loads((tmp_path / "budget.json").read_text())
    assert ledger["spent_seconds"] == 30.0 and ledger["attempts"][0]["status"] == "stopped_budget"
    assert ledger["spent_usd"] == 0.03 and ledger["active"] is None
    with Budget(tmp_path, max_hours=60 / 3600, hourly_usd=3.6, clock=clock) as budget:
        now[0] = 90.0
        assert budget.remaining() == -30.0  # 30 s were left at the start; this attempt used 60 s
    assert json.loads((tmp_path / "budget.json").read_text())["spent_seconds"] == 90.0
    with pytest.raises(BudgetError, match="spent"):
        with Budget(tmp_path, max_hours=60 / 3600, hourly_usd=3.6):
            pass
    with pytest.raises(BudgetError, match="limit differs"):
        with Budget(tmp_path, max_hours=2.0, hourly_usd=3.6):
            pass


def test_an_unclosed_attempt_blocks_the_next(tmp_path):
    with Budget(tmp_path, max_hours=1.0, hourly_usd=1.0):
        pass
    ledger = json.loads((tmp_path / "budget.json").read_text())
    ledger["active"] = {"started_at": "crashed"}
    (tmp_path / "budget.json").write_text(json.dumps(ledger))
    with pytest.raises(BudgetError, match="did not close"):
        with Budget(tmp_path, max_hours=1.0, hourly_usd=1.0):
            pass
    with pytest.raises(BudgetError, match="note"):
        recover(tmp_path, 120.0, " ")
    recovered = recover(tmp_path, 120.0, "killed by the host; 120 s from its own log")
    assert recovered["active"] is None and recovered["attempts"][-1]["status"] == "recovered"
    with Budget(tmp_path, max_hours=1.0, hourly_usd=1.0) as budget:
        assert budget.remaining() <= 3600.0 - 120.0


def test_only_one_attempt_holds_the_budget(tmp_path):
    with Budget(tmp_path, max_hours=1.0, hourly_usd=1.0):
        with pytest.raises(BudgetError, match="lock"):
            with Budget(tmp_path, max_hours=1.0, hourly_usd=1.0):
                pass


def test_the_committed_candidate_readiness_belongs_to_its_configuration_and_the_quarantine():
    """CI check without the private export: the Ornith Beta-2 candidate's committed CPU readiness is bound to the
    exact configuration file, the frozen Beta-2 manifest and the owner-approved quarantine v1."""
    from sentinel.garden.v81 import membership, quarantine
    from sentinel.train.config import PROJECT_ROOT

    config = load_config(PROJECT_ROOT / "configs/sft/ornith15_9b_beta2_detection_s1234.yaml")
    record = json.loads((PROJECT_ROOT / "data/sft" / f"{config.run_name}.json").read_text())
    assert record["config_sha256"] == config.sha256
    assert record["data"]["manifest_sha256"] == membership.BETA2
    assert record["data"]["exclusions_sha256"] == quarantine.PIN == config.data.exclusions_sha256
    policy = json.loads((PROJECT_ROOT / "data/garden/v81/quarantine_v1.json").read_text())
    assert record["data"]["excluded_lines"] == sorted(n for group in policy["expected_groups"] for n in group)
    assert record["data"]["examples"] == {"train": 4098, "validation": 308}
    assert record["data"]["labels"]["train"] == {"abstain": 896, "finding": 1600, "no_finding": 1602}
    assert record["dropped_overlength"] == {"train": 0, "validation": 0}
    assert record["schedule"]["total_steps"] == 514 and config.model.model_id == "ornith-ai/Ornith-1.5-9B"
    assert len(set(record["label_token_ids"].values())) == 3


def test_exclusions_must_be_bound_to_the_train_file(tmp_path):
    exclusion = tmp_path / "exclusion.json"
    exclusion.write_text(json.dumps({"lines": [1]}))
    config, _ = _setup(tmp_path, exclusions=str(exclusion),
                       exclusions_sha256=hashlib.sha256(exclusion.read_bytes()).hexdigest())
    with pytest.raises(DataIntegrityError, match="train_sha256"):
        load_dataset(config)


@pytest.mark.parametrize("spelling", ["./data/garden/v81/cohorts/calibration_manifest.json",
                                      "data/garden/v81/cohorts_v2/../cohorts_v2/pool.json", "absolute"])
def test_protected_paths_are_refused_however_spelled(tmp_path, spelling):
    from sentinel.train.config import PROJECT_ROOT
    config, _ = _setup(tmp_path)
    if spelling == "absolute":
        spelling = str(PROJECT_ROOT / "data/garden/v81/cohorts/calibration_manifest.json")
    with pytest.raises(gates.ApprovalRequired, match="never training data"):
        gates.refuse_protected(replace(config, data=replace(config.data, manifest=spelling)))
    with pytest.raises(gates.ApprovalRequired, match="never training data"):
        gates.refuse_protected(replace(config, data=replace(config.data, directory="runs/garden_v81/cohorts/calibration")))


def test_garden_records_train_only_through_the_frozen_beta2_manifest(tmp_path):
    """A copy or subset of Garden export lines under another manifest cannot skip the Beta-2 approvals."""
    config, _ = _setup(tmp_path)
    data = load_dataset(config)
    known = next(iter(gates.garden_record_hashes()))
    copied = replace(data, train=[replace(data.train[0], record_sha256=known)] + data.train[1:])
    with pytest.raises(gates.ApprovalRequired, match="governed manifest"):
        gates.authorize_training(config, copied, real_foundation=False, environ={gates.TRAIN_APPROVAL: "1"})


def test_the_owner_extends_a_spent_budget_explicitly(tmp_path):
    now = [0.0]
    with Budget(tmp_path, max_hours=10 / 3600, hourly_usd=1.0, clock=lambda: now[0]):
        now[0] = 20.0
    with pytest.raises(BudgetError, match="spent"):
        with Budget(tmp_path, max_hours=10 / 3600, hourly_usd=1.0):
            pass
    with pytest.raises(BudgetError, match="note"):
        extend(tmp_path, "", add_hours=0.5)
    ledger = extend(tmp_path, "owner: finish the schedule", add_hours=0.5)
    assert ledger["limit_seconds"] == 1810.0 and ledger["configured_limit_seconds"] == 10.0
    assert {k: ledger["extensions"][0][k] for k in ("previous_limit_seconds", "added_seconds", "new_limit_seconds")} == {
        "previous_limit_seconds": 10.0, "added_seconds": 1800.0, "new_limit_seconds": 1810.0}
    with Budget(tmp_path, max_hours=10 / 3600, hourly_usd=1.0) as budget:  # the configuration stays unchanged
        assert 1780.0 < budget.remaining() <= 1790.0


def test_a_budget_extension_names_either_the_added_hours_or_the_new_total(tmp_path):
    with Budget(tmp_path, max_hours=2.0, hourly_usd=1.0):
        pass
    with pytest.raises(BudgetError, match="exactly one"):
        extend(tmp_path, "owner", add_hours=1.0, new_total_hours=3.0)
    with pytest.raises(BudgetError, match="exactly one"):
        extend(tmp_path, "owner")
    with pytest.raises(BudgetError, match="only ever extended"):
        extend(tmp_path, "owner", new_total_hours=1.5)  # below the current 2 h
    with pytest.raises(BudgetError, match="at most 72"):
        extend(tmp_path, "owner", add_hours=80.0)
    with pytest.raises(BudgetError, match="positive"):
        extend(tmp_path, "owner", add_hours=float("nan"))
    with pytest.raises(BudgetError, match="at least one second"):
        extend(tmp_path, "owner", add_hours=1e-8)
    ledger = extend(tmp_path, "owner: one more hour in total", new_total_hours=3.0)
    assert ledger["limit_seconds"] == 10800.0 and ledger["extensions"][-1]["added_seconds"] == 3600.0
    ledger = extend(tmp_path, "owner: half an hour more", add_hours=0.5)
    assert ledger["limit_seconds"] == 12600.0 and ledger["extensions"][-1]["previous_limit_seconds"] == 10800.0
    assert "limit 3.50 h (configured 2.00 h + 2 extension(s))" in budget_summary(ledger)
    assert "last extension 3.00 h + 0.50 h = 3.50 h" in budget_summary(ledger)
    with pytest.raises(BudgetError, match="has not started"):
        extend(tmp_path / "never-started", "owner", add_hours=1.0)


def test_the_cli_refuses_the_ambiguous_hours_option(tmp_path, capsys):
    from sentinel.sft.__main__ import main

    _setup(tmp_path)
    config_path = tmp_path / "c.yaml"
    with Budget(load_config(config_path).output_dir / "budget", max_hours=1.0, hourly_usd=1.0):
        pass
    assert main(["budget-extend", str(config_path), "--hours", "2", "--note", "owner"]) == 2
    assert "ambiguous" in capsys.readouterr().err
    assert main(["budget-extend", str(config_path), "--add-hours", "2", "--note", "owner: finish"]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["limit_seconds"] == 10800.0
    assert "limit 3.00 h (configured 1.00 h + 1 extension(s))" in out.err
    assert main(["budget-recover", str(config_path), "--charge-seconds", "60", "--note", "x"]) == 2
    assert "no unclosed attempt" in capsys.readouterr().err


def test_the_sft_stage_evaluates_the_candidate_on_e2s_foundation_pin():
    """CI check of the Q stage registration: the candidate's configuration exists and pins the same Ornith
    revision as E2, so `sentinel.eval.q` compares like with like."""
    from sentinel.eval import q
    from sentinel.train.config import E2_CONFIG, PROJECT_ROOT, load_train_config

    assert q.STAGES["sft-ornith"] == ("ornith_e2_step200", "ornith_sft_beta2")
    foundation, (kind, path) = q.ARMS["ornith_sft_beta2"]
    candidate, e2 = load_config(PROJECT_ROOT / path), load_train_config(E2_CONFIG)
    assert foundation == "ornith" and kind == "sft" and q.FOUNDATIONS["ornith"] == E2_CONFIG
    assert (candidate.model.model_id, candidate.model.revision) == (e2.model_id, e2.revision)
    assert q.APPROVALS["sft-ornith"] == gates.EVAL_APPROVAL


def test_the_multitask_candidate_differs_from_the_detection_candidate_only_by_the_semantic_task():
    """CI check: the committed multi-task configuration, its readiness record and its Q stage are bound together,
    and the configuration differs from the completed detection-only candidate only where documented."""
    from sentinel.eval import q
    from sentinel.garden.v81 import membership, quarantine_multitask
    from sentinel.train.config import PROJECT_ROOT

    single = load_config(PROJECT_ROOT / "configs/sft/ornith15_9b_beta2_detection_s1234.yaml")
    multi = load_config(PROJECT_ROOT / "configs/sft/ornith15_9b_beta2_multitask_s1234.yaml")
    assert multi.model == single.model and multi.evaluation == single.evaluation
    assert multi.tasks == ("detection", "semantic")
    assert multi.reply_source("detection") == single.data.reply == "control_target"
    assert multi.reply_source("semantic") == "messages"
    assert multi.data.exclusions_sha256 == quarantine_multitask.PIN
    changed = {k for k in vars(single.training) if getattr(single.training, k) != getattr(multi.training, k)}
    assert changed == {"eval_every_steps"}  # observation only; the recipe is identical
    record = json.loads((PROJECT_ROOT / "data/sft" / f"{multi.run_name}.json").read_text())
    assert record["config_sha256"] == multi.sha256 and record["data"]["manifest_sha256"] == membership.BETA2
    assert record["data"]["examples"] == {"train": 8196, "validation": 616}
    assert record["data"]["excluded_lines"] == [821, 822, 1109, 1110, 1111, 1112, 7189, 7190, 8041, 8042, 8043, 8044]
    assert record["composition"]["semantic"]["train"] == record["composition"]["detection"]["train"] == 4098
    assert record["dropped_overlength"] == {"train": 0, "validation": 0} and record["schedule"]["total_steps"] == 1026
    foundation, (kind, path) = q.ARMS["ornith_sft_beta2_multitask"]
    assert (kind, path) == ("sft", "configs/sft/ornith15_9b_beta2_multitask_s1234.yaml")
    assert q.STAGES["sft-ornith-multitask"] == ("ornith_e2_step200", "ornith_sft_beta2", "ornith_sft_beta2_multitask")


def test_detection_only_bindings_are_unchanged_by_multi_task_support(tmp_path):
    """Regression anchor: the binding of a single-task configuration (as the completed detection candidate, whose
    checkpoints and Q stage verify against it) must not change when the data module gains new contracts."""
    f.write_dataset(tmp_path / "data")
    path = f.write_config(tmp_path / "c.yaml", f.config_document(Path("data"), Path("out")))
    data = load_dataset(load_config(path, root=tmp_path), tmp_path)
    assert data.binding_sha256 == "8c52ce2512d7e471447e56491c7890e0fcccc4c809eedd8cf9d4e5358fbe27c5"
    assert data.train_identity_sha256 == "dc6652f2c1257cc6d3c49416a93306225ab0b291e54764e4de26d1d0590d3c32"


def test_the_validation_sweep_refuses_every_other_split_before_reading_anything():
    from types import SimpleNamespace

    from sentinel.sft.evaluate import sweep_validation

    config = SimpleNamespace(output_dir=None)  # never read: the split is refused first
    for split in ("development", "train", "test", "final_test", "Validation"):
        with pytest.raises(ValueError, match="validation split only"):
            sweep_validation(config, split=split)
