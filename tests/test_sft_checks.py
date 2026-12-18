"""Operator checks: `preflight` reports every precondition of `train` with what to do, tells missing owner
decisions apart from defects and never sets an approval; `verify` checks a finished run's artifacts. Synthetic
fixtures (CharTokenizer, tiny CPU model); the real candidates are covered without their private export."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from sentinel.sft import checks, gates
from sentinel.sft.budget import Budget
from sentinel.sft.config import load_config
from sentinel.sft.dataset import load_dataset
from sentinel.sft.train import PROJECT_ROOT
from tests import sft_fixtures as f
from tests.train_fixtures import CharTokenizer


def _char(_config):
    return CharTokenizer(), {"tokenizer.json": "0" * 64}


def _config(tmp_path, name="run", **training):
    data = tmp_path / "data"
    if not data.exists():
        f.write_dataset(data)
    return load_config(f.write_config(tmp_path / f"{name}.yaml", f.config_document(data, tmp_path / name, **training)))


def _by_name(result):
    return {c["check"]: c for c in result["checks"]}


def test_a_fresh_synthetic_run_is_ready_on_cpu_and_says_what_it_did_not_check(tmp_path):
    result = checks.preflight(_config(tmp_path), cpu=True, environ={}, tokenizer_loader=_char, real=False)
    found = _by_name(result)
    assert result["verdict"] == "ready" and result["scope"] == "cpu"
    assert "not checked or qualified" in result["statement"]
    assert found["approvals"]["status"] == "ok" and found["output_directory"]["detail"].startswith("fresh start")
    assert found["readiness"]["status"] == "warn" and "plan" in found["readiness"]["action"]
    assert all(found[name]["status"] == "skipped" for name in ("gpu", "cuda_kernels", "bitsandbytes", "weights"))
    assert checks.EXIT[result["verdict"]] == 0
    assert "preflight synthetic-colour: READY" in checks.render(result)


def test_missing_owner_approvals_block_without_being_set(tmp_path):
    config = _config(tmp_path)
    config = replace(config, model=replace(config.model, foundation_file=Path("configs/model/foundation.yaml")))
    environ = {}
    result = checks.preflight(config, cpu=True, environ=environ, tokenizer_loader=_char)
    found = _by_name(result)
    assert found["governance"]["status"] == "ok"  # with the approvals assumed, nothing else is wrong
    assert found["approvals"]["status"] == "blocked" and found["approvals"]["detail"]["missing"] == [gates.TRAIN_APPROVAL]
    assert f"{gates.TRAIN_APPROVAL}=1" in found["approvals"]["action"] and "never sets" in found["approvals"]["action"]
    assert environ == {}  # nothing was approved on the owner's behalf
    assert result["verdict"] in ("blocked", "fail")  # fail only where this checkout has uncommitted changes
    approved = checks.preflight(config, cpu=True, environ={gates.TRAIN_APPROVAL: "1"}, tokenizer_loader=_char)
    assert _by_name(approved)["approvals"]["status"] == "ok"


def test_the_cli_path_always_needs_the_pinned_foundation(tmp_path):
    """`python -m sentinel.sft train` always loads the pinned foundation: preflight checks that path by default,
    so a configuration without a foundation pin is not reported ready."""
    found = _by_name(checks.preflight(_config(tmp_path), cpu=True, environ={}, tokenizer_loader=_char))
    assert found["foundation"]["status"] == "fail" and "pin file" in found["foundation"]["action"]
    assert found["approvals"]["status"] == "blocked"


def test_unreadable_or_foreign_ledgers_are_failures_not_crashes(tmp_path):
    config = _config(tmp_path)
    ledger = config.output_dir / "budget" / "budget.json"
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"version": "sft-budget-1", "limit_')
    found = _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))["budget"]
    assert found["status"] == "fail" and "unreadable" in found["detail"]
    with Budget(tmp_path / "other", config.budget.max_hours, 1.0):
        pass
    data = json.loads((tmp_path / "other" / "budget.json").read_text())
    ledger.write_text(json.dumps({**data, "version": "sft-budget-0"}))
    found = _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))["budget"]
    assert found["status"] == "fail" and found["detail"]["ledger_version"] == "sft-budget-0"


def test_a_corrupt_run_record_is_a_failure_not_a_crash(tmp_path):
    config = _config(tmp_path)
    config.output_dir.mkdir(parents=True)
    (config.output_dir / "run.json").write_text('{"status": "runn')
    found = _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))
    assert found["output_directory"]["status"] == "fail" and "never repaired" in found["output_directory"]["action"]


def test_a_missing_tokenizer_names_the_prefetch_command(tmp_path):
    def unavailable(_config):
        raise OSError("offline and not cached")

    result = checks.preflight(_config(tmp_path), cpu=True, environ={}, tokenizer_loader=unavailable, real=False)
    found = _by_name(result)
    assert result["verdict"] == "fail" and found["tokenizer"]["status"] == "fail"
    assert "--online" in found["tokenizer"]["action"] and found["readiness"]["status"] == "skipped"


def test_a_host_that_differs_from_the_committed_readiness_is_told_how_to_compare(tmp_path, monkeypatch):
    from sentinel.sft import train

    config = _config(tmp_path)
    monkeypatch.setattr(train, "READINESS_DIR", tmp_path / "readiness")
    (tmp_path / "readiness").mkdir()
    record = train.readiness(config, load_dataset(config), *_char(config))
    (tmp_path / "readiness" / f"{config.run_name}.json").write_text(json.dumps(record))
    assert _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))["readiness"]["status"] == "ok"
    record["label_token_ids"] = {"yes": 1, "no": 2, "unsure": 3}  # as if another tokenizer had been committed
    (tmp_path / "readiness" / f"{config.run_name}.json").write_text(json.dumps(record))
    found = _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))["readiness"]
    assert found["status"] == "fail" and "label_token_ids" in found["detail"]
    assert "sentinel.sft plan" in found["action"] and "Never rewrite" in found["action"]


def test_budget_states_are_reported_with_the_owner_command(tmp_path):
    config = _config(tmp_path)
    now = [0.0]
    with Budget(config.output_dir / "budget", config.budget.max_hours, 1.0, clock=lambda: now[0]):
        now[0] = 2 * 3600.0  # 2 h of a 1 h budget
    found = _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))["budget"]
    assert found["status"] == "blocked" and "--add-hours" in found["action"] and "spent 2.00 h" in found["detail"]
    ledger = config.output_dir / "budget" / "budget.json"
    data = json.loads(ledger.read_text())
    ledger.write_text(json.dumps({**data, "spent_seconds": 0.0, "active": {"started_at": "x"}}))
    found = _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))["budget"]
    assert found["status"] == "fail" and "budget-recover" in found["action"]


def test_the_real_candidates_without_their_private_export(tmp_path):
    """On a host without the export (CI), the data check names the fix and everything that needs it is skipped."""
    for name in ("ornith15_9b_beta2_detection_s1234", "ornith15_9b_beta2_multitask_s1234"):
        config = load_config(PROJECT_ROOT / "configs" / "sft" / f"{name}.yaml")
        result = checks.preflight(config, cpu=True, environ={}, root=tmp_path)
        found = _by_name(result)
        assert result["verdict"] == "fail" and found["data"]["status"] == "fail"
        assert "materialize the export" in found["data"]["action"]
        assert all(found[c]["status"] == "skipped" for c in ("governance", "approvals", "readiness", "output_directory"))
        assert all(found[c]["status"] == "skipped" for c in ("gpu", "weights"))


def test_the_cli_exit_code_separates_failures_from_missing_decisions(tmp_path, monkeypatch, capsys):
    from sentinel.sft.__main__ import main

    config = _config(tmp_path)
    blocked = {"version": checks.VERSION, "kind": "preflight", "run_name": "x", "verdict": "blocked",
               "statement": "s", "checks": [{"check": "approvals", "status": "blocked", "detail": "d", "action": "a"}]}
    monkeypatch.setattr(checks, "preflight", lambda *a, **k: blocked)
    assert main(["preflight", str(config.path), "--cpu"]) == 4
    assert "-> a" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------- torch
@pytest.fixture
def offline_peft(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    import peft.utils.save_and_load as peft_save
    monkeypatch.setattr(peft_save, "check_file_exists_on_hf_hub", lambda *a, **k: None)


def _quiet(_):
    pass


SHORT = {"num_epochs": 1, "eval_every_steps": 3, "save_every_steps": 3}  # 36 examples: 9 steps


def test_verify_accepts_a_completed_run_and_preflight_refuses_to_restart_it(tmp_path, offline_peft):
    from sentinel.sft.train import train

    config = _config(tmp_path, **SHORT)
    assert train(config, model_loader=f.tiny_loader, log=_quiet)["status"] == "completed"
    result = checks.verify(config)
    found = _by_name(result)
    assert result["verdict"] == "verified", checks.render(result)
    assert found["checkpoints"]["detail"]["verified"][-1] == "step-000009"
    assert "PeftModel.from_pretrained" in found["adapter"]["detail"]["format"]
    assert found["final_evaluation"]["status"] == "ok" and found["report"]["status"] == "ok"
    assert "nothing about model quality" in result["statement"]
    again = _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))["output_directory"]
    assert again["status"] == "fail" and "verify" in again["action"]


def test_verify_finds_an_altered_adapter_and_a_stale_report(tmp_path, offline_peft):
    from sentinel.sft.train import train

    config = _config(tmp_path, **SHORT)
    train(config, model_loader=f.tiny_loader, log=_quiet)
    weights = config.output_dir / "checkpoints" / "step-000009" / "adapter" / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\0")
    (config.output_dir / "report.md").write_text("edited by hand\n")
    found = _by_name(checks.verify(config))
    assert found["checkpoints"]["status"] == "fail" and found["adapter"]["status"] == "fail"
    assert found["report"]["status"] == "warn" and "keep the old file" in found["report"]["action"]
    (config.output_dir / "report.md").unlink()
    assert _by_name(checks.verify(config))["report"]["status"] == "fail"


def test_an_interrupted_run_is_reported_resumable_and_unfinished(tmp_path, offline_peft):
    from sentinel.sft.train import train

    config = _config(tmp_path, **SHORT)

    def crash(state):
        if state.step == 4:
            raise RuntimeError("simulated host failure")

    with pytest.raises(RuntimeError):
        train(config, model_loader=f.tiny_loader, log=_quiet, on_step=crash)
    found = _by_name(checks.preflight(config, cpu=True, environ={}, tokenizer_loader=_char, real=False))
    assert found["output_directory"]["status"] == "ok" and "step-000003: train with --resume" in found["output_directory"]["detail"]
    result = checks.verify(config)
    assert result["verdict"] == "fail" and "--resume" in _by_name(result)["run"]["action"]
