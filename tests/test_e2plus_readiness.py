"""E2+ v2 data/intake and complete CPU replay of the GPU workflow interfaces."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from sentinel.eval import decision_scores as scores, e2plus as evaluation, g0, g1_compare as compare, runner
from sentinel.eval.backends import GenerationResult
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.execution import EvaluationIncomplete, StopController
from sentinel.eval.prompt import PROMPT_VERSION
from sentinel.garden import e2plus as intake, e2plus_authored as authored, e2plus_review as review, render
from sentinel.train import e2plus as training, trainer
from sentinel.train.data import EncodedExample, TrainingData
from tests.test_dso2_archive import put
from tests.test_g0 import FixtureBackend, bundle, original_e2, verified  # pytest fixtures


def test_frozen_authored_families_exact_labels_no_metadata_in_prompt():
    manifest, families, groups = authored.load_dataset()
    assert manifest["families"] == 40 and manifest["records"] == 160
    assert len(manifest["train_candidate_families"]) == 32
    assert len(manifest["eval_only_families"]) == 8
    for name in families:
        cases = groups[name]
        assert len({r["input"]["file"] for r in cases.values()}) == 1
        assert {k: r["target"]["decision"] for k, r in cases.items()} == authored.ROLES
        assert len({r["input"]["code"] for r in cases.values()}) == 4
        for row in cases.values():
            assert row["review_status"] == "candidate_unreviewed"
            msg = render.to_chat_example(authored.as_render_record(row))["messages"][1]["content"]
            assert row["id"] not in msg and "review_status" not in msg
            assert row["source"]["source_sha256"] not in msg


def test_authored_never_accepted_as_v1_supplement():
    _, _, families = authored.load_dataset()
    r = next(iter(families.values()))["corrected"]
    with pytest.raises(intake.IntakeError):
        intake.accepted_examples([], {"version": intake.VERSION, "intake_sha256": "empty", "reviews": [
            {"record_id": r["id"], "status": "accepted"}]}, "empty")


def test_mutated_fixture_bytes_are_not_executable(tmp_path, monkeypatch):
    monkeypatch.setattr(authored, "DATA", tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="only the committed fixture"):
        authored.verify("local-trusted")


def test_container_verification_has_no_network_or_writable_source(tmp_path, monkeypatch):
    monkeypatch.setattr(authored.shutil, "which", lambda exe: "/usr/bin/" + exe)
    args, env, _, cleanup = authored._command("python", tmp_path, "driver.py", "container")
    for flag in ("--network=none", "--read-only", "--pull=never", "--cap-drop=ALL", "--user=65534:65534"):
        assert flag in args
    assert "dst=/cases,readonly" in " ".join(args)
    assert authored.IMAGE in args and env is None and cleanup
    assert any(arg.startswith("--tmpfs=/tmp:rw,noexec,") for arg in args)
    assert not any(arg.startswith("--tmpfs=/probe-build:") for arg in args)


def test_go_only_executes_compiled_probe_inside_private_tmpfs(tmp_path, monkeypatch):
    monkeypatch.setattr(authored.shutil, "which", lambda exe: "/usr/bin/" + exe)
    monkeypatch.setattr(authored.subprocess, "check_output", lambda *_a, **_kw: "/usr/local/go\n")
    args, _, _, _ = authored._command("go", tmp_path, "driver.go", "container")
    assert "GOTMPDIR=/probe-build" in args
    assert any(a.startswith("--tmpfs=/probe-build:rw,exec,nosuid,nodev,") and "uid=65534" in a for a in args)
    assert any(a.startswith("--tmpfs=/tmp:rw,noexec,") for a in args)
    assert "--network=none" in args and "--read-only" in args and "--privileged" not in args


def test_rights_witness_verifies_revision_hashes_without_opening_source():
    class Git:
        def blob(self, revision, path, *, limit):
            assert path == "LICENSE" and limit == 256_000
            return revision.encode(), "object-" + revision

    observations = review.license_witness(Git(), {"new", "old"}, {
        "LICENSE": {sha256(b"new").hexdigest()}, "application.py": {"not_a_license"}})
    status = {(x["revision"], x["file"]): x["status"] for x in observations}
    assert status == {("new", "LICENSE"): "matches_frozen_license",
                      ("old", "LICENSE"): "different_license_bytes",
                      ("new", "application.py"): "needs_file_scope_review",
                      ("old", "application.py"): "needs_file_scope_review"}


def test_checkpoint_exposure_uses_short_epoch_tail_and_identical_slots():
    originals = [EncodedExample(f"case{i}", [1, 2], [-100, 2], prompt_tokens=1) for i in range(16)]
    old = originals + [EncodedExample("e2plus-slot-0000", [1, 4], [-100, 4], prompt_tokens=1)]
    new = originals + [EncodedExample("e2plus-slot-0000", [1, 2, 4], [-100, -100, 4], prompt_tokens=2)]
    control = training.exposure_at_step(old, 2)
    candidate = training.exposure_at_step(new, 2)
    assert control["original_slot/detection"] == candidate["original_slot/detection"] == {
        "examples": 16, "tokens": 32, "supervised_tokens": 16}
    assert control["extra_slot/detection"]["examples"] == candidate["extra_slot/detection"]["examples"] == 1
    assert candidate["extra_slot/detection"]["tokens"] == control["extra_slot/detection"]["tokens"] + 1
    partial = training.exposure_at_step(new, 3)
    assert sum(c["examples"] for c in partial.values()) == 33


def test_eval_approval_precedes_any_receipt_or_model_read(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "inputs", lambda *_: pytest.fail("unapproved evaluation read inputs"))
    monkeypatch.delenv("E2PLUS_EVAL_APPROVED", raising=False)
    with pytest.raises(SystemExit) as exc:
        evaluation.main(["evaluate", "--readiness", str(tmp_path / "not-present.json"),
                         "--readiness-sha256", "a" * 64])
    assert exc.value.code == 2 and list(tmp_path.iterdir()) == []


def test_primary_evaluation_rejects_bound_budget_override(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setenv("E2PLUS_EVAL_APPROVED", "1")
    digest = "d" * 64
    directory = evaluation.root_for("primary", digest)
    put(directory / "plan.json", {"readiness_sha256": digest, "budget": evaluation._limits(1.861, 2, 3.722)})
    monkeypatch.setattr(evaluation, "locked_budget", lambda *_: pytest.fail("budget override approved"))
    with pytest.raises(SystemExit) as exc:
        evaluation.main(["evaluate", "--readiness", str(tmp_path / "receipt.json"),
                         "--readiness-sha256", digest, "--max-hours", "3"])
    assert exc.value.code == 2
    assert not (directory / "budget.json").exists()


def test_matched_fpr_interpolates_joint_ties_without_counting_abstain_labels():
    rows = [{"expected": label, "logprob": {"finding": value, "no_finding": 0.0, "abstain": -1.0}}
            for label, value in [("finding", 3.0), ("finding", 2.0), ("no_finding", 2.0),
                                 ("no_finding", 1.0), ("abstain", 4.0)]]
    assert evaluation.recall_at_fpr(rows, .25) == .75


def _checkpoint_fixture(config, readiness, tmp_path, arm, base):
    cfg = replace(config, output_dir=tmp_path / arm)
    freeze = "e" * 64
    data = replace(base, readiness_sha256=freeze, encoding_digests={"train": "1" * 64, "validation": "2" * 64},
                   e2plus={"arm": arm, "pairing_sha256": "3" * 64})
    directory = cfg.output_dir / "checkpoints/step-000200"
    adapter = directory / "adapter"
    provenance = trainer.checkpoint_provenance(cfg, data)
    put(directory / "state.json", {"step": 200})
    put(directory / "provenance.json", provenance)
    put(adapter / "adapter_config.json", {"base_model_name_or_path": cfg.model_id, "revision": cfg.revision})
    put(adapter / "training_run.json", {**provenance, "prompt_version": PROMPT_VERSION, "checkpoint_step": 200,
                                        "patch_prompt_version": evaluation.patch.PATCH_PROMPT_VERSION})
    (adapter / "adapter_model.safetensors").write_bytes(("tiny fixture to hash only:" + arm).encode())
    put(directory / "checksums.json", trainer._file_digests(directory))
    put(cfg.output_dir / "run.json", {"git": readiness["git"], "status": "completed", "seed": 1234,
                                    "config": {"sha256": cfg.sha256}, "data": {"sha256": data.sha256,
                                    "readiness_sha256": data.readiness_sha256, "encoding_digests": data.encoding_digests,
                                    "e2plus": data.e2plus},
                                    "foundation": {"loaded_revision": cfg.revision}, "state": {"step": 346},
                                    "schedule": {"steps_per_epoch": 187, "total_steps": 346}})
    return cfg, data, directory


def test_pinned_checkpoint_rejects_step_substitution_even_with_new_checksum(tmp_path, bundle):
    _, base, *_ = bundle
    receipt = {"git": runner.git_state(), "plan": {"optimizer": {"steps_per_epoch": 187, "steps": 346}}}
    cfg, data, folder = _checkpoint_fixture(training.config_for("control"), receipt, tmp_path, "control", base)
    path, identity = evaluation.candidate_checkpoint(cfg, data, receipt)
    assert path == folder / "adapter" and identity["weights_sha256"]
    put(folder / "state.json", {"step": 340})
    put(folder / "checksums.json", trainer._file_digests(folder))
    with pytest.raises(ValueError, match="exact primary checkpoint"):
        evaluation.candidate_checkpoint(cfg, data, receipt)


def test_checkpoint_metadata_is_written_for_e2plus(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(trainer, "save_adapter", lambda model, path: (path.mkdir(parents=True), []))
    monkeypatch.setattr(torch, "save", lambda _state, path: path.write_bytes(b"fixture"))
    base = TrainingData([], [], "a" * 64, (), 0, e2plus={"arm": "data"}, readiness_sha256="b" * 64,
                        encoding_digests={"train": "c" * 64, "validation": "d" * 64})
    cfg = training.config_for("data")
    optim = SimpleNamespace(state_dict=lambda: {})
    folder = trainer.save_checkpoint(None, optim, optim, trainer.RunState(step=200), tmp_path, 40,
                                     trainer.checkpoint_provenance(cfg, base))
    meta = json.loads((folder / "adapter/training_run.json").read_bytes())
    assert meta["checkpoint_step"] == 200 and meta["e2plus"] == base.e2plus
    assert meta["config_sha256"] == cfg.sha256 and meta["prompt_version"] == PROMPT_VERSION
    trainer.verify_checkpoint_files(folder)


def test_per_case_recovery_reuses_only_verified_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": False})
    backend = SimpleNamespace(load=lambda: None, describe=lambda: {})
    ids = [{"case_id": "v"}, {"case_id": "n"}]
    stop = StopController()

    def produce(case):
        stop.request_stop("interrupted fixture")
        return {"case_id": case["case_id"], "checked": True}

    def verify(case, row):
        assert row == {"case_id": case["case_id"], "checked": True}

    dest = tmp_path / "per-case"
    with pytest.raises(EvaluationIncomplete, match="1/2"):
        evaluation._collect(dest, {"version": "fixture"}, ids, backend, stop, time.monotonic() + 10, produce, verify)
    resumed = []

    def next_case(case):
        resumed.append(case["case_id"])
        return {"case_id": case["case_id"], "checked": True}

    out = evaluation._collect(dest, {"version": "fixture"}, ids, backend, StopController(),
                              time.monotonic() + 10, next_case, verify)
    assert resumed == ["n"] and len(out) == 2


def test_complete_evaluation_cpu_fixture_and_resume(bundle, tmp_path, monkeypatch):
    _, base, *_ = bundle
    receipt = {"git": runner.git_state(), "plan": {"optimizer": {"steps_per_epoch": 187, "steps": 346}}}
    configs, paths, ids = {}, {}, {}
    for arm in ("control", "data"):
        configs[arm], data, _ = _checkpoint_fixture(training.config_for(arm), receipt, tmp_path, arm, base)
        paths[arm], ids[arm] = evaluation.candidate_checkpoint(configs[arm], data, receipt)
    cohorts = {split: compare.read_cohort(base.verified_records, split) for split in compare.SPLIT_COUNTS}
    patches = g0.development_patches(cohorts["development"], base.verified_records.manifest)
    coding = g0.CodingV1()
    plan = {"mode": "primary", "version": evaluation.VERSION, "git": receipt["git"], "arms": ids,
            "tokenizer": {"stop_ids": [1, 2], "e2_decision_token_ids": {"finding": 10, "no_finding": 11, "abstain": 12}},
            "budget": {"hourly_usd": 1.861}, "coding": {"count": len(coding.tasks),
                "contract_sha256": evaluation.coding_contract_sha256(coding.executor.describe()),
                "tasks_sha256": evaluation.tasks_sha256(coding.tasks)}, "readiness_sha256": "e" * 64}

    class Backend(FixtureBackend):
        def set_abort_check(self, _):
            pass

    class Scorer:
        def __init__(self, _backend, *, prompt_version):
            assert prompt_version == PROMPT_VERSION
            self.ids = plan["tokenizer"]["e2_decision_token_ids"]

        def __call__(self, case):
            known = {"finding": -2., "no_finding": -1., "abstain": -3.}
            if case["expected_decision"] == "finding":
                known["finding"] = -.5
            return {"logprob": known, "greedy_token": max(known, key=known.get), "prefix_greedy": True}

    def code_run(suite, backend):
        backend.generate([{"role": "system", "content": "trusted mock coding task"}])
        return SimpleNamespace(as_dict=lambda: {
            "status": "completed", "tasks": len(suite.tasks), "passed": 0, "pass_rate": 0,
            "suite_sha256": plan["coding"]["tasks_sha256"], "contract_sha256": plan["coding"]["contract_sha256"],
            "details": {"tasks": {t["task_id"]: {"passed": False} for t in suite.tasks}}})

    monkeypatch.setattr(g0, "G0Backend", Backend)
    monkeypatch.setattr(scores, "HFDecisionScorer", Scorer)
    monkeypatch.setattr(type(coding), "run", code_run)
    dest = tmp_path / "eval"
    stop = StopController()
    runs = {arm: evaluation._evaluation_arm(dest, plan, arm, configs[arm], paths[arm], cohorts, patches,
                                           coding, stop, time.monotonic() + 100) for arm in configs}
    summary = evaluation.report(plan, cohorts, runs, {arm: {"checkpoint_exposure": {}} for arm in configs})
    assert summary["step"] == 200 and summary["status"] == "completed"
    assert not summary["primary_gate_pass"]
    assert summary["generation_development_paired"]["recall"]["delta"] == 0
    assert summary["arms_report"]["data"]["coding"]["tasks"] == len(coding.tasks)
    assert summary["ranking_uncalibrated"]["development"]["candidate"]["coverage"] == 1
    monkeypatch.setattr(Backend, "generate", lambda *_: pytest.fail("resumed recorded generation"))
    monkeypatch.setattr(Scorer, "__call__", lambda *_: pytest.fail("resumed recorded score"))
    replay = evaluation._evaluation_arm(dest, plan, "data", configs["data"], paths["data"], cohorts, patches,
                                        coding, stop, time.monotonic() + 100)
    assert replay == runs["data"]


def test_separate_objective_needs_completed_primary_advancement(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="completed advancing"):
        evaluation.require_primary_advancement("e" * 64)
