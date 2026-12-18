"""Existing AWS evidence format, exercised without loading models or running GPU jobs."""

import random
import shutil

import pytest

from sentinel.eval.research_budget import write_json
from sentinel.train import trainer
from sentinel.train import v81_preflight as preflight
from sentinel.train import v81_qualification as q
from sentinel.train import v81_resume as resume
from sentinel.train import v81_smoke as smoke
from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

ATTEMPT = "ornith-shared-step1-01"


def edit(path, modify):
    value = resume.read_json(path)
    modify(value)
    write_json(path, value)


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    monkeypatch.setattr(smoke, "ROOT", tmp_path / "smoke")
    monkeypatch.setattr(smoke, "LEDGER", smoke.ROOT / "ledgers/combined")
    monkeypatch.setattr(preflight, "REFERENCE", tmp_path / "runtime_reference.json")
    packages = dict.fromkeys(preflight.PACKAGES, "pinned")
    gpu = {"name": "NVIDIA L40S"}
    kernels = {"torch_cuda": "fixture.version"}
    frozen = {"version": preflight.VERSION, "packages": packages, "gpu": gpu, "kernels": kernels}
    write_json(preflight.REFERENCE, frozen)
    monkeypatch.setattr(preflight, "check_packages", lambda: {"status": "ok", "detail": {"versions": packages}})
    monkeypatch.setattr(preflight, "check_gpu", lambda: {"status": "ok", "detail": gpu})
    monkeypatch.setattr(preflight, "check_cuda_kernels", lambda: {"status": "ok", "detail": kernels})
    runtime = {"torch_cuda": kernels["torch_cuda"], "deterministic_algorithms": False}
    monkeypatch.setattr(resume, "runtime_settings", lambda: runtime)
    versions = {**packages, "gpu": gpu["name"], "cuda": kernels["torch_cuda"]}

    for foundation, arm in smoke.ARMS.items():
        revision = load_train_config(GARDEN_V81_CONFIGS[arm]).revision
        checks = dict.fromkeys(q.CHECKS, True)
        checks["optimizer_state_matches"] = foundation == "qwen"
        roles = ("uninterrupted", "resumed")
        write_json(smoke.ROOT / arm / "smoke_report.json",
                   {"version": smoke.VERSION, "foundation": foundation, "arm": arm, "pinned_revision": revision,
                    "loaded_revisions": dict.fromkeys(roles, revision), "status": dict.fromkeys(roles, "completed"),
                    "versions": versions, "checks": checks, "passed": all(checks.values())})

    base = load_train_config(GARDEN_V81_CONFIGS[smoke.ARMS["ornith"]])
    config = smoke.scratch_config(base, "uninterrupted")
    plan = resume.read_json(preflight.PLANS / f"{smoke.ARMS['ornith']}.json")
    binding = {**plan["binding"], "smoke": True, "smoke_version": smoke.VERSION, "total_steps": smoke.STEPS,
               "primary_total_steps": smoke.STEPS, "train_examples": smoke.EXAMPLES, "validation_examples": smoke.VALIDATION,
               "dropped_overlength": {"train": [], "validation": []}, "parent_readiness_sha256": plan["readiness_sha256"]}
    encodings = {"train": "a" * 64, "validation": "b" * 64}
    provenance = {"base_model": base.model_id, "base_revision": base.revision, "config_sha256": config.sha256,
                  "objective": config.objective.as_dict(), "garden_v8": binding, "encoding_digests": encodings,
                  "data_sha256": "c" * 64, "record_ids_sha256": "d" * 64,
                  "readiness_sha256": q.json_sha256({"binding": binding, "encoding_digests": encodings})}

    def checkpoint(path, step, moment):
        lr = resume.step_learning_rates(config)["before" if step == 1 else "after"]
        (path / "adapter").mkdir(parents=True)
        save_file({"x.lora_A.weight": torch.tensor([float(step)])}, str(path / "adapter/adapter_model.safetensors"))
        rng = torch.arange(5, dtype=torch.uint8)
        torch.save({"optimizer": {"param_groups": [{"params": [0], "lr": lr}],
                                  "state": {0: {"step": torch.tensor(float(step)), "exp_avg": torch.tensor([moment]),
                                                 "exp_avg_sq": torch.tensor([moment * moment])}}},
                    "scheduler": {"last_epoch": step, "_last_lr": [lr]},
                    "python_rng": random.Random(123).getstate(), "torch_rng": rng, "cuda_rng": [rng]}, path / "trainer_state.pt")
        write_json(path / "provenance.json", provenance)
        write_json(path / "state.json", {"step": step, "epoch": 0, "batch_in_epoch": 16 * step, "history": [], "evaluations": []})
        write_json(path / trainer.CHECKSUMS, trainer._file_digests(path))
        return resume.checkpoint_digest(path)

    source = resume.history() / resume.STEP1
    anchor = checkpoint(source, 1, 0.1)
    home = resume.checkpoint_home(ATTEMPT)
    git = {"commit": q.DIAGNOSTIC_COMMIT, "dirty": False}
    write_json(home / "binding.json", {"version": resume.VERSION, "git": git, "requested_hours": 0.75, "extra_hours": 0,
                                     "hashes": {"source_step1": anchor, "runtime_reference": q.sha256(preflight.REFERENCE)}})
    stages = [{"stage": "smoke", "name": f"{smoke.VERSION}:{arm}", "seconds": 2, "limit_seconds": 10, "outcome": "exit 0"}
              for arm in smoke.ARMS.values()]
    for i, stage in enumerate(resume.STAGES):
        endpoint = checkpoint(home / stage / q.STEP2, 2, 0.1 + i * 0.000003)
        for phase in ("before", "after"):
            before = phase == "before"
            field = "exact_restore" if before else "exact_serialization"
            lr = resume.step_learning_rates(config)[phase]
            checks = q.STEP_CHECKS | {field} | (set() if before else {"adapter_moved"})
            write_json(home / stage / f"{phase}.json",
                       {"version": resume.VERSION, "phase": phase, "anchor_sha256": anchor, "checks": dict.fromkeys(checks, True),
                        field: dict.fromkeys(q.STATE, True), "runtime": runtime, "learning_rate": [lr], "scheduler_lr": [lr],
                        "sample_order_sha256": "e" * 64, "optimizer_parameter_order": "f" * 64,
                        "micro_batches": 16, "progress": {"step": 1 if before else 2, "epoch": 0,
                                                         "batch_in_epoch": 16 if before else 32},
                        **({} if before else {"checkpoint_sha256": endpoint})})
        if stage != "repeat":
            directory = resume.stage_path(home, stage)
            shutil.copytree(source, directory / resume.STEP1)
            shutil.copytree(home / stage / q.STEP2, directory / q.STEP2)
            write_json(directory / "run.json", {"status": "completed", "state": {"step": 2}, "git": git,
                                               "resumed_from": str(directory / resume.STEP1),
                                               "config": {"sha256": provenance["config_sha256"]},
                                               "foundation": {"loaded_revision": base.revision},
                                               "data": {**provenance, "sha256": provenance["data_sha256"]},
                                               "versions": versions})
        stages.append({"stage": "smoke", "name": f"{resume.VERSION}:{ATTEMPT}:{stage}", "seconds": 2,
                       "limit_seconds": 10, "outcome": "exit -9" if stage == "repeat" else "exit 0"})
    write_json(smoke.LEDGER / "budget.json", {"version": 1, "active": None, "hourly_usd": smoke.HOURLY_USD, "attempts": stages})
    assert resume.report(home)["outcome"] == "controlled_resume_passed"
    return home


def test_recomputes_pass_and_preserves_every_original_file(evidence):
    paths = {p: p.read_bytes() for p in smoke.ROOT.rglob("*") if p.is_file()}
    proof = q.verify(ATTEMPT)
    assert proof["controlled_ornith"]["attempt"] == ATTEMPT
    assert paths == {p: p.read_bytes() for p in smoke.ROOT.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="resume-attempt"):
        q.verify()


@pytest.mark.parametrize(("relative", "modify", "error"), [
    ("binding.json", lambda d: d["git"].update(dirty=True), "Git or runtime binding"),
    ("binding.json", lambda d: d["hashes"].update(runtime_reference="0" * 64), "Git or runtime binding"),
    ("reference/before.json", lambda d: d["exact_restore"].pop("optimizer"), "missing exact restoration"),
    ("repeat/after.json", lambda d: d["exact_serialization"].update(scheduler=False), "missing exact restoration"),
    ("recovery/after.json", lambda d: d.update(sample_order_sha256="b" * 64), "changed samples"),
    ("diagnostic_report.json", lambda d: d["numerical_control"].update(moment_max_abs_diff={"exp_avg": 0}), "does not reproduce"),
    ("reference-run/run.json", lambda d: d.update(resumed_from="/other/step-000001"), "receipt differs"),
])
def test_rejects_misbound_evidence(evidence, relative, modify, error):
    edit(evidence / relative, modify)
    with pytest.raises(ValueError, match=error):
        q.verify(ATTEMPT)


def test_rejects_changed_checkpoints_and_uncontrolled_exit(evidence):
    path = evidence / "interrupted-run" / resume.STEP1 / "state.json"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(RuntimeError, match="modified"):
        q.verify(ATTEMPT)
    path.write_bytes(original)
    edit(smoke.LEDGER / "budget.json", lambda d: next(r for r in d["attempts"] if r["name"].endswith(":repeat")).update(outcome="exit 0"))
    with pytest.raises(ValueError, match="combined smoke ledger"):
        q.verify(ATTEMPT)


def test_preserves_qwen_and_rejects_other_ornith_failures(evidence):
    old = smoke.ROOT / smoke.ARMS["ornith"] / "smoke_report.json"
    edit(old, lambda d: d["checks"].update(resumed_adapter_matches=False))
    with pytest.raises(ValueError, match="another failed Ornith criterion"):
        q.verify(ATTEMPT)
    qwen = smoke.ROOT / smoke.ARMS["qwen"] / "smoke_report.json"
    edit(qwen, lambda d: d.update(passed=False))
    with pytest.raises(ValueError, match="qwen smoke result is inconsistent"):
        q.verify(ATTEMPT)


def test_historical_dual_pass_still_qualifies(evidence):
    path = smoke.ROOT / smoke.ARMS["ornith"] / "smoke_report.json"
    def historical(report):
        report["passed"] = report["checks"]["optimizer_state_matches"] = True
    edit(path, historical)
    assert q.verify()["controlled_ornith"] is None


def test_unqualified_cd_cannot_reach_model_or_inputs(tmp_path, monkeypatch):
    from sentinel.ess import ess1
    from sentinel.eval import garden_v8_eval as g

    monkeypatch.setattr(smoke, "ROOT", tmp_path)
    monkeypatch.setenv(g.APPROVAL, "1")
    monkeypatch.setenv(ess1.APPROVAL, "1")
    monkeypatch.setattr(ess1, "run_arm", lambda *a, **k: pytest.fail("unqualified ESS C/D"))
    with pytest.raises(SystemExit, match="qualified eval-repro report"):
        g.run("qwen_v8_control", "ess_cd")


def test_supervised_repro_forwards_attempt_and_uses_same_ledger(evidence, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.setenv(smoke.APPROVAL, "1")
    sent = []
    def run(command, stage, name):
        sent.append((command, stage, name))
        write_json(smoke.ROOT / "eval_repro/report.json", {"delivered": True})
        return 0
    monkeypatch.setattr(smoke, "combined_budget", lambda _: nullcontext(SimpleNamespace(run=run)))
    assert smoke.supervise_repro(smoke.HOURLY_USD, ATTEMPT) == {"delivered": True}
    assert sent[0][0][-2:] == ["--resume-attempt", ATTEMPT]
    assert sent[0][1:] == ("smoke", f"{smoke.VERSION}:eval-repro")
    with pytest.raises(SystemExit, match="exists"):
        smoke.supervise_repro(smoke.HOURLY_USD, ATTEMPT)


def test_cd_rechecks_bound_reproduction_scores_and_budget(evidence, monkeypatch):
    from dataclasses import replace

    from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
    from sentinel.train.config import GARDEN_V8_CONFIGS

    proof = q.verify(ATTEMPT)
    cfg = replace(load_train_config(GARDEN_V8_CONFIGS["control"]), output_dir=evidence / "v8-control")
    monkeypatch.setattr("sentinel.train.config.load_train_config", lambda _: cfg)
    step = 842
    checkpoint = cfg.output_dir / f"checkpoints/step-{step:06d}"
    (checkpoint / "adapter").mkdir(parents=True)
    (checkpoint / "adapter/adapter_model.safetensors").write_bytes(b"fixture checkpoint bytes")
    write_json(checkpoint / trainer.CHECKSUMS, trainer._file_digests(checkpoint))
    write_json(cfg.output_dir / "run.json", {"status": "completed", "state": {"step": step}})
    digest = q.sha256(checkpoint / "adapter/adapter_model.safetensors")
    header = {"arm": smoke.REPRO_ARM, "model_id": cfg.model_id, "revision": cfg.revision,
              "adapter_weights_sha256": digest, "prompt_sha256": prompt_sha256(PROMPT_VERSION),
              "inputs_manifest_sha256": "a" * 64}
    ids = [f"fixture-{i}" for i in range(smoke.REPRO_ITEMS)]
    chosen = [{"item_id": item} for item in ids]
    scores = {item: {"finding": -2., "no_finding": -1., "abstain": -3.} for item in ids}
    archived = {item: {"logprob": row} for item, row in scores.items()}
    reference = {"run_sha256": "b" * 64, "scores_sha256": "c" * 64, "inputs_manifest_sha256": "a" * 64, "condition": "B_context"}
    monkeypatch.setattr(smoke, "_repro_reference", lambda *args: (chosen, archived, header, reference))

    path = smoke.ROOT / "eval_repro/report.json"
    reservation = {"stage": "smoke", "name": f"{smoke.VERSION}:eval-repro", "started_unix": 50, "limit_seconds": 10}
    write_json(path, {**smoke.repro_verdict(smoke.REPRO_ARM, [0.] * smoke.REPRO_ITEMS, {"weights_sha256": digest}),
                      "qualification": proof, "reference": reference, "scores": scores, "checkpoint_step": step,
                      "reservation_sha256": q.json_sha256(reservation)})
    ledger = smoke.LEDGER / "budget.json"
    entry = {**reservation, "seconds": 2, "outcome": "exit 0"}
    with pytest.raises(ValueError, match="combined smoke ledger"):
        smoke.require_eval_repro()
    edit(ledger, lambda d: d["attempts"].extend([{**entry, "outcome": "budget watchdog", "started_unix": 30}, entry]))
    smoke.require_eval_repro()
    edit(path, lambda d: d["scores"][ids[0]].update(finding=-1.0))
    with pytest.raises(ValueError, match="existing tolerance"):
        smoke.require_eval_repro()


def test_recomputed_numerical_failure_cannot_be_promoted_by_a_pass_report(evidence):
    import torch

    # Change both the observed and completed states and recompute their checksums. The numerical gate must still fail.
    for directory in (evidence / "recovery", evidence / "interrupted-run"):
        checkpoint = directory / q.STEP2
        path = checkpoint / "trainer_state.pt"
        state = torch.load(path, weights_only=True)
        state["optimizer"]["state"][0]["exp_avg"].add_(.01)
        torch.save(state, path)
        write_json(checkpoint / trainer.CHECKSUMS, trainer._file_digests(checkpoint))
    observed = evidence / "recovery/after.json"
    edit(observed, lambda d: d.update(checkpoint_sha256=resume.checkpoint_digest(evidence / "recovery" / q.STEP2)))
    assert resume.report(evidence, persist=False)["outcome"] == "recovery_exceeds_threshold"
    with pytest.raises(ValueError, match="does not reproduce"):
        q.verify(ATTEMPT)


def test_changed_gpu_and_missing_prior_spending_are_refused(evidence, monkeypatch):
    monkeypatch.setattr(preflight, "check_gpu", lambda: {"status": "ok", "detail": {"name": "another GPU"}})
    with pytest.raises(ValueError, match="live gpu differs from the frozen runtime"):
        q.verify(ATTEMPT)
    edit(smoke.LEDGER / "budget.json", lambda d: d["attempts"].pop(0))
    with pytest.raises(ValueError, match="no longer contains both original runs"):
        q.verify(ATTEMPT)
