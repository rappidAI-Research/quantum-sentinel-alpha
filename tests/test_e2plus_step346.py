"""Exploratory E2+ Step 346: commit binding, final checkpoint selection and the consolidated CPU report."""
from collections import Counter
import json
import math
import time
from types import SimpleNamespace

import pytest

from sentinel.eval import decision_scores as scores, e2plus as evaluation, e2plus_step346 as step346, g0
from sentinel.eval import g1_compare as compare, runner
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.execution import StopController
from sentinel.eval.prompt import PROMPT_VERSION
from sentinel.train import e2plus as training, trainer
from sentinel.train.data import EncodedExample
from tests.test_dso2_archive import put
from tests.test_e2plus_readiness import _checkpoint_fixture
from tests.test_g0 import FixtureBackend, bundle, original_e2, verified  # noqa: F401  pytest fixtures


def _reproduction(monkeypatch, frozen, current, **changes):
    receipt = {"version": training.AUTHORED_VERSION, "git": frozen, "plan": {"steps": 346}}
    actual = {**receipt, "git": current, **changes}
    monkeypatch.setattr(training, "_reproduce", lambda *_: ("views", receipt, actual))
    return receipt


def test_evaluation_readiness_keeps_training_commit_and_requires_clean_ancestor(monkeypatch):
    frozen, current = {"commit": "a" * 40, "dirty": False}, {"commit": "b" * 40, "dirty": False}
    calls = []
    monkeypatch.setattr(training, "_is_ancestor", lambda old, new: calls.append((old, new)) or True)
    receipt = _reproduction(monkeypatch, frozen, current)
    views, kept, git = training.load_frozen_for_evaluation("readiness.json", "c" * 64)
    assert views == "views" and kept is receipt and kept["git"] == frozen and git == current
    assert calls == [("a" * 40, "b" * 40)]
    with pytest.raises(ValueError, match="does not reproduce"):
        training.load_frozen("readiness.json", "c" * 64)  # training stays bound to the exact freeze commit
    _reproduction(monkeypatch, frozen, current, plan={"steps": 345})
    with pytest.raises(ValueError, match="does not reproduce"):
        training.load_frozen_for_evaluation("readiness.json", "c" * 64)
    for bad in ({"commit": "a" * 40, "dirty": True}, {"commit": "a" * 39, "dirty": False},
                {"commit": "a" * 40, "dirty": False, "extra": 1}):
        _reproduction(monkeypatch, bad, current)
        with pytest.raises(ValueError, match="clean ancestor"):
            training.load_frozen_for_evaluation("readiness.json", "c" * 64)
    monkeypatch.setattr(training, "_is_ancestor", lambda *_: False)
    _reproduction(monkeypatch, frozen, current)
    with pytest.raises(ValueError, match="clean ancestor"):
        training.load_frozen_for_evaluation("readiness.json", "c" * 64)


def test_ancestry_uses_local_history_and_refuses_unknown_commits():
    head = runner.git_state()["commit"]
    if head is None:
        pytest.skip("not a Git checkout")
    assert training._is_ancestor(head, head)
    with pytest.raises(ValueError, match="local Git history"):
        training._is_ancestor("0" * 40, head)


def _final_fixture(cfg, data):
    """The completed run's Step-346 checkpoint next to its Step-200 checkpoint."""
    directory = cfg.output_dir / "checkpoints/step-000346"
    adapter = directory / "adapter"
    provenance = trainer.checkpoint_provenance(cfg, data)
    put(directory / "state.json", {"step": 346})
    put(directory / "provenance.json", provenance)
    put(adapter / "adapter_config.json", {"base_model_name_or_path": cfg.model_id, "revision": cfg.revision})
    put(adapter / "training_run.json", {**provenance, "prompt_version": PROMPT_VERSION, "checkpoint_step": 346,
                                        "patch_prompt_version": evaluation.patch.PATCH_PROMPT_VERSION})
    (adapter / "adapter_model.safetensors").write_bytes(("final fixture:" + cfg.output_dir.name).encode())
    put(directory / "checksums.json", trainer._file_digests(directory))
    return directory


def _receipt():
    return {"git": runner.git_state(), "plan": {"optimizer": {"steps_per_epoch": 187, "steps": 346}}}


def test_final_checkpoint_is_selected_explicitly_with_exact_provenance(tmp_path, bundle):
    _, base, *_ = bundle
    receipt = _receipt()
    cfg, data, primary = _checkpoint_fixture(training.config_for("control"), receipt, tmp_path, "control", base)
    final = _final_fixture(cfg, data)
    path, identity = evaluation.candidate_checkpoint(cfg, data, receipt, step=346)
    _, first = evaluation.candidate_checkpoint(cfg, data, receipt)
    assert path == final / "adapter" and identity["weights_sha256"] != first["weights_sha256"]
    with pytest.raises(ValueError, match="only the primary"):
        evaluation.candidate_checkpoint(cfg, data, receipt, step=340)
    run = json.loads((cfg.output_dir / "run.json").read_text())
    # A run paused at the primary endpoint is eligible at Step 200 but has no final checkpoint.
    put(cfg.output_dir / "run.json", {**run, "status": "paused", "stop_at_step": 200, "state": {"step": 200},
                                      "endpoint_checkpoint": str(primary)})
    evaluation.candidate_checkpoint(cfg, data, receipt)
    with pytest.raises(ValueError, match="exact Step-346 checkpoint"):
        evaluation.candidate_checkpoint(cfg, data, receipt, step=346)
    # A different training commit is training provenance, not something an evaluation may rebind.
    put(cfg.output_dir / "run.json", {**run, "git": {"commit": "f" * 40, "dirty": False}})
    with pytest.raises(ValueError, match="exact Step-346 checkpoint"):
        evaluation.candidate_checkpoint(cfg, data, receipt, step=346)
    put(cfg.output_dir / "run.json", run)
    # The Step-200 adapter copied into the final directory keeps its own recorded step, even re-checksummed.
    put(final / "adapter/training_run.json", json.loads((primary / "adapter/training_run.json").read_text()))
    put(final / "checksums.json", trainer._file_digests(final))
    with pytest.raises(ValueError, match="Step-346 adapter metadata"):
        evaluation.candidate_checkpoint(cfg, data, receipt, step=346)
    put(final / "state.json", {"step": 200})
    put(final / "checksums.json", trainer._file_digests(final))
    with pytest.raises(ValueError, match="exact Step-346 checkpoint"):
        evaluation.candidate_checkpoint(cfg, data, receipt, step=346)


def _chat(record_id, decision, task="detection"):
    return {"record_id": record_id, "task": task,
            "messages": [{"role": "assistant", "content": json.dumps({"decision": decision})}]}


def test_decision_exposure_matches_the_audited_optimizer_order():
    decisions = ("finding", "no_finding", "abstain")
    chats = [_chat(f"case{i}", decisions[i % 3]) for i in range(19)]
    chats += [_chat("patch0", None, "patch"), _chat("e2plus-slot-0000", "abstain"), _chat("e2plus-slot-0001", "finding")]
    encoded = [EncodedExample(c["record_id"], [1, 2], [-100, 2], task=c["task"], prompt_tokens=1) for c in chats]
    for step in (1, 2, 3, 7):
        counts = step346.decision_exposure(chats, step, seed=1234, accumulation=16)
        by_task = Counter()
        for key, n in counts.items():
            by_task[key.rsplit("/", 1)[0]] += n
        assert dict(by_task) == {k: v["examples"] for k, v in training.exposure_at_step(encoded, step).items()}
    # 22 rows: Steps 1-2 are the first epoch (16 + a short 6-row tail), Step 3 is 16 rows of the second.
    assert sum(step346.decision_exposure(chats, 3, seed=1234, accumulation=16).values()) == 22 + 16

    tiny = SimpleNamespace(training=SimpleNamespace(seed=1234, micro_batch_size=1, gradient_accumulation_steps=16))
    views = {"control": SimpleNamespace(train=chats), "data": SimpleNamespace(train=chats)}
    audited = {str(s): training.exposure_at_step(encoded, s) for s in (200, 346)}
    receipt = {"plan": {"views": {arm: {"checkpoint_exposure": audited} for arm in views}}}
    historical = {"config": tiny, "base": SimpleNamespace(train=chats[:20])}
    result = step346.exposure(views, receipt, {"control": tiny, "data": tiny}, historical)
    assert set(result) == {"historical_e2_step200", "control_step200", "control_step346", "data_step200",
                           "data_step346", "method"}
    assert math.isclose(sum(result["control_step346"]["detection_decision_share"].values()), 1, abs_tol=2e-4)
    receipt["plan"]["views"]["data"]["checkpoint_exposure"]["346"]["extra_slot/detection"] = {"examples": 0}
    with pytest.raises(ValueError, match="CPU-audited"):
        step346.exposure(views, receipt, {"control": tiny, "data": tiny}, historical)


def _rows(values):
    return [{"case_id": f"c{i}", "expected": e, "logprob": {"finding": f, "no_finding": 0.0, "abstain": -10.0},
             "prefix_greedy": True, "greedy_in_decisions": True} for i, (e, f) in enumerate(values)]


def test_recall_decomposition_is_additive_and_separates_operating_point_from_ranking():
    positives, negatives = [3., 2., 1., -1.], [.5, -2., -3., -4.]

    def run(shift):
        rows = _rows([("finding", f - shift) for f in positives] + [("no_finding", f - shift) for f in negatives])
        recall, fpr = step346._rates(rows, 0.0)
        return {"rows": {"development": rows}, "calibration": {"bias": 0.0},
                "metrics": {"recall": recall, "false_positive_rate": fpr}}

    reference, shifted = run(0.0), run(1.5)
    result = step346.decomposition(reference, shifted)
    components = result["components"]
    assert result["total_generated_recall_delta"] == -.25 and result["matched_development_fpr"] == .25
    assert components == {"generation_and_parsing": 0.0, "operating_point": -.25, "ranking_at_matched_fpr": 0.0}
    assert result["largest_component"] == "operating_point"
    generated = {**shifted, "metrics": {"recall": .25, "false_positive_rate": 0.0}}
    assert step346.decomposition(reference, generated)["components"]["generation_and_parsing"] == -.25


def test_step346_cpu_report_rereads_step200_and_historical_e2_without_changing_them(bundle, tmp_path, monkeypatch):
    _, base, *_ = bundle
    monkeypatch.setattr(evaluation, "ROOT", tmp_path / "eval")
    digest, receipt = "e" * 64, _receipt()
    configs, first, last = {}, {}, {}
    for arm in step346.ARMS:
        configs[arm], data, _ = _checkpoint_fixture(training.config_for(arm), receipt, tmp_path, arm, base)
        _final_fixture(configs[arm], data)
        first[arm] = evaluation.candidate_checkpoint(configs[arm], data, receipt)
        last[arm] = evaluation.candidate_checkpoint(configs[arm], data, receipt, step=346)
    cohorts = {split: compare.read_cohort(base.verified_records, split) for split in compare.SPLIT_COUNTS}
    patches = g0.development_patches(cohorts["development"], base.verified_records.manifest)
    coding = g0.CodingV1()
    shared = {"tokenizer": {"stop_ids": [1, 2], "e2_decision_token_ids": {"finding": 10, "no_finding": 11, "abstain": 12}},
              "budget": {"hourly_usd": 1.861}, "readiness_sha256": digest, "runtime": evaluation.RUNTIME.as_dict(),
              "decoding": evaluation.GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS).as_dict(),
              "coding": {"count": len(coding.tasks), "contract_sha256": evaluation.coding_contract_sha256(coding.executor.describe()),
                         "tasks_sha256": evaluation.tasks_sha256(coding.tasks)}}
    primary_plan = {"mode": "primary", "version": evaluation.VERSION, "git": receipt["git"],
                    "arms": {arm: first[arm][1] for arm in configs}, **shared}

    class Backend(FixtureBackend):
        def set_abort_check(self, _):
            pass

    class Scorer:
        def __init__(self, backend, *, prompt_version):
            assert prompt_version == PROMPT_VERSION
            self.ids = shared["tokenizer"]["e2_decision_token_ids"]
            self.final = backend.adapter_info["training_run"]["checkpoint_step"] == 346

        def __call__(self, case):
            known = {"finding": -2., "no_finding": -1., "abstain": -3.}
            if case["expected_decision"] == "finding":
                known["finding"] = -.5
            if self.final:
                known["abstain"] = -.75
            return {"logprob": known, "greedy_token": max(known, key=known.get), "prefix_greedy": True}

    def code_run(suite, backend):
        backend.generate([{"role": "system", "content": "trusted mock coding task"}])
        return SimpleNamespace(as_dict=lambda: {
            "status": "completed", "tasks": len(suite.tasks), "passed": 0, "pass_rate": 0,
            "suite_sha256": shared["coding"]["tasks_sha256"], "contract_sha256": shared["coding"]["contract_sha256"],
            "details": {"tasks": {t["task_id"]: {"passed": False} for t in suite.tasks}}})

    monkeypatch.setattr(g0, "G0Backend", Backend)
    monkeypatch.setattr(scores, "HFDecisionScorer", Scorer)
    monkeypatch.setattr(type(coding), "run", code_run)
    audited = {arm: {"checkpoint_exposure": {}} for arm in configs}
    primary_root = evaluation.root_for("primary", digest)
    stop = StopController()
    runs = {arm: evaluation._evaluation_arm(primary_root, primary_plan, arm, configs[arm], first[arm][0], cohorts,
                                            patches, coding, stop, time.monotonic() + 100) for arm in configs}
    gate = evaluation.report(primary_plan, cohorts, runs, audited)
    put(primary_root / "plan.json", primary_plan)
    shareable = put(primary_root / "shareable.json", {"binding_sha256": canonical_sha256(primary_plan), "result": gate,
                                                      "result_sha256": canonical_sha256(gate)})
    frozen = {p: p.read_bytes() for p in primary_root.rglob("*") if p.is_file()}

    primary = step346.verified_primary(digest, cohorts, configs, primary_plan["arms"], audited)
    historical = step346.historical_e2(cohorts)
    plan = {**primary_plan, "version": step346.VERSION, "mode": step346.MODE, "training_git": receipt["git"],
            "arms": {arm: last[arm][1] for arm in configs}, "step200": {"packages_identical": True}}
    diagnostics = step346.report(plan, cohorts, primary, historical, {})
    assert diagnostics["status"] == "step200-diagnostics"
    assert list(diagnostics["checkpoints"]) == ["historical_e2_step200", "control_step200", "data_step200"]

    root = step346.root_for(digest)
    assert root != primary_root and root.parent.name == step346.MODE
    final_runs = {arm: evaluation._evaluation_arm(root, plan, arm, configs[arm], last[arm][0], cohorts, patches, coding,
                                                  stop, time.monotonic() + 100) for arm in configs}
    final = {arm: {**step346.read_arm(root, plan, arm, configs[arm], cohorts), "patch": final_runs[arm]["patch"]}
             for arm in configs}
    summary = step346.report(plan, cohorts, primary, historical, {}, final)
    json.dumps(summary, allow_nan=False)
    assert summary["status"] == "completed" and summary["classification"] == "exploratory"
    assert list(summary["checkpoints"]) == list(step346.CHECKPOINTS)
    assert "primary_gate_pass" not in summary
    assert summary["primary_endpoint"]["primary_gate_pass"] is gate["primary_gate_pass"] is False
    assert summary["primary_endpoint"]["gate_checks"] == gate["gate_checks"]
    assert not any(summary["authorizes"].values())
    assert set(summary["comparisons"]["versus_historical_e2_step200"]) == set(step346.CHECKPOINTS[1:])
    assert set(summary["comparisons"]["step346_versus_step200"]) == {"control", "data"}
    assert summary["checkpoints"]["control_step346"]["calibration"]["cap"] == evaluation.FPR_CAP
    for item in summary["control_recall_regression"]["decomposition_versus_historical_e2"].values():
        assert math.isclose(sum(item["components"].values()), item["total_generated_recall_delta"], abs_tol=3e-4)
    final_diag = summary["diagnostics"]["control_step346"]
    assert final_diag["abstention"]["development_scores"]["argmax"]["abstain_rate"] > 0
    assert set(final_diag["validation_threshold_sensitivity"]["by_validation_fpr_cap"]) == {
        f"{cap:.2f}" for cap in step346.VALIDATION_CAPS}
    assert {p: p.read_bytes() for p in primary_root.rglob("*") if p.is_file()} == frozen

    # A primary gate that does not reproduce from its verified artifacts is refused.
    tampered = {**gate, "primary_gate_pass": True}
    put(shareable, {"binding_sha256": canonical_sha256(primary_plan), "result": tampered,
                    "result_sha256": canonical_sha256(tampered)})
    with pytest.raises(ValueError, match="does not reproduce"):
        step346.verified_primary(digest, cohorts, configs, primary_plan["arms"], audited)
    shareable.write_bytes(frozen[shareable])
    # Step-346 artifacts are bound to their evaluation commit through the immutable plan.
    with pytest.raises(ValueError, match="does not bind"):
        step346.read_arm(root, {**plan, "git": {"commit": "f" * 40, "dirty": False}}, "control", configs["control"], cohorts)


def test_step346_approval_precedes_any_receipt_or_model_read(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(step346, "inputs", lambda *_: pytest.fail("unapproved evaluation read inputs"))
    monkeypatch.delenv(step346.APPROVAL, raising=False)
    monkeypatch.setenv("E2PLUS_EVAL_APPROVED", "1")  # the primary approval does not cover Step 346
    with pytest.raises(SystemExit) as exc:
        step346.main(["evaluate", "--readiness", str(tmp_path / "missing.json"), "--readiness-sha256", "a" * 64])
    assert exc.value.code == 2 and list(tmp_path.iterdir()) == []


def test_step346_requires_its_own_preflight_plan_and_supervised_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setenv(step346.APPROVAL, "1")
    monkeypatch.setattr(step346, "locked_budget", lambda *_: pytest.fail("budget opened without a plan"))
    digest = "d" * 64
    arguments = ["--readiness", str(tmp_path / "receipt.json"), "--readiness-sha256", digest]
    with pytest.raises(SystemExit) as exc:
        step346.main(["evaluate", *arguments])
    assert exc.value.code == 2
    root = step346.root_for(digest)
    put(root / "plan.json", {"readiness_sha256": digest, "budget": evaluation._limits(1.861, 2, 3.722)})
    with pytest.raises(SystemExit) as exc:
        step346.main(["evaluate", *arguments, "--max-hours", "3"])
    assert exc.value.code == 2 and not (root / "budget.json").exists()
    put(root / "budget.json", {"version": 1, "hourly_usd": 1.861, "attempts": [], "active": None})
    with pytest.raises(SystemExit) as exc:
        step346.main(["_worker", *arguments, "--seconds", "60", "--elapsed-before", "0"])
    assert exc.value.code == 2
    assert not (evaluation.root_for("primary", digest)).exists()
