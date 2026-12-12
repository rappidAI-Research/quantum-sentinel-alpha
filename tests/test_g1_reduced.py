import hashlib
import json
import math
import subprocess
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sentinel.eval import g1_compare as compare, g1_compatibility, g1_evaluate, g1_reduced as workflow, research, runner
from sentinel.eval.checkpoint import EvalCheckpoint, IncompatibleCheckpoint
from sentinel.eval.decision_scores import HFDecisionScorer, decision_token_ids
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE
from sentinel.eval.g1_backend import MatchedHFBackend
from sentinel.garden import g1_regions, supervision
from sentinel.train import reduced
from sentinel.train.data import GovernanceError, load_training_data
from tests.test_g1_review import pair
from tests.test_g1_compatibility import ChatStopTokenizer
from tests.test_g1_pipeline import DecodeTokenizer, ScriptedG1
from tests.train_fixtures import GardenWorkdir


@pytest.fixture
def verified(monkeypatch):
    garden = GardenWorkdir()
    try:
        old_fixed = next(r for r in garden.train if r["kind"] == "post_fix")
        old_finding = next(r for r in garden.train if r["kind"] == "vulnerable")
        fixed, finding = pair()
        for fixture, source in ((fixed, old_fixed), (finding, old_finding)):
            row = garden.copy_record(source, record_id=fixture["record_id"], pair_id="test-reduced-delete")
            row["input"]["file"] = "adjust.py"
            row["input"]["code"] = fixture["input"]["code"]
            row["provenance"]["content_sha256"] = hashlib.sha256(row["input"]["code"].encode()).hexdigest()
            row["target"].update(fixture["target"])
            garden.train.append(row)
        garden.train.append(garden.copy_record(old_fixed, record_id="orphan", pair_id=None))
        garden.write()

        def loader(path, **kwargs):
            return load_training_data(path, approvals=garden.approvals, **kwargs)

        base = loader(garden.config_path, tasks=("detection", "patch"), retain_records=True)
        monkeypatch.setattr(reduced, "GARDEN", garden.config_path)
        monkeypatch.setattr(reduced, "load_training_data", loader)
        monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", base.sha256)
        monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", base.verified_records.manifest_sha256)
        monkeypatch.setattr(reduced, "UNRESOLVED", {
            "deletion-only or no visible changed lines": 1, "no approved vulnerable sibling": 1,
        })
        expected = {"train": dict(Counter(e["task"] for e in base.train if e["record_id"] not in {"fixed", "sibling", "orphan"})),
                    "validation": base.examples_by_task["validation"]}
        monkeypatch.setattr(reduced, "COUNTS", expected)
        yield garden, base
    finally:
        garden.cleanup()


def test_all_four_configs_equal_originals_except_cohort_and_identity():
    for seed in reduced.SEEDS:
        for arm in ("e2", "g1"):
            new = reduced.config_for(arm, seed).as_dict()
            original = compare.config_for(seed, legacy=arm == "e2").as_dict()
            assert new["data"].pop("cohort") == compare.contract.REDUCED_COHORT
            for key in ("run_name", "output_dir"):
                assert new.pop(key) != original.pop(key)
            assert new == original
    count = sum(reduced.COUNTS["train"].values())
    assert count == 2707 and reduced.SCHEDULE == {"steps_per_epoch": math.ceil(count / 16), "total_steps": 340}


def test_pair_closure_and_task_order_are_matched_without_touching_exports(verified, tmp_path):
    garden, base = verified
    originals = [garden.workdir / "train.jsonl", garden.workdir / "validation.jsonl", garden.committed / "manifest.jsonl"]
    before = [path.read_bytes() for path in originals]
    control, document = reduced.build_cohort(base)
    assert reduced.build_cohort(base) == (control, document)
    by_id = {row["record_id"]: row for row in document["exclusions"]}
    assert set(by_id) == {"fixed", "sibling", "orphan"}
    assert by_id["sibling"]["trigger_record_id"] == "fixed"
    assert by_id["sibling"]["reason"] == "paired_with_excluded_negative"
    assert {row["task"] for row in by_id["sibling"]["removed_samples"]} == {"detection", "patch"}
    assert all(len(entry["input_sha256"]) == len(entry["target_sha256"]) == 64 for entry in by_id.values())
    path = tmp_path / "exclusions.json"
    workflow.write_once(path, document)
    e2, g1 = reduced.load_matched_views(path)
    assert e2 == control and e2.sha256 != g1.sha256 and e2.cohort == g1.cohort
    assert g1.supervision_layer["reviewed_records"] == 0
    assert e2.validation == base.validation and e2.verified_records.validation == g1.verified_records.validation
    assert e2.pairs == g1.pairs and not (set(by_id) & set(e2.record_ids))
    for standard, region in zip(e2.train + e2.validation, g1.train + g1.validation, strict=True):
        assert (standard["record_id"], standard["task"]) == (region["record_id"], region["task"])
        if standard["task"] == "patch":
            assert standard == region
        else:
            answer = json.loads(region["messages"][-1]["content"])
            assert answer.pop("region")
            assert answer == json.loads(standard["messages"][-1]["content"])
    assert [path.read_bytes() for path in originals] == before
    garden.approvals.clear()
    with pytest.raises(GovernanceError, match="governance"):
        reduced.load_matched_views(path)


def test_freeze_fails_on_stale_hash_wrong_reasons_and_tampered_manifest(verified, monkeypatch, tmp_path):
    _, base = verified
    with pytest.raises(GovernanceError, match="complete verified"):
        reduced.build_cohort(replace(base, sha256="0" * 64))
    _, document = reduced.build_cohort(base)
    path = tmp_path / "exclusions.json"
    workflow.write_once(path, document)
    wrong = {**document, "exclusions": document["exclusions"][1:]}
    with pytest.raises(ValueError, match="different frozen artifact"):
        workflow.write_once(path, wrong)
    path.write_text(json.dumps(wrong))
    with pytest.raises(GovernanceError, match="frozen reduced-cohort"):
        reduced.load_matched_views(path)
    monkeypatch.setattr(reduced, "UNRESOLVED", {})
    with pytest.raises(GovernanceError, match="region audit differs"):
        reduced.build_cohort(base)


def test_cpu_preflight_freezes_both_training_views_without_historical_references(verified, monkeypatch, tmp_path):
    garden, base = verified
    monkeypatch.setattr(workflow, "load_frozen_audit_data", lambda: (base, base.verified_records))
    monkeypatch.setattr(reduced, "MANIFEST", tmp_path / "exclusions.json")
    monkeypatch.setattr(reduced, "READINESS", tmp_path / "readiness.json")
    monkeypatch.setattr(reduced, "ROOT", tmp_path)
    monkeypatch.setattr(compare, "WORK", garden.workdir)
    monkeypatch.setattr(compare, "SPLIT_COUNTS", {"validation": (len(base.verified_records.validation), 1)})
    tokenizer = DecodeTokenizer()
    monkeypatch.setattr(g1_compatibility, "load_tokenizer", lambda _: (
        tokenizer, {"revision": reduced.config_for("g1", 1234).revision, "context_tokens": 8192, "stop_ids": [2, 1],
                    "e2_decision_token_ids": decision_token_ids(tokenizer)},
    ))
    monkeypatch.setattr(g1_compatibility, "audit_host", lambda: (
        {"packages": {name: "fixture" for name in g1_compatibility.REQUIRED_PACKAGES},
         "foundation_revision": reduced.config_for("g1", 1234).revision, "cached_file_count": 10}, [],
    ))
    monkeypatch.setattr(compare, "reference_documents", lambda *args: pytest.fail("used historical references"))
    workflow.preflight(None)
    e2, g1 = reduced.load_matched_views(reduced.MANIFEST)
    receipt = compare.check_receipt(reduced.READINESS, e2)
    assert compare.check_receipt(reduced.READINESS, g1) == receipt
    assert receipt["checkpoint_step"] == 200 and receipt["optimizer_schedule"] == reduced.SCHEDULE
    assert receipt["arm_data_sha256"] == {"e2": e2.sha256, "g1": g1.sha256}
    assert receipt["token_audit"] == json.loads((tmp_path / "compatibility.json").read_text())
    bound = compare.bind_readiness(g1, receipt)
    assert bound.region_budget == compare.generation_for(receipt).region_first_budget
    assert bound.readiness_sha256 == compare.canonical_sha256(receipt)
    assert receipt["training_cohort"]["exclusion_manifest_sha256"] == supervision.canonical_sha256(json.loads(reduced.MANIFEST.read_text()))
    with pytest.raises(ValueError, match="training view differs"):
        compare.check_receipt(reduced.READINESS, replace(g1, sha256="0" * 64))
    tampered = json.loads(reduced.READINESS.read_text())
    tampered["token_audit"]["generation_budget"]["region_tokens"] += 32
    reduced.READINESS.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="frozen G1 phase budget"):
        compare.check_receipt(reduced.READINESS, g1)

    failed_readiness = tmp_path / "failed-readiness.json"
    monkeypatch.setattr(reduced, "READINESS", failed_readiness)
    monkeypatch.setattr(g1_compatibility, "audit_host", lambda: ({"packages": {}}, ["fixture host blocker"]))
    with pytest.raises(ValueError, match="passing pinned CPU compatibility audit"):
        workflow.preflight(None)
    failed_report = json.loads((tmp_path / "compatibility.json").read_text())
    assert "fixture host blocker" in failed_report["blockers"] and failed_report["generation_budget"] is not None
    assert not failed_readiness.exists()


@pytest.mark.parametrize("step", compare.REDUCED_STEPS)
def test_reduced_control_scores_and_checks_frozen_tokens_and_step(verified, monkeypatch, tmp_path, step):
    garden, base = verified
    control, _ = reduced.build_cohort(base)
    monkeypatch.setattr(compare, "WORK", garden.workdir)
    monkeypatch.setitem(compare.SPLIT_COUNTS, "validation", (len(base.verified_records.validation), 1))
    monkeypatch.setattr(reduced, "ROOT", tmp_path)
    seed = 1234
    cohort = compare.read_cohort(control.verified_records, "validation")
    tokenizer = ChatStopTokenizer()
    ids = decision_token_ids(tokenizer)
    proof = {"stop_ids": [2, 1], "e2_decision_token_ids": ids}
    receipt = {"token_audit": {"tokenizer": proof}}
    cfg = reduced.config_for("e2", seed)
    adapter = tmp_path / "train" / cfg.run_name / f"checkpoints/step-{step:06d}/adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": cfg.model_id, "revision": cfg.revision}))
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    weights = hashlib.sha256(b"fixture").hexdigest()

    def pinned(seed, data, *, legacy, step):
        assert legacy and adapter.parent.name == f"step-{step:06d}"
        return adapter, {"weights_sha256": weights, "base_revision": cfg.revision}

    monkeypatch.setattr(compare, "_pinned_checkpoint", pinned)
    path = compare.reduced_reference_path(seed, cohort.name, step)
    with pytest.raises(FileNotFoundError):
        compare.reduced_reference(seed, cohort, control, receipt, step)

    def load(backend):
        backend._tokenizer = tokenizer
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2, forced_eos_token_id=None, pad_token_id=0),
                                config=SimpleNamespace(get_text_config=lambda **kwargs: SimpleNamespace(eos_token_id=1)))
        backend._configure_generation(model)

    def describe(backend):
        return {"resolved_revision": cfg.revision, "loaded_dtype": "bfloat16", "adapter_verification": {"ok": True},
                "effective_generation_config": {"eos_token_id": backend._generation_config.eos_token_id}}

    def live(backend, environment):
        assert backend._generation_config.eos_token_id == proof["stop_ids"]

    monkeypatch.setattr(research, "host_ready", lambda: None)
    monkeypatch.setattr(research, "live_readiness", live)
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "d" * 40, "dirty": False})
    monkeypatch.setattr(MatchedHFBackend, "load", load)
    monkeypatch.setattr(MatchedHFBackend, "describe", describe)
    monkeypatch.setattr(HFDecisionScorer, "__call__", lambda self, case: {
        "logprob": {"finding": -2., "no_finding": -3., "abstain": -4.}, "greedy_token": "finding",
    })
    workflow.score_control(seed, cohort, control, receipt, step)
    original = path.read_bytes()
    doc = json.loads(original)
    assert doc["matched"]["checkpoint_step"] == step
    assert compare.reduced_reference(seed, cohort, control, receipt, step)["rows"] == doc["rows"]
    workflow.score_control(seed, cohort, control, receipt, step)  # Completed output is verified and reused.
    assert path.read_bytes() == original

    path.write_text(json.dumps({**doc, "matched": {**doc["matched"], "checkpoint_step": -1}}))
    with pytest.raises(ValueError, match="frozen matched E2 score provenance"):
        compare.reduced_reference(seed, cohort, control, receipt, step)
    path.write_bytes(original)
    with pytest.raises(ValueError, match="frozen matched E2 score provenance"):
        compare.reduced_reference(seed, cohort, control, {**receipt, "different": True}, step)
    path.write_text(json.dumps({**doc, "decision_token_ids": {**ids, "finding": 42}}))
    with pytest.raises(ValueError, match="frozen E2 decision token IDs"):
        compare.reduced_reference(seed, cohort, control, receipt, step)
    doc["backend"]["effective_generation_config"]["eos_token_id"] = [2]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="effective stop token IDs differ"):
        compare.reduced_reference(seed, cohort, control, receipt, step)


@pytest.mark.parametrize("step", compare.REDUCED_STEPS)
def test_reduced_checkpoint_binds_completed_schedule_and_adapter_metadata(verified, monkeypatch, tmp_path, step):
    from sentinel.train.trainer import _file_digests, checkpoint_provenance

    _, base = verified
    data, _ = reduced.build_cohort(base)
    data = replace(data, readiness_sha256="b" * 64, region_budget=compare.contract.GenerationBudget(256, 512, 8192))
    cfg = replace(reduced.config_for("e2", 2), output_dir=tmp_path)
    monkeypatch.setattr(compare, "config_for", lambda seed, **kwargs: cfg)
    run = {"status": "completed", "seed": 2, "config": {"sha256": cfg.sha256},
           "data": {"sha256": data.sha256, "cohort": data.cohort, "readiness_sha256": data.readiness_sha256},
           "schedule": reduced.SCHEDULE, "state": {"step": 340}}
    checkpoint = tmp_path / f"checkpoints/step-{step:06d}"
    adapter = checkpoint / "adapter"
    adapter.mkdir(parents=True)
    (tmp_path / "run.json").write_text(json.dumps(run))
    (checkpoint / "state.json").write_text(json.dumps({"step": step}))
    (checkpoint / "provenance.json").write_text(json.dumps(checkpoint_provenance(cfg, data)))
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": cfg.model_id, "revision": cfg.revision}))
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    metadata = {"cohort": data.cohort, "data_sha256": data.sha256, "prompt_version": compare.PROMPT_VERSION,
                "readiness_sha256": data.readiness_sha256}
    (adapter / "training_run.json").write_text(json.dumps(metadata))
    (checkpoint / "checksums.json").write_text(json.dumps(_file_digests(checkpoint)))
    assert compare._pinned_checkpoint(2, data, legacy=True, step=step)[0] == adapter
    with pytest.raises(ValueError, match="readiness or completed"):
        compare._pinned_checkpoint(2, replace(data, readiness_sha256="z" * 64), legacy=True, step=step)
    (adapter / "training_run.json").write_text(json.dumps({**metadata, "prompt_version": compare.contract.PROMPT_VERSION}))
    with pytest.raises(RuntimeError, match="modified after it was written"):
        compare._pinned_checkpoint(2, data, legacy=True, step=step)
    (checkpoint / "checksums.json").write_text(json.dumps(_file_digests(checkpoint)))
    with pytest.raises(ValueError, match="adapter metadata"):
        compare._pinned_checkpoint(2, data, legacy=True, step=step)
    (tmp_path / "run.json").write_text(json.dumps({**run, "state": {"step": 200}}))
    with pytest.raises(ValueError, match="completed optimizer schedule"):
        compare._pinned_checkpoint(2, data, legacy=True, step=step)


def test_exploratory_generation_has_its_own_receipt_bound_artifact_and_resume(verified, monkeypatch, tmp_path):
    from sentinel.train.data import _apply_regions

    garden, base = verified
    control, _ = reduced.build_cohort(base)
    data = _apply_regions(control, control.verified_records, None)
    monkeypatch.setattr(compare, "WORK", garden.workdir)
    monkeypatch.setitem(compare.SPLIT_COUNTS, "validation", (len(base.verified_records.validation), 1))
    monkeypatch.setattr(reduced, "ROOT", tmp_path)
    seed, step = 1234, compare.EXPLORATORY_STEP
    cohort = compare.read_cohort(data.verified_records, "validation")
    receipt = {"protocol": compare.REDUCED_PROTOCOL, "checkpoint_step": compare.STEP,
               "cohorts": {"validation": {"source_sha256": cohort.source_sha256, "cases_sha256": runner.case_set_sha256(cohort.cases)}},
               "token_audit": {
                   "tokenizer": {"stop_ids": [2, 1]},
                   "generation_budget": {"region_tokens": 256, "answer_tokens": 512, "context_tokens": 8192},
                   "arms": {"g1": {"train": {"decision_token_ids": decision_token_ids(ChatStopTokenizer()),
                                             "encoding_sha256": "1" * 64}}},
               }}
    readiness = tmp_path / "readiness.json"
    readiness.write_text(json.dumps(receipt))
    data = compare.bind_readiness(data, receipt)
    cfg = reduced.config_for("g1", seed)

    def adapter_for(checkpoint_step):
        return cfg.output_dir / f"checkpoints/step-{checkpoint_step:06d}/adapter"

    def pinned(seed, data, *, step):
        return adapter_for(step), ScriptedG1.adapter_info

    def backend(model_id, revision, runtime, settings, *, adapter):
        scripted = ScriptedG1()
        scripted.adapter_info = {**scripted.adapter_info, "path": str(adapter), "base_revision": revision}
        facts = {**scripted.describe(), "resolved_revision": revision, "effective_generation_config": {"eos_token_id": [2, 1]},
                 "foundation_parameter_dtypes": {"bfloat16": 100},
                 "adapter_verification": {"ok": True, "expected_tensors": 2, "loaded_tensors": 2,
                                          "expected_parameters": 4, "loaded_parameters": 4}}
        scripted.describe = lambda: facts

        def verify_bound_tokens():
            assert scripted.expected_stop_ids == [2, 1]
            assert scripted.expected_decision_ids == receipt["token_audit"]["arms"]["g1"]["train"]["decision_token_ids"]

        scripted.load = verify_bound_tokens
        return scripted

    def check_receipt(path, candidate):
        assert path == readiness
        return json.loads(path.read_bytes())

    monkeypatch.setenv("G1_GPU_APPROVED", "1")
    monkeypatch.setattr(compare, "load_data", lambda *args, **kwargs: data)
    monkeypatch.setattr(compare, "check_receipt", check_receipt)
    monkeypatch.setattr(compare, "_pinned_checkpoint", pinned)
    monkeypatch.setattr(g1_evaluate, "G1Backend", backend)
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "d" * 40, "dirty": False})
    monkeypatch.setattr(g1_evaluate, "git_state", runner.git_state)

    def evaluate_at(checkpoint_step, *params, expected_exit=0):
        monkeypatch.setattr(g1_evaluate.sys, "argv", ["g1_evaluate", str(seed), "validation", "--cohort-manifest",
                                                     str(tmp_path / "exclusions.json"), "--step", str(checkpoint_step), *params])
        assert g1_evaluate.main() == expected_exit
        return compare.evaluation_output(True, checkpoint_step) / f"seed{seed}-validation.json"

    primary = evaluate_at(compare.STEP)
    saved_primary = primary.read_bytes()
    stopped = evaluate_at(step, "--max-generated-tokens", "10", expected_exit=INCOMPLETE_EXIT_CODE)
    assert not stopped.exists()
    exploratory = evaluate_at(step)
    assert primary.parent == tmp_path and exploratory.parent == tmp_path / "exploratory-step-000340"
    assert primary.read_bytes() == saved_primary and json.loads(readiness.read_bytes()) == receipt
    run = compare.model_run(exploratory, cohort, seed, data, receipt, step=step)
    assert run["execution"]["fingerprint"]["g1"]["protocol"] == compare.EXPLORATORY_PROTOCOL
    assert run["execution"]["fingerprint"]["g1"]["checkpoint_step"] == step
    assert run["execution"]["resumed_cases"] == 1
    with pytest.raises(ValueError, match="not a compatible"):
        compare.model_run(primary, cohort, seed, data, receipt, step=step)
    with pytest.raises(ValueError, match="not a compatible"):
        compare.model_run(exploratory, cohort, seed, data, receipt)

    checkpoint = EvalCheckpoint(exploratory.with_suffix(".json.checkpoint"))
    with pytest.raises(IncompatibleCheckpoint, match="different settings"):
        checkpoint.open(json.loads(saved_primary)["execution"]["fingerprint"], cohort.cases, runner.git_state())
    saved_exploratory = exploratory.read_bytes()
    assert evaluate_at(step) == exploratory and exploratory.read_bytes() == saved_exploratory

    summary = compare.exploratory_report(seed, data, {"validation": cohort},
                                         {"validation": {"metrics": {"scored": len(cohort.cases)}, "sha256": "a" * 64}}, receipt)
    assert summary["checkpoint_step"] == step and "both_seeds_meet_preregistered_thresholds" not in summary
    assert summary["splits"]["validation"]["g1_scores"]["coverage"] == 1
    run["runtime"]["effective_generation_config"]["eos_token_id"] = [2]
    runner.write_artifact(exploratory, run)
    with pytest.raises(ValueError, match="effective stop token IDs differ"):
        compare.model_run(exploratory, cohort, seed, data, receipt, step=step)


def test_reduced_shell_preflight_is_cpu_only_and_training_needs_approval():
    script = reduced.PROJECT_ROOT / "scripts/dso1_gpu.sh"
    cmd = ["bash", str(script), "g1", "reduced"]
    result = subprocess.run([*cmd, "preflight"], env={"DRY_RUN": "1", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=True)
    assert "sentinel.eval.g1_reduced preflight" in result.stderr
    refused = subprocess.run([*cmd, "train", "e2", "1234"], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert refused.returncode == 2 and "separate owner approval" in refused.stderr
    steps = (["score", "1234", "validation", "--step", "340"], ["evaluate", "1234", "validation", "--step", "340"],
             ["exploratory-report", "1234"])
    for args in steps:
        result = subprocess.run([*cmd, *args], env={"DRY_RUN": "1", "PATH": "/usr/bin:/bin"},
                                capture_output=True, text=True, check=True)
        # Both score and report forward the stage to Python. The G1 generator takes only the stage's arguments.
        assert " ".join(args[1:] if args[0] == "evaluate" else args) in result.stderr
