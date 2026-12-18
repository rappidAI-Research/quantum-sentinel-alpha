"""G0 contract, real governance and historical artifact formats, without loading model weights."""
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sentinel.eval import decision_scores as scores, g0 as workflow, g1_compare as compare, g1_compatibility, runner
from sentinel.eval.backends import GenerationResult, GenerationSettings, RuntimeSettings, describe_adapter, package_versions
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.io import write_jsonl
from sentinel.eval.parse import parse_model_output
from sentinel.eval.prompt import G0_PROMPT_VERSION, PROMPT_VERSION
from sentinel.garden import g1_regions, render, supervision
from sentinel.garden.pipeline import manifest_row
from sentinel.train import g0, reduced, trainer
from sentinel.train.config import E2_CONFIG, G0_CONFIG, G0_LAYER, ConfigError, load_train_config
from sentinel.train.data import GovernanceError, encode_all, encoding_sha256, load_training_data
from tests.test_dso2_archive import put
from tests.test_dso2_p2 import original_e2, historical_to1_layout  # noqa: F401
from tests.test_eval_execution import Scripted
from tests.test_g1_reduced import verified  # noqa: F401
from tests.train_fixtures import _records


def test_config_has_exact_e2_hyperparameters_and_fresh_destination():
    cfg, e2 = load_train_config(G0_CONFIG), load_train_config(E2_CONFIG)
    assert replace(cfg.data, supervision_layer=None) == e2.data
    assert (cfg.lora, cfg.training, cfg.quantization, cfg.objective, cfg.init_adapter) == (
        e2.lora, e2.training, e2.quantization, e2.objective, None)
    assert cfg.output_dir != e2.output_dir
    assert cfg.objective.normalization == "legacy"
    assert cfg.training.seed == 1234
    assert g0.COUNTS == {"train": {"detection": 2024, "patch": 734}, "validation": {"detection": 146, "patch": 58}}
    assert sha_for_committed_v6_manifest() == g0.BASE_MANIFEST_SHA256


def sha_for_committed_v6_manifest():
    from hashlib import sha256
    from sentinel.garden.pipeline import load_config
    return sha256((load_config(compare.GARDEN).committed_dir / "manifest.jsonl").read_bytes()).hexdigest()


@pytest.mark.parametrize("section,key,value", [
    ("training", "seed", 2), ("training", "learning_rate", 0.00005), ("training", "num_epochs", 2.0),
    ("objective", "decision_token_weight", 1.0), ("data", "train_fraction", 0.5),
    ("data", "semantic_arm", "candidate"), ("lora", "target_modules", ".*"),
    (None, "output_dir", "runs/train/old-run"), (None, "foundation", "configs/model/nonexistent.yaml"),
])
def test_intervention_rejects_configuration_drift(tmp_path, section, key, value):
    cfg = yaml.safe_load(G0_CONFIG.read_text())
    (cfg[section] if section else cfg)[key] = value
    path = tmp_path / "altered.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises((ConfigError, FileNotFoundError)):
        load_train_config(path)


@pytest.mark.parametrize("reply,valid", [
    ('{"decision":"finding","cwe":"CWE-89","start_line":1,"end_line":2}', True),
    ('{"decision":"no_finding"}', True), ('{"decision":"abstain"}', True),
    ('{"decision":"finding","cwe":"CWE-89","start_line":1}', False),
    ('{"decision":"finding","cwe":"CWE-89","start_line":1,"end_line":3}', False),
    ('{"decision":"finding","cwe":"CWE-89","start_line":true,"end_line":2}', False),
    ('{"decision":"no_finding","evidence":null}', False),
    ('{"decision":"abstain","decision":"no_finding"}', False),
    ('<think>unfinished {"decision":"no_finding"}', False),
    ('{"decision":"finding","cwe":"CWE-89","start_line":1,"end_line":2,"evidence":"old"}', False),
])
def test_only_g0_changes_the_output_contract(reply, valid):
    case = {"case_id": "test", "code": "line one\nline two"}
    result = parse_model_output(reply, case, evidence_ablated=True)
    assert (result.error is None) is valid
    assert result.evidence is None
    if "finding\",\"cwe" in reply and valid:
        assert parse_model_output(reply, case).prediction["decision"] == "invalid"
    if '"evidence":"old"' in reply:
        assert parse_model_output(reply, case).prediction["decision"] == "finding"


class FixtureBackend(Scripted):
    def __init__(self, cfg, adapter, runtime, generation, tokens, effective_stops):
        super().__init__()
        self.cfg, self.model_id, self.revision = cfg, cfg.model_id, cfg.revision
        self.adapter_info = describe_adapter(adapter, cfg.model_id, cfg.revision)
        self.runtime, self.generation, self.effective_stops = runtime, generation, effective_stops
        self.loaded = False
        self._model = None

    def _configure_generation(self, model):
        pass

    def describe(self):
        return {**super().describe(), "resolved_revision": self.revision,
                "inference_cache": {"enabled": self.runtime.kv_cache == "on"},
                "effective_generation_config": {"eos_token_id": self.effective_stops},
                "adapter_verification": {"ok": True, "expected_tensors": 2, "loaded_tensors": 2,
                                         "expected_parameters": 32, "loaded_parameters": 32},
                "foundation_parameter_dtypes": {"bfloat16": 100}}

    def generate(self, messages):
        from sentinel.eval.patch import PATCH_SYSTEM_PROMPT
        if messages[0]["content"] == PATCH_SYSTEM_PROMPT:
            return GenerationResult("not a diff", 3, 10, True)
        self.calls += 1
        body = {"decision": "finding", "cwe": "CWE-89", "start_line": 1, "end_line": 1}
        if self.adapter_info["training_run"]["prompt_version"] == PROMPT_VERSION:
            body["evidence"] = "synthetic fixture"
        return GenerationResult(json.dumps(body), 20, 10, True)


@pytest.fixture
def bundle(original_e2, tmp_path, monkeypatch):
    old = original_e2
    garden, e2 = old["garden"], old["cfg"]
    records = _records("example/g0-dev", "GHSA-8888-9999-2222", "development")
    for collection, name in ((garden.validation, "validation"), (records, "development")):
        negative = next(r for r in collection if r["target"]["decision"] == "no_finding")
        collection.append(garden.copy_record(negative, record_id=f"synthetic-{name}-unpaired", pair_id=None))
    for record in records:
        record["evaluation_role"] = "development"
    pairs = supervision.pairs_by_id(records)
    garden.extra_manifest = [manifest_row(row, pairs) for row in records]
    garden.write()
    directory = garden.workdir / "development"
    write_jsonl(directory / "records.jsonl", records)
    write_jsonl(directory / "dev.eval_cases.jsonl", [{**render.to_eval_case(r), "source_kind": "development"} for r in records])
    write_jsonl(directory / "dev.patch_cases.jsonl", supervision.patch_cases(records))
    base = reduced.load_training_data(garden.config_path, tasks=("detection", "patch"), retain_records=True)
    monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", base.sha256)
    monkeypatch.setattr(compare, "SPLIT_COUNTS", {"validation": (len(garden.validation), 1), "development": (len(records), 1)})
    monkeypatch.setattr(g0, "BASE_DATA_SHA256", base.sha256)
    monkeypatch.setattr(g0, "BASE_MANIFEST_SHA256", base.verified_records.manifest_sha256)
    monkeypatch.setattr(g0, "COUNTS", base.examples_by_task)
    monkeypatch.setattr(g0, "OUTPUT", tmp_path / "g0")
    config = replace(load_train_config(G0_CONFIG), output_dir=tmp_path / "training-g0")
    monkeypatch.setattr(workflow, "load_train_config", lambda path: e2 if path == E2_CONFIG else config)
    monkeypatch.setattr(g0, "load_train_config", lambda _: config)
    monkeypatch.setattr(runner, "git_state", lambda: old["git"])
    monkeypatch.setattr(g1_compatibility, "audit_host", lambda: ({"packages": package_versions()}, []))
    monkeypatch.setattr(workflow.CodingV1, "preflight", lambda _: None)
    old_run = json.loads((e2.output_dir / "run.json").read_text())
    old_run["data"]["sha256"] = base.sha256
    put(e2.output_dir / "run.json", old_run)
    provenance = trainer.checkpoint_provenance(e2, base)
    put(old["checkpoint"] / "provenance.json", provenance)
    put(old["adapter"] / "training_run.json", {**provenance, "prompt_version": PROMPT_VERSION})
    put(old["checkpoint"] / "checksums.json", trainer._file_digests(old["checkpoint"]))
    validation = compare.read_cohort(base.verified_records, "validation")
    raw = json.loads(old["raw_path"].read_text())
    raw["rows"] = scores.score_rows(validation.cases, lambda _: {
        "logprob": {"finding": -2., "no_finding": -1., "abstain": -3.}, "greedy_token": "no_finding"})
    raw["summary"] = scores.summarize(raw["rows"])
    raw["cases"].update(sha256=validation.source_sha256, count=len(validation.cases))
    put(old["raw_path"], raw)
    cal = scores.calibration_document(raw, .15)
    cal["scores"] = {"path": str(old["raw_path"]), "sha256": workflow.archive.digest(old["raw_path"])}
    put(old["cal_path"], cal)
    historical_to1_layout(old)
    dev = compare.read_cohort(base.verified_records, "development")
    raw_dev = json.loads(old["raw_path"].read_text())
    raw_dev["rows"] = scores.score_rows(dev.cases, lambda _: {
        "logprob": {"finding": -2., "no_finding": -1., "abstain": -3.}, "greedy_token": "no_finding"})
    for row in raw_dev["rows"]:
        del row["source"]
    raw_dev["summary"] = scores.summarize(raw_dev["rows"])
    del raw_dev["summary"]["by_source"]
    raw_dev["cases"] = {"path": str(dev.path), "sha256": dev.source_sha256, "count": len(dev.cases), "kind": "development"}
    put(compare.reference_file(1234, "development", e2.run_name), raw_dev)
    cal = json.loads(old["cal_path"].read_text())
    calibration = {key: cal[key] for key in ("calibration_version", "bias", "max_fpr", "cases")}
    calibration.update(path=str(old["cal_path"]), sha256=workflow.archive.digest(old["cal_path"]))
    runtime = RuntimeSettings(kv_cache="off")
    generation = GenerationSettings(finding_logit_bias=cal["bias"])
    backend = FixtureBackend(e2, old["adapter"], runtime, generation, old["proof"], old["proof"]["stop_ids"][:1])
    doc = runner.run_quickeval(dev.cases, backend, model_id=e2.model_id, revision=e2.revision, generation=generation,
                              runtime=runtime, cases_path=str(dev.path), calibration=calibration)
    # Original TO1 writer: pre-inference-cache run, no execution fingerprint.
    del doc["execution"], doc["runtime"]["inference_cache"], doc["runtime"]["kv_cache"]
    output = old["raw_path"].parent.parent / "runs" / f"{e2.run_name}__step-000200-calibrated.json"
    put(output, doc)
    return old, base, config, dev, output


def test_governed_ablation_preserves_every_task_and_original_bytes(bundle):
    old, base, _, _, _ = bundle
    garden = old["garden"]
    before = {p: p.read_bytes() for p in garden.root.rglob("*") if p.is_file()}
    candidate = load_training_data(garden.config_path, approvals=garden.approvals, tasks=("detection", "patch"),
                                   supervision_layer=G0_LAYER)
    assert candidate.sha256 != base.sha256
    assert candidate.record_ids == base.record_ids and candidate.pairs == base.pairs
    assert candidate.supervision_layer["base_data_sha256"] == base.sha256
    for a, b in zip(base.train + base.validation, candidate.train + candidate.validation, strict=True):
        if a["task"] == "patch":
            assert a == b
        else:
            raw = json.loads(a["messages"][-1]["content"])
            del raw["evidence"]
            assert json.loads(b["messages"][-1]["content"]) == raw
            assert a["messages"][1] == b["messages"][1]
    assert all(p.read_bytes() == value for p, value in before.items())
    with pytest.raises(GovernanceError):
        load_training_data(garden.config_path, approvals={}, tasks=("detection", "patch"), supervision_layer=G0_LAYER)
    with pytest.raises(GovernanceError):
        g0.derive(replace(base, sha256="0" * 64))


@pytest.mark.parametrize("actual_tokenizer", [False, True])
def test_cpu_preflight_uses_old_formats_and_exact_token_boundaries(bundle, monkeypatch, actual_tokenizer):
    old, base, cfg, _, ref = bundle
    tokenizer, proof = old["tokenizer"], old["proof"]
    if actual_tokenizer:
        directory = os.environ.get("SENTINEL_FOUNDATION_DIR")
        if directory is None:
            pytest.skip("pinned tokenizer assets unavailable; required by inference-cpu CI")
        # The fixture has historical IDs for its synthetic vocabulary. Use the
        # real pinned tokenizer for the train and inference preflight checks.
        original_loader = _REAL_TOKENIZER_LOADER
        tokenizer, proof = original_loader(Path(directory), offline=True)
        work = workflow.inputs()
        audit = workflow.audit_inference(tokenizer, proof, work)
        assert audit["development"][G0_PROMPT_VERSION] < audit["development"][PROMPT_VERSION]
    else:
        frozen = {p: p.read_bytes() for p in (ref, old["raw_path"], old["cal_path"])}
        workflow.preflight(None)
        workflow.preflight(None)  # deterministic receipt reuse
        assert all(p.read_bytes() == value for p, value in frozen.items())
        bound, receipt = g0.readiness(cfg, g0.derive(base))
        assert bound.readiness_sha256 == canonical_sha256(receipt)
        with pytest.raises(GovernanceError, match="exact committed"):
            g0.readiness(replace(cfg, training=replace(cfg.training, seed=2)), bound)
    data = g0.derive(base)
    audit = g0.audit_tokens(cfg, base, data, tokenizer, proof)
    for split in ("train", "validation"):
        encoded, dropped = encode_all(tokenizer, getattr(data, split), cfg.data.max_seq_len, cfg.data.end_of_turn)
        assert not dropped and audit[split]["encoding_sha256"] == encoding_sha256(encoded)
        assert all(s["g0_mean_share"] > s["e2_mean_share"] for s in audit[split]["decision_weight"].values())
        patch_info = audit[split]["tasks"]["patch"]
        assert patch_info["g0_max_sequence_tokens"] == patch_info["e2_max_sequence_tokens"]


_REAL_TOKENIZER_LOADER = g1_compatibility.load_tokenizer


@pytest.mark.parametrize("problem", ["reference_calibration", "dev_patches", "protected_symlink"])
def test_preflight_refuses_incompatible_or_protected_evaluation_before_model_work(bundle, problem):
    old, _, _, dev, generation = bundle
    if problem == "reference_calibration":
        doc = json.loads(generation.read_text())
        doc["calibration"]["sha256"] = "0" * 64
        put(generation, doc)
    else:
        path = dev.path.parent / "dev.patch_cases.jsonl"
        if problem == "dev_patches":
            path.write_text("")
        else:
            target = dev.path.parent / "final_test.patch_cases.jsonl"
            path.rename(target)
            path.symlink_to(target)
    with pytest.raises(ValueError):
        workflow.preflight(None)
    assert not (g0.OUTPUT / "readiness.json").exists()


def test_gpu_approval_precedes_input_reading_and_dry_run_never_executes(monkeypatch, capsys):
    monkeypatch.delenv("G0_GPU_APPROVED", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(workflow, "inputs", lambda: pytest.fail("unapproved GPU evaluation read inputs"))
    assert workflow.main(["evaluate"]) == 2
    with pytest.raises(GovernanceError, match="G0_GPU_APPROVED"):
        trainer.train(load_train_config(G0_CONFIG), None)
    assert "G0_GPU_APPROVED" in capsys.readouterr().err
    for stage in ("train", "evaluate", "preflight"):
        run = subprocess.run(["bash", "scripts/dso1_gpu.sh", "g0", stage], capture_output=True, text=True,
                             env={**os.environ, "DRY_RUN": "1", "G0_PYTHON": "/does-not-exist"})
        assert run.returncode == 0 and "/does-not-exist" in run.stderr


def test_complete_evaluation_and_resume_reuses_verified_artifacts(bundle, monkeypatch):
    _, base, cfg, _, _ = bundle
    workflow.preflight(None)
    data, ready = g0.readiness(cfg, g0.derive(base))
    folder = cfg.output_dir / "checkpoints/step-000200"
    adapter = folder / "adapter"
    provenance = trainer.checkpoint_provenance(cfg, data)
    put(folder / "state.json", {"step": 200})
    put(folder / "provenance.json", provenance)
    put(adapter / "adapter_config.json", {"base_model_name_or_path": cfg.model_id, "revision": cfg.revision})
    put(adapter / "training_run.json", {**provenance, "prompt_version": G0_PROMPT_VERSION, "checkpoint_step": 200,
                                        "patch_prompt_version": workflow.patch.PATCH_PROMPT_VERSION})
    (adapter / "adapter_model.safetensors").write_bytes(b"synthetic G0 weights, only hashed")
    put(folder / "checksums.json", trainer._file_digests(folder))
    put(cfg.output_dir / "run.json", {"git": ready["git"], "status": "completed", "seed": 1234,
                                     "config": {"sha256": cfg.sha256}, "data": {"sha256": data.sha256,
                                         "readiness_sha256": data.readiness_sha256, "encoding_digests": data.encoding_digests},
                                     "foundation": {"loaded_revision": cfg.revision}, "state": {"step": 346}, "schedule": g0.SCHEDULE})
    monkeypatch.setenv("G0_GPU_APPROVED", "1")
    monkeypatch.setattr(workflow, "G0Backend", FixtureBackend)
    monkeypatch.setattr(workflow, "release_gpu", lambda: None)
    class FixtureScorer:
        def __init__(self, backend, *, prompt_version):
            assert prompt_version == G0_PROMPT_VERSION
            self.ids = ready["tokenizer"]["e2_decision_token_ids"]

        def __call__(self, case):
            return {"logprob": {"finding": -2., "no_finding": -1., "abstain": -3.}, "greedy_token": "no_finding"}
    monkeypatch.setattr(scores, "HFDecisionScorer", FixtureScorer)
    def coding(suite, backend):
        return SimpleNamespace(as_dict=lambda: {"status": "completed", "tasks": len(suite.tasks),
            "passed": 0, "pass_rate": 0, "suite_sha256": workflow.tasks_sha256(suite.tasks),
            "contract_sha256": workflow.coding_contract_sha256(suite.executor.describe()),
            "details": {"tasks": {t["task_id"]: {"passed": False} for t in suite.tasks}}})
    monkeypatch.setattr(workflow.CodingV1, "run", coding)
    workflow.evaluate(1.861, 100)
    report_path = g0.OUTPUT / "shareable.json"
    report = json.loads(report_path.read_text())
    assert report["pilot_gates_pass"] and report["adoption"] == "not established (one seed)"
    assert report["calibrated_development"]["g0"]["invalid_rate"] == 0
    assert report["auxiliary_regressions"]["e2"]["coding"]["tasks"] == 16
    before = report_path.read_bytes()
    monkeypatch.setattr(FixtureBackend, "generate", lambda *_: pytest.fail("repeat generation"))
    workflow.evaluate(1.861, 100)
    assert report_path.read_bytes() == before
    state = folder / "state.json"
    put(state, {"step": 340})
    with pytest.raises(ValueError, match="step 200"):
        workflow.evaluate(1.861, 100)
    assert report_path.read_bytes() == before


def test_g0_stop_policy_reuses_native_proof_without_adding_historical_stops():
    # Real pinned config layout: the outer EOS is the native EOT and the
    # nested text configuration adds the one allowed fallback.
    native = [248046, 248044]
    backend = object.__new__(workflow.G0Backend)
    backend._tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: native[0], eos_token_id=native[0])
    backend.expected_stop_ids, backend.effective_stops = native, native[:1]
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=native[0], forced_eos_token_id=None),
                            config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(eos_token_id=native[1])))
    assert backend._resolve_stop_ids(model) == native[:1]
    model.generation_config.eos_token_id = 123
    with pytest.raises(ValueError, match="loaded stop tokens"):
        backend._resolve_stop_ids(model)
