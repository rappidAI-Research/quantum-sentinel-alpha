"""Scientific archive integration: actual governance, receipt, checkpoint and parser paths."""
import builtins
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from sentinel.eval import dso2, dso2_analysis as analysis, dso2_baselines as baselines
from sentinel.eval import g1_compare as compare, g1_compatibility, g1_reduced, runner
from sentinel.eval import decision_scores as scores
from sentinel.eval.backends import describe_adapter
from sentinel.eval.metrics import score
from sentinel.garden import render, supervision, g1_regions
from sentinel.garden.pipeline import manifest_row
from sentinel.train import reduced
from sentinel.train.trainer import _file_digests, checkpoint_provenance, decision_summary
from tests.test_dso2_archive import put
from tests.test_g1_pipeline import DecodeTokenizer, ScriptedG1
from tests.test_g1_reduced import verified
from tests.train_fixtures import _records

PRIVATE = "PRIVATE-DO-NOT-SHARE"


@pytest.fixture
def scientific_archive(verified, tmp_path, monkeypatch):
    garden, base = verified
    development = _records("example/development", "GHSA-8888-9999-2222", "development")
    pairs = supervision.pairs_by_id(development)
    garden.extra_manifest = [{**manifest_row(row, pairs), "evaluation_role": "development"} for row in development]
    garden.write()
    devdir = garden.workdir / "development"
    devdir.mkdir()
    devcases = [{**render.to_eval_case(row), "source_kind": "development"} for row in development]
    (devdir / "dev.eval_cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in devcases))
    base = reduced.load_training_data(garden.config_path, tasks=("detection", "patch"), retain_records=True)
    monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", base.sha256)
    monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", base.verified_records.manifest_sha256)
    monkeypatch.setattr(compare, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(compare, "WORK", garden.workdir)
    monkeypatch.setattr(compare, "GARDEN", garden.config_path)
    monkeypatch.setattr(compare, "SPLIT_COUNTS", {"validation": (len(base.verified_records.validation), 1),
                                                "development": (len(development), 1)})
    monkeypatch.setattr(reduced, "ROOT", tmp_path / "eval")
    monkeypatch.setattr(reduced, "MANIFEST", tmp_path / "eval/exclusions.json")
    monkeypatch.setattr(reduced, "READINESS", tmp_path / "eval/readiness.json")
    configs = {(arm, seed): replace(reduced.config_for(arm, seed), output_dir=tmp_path / f"train/{arm}-{seed}")
               for arm in ("e2", "g1") for seed in reduced.SEEDS}
    monkeypatch.setattr(reduced, "config_for", lambda arm, seed: configs[arm, seed])
    monkeypatch.setattr(g1_reduced, "load_frozen_audit_data", lambda: (base, base.verified_records))
    tokenizer = DecodeTokenizer()
    proof = {"revision": configs["g1", 1234].revision, "context_tokens": 8192, "stop_ids": [2, 1],
             "e2_decision_token_ids": scores.decision_token_ids(tokenizer)}
    monkeypatch.setattr(g1_compatibility, "load_tokenizer", lambda _, **kwargs: (tokenizer, proof))
    monkeypatch.setattr(g1_compatibility, "audit_host", lambda: (
        {"packages": {name: "fixture" for name in g1_compatibility.REQUIRED_PACKAGES},
         "foundation_revision": proof["revision"], "cached_file_count": 10}, []))
    g1_reduced.preflight(None)
    e2, g1 = reduced.load_matched_views(reduced.MANIFEST)
    receipt = compare.check_receipt(reduced.READINESS, e2)
    e2, g1 = (compare.bind_readiness(data, receipt) for data in (e2, g1))
    validation = compare.read_cohort(e2.verified_records, "validation")
    git = {"commit": "d" * 40, "dirty": False}
    monkeypatch.setattr(runner, "git_state", lambda: git)
    monkeypatch.setattr(dso2, "HISTORY", {})
    monkeypatch.setattr(dso2.archive, "BASE_DATA_SHA256", base.sha256)
    monkeypatch.setattr(dso2.archive, "BASE_MANIFEST_SHA256", base.verified_records.manifest_sha256)
    for arm, data in (("e2", e2), ("g1", g1)):
        cfg = configs[arm, 1234]
        evaluations = [{"step": step, "validation": {
            "oracle_region_decision" if arm == "g1" else "decision":
                decision_summary([(c["expected_decision"], "no_finding", -1.) for c in validation.cases])}}
            for step in (200, 340)]
        put(cfg.output_dir / "run.json", {"git": git, "status": "completed", "seed": 1234, "config": {"sha256": cfg.sha256},
            "foundation": {"loaded_revision": cfg.revision}, "schedule": reduced.SCHEDULE,
            "state": {"step": 340, "evaluations": evaluations},
            "data": {"sha256": data.sha256, "cohort": data.cohort, "readiness_sha256": data.readiness_sha256}})
        for step in (200, 340):
            root = cfg.output_dir / f"checkpoints/step-{step:06d}"
            adapter = root / "adapter"
            provenance = checkpoint_provenance(cfg, data)
            put(root / "state.json", {"step": step, "evaluations": [e for e in evaluations if e["step"] <= step]})
            put(root / "provenance.json", provenance)
            put(adapter / "adapter_config.json", {"base_model_name_or_path": cfg.model_id, "revision": cfg.revision})
            put(adapter / "training_run.json", {**provenance, "prompt_version": compare.contract.PROMPT_VERSION if arm == "g1" else compare.PROMPT_VERSION})
            (adapter / "adapter_model.safetensors").write_bytes(b"not a tensor; CPU must only hash this")
            (root / "optimizer.pt").write_bytes(b"not a pickle; never deserialize")
            put(root / "checksums.json", _file_digests(root))
            identity = describe_adapter(adapter, cfg.model_id, cfg.revision)
            for split in compare.SPLIT_COUNTS:
                cohort = compare.read_cohort(e2.verified_records, split)
                if arm == "e2":
                    rows = scores.score_rows(cohort.cases, lambda _: {"logprob": {"finding": -2., "no_finding": -1., "abstain": -3.}, "greedy_token": "no_finding"})
                    put(compare.reduced_reference_path(1234, split, step), {
                        "scores_version": "1", "git": git, "model": {"id": cfg.model_id, "revision": cfg.revision, "dtype": "bfloat16", "quantization": "none",
                            "adapter": {"path": str(adapter), "base_revision": cfg.revision, "adapter_model_sha256": identity["weights_sha256"], "verification": {"ok": True}}},
                        "backend": {"resolved_revision": cfg.revision, "loaded_dtype": "bfloat16", "effective_generation_config": {"eos_token_id": [2, 1]}},
                        "matched": compare.reduced_reference_provenance(1234, cohort, data, receipt, step),
                        "cases": {"kind": "calibration" if split == "validation" else "development", "count": len(cohort.cases), "sha256": cohort.source_sha256},
                        "decision_token_ids": proof["e2_decision_token_ids"], "rows": rows, "summary": scores.summarize(rows)})
                else:
                    class Backend(ScriptedG1):
                        def generate(self, messages):
                            original = super().generate(messages)
                            return replace(original, text=json.dumps({"region": self.bounds, "decision": "no_finding", "evidence": PRIVATE}))

                    backend = Backend()
                    backend.adapter_info = identity
                    backend.g1_provenance = compare.generated_provenance(1234, cohort, data, receipt, "greedy", step)
                    facts = {**backend.describe(), "resolved_revision": cfg.revision, "effective_generation_config": {"eos_token_id": [2, 1]},
                             "foundation_parameter_dtypes": {"bfloat16": 100},
                             "adapter_verification": {"ok": True, "expected_tensors": 2, "loaded_tensors": 2, "expected_parameters": 4, "loaded_parameters": 4}}
                    backend.describe = lambda: facts
                    doc = runner.run_quickeval(cohort.cases, backend, model_id=cfg.model_id, revision=cfg.revision,
                        generation=compare.generation_for(receipt), runtime=runner.RuntimeSettings(),
                        cases_path=str(cohort.path), prompt_version=compare.contract.PROMPT_VERSION)
                    runner.write_artifact(compare.evaluation_output(True, step) / f"seed1234-{split}.json", doc)
    return garden, validation, e2, g1, receipt, configs


def test_real_governance_eight_artifacts_parser_receipts_and_cpu_only(scientific_archive, tmp_path, monkeypatch, capsys):
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    original = builtins.__import__

    def no_gpu(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "peft", "huggingface_hub"}:
            pytest.fail("CPU diagnostic imported a model package")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_gpu)
    capsys.readouterr()
    assert dso2.main() == 0
    assert dso2.main() == 0
    directories = list((tmp_path / "runs/eval/dso2").glob("diagnostic-*"))
    assert len(directories) == 2
    public = (directories[0] / "shareable.json").read_text()
    assert public == (directories[1] / "shareable.json").read_text()
    assert PRIVATE not in public + capsys.readouterr().out
    data = json.loads(public)
    assert data["matched_complete"]
    assert len([k for k in data["runs"] if k.startswith("matched/")]) == 8
    assert data["runs"]["matched/e2/200/validation"]["generated"]["status"] == "unavailable"
    assert data["runs"]["matched/g1/340/validation"]["generated"]["metrics"]["cases"] > 0
    assert data["oracle_training_logs"]["g1/340"]["false_positive_rate"] == 0
    assert data["primary_seed1234_original_gate"]["passed"] is False
    assert all(p.read_bytes() == raw for p, raw in before.items())
    assert all(p.stat().st_mode & 0o077 == 0 for folder in directories for p in (folder, *folder.iterdir()))


@pytest.mark.parametrize("mutation", ["id_only", "summary", "decision", "nan", "source", "seed", "step", "stop", "duplicate", "order"])
def test_e2_real_path_rejects_bad_scores_preserves_regions(scientific_archive, mutation):
    path = compare.reduced_reference_path(1234, "validation", 200)
    doc = json.loads(path.read_bytes())
    if mutation == "id_only":
        doc["rows"] = [{"case_id": r["case_id"]} for r in doc["rows"]]
    elif mutation == "summary":
        doc["summary"]["greedy"]["recall"] = 1
    elif mutation == "decision":
        doc["rows"][0]["decision"] = "finding"
    elif mutation == "nan":
        doc["rows"][0]["logprob"]["finding"] = float("nan")
    elif mutation == "source":
        doc["rows"][0]["source"] = PRIVATE
    elif mutation == "seed":
        doc["matched"]["seed"] = 2
    elif mutation == "step":
        doc["matched"]["checkpoint_step"] = 340
    elif mutation == "stop":
        doc["backend"]["effective_generation_config"]["eos_token_id"] = [999]
    elif mutation == "order":
        doc["rows"].reverse()
    else:
        doc["rows"][1] = doc["rows"][0]
    put(path, doc)
    result = dso2.collect()
    assert result.public["checks"]["matched/e2/200/validation"]["status"] == "rejected"
    assert result.public["target_regions"]["validation"]["target_coverage"] == 1
    assert PRIVATE not in json.dumps(result.public)


@pytest.mark.parametrize("mutation", ["metrics", "output", "scorekeys", "tokens", "decision", "readiness", "schema"])
def test_g1_real_path_rejects_bad_answers(scientific_archive, mutation):
    path = compare.evaluation_output(True, 200) / "seed1234-validation.json"
    doc = json.loads(path.read_bytes())
    row = doc["predictions"][0]
    if mutation == "metrics":
        doc["metrics"]["true_positive"] += 1
    elif mutation == "output":
        row["output"] = "{}"
    elif mutation == "scorekeys":
        row["region_first"]["logprob"]["extra"] = -1.
    elif mutation == "tokens":
        row["region_first"]["answer_tokens"] = -1
    elif mutation == "decision":
        row["region_first"]["logprob"]["finding"] = 0.
    elif mutation == "readiness":
        doc["execution"]["fingerprint"]["g1"]["readiness_sha256"] = "0" * 64
    else:
        del row["prediction"]
    put(path, doc)
    report = dso2.collect()
    assert report.public["checks"]["matched/g1/200/validation"]["status"] == "rejected"
    assert report.public["target_regions"]["validation"]["target_coverage"] == 1


def test_revoked_approval_blocks(scientific_archive):
    garden, *_ = scientific_archive
    garden.approvals.clear()
    result = dso2.collect()
    assert result.public["checks"]["governance/matched"]["status"] == "rejected"
    assert not result.public["runs"]


def test_corrupt_checkpoint_and_protected_symlink(scientific_archive, tmp_path):
    *_, configs = scientific_archive
    root = configs["e2", 1234].output_dir / "checkpoints/step-000200"
    (root / "optimizer.pt").write_bytes(b"corrupted")
    assert dso2.collect().public["checks"]["matched/e2/200/validation"]["status"] == "rejected"
    forbidden = tmp_path / "holdout_reserved.json"
    forbidden.write_text(PRIVATE)
    path = compare.reduced_reference_path(1234, "validation", 340)
    path.unlink()
    path.symlink_to(forbidden)
    assert dso2.collect().public["checks"]["matched/e2/340/validation"]["status"] == "rejected"


def test_original_regions_and_train_only_probes(scientific_archive):
    report = dso2.collect()
    assert report.public["original_garden_v6"]["region_unresolved_count"] == 2
    assert report.public["original_garden_v6"]["composition"]["train"]["n"] > report.public["dataset"]["train"]["n"]
    assert set(report.public["baselines"]["probes"]) == {"geometry", "lexical", "metadata", "structural"}
    assert report.public["supervision_evidence"]["train"]["pairs"] > 0
    for value in report.public["decision_weight"]["g1"]["train"].values():
        assert value["g1_mean_decision_weight_share"] < value["e2_mean_decision_weight_share"]


def test_baseline_does_not_fit_on_test_labels():
    fit = [{"case_id": str(i), "expected": label, "features": {label}} for i, label in enumerate(scores.DECISIONS)]
    held = [{"case_id": "h", "expected": "finding", "features": {"no_finding"}}]
    before = baselines.predict(fit, held)[0]["decision"]
    held[0]["expected"] = "abstain"
    assert baselines.predict(fit, held)[0]["decision"] == before == "no_finding"


def test_repository_advisory_components_and_geometry_blindness():
    groups = baselines.components({"a": {"repository": "r1", "advisory": "a1"},
        "b": {"repository": "r2", "advisory": "a1"}, "c": {"repository": "r2", "advisory": "a2"},
        "d": {"repository": "r3", "advisory": "a3"}})
    assert groups["a"] == groups["b"] == groups["c"] != groups["d"]
    features = baselines.geometry_features(((2, 3), (6, 6)), 10)
    assert features and not any(label in str(features) for label in scores.DECISIONS)
    assert features != baselines.geometry_features(((2, 6),), 10)


def test_ties_missing_scores_and_abstention_denominators():
    rows = [{"case_id": str(i), "expected": label, "decision": "invalid",
             "logprob": dict.fromkeys(scores.DECISIONS, -2.)} for i, label in enumerate(scores.DECISIONS)]
    assert analysis.curves(rows)["global_auc"] == .5
    rows[0]["logprob"] = None
    curve = analysis.curves(rows)
    assert not curve["full_coverage"] and curve["global_auc"] is None
    matrix = analysis.confusion(rows)
    assert matrix["invalid"] == 3 and matrix["fn"] == 1 and matrix["fp"] == 0 and matrix["tn"] == 0
    assert matrix["precision"] is None


def test_duplicate_predictions_and_streamed_checksum(scientific_archive, tmp_path, monkeypatch):
    _, cohort, *_ = scientific_archive
    predictions = [{"case_id": c["case_id"], "decision": "no_finding", "finding": None,
                    "patch_verification": None, "schema_version": "1.0"} for c in cohort.cases]
    with pytest.raises(ValueError, match="duplicate"):
        score(cohort.cases, predictions + predictions[:1])
    folder = tmp_path / "stream"
    folder.mkdir()
    raw = b"weights" * 100
    (folder / "blob").write_bytes(raw)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("checksum must stream"))
    assert _file_digests(folder) == {"blob": hashlib.sha256(raw).hexdigest()}


def test_historical_generated_real_schema_parser_metrics(scientific_archive, tmp_path):
    from sentinel.eval.dso2_history import generated
    from tests.test_eval_execution import Scripted
    _, _, e2, _, _, configs = scientific_archive
    cohort = compare.read_cohort(e2.verified_records, "development")
    cfg = configs["e2", 1234]
    backend = historical_backend(cfg)
    doc = runner.run_quickeval(cohort.cases, backend, model_id=cfg.model_id, revision=cfg.revision,
        generation=runner.GenerationSettings(), runtime=runner.RuntimeSettings(), cases_path=str(cohort.path))
    path = tmp_path / "foundation.json"
    runner.write_artifact(path, doc)
    assert generated(path, cohort, None, None, None)["document"]["metrics"] == doc["metrics"]
    for key in ("metrics", "output", "order", "schema", "hash", "precision", "fingerprint", "fingerprint_identity", "reportability"):
        bad = copy.deepcopy(doc)
        if key == "metrics":
            bad["metrics"]["true_positive"] += 1
        elif key == "output":
            bad["predictions"][0]["output"] = "{}"
        elif key == "order":
            bad["predictions"].reverse()
        elif key == "schema":
            del bad["predictions"][0]["prediction"]
        elif key == "hash":
            bad["cases"]["sha256"] = "0" * 64
        elif key == "fingerprint":
            bad["execution"]["fingerprint_sha256"] = "0" * 64
        elif key == "fingerprint_identity":
            bad["execution"]["fingerprint"]["model"]["revision"] = "0" * 40
            bad["execution"]["fingerprint_sha256"] = dso2.canonical_sha256(bad["execution"]["fingerprint"])
        elif key == "reportability":
            bad["runtime"]["resolved_revision"] = "0" * 40
        else:
            bad["runtime"]["loaded_dtype"] = "float32"
        put(path, bad)
        with pytest.raises(dso2.ERRORS):
            generated(path, cohort, None, None, None)


def test_historical_score_semantics(scientific_archive, tmp_path):
    _, cohort, *_ = scientific_archive
    doc = json.loads(compare.reduced_reference_path(1234, "validation", 200).read_bytes())
    doc["model"]["adapter"] = None
    path = tmp_path / "foundation-score.json"
    put(path, doc)
    assert dso2.history_scores(path, cohort)["rows"] == doc["rows"]
    doc["rows"][0]["logprob"]["extra"] = -5.
    put(path, doc)
    with pytest.raises(ValueError):
        dso2.history_scores(path, cohort)


def test_atomic_output_interruption(monkeypatch, tmp_path):
    monkeypatch.setattr(compare, "PROJECT_ROOT", tmp_path)
    report = dso2.Diagnostic()
    original = dso2.json.dump

    def interrupted(*args, **kwargs):
        raise OSError("simulated interruption")

    monkeypatch.setattr(dso2.json, "dump", interrupted)
    with pytest.raises(OSError):
        dso2.publish(report)
    assert not list((tmp_path / "runs/eval/dso2").glob("diagnostic-*"))
    monkeypatch.setattr(dso2.json, "dump", original)
    first = dso2.publish(report)
    raw = (first / "shareable.json").read_bytes()
    assert dso2.publish(report) != first and (first / "shareable.json").read_bytes() == raw


def test_private_error_and_unknown_missing_reason(scientific_archive):
    report = dso2.Diagnostic()
    report.attempt("private-error", lambda: (_ for _ in ()).throw(ValueError(PRIVATE)))
    assert PRIVATE not in json.dumps(report.public) and PRIVATE in json.dumps(report.private)
    _, cohort, e2, *_ = scientific_archive
    rows = json.loads(compare.reduced_reference_path(1234, "validation", 200).read_bytes())["rows"]
    rows[0].update(logprob=None, missing=PRIVATE)
    meta = analysis.features(cohort.cases, e2.verified_records.manifest)
    assert PRIVATE not in json.dumps(analysis.score_report(rows, cohort.cases, meta))
    with pytest.raises(ValueError):
        dso2.numeric_weight({"finding": dict.fromkeys(("examples", "median_added_supervised_tokens",
            "e2_mean_decision_weight_share", "g1_mean_decision_weight_share"), PRIVATE)})

def historical_backend(cfg, identity=None):
    from tests.test_eval_execution import Scripted
    backend = Scripted()
    if identity is not None:
        backend.adapter_info = identity
    facts = {**backend.describe(), "resolved_revision": cfg.revision,
             "foundation_parameter_dtypes": {"bfloat16": 100},
             "adapter_verification": {"ok": True, "expected_tensors": 2, "loaded_tensors": 2,
                                      "expected_parameters": 4, "loaded_parameters": 4}}
    backend.describe = lambda: facts
    return backend


@pytest.mark.parametrize("cli_format,pre_source", [(False, False), (True, False), (True, True)])
def test_historical_calibration_checkpoint_and_source_binding(scientific_archive, tmp_path, monkeypatch, cli_format, pre_source):
    import shutil
    from sentinel.eval.dso2_history import generated
    _, validation, data, _, _, configs = scientific_archive
    original = configs["e2", 1234]
    cfg = replace(original, output_dir=tmp_path / original.run_name)
    shutil.copytree(original.output_dir, cfg.output_dir)
    adapter = cfg.output_dir / "checkpoints/step-000200/adapter"
    identity = describe_adapter(adapter, cfg.model_id, cfg.revision)
    raw = json.loads(compare.reduced_reference_path(1234, "validation", 200).read_bytes())
    raw["model"]["adapter"]["path"] = str(adapter)
    raw["cases"]["path"] = str(validation.path)
    if cli_format:
        # Exact historical decision_scores.main writer shape: no matched/git,
        # with the CLI-added calibration source link (not only the pure helper).
        raw.pop("git")
        raw.pop("matched")
    if pre_source:
        for row in raw["rows"]:
            del row["source"]
        del raw["summary"]["by_source"]
    name = f"{cfg.run_name}__step-000200.json"
    folder = tmp_path / "historical"
    put(folder / "cal-bf16" / name, raw)
    calibration = scores.calibration_document(raw, .2)
    if cli_format:
        calibration["scores"] = {"path": str(folder / "cal-bf16" / name),
                                 "sha256": dso2.archive.digest(folder / "cal-bf16" / name)}
    assert calibration["bias"] is not None
    cal_path = folder / "calibration" / name
    put(cal_path, calibration)
    provenance = {"path": str(cal_path), "sha256": dso2.archive.digest(cal_path),
                  "bias": calibration["bias"], "cases": calibration["cases"],
                  "calibration_version": calibration["calibration_version"], "max_fpr": calibration["max_fpr"]}
    cohort = compare.read_cohort(data.verified_records, "development")
    doc = runner.run_quickeval(cohort.cases, historical_backend(cfg, identity),
        model_id=cfg.model_id, revision=cfg.revision,
        generation=runner.GenerationSettings(finding_logit_bias=calibration["bias"]),
        runtime=runner.RuntimeSettings(), cases_path=str(cohort.path),
        calibration=provenance, prompt_version=compare.PROMPT_VERSION)
    if pre_source:
        # TO1 predates the inference-cache/resume writer. No execution envelope
        # or seed_protocol existed; the original schema/runtime proof remains.
        del doc["execution"]
        doc["generation"].pop("seed_protocol", None)
    path = folder / "runs/generated.json"
    path.parent.mkdir()
    runner.write_artifact(path, doc)
    assert generated(path, cohort, cfg, data, validation, folder)["step"] == 200
    # Exercise the actual downstream P2 timing lookup, including old summaries,
    # CLI calibration binding, generated schema, parser and metric checks.
    from sentinel.eval import dso2_p2 as p2
    monkeypatch.setattr(p2.compare, "PROJECT_ROOT", tmp_path)
    timing_folder = tmp_path / "runs/eval/to1/decision_w10"
    shutil.copytree(folder, timing_folder)
    proof = p2.historical_timing({"cfg": cfg, "data": data, "cohort": validation})
    assert proof["measurement"] is not None and not proof["rejected"]
    bad_doc = copy.deepcopy(doc)
    bad_doc["metrics"]["recall"] = .123
    runner.write_artifact(timing_folder / "runs/generated.json", bad_doc)
    refused = p2.historical_timing({"cfg": cfg, "data": data, "cohort": validation})
    assert refused["measurement"] is None and len(refused["rejected"]) == 1
    bad = copy.deepcopy(calibration)
    bad["bias"] += 1
    put(cal_path, bad)
    with pytest.raises(ValueError, match="calibration"):
        generated(path, cohort, cfg, data, validation, folder)
    put(cal_path, calibration)
    raw["rows"][0]["decision"] = "finding"
    put(folder / "cal-bf16" / name, raw)
    with pytest.raises(ValueError):
        generated(path, cohort, cfg, data, validation, folder)


def test_archive_mismatch_still_fails_cli(scientific_archive, monkeypatch, tmp_path):
    monkeypatch.setattr(dso2.archive, "inventory", lambda: {"consistent": False, "checks": {"lineage": {"status": "mismatch"}}})
    assert dso2.main() == 2
    public = json.loads(next((tmp_path / "runs/eval/dso2").glob("diagnostic-*/shareable.json")).read_text())
    assert public["matched_complete"] and public["target_regions"]["validation"]["target_coverage"] == 1


@pytest.fixture
def historical_to1_scores():
    fixture = json.loads((Path(__file__).parent / "fixtures/decision_scores_to1_pre_source_v1.json").read_text())
    cohort = compare.Cohort("validation", Path("synthetic-validation.jsonl"), "a" * 64, fixture["cases"])
    return fixture["document"], cohort


def test_golden_pre_source_writer_preserves_absence_and_exact_summary(historical_to1_scores):
    doc, cohort = historical_to1_scores
    before = copy.deepcopy(doc)
    rows = dso2.verify_score_semantics(doc, cohort)
    assert rows == doc["rows"] and doc == before
    assert all("source" not in row for row in rows) and "by_source" not in doc["summary"]
    assert dso2.score_source_diagnostics(doc, cohort)["layout"] == "to1-v1-pre-source"
    current = scores.summarize(rows)
    assert current.pop("by_source") is None
    assert current == doc["summary"]  # literal golden metrics from be9d6d2 writer


@pytest.mark.parametrize("mutation", ["null", "conflict", "partial", "modern_summary", "source_alias", "matched", "git", "version", "summary", "hash", "label", "decision"])
def test_legacy_layout_never_relaxes_present_claims_or_core_proofs(historical_to1_scores, mutation):
    doc, cohort = historical_to1_scores
    if mutation == "null":
        for row in doc["rows"]:
            row["source"] = None
        doc["summary"] = scores.summarize(doc["rows"])
    elif mutation in ("conflict", "partial"):
        for row in doc["rows"]:
            row["source"] = "synthetic-approved"
        if mutation == "conflict":
            doc["rows"][0]["source"] = "private-source-must-not-leak"
        else:
            del doc["rows"][0]["source"]
        doc["summary"] = scores.summarize(doc["rows"])
    elif mutation == "modern_summary":
        doc["summary"]["by_source"] = None
    elif mutation == "source_alias":
        for row in doc["rows"]:
            row["source_id"] = "synthetic-approved"
    elif mutation in ("matched", "git"):
        doc[mutation] = {}
    elif mutation == "version":
        doc["scores_version"] = "unknown"
    elif mutation == "summary":
        doc["summary"]["greedy"]["recall"] = .123
    elif mutation == "hash":
        doc["cases"]["sha256"] = "b" * 64
    elif mutation == "label":
        doc["rows"][0]["expected"] = "no_finding"
    elif mutation == "decision":
        doc["rows"][0]["decision"] = "abstain"
    before = copy.deepcopy(doc)
    with pytest.raises(ValueError):
        dso2.verify_score_semantics(doc, cohort)
    assert doc == before
    assert "private-source-must-not-leak" not in json.dumps(dso2.score_source_diagnostics(doc, cohort))


def test_source_aware_writer_checks_actual_garden_source_mapping(historical_to1_scores):
    doc, cohort = historical_to1_scores
    for row, case in zip(doc["rows"], cohort.cases):
        row["source"] = case["provenance"]["upstream"]["source_id"]
    doc["summary"] = scores.summarize(doc["rows"])
    assert dso2.verify_score_semantics(doc, cohort) == doc["rows"]
    assert dso2.score_source_diagnostics(doc, cohort)["source_fields"]["matching"] == 3
    doc["rows"][0]["source"] = "different-approved-source"
    doc["summary"] = scores.summarize(doc["rows"])
    with pytest.raises(ValueError, match="score source"):
        dso2.verify_score_semantics(doc, cohort)

def test_paired_cwe_keeps_negative_labels_and_generated_error_breakdown(scientific_archive):
    _, cohort, data, *_ = scientific_archive
    metadata = analysis.features(cohort.cases, data.verified_records.manifest)
    finding, negative = compare.complete_pairs(cohort.cases)[0]
    assert metadata[negative["case_id"]]["cwe"] == "none"
    assert metadata[negative["case_id"]]["paired_cwe"] == finding["ground_truth"]["cwe"]
    assert negative["expected_decision"] == "no_finding"
    truth = finding["ground_truth"]
    prediction = {"case_id": finding["case_id"], "decision": "finding", "patch_verification": None,
                  "finding": {"cwe": "CWE-99999", "start_line": truth["start_line"], "end_line": truth["end_line"]}}
    artifact = {"predictions": [{"prediction": prediction, "latency_seconds": 2., "generated_tokens": 10}]}
    result = analysis.generated_report(artifact, [finding], metadata)
    assert result["conditional_strict_recall"] == 0
    assert result["true_positive_cwe_errors"] == {truth["cwe"] + "->CWE-99999": 1}
    assert result["true_positive_start_offset"]["mean"] == 0
    assert result["runtime"]["generation_tokens_per_second"] == 5
    artifact["predictions"][0]["generated_tokens"] = None
    assert analysis.generated_report(artifact, [finding], metadata)["runtime"]["generation_tokens_per_second"] is None
    region = analysis.region_report([finding], {finding["case_id"]: ((1, 1), (3, 3))})
    assert region["by_label"]["finding"]["target_span_lengths"]["n"] == 2

def test_consistent_but_impossible_oracle_rates_are_rejected(scientific_archive):
    _, _, _, _, _, configs = scientific_archive
    root = configs["g1", 1234].output_dir
    for path in (root / "run.json", root / "checkpoints/step-000340/state.json"):
        doc = json.loads(path.read_bytes())
        state = doc["state"] if path.name == "run.json" else doc
        state["evaluations"][-1]["validation"]["oracle_region_decision"]["false_positive_rate"] = 1.1
        put(path, doc)
    checkpoint = root / "checkpoints/step-000340"
    put(checkpoint / "checksums.json", _file_digests(checkpoint))
    report = dso2.collect()
    assert report.public["checks"]["oracle/g1/340"]["status"] == "rejected"
    assert report.public["target_regions"]["validation"]["target_coverage"] == 1
