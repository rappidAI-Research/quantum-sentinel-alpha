"""Synthetic CPU regression fixtures only; none are scientific model results."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from sentinel.eval import decision_scores, runner, v7_compare, v7_contract
from sentinel.eval.backends import GenerationResult, GenerationSettings, HFBackend, RuntimeSettings, describe_adapter
from sentinel.eval.metrics import score
from sentinel.eval.parse import parse_model_output
from tests.test_garden_v7_eval import CASES, MODEL, REVISION, SyntheticBackend, calibration_for, metadata, write_adapter


@pytest.mark.parametrize("generation,runtime", [
    (GenerationSettings(max_new_tokens=384), RuntimeSettings()),
    (GenerationSettings(max_new_tokens=1024, enable_thinking=True), RuntimeSettings()),
    (GenerationSettings(max_new_tokens=1024, do_sample=True), RuntimeSettings()),
    (GenerationSettings(max_new_tokens=1024), RuntimeSettings(dtype="float32")),
    (GenerationSettings(max_new_tokens=1024), RuntimeSettings(quantization="bnb-4bit-dq")),
])
def test_semantic_settings_refuse_protocol_drift_before_model_load(tmp_path, generation, runtime):
    adapter = write_adapter(tmp_path, metadata())
    with pytest.raises(ValueError, match="requires greedy"):
        HFBackend(MODEL, REVISION, runtime, generation, adapter)


def test_context_overflow_refused_without_truncating_original_input():
    backend = SimpleNamespace(adapter_info={"training_run": metadata()},
                              _model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2048)))
    v7_contract.check_context(backend, 1024)
    with pytest.raises(ValueError, match="truncation is forbidden"):
        v7_contract.check_context(backend, 1025)
    v7_contract.check_context(SimpleNamespace(), 100000)  # legacy backend unchanged


@pytest.mark.parametrize("mutate", [
    lambda d: d["semantic_contract"].update(prompt_sha256="0" * 64),
    lambda d: d["semantic_contract"].update(version="future"),
    lambda d: d["decision_token_ids"].update(finding=99),
    lambda d: d["cases"].update(count=145),
    lambda d: d["cases"].update(sha256="0" * 64),
    lambda d: d["rows"].pop(),
    lambda d: d["model"].update(id="unrelated/model"),
    lambda d: d["model"]["adapter"].update(adapter_model_sha256="0" * 64),
    lambda d: d["backend"].update(loaded_dtype="float32"),
    lambda d: d["git"].update(dirty=True),
    lambda d: d["rows"][0]["logprob"].update(finding=float("nan")),
    lambda d: d["rows"][0]["logprob"].update(finding=float("inf")),
    lambda d: d["rows"][0]["logprob"].update(finding=True),
    lambda d: d["rows"][0].update(decision="abstain"),
    lambda d: d["rows"][0].update(source="unrelated-source"),
    lambda d: d["rows"][0].update(prefix_greedy=1),
    lambda d: d["summary"]["greedy"].update(recall=0),
    lambda d: d["rows"].reverse(),
])
def test_semantic_calibration_rejects_mismatched_or_nonfinite_scores(tmp_path, mutate):
    adapter = write_adapter(tmp_path, metadata())
    scores, _ = calibration_for(adapter)
    scores = json.loads(json.dumps(scores))  # independent fields, as in an on-disk score artifact
    mutate(scores)
    with pytest.raises(ValueError):
        decision_scores.calibration_document(scores, .15)


def test_semantic_calibration_ceiling_and_immutable_output(tmp_path):
    adapter = write_adapter(tmp_path / "adapter-fixture", metadata())
    scores, _ = calibration_for(adapter)
    with pytest.raises(ValueError):
        decision_scores.calibration_document(scores, .20)
    source, output = tmp_path / "synthetic-scores.json", tmp_path / "synthetic-calibration.json"
    source.write_text(json.dumps(scores))
    args = ["calibrate", str(source), "--max-fpr", ".15", "--output", str(output)]
    assert decision_scores.main(args) == 0
    original = output.read_bytes()
    with pytest.raises(ValueError, match="new non-symlink"):
        decision_scores.main(args)
    assert output.read_bytes() == original


def test_final_adapter_metadata_checksums_cannot_be_bypassed_by_renaming(tmp_path):
    adapter = write_adapter(tmp_path, metadata())
    renamed = adapter.with_name("renamed")
    adapter.rename(renamed)
    with pytest.raises(RuntimeError, match="checksums"):
        describe_adapter(renamed, MODEL, REVISION)
    final = write_adapter(tmp_path / "final", metadata(), checkpoint=False)
    (final / "training_run.json").write_text(json.dumps(metadata("control")))
    with pytest.raises(RuntimeError, match="modified"):
        describe_adapter(final, MODEL, REVISION)


@pytest.mark.parametrize("text,decision", [
    ('{"decision":"abstain","evidence":"Synthetic output."}', "abstain"),
    ('{"decision":"abstain","evidence":', "invalid"),
])
def test_budget_exhaustion_preserves_parser_semantics_and_denominators(tmp_path, text, decision):
    adapter = write_adapter(tmp_path, metadata())
    backend = SyntheticBackend(describe_adapter(adapter, MODEL, REVISION))
    backend.generate = lambda messages: GenerationResult(text=text, generated_tokens=1024, prompt_tokens=20, stopped=False)
    artifact = runner.run_quickeval(CASES[:1], backend, model_id=MODEL, revision=REVISION,
                                    generation=GenerationSettings(max_new_tokens=1024), runtime=RuntimeSettings(device="cpu"),
                                    cases_path="synthetic", full_case_set=False)
    row = artifact["predictions"][0]
    assert row["prediction"]["decision"] == decision
    assert row["generation_status"] == {"stopped": False, "budget_exhausted": True}
    assert artifact["metrics"]["cases"] == 1
    assert v7_compare.parsed_predictions(artifact, CASES[:1])[0]["decision"] == decision


def synthetic_cases():
    positive = copy.deepcopy(next(c for c in CASES if c["expected_decision"] == "finding"))
    negative = copy.deepcopy(next(c for c in CASES if c["expected_decision"] == "no_finding" and c.get("pair_id") == positive["pair_id"]))
    abstain = copy.deepcopy(next(c for c in CASES if c["expected_decision"] == "abstain"))
    cases = [positive, negative, abstain]
    for c in cases:
        c["provenance"]["upstream"] = {"repository": "synthetic/fixture"}
    return cases


def answers(cases, correct):
    result = []
    for c in cases:
        decision = c["expected_decision"] if correct else "no_finding"
        reply = {"decision": decision, "evidence": "Synthetic fixture."}
        if decision == "finding":
            reply.update(c["ground_truth"])
        result.append(parse_model_output(json.dumps(reply), c).prediction)
    return result


def test_generated_deltas_use_all_cases_and_bootstrap_case_pair_and_repository_units():
    cases = synthetic_cases()
    result = v7_compare.generated_comparison(cases, answers(cases, False), answers(cases, True))
    assert result["delta"]["recall"] == result["delta"]["strict_recall"] == 1
    assert result["delta"]["false_positive_rate"] == 0
    assert result["uncertainty"]["recall"]["paired_95_ci"] == [1, 1]
    assert result["uncertainty"]["strict_pair_accuracy"]["repository_cluster_95_ci"] == [1, 1]
    assert result["uncertainty"]["invalid_rate"]["denominator"] == 3
    assert len(result["confusion"]["candidate"]) == 12
    assert sum(result["confusion"]["candidate"].values()) == 3


def test_generated_artifact_tampering_is_rejected(tmp_path):
    adapter = write_adapter(tmp_path, metadata())
    backend = SyntheticBackend(describe_adapter(adapter, MODEL, REVISION))
    artifact = runner.run_quickeval(CASES[:1], backend, model_id=MODEL, revision=REVISION,
                                    generation=GenerationSettings(max_new_tokens=1024), runtime=RuntimeSettings(device="cpu"),
                                    cases_path="synthetic", full_case_set=False)
    wrong = copy.deepcopy(artifact)
    wrong["metrics"]["recall"] = 1
    with pytest.raises(ValueError, match="recomputed"):
        v7_compare.parsed_predictions(wrong, CASES[:1])
    wrong = copy.deepcopy(artifact)
    wrong["predictions"][0]["generated_tokens"] = 5000
    with pytest.raises(ValueError, match="token accounting"):
        v7_compare.parsed_predictions(wrong, CASES[:1])
    with pytest.raises(ValueError, match="missing, duplicated"):
        v7_compare.parsed_predictions({**artifact, "predictions": []}, CASES[:1])


def test_score_bootstrap_preserves_twins_and_matches_known_auc_change():
    cases = synthetic_cases()[:2]
    twins = copy.deepcopy(cases)
    for case in twins:
        case["case_id"] += "-second"
        case["pair_id"] += "-second"
        case["provenance"]["upstream"]["repository"] = "synthetic/second"
    cases += twins
    rows = []
    for correct in (False, True):
        rows.append([{"case_id": c["case_id"], "logprob": {"finding": -1 if (c["expected_decision"] == "finding") == correct else -3,
                        "no_finding": -2, "abstain": -4}} for c in cases])
    result = v7_compare.score_uncertainty(cases, *rows, draws=10000)
    for metric in ("global_auc", "cross_pair_auc", "matched_pair_auc", "strict_ordering"):
        assert result[metric]["delta"] == 1
        assert result[metric]["paired_95_ci"] == [1, 1]
        assert result[metric]["repository_cluster_95_ci"] == [1, 1]


def test_semantic_score_existing_output_is_refused_before_model_loading(tmp_path, monkeypatch):
    adapter = write_adapter(tmp_path / "fixture", metadata())
    source, output = tmp_path / "synthetic-cases.jsonl", tmp_path / "existing.json"
    source.write_text("\n".join(json.dumps(c) for c in CASES[:1]))
    output.write_text("keep")
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": False})
    monkeypatch.setattr(HFBackend, "load", lambda self: pytest.fail("model load was reached"))
    with pytest.raises(ValueError, match="already exists"):
        decision_scores.main(["score", "--model", MODEL, "--revision", REVISION, "--adapter", str(adapter),
                              "--cases", str(source), "--output", str(output)])
    assert output.read_text() == "keep"


def test_semantic_probe_refusal_precedes_governance_and_model_loading(tmp_path):
    from tests.test_dso1_phase1 import _probe_file
    from sentinel.eval import run_model

    adapter = write_adapter(tmp_path / "fixture", metadata())
    probe = _probe_file(tmp_path)
    common = ["--model", MODEL, "--revision", REVISION, "--adapter", str(adapter), "--cases", str(probe),
              "--output", str(tmp_path / "unused.json")]
    with pytest.raises(SystemExit, match="never an adapter"):
        decision_scores.main(["score", *common])
    with pytest.raises(SystemExit) as error:
        run_model.main(common)
    assert error.value.code == 2


def test_legacy_calibration_keeps_nonprotected_symlink_support(tmp_path):
    adapter = write_adapter(tmp_path / "fixture", metadata())
    scores, _ = calibration_for(adapter)
    scores.pop("semantic_contract")
    source, link, output = tmp_path / "legacy.json", tmp_path / "legacy-link.json", tmp_path / "calibration.json"
    source.write_text(json.dumps(scores))
    link.symlink_to(source)
    assert decision_scores.main(["calibrate", str(link), "--max-fpr", ".15", "--output", str(output)]) == 0
    assert "semantic_contract" not in json.loads(output.read_text())


def test_full_primary_report_from_runner_artifacts_and_config_tamper(tmp_path, monkeypatch):
    """All answers/provenance below are synthetic; only external model verification is mocked."""
    from sentinel.eval.g1_compare import Cohort
    from sentinel.eval.io import case_set_sha256
    from sentinel.garden import g1_regions
    from sentinel.train.semantic import _semantic_configs

    cases = []
    for decision, count in (("finding", 113), ("no_finding", 99), ("abstain", 27)):
        template = next(c for c in CASES if c["expected_decision"] == decision)
        for i in range(count):
            case = copy.deepcopy(template)
            case["case_id"] = f"synthetic-{decision}-{i}"
            case.pop("pair_id", None)
            if decision != "abstain" and i < 92:
                case["pair_id"] = f"synthetic-pair-{i}"
            case["source_kind"] = "development"
            case["provenance"]["origin"] = "upstream_derived"
            case["provenance"]["upstream"] = {"source_id": "synthetic-test", "repository": f"synthetic/fixture-{i % 3}",
                "revision": "a" * 40, "file": case["file"], "license": "synthetic-fixture-only",
                "license_status": "reviewed", "redistribution_status": "not_redistributed"}
            cases.append(case)
    configs = _semantic_configs()
    artifacts = []
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "a" * 40, "dirty": False})
    for arm in ("control", "candidate"):
        adapter = write_adapter(tmp_path / arm, metadata(arm))
        identity = describe_adapter(adapter, MODEL, REVISION)
        meta = identity["training_run"]
        cfg = configs[arm]
        meta.update(base_model=cfg.model_id, base_revision=cfg.revision, objective=cfg.objective.as_dict())
        meta["supervision_layer"].update(base_data_sha256=g1_regions.BASE_DATA_SHA256, manifest_sha256=g1_regions.BASE_MANIFEST_SHA256)
        meta["semantic_evaluation"].update(config_sha256=cfg.sha256, protocol_sha256=cfg.data.semantic_protocol_sha256)
        artifact = runner.run_quickeval(cases, SyntheticBackend(identity), model_id=cfg.model_id, revision=cfg.revision,
                                        generation=GenerationSettings(max_new_tokens=1024), runtime=RuntimeSettings(device="cpu"),
                                        cases_path="synthetic-test-only", full_case_set=True)
        assert not artifact["reportable"]  # synthetic plumbing is never real model evidence
        artifacts.append(artifact)
    cohort = Cohort("development", tmp_path / "synthetic.jsonl", "a" * 64, cases)
    with pytest.raises(ValueError, match="not a verified reportable"):
        v7_compare.build_report(*artifacts, cohort)
    # Isolate report aggregation after simulating the already-tested model-verification gate.
    monkeypatch.setattr(v7_compare, "reportability_blockers", lambda artifact, full: [])
    for artifact in artifacts:
        artifact["reportable"] = True
    report = v7_compare.build_report(*artifacts, cohort)
    assert report["cases_sha256"] == case_set_sha256(cases)
    assert report["generated"]["control"]["cases"] == 239
    assert report["generated"]["delta"]["recall"] == 0
    assert report["generated"]["uncertainty"]["pair_accuracy"]["pairs"] == 92
    assert report["decision_scores"]["status"] == "missing"
    assert report["advancement"]["status"] == "not_established"
    score_documents = []
    for artifact in artifacts:
        info = artifact["model"]["adapter"]
        score_documents.append({"scores_version": "1", "semantic_contract": v7_contract.calibration_contract(info),
            "decision_token_ids": info["training_run"]["decision_token_ids"],
            "model": {"id": artifact["model"]["id"], "revision": artifact["model"]["revision"], "dtype": "bfloat16", "quantization": "none",
                      "adapter": {"adapter_model_sha256": info["weights_sha256"], "verification": {"ok": True}}},
            "backend": {"resolved_revision": artifact["model"]["revision"], "loaded_dtype": "bfloat16"}, "git": artifact["git"],
            "cases": {"kind": "development", "sha256": cohort.source_sha256, "case_set_sha256": case_set_sha256(cases), "count": len(cases)},
            "rows": [{"case_id": c["case_id"], "expected": c["expected_decision"], "language": c["language"], "pair_id": c.get("pair_id"),
                      "cwe": c["ground_truth"]["cwe"], "source": c["provenance"]["upstream"]["source_id"],
                      "prefix_greedy": True, "greedy_in_decisions": True,
                      "decision": "no_finding", "logprob": {"finding": -2, "no_finding": -.1, "abstain": -3}}
                     for c in cases]})
        score_documents[-1]["summary"] = decision_scores.summarize(score_documents[-1]["rows"])
    complete = v7_compare.build_report(*artifacts, cohort, *score_documents)
    assert complete["decision_scores"]["status"] == "available"
    assert complete["decision_scores"]["control"]["global_auc"] == .5
    assert complete["decision_scores"]["uncertainty"]["cross_pair_auc"]["paired_95_ci"] == [0, 0]
    missing = copy.deepcopy(score_documents[1])
    missing["rows"][0].update(logprob=None, missing="synthetic score unavailable", decision=None, prefix_greedy=None, greedy_in_decisions=None)
    missing["summary"] = None
    incomplete = v7_compare.build_report(*artifacts, cohort, score_documents[0], missing)
    assert incomplete["decision_scores"]["status"] == "incomplete_scores"
    assert incomplete["decision_scores"]["candidate"]["coverage"] == 238 / 239
    assert incomplete["decision_scores"]["uncertainty"] is None
    grafted = copy.deepcopy(score_documents[1])
    grafted["model"]["adapter"]["adapter_model_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="score provenance"):
        v7_compare.build_report(*artifacts, cohort, score_documents[0], grafted)
    for mutate, message in ((lambda d: d["rows"][0].update(decision="abstain"), "decision contradicts"),
                            (lambda d: d["rows"][0].update(source="wrong"), "source"),
                            (lambda d: d["summary"]["greedy"].update(recall=1), "summary differs")):
        inconsistent = copy.deepcopy(score_documents[1])
        mutate(inconsistent)
        with pytest.raises(ValueError, match=message):
            v7_compare._scores(inconsistent, artifacts[1], cohort)
    inconsistent = copy.deepcopy(missing)
    inconsistent["rows"][1]["decision"] = "abstain"
    with pytest.raises(ValueError, match="decision contradicts"):
        v7_compare._scores(inconsistent, artifacts[1], cohort)
    inconsistent = copy.deepcopy(missing)
    inconsistent["summary"] = score_documents[1]["summary"]
    with pytest.raises(ValueError, match="full-score summary"):
        v7_compare._scores(inconsistent, artifacts[1], cohort)
    altered = copy.deepcopy(artifacts[1])
    altered["model"]["adapter"]["training_run"]["semantic_evaluation"]["config_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="frozen arm configuration"):
        v7_compare.build_report(artifacts[0], altered, cohort)
    altered = copy.deepcopy(artifacts[1])
    altered["model"]["adapter"]["training_run"]["checkpoint_step"] = 1
    with pytest.raises(ValueError, match="two-epoch endpoint"):
        v7_compare.build_report(artifacts[0], altered, cohort)
    altered = copy.deepcopy(artifacts[1])
    altered["runtime"]["torch_version"] = "different-numerical-runtime"
    with pytest.raises(ValueError, match="runtime torch_version"):
        v7_compare.build_report(artifacts[0], altered, cohort)
    altered = copy.deepcopy(artifacts[1])
    altered["runtime"]["kernel_implementations"] = {"synthetic": "different-kernel"}
    with pytest.raises(ValueError, match="runtime kernel_implementations"):
        v7_compare.build_report(artifacts[0], altered, cohort)
