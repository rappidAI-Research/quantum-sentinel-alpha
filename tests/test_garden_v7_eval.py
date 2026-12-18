"""CPU protocol tests with synthetic metadata/outputs, not trained-model validation."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from sentinel.eval import decision_scores, g1_contract, runner
from sentinel.eval.backends import GenerationResult, GenerationSettings, HFBackend, RuntimeSettings, describe_adapter
from sentinel.eval.compare import comparability
from sentinel.eval.io import load_jsonl
from sentinel.eval.parse import PARSER_VERSION, parse_model_output
from sentinel.eval.prompt import PROMPT_VERSION, build_messages
from sentinel.eval.run_model import load_calibration
from sentinel.eval.v7_contract import VERSION, calibration_contract, row_identity, score_row_identity
from sentinel.train.config import NORMALIZED_OBJECTIVE, SEMANTIC_LAYER
from sentinel.train.data import DECISION_PREFIX
from sentinel.train.trainer import supervision_prompt_version
from tests.train_fixtures import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "synthetic/metadata-only"
REVISION = "1" * 40
CASES = load_jsonl(ROOT / "eval/sentinelbench/quickeval_v1.jsonl")


def metadata(arm="candidate"):
    layer = {"layer": SEMANTIC_LAYER, "prompt_version": PROMPT_VERSION, "arm": arm,
             "base_data_sha256": "a" * 64, "manifest_sha256": "b" * 64,
             "sidecar_sha256": "c" * 64, "review_sha256": "d" * 64, "cohort_sha256": "e" * 64,
             "cohort_manifest": {"synthetic_test": True}, "status": "preview_requires_explicit_activation"}
    return {"base_model": MODEL, "base_revision": REVISION, "prompt_version": supervision_prompt_version(layer),
            "data_sha256": "f" * 64, "supervision_layer": layer,
            "objective": {"normalization": NORMALIZED_OBJECTIVE, "decision_group_share": 0.2},
            "encoding_digests": {"train": "2" * 64, "validation": "3" * 64}, "activation_sha256": "4" * 64,
            "readiness_sha256": "5" * 64, "checkpoint_step": 2,
            "decision_token_ids": decision_scores.decision_token_ids(CharTokenizer()),
            "semantic_evaluation": {"version": VERSION, "config_sha256": "8" * 64, "protocol_sha256": "9" * 64,
                "primary_step": 2, "validation_source_sha256": "6" * 64, "validation_cases_sha256": "7" * 64,
                "validation_count": 146, "validation_rows_sha256": row_identity(calibration_rows()),
                "validation_score_rows_sha256": score_row_identity(calibration_rows())}}


def write_adapter(tmp_path, training=None, *, checkpoint=True):
    adapter = tmp_path / "step-000001" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": MODEL, "revision": REVISION}))
    (adapter / "adapter_model.safetensors").write_bytes(b"not real weights; metadata test only")
    if training is not None:
        (adapter / "training_run.json").write_text(json.dumps(training))
    if checkpoint:
        checksums = {"adapter/" + p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in adapter.iterdir()}
        (adapter.parent / "checksums.json").write_text(json.dumps(checksums))
    elif training is not None:
        (adapter / "checksums.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in adapter.iterdir()}))
    return adapter


@pytest.mark.parametrize("arm", ["control", "candidate"])
def test_semantic_metadata_uses_existing_hf_decision_first_contract_without_loading(tmp_path, arm):
    adapter = write_adapter(tmp_path, metadata(arm))
    generation, runtime = GenerationSettings(max_new_tokens=1024), RuntimeSettings(device="cpu")
    backend = HFBackend(MODEL, REVISION, runtime, generation, adapter)
    assert backend._model is None and backend._tokenizer is None
    assert backend.adapter_info["training_run"]["supervision_layer"]["arm"] == arm
    assert backend.adapter_info["training_run_sha256"] == hashlib.sha256((adapter / "training_run.json").read_bytes()).hexdigest()
    assert generation.region_first_budget is None and generation.controlled_reasoning is None
    assert generation.enable_thinking is False and generation.do_sample is False
    runner.check_adapter_prompt(backend, PROMPT_VERSION)
    assert runner._parser_version(PROMPT_VERSION) == PARSER_VERSION
    assert runner._parser_version(PROMPT_VERSION) != g1_contract.PARSER_VERSION
    backend._tokenizer = CharTokenizer()
    scorer = decision_scores.HFDecisionScorer(backend)
    assert scorer.prefix == backend._tokenizer(DECISION_PREFIX)["input_ids"]
    assert len(set(scorer.ids.values())) == 3
    with pytest.raises(ValueError, match="G1"):
        runner.check_adapter_prompt(backend, g1_contract.PROMPT_VERSION)
    with pytest.raises(ValueError, match="same prompt"):
        runner.check_adapter_prompt(backend, "quickeval-review-v1")


@pytest.mark.parametrize("change", [
    lambda m: m.update(prompt_version=g1_contract.PROMPT_VERSION),
    lambda m: m["supervision_layer"].update(prompt_version=g1_contract.PROMPT_VERSION),
    lambda m: m["supervision_layer"].update(layer="unknown-future-layer"),
    lambda m: m["supervision_layer"].update(arm="unreviewed"),
    lambda m: m.update(base_revision="9" * 40),
])
def test_mismatched_metadata_fails_before_backend_model_load(tmp_path, change):
    training = metadata()
    change(training)
    adapter = write_adapter(tmp_path, training)
    with pytest.raises(ValueError):
        HFBackend(MODEL, REVISION, RuntimeSettings(), GenerationSettings(max_new_tokens=1024), adapter)


@pytest.mark.parametrize("change", ["edit", "remove", "inject"])
def test_checkpoint_metadata_integrity_is_checked_with_weights(tmp_path, change):
    adapter = write_adapter(tmp_path, metadata() if change != "inject" else None)
    run_file = adapter / "training_run.json"
    if change == "remove":
        run_file.unlink()
    else:
        run_file.write_text(json.dumps(metadata("control")))
    with pytest.raises(ValueError, match="training_run.json.*does not match"):
        describe_adapter(adapter, MODEL, REVISION)


def test_legacy_adapter_without_supervision_metadata_keeps_contract(tmp_path):
    adapter = write_adapter(tmp_path)
    backend = HFBackend(MODEL, REVISION, RuntimeSettings(), GenerationSettings(max_new_tokens=1024), adapter)
    assert backend.adapter_info["training_run"] is None
    assert "training_run_sha256" not in backend.adapter_info
    runner.check_adapter_prompt(backend, PROMPT_VERSION)


def fingerprint(backend):
    return runner.evaluation_fingerprint(CASES[:1], backend, model_id=MODEL, revision=REVISION,
                                         generation=GenerationSettings(max_new_tokens=1024), runtime=RuntimeSettings(), prompt_version=PROMPT_VERSION,
                                         calibration=None, coding_suite=None)


def test_same_weights_with_changed_semantic_provenance_cannot_resume_same_run(tmp_path):
    adapter = write_adapter(tmp_path / "first", metadata(), checkpoint=False)
    first = HFBackend(MODEL, REVISION, RuntimeSettings(), GenerationSettings(max_new_tokens=1024), adapter)
    second_adapter = write_adapter(tmp_path / "second", metadata("control"), checkpoint=False)
    second = HFBackend(MODEL, REVISION, RuntimeSettings(), GenerationSettings(max_new_tokens=1024), second_adapter)
    assert first.adapter_info["weights_sha256"] == second.adapter_info["weights_sha256"]
    assert fingerprint(first)["model"] != fingerprint(second)["model"]
    assert runner._fingerprint_sha256(fingerprint(first)) != runner._fingerprint_sha256(fingerprint(second))


@pytest.mark.parametrize("decision", ["finding", "no_finding", "abstain"])
def test_semantic_evidence_uses_unchanged_parser_and_no_oracle_prompt(decision):
    case = copy.deepcopy(CASES[0])
    reply = {"decision": decision}
    if decision == "finding":
        reply.update(cwe="CWE-89", start_line=1, end_line=1)
    reply["evidence"] = "Synthetic reviewed evidence using visible code only."
    parsed = parse_model_output(json.dumps(reply), case)
    assert parsed.error is None and parsed.prediction["decision"] == decision
    assert parsed.evidence == reply["evidence"]
    before = build_messages(case)
    case.update(expected_decision=decision, semantic_sidecar={"secret": "must-not-enter-prompt"}, ground_truth={"cwe": "CWE-999"})
    assert build_messages(case) == before


def calibration_rows():
    templates = [
        {"case_id": "positive", "expected": "finding", "pair_id": "pair", "decision": "finding", "prefix_greedy": True,
         "greedy_in_decisions": True, "logprob": {"finding": -0.1, "no_finding": -2, "abstain": -3}},
        {"case_id": "negative", "expected": "no_finding", "pair_id": "pair", "decision": "no_finding", "prefix_greedy": True,
         "greedy_in_decisions": True, "logprob": {"finding": -2, "no_finding": -0.1, "abstain": -3}},
    ]
    return [{**templates[i % 2], "case_id": f"synthetic-{i}", "pair_id": f"synthetic-pair-{i // 2}",
             "language": "python", "cwe": "CWE-89" if i % 2 == 0 else None, "source": "synthetic-fixture"} for i in range(146)]


def calibration_for(adapter):
    rows = calibration_rows()
    identity = describe_adapter(adapter, MODEL, REVISION)
    scores = {"scores_version": "1", "summary": decision_scores.summarize(rows),
              "model": {"id": MODEL, "revision": REVISION, "quantization": "none", "dtype": "bfloat16",
                         "adapter": {"adapter_model_sha256": identity["weights_sha256"], "verification": {"ok": True}}},
              "backend": {"resolved_revision": REVISION, "loaded_dtype": "bfloat16"},
              "git": {"commit": "a" * 40, "dirty": False},
              "cases": {"kind": "calibration", "path": "synthetic/validation.jsonl", "count": 146, "sha256": "6" * 64,
                        "case_set_sha256": "7" * 64}, "rows": rows,
              "semantic_contract": calibration_contract(identity), "decision_token_ids": identity["training_run"]["decision_token_ids"]}
    return scores, decision_scores.calibration_document(scores, 0.15)


def test_calibration_exact_adapter_and_validation_source_checks_remain(tmp_path):
    adapter = write_adapter(tmp_path, metadata())
    scores, document = calibration_for(adapter)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(document))
    provenance, bias = load_calibration(path, MODEL, REVISION, RuntimeSettings(), adapter)
    assert provenance["cases"]["kind"] == "calibration"
    assert GenerationSettings(finding_logit_bias=bias).finding_logit_bias == bias
    for kind in ("development", "private_holdout", "final_test", "external_benchmark"):
        invalid = copy.deepcopy(scores)
        invalid["cases"]["kind"] = kind
        with pytest.raises(ValueError, match="calibration set"):
            decision_scores.calibration_document(invalid, 0.15)
    for split in ("train", "holdout_reserved", "temporal_quarantine"):
        with pytest.raises(ValueError, match="training-validation"):
            decision_scores.calibration_cases([{"record_id": "test", "split": split}])
    for role in decision_scores.PROTECTED_ROLES:
        with pytest.raises(ValueError, match="training-validation"):
            decision_scores.calibration_cases([{"record_id": "test", "split": "validation", "evaluation_role": role}])
    with pytest.raises(ValueError, match="another model setup"):
        decision_scores.check_calibration(document, model_id=MODEL, revision=REVISION, quantization="none", dtype="bfloat16", adapter_weights_sha256="0" * 64)
    with pytest.raises(ValueError, match="final-test/holdout"):
        decision_scores.refuse_protected_cases([{"case_id": "test", "source_kind": "private_holdout"}])


class SyntheticBackend:
    """Exercises artifact plumbing only; intentionally never reportable."""
    name = "synthetic"

    def __init__(self, adapter_info):
        self.adapter_info = adapter_info

    def load(self):
        pass

    def generate(self, messages):
        return GenerationResult(text='{"decision": "abstain", "evidence": "Synthetic output."}', prompt_tokens=20, generated_tokens=10, stopped=True)

    def describe(self):
        return {"backend": self.name, "resolved_revision": None, "loaded_dtype": "bfloat16"}

    def peak_vram_gib(self):
        return None


def test_artifact_schema_accepts_semantic_identity_without_claiming_real_validation(tmp_path):
    adapter = write_adapter(tmp_path, metadata())
    backend = SyntheticBackend(describe_adapter(adapter, MODEL, REVISION))
    artifact = runner.run_quickeval(CASES[:1], backend, model_id=MODEL, revision=REVISION, generation=GenerationSettings(max_new_tokens=1024),
                                    runtime=RuntimeSettings(device="cpu"), cases_path="synthetic", full_case_set=False)
    runner.validate_run_artifact(artifact)
    assert not artifact["reportable"]
    assert artifact["model"]["adapter"]["training_run"]["supervision_layer"]["layer"] == SEMANTIC_LAYER
    assert artifact["contract"]["parser_version"] == PARSER_VERSION
    assert "g1" not in artifact["execution"]["fingerprint"]
    altered = copy.deepcopy(artifact)
    altered["cases"]["sha256"] = "0" * 64
    assert any("cases.sha256" in p for p in comparability(artifact, altered)[0])
    altered = copy.deepcopy(artifact)
    altered["generation"]["max_new_tokens"] += 1
    assert any("generation" in p for p in comparability(artifact, altered)[0])
    altered = copy.deepcopy(artifact)
    altered["contract"]["parser_version"] = g1_contract.PARSER_VERSION
    assert any("parser_version" in p for p in comparability(artifact, altered)[0])
