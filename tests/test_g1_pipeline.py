"""Regression coverage for the opt-in G1 layer, encoding, runner and comparison."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from jsonschema.exceptions import ValidationError

from sentinel.eval import g1_compare as compare, g1_contract as contract, g1_preflight, runner
from sentinel.eval.backends import GenerationResult
from sentinel.eval.checkpoint import EvalCheckpoint, IncompatibleCheckpoint
from sentinel.eval.decision_scores import calibration_cases
from sentinel.eval.execution import EvaluationIncomplete
from sentinel.eval.g1_backend import DecisionStep, G1Backend, NonfiniteDecision, RegionBoundary
from sentinel.eval.g1_evaluate import calibration_provenance, choose_calibration
from sentinel.eval.io import case_set_sha256
from sentinel.eval.parse import parse_model_output, parse_region_output
from sentinel.eval.prompt import PROMPT_VERSION, build_messages
from sentinel.garden import g1_regions, render, supervision
from sentinel.train.data import GovernanceError, IGNORE_INDEX, encode_example, load_training_data, region_weight_report
from tests.test_eval_execution import Scripted, run
from tests.train_fixtures import CharTokenizer, GardenWorkdir

RANGE = [{"start_line": 1, "end_line": 1}]
STEM = '{"region": [{"start_line": 1, "end_line": 1}], "decision": "'
REPLY = STEM + 'no_finding", "evidence": "Only visible context."}'
CASE = {"case_id": "c", "language": "python", "file": "demo.py", "context": "Visible context.", "code": "value = 1\nreturn value"}


def test_g1_configs_match_the_corresponding_e2_control():
    for seed in compare.SEEDS:
        new, old = compare.config_for(seed), compare.config_for(seed, legacy=True)
        a, b = new.as_dict(), old.as_dict()
        assert a["data"].pop("supervision_layer") == contract.SUPERVISION_LAYER
        for key in ("run_name", "output_dir"):
            del a[key], b[key]
        assert a == b and new.init_adapter is None and old.training.seed == seed
        assert new.objective.decision_token_weight == 10


def test_renderer_preserves_v2_label_fields_and_leaks_no_target_or_sibling():
    record = {
        "record_id": CASE["case_id"], "input": {k: CASE[k] for k in ("language", "file", "context", "code")},
        "target": {"decision": "finding", "cwe": "CWE-20", "start_line": 1, "end_line": 1,
                   "evidence": "private-evidence-marker", "patch": "private-patch-marker"},
        "localization": {"private": "private-location-marker"},
    }
    candidate = g1_regions.RegionCandidate(((1, 1),), "test")
    rendered = g1_regions.to_region_example(record, candidate)
    assert rendered["messages"][:-1] == build_messages(CASE, contract.PROMPT_VERSION)
    assert rendered["messages"][1] == build_messages(CASE, PROMPT_VERSION)[1]
    assert "private-" not in str(rendered["messages"][:-1])
    reply = json.loads(rendered["messages"][-1]["content"])
    assert list(reply)[:2] == ["region", "decision"]
    assert reply.pop("region") == RANGE
    assert reply == {"decision": "finding", "cwe": "CWE-20", "start_line": 1, "end_line": 1, "evidence": "private-evidence-marker"}


@pytest.mark.parametrize("reply", [
    '{"region": [], "decision": "no_finding"}',
    '{"region": [{"start_line": true, "end_line": 1}], "decision": "no_finding"}',
    '{"region": [{"start_line": 1, "end_line": 3}], "decision": "no_finding"}',
    '{"region": [{"start_line": 1, "end_line": 2}, {"start_line": 2, "end_line": 2}], "decision": "no_finding"}',
    '{"decision": "no_finding", "region": [{"start_line": 1, "end_line": 1}]}',
    REPLY + " extraneous",
    REPLY[:-1],
    REPLY.replace('"decision":', '"decision": "finding", "decision":'),
])
def test_g1_invalid_output_stays_invalid(reply: str):
    assert parse_region_output(reply, CASE).prediction["decision"] == "invalid"


def test_contract_does_not_change_legacy_decision_parser():
    assert parse_region_output(REPLY, CASE).region == ((1, 1),)
    assert parse_model_output(REPLY, CASE).prediction["decision"] == "invalid"
    old = '{"decision": "no_finding", "evidence": "Only visible context."}'
    assert parse_model_output(old, CASE).prediction["decision"] == "no_finding"
    assert parse_region_output(old, CASE).prediction["decision"] == "invalid"


@pytest.fixture
def garden():
    fixture = GardenWorkdir().write()
    try:
        yield fixture
    finally:
        fixture.cleanup()


def test_v7_uses_same_authorized_records_and_does_not_modify_v6(garden, monkeypatch):
    legacy = load_training_data(garden.config_path, approvals=garden.approvals, tasks=("detection", "patch"))
    protected = [garden.committed / "manifest.jsonl", *(garden.workdir / n for n in ("train.jsonl", "train.chat.jsonl", "train.patch.chat.jsonl", "validation.jsonl", "SHA256SUMS"))]
    before = [p.read_bytes() for p in protected]
    monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", legacy.sha256)
    monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", hashlib.sha256(protected[0].read_bytes()).hexdigest())
    kw = dict(approvals=garden.approvals, tasks=("detection", "patch"), supervision_layer=contract.SUPERVISION_LAYER)
    modified = load_training_data(garden.config_path, **kw)
    assert modified == load_training_data(garden.config_path, **kw)
    assert modified.sha256 != legacy.sha256 and modified.supervision_layer["base_data_sha256"] == legacy.sha256
    assert modified.record_ids == legacy.record_ids and modified.examples_by_task == legacy.examples_by_task
    for new, old in zip(modified.train + modified.validation, legacy.train + legacy.validation, strict=True):
        if new["task"] == "patch":
            assert new == old
        else:
            assert new["prompt_version"] == contract.PROMPT_VERSION
            outcome = json.loads(new["messages"][-1]["content"])
            assert outcome.pop("region")
            assert outcome == json.loads(old["messages"][-1]["content"])
    assert [p.read_bytes() for p in protected] == before


def test_governance_and_export_integrity_precede_g1_derivation(garden, monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("G1 derivation was called before checking the source")

    monkeypatch.setattr(g1_regions, "derive_regions", forbidden)
    with pytest.raises(GovernanceError, match="governance"):
        load_training_data(garden.config_path, approvals={}, tasks=("detection", "patch"),
                           supervision_layer=contract.SUPERVISION_LAYER)
    rows = json.loads((garden.workdir / "train.jsonl").read_text().splitlines()[0])
    rows["input"]["context"] = "tampered"
    garden.rewrite_export([rows, *garden.train[1:]])
    with pytest.raises(GovernanceError, match="input"):
        load_training_data(garden.config_path, approvals=garden.approvals, tasks=("detection", "patch"),
                           supervision_layer=contract.SUPERVISION_LAYER)


def test_protected_symlink_is_rejected_before_derivation(garden):
    train = garden.workdir / "train.jsonl"
    protected = garden.workdir / "final_test.jsonl"
    train.rename(protected)
    train.symlink_to(protected)
    with pytest.raises(GovernanceError, match="protected path refused"):
        load_training_data(garden.config_path, approvals=garden.approvals, retain_records=True)


def test_local_review_binds_to_exact_record_and_does_not_invent_coordinates():
    record = {"record_id": "fixed", "split": "train", "kind": "post_fix", "pair_id": "p",
              "localization": {"method": "not_applicable"}, "input": {"code": "verified = 1", "language": "python"},
              "target": {"decision": "no_finding"}}
    digest = supervision.canonical_sha256(record["input"])
    manifest = {"fixed": {**record, "supervision": {"input_sha256": digest}}}
    with pytest.raises(g1_regions.RegionTargetError, match="unresolved"):
        g1_regions.derive_regions([record], manifest, {})
    entry = {"input_sha256": digest, "region": RANGE}
    found, pending, used = g1_regions.derive_regions([record], manifest, {"fixed": entry})
    assert found["fixed"].ranges == ((1, 1),) and not pending and used == {"fixed"}
    with pytest.raises(g1_regions.RegionTargetError, match="digest"):
        g1_regions.derive_regions([record], manifest, {"fixed": {**entry, "input_sha256": "wrong"}})
    with pytest.raises(ValueError, match="outside"):
        g1_regions.derive_regions([record], manifest, {"fixed": {**entry, "region": [{"start_line": 2, "end_line": 2}]}})


def test_regions_reject_identical_inputs_with_contradictory_labels(monkeypatch):
    fixed = {"record_id": "fixed", "split": "train", "kind": "post_fix", "pair_id": "p", "localization": None,
             "input": {"code": "return 1", "language": "python", "file": "demo.py"}, "target": {"decision": "no_finding"}}
    vulnerable = {**fixed, "record_id": "finding", "kind": "vulnerable",
                  "target": {"decision": "finding", "start_line": 1, "end_line": 1, "patch": "fixture"}}
    monkeypatch.setattr(g1_regions.supervision, "patch_eligibility", lambda *a: "not verified")
    found, pending, used = g1_regions.derive_regions([vulnerable, fixed], {"finding": vulnerable, "fixed": fixed},
                                                     {"fixed": {"region": RANGE}}, diagnostic=True)
    assert set(found) == {"finding"} and pending == {"fixed": "identical model input with opposite labels"} and not used


VALUES = ["finding", "no_finding", "abstain"]


@pytest.mark.parametrize("decision", VALUES)
def test_region_first_encoder_locates_and_weights_the_decision_token(decision: str):
    from sentinel.train.trainer import example_losses

    tokenizer = CharTokenizer()
    reply = STEM + decision + '", "evidence": "visible"}'
    example = {"record_id": "encoded", "prompt_version": contract.PROMPT_VERSION,
               "messages": [*build_messages(CASE, contract.PROMPT_VERSION), {"role": "assistant", "content": reply}]}
    encoded = encode_example(tokenizer, example, 4096, "<|im_end|>")
    prompt_tokens = encoded.labels.count(IGNORE_INDEX)
    assert encoded.decision_index == prompt_tokens + len(tokenizer(STEM)["input_ids"])
    assert encoded.labels[encoded.decision_index] == tokenizer(decision)["input_ids"][0]
    weights = region_weight_report([encoded], 10.0)[decision]
    assert weights["median_added_supervised_tokens"] > 0
    assert weights["g1_mean_decision_weight_share"] < weights["e2_mean_decision_weight_share"]

    torch = pytest.importorskip("torch")
    labels = torch.tensor([encoded.labels])
    logits = torch.zeros(1, len(encoded.labels), 256)
    logits[0, encoded.decision_index - 1, labels[0, encoded.decision_index]] = 10
    unweighted, n = example_losses(logits, labels, [encoded], 1.0)[0]
    weighted, _ = example_losses(logits, labels, [encoded], 10.0)[0]
    decision_loss = -logits[0, encoded.decision_index - 1].log_softmax(0)[labels[0, encoded.decision_index]]
    assert float(weighted) == pytest.approx(float((n * unweighted + 9 * decision_loss) / (n + 9)))


class DecodeTokenizer(CharTokenizer):
    def decode(self, tokens, **kwargs):
        return "".join(chr(index - 3) for index in tokens)


def test_boundary_does_not_accept_preselected_decision_inside_last_token():
    tokenizer = DecodeTokenizer()
    boundary = RegionBoundary(tokenizer, 2, [1, 2])
    bits = tokenizer(STEM)["input_ids"]
    assert not any(boundary.observe(token) for token in bits[:-1])
    assert boundary.observe(bits[-1]) and boundary.ranges == ((1, 1),)
    assert boundary.ids == {decision: tokenizer(decision)["input_ids"][0] for decision in VALUES}

    class MergedTokenizer(DecodeTokenizer):
        def decode(self, tokens, **kwargs):
            return STEM + "f"

    merged = RegionBoundary(MergedTokenizer(), 2, [1, 2])
    assert merged.observe(100) and merged.ids is None and "inside" in merged.error


@pytest.mark.parametrize("budget", [None, contract.GenerationBudget(256, 512, 8192)])
@pytest.mark.parametrize("stop_id", [2, 1])
def test_native_generated_region_is_the_exact_prefix_entering_answer_phase(budget, stop_id):
    torch = pytest.importorskip("torch")

    class TensorTokenizer(DecodeTokenizer):
        def __call__(self, value, *, return_tensors=None, **kwargs):
            ids = super().__call__(value, **kwargs)
            if return_tensors is None:
                return ids
            tensor = torch.tensor([ids["input_ids"]])
            return SimpleNamespace(to=lambda _: {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)})

    class Script(G1Backend):
        def _generate_sequence(self, inputs, config, token_offset=0, *, stop_after=None, first_token_processor=None):
            ids = inputs["input_ids"]
            if stop_after:
                region = self._tokenizer(STEM)["input_ids"]
                for token in region:
                    ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
                    done = bool(stop_after(ids, None))
                assert done and config.max_new_tokens == (budget.region_tokens if budget else contract.REGION_TOKEN_LIMIT)
            else:
                assert config.max_new_tokens == (budget.answer_tokens if budget else contract.ANSWER_TOKEN_LIMIT)
                assert self._tokenizer.decode(ids[0, -token_offset:].tolist()) == STEM
                scores = torch.zeros(1, 256)
                scores[0, first_token_processor.decision_ids["no_finding"]] = 2.0
                first_token_processor(ids, scores)
                suffix = self._tokenizer(REPLY[len(STEM):])["input_ids"] + [stop_id]
                ids = torch.cat((ids, torch.tensor([suffix])), dim=1)
            return ids

    settings = runner.GenerationSettings(max_new_tokens=budget.total, region_first_budget=budget) if budget else runner.GenerationSettings()
    backend = Script("m", None, runner.RuntimeSettings(device="cpu"), settings)
    backend._tokenizer, backend._model, backend._stop_ids = TensorTokenizer(), SimpleNamespace(device="cpu"), [2, 1]
    backend._generation_config = SimpleNamespace(max_new_tokens=1)
    result = backend.generate(build_messages({**CASE, "ground_truth": {"region": [{"marker":"hidden"}]}}, contract.PROMPT_VERSION))
    assert result.text == REPLY and result.stopped == (stop_id == 2)
    assert result.region_generation["logprob"]["no_finding"] > result.region_generation["logprob"]["finding"]
    assert result.region_generation["failure"] == (None if stop_id == 2 else "reply did not stop on the native end-of-turn token")
    parsed = parse_region_output(result.text, CASE, generation_error=result.region_generation["failure"])
    assert parsed.prediction["decision"] == ("no_finding" if stop_id == 2 else "invalid")
    assert result.region_generation["ranges"] == RANGE


def test_decision_step_reports_raw_scores_and_applies_bias_only_at_boundary():
    torch = pytest.importorskip("torch")
    prefix = torch.tensor([[1, 2]])
    step = DecisionStep(2, {"finding": 1, "no_finding": 2, "abstain": 3}, 2)
    raw = torch.tensor([[0.0, 0.1, 1.0, -2.0]])
    assert step(prefix[:, :1], raw) is raw and step.logprob is None
    applied = step(prefix, raw)
    assert applied.argmax() == 1 and step.logprob["finding"] < step.logprob["no_finding"]
    with pytest.raises(NonfiniteDecision, match="non-finite"):
        step(prefix, torch.full_like(raw, float("nan")))


class ScriptedG1(Scripted):
    region_first = True
    adapter_info = {
        "path": "test/adapter", "weights_sha256": "a" * 64, "config_sha256": "b" * 64,
        "base_revision": None, "training_run": {"prompt_version": contract.PROMPT_VERSION},
    }
    g1_provenance = {"protocol": compare.PROTOCOL}
    bounds = RANGE

    def generate(self, messages):
        parent = super().generate(messages)
        text = json.dumps({"region": self.bounds, **json.loads(parent.text)})
        trace = {"ranges": self.bounds, "region_tokens": 2, "answer_tokens": 8, "ended_on_turn": True,
                 "logprob": {"finding": -2., "no_finding": -1., "abstain": -3.}, "greedy_in_decisions": True,
                 "missing_score_reason": None, "failure": None}
        return replace(parent, text=text, region_generation=trace)


def test_g1_checkpoint_resume_and_historical_incompatibility(tmp_path):
    checkpoint = EvalCheckpoint(tmp_path / "g1.checkpoint")
    backend = ScriptedG1(stop_after=2)
    with pytest.raises(EvaluationIncomplete) as exc:
        run(backend, checkpoint, prompt_version=contract.PROMPT_VERSION)
    assert exc.value.completed == 2
    with pytest.raises(IncompatibleCheckpoint):
        run(Scripted(), checkpoint)
    resumed = run(ScriptedG1(), checkpoint, prompt_version=contract.PROMPT_VERSION)
    reference = run(ScriptedG1(), prompt_version=contract.PROMPT_VERSION)
    assert resumed["contract"]["parser_version"] == contract.PARSER_VERSION
    assert [row["region_first"] for row in resumed["predictions"]] == [row["region_first"] for row in reference["predictions"]]


def test_region_outside_the_excerpt_invalidates_decision_score():
    backend = ScriptedG1()
    backend.bounds = [{"start_line": 9999, "end_line": 9999}]
    result = run(backend, prompt_version=contract.PROMPT_VERSION)
    assert result["metrics"]["invalid_rate"] == 1
    assert all(row["region_first"]["logprob"] is None and row["region_first"]["missing_score_reason"] for row in result["predictions"])


def test_complete_pair_scoring_and_missingness_and_calibration():
    cases = [{"case_id": str(i), "expected_decision": decision, "pair_id": "pair",
              "provenance": {"upstream": {"repository": "https://github.com/example/demo"}}}
             for i, decision in enumerate(("finding", "no_finding"))]
    rows = [{"case_id": c["case_id"], "expected": c["expected_decision"], "decision": c["expected_decision"], "pair_id": "pair",
             "logprob": {"finding": -2.0, "no_finding": -1.0, "abstain": -6.0}} for c in cases]
    tied = compare.summaries(rows, cases)
    assert tied["strict_wins"] == 0 and tied["ties"] == 1 and tied["matched_pair_auc"] == .5
    rows[0]["logprob"] = None
    incomplete = compare.summaries(rows, cases)
    assert incomplete["unscored_pairs"] == 1 and incomplete["cross_pair_auc"] is None and incomplete["coverage"] == .5
    cohort = compare.Cohort("validation", Path("validation.jsonl"), "dummy", cases)
    no_score = {"predictions": [{"prediction": {"decision": row["decision"]},
                                 "region_first": {"logprob": row["logprob"], "greedy_in_decisions": True,
                                                  "missing_score_reason": None}} for row in rows]}
    with pytest.raises(ValueError, match="missing region-conditioned"):
        choose_calibration(no_score, cohort)


def test_adoption_uses_exact_eight_point_gain_and_complete_coverage():
    cohorts, reference, candidate, regions = {}, {}, {}, {}
    for split, pairs, wins, promoted in (("development", 92, 72, 8), ("validation", 58, 45, 4)):
        cases, old_rows, new_rows = [], [], []
        for i in range(pairs):
            pair_id = f"{split}-{i}"
            for expected, suffix in (("finding", "finding"), ("no_finding", "fixed")):
                case_id = f"{pair_id}-{suffix}"
                case = {"case_id": case_id, "expected_decision": expected, "pair_id": pair_id,
                        "provenance": {"upstream": {"repository": f"example/repo-{i // 3}"}}}
                cases.append(case)
                value = -100 - 4 * i
                for rows, strict_wins in ((old_rows, wins), (new_rows, wins + promoted)):
                    finding = value + (1 if i < strict_wins else -1) if expected == "finding" else value
                    rows.append({"case_id": case_id, "expected": expected, "pair_id": pair_id, "decision": expected,
                                 "logprob": {"finding": finding, "no_finding": -1, "abstain": -5}})
        cohorts[split] = compare.Cohort(split, Path(f"{split}.jsonl"), "dummy", cases)
        reference[split], candidate[split] = old_rows, new_rows
        regions[split] = {case["case_id"]: 1 for case in cases}

    passed = compare.adoption(reference, candidate, cohorts, regions)
    assert passed["passed"] and passed["combined_pairs"] == 150
    assert passed["strict_ordering_improvement"] == pytest.approx(.08)
    assert passed["paired_95_ci"][0] > 0
    assert passed["cross_pair_auc_change"] == {"development": 0.0, "validation": 0.0}

    candidate["development"][2 * 79] = reference["development"][2 * 79]
    failed = compare.adoption(reference, candidate, cohorts, regions)
    assert not failed["passed"] and failed["status"] == "threshold_not_met"
    assert failed["strict_ordering_improvement"] == pytest.approx(11 / 150)

    candidate["validation"][0]["logprob"] = None
    blocked = compare.adoption(reference, candidate, cohorts, regions)
    assert not blocked["passed"] and blocked["status"] == "inconclusive_missing_scores"
    assert blocked["splits"]["validation"]["g1"]["unscored_pairs"] == 1


def test_g1_ranking_uses_legacy_precision_and_calibration_uses_raw_scores():
    cases = [{"case_id": "c", "expected_decision": "finding"}]
    values = {"finding": -.23184478, "no_finding": -2., "abstain": -4.}
    run = {"predictions": [{"prediction": {"decision": "finding"},
                            "region_first": {"logprob": values, "missing_score_reason": None}}]}
    assert compare.generated_rows(run, cases)[0]["logprob"]["finding"] == -.231845
    assert compare.generated_rows(run, cases, round_for_ranking=False)[0]["logprob"] == values


def test_read_only_reference_audit_reports_available_seed_split(monkeypatch):
    bundle = SimpleNamespace(train=[], validation=[])
    monkeypatch.setattr(compare, "read_cohort", lambda bundle, split: SimpleNamespace(name=split))

    def checkpoint(seed, data, *, legacy):
        assert legacy
        if seed == 1234:
            raise FileNotFoundError("missing E2 checkpoint")
        return Path("seed2"), {"weights_sha256": "a" * 64}

    def entry(seed, cohort, path, identity):
        assert seed == 2 and path == Path("seed2")
        if cohort.name == "development":
            raise ValueError("invalid X-S development scores")
        return {"sha256": "b" * 64, "adapter_sha256": identity["weights_sha256"], "metrics": {"strict_wins": 43}}

    monkeypatch.setattr(compare, "_pinned_checkpoint", checkpoint)
    monkeypatch.setattr(compare, "_reference_entry", entry)
    audit = compare.reference_summary(bundle)
    assert audit["1234"]["development"]["error"] == "missing E2 checkpoint"
    assert audit["2"]["development"]["error"] == "invalid X-S development scores"
    assert audit["2"]["validation"]["metrics"]["strict_wins"] == 43
    with pytest.raises(FileNotFoundError, match="missing E2 checkpoint"):
        compare.reference_documents(bundle)


@pytest.mark.parametrize("failure", [None, "schema", "score_kind", "malformed_metadata"])
def test_g1_audit_validates_real_calibration_case_path(garden, monkeypatch, capsys, tmp_path, failure):
    # Match the shell's `g1 audit` entry point with a small, approved Garden export.
    def load_fixture(config, **kwargs):
        return load_training_data(garden.config_path, approvals=garden.approvals, **kwargs)

    data = load_fixture(None, tasks=("detection", "patch"), retain_records=True)
    bundle = data.verified_records
    records_file = garden.workdir / "validation.jsonl"
    monkeypatch.setattr(g1_preflight, "load_training_data", load_fixture)
    monkeypatch.setattr(g1_preflight, "BASE_DATA_SHA256", data.sha256)
    monkeypatch.setattr(g1_preflight, "BASE_MANIFEST_SHA256", bundle.manifest_sha256)
    monkeypatch.setattr(compare, "WORK", garden.workdir)
    monkeypatch.setitem(compare.SPLIT_COUNTS, "validation", (len(bundle.validation), 1))
    monkeypatch.setattr("sys.argv", ["g1_preflight", "--references"])

    cfg = compare.config_for(2, legacy=True)
    adapter = cfg.output_dir / "checkpoints/step-000200/adapter"
    weights = "a" * 64
    monkeypatch.setattr(compare, "_pinned_checkpoint", lambda *args, **kwargs: (adapter, {"weights_sha256": weights}))
    scores = tmp_path / "seed2-validation-scores.json"
    monkeypatch.setattr(compare, "reference_file", lambda seed, *args: scores if seed == 2 else tmp_path / "missing-e2.json")
    reference = {
        "scores_version": "1",
        "model": {"id": cfg.model_id, "revision": cfg.revision, "quantization": "none", "dtype": "bfloat16",
                  "adapter": {"path": str(adapter), "base_revision": cfg.revision,
                              "adapter_model_sha256": weights, "verification": {"ok": True}}},
        "cases": {"kind": "development" if failure == "score_kind" else "calibration",
                  "sha256": hashlib.sha256(records_file.read_bytes()).hexdigest(), "count": len(bundle.validation)},
        "rows": [
            {"case_id": row["record_id"], "expected": row["target"]["decision"], "decision": row["target"]["decision"],
             "language": row["input"]["language"], "pair_id": row["pair_id"], "cwe": row["target"].get("cwe"),
             "logprob": {"finding": -1. if row["target"]["decision"] == "finding" else -3.,
                         "no_finding": -2., "abstain": -4.}}
            for row in bundle.validation
        ],
    }
    if failure == "malformed_metadata":
        reference["backend"] = ["malformed"]
    scores.write_text(json.dumps(reference), encoding="utf-8")

    if failure == "schema":
        to_eval_case = render.to_eval_case

        def malformed_case(record):
            return {**to_eval_case(record), "unexpected_field": "private-content-marker"}

        monkeypatch.setattr(render, "to_eval_case", malformed_case)

    g1_preflight.main()
    stdout = capsys.readouterr().out
    report = json.loads(stdout)
    assert report["splits"]["validation"]["resolved"] == len(bundle.validation)
    assert report["splits"]["train"]["records"] == len(bundle.train)
    assert "private-content-marker" not in stdout
    result = report["step_200_references"]["2"]["validation"]
    if failure == "schema":
        assert "case schema" in result["error"]
    elif failure == "score_kind":
        assert "do not bind to the exact validation case export" in result["error"]
    elif failure == "malformed_metadata":
        assert "error" in result
    else:
        assert result["metrics"]["coverage"] == 1
        assert result["metrics"]["strict_wins"] == 1
        cohort = compare.read_cohort(bundle, "validation")
        assert {case["source_kind"] for case in cohort.cases} == {"calibration"}
        assert cohort.source_sha256 == reference["cases"]["sha256"]


def test_g1_calibration_cases_and_bias_provenance_pass_artifact_schema(garden, tmp_path, monkeypatch):
    cases = calibration_cases(garden.validation)
    cohort = compare.Cohort("validation", garden.workdir / "validation.jsonl", "fixture", cases)
    generation = runner.GenerationSettings(max_new_tokens=contract.REGION_TOKEN_LIMIT + contract.ANSWER_TOKEN_LIMIT)
    cfg = compare.config_for(2)
    adapter = cfg.output_dir / "checkpoints/step-000200/adapter"
    backend = ScriptedG1()
    backend.adapter_info = {**backend.adapter_info, "path": str(adapter), "base_revision": cfg.revision}
    data = SimpleNamespace(sha256="c" * 64, cohort=None)
    receipt = {"fixture": True}
    backend.g1_provenance = {"protocol": compare.PROTOCOL, "seed": 2, "split": "validation", "mode": "greedy",
                             "readiness_sha256": compare.canonical_sha256(receipt), "data_sha256": data.sha256}
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "d" * 40, "dirty": False})
    monkeypatch.setattr(compare, "_pinned_checkpoint", lambda *args, **kwargs: (adapter, backend.adapter_info))
    runtime_description = {**backend.describe(), "resolved_revision": cfg.revision,
                           "foundation_parameter_dtypes": {"bfloat16": 100},
                           "adapter_verification": {"ok": True, "expected_tensors": 2, "loaded_tensors": 2,
                                                    "expected_parameters": 4, "loaded_parameters": 4}}
    monkeypatch.setattr(backend, "describe", lambda: runtime_description)
    runtime = runner.RuntimeSettings()
    validation = runner.run_quickeval(
        cases, backend, model_id=cfg.model_id, revision=cfg.revision, generation=generation, runtime=runtime,
        cases_path=str(cohort.path), prompt_version=contract.PROMPT_VERSION,
    )
    assert validation["cases"]["by_source_kind"] == {"calibration": len(cases)}
    assert validation["cases"]["sha256"] == case_set_sha256(cases)
    validation_path = tmp_path / "validation-run.json"
    runner.write_artifact(validation_path, validation)
    assert compare.model_run(validation_path, cohort, 2, data, receipt) == validation

    wrong_summary = {**validation["cases"], "by_source_kind": {"development": len(cases)}}
    runner.write_artifact(validation_path, {**validation, "cases": wrong_summary})
    with pytest.raises(ValueError, match="not a compatible, verified seed-2 G1 artifact"):
        compare.model_run(validation_path, cohort, 2, data, receipt)

    chosen = choose_calibration(validation, cohort)
    raw = json.dumps(chosen).encode()
    provenance = calibration_provenance(tmp_path / "calibration.json", raw, chosen)
    assert provenance["sha256"] == hashlib.sha256(raw).hexdigest()
    assert provenance["cases"] == {
        "path": str(cohort.path), "sha256": validation["cases"]["sha256"], "count": len(cases), "kind": "calibration",
    }
    calibrated = run(ScriptedG1(), generation=replace(generation, finding_logit_bias=chosen["bias"]),
                     prompt_version=contract.PROMPT_VERSION, calibration=provenance)
    path = tmp_path / "run.json"
    runner.write_artifact(path, calibrated)
    assert runner.load_artifact(path)["calibration"] == provenance

    calibrated["calibration"]["cases"]["kind"] = "development"
    with pytest.raises(ValidationError):
        runner.validate_run_artifact(calibrated)


def test_g1_direct_gpu_entry_points_require_operator_approval(monkeypatch, capsys):
    from sentinel.eval import g1_evaluate
    from sentinel.train import __main__ as train_cli

    monkeypatch.delenv("G1_GPU_APPROVED", raising=False)
    for args in ([], ["--g1-smoke"]):
        with pytest.raises(SystemExit) as exc:
            train_cli.main(["--config", str(compare.config_for(1234).path), *args])
        assert exc.value.code == 2
        assert "separate owner approval" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", ["g1_evaluate", "1234", "development"])
    with pytest.raises(SystemExit) as exc:
        g1_evaluate.main()
    assert exc.value.code == 2
    assert "separate owner approval" in capsys.readouterr().err


def test_g1_training_lock_preserves_checkpoint_after_hard_stop(tmp_path):
    from sentinel.train.g1 import exclusive_training_run

    config = replace(compare.config_for(1234), output_dir=tmp_path)
    with exclusive_training_run(config, resume=False):
        with pytest.raises(RuntimeError, match="another invocation"):
            with exclusive_training_run(config, resume=False):
                pytest.fail("another invocation acquired the lock")
        checkpoint = tmp_path / "checkpoints" / "step-000010"
        checkpoint.mkdir(parents=True)
        (checkpoint / "state.json").write_text("{}", encoding="utf-8")

    assert not (tmp_path / "run.json").exists()
    with pytest.raises(ValueError, match="recover with --resume"):
        with exclusive_training_run(config, resume=False):
            pytest.fail("a fresh run would overwrite a durable checkpoint")
    with exclusive_training_run(config, resume=True):
        assert checkpoint.is_dir()
