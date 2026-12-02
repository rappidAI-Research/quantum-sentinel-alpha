import os
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from sentinel.eval import g1_compatibility as compatibility, g1_contract as contract, runner
from sentinel.eval.checkpoint import EvalCheckpoint, IncompatibleCheckpoint
from sentinel.eval.execution import EvaluationIncomplete
from sentinel.garden.g1_regions import RegionCandidate, to_region_example
from sentinel.train.data import encode_example
from tests.test_eval_execution import run
from tests.test_g1_pipeline import DecodeTokenizer, ScriptedG1


def target(name, span_count, evidence):
    record = {"record_id": name, "input": {"language": "python", "file": "fixture.py", "context": "Fixture.",
                                          "code": "\n".join(f"value_{i} = {i}" for i in range(50))},
              "target": {"decision": "finding", "cwe": "CWE-20", "start_line": 1, "end_line": 1, "evidence": evidence}}
    ranges = tuple((index, index) for index in range(1, span_count * 2, 2))
    return record, to_region_example(record, RegionCandidate(ranges, "fixture"))


def test_audit_measures_both_phases_and_every_sample_before_limits():
    cases = [target("region-only", 20, "Short evidence."), target("answer-only", 1, "Long evidence. " * 47),
             target("both", 20, "Long evidence. " * 47)]
    records, examples = map(list, zip(*cases, strict=True))
    tokenizer = DecodeTokenizer()
    report = compatibility.audit_split(tokenizer, examples, records, "<|im_end|>", 8192, [2, 1])
    assert report["samples"] == report["max_phase_tokens"]["targets_measured"] == 3
    assert report["above_old_phase_limits"] == {"region": 2, "answer": 2, "either": 3}
    assert report["issues"] == {}
    with pytest.raises(ValueError, match=r"G1 target needs region .*?/192 and answer .*?/384"):
        encode_example(tokenizer, examples[-1], 8192, "<|im_end|>")
    region, answer = (report["max_phase_tokens"][key] for key in ("region", "answer"))
    budget = contract.measured_budget(region, answer, 8192)
    assert all(cap >= length * 1.25 and cap % 32 == 0 for cap, length in (
        (budget.region_tokens, region), (budget.answer_tokens, answer),
    ))
    encoded = encode_example(tokenizer, examples[-1], 8192, "<|im_end|>", region_budget=budget)
    assert encoded.region_first_lengths == (region, answer)
    assert len(encoded.input_ids) == report["tasks"]["detection"]["max_sequence_tokens"]
    assert tokenizer.decode(encoded.input_ids[encoded.prompt_tokens:-1]) == examples[-1]["messages"][-1]["content"]

    overlength = compatibility.audit_split(tokenizer, examples, records, "<|im_end|>", 1, [2, 1])
    assert overlength["max_phase_tokens"] == report["max_phase_tokens"]
    assert overlength["tasks"]["detection"]["above_sequence_limit"] == 3
    assert overlength["issues"]["complete training or validation sequence exceeds limit"]["count"] == 3


def test_budgeted_artifact_and_resume_bind_individual_phase_limits(tmp_path):
    class LongG1(ScriptedG1):
        def generate(self, messages):
            result = super().generate(messages)
            trace = {**result.region_generation, "region_tokens": 220, "answer_tokens": 400}
            return replace(result, generated_tokens=620, region_generation=trace)

    budget = contract.GenerationBudget(256, 512, 8192)
    generation = runner.GenerationSettings(max_new_tokens=budget.total, region_first_budget=budget)
    checkpoint = EvalCheckpoint(tmp_path / "checkpoint")
    with pytest.raises(EvaluationIncomplete):
        run(LongG1(stop_after=2), checkpoint, generation=generation, prompt_version=contract.PROMPT_VERSION)
    different = replace(generation, region_first_budget=contract.GenerationBudget(320, 448, 8192))
    with pytest.raises(IncompatibleCheckpoint):
        run(LongG1(), checkpoint, generation=different, prompt_version=contract.PROMPT_VERSION)
    artifact = run(LongG1(), checkpoint, generation=generation, prompt_version=contract.PROMPT_VERSION)
    assert artifact["generation"]["region_first_budget"] == asdict(budget)
    assert artifact["execution"]["fingerprint"]["generation"] == artifact["generation"]
    path = tmp_path / "run.json"
    runner.write_artifact(path, artifact)
    loaded = runner.load_artifact(path)
    loaded["predictions"][0]["region_first"]["region_tokens"] = 257
    with pytest.raises(ValueError, match="exceeds its recorded G1 phase budget"):
        runner.validate_run_artifact(loaded)


@pytest.mark.skipif(not os.environ.get("SENTINEL_FOUNDATION_DIR"), reason="pinned tokenizer files are optional")
def test_cached_pinned_tokenizer_replays_g1_targets_above_both_old_budgets():
    tokenizer, identity = compatibility.load_tokenizer(Path(os.environ["SENTINEL_FOUNDATION_DIR"]))
    record, example = target("pinned", 21, "a!b?c% " * 100)
    report = compatibility.audit_split(tokenizer, [example], [record], "<|im_end|>", 4096, identity["stop_ids"])
    assert identity["context_tokens"] == 262144
    assert identity["stop_ids"] == [248046, 248044]
    assert report["issues"] == {}
    assert report["above_old_phase_limits"] == {"region": 1, "answer": 1, "either": 1}
    lengths = report["max_phase_tokens"]
    budget = contract.measured_budget(lengths["region"], lengths["answer"], identity["context_tokens"])
    assert encode_example(tokenizer, example, 4096, "<|im_end|>", region_budget=budget).region_first_lengths == (
        lengths["region"], lengths["answer"],
    )
