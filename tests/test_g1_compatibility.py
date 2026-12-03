import os
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.eval import g1_compatibility as compatibility, g1_contract as contract, runner
from sentinel.eval.backends import HFBackend, GenerationSettings, RuntimeSettings
from sentinel.eval.checkpoint import EvalCheckpoint, IncompatibleCheckpoint
from sentinel.eval.decision_scores import HFDecisionScorer
from sentinel.eval.execution import EvaluationIncomplete
from sentinel.eval.g1_backend import G1Backend, MatchedHFBackend, RegionBoundary
from sentinel.garden.g1_regions import RegionCandidate, to_region_example
from sentinel.train.data import encode_example
from tests.test_eval_execution import run
from tests.test_g1_pipeline import DecodeTokenizer, ScriptedG1, STEM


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
    from transformers import GenerationConfig

    snapshot = Path(os.environ["SENTINEL_FOUNDATION_DIR"])
    tokenizer, identity = compatibility.load_tokenizer(snapshot)
    record, example = target("pinned", 21, "a!b?c% " * 100)
    report = compatibility.audit_split(tokenizer, [example], [record], "<|im_end|>", 4096, identity["stop_ids"])
    assert identity["context_tokens"] == 262144
    assert identity["stop_ids"] == [248046, 248044]
    assert tokenizer.eos_token_id == 248046
    fallback = GenerationConfig.from_pretrained(snapshot, config_file_name="config.json", local_files_only=True,
                                                 _from_model_config=True)
    assert fallback.eos_token_id == tokenizer.eos_token_id
    assert identity["e2_decision_token_ids"] == {"finding": 64919, "no_finding": 2083, "abstain": 365}
    boundary = RegionBoundary(tokenizer, 0, identity["stop_ids"])
    prefix = tokenizer(STEM, add_special_tokens=False)["input_ids"]
    assert not any(boundary.observe(token) for token in prefix[:-1])
    assert boundary.observe(prefix[-1]) and boundary.ids == identity["e2_decision_token_ids"]
    assert report["issues"] == {}
    assert report["above_old_phase_limits"] == {"region": 1, "answer": 1, "either": 1}
    lengths = report["max_phase_tokens"]
    budget = contract.measured_budget(lengths["region"], lengths["answer"], identity["context_tokens"])
    assert encode_example(tokenizer, example, 4096, "<|im_end|>", region_budget=budget).region_first_lengths == (
        lengths["region"], lengths["answer"],
    )


class ChatStopTokenizer(DecodeTokenizer):
    eos_token_id = 2


def test_loaded_qwen_text_adapter_preserves_the_frozen_fallback_eos(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    auto = transformers.AutoModelForCausalLM
    text = transformers.Qwen3_5TextConfig(vocab_size=256, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                         head_dim=8, layer_types=["full_attention"], eos_token_id=1)
    outer = transformers.Qwen3_5Config(text_config=text, eos_token_id=2)
    base = tmp_path / "foundation"
    original = auto.from_config(text)
    assert original.generation_config.eos_token_id == 1
    original.save_pretrained(base)
    outer.save_pretrained(base)
    (base / "generation_config.json").unlink()
    adapter = tmp_path / "lora"
    peft.get_peft_model(original, peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"],
                                                 task_type="CAUSAL_LM")).save_pretrained(adapter)
    loaded = peft.PeftModel.from_pretrained(auto.from_pretrained(base, local_files_only=True), adapter)
    assert loaded.config.eos_token_id == 1
    inherited = loaded.generation_config.eos_token_id
    assert inherited in (1, 2)

    def configure(backend_type):
        backend = backend_type(str(base), None, RuntimeSettings(device="cpu"), GenerationSettings(max_new_tokens=3))
        backend._tokenizer = ChatStopTokenizer()
        if isinstance(backend, MatchedHFBackend):
            backend.expected_stop_ids = [2, 1]
        backend._configure_generation(loaded)
        return backend

    if transformers.__version__ == "5.24.1":
        assert inherited == 2
        assert configure(HFBackend)._stop_ids == [2]  # The AWS regression before normalization.

    def emit_text_eos(input_ids, scores):
        scores.fill_(-torch.inf)
        scores[:, 1] = 0
        return scores

    for backend_type in (MatchedHFBackend, G1Backend):
        backend = configure(backend_type)
        assert backend._stop_ids == backend._generation_config.eos_token_id == [2, 1]
        assert backend.stop_token_compatibility["inherited_eos_token_id"] == inherited
        prompt = torch.tensor([[10, 11]])
        result = loaded.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                 generation_config=backend._generation_config,
                                 logits_processor=transformers.LogitsProcessorList([emit_text_eos]))
        assert result.tolist() == [[10, 11, 1]]
    assert loaded.generation_config.eos_token_id == inherited


@pytest.mark.parametrize("text_eos, inherited, forced_eos", [(3, 2, None), (1, [2, 3], None), (1, 2, 2), (1, None, None)])
def test_live_matched_backend_rejects_an_unverified_eos(text_eos, inherited, forced_eos):
    backend = MatchedHFBackend("fixture", None, RuntimeSettings(device="cpu"), GenerationSettings())
    backend._tokenizer, backend.expected_stop_ids = ChatStopTokenizer(), [2, 1]
    generation = SimpleNamespace(eos_token_id=inherited, forced_eos_token_id=forced_eos)
    model = SimpleNamespace(generation_config=generation,
                            config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(eos_token_id=text_eos)))
    with pytest.raises(ValueError, match=r'"frozen_stop_ids": \[2, 1\].*"inherited_eos_token_id".*"text_eos_token_id"'):
        backend._resolve_stop_ids(model)


def test_e2_decision_id_mismatch_is_distinct_from_the_stop_check():
    backend = MatchedHFBackend("fixture", None, RuntimeSettings(device="cpu"), GenerationSettings())
    backend._tokenizer = ChatStopTokenizer()
    ids = HFDecisionScorer(backend).ids
    with pytest.raises(ValueError, match=r"loaded E2 decision token IDs.*expected .*got"):
        backend.verify_decision_ids("E2", ids, {**ids, "finding": 12})
