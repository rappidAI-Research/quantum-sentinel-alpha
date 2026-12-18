"""Q0/Q1 foundation transfer: pins, configuration identity, tokenizer and template, decision scoring, masks,
exposure, checkpoint integrity and resume, evaluation comparability and the untouched Ornith history."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import pytest
import yaml

from sentinel.eval import decision_scores as scores, e2plus, e3_heads as heads, g0, g1_compatibility, q, runner
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.execution import StopController
from sentinel.eval.prompt import PROMPT_VERSION, build_messages
from sentinel.foundation_model import FOUNDATION_CONFIG, load_foundation, validate_foundation
from sentinel.hf_revision import QWEN_FOUNDATION_CONFIG, pinned_digests
from sentinel.train import q1, trainer
from sentinel.train.config import E2_CONFIG, Q1_CONFIG, Q1_RUN_NAME, load_train_config
from sentinel.train.data import EncodedExample, TrainingData, encoding_sha256
from tests.test_dso2_archive import put
from tests.test_g0 import FixtureBackend, bundle, original_e2, verified  # noqa: F401  pytest fixtures

QWEN = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
ORNITH = ("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53")


# --------------------------------------------------------------------------------------------
# Foundation pins and configuration identity (no torch, no network)
# --------------------------------------------------------------------------------------------


def test_qwen_is_a_separately_pinned_experiment_and_ornith_stays_selected(tmp_path, monkeypatch):
    qwen = load_foundation(QWEN_FOUNDATION_CONFIG)
    validate_foundation(qwen)
    assert (qwen.model_id, qwen.revision, qwen.status, qwen.license) == (*QWEN, "experimental", "Apache-2.0")
    ornith = load_foundation()
    assert (ornith.model_id, ornith.revision, ornith.status) == (*ORNITH, "selected")
    digests = pinned_digests(*QWEN)
    shards = {f"model.safetensors-{i:05d}-of-00004.safetensors" for i in range(1, 5)}
    assert shards | {"config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                     "chat_template.jinja", "vocab.json", "merges.txt"} == set(digests)
    assert all(digests[name].size > 3 * 10**9 for name in shards)
    assert pinned_digests(*ORNITH) is not None and pinned_digests(QWEN[0], "0" * 40) is None
    tokenizer_files = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}
    assert all(pinned_digests(*QWEN)[n].sha256 == pinned_digests(*ORNITH)[n].sha256 for n in tokenizer_files)
    assert pinned_digests(*QWEN)["chat_template.jinja"].sha256 != pinned_digests(*ORNITH)["chat_template.jinja"].sha256
    document = yaml.safe_load(FOUNDATION_CONFIG.read_text())
    document["foundation_status"] = "experimental"
    path = tmp_path / "foundation.yaml"
    path.write_text(yaml.safe_dump(document))
    load_foundation(path)  # another file may be experimental
    import sentinel.foundation_model as foundation_model

    monkeypatch.setattr(foundation_model, "FOUNDATION_CONFIG", path)
    with pytest.raises(ValueError, match="selected"):  # but never the selected foundation file itself
        foundation_model.load_foundation(path)


def test_q1_is_the_frozen_e2_configuration_on_qwen_and_e2_is_unchanged():
    config, e2 = load_train_config(Q1_CONFIG), load_train_config(E2_CONFIG)
    identity = q1.check_config(config)
    assert identity["changed_keys"] == ["foundation", "output_dir", "run_name"] and config.run_name == Q1_RUN_NAME
    assert (config.model_id, config.revision) == QWEN and (e2.model_id, e2.revision) == ORNITH
    assert (config.data, config.quantization, config.lora, config.training, config.objective) == (
        e2.data, e2.quantization, e2.lora, e2.training, e2.objective)
    assert config.output_dir != e2.output_dir and e2.sha256 == identity["e2_config_sha256"]
    assert (config.lora.rank, config.lora.alpha, config.lora.dropout, config.lora.expected_target_count) == (16, 32, .05, 200)
    assert (config.training.learning_rate, config.training.gradient_accumulation_steps, config.training.num_epochs,
            config.objective.decision_token_weight, config.data.max_seq_len) == (1e-4, 16, 2, 10.0, 4096)
    with pytest.raises(ValueError, match="exact committed Q1"):
        q1.check_config(replace(config, training=replace(config.training, learning_rate=2e-4)))
    with pytest.raises(ValueError, match="exact committed Q1"):
        q1.check_config(e2)


# --------------------------------------------------------------------------------------------
# The real pinned tokenizer files (downloaded by the inference-cpu CI job)
# --------------------------------------------------------------------------------------------


def _tokenizer_dirs():
    qwen, ornith = os.environ.get("QWEN_FOUNDATION_DIR"), os.environ.get("SENTINEL_FOUNDATION_DIR")
    if not qwen or not ornith:
        pytest.skip("the pinned Qwen and Ornith tokenizer files are provided by the inference-cpu CI job")
    pytest.importorskip("transformers")
    return Path(qwen), Path(ornith)


def test_real_qwen_tokenizer_scores_three_single_token_decisions_and_renders_e2_prompts_like_ornith():
    from sentinel.train.data import DECISION_PREFIX

    qwen_dir, ornith_dir = _tokenizer_dirs()
    tokenizer, proof = g1_compatibility.load_tokenizer(qwen_dir, offline=True, config=load_train_config(Q1_CONFIG))
    ornith, ornith_proof = g1_compatibility.load_tokenizer(ornith_dir, offline=True, config=load_train_config(E2_CONFIG))
    assert proof["e2_decision_token_ids"] == ornith_proof["e2_decision_token_ids"]
    assert len(set(proof["e2_decision_token_ids"].values())) == 3 and proof["stop_ids"] == ornith_proof["stop_ids"]
    assert tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"] == [proof["stop_ids"][0]]
    for decision, token in proof["e2_decision_token_ids"].items():
        full = tokenizer(f'{DECISION_PREFIX}{decision}"', add_special_tokens=False)["input_ids"]
        assert full[len(tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])] == token
    case = {"case_id": "c", "language": "go", "file": "main.go", "context": None,
            "code": "func h(w http.ResponseWriter, r *http.Request) {\n\tdb.Query(\"SELECT \" + r.URL.Query().Get(\"q\"))\n}"}
    messages = build_messages(case, PROMPT_VERSION)
    for thinking in (False, True):
        a = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        b = ornith.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        assert a == b
    assert a.endswith("<|im_start|>assistant\n<think>\n")
    direct = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert direct.endswith(q.NON_THINKING_SUFFIX)
    reply = '{"decision": "finding", "cwe": "CWE-89", "start_line": 2, "end_line": 2, "evidence": "query concatenation"}'
    data = SimpleNamespace(train=[{"record_id": "c", "task": "detection", "messages": [*messages, {"role": "assistant", "content": reply}]}],
                           validation=[])
    _, report = q1.token_audit(tokenizer, data, proof, load_train_config(Q1_CONFIG))
    _, ornith_report = q1.token_audit(ornith, data, ornith_proof, load_train_config(E2_CONFIG))
    assert report["train"]["encoding_sha256"] == ornith_report["train"]["encoding_sha256"]
    assert report["train"]["decisions"] == {"finding": 1}


# --------------------------------------------------------------------------------------------
# Readiness, masks and exposure on the governed fixture
# --------------------------------------------------------------------------------------------


def test_readiness_audits_every_example_reports_exposure_and_refuses_silent_drops(bundle, monkeypatch):
    old, base, *_ = bundle
    from tests.test_dso2_p2_tokens import Tokenizer

    tokenizer, proof = Tokenizer(), old["proof"]
    monkeypatch.setattr(q1, "load_data", lambda _config: base)
    monkeypatch.setattr(g1_compatibility, "load_tokenizer", lambda *_a, **_k: (tokenizer, proof))
    per_epoch = -(-len(base.train) // 16)
    monkeypatch.setattr(q1, "SCHEDULE", {"steps_per_epoch": per_epoch, "total_steps": 2 * per_epoch})
    config = load_train_config(Q1_CONFIG)
    data, receipt = q1.readiness(config)
    assert data.q1["foundation"] == f"{QWEN[0]}@{QWEN[1]}" and data.readiness_sha256 == canonical_sha256(receipt)
    assert data.encoding_digests == receipt["encoding_digests"] and receipt["schedule"]["total_steps"] == 2 * per_epoch
    assert receipt["ornith_comparison"]["train"]["identical_encoding"] and receipt["ornith_comparison"]["decision_token_ids_equal"]
    exposure, n = receipt["exposure"]["200"], len(base.train)
    full_epochs, steps = divmod(200, per_epoch)  # each epoch ends with a short accumulation window
    assert sum(v["examples"] for v in exposure.values()) == full_epochs * n + min(steps * 16, n)
    assert set(exposure) <= {"original_slot/detection", "original_slot/patch"}
    audit = receipt["token_audit"]["train"]
    assert audit["tasks"]["detection"]["count"] == sum(1 for e in base.train if e["task"] == "detection")
    assert sum(audit["decisions"].values()) == audit["tasks"]["detection"]["count"]
    short = replace(config, data=replace(config.data, max_seq_len=40))
    _, clipped = q1.token_audit(tokenizer, base, proof, short)
    assert clipped["train"]["overlength"]  # reported, never dropped silently
    monkeypatch.setattr(q1, "token_audit", lambda *a: ({"train": base.train}, clipped))
    with pytest.raises(ValueError, match="overlength"):
        q1.readiness(config)


# --------------------------------------------------------------------------------------------
# Trainer: Step-200 pause with the full 346-step schedule, exact resume, checkpoint selection
# --------------------------------------------------------------------------------------------


def _tiny_q1(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM
    from sentinel.eval import cache_validation, preflight

    model_path = tmp_path / "synthetic-cpu-model"
    LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=1, name_or_path=str(model_path)).save_pretrained(model_path)
    base = load_train_config(Q1_CONFIG)
    config = replace(base, output_dir=tmp_path / "q1", model_id=str(model_path),
                     lora=replace(base.lora, rank=2, expected_target_count=7),
                     quantization=replace(base.quantization, mode="none", compute_dtype="float32"),
                     training=replace(base.training, gradient_accumulation_steps=1, gradient_checkpointing=False,
                                      save_every_steps=100, eval_every_steps=100))

    def loader(_):
        model = LlamaForCausalLM(LlamaConfig.from_pretrained(model_path))
        model.name_or_path = str(model_path)
        model.config.use_cache = True  # as Qwen ships it; Q1 must turn it off for training
        return model, SimpleNamespace(pad_token_id=0, eos_token_id=2)

    rows = [EncodedExample(f"fixture-{i}", [1, (i % 7) + 3, 10, 11, 2], [-100, -100, 10, 11, 2], task="detection",
                           prompt_tokens=2, decision_index=2, decision="finding") for i in range(173)]
    digests = {"train": encoding_sha256(rows), "validation": encoding_sha256(rows[:1])}
    binding = {"protocol": q1.PROTOCOL, "foundation": f"{config.model_id}@{config.revision}", "config_sha256": config.sha256}
    data = TrainingData(rows, rows[:1], "a" * 64, tuple(r.record_id for r in rows), 1, readiness_sha256="b" * 64,
                        encoding_digests=digests, q1=binding)
    monkeypatch.setenv("Q1_TRAIN_APPROVED", "1")
    monkeypatch.setattr(trainer, "git_state", lambda _: {"commit": "f" * 40, "dirty": False})
    monkeypatch.setattr(trainer, "encode_all", lambda _tok, examples, *_a, **_k: (examples, []))
    monkeypatch.setattr(preflight, "placement", lambda _: {"parameters_by_device": {"cuda": 1}, "offloading": False})
    monkeypatch.setattr(cache_validation, "selected_kernels", lambda _: dict.fromkeys("abcd", "synthetic.optimized"))
    options = dict(model_loader=loader, revision_verifier=lambda cfg: {"revision": cfg.revision}, project_root=Path("."),
                   log=lambda _: None)
    return config, data, options


def test_q1_pauses_at_200_with_the_346_step_schedule_and_resumes_exactly(tmp_path, monkeypatch):
    config, data, options = _tiny_q1(tmp_path, monkeypatch)  # skips without torch and peft
    import torch
    from safetensors.torch import load_file

    paused = trainer.train(config, data, stop_at_step=200, **options)
    full = trainer.train(replace(config, output_dir=tmp_path / "uninterrupted"), data, **options)
    assert paused["status"] == "paused" and paused["state"]["step"] == 200
    assert paused["schedule"] == full["schedule"] == {"steps_per_epoch": 173, "total_steps": 346}
    assert paused["foundation"]["training_use_cache"] is False and paused["data"]["q1"] == data.q1
    adapter, identity = q.q1_checkpoint(config, data, 200)
    reference = tmp_path / "uninterrupted/checkpoints/step-000200/adapter/adapter_model.safetensors"
    assert (adapter / "adapter_model.safetensors").read_bytes() == reference.read_bytes()
    meta = json.loads((adapter / "training_run.json").read_text())
    assert meta["checkpoint_step"] == 200 and meta["q1"] == data.q1 and meta["prompt_version"] == PROMPT_VERSION
    with pytest.raises(ValueError, match="Step-346"):
        q.q1_checkpoint(config, data, 346)
    with pytest.raises(ValueError, match="fresh run directory|saved checkpoint"):
        trainer.train(config, data, stop_at_step=200, **options)
    resumed = trainer.train(config, data, resume=True, **options)
    assert resumed["status"] == "completed" and resumed["state"]["step"] == 346
    final = load_file(str(config.output_dir / "adapter/adapter_model.safetensors"))
    straight = load_file(str(tmp_path / "uninterrupted/adapter/adapter_model.safetensors"))
    assert all(torch.equal(value, straight[key]) for key, value in final.items())
    assert q.q1_checkpoint(config, data, 346)[1]["checkpoint_step"] == 346
    assert q.q1_checkpoint(config, data, 200)[0] == adapter  # Step 200 stays selectable after completion
    other = replace(data, readiness_sha256="c" * 64)
    with pytest.raises(RuntimeError, match="different"):
        q.q1_checkpoint(config, other, 200)
    state = adapter.parent / "trainer_state.pt"
    state.write_bytes(state.read_bytes() + b"tampered")
    with pytest.raises(RuntimeError, match="modified"):
        q.q1_checkpoint(config, data, 200)


def test_q1_training_needs_approval_and_the_bound_readiness(tmp_path, monkeypatch):
    config, data, options = _tiny_q1(tmp_path, monkeypatch)
    monkeypatch.delenv("Q1_TRAIN_APPROVED")
    with pytest.raises(ValueError, match="Q1_TRAIN_APPROVED"):
        trainer.train(config, data, stop_at_step=200, **options)
    monkeypatch.setenv("Q1_TRAIN_APPROVED", "1")
    with pytest.raises(ValueError, match="bound CPU readiness"):
        trainer.train(config, replace(data, q1=None), stop_at_step=200, **options)


# --------------------------------------------------------------------------------------------
# Evaluation: foundation and adapter arms through the shared pipeline, reports and comparisons
# --------------------------------------------------------------------------------------------


def _qwen_adapter(tmp_path):
    adapter = tmp_path / "qwen-adapter" / "adapter"
    put(adapter / "adapter_config.json", {"base_model_name_or_path": QWEN[0], "revision": QWEN[1]})
    put(adapter / "training_run.json", {"prompt_version": PROMPT_VERSION, "base_model": QWEN[0], "base_revision": QWEN[1]})
    (adapter / "adapter_model.safetensors").write_bytes(b"tiny Qwen fixture adapter")
    return adapter


def test_q_stages_evaluate_foundations_and_adapters_identically_and_compare_them(bundle, tmp_path, monkeypatch):
    old, base, *_ = bundle
    monkeypatch.setattr(q, "ROOT", tmp_path / "q")
    monkeypatch.setattr(heads, "REPLICATES", 30)
    work = g0.inputs()
    configs = {"qwen": load_train_config(Q1_CONFIG), "ornith": load_train_config(E2_CONFIG)}
    proof = {**old["proof"], "stop_ids": old["proof"]["stop_ids"]}

    class Backend(FixtureBackend):
        def __init__(self, cfg, adapter, runtime, generation, tokens, effective_stops):
            super(FixtureBackend, self).__init__()  # the scripted base; FixtureBackend itself requires an adapter
            self.cfg, self.model_id, self.revision = cfg, cfg.model_id, cfg.revision
            from sentinel.eval.backends import describe_adapter
            self.adapter_info = describe_adapter(adapter, cfg.model_id, cfg.revision) if adapter else None
            self.runtime, self.generation, self.effective_stops = runtime, generation, effective_stops
            self.loaded, self._model, self.adapter = False, None, adapter
            self.trained = adapter is not None

        def set_abort_check(self, _):
            pass

        def generate(self, messages):
            from sentinel.eval.backends import GenerationResult
            from sentinel.eval.patch import PATCH_SYSTEM_PROMPT
            if messages[0]["content"] == PATCH_SYSTEM_PROMPT:
                return GenerationResult("not a diff", 3, 10, True)
            self.calls += 1
            body = {"decision": "finding" if self.trained else "no_finding", "evidence": "fixture"}
            if self.trained:
                body.update(cwe="CWE-89", start_line=1, end_line=1)
            return GenerationResult(json.dumps(body), 20, 10, True)

    class Scorer:
        def __init__(self, backend, *, prompt_version):
            self.ids = proof["e2_decision_token_ids"]
            self.trained = backend.adapter_info is not None

        def __call__(self, case):
            known = {"finding": -2., "no_finding": -1., "abstain": -3.}
            if case["expected_decision"] == "finding" and self.trained:
                known["finding"] = -.5
            return {"logprob": known, "greedy_token": max(known, key=known.get), "prefix_greedy": True}

    def code_run(suite, backend):
        backend.generate([{"role": "system", "content": "trusted mock coding task"}])
        return SimpleNamespace(as_dict=lambda: {
            "status": "completed", "tasks": len(suite.tasks), "passed": 1, "pass_rate": 1 / len(suite.tasks),
            "suite_sha256": e2plus.tasks_sha256(suite.tasks),
            "contract_sha256": e2plus.coding_contract_sha256(suite.executor.describe()),
            "details": {"tasks": {t["task_id"]: {"passed": i == 0} for i, t in enumerate(suite.tasks)}}})

    monkeypatch.setattr(q, "QBackend", Backend)
    monkeypatch.setattr(g0, "release_gpu", lambda: None)  # no CUDA in this CPU fixture
    monkeypatch.setattr(scores, "HFDecisionScorer", Scorer)
    monkeypatch.setattr(type(work["coding"]), "run", code_run)
    monkeypatch.setattr(q, "stage_inputs", lambda *_: pytest.fail("the CPU plan is built by the test"))

    def state(stage, adapters):
        coding = work["coding"]
        plan = {"version": q.VERSION, "stage": stage, "git": runner.git_state(),
                "arms": {arm: {"foundation": q.ARMS[arm][0], "model_id": configs[q.ARMS[arm][0]].model_id,
                               "revision": configs[q.ARMS[arm][0]].revision,
                               "weights_sha256": None if adapters[arm] is None else
                               __import__("hashlib").sha256((adapters[arm] / "adapter_model.safetensors").read_bytes()).hexdigest()}
                         for arm in q.STAGES[stage]},
                "tokenizers": {"qwen": proof, "ornith": proof}, "runtime": e2plus.RUNTIME.as_dict(),
                "coding": {"tasks_sha256": e2plus.tasks_sha256(coding.tasks), "count": len(coding.tasks),
                           "contract_sha256": e2plus.coding_contract_sha256(coding.executor.describe()), "max_tokens": g0.ANSWER_TOKENS}}
        e2plus._publish(q.stage_root(stage) / "plan.json", plan)
        return {"plan": plan, "work": work,
                "arms": {arm: {"config": configs[q.ARMS[arm][0]], "adapter": adapters[arm]} for arm in q.STAGES[stage]}}

    stop, deadline = StopController(), time.monotonic() + 100
    q.run_stage(q.stage_root("q0"), state("q0", {"qwen_foundation": None, "ornith_foundation": None}),
                lambda *_: None, stop, deadline)
    first = json.loads((q.stage_root("q0") / "shareable.json").read_text())["result"]
    assert set(first["arms"]) == {"qwen_foundation", "ornith_foundation"} and first["environment"]["matched_across_arms"]
    qwen0 = first["arms"]["qwen_foundation"]
    assert qwen0["generated_development"]["thinking_output_rate"] == 0 and "strict_recall" in qwen0["generated_development"]
    assert set(qwen0["scores"]) == {"validation", "development"} and "recall_at_fpr" in qwen0["scores"]["validation"]
    before = first["before_training"]["qwen_minus_ornith"]
    assert before["scores"]["validation"]["cross_pair_auc"]["delta"] == 0 and "recall" in before["generated_development"]

    q.run_stage(q.stage_root("q1-step200"), state("q1-step200", {"qwen_q1_step200": _qwen_adapter(tmp_path),
                                                                 "ornith_e2_step200": old["adapter"]}),
                lambda *_: None, stop, deadline)
    second = json.loads((q.stage_root("q1-step200") / "shareable.json").read_text())["result"]
    assert second["primary"]["comparison"] == "qwen_q1_step200 minus ornith_e2_step200"
    assert isinstance(second["primary"]["material_improvement_on_validation"], bool)
    gains = second["specialization"]
    assert gains["qwen_q1_minus_qwen_foundation"]["scores"]["validation"]["cross_pair_auc"]["delta"] > 0
    assert set(gains["difference_in_gains_validation"]) == {"cross_pair_auc", "recall_at_fpr_0.15"}
    assert set(second["q1_targets"]) == set(q.TARGETS) and "e2_reevaluation_consistency" in second
    text = json.dumps(second)
    assert "fixture adapter" not in text and '"output"' not in text
    later = _qwen_adapter(tmp_path / "later")
    (later / "adapter_model.safetensors").write_bytes(b"tiny Qwen fixture adapter at Step 346")
    q.run_stage(q.stage_root("q1-step346"), state("q1-step346", {"qwen_q1_step346": later}), lambda *_: None, stop, deadline)
    third = json.loads((q.stage_root("q1-step346") / "shareable.json").read_text())["result"]
    assert set(third["secondary"]) >= {"step346_minus_step200", "step346_minus_ornith_e2_step200", "step346_minus_qwen_foundation"}
    assert "never replaces" in third["secondary"]["note"]
    # the sentinel.sft candidate is evaluated next to a re-evaluated E2 Step 200 (same foundation pin)
    candidate = tmp_path / "sft" / "adapter"
    ornith = configs["ornith"]
    put(candidate / "adapter_config.json", {"base_model_name_or_path": ornith.model_id, "revision": ornith.revision})
    put(candidate / "training_run.json", {"pipeline": "sentinel.sft", "base_model": ornith.model_id,
                                          "base_revision": ornith.revision})
    (candidate / "adapter_model.safetensors").write_bytes(b"tiny Ornith SFT fixture adapter")
    q.run_stage(q.stage_root("sft-ornith"), state("sft-ornith", {"ornith_e2_step200": old["adapter"],
                                                                 "ornith_sft_beta2": candidate}),
                lambda *_: None, stop, deadline)
    fourth = json.loads((q.stage_root("sft-ornith") / "shareable.json").read_text())["result"]
    assert set(fourth["arms"]) == {"ornith_e2_step200", "ornith_sft_beta2"}
    sft = fourth["sft"]
    assert set(sft["ornith_sft_beta2_minus_ornith_e2_step200"]["scores"]) == {"validation", "development"}
    assert "generated_minus_archive" in sft["e2_reevaluation_consistency"] and set(sft["targets"]) == set(q.TARGETS)
    assert "not a data effect" in fourth["sft_note"] and fourth["development_is_exploratory"] is True
    # Garden v8.2: an SFT report no longer presents the Q1 preregistration (Q1 Step 200 endpoint) as its own
    assert fourth["preregistration"] is None and "not a preregistered study" in fourth["analysis_plan"]["status"]
    assert fourth["analysis_plan"]["comparisons"] == ["ornith_sft_beta2 minus ornith_e2_step200"]
    assert first["preregistration"] == second["preregistration"] == third["preregistration"] == q.PREREGISTRATION
    multitask = tmp_path / "sft-multitask" / "adapter"
    put(multitask / "adapter_config.json", {"base_model_name_or_path": ornith.model_id, "revision": ornith.revision})
    put(multitask / "training_run.json", {"pipeline": "sentinel.sft", "base_model": ornith.model_id,
                                          "base_revision": ornith.revision})
    (multitask / "adapter_model.safetensors").write_bytes(b"tiny Ornith multi-task SFT fixture adapter")
    q.run_stage(q.stage_root("sft-ornith-multitask"),
                state("sft-ornith-multitask", {"ornith_e2_step200": old["adapter"], "ornith_sft_beta2": candidate,
                                               "ornith_sft_beta2_multitask": multitask}),
                lambda *_: None, stop, deadline)
    fifth = json.loads((q.stage_root("sft-ornith-multitask") / "shareable.json").read_text())["result"]
    assert set(fifth["arms"]) == {"ornith_e2_step200", "ornith_sft_beta2", "ornith_sft_beta2_multitask"}
    assert {"ornith_sft_beta2_multitask_minus_ornith_e2_step200", "ornith_sft_beta2_multitask_minus_ornith_sft_beta2",
            "e2_reevaluation_consistency", "targets"} == set(fifth["sft"])
    assert "added semantic records" in fifth["sft_note"]
    assert fifth["preregistration"] is None and len(fifth["analysis_plan"]["comparisons"]) == 2
    # Garden v8.2: the curated candidate next to E2 and the same recipe on Beta-2
    curated = tmp_path / "sft-v82" / "adapter"
    put(curated / "adapter_config.json", {"base_model_name_or_path": ornith.model_id, "revision": ornith.revision})
    put(curated / "training_run.json", {"pipeline": "sentinel.sft", "base_model": ornith.model_id,
                                        "base_revision": ornith.revision})
    (curated / "adapter_model.safetensors").write_bytes(b"tiny Ornith curated v8.2 SFT fixture adapter")
    q.run_stage(q.stage_root("sft-ornith-v82"),
                state("sft-ornith-v82", {"ornith_e2_step200": old["adapter"], "ornith_sft_beta2": candidate,
                                         "ornith_sft_v82": curated}), lambda *_: None, stop, deadline)
    sixth = json.loads((q.stage_root("sft-ornith-v82") / "shareable.json").read_text())["result"]
    assert {"ornith_sft_v82_minus_ornith_e2_step200", "ornith_sft_v82_minus_ornith_sft_beta2",
            "e2_reevaluation_consistency", "targets"} == set(sixth["sft"])
    assert "curation as a whole" in sixth["sft_note"] and sixth["preregistration"] is None
    assert sixth["analysis_plan"]["comparisons"] == ["ornith_sft_v82 minus ornith_e2_step200",
                                                     "ornith_sft_v82 minus ornith_sft_beta2"]
    # the detection + repair candidate against E2 Step 200 alone: no semantic multi-task adapter is needed
    repair = tmp_path / "sft-v82-dr" / "adapter"
    put(repair / "adapter_config.json", {"base_model_name_or_path": ornith.model_id, "revision": ornith.revision})
    put(repair / "training_run.json", {"pipeline": "sentinel.sft", "base_model": ornith.model_id,
                                       "base_revision": ornith.revision})
    (repair / "adapter_model.safetensors").write_bytes(b"tiny Ornith detection + repair fixture adapter")
    assert q.STAGES[q.REPAIR_VS_E2_STAGE] == ("ornith_e2_step200", "ornith_sft_v82_detection_repair")
    q.run_stage(q.stage_root(q.REPAIR_VS_E2_STAGE),
                state(q.REPAIR_VS_E2_STAGE, {"ornith_e2_step200": old["adapter"], "ornith_sft_v82_detection_repair": repair}),
                lambda *_: None, stop, deadline)
    seventh = json.loads((q.stage_root(q.REPAIR_VS_E2_STAGE) / "shareable.json").read_text())["result"]
    assert set(seventh["arms"]) == {"ornith_e2_step200", "ornith_sft_v82_detection_repair"}
    assert set(seventh["sft"]) == {"ornith_sft_v82_detection_repair_minus_ornith_e2_step200",
                                   "e2_reevaluation_consistency", "targets"}
    assert set(seventh["repair"]) == set(seventh["arms"])
    assert all(r["security_verified"] is False and "scores" not in r for r in seventh["repair"].values())
    assert seventh["analysis_plan"]["comparisons"] == ["ornith_sft_v82_detection_repair minus ornith_e2_step200"]
    assert "exploratory" in seventh["sft_note"] and "negatives" in seventh["sft_note"]
    # the per-case results feed the CPU diagnostics end to end
    from sentinel.eval import q_diagnostics
    doc = q_diagnostics.load_results(q.stage_root(q.REPAIR_VS_E2_STAGE) / q.Q_RESULTS)
    assert doc["reference"] == "ornith_e2_step200" and doc["candidate"] == "ornith_sft_v82_detection_repair"
    assert all(c["repository"] for c in doc["cases"].values())
    diagnosis = q_diagnostics.diagnose(doc, n_boot=40)
    assert diagnosis["comparison"] == "ornith_sft_v82_detection_repair minus ornith_e2_step200"
    boot = diagnosis["splits"]["validation"]["cluster_bootstrap"]
    assert boot["resampling_unit"] == "repository" and boot["cross_pair_auc"]["delta"] >= 0
    assert diagnosis["decision"]["classification"] in ("preliminary_success", "abort", "undecided_underpowered",
                                                       "unclassified_gate_violation", "incomplete_inputs")
    assert q_diagnostics.diagnose(doc, n_boot=40) == diagnosis  # deterministic
    exported = q.export()
    assert exported["stages"]["q1-step346"]["stage"] == "q1-step346" and exported["stages"]["q0"]["stage"] == "q0"
    assert exported["preregistration_governs"] == ["q0", "q1-step200", "q1-step346"] and "stage_metadata_notes" not in exported
    # a report archived before v8.2 keeps its bytes; the export names its stale Q1 text instead of hiding it
    legacy = json.loads((q.stage_root("sft-ornith") / "shareable.json").read_text())
    legacy["result"]["preregistration"] = q.PREREGISTRATION
    legacy["result"].pop("analysis_plan")
    legacy["result_sha256"] = __import__("sentinel.eval.checkpoint", fromlist=["x"]).canonical_sha256(legacy["result"])
    (q.stage_root("sft-ornith") / "shareable.json").write_text(json.dumps(legacy))
    notes = q.export()["stage_metadata_notes"]
    assert set(notes) == {"sft-ornith"} and "did not govern this stage" in notes["sft-ornith"]
    tampered = json.loads((q.stage_root("q0") / "arm-plans/qwen_foundation.json").read_text())
    tampered["git"] = {"commit": "0" * 40, "dirty": False}
    (q.stage_root("q0") / "arm-plans/qwen_foundation.json").write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="not bound"):
        q.completed_arms("q0", work)


def test_gpu_stages_need_their_own_approval_and_budgets_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "ROOT", tmp_path / "q")
    monkeypatch.setattr(q, "stage_inputs", lambda *_: pytest.fail("unapproved stage read inputs"))
    for name in set(q.APPROVALS.values()):
        monkeypatch.delenv(name, raising=False)
    for argv in (["q0"], ["eval", "--stage", "q1-step200"], ["eval", "--stage", "sft-ornith"],
                 ["eval", "--stage", "sft-ornith-multitask"], ["eval", "--stage", "sft-ornith-v82-detection-repair-vs-e2"],
                 ["train", "--until", "200"],
                 ["train", "--until", "346"]):
        with pytest.raises(SystemExit) as exc:
            q.main(argv)
        assert exc.value.code == 2
    monkeypatch.setenv("Q0_GPU_APPROVED", "1")
    with pytest.raises(SystemExit) as exc:
        q.main(["q0", "--max-hours", "5"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        q.main(["eval"])
    assert exc.value.code == 2
    (tmp_path / "q/eval/q0").mkdir(parents=True)
    (tmp_path / "q/eval/q0/budget.json").write_text(json.dumps({"version": 1, "hourly_usd": 1.861, "attempts": [], "active": None}))
    with pytest.raises(SystemExit) as exc:
        q.main(["_worker", "--job", "q0", "--max-hours", "3", "--seconds", "60", "--elapsed-before", "0"])
    assert exc.value.code == 2
    assert not (tmp_path / "q/eval/q0/plan.json").exists()


def test_identity_checks_the_real_qwen_config_template_and_tokens_against_ornith(tmp_path, monkeypatch):
    import hashlib
    import shutil

    qwen_dir, ornith_dir = _tokenizer_dirs()
    snapshot = tmp_path / "snapshots" / QWEN[1]
    shutil.copytree(qwen_dir, snapshot)
    (snapshot / "LICENSE").write_text("Apache License 2.0 (test copy)")
    document = {**q.pin(), "license_file_sha256": hashlib.sha256((snapshot / "LICENSE").read_bytes()).hexdigest()}
    monkeypatch.setattr(q, "pin", lambda: document)
    monkeypatch.setattr(q, "verify_loaded_revision", lambda model, revision: {
        "revision": revision, "snapshot": str(snapshot), "files_sha256": dict.fromkeys(document["files_sha256"], "x")})
    ornith_index = tmp_path / "ornith" / "model.safetensors.index.json"
    put(ornith_index, {"weight_map": {"lm_head.weight": "shard.safetensors"}})

    def files(model, revision, names):
        if model == QWEN[0]:
            return {name: snapshot / name for name in names}
        return {name: (ornith_dir / name if name == "config.json" else ornith_index if name.endswith("index.json")
                       else tmp_path / "ornith" / name) for name in names}

    monkeypatch.setattr(q, "_snapshot_files", files)
    monkeypatch.setattr(q, "_layout", lambda paths: {"ornith": "ornith" in str(paths[0])})
    pinned = {"tensors": 427, "layout_sha256": document["text_layout_sha256"], "shapes_sha256": document["text_shapes_sha256"],
              "float32": 48}
    monkeypatch.setattr(q, "text_layout", lambda layout: {**pinned, "float32": 0, "layout_sha256": "o"} if layout["ornith"] else pinned)
    report = q.identity()
    assert all(report["checks"].values()) and report["architecture_differences_from_ornith"] == []
    assert report["tokenizer"]["e2_decision_token_ids"] and report["license"] == "Apache-2.0"
    original = (snapshot / "config.json").read_text()
    (snapshot / "config.json").write_text(original.replace('"num_hidden_layers": 32', '"num_hidden_layers": 30'))
    with pytest.raises(ValueError, match="pinned revision"):  # a changed Qwen config fails its pin first
        q.identity()
    (snapshot / "config.json").write_text(original)
    changed = json.loads((ornith_dir / "config.json").read_text())
    changed["text_config"]["linear_num_value_heads"] = 16
    put(tmp_path / "ornith-config" / "config.json", changed)
    ornith_dir = tmp_path / "ornith-config"
    with pytest.raises(ValueError, match="identity checks"):  # an architecture difference from Ornith is refused
        q.identity()


def test_the_two_arm_repair_stage_is_additive_and_bound_to_the_committed_readiness(tmp_path, monkeypatch):
    """The four-arm stage is unchanged; the two-arm stage needs no semantic arm, is approved, budgeted and capped
    like the other SFT stages, and checks the adapter's binding against data/sft/<run_name>.json (read only)."""
    assert q.STAGES[q.REPAIR_STAGE] == ("ornith_e2_step200", "ornith_sft_beta2_multitask", "ornith_sft_v82_multitask",
                                        "ornith_sft_v82_detection_repair")
    arms = q.STAGES[q.REPAIR_VS_E2_STAGE]
    assert arms == ("ornith_e2_step200", "ornith_sft_v82_detection_repair")
    assert not {"ornith_sft_beta2_multitask", "ornith_sft_v82_multitask"} & set(arms)
    assert q.APPROVALS[q.REPAIR_VS_E2_STAGE] == "SENTINEL_SFT_EVAL_APPROVED"
    assert (q.DEFAULT_HOURS[q.REPAIR_VS_E2_STAGE], q.CEILING_HOURS[q.REPAIR_VS_E2_STAGE]) == (4.5, 6.0)
    with pytest.raises(ValueError, match="capped"):
        q._hours(q.REPAIR_VS_E2_STAGE, 6.5)
    assert q.stage_preregistration(q.REPAIR_VS_E2_STAGE)["analysis_plan"]["comparisons"] == [
        "ornith_sft_v82_detection_repair minus ornith_e2_step200"]
    assert q.stage_root(q.REPAIR_VS_E2_STAGE).name == "sft-ornith-v82-detection-repair-vs-e2"
    # the committed readiness record of the running candidate (read only)
    from sentinel.sft.train import READINESS_DIR
    from sentinel.train.config import PROJECT_ROOT
    config_path = PROJECT_ROOT / q.ARMS["ornith_sft_v82_detection_repair"][1][1]
    record = json.loads((READINESS_DIR / "qsa-sft-ornith15-9b-v82-detection-repair-s1234.json").read_text())
    bound = {"sft_config_sha256": record["config_sha256"], "data_binding_sha256": record["data_binding_sha256"]}
    assert bound["data_binding_sha256"].startswith("43956553") and bound["sft_config_sha256"].startswith("6f1855f0")
    assert q.check_readiness_binding(config_path, {**bound, "weights_sha256": "w"}) == bound
    for key in bound:
        with pytest.raises(ValueError, match="differs from its readiness record"):
            q.check_readiness_binding(config_path, {**bound, key: "0" * 64})
