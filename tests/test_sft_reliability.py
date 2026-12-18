"""Final quality pass of sentinel.sft: regression tests for the defects found in the audit, failure injection,
the real-foundation preconditions (with the foundation replaced by a tiny CPU model) and deterministic metric
checks with known outcomes. Torch-dependent tests skip without torch (they run in the inference-cpu CI job)."""
import json
import math

import pytest

from sentinel.sft import evaluate
from sentinel.sft.config import SFTConfigError, load_config
from sentinel.sft.dataset import DataIntegrityError, load_dataset
from tests import sft_fixtures as f


def _config(tmp_path, name="run", train=None, **training):
    data = tmp_path / "data"
    if not data.exists() or train is not None:
        f.write_dataset(data, train)
    return load_config(f.write_config(tmp_path / f"{name}.yaml", f.config_document(data, tmp_path / name, **training)))


# --------------------------------------------------------------------------------------------- configuration
def test_duplicate_yaml_keys_are_refused(tmp_path):
    path = f.write_config(tmp_path / "c.yaml", f.config_document(tmp_path / "data", tmp_path / "run"))
    text = path.read_text()
    assert "  learning_rate: 0.003\n" in text
    path.write_text(text.replace("  learning_rate: 0.003\n", "  learning_rate: 0.003\n  learning_rate: 0.5\n"))
    with pytest.raises(SFTConfigError, match="duplicate key 'learning_rate'"):
        load_config(path)


def test_unhashable_yaml_keys_are_a_config_error(tmp_path):
    path = f.write_config(tmp_path / "c.yaml", f.config_document(tmp_path / "data", tmp_path / "run"))
    path.write_text(path.read_text() + "? [a, b]\n: 1\n")
    with pytest.raises(SFTConfigError, match="unhashable key"):
        load_config(path)


def test_the_candidate_keeps_e2s_recipe():
    """Regression guard: the Ornith candidate differs from E2 only in data, not in foundation or settings."""
    from sentinel.train.config import E2_CONFIG, PROJECT_ROOT, load_train_config

    s = load_config(PROJECT_ROOT / "configs/sft/ornith15_9b_beta2_detection_s1234.yaml")
    e = load_train_config(E2_CONFIG)
    assert (s.model.model_id, s.model.revision) == (e.model_id, e.revision)
    assert s.model.quantization == e.quantization and s.model.lora == e.lora
    assert (s.model.end_of_turn, s.data.max_seq_len) == (e.data.end_of_turn, e.data.max_seq_len)
    for key in ("seed", "learning_rate", "warmup_ratio", "weight_decay", "num_epochs", "max_steps", "micro_batch_size",
                "gradient_accumulation_steps", "max_grad_norm", "gradient_checkpointing"):
        assert getattr(s.training, key) == getattr(e.training, key), key
    assert s.training.decision_token_weight == e.objective.decision_token_weight == 10.0


# --------------------------------------------------------------------------------------------- data
def _malformed(kind):
    rows = f.examples(36, 0, 1)
    r = rows[0]
    if kind == "content":
        del r["messages"][1]["content"]
    elif kind == "not_a_dict":
        r["messages"][1] = "Sentence: the lamp is RED"
    elif kind == "role":
        r["messages"][0]["role"] = "tool"
    elif kind == "assistant_twice":
        r["messages"].insert(1, {"role": "assistant", "content": "earlier"})
    elif kind == "record_id":
        r["record_id"] = 7
    elif kind == "system_late":
        r["messages"].insert(1, {"role": "system", "content": "a second system turn"})
    return rows


@pytest.mark.parametrize("kind, message", [("content", "role, content"), ("not_a_dict", "role, content"),
                                           ("role", "role, content"), ("assistant_twice", "exactly the last"),
                                           ("record_id", "string record_id"), ("system_late", "only come first")])
def test_malformed_records_are_refused_with_their_location(tmp_path, kind, message):
    config = _config(tmp_path, train=_malformed(kind))
    with pytest.raises(DataIntegrityError, match=message) as error:
        load_dataset(config)
    assert "1" in str(error.value)  # names the line


def test_invalid_utf8_is_a_data_error(tmp_path):
    import hashlib

    config = _config(tmp_path)
    path = tmp_path / "data" / "train.jsonl"
    raw = path.read_bytes().replace(b"apple", b"appl\xff", 1)
    path.write_bytes(raw)
    manifest = json.loads((tmp_path / "data" / "manifest.json").read_text())
    manifest["files"]["train.jsonl"]["sha256"] = hashlib.sha256(raw).hexdigest()
    (tmp_path / "data" / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(DataIntegrityError, match="not valid UTF-8"):
        load_dataset(config)


# --------------------------------------------------------------------------------------------- metrics
def _rows(spec):
    """spec: (expected, predicted, margin) triples; log p(yes) - log p(no) = margin."""
    return [{"record_id": f"r{i}", "family": f"g{i}", "expected": e, "predicted": p,
             "logprob": {"yes": margin, "no": 0.0, "unsure": -9.0}} for i, (e, p, margin) in enumerate(spec)]


def test_metrics_match_hand_counts_and_the_canonical_scorer(tmp_path):
    config = _config(tmp_path)
    spec = ([("yes", "yes", 2.0)] * 3 + [("yes", "no", -1.0)] * 2 + [("yes", "unsure", 0.5)]  # 6 positives, TP 3
            + [("no", "yes", 1.0)] * 1 + [("no", "no", -2.0)] * 3 + [("no", "unsure", -0.5)]  # 5 negatives, FP 1
            + [("unsure", "unsure", 0.0)] * 2 + [("unsure", "yes", 3.0)])                     # 3 abstain cases
    m = evaluate.metrics(_rows(spec), config)
    assert m["accuracy"]["count"] == [8, 14] and m["precision"]["count"] == [3, 4]
    assert m["recall"]["count"] == [3, 6] and m["false_positive_rate"]["count"] == [1, 5]
    assert m["abstention_recall"]["count"] == [2, 3]
    # the canonical QuickEval scorer (E2's definitions) gives the same decision metrics
    from sentinel.eval.metrics import score
    names = {"yes": "finding", "no": "no_finding", "unsure": "abstain"}
    cases = [{"case_id": f"r{i}", "expected_decision": names[e],
              "ground_truth": {"cwe": "CWE-1", "start_line": 1, "end_line": 1}} for i, (e, _, _) in enumerate(spec)]
    predictions = [{"case_id": f"r{i}", "decision": names[p], "patch_verification": None,
                    "finding": {"cwe": "CWE-1", "start_line": 1, "end_line": 1} if p == "yes" else None}
                   for i, (_, p, _) in enumerate(spec)]
    canonical = score(cases, predictions)
    assert m["accuracy"]["value"] == round(canonical.decision_accuracy, 4)
    assert m["precision"]["value"] == round(canonical.precision, 4)
    assert m["recall"]["value"] == round(canonical.recall, 4)
    assert m["false_positive_rate"]["value"] == round(canonical.false_positive_rate, 4)
    assert m["abstention_recall"]["value"] == round(canonical.explicit_abstention_recall, 4)
    # Garden v8.2: findings on abstention cases and abstentions on answerable cases, as QuickEval reports them
    assert m["abstention_case_finding_rate"]["count"] == [1, 3] and m["over_abstention_rate"]["count"] == [2, 11]
    assert m["abstention_case_finding_rate"]["value"] == round(canonical.abstention_case_finding_rate, 4)
    assert m["over_abstention_rate"]["value"] == round(canonical.over_abstention_rate, 4)
    # ROC-AUC on the margin: positives {2,2,2,-1,-1,0.5} versus negatives {1,-2,-2,-2,-0.5}
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in (2, 2, 2, -1, -1, .5) for n in (1, -2, -2, -2, -.5))
    assert math.isclose(m["roc_auc"], wins / 30)


def test_wilson_interval_matches_the_project_reference_and_edge_cases():
    from sentinel.eval.dso1_audit import wilson as reference

    for k, n in ((47, 113), (15, 99), (0, 22), (22, 22), (144, 239)):
        assert evaluate.wilson(k, n) == reference(k, n)
    assert evaluate.wilson(0, 0) is None
    low, high = evaluate.wilson(47, 113)
    assert low < 47 / 113 < high and high - low < 0.19  # about +-9 points, as the reports state


# --------------------------------------------------------------------------------------------- torch: failures
def _torch():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")


@pytest.fixture
def offline_peft(monkeypatch):
    _torch()
    import peft.utils.save_and_load as peft_save
    monkeypatch.setattr(peft_save, "check_file_exists_on_hf_hub", lambda *a, **k: None)


def _quiet(_):
    pass


def test_a_non_finite_gradient_fails_before_the_step_and_never_reaches_a_checkpoint(tmp_path, offline_peft, monkeypatch):
    """Audit defect: a finite loss with a NaN gradient used to apply the update and end as `completed`."""
    from sentinel.sft import checkpoint as ckpt
    from sentinel.sft import train as T

    config = _config(tmp_path, num_epochs=1, eval_every_steps=4, save_every_steps=4)  # 9 steps of 2 micro-batches
    original = T.with_lora

    def poisoned(model, cfg):
        lora, targets = original(model, cfg)
        parameter = next(p for p in lora.parameters() if p.requires_grad)
        calls = {"n": 0}

        def hook(grad):
            calls["n"] += 1
            return grad * float("nan") if calls["n"] > 12 else grad  # from step 7 on
        parameter.register_hook(hook)
        return lora, targets

    monkeypatch.setattr(T, "with_lora", poisoned)
    with pytest.raises(T.TrainingError, match="non-finite gradient norm at step 7"):
        T.train(config, model_loader=f.tiny_loader, log=_quiet)
    stored = json.loads((config.output_dir / "run.json").read_text())
    assert stored["status"] == "failed" and stored["state"]["step"] == 6
    assert [p.name for p in ckpt.checkpoints(config.output_dir)] == ["step-000004"]
    with pytest.raises(ckpt.CheckpointMismatch, match="not completed"):
        ckpt.final_adapter(config.output_dir, stored["binding"])
    from safetensors.torch import load_file
    weights = load_file(str(config.output_dir / "checkpoints/step-000004/adapter/adapter_model.safetensors"))
    import torch
    assert all(bool(torch.isfinite(t).all()) for t in weights.values())


def test_non_finite_model_scores_are_an_evaluation_error_not_a_prediction(offline_peft):
    """Audit defect: an argmax over NaN log-probabilities silently predicted the first label."""
    import torch

    from sentinel.train.data import encode_all
    from tests.train_fixtures import CharTokenizer

    model = f.tiny_model()
    with torch.no_grad():
        model.lm_head.weight.fill_(float("nan"))
    examples = [{"record_id": r["record_id"], "task": "detection", "messages": r["messages"], "weight": 1.0}
                for r in f.examples(3, 0, 1)]
    encoded, _ = encode_all(CharTokenizer(), examples, 256, "<|im_end|>")
    ids = evaluate.label_token_ids(encoded, ("yes", "no", "unsure"))
    with pytest.raises(evaluate.EvaluationError, match="non-finite"):
        evaluate.score(model, encoded, {e.record_id: "g" for e in encoded}, ids, 0, 2)


# --------------------------------------------------------------------------------------------- torch: real path
@pytest.fixture
def real_path(tmp_path, offline_peft, monkeypatch):
    """The production code path (no injected loader) with the foundation replaced by the tiny CPU model."""
    from sentinel.sft import train as T
    from sentinel.train import v81_preflight
    from tests.train_fixtures import CharTokenizer

    calls = {"tokenizer": 0, "model": 0}

    def tokenizer(config, offline=True):
        calls["tokenizer"] += 1
        return CharTokenizer(), {"tokenizer.json": "fixture"}

    def foundation(config):
        calls["model"] += 1
        return f.tiny_loader(config)

    monkeypatch.setattr(T, "load_pinned_tokenizer", tokenizer)
    monkeypatch.setattr(T, "load_foundation", foundation)
    monkeypatch.setattr(T, "require_full_gpu", lambda model: {"placement": "fixture: CPU stands in for the GPU"})
    monkeypatch.setattr(v81_preflight, "check_git", lambda root=None: {"status": "ok", "detail": {"head": "fixture"}})
    monkeypatch.setattr(v81_preflight, "check_packages", lambda: {"status": "warn", "detail": {"reference": "none"}})
    monkeypatch.setattr(T, "READINESS_DIR", tmp_path / "readiness")
    config = _config(tmp_path, "real", num_epochs=1, eval_every_steps=4, save_every_steps=4)
    return T, config, calls, {"SENTINEL_SFT_TRAIN_APPROVED": "1"}


def test_the_real_path_trains_with_the_verified_tokenizer(real_path):
    T, config, calls, env = real_path
    run = T.train(config, environ=env, log=_quiet)
    assert run["status"] == "completed" and calls == {"tokenizer": 1, "model": 1}
    assert run["preconditions"]["packages"]["status"] == "warn" and run["readiness"]["committed"] is None


def test_a_dirty_checkout_or_package_drift_is_refused_before_anything_is_written(real_path, monkeypatch):
    from sentinel.train import v81_preflight

    T, config, calls, env = real_path
    monkeypatch.setattr(v81_preflight, "check_git",
                        lambda root=None: {"status": "fail", "detail": {"modified_tracked_files": [" M x.py"]}})
    with pytest.raises(T.TrainingError, match="clean committed checkout"):
        T.train(config, environ=env, log=_quiet)
    monkeypatch.setattr(v81_preflight, "check_git", lambda root=None: {"status": "ok", "detail": {}})
    monkeypatch.setattr(v81_preflight, "check_packages",
                        lambda: {"status": "fail", "detail": {"drift_from_reference": {"torch": {"host": "x"}}}})
    with pytest.raises(T.TrainingError, match="frozen runtime reference"):
        T.train(config, environ=env, log=_quiet)
    assert calls["model"] == 0 and not config.output_dir.exists()  # no run.json, no ledger, no GPU memory


def test_a_readiness_mismatch_is_refused_before_the_model_is_loaded(real_path):
    T, config, calls, env = real_path
    (T.READINESS_DIR).mkdir()
    (T.READINESS_DIR / f"{config.run_name}.json").write_text(json.dumps({"config_sha256": "0" * 64}))
    with pytest.raises(T.TrainingError, match="committed CPU readiness"):
        T.train(config, environ=env, log=_quiet)
    assert calls == {"tokenizer": 1, "model": 0} and not config.output_dir.exists()


def test_a_model_off_the_gpu_or_without_the_optimized_kernels_is_refused(real_path, monkeypatch):
    """Training applies the real placement and kernel checks to what the loader returned: the tiny CPU model fails."""
    from sentinel.sft import checkpoint as ckpt
    from sentinel.sft import model as M
    from sentinel.train.trainer import FoundationMismatch

    T, config, calls, env = real_path
    monkeypatch.setattr(T, "require_full_gpu", M.require_full_gpu)
    with pytest.raises(FoundationMismatch, match="full GPU placement"):
        T.train(config, environ=env, log=_quiet)
    stored = json.loads((config.output_dir / "run.json").read_text())
    assert stored["status"] == "failed" and ckpt.checkpoints(config.output_dir) == []
    import sentinel.eval.cache_validation as cache
    model = f.tiny_model()
    monkeypatch.setattr("sentinel.eval.preflight.placement",
                        lambda m: {"parameters_by_device": {"cuda": 1}, "offloaded_to": [], "offloading": False})
    with pytest.raises(FoundationMismatch, match="optimized Gated DeltaNet kernels"):
        M.require_full_gpu(model)  # reference PyTorch kernels on this host
    monkeypatch.setattr(cache, "selected_kernels", lambda m: {f"k{i}": "fla.ops.kernel" for i in range(4)})
    assert M.require_full_gpu(model)["kernels"] == {f"k{i}": "fla.ops.kernel" for i in range(4)}


def test_the_evaluation_loader_does_not_demand_the_training_gpu_checks(tmp_path, offline_peft, monkeypatch):
    """Second review: the reference kernels give correct scores, so only training requires the optimized ones.
    The real loader, with the Hub replaced by the tiny CPU model, must load without the GPU checks."""
    from dataclasses import replace

    import sentinel.hf_revision as hf
    from sentinel.sft import model as M
    from sentinel.train import trainer
    from tests.train_fixtures import CharTokenizer

    config = _config(tmp_path)
    config = replace(config, model=replace(config.model, foundation_file="configs/model/foundation.yaml"))
    monkeypatch.setattr(trainer, "load_pinned_causal_lm", lambda *a, **k: (f.tiny_model(), CharTokenizer()))
    monkeypatch.setattr(hf, "verify_loaded_revision", lambda model_id, revision: {"revision": revision})
    model, _, proof = M.load_foundation(config)
    assert proof == {"revision": config.model.revision} and model.config.use_cache is False
    with pytest.raises(trainer.FoundationMismatch):
        M.require_full_gpu(model)  # the same model would be refused for training


def test_unavailable_tokenizer_files_are_a_clear_training_error(real_path, monkeypatch):
    T, config, calls, env = real_path

    def missing(cfg, offline=False):
        raise OSError("snapshot not in the local cache")

    monkeypatch.setattr(T, "load_pinned_tokenizer", missing)
    with pytest.raises(T.TrainingError, match="prefetch"):
        T.train(config, environ=env, log=_quiet)
    assert calls["model"] == 0 and not config.output_dir.exists()


def test_a_loaded_tokenizer_that_differs_from_the_pinned_one_is_refused(real_path, monkeypatch):
    from tests.train_fixtures import CharTokenizer

    T, config, calls, env = real_path

    class Other(CharTokenizer):
        pad_token_id = 5

    monkeypatch.setattr(T, "load_foundation", lambda cfg: (f.tiny_model(), Other(), {}))
    with pytest.raises(T.TrainingError, match="differs from the verified pinned tokenizer"):
        T.train(config, environ=env, log=_quiet)


def test_evaluate_reports_whether_the_checkpoint_is_the_runs_result(tmp_path, monkeypatch, capsys):
    from sentinel.sft import __main__ as cli
    from sentinel.sft import evaluate as ev

    config = _config(tmp_path)
    for step in (4, 8):
        (config.output_dir / "checkpoints" / f"step-{step:06d}").mkdir(parents=True)
        (config.output_dir / "checkpoints" / f"step-{step:06d}" / "checksums.json").write_text("{}")
    (config.output_dir / "run.json").write_text(json.dumps({"status": "failed", "state": {"step": 8}}))
    monkeypatch.setattr(ev, "evaluate_checkpoint", lambda cfg, path: {"step": int(path.name[-6:])})
    cli.main(["evaluate", str(config.path)])
    assert json.loads(capsys.readouterr().out)["final_checkpoint"] is False  # a failed run has no result
    (config.output_dir / "run.json").write_text(json.dumps({"status": "completed", "state": {"step": 8}}))
    cli.main(["evaluate", str(config.path), "--step", "4"])
    assert json.loads(capsys.readouterr().out) == {"run_status": "completed", "final_checkpoint": False, "step": 4}
    cli.main(["evaluate", str(config.path)])
    assert json.loads(capsys.readouterr().out)["final_checkpoint"] is True


def test_a_run_that_failed_before_its_first_checkpoint_starts_again(tmp_path, offline_peft):
    """Audit defect: a model-load failure left the directory neither restartable nor resumable."""
    from sentinel.sft import train as T

    config = _config(tmp_path, num_epochs=1, eval_every_steps=4, save_every_steps=4)

    def broken(cfg):
        raise RuntimeError("CUDA error: out of memory while loading")

    with pytest.raises(RuntimeError, match="out of memory"):
        T.train(config, model_loader=broken, log=_quiet)
    with pytest.raises(T.TrainingError, match="start without --resume"):
        T.train(config, resume=True, model_loader=f.tiny_loader, log=_quiet)
    run = T.train(config, model_loader=f.tiny_loader, log=_quiet)
    assert run["status"] == "completed" and run["attempt_history"][-1]["status"] == "failed"
    ledger = json.loads((config.output_dir / "budget" / "budget.json").read_text())
    assert [a["status"] for a in ledger["attempts"]] == ["failed", "completed"]
    with pytest.raises(T.TrainingError, match="completed run"):
        T.train(config, model_loader=f.tiny_loader, log=_quiet)  # a result is never overwritten


def test_an_attempt_that_advanced_but_lost_its_checkpoints_is_not_restarted(tmp_path, offline_peft):
    """Second review: never overwrite the history of an attempt that got past step 0."""
    import shutil

    from sentinel.sft import train as T

    config = _config(tmp_path, num_epochs=1, eval_every_steps=4, save_every_steps=4)
    with pytest.raises(RuntimeError):
        T.train(config, model_loader=f.tiny_loader, log=_quiet,
                on_step=lambda s: (_ for _ in ()).throw(RuntimeError("stop")) if s.step == 6 else None)
    shutil.rmtree(config.output_dir / "checkpoints")
    with pytest.raises(T.TrainingError, match="reached step 6 but its checkpoints are gone"):
        T.train(config, model_loader=f.tiny_loader, log=_quiet)
    assert json.loads((config.output_dir / "run.json").read_text())["state"]["step"] == 6


def test_an_interrupted_run_is_recorded_as_interrupted_and_resumes(tmp_path, offline_peft):
    from sentinel.sft import train as T

    config = _config(tmp_path, num_epochs=1, eval_every_steps=4, save_every_steps=4)

    def interrupt(state):
        if state.step == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        T.train(config, model_loader=f.tiny_loader, log=_quiet, on_step=interrupt)
    stored = json.loads((config.output_dir / "run.json").read_text())
    assert stored["status"] == "interrupted" and stored["state"]["step"] == 5
    assert json.loads((config.output_dir / "budget" / "budget.json").read_text())["active"] is None
    run = T.train(config, resume=True, model_loader=f.tiny_loader, log=_quiet)
    assert run["status"] == "completed" and run["resumed_from"].endswith("step-000004")


def test_cli_messages_follow_the_outcome(tmp_path, monkeypatch, capsys):
    from sentinel.sft import __main__ as cli
    from sentinel.sft import evaluate as ev
    from sentinel.sft import train as T

    config = _config(tmp_path)

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(T, "train", interrupted)
    assert cli.main(["train", str(config.path)]) == 3
    assert "rerun without --resume" in capsys.readouterr().err  # no checkpoint was written
    (config.output_dir / "checkpoints" / "step-000004").mkdir(parents=True)
    (config.output_dir / "checkpoints" / "step-000004" / "checksums.json").write_text("{}")
    assert cli.main(["train", str(config.path)]) == 3
    assert "rerun with --resume" in capsys.readouterr().err

    def broken(cfg, path):
        raise ev.EvaluationError("r1: non-finite model scores")

    monkeypatch.setattr(ev, "evaluate_checkpoint", broken)
    (config.output_dir / "run.json").write_text("{truncated")
    assert cli.main(["evaluate", str(config.path)]) == 3
    assert "evaluation failed" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------- strict JSON (Garden v8.2)
def _rewrite(tmp_path, number, text):
    """Replace train line `number` verbatim and refresh the manifest's file and record hashes."""
    import hashlib

    data = tmp_path / "data"
    lines = (data / "train.jsonl").read_text().splitlines()
    record_id = json.loads(lines[number - 1])["record_id"]
    lines[number - 1] = text
    raw = ("\n".join(lines) + "\n").encode()
    (data / "train.jsonl").write_bytes(raw)
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["files"]["train.jsonl"]["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest["records"][record_id] = hashlib.sha256(text.encode()).hexdigest()
    (data / "manifest.json").write_text(json.dumps(manifest))
    return lines


def test_a_reply_with_two_decisions_is_refused(tmp_path):
    """`json.loads` keeps the last key: the label check passed while the supervised first token said the opposite."""
    config = _config(tmp_path)
    line = json.loads((tmp_path / "data" / "train.jsonl").read_text().splitlines()[0])
    assert line["decision"] == "yes"
    line["messages"][-1]["content"] = '{"decision": "no", "decision": "yes"}'
    assert json.loads(line["messages"][-1]["content"])["decision"] == "yes"  # what the lenient parser saw
    _rewrite(tmp_path, 1, json.dumps(line, sort_keys=True))
    with pytest.raises(DataIntegrityError, match="does not state the record's label first"):
        load_dataset(config)


def test_a_record_with_a_duplicate_key_is_refused(tmp_path):
    config = _config(tmp_path)
    first = (tmp_path / "data" / "train.jsonl").read_text().splitlines()[0]
    _rewrite(tmp_path, 1, first[:-1] + ', "decision": "no"}')
    with pytest.raises(DataIntegrityError, match="train.jsonl:1 is not strict JSON .*duplicate key 'decision'"):
        load_dataset(config)


def test_non_finite_numbers_in_the_manifest_or_an_exclusion_file_are_refused(tmp_path):
    import hashlib

    config = _config(tmp_path)
    manifest = tmp_path / "data" / "manifest.json"
    original = manifest.read_text()
    manifest.write_text(original[:-1] + ', "weight": NaN}')
    with pytest.raises(DataIntegrityError, match="manifest is not strict JSON"):
        load_dataset(config)
    manifest.write_text(original)
    train_sha = json.loads(original)["files"]["train.jsonl"]["sha256"]
    exclusion = tmp_path / "exclusion.json"
    exclusion.write_text(json.dumps({"train_sha256": train_sha, "lines": [1]})[:-1] + ', "lines": [2]}')
    doc = f.config_document(tmp_path / "data", tmp_path / "ex")
    doc["data"].update(exclusions=str(exclusion), exclusions_sha256=hashlib.sha256(exclusion.read_bytes()).hexdigest())
    with pytest.raises(DataIntegrityError, match="exclusion file is not strict JSON"):
        load_dataset(load_config(f.write_config(tmp_path / "ex.yaml", doc)))
