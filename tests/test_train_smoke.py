"""CPU smoke test of the real training loop on a tiny, randomly initialised Qwen3.5-architecture text model.

Skipped unless torch, transformers and peft are installed (`pip install -e '.[train]'` plus a CPU
torch build). Uses the same model class and module layout as the foundation ornith-ai/Ornith-1.5-9B,
a Qwen3.5-architecture model (Gated DeltaNet + full-attention layers), so the LoRA target regex, checkpointing, resume and adapter-only output
are exercised exactly as on the GPU - only smaller. No weights are downloaded.
"""

import dataclasses
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from safetensors.torch import load_file  # noqa: E402

import sentinel.train.data as train_data  # noqa: E402
from sentinel.train.config import load_train_config  # noqa: E402
from sentinel.train.data import load_training_data  # noqa: E402
from sentinel.train import trainer  # noqa: E402
from sentinel.train.trainer import FoundationMismatch, TargetModuleMismatch, train  # noqa: E402
from tests.train_fixtures import CharTokenizer, GardenWorkdir, approved_registry  # noqa: E402

# 3 linear-attention + 1 full-attention layer: 3 x 3 + 1 x 4 attention/DeltaNet + 4 x 3 MLP targets
TINY_TARGETS = 25


def tiny_model(revision: str):
    from transformers import AutoModelForCausalLM, Qwen3_5Config

    text = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "vocab_size": 256,
        "max_position_embeddings": 4096,
        "mtp_num_hidden_layers": 0,
    }
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(Qwen3_5Config(text_config=text))
    model.config._commit_hash = None  # as for the real Ornith checkpoint: never used as evidence
    return model


@pytest.fixture(autouse=True)
def verified_files(monkeypatch: pytest.MonkeyPatch):
    """The tiny model has no Hub snapshot; stand in for the file-digest proof (tests/test_hf_revision.py covers it)."""
    calls = []

    def verify(config):
        calls.append(config.revision)
        return {"revision": config.revision, "method": "test", "files_sha256": {}}

    monkeypatch.setattr(trainer, "verify_foundation", verify)
    return calls


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    garden = GardenWorkdir()
    monkeypatch.setattr(train_data, "load_registry", approved_registry)
    data = load_training_data(garden.write().config_path, approvals=garden.approvals)
    base = load_train_config()
    config = dataclasses.replace(
        base,
        quantization=dataclasses.replace(base.quantization, mode="none", compute_dtype="float32"),
        lora=dataclasses.replace(base.lora, expected_target_count=TINY_TARGETS),
        training=dataclasses.replace(
            base.training,
            micro_batch_size=1,
            gradient_accumulation_steps=2,
            num_epochs=50,
            max_steps=4,
            eval_every_steps=2,
            save_every_steps=2,
            keep_last_checkpoints=2,
            gradient_checkpointing=False,
            learning_rate=1e-3,
        ),
        output_dir=tmp_path / "run",
    )
    yield config, data
    garden.cleanup()


def loader(config):
    return tiny_model(config.revision), CharTokenizer()


def test_train_checkpoint_resume_and_adapter_only_output(setup) -> None:
    config, data = setup
    run = train(config, data, model_loader=loader, log=lambda _: None)
    assert run["status"] == "completed"
    assert run["lora"]["target_modules"] == TINY_TARGETS
    assert run["foundation"]["loaded_revision"] == config.revision
    assert run["foundation"]["revision_verification"]["method"] == "test"  # proven by files, not by config._commit_hash
    assert run["state"]["step"] == 4 and run["data"]["train_dropped_overlength"] == []
    assert all(e["validation_loss"] is not None for e in run["state"]["evaluations"])

    adapter = config.output_dir / "adapter"
    tensors = load_file(str(adapter / "adapter_model.safetensors"))
    assert tensors and all("lora_" in key for key in tensors)
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    assert adapter_config["revision"] == config.revision
    assert not list(adapter.glob("model*.safetensors"))  # no base weights written

    checkpoints = sorted(p.name for p in (config.output_dir / "checkpoints").iterdir())
    assert checkpoints == ["step-000002", "step-000004"]
    stored = json.loads((config.output_dir / "run.json").read_text())
    assert stored["status"] == "completed" and stored["data"]["sha256"] == data.sha256

    resumed_config = dataclasses.replace(config, training=dataclasses.replace(config.training, max_steps=6))
    resumed = train(resumed_config, data, resume=True, model_loader=loader, log=lambda _: None)
    assert resumed["status"] == "completed" and resumed["resumed_from"].endswith("step-000004")
    assert resumed["state"]["step"] == 6


def test_wrong_foundation_revision_is_refused(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    config, data = setup
    monkeypatch.setattr(trainer, "verify_foundation", lambda cfg: {"revision": "0" * 40, "method": "test"})
    with pytest.raises(FoundationMismatch):
        train(config, data, model_loader=loader, log=lambda _: None)
    assert json.loads((config.output_dir / "run.json").read_text())["status"] == "failed"


def test_unverifiable_revision_is_refused(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    from sentinel.hf_revision import RevisionUnverified

    config, data = setup

    def unverifiable(cfg):
        try:
            raise RevisionUnverified("model-00001-of-00004.safetensors: sha256 mismatch")
        except RevisionUnverified as exc:
            raise FoundationMismatch(str(exc)) from exc

    monkeypatch.setattr(trainer, "verify_foundation", unverifiable)
    with pytest.raises(FoundationMismatch, match="sha256 mismatch"):
        train(config, data, model_loader=loader, log=lambda _: None)
    run = json.loads((config.output_dir / "run.json").read_text())
    assert run["status"] == "failed" and run["foundation"]["loaded_revision"] is None


def test_target_module_drift_is_refused(setup) -> None:
    config, data = setup
    config = dataclasses.replace(config, lora=dataclasses.replace(config.lora, expected_target_count=200))
    with pytest.raises(TargetModuleMismatch):
        train(config, data, model_loader=loader, log=lambda _: None)


def test_out_of_memory_is_recorded_with_a_hint(setup) -> None:
    config, data = setup

    def oom(cfg):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        train(config, data, model_loader=oom, log=lambda _: None)
    run = json.loads((config.output_dir / "run.json").read_text())
    assert run["status"] == "failed_oom" and "micro_batch_size" in run["hint"]


def test_tampered_checkpoint_is_refused_and_pickles_never_execute(setup, tmp_path) -> None:
    config, data = setup
    train(config, data, model_loader=loader, log=lambda _: None)
    latest = sorted((config.output_dir / "checkpoints").iterdir())[-1]
    resumed_config = dataclasses.replace(config, training=dataclasses.replace(config.training, max_steps=6))

    # 1. any modified file is detected before anything is loaded
    state_file = latest / "state.json"
    original = state_file.read_text()
    state_file.write_text(original.replace('"step": 4', '"step": 1'))
    with pytest.raises(RuntimeError, match="modified after it was written"):
        train(resumed_config, data, resume=True, model_loader=loader, log=lambda _: None)
    state_file.write_text(original)

    # 2. an attacker who also rewrites checksums.json still cannot run code through the pickle
    marker = tmp_path / "pwned"

    class Planted:
        def __reduce__(self):
            return (Path.touch, (marker,))

    torch.save({"optimizer": Planted()}, latest / "trainer_state.pt")
    from sentinel.train.trainer import CHECKSUMS, _file_digests

    (latest / CHECKSUMS).write_text(json.dumps(_file_digests(latest)))
    with pytest.raises(Exception, match="(?i)weights_only|unpickl|unsupported"):
        train(resumed_config, data, resume=True, model_loader=loader, log=lambda _: None)
    assert not marker.exists()


def test_logged_loss_is_the_mean_of_the_optimizer_step(setup) -> None:
    from sentinel.train.data import batches, encode_all
    from sentinel.train.trainer import _to_tensors, apply_lora

    config, data = setup
    config = dataclasses.replace(
        config,
        lora=dataclasses.replace(config.lora, dropout=0.0),
        training=dataclasses.replace(config.training, max_steps=1, logging_every_steps=1, learning_rate=0.0, warmup_ratio=0.0),
    )
    run = train(config, data, model_loader=loader, log=lambda _: None)
    logged = run["state"]["history"][0]["loss"]

    # the same two micro-batches through an identical, unchanged model (learning rate 0)
    model, tokenizer = loader(config)
    model, _ = apply_lora(model, config, gradient_checkpointing=False)
    examples, _ = encode_all(tokenizer, data.train, config.data.max_seq_len, config.data.end_of_turn)
    first_step = batches(examples, 1, epoch=0, seed=config.training.seed)[:2]
    with torch.no_grad():
        losses = [float(model(**_to_tensors(b, tokenizer.pad_token_id, model.device)).loss) for b in first_step]
    assert losses[0] != pytest.approx(losses[1])
    assert logged == pytest.approx(sum(losses) / 2, abs=1e-4)


def test_patch_task_trains_and_is_recorded(setup, monkeypatch) -> None:
    config, _ = setup
    garden = GardenWorkdir()
    monkeypatch.setattr(train_data, "load_registry", approved_registry)
    try:
        data = load_training_data(garden.write().config_path, approvals=garden.approvals, tasks=("detection", "patch"))
        config = dataclasses.replace(config, data=dataclasses.replace(config.data, tasks=("detection", "patch")))
        run = train(config, data, model_loader=loader, log=lambda _: None)
        assert run["status"] == "completed" and run["data"]["tasks"] == ["detection", "patch"]
        assert run["data"]["examples_by_task"]["train"]["patch"] == 1
        record = json.loads((config.output_dir / "adapter" / "training_run.json").read_text())
        assert record["tasks"] == ["detection", "patch"] and record["prompt_version"] == "quickeval-review-v2"
        assert record["patch_prompt_version"] == "sentinel-patch-v1"
    finally:
        garden.cleanup()


def test_continued_run_starts_from_the_selected_checkpoint_with_a_new_optimizer(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    import peft.utils.save_and_load as peft_save

    from sentinel.train.config import InitAdapterSettings
    from sentinel.train.trainer import InitAdapterMismatch

    config, data = setup
    root = config.output_dir.parent
    # the tiny model carries the foundation's name; PEFT must not compare its vocabulary with the Hub's
    monkeypatch.setattr(peft_save, "check_file_exists_on_hf_hub", lambda *a, **k: None)

    def loader(config):  # as from_pretrained(model_id) names the base model in adapter_config.json
        model = tiny_model(config.revision)
        model.config._name_or_path = model.name_or_path = config.model_id
        return model, CharTokenizer()

    train(config, data, model_loader=loader, log=lambda _: None, project_root=root)
    source = config.output_dir / "checkpoints" / "step-000004"
    settings = InitAdapterSettings(f"{config.output_dir.name}/checkpoints/step-000004", 4, config.sha256, data.sha256)
    continued = dataclasses.replace(
        config, init_adapter=settings, output_dir=root / "continued", training=dataclasses.replace(config.training, max_steps=2)
    )
    run = train(continued, data, model_loader=loader, log=lambda _: None, project_root=root)
    assert run["status"] == "completed", run.get("error")
    assert run["init_adapter"]["tensors"] == len(load_file(str(source / "adapter" / "adapter_model.safetensors")))
    assert run["state"]["step"] == 2  # a new schedule: steps count from zero, the source optimizer is not loaded
    provenance = json.loads((root / "continued" / "checkpoints" / "step-000002" / "provenance.json").read_text())
    assert provenance["init_adapter_weights_sha256"] == run["init_adapter"]["weights_sha256"]

    wrong_data = dataclasses.replace(continued, init_adapter=dataclasses.replace(settings, source_data_sha256="0" * 64), output_dir=root / "x")
    with pytest.raises(InitAdapterMismatch, match="source run"):
        train(wrong_data, data, model_loader=loader, log=lambda _: None, project_root=root)
    assert json.loads((root / "x" / "run.json").read_text())["status"] == "failed"
    with pytest.raises(InitAdapterMismatch):
        trainer.check_init_adapter(dataclasses.replace(continued, lora=dataclasses.replace(config.lora, rank=8)), root)


def test_region_first_training_replays_unsaved_window_with_the_same_weights(setup, monkeypatch):
    from sentinel.eval import g1_contract as contract

    config, data = setup
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, supervision_layer=contract.SUPERVISION_LAYER),
        training=dataclasses.replace(config.training, logging_every_steps=1),
        objective=load_train_config(Path("configs/train/qlora_ornith15_9b_v7_dso1_g1_seed1234.yaml")).objective,
    )

    def with_region(example):
        *prompt, reply = example["messages"]
        content = {"region": [{"start_line": 1, "end_line": 1}], **json.loads(reply["content"])}
        return {**example, "prompt_version": contract.PROMPT_VERSION,
                "messages": [*prompt, {**reply, "content": json.dumps(content)}]}

    layer = {"version": contract.SUPERVISION_LAYER, "test": "synthetic"}
    data = dataclasses.replace(data, train=list(map(with_region, data.train)),
                               validation=list(map(with_region, data.validation)), supervision_layer=layer)
    last_step = 0

    def log(line):
        nonlocal last_step
        if line.startswith("{"):
            last_step = json.loads(line)["step"]

    real_loss = trainer.objective_loss

    def interrupt(*args):
        if last_step == 3:
            raise KeyboardInterrupt
        return real_loss(*args)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "objective_loss", interrupt)
        with pytest.raises(KeyboardInterrupt):
            train(config, data, model_loader=loader, log=log)

    output = config.output_dir
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "interrupted" and run["state"]["step"] == 3
    assert run["interrupt_checkpoint"].endswith("step-000002")
    assert not (output / "checkpoints/step-000003").exists()
    checkpoint = Path(run["interrupt_checkpoint"])
    adapter = json.loads((checkpoint / "adapter/training_run.json").read_text())
    assert adapter["prompt_version"] == contract.PROMPT_VERSION and adapter["supervision_layer"] == layer

    resumed = train(config, data, resume=True, model_loader=loader, log=lambda _: None)
    clean_config = dataclasses.replace(config, output_dir=output.with_name("uninterrupted"))
    train(clean_config, data, model_loader=loader, log=lambda _: None)
    assert resumed["status"] == "completed" and resumed["state"]["step"] == 4
    assert resumed["resumed_from"] == str(checkpoint)
    assert "oracle_region_decision" in resumed["state"]["evaluations"][-1]["validation"]
    assert resumed["data"]["region_decision_weight"]["train"]["finding"]["median_added_supervised_tokens"] > 0
    resumed_weights = load_file(str(output / "adapter/adapter_model.safetensors"))
    clean_weights = load_file(str(clean_config.output_dir / "adapter/adapter_model.safetensors"))
    assert set(resumed_weights) == set(clean_weights)
    assert all(torch.equal(tensor, clean_weights[key]) for key, tensor in resumed_weights.items())


def test_g0_trainer_legacy_loss_checkpoint_and_resume(setup, monkeypatch):
    """Tiny synthetic CPU model; AWS placement and readiness are separately checked."""
    from sentinel.eval import cache_validation, preflight
    from sentinel.eval.prompt import G0_PROMPT_VERSION, system_prompt
    from sentinel.train import g0
    from sentinel.train.config import E2_CONFIG, G0_LAYER
    from sentinel.train.data import encode_all, encoding_sha256

    cfg, data = setup
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, supervision_layer=G0_LAYER),
                              objective=load_train_config(E2_CONFIG).objective)
    def ablate(row):
        system, user, reply = row["messages"]
        payload = json.loads(reply["content"])
        del payload["evidence"]
        return {**row, "prompt_version": G0_PROMPT_VERSION, "messages": [
            {**system, "content": system_prompt(G0_PROMPT_VERSION)}, user,
            {**reply, "content": json.dumps(payload)}]}
    data = dataclasses.replace(data, train=list(map(ablate, data.train)), validation=list(map(ablate, data.validation)),
                               supervision_layer={"layer": G0_LAYER, "prompt_version": G0_PROMPT_VERSION},
                               readiness_sha256="b" * 64)
    digests = {name: encoding_sha256(encode_all(CharTokenizer(), getattr(data, name), 4096, "<|im_end|>")[0])
               for name in ("train", "validation")}
    data = dataclasses.replace(data, encoding_digests=digests)
    monkeypatch.setenv("G0_GPU_APPROVED", "1")
    monkeypatch.setattr(g0, "SCHEDULE", {"steps_per_epoch": 2, "total_steps": 4})
    monkeypatch.setattr(g0, "readiness", lambda config, data: (data, {}))
    monkeypatch.setattr(preflight, "placement", lambda _: {"parameters_by_device": {"cuda": 100}, "offloading": False})
    monkeypatch.setattr(cache_validation, "selected_kernels", lambda _: dict.fromkeys("abcd", "synthetic.optimized"))

    save = trainer.save_checkpoint
    def stop_after_saving(*args, **kwargs):
        save(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as interrupted:
        interrupted.setattr(trainer, "save_checkpoint", stop_after_saving)
        with pytest.raises(KeyboardInterrupt):
            train(cfg, data, model_loader=loader, log=lambda _: None)
    checkpoint = cfg.output_dir / "checkpoints/step-000002"
    # A random tiny model has its own vocabulary, so do not name it after the
    # Hub foundation: PEFT would see resized embeddings and try to save them.
    # tests/test_g0.py checks the full adapter identity at evaluation.
    trainer.verify_checkpoint_files(checkpoint)
    identity = json.loads((checkpoint / "adapter" / "training_run.json").read_text())
    assert identity["base_model"] == cfg.model_id and identity["base_revision"] == cfg.revision
    assert identity["prompt_version"] == G0_PROMPT_VERSION and identity["checkpoint_step"] == 2
    assert identity["objective"] == {"decision_token_weight": 10.0, "patch_task_weight": 1.0}
    assert identity["encoding_digests"] == digests
    result = train(cfg, data, resume=True, model_loader=loader, log=lambda _: None)
    assert result["status"] == "completed" and result["state"]["step"] == 4
    assert result["resumed_from"] == str(checkpoint)
    assert result["data"]["train_dropped_overlength"] == []


def test_curated_patch_only_cpu_checkpoint_resume(setup, monkeypatch):
    """Synthetic patch text only, no private examples or pretrained weights."""
    config, _ = setup
    from sentinel.garden import regression_pairs as rp
    from sentinel.train.curated import configuration
    from tests.test_regression_pairs import fixture

    base, _, _ = configuration()
    cfg = dataclasses.replace(config, data=base.data, objective=base.objective)
    rows = [rp.render(dict(fixture(), line=i), approved_for_training=True) for i in range(4)]
    encoded, dropped = train_data.encode_all(CharTokenizer(), rows, cfg.data.max_seq_len, cfg.data.end_of_turn)
    assert not dropped
    digests = {"train": train_data.encoding_sha256(encoded), "validation": train_data.encoding_sha256([])}
    data = train_data.TrainingData(rows, [], "synthetic", tuple(x["record_id"] for x in rows), 1,
                                   tasks=("patch",), encoding_digests=digests)
    run = train(cfg, data, model_loader=loader, log=lambda _: None)
    assert run["status"] == "completed" and run["state"]["step"] == 4
    cp = cfg.output_dir / "checkpoints/step-000004"
    trainer.verify_checkpoint_files(cp)
    trainer.verify_checkpoint_files(cfg.output_dir / "adapter")
    for folder in (cp / "adapter", cfg.output_dir / "adapter"):
        meta = json.loads((folder / "training_run.json").read_text())
        assert meta["patch_prompt_versions"] == ["quality-regression-v1"]
        assert meta["tasks"] == ["patch"] and meta["prompt_version"] is None
    extended = dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, max_steps=5))
    result = train(extended, data, resume=True, model_loader=loader, log=lambda _: None)
    assert result["state"]["step"] == 5
    with pytest.raises(ValueError, match="tokenization"):
        train(cfg, dataclasses.replace(data, encoding_digests={"train": "wrong"}), model_loader=loader, log=lambda _: None)
