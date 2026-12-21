from pathlib import Path

import pytest

from sentinel.alpha_release.evidence import (
    BASE, MODEL, REVISION, VERSION, input_path, json_bytes, sha256, sha256_text,
)
from sentinel.alpha_release.model import (
    ARCHITECTURE, CAL_POLICY, MODEL_FILES, SUMS, attach_adapter, load_text_model, merge_once,
    rename_new_directory, set_generation_config, strict_response, verify_release, verify_shards, write_release_manifest,
)
from sentinel.alpha_release.publication import verify_approval
from sentinel.alpha_release.qualification import load_fingerprints, matched_fingerprint, score_delta
from sentinel.eval.prompt import prompt_sha256


def test_strict_release_response():
    case = {"case_id": "x", "code": "x = 1\ny = 2\n"}
    finding = '{"decision":"finding","cwe":"CWE-20","start_line":1,"end_line":2,"evidence":"Input is unchecked."}'
    assert strict_response(finding, case, stopped=True)["cwe"] == "CWE-20"
    for text in (
        "prefix " + finding, finding + " trailing text", finding.replace('"end_line":2', '"end_line":3'),
        finding.replace('"end_line":2', '"end_line":true'), finding.replace('"CWE-20"', '"cwe_20"'),
        '{"decision":"abstain"}', '{"decision":"abstain","decision":"no_finding","evidence":"Missing context."}',
        '{"decision":"no_finding","evidence":"Fine.","confidence":0.9}',
    ):
        assert strict_response(text, case, stopped=True)["decision"] == "invalid"
    assert strict_response(finding, case, stopped=False)["decision"] == "invalid"


def test_release_hashes_reject_extra_and_modified_files(tmp_path):
    names = MODEL_FILES | {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
    for name in names:
        (tmp_path / name).write_text(name)
    (tmp_path / "model.safetensors.index.json").write_bytes(json_bytes({
        "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"},
    }))
    adapter = "a" * 64
    identity = {
        "model": MODEL, "version": VERSION, "foundation": {"id": BASE, "revision": REVISION},
        "architecture": ARCHITECTURE, "format": "bf16-safetensors", "merge_count": 1,
        "prompt_sha256": prompt_sha256(), "calibration_policy": CAL_POLICY,
        "checkpoint": {"checkpoint_step": 200, "checkpoint_files_sha256": {"adapter/adapter_model.safetensors": adapter},
                       "calibration": {"adapter_sha256": adapter, "source_sha256": "b" * 64, "bias": -0.12545}},
    }
    write_release_manifest(tmp_path, identity)
    assert verify_release(tmp_path)["checkpoint"]["calibration"]["bias"] == -0.12545
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected"):
        verify_release(tmp_path)
    (tmp_path / "adapter_config.json").unlink()
    (tmp_path / "tokenizer_config.json").write_text("different bytes")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_release(tmp_path)


def test_atomic_export_refuses_existing_destination(tmp_path):
    stage, final = tmp_path / "stage", tmp_path / "final"
    stage.mkdir()
    final.mkdir()
    with pytest.raises(FileExistsError):
        rename_new_directory(stage, final)
    assert stage.is_dir() and final.is_dir()
    final.rmdir()
    rename_new_directory(stage, final)
    assert final.is_dir() and not stage.exists()


def test_input_path_rejects_case_alias(tmp_path):
    protected = tmp_path / "sealed"
    protected.write_text("a file whose content must not be accessed")
    (tmp_path / "development.jsonl").symlink_to(protected)
    with pytest.raises(ValueError, match="redirected research"):
        input_path(tmp_path, Path("development.jsonl"))


def test_privacy_fingerprint_controls(tmp_path):
    canary = "one ordinary synthetic phrase for a short benign fingerprint scanner self test"
    path = tmp_path / "fingerprints.json"
    path.write_bytes(json_bytes({
        "version": 1, "authorized_scope": "owned-or-explicitly-authorized", "window_words": 12,
        "sha256": [sha256_text(canary)],
    }))
    hashes = load_fingerprints(path)
    assert matched_fingerprint("context\n" + canary.replace(" ", "\t") + "\nending", hashes)
    assert not matched_fingerprint(canary.replace("ordinary", "different"), hashes)


def test_numeric_parity_keeps_three_decision_scores():
    left = {"logprob": {"finding": -2, "no_finding": -3, "abstain": -4}, "greedy_token": "finding", "prefix_greedy": True}
    right = {"logprob": {"finding": -2.25, "no_finding": -3, "abstain": -4}, "greedy_token": "finding", "prefix_greedy": False}
    summary = score_delta([left], [right])
    assert summary["max_absolute_delta"] == 0.25
    assert summary["decision_token_logprobs"] == 3
    assert summary["prefix_agreement"] == 0
    assert summary["greedy_token_agreement"] == 1


def test_owner_receipt_cannot_authorize_another_package(tmp_path):
    (tmp_path / SUMS).write_text("original")
    (tmp_path / "release-manifest.json").write_text("manifest")
    digest = sha256(tmp_path / SUMS)
    doc = {"version": VERSION, "hf_repo": "example/private", "visibility": "private",
           "package_checksums_sha256": digest, "model_manifest_sha256": sha256(tmp_path / "release-manifest.json"),
           "decisions": {}}
    receipt = tmp_path / "test-receipt.json"
    receipt.write_bytes(json_bytes(doc))
    with pytest.raises(ValueError, match="not bound"):
        verify_approval(receipt, tmp_path, "example/other")
    with pytest.raises(ValueError, match="not bound"):
        verify_approval(receipt, tmp_path, "example/private")


def test_tiny_qwen_bf16_lora_merge_and_fresh_roundtrip(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from tests.tiny_qwen import tiny_model
    from sentinel.alpha_release import model as release_model

    monkeypatch.setattr(release_model, "PAD", 0)
    monkeypatch.setattr(release_model, "EOS", [3, 0])
    foundation, adapter, destination = (tmp_path / name for name in ("foundation", "adapter", "merged"))
    seed = tiny_model().to(dtype=torch.bfloat16)
    seed.save_pretrained(foundation, save_original_format=False)
    config = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], task_type="CAUSAL_LM")
    trained = peft.get_peft_model(seed, config)
    with torch.no_grad():
        for name, parameter in trained.named_parameters():
            if ".lora_B." in name:
                parameter.fill_(0.005)
    trained.save_pretrained(adapter)
    base = load_text_model(foundation, "cpu", foundation=False, count=None)
    adapted = attach_adapter(base, adapter)
    original = base.state_dict()["model.layers.1.self_attn.q_proj.base_layer.weight"].clone()
    with torch.no_grad():
        merged = merge_once(adapted, count=None)
    merged_key = "model.layers.1.self_attn.q_proj.weight"
    assert not torch.equal(merged.state_dict()[merged_key], original)
    with pytest.raises(ValueError, match="exactly one unmerged adapter"):
        merge_once(merged, count=None)
    with pytest.raises(ValueError, match="exactly one unmerged adapter"):
        merge_once(adapted, count=None)
    set_generation_config(merged)
    merged.save_pretrained(destination, max_shard_size="50KB", save_original_format=False)
    verify_shards(destination)
    fresh = load_text_model(destination, "cpu", foundation=False, count=None)
    assert fresh.generation_config.eos_token_id == [3, 0]
    assert all(torch.equal(value, fresh.state_dict()[key]) for key, value in merged.state_dict().items())


def test_public_release_requires_separate_owner_and_fresh_load_approval(tmp_path):
    from sentinel.alpha_release.publication import GATES, PUBLIC_REPO

    (tmp_path / SUMS).write_text("frozen package")
    (tmp_path / "release-manifest.json").write_text("frozen model")
    approvals = {
        name: {"decision": "approved", "reviewer": "Reviewer", "date": "2026-12-03", "evidence_sha256": "a" * 64}
        for name in GATES | {"public_visibility", "independent_exact_package_load"}
    }
    approvals["owner_artifact_approval"]["reviewer"] = "Owner"
    approvals["public_visibility"]["reviewer"] = "Owner"
    receipt = {
        "version": VERSION, "hf_repo": PUBLIC_REPO, "visibility": "public",
        "model_manifest_sha256": sha256(tmp_path / "release-manifest.json"),
        "package_checksums_sha256": sha256(tmp_path / SUMS),
        "expected_public_head": "f" * 40, "decisions": approvals,
    }
    path = tmp_path / "approval.json"
    path.write_bytes(json_bytes(receipt))
    assert verify_approval(path, tmp_path, PUBLIC_REPO, public=True) == receipt
    with pytest.raises(ValueError, match="visibility"):
        verify_approval(path, tmp_path, PUBLIC_REPO)
    approvals["independent_exact_package_load"]["reviewer"] = "Owner"
    path.write_bytes(json_bytes(receipt))
    with pytest.raises(ValueError, match="separate fresh-load reviewer"):
        verify_approval(path, tmp_path, PUBLIC_REPO, public=True)


@pytest.mark.parametrize("foundation,native", [(True, [3]), (False, [3, 0])])
def test_e2_reference_generation_stop_behavior_with_hf_config(monkeypatch, foundation, native):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from types import SimpleNamespace
    from tests.tiny_qwen import CharTokenizer
    from sentinel.alpha_release import model as release_model

    monkeypatch.setattr(release_model, "PAD", 0)
    monkeypatch.setattr(release_model, "EOS", [3, 0])
    monkeypatch.setattr(release_model, "HISTORICAL_EOS", [3])
    model = SimpleNamespace(
        device="cpu", config=SimpleNamespace(use_cache=False),
        generation_config=transformers.GenerationConfig(eos_token_id=native, pad_token_id=0),
    )
    backend = release_model.generation_backend(model, CharTokenizer(), "cpu", foundation=foundation)
    for generated, stopped, text in (([5, 0, 6, 3], True, "5 0 6"), ([5, 0], False, "5 0")):
        def fixed_tokens(inputs, config):
            assert config.eos_token_id == [3]
            assert config.pad_token_id == 0
            return torch.cat([inputs["input_ids"], torch.tensor([generated])], dim=1)

        monkeypatch.setattr(backend, "_generate_sequence", fixed_tokens)
        result = backend.generate([{"role": "user", "content": "synthetic"}])
        assert result.stopped is stopped and result.text == text
        assert model.generation_config.eos_token_id == native
