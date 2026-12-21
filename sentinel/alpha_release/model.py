"""Private BF16 export and offline detection using the existing decoding contract."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from sentinel.alpha_release.evidence import (
    BASE, CHECKPOINT, HEX, MODEL, REVISION, TOKENIZER_FILES, VERSION,
    json_bytes, read_json, require, sha256,
)
from sentinel.eval.backends import (
    GenerationSettings, HFBackend, RuntimeSettings, adapter_file_tensors, package_versions,
    reset_cuda_peak_memory, stop_token_ids, verify_parameters,
)
from sentinel.eval.decision_scores import decision_token_ids
from sentinel.eval.parse import PARSER_VERSION, parse_model_output
from sentinel.eval.prompt import PROMPT_VERSION, build_messages, prompt_sha256

ARCHITECTURE = "Qwen3_5ForCausalLM"
PARAMETERS = 8_953_803_264
# The existing v0.1.0 export stores both IDs; its immutable files are not changed.
EOS = [248046, 248044]
PAD = 248044
# Actual E2 Step 200 greedy AND calibrated run artifacts recorded only <|im_end|>.
# <|endoftext|> is padding, not a stop token of that historical reference.
HISTORICAL_EOS = [248046]
DECODING_POLICY = "e2-step-200-eot-only-v1"
SHARD = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")
MANIFEST = "release-manifest.json"
SUMS = "SHA256SUMS"
CAL_POLICY = "sentinel-decision-boundary-v1"
MODEL_FILES = TOKENIZER_FILES | {"config.json", "generation_config.json", "model.safetensors.index.json"}
DETECTION_TOKENS = 384
PATCH_TOKENS = 1024
MAX_INPUT_TOKENS = 4096
LANGUAGES = ("python", "javascript", "typescript", "go")


def load_tokenizer(directory: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    require(stop_token_ids(tokenizer, None) == HISTORICAL_EOS and tokenizer.pad_token_id == PAD, "wrong Ornith EOS or pad tokens")
    require(tokenizer.convert_tokens_to_ids(tokenizer.eos_token) == EOS[0], "wrong tokenizer EOS")
    decision_token_ids(tokenizer)
    return tokenizer


def check_chat_template(tokenizer, *, default_non_thinking: bool) -> None:
    messages = [{"role": "user", "content": "Review this function."}]
    options = {"tokenize": False, "add_generation_prompt": True}
    non_thinking = tokenizer.apply_chat_template(messages, enable_thinking=False, **options)
    require(non_thinking.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "incorrect non-thinking prompt suffix")
    if default_non_thinking:
        require(tokenizer.apply_chat_template(messages, **options) == non_thinking, "chat template must default to non-thinking")


def copy_tokenizer(source: Path, destination: Path) -> None:
    for name in sorted(TOKENIZER_FILES - {"chat_template.jinja"}):
        shutil.copyfile(source / name, destination / name)
    # Preserve the original rendered prompt with enable_thinking=False, including whitespace.
    template = (source / "chat_template.jinja").read_text()
    old = "enable_thinking is defined and enable_thinking is false"
    require(template.count(old) == 1, "unexpected Foundation chat template")
    template = template.replace(old, "enable_thinking is not defined or enable_thinking is false")
    (destination / "chat_template.jinja").write_text(template, encoding="utf-8")


def bf16_weights(model, *, count: int | None = None) -> None:
    require(type(model).__name__ == ARCHITECTURE, "incorrect text model architecture")
    require(
        not getattr(model, "is_quantized", False) and not getattr(model.config, "quantization_config", None),
        "quantized weights cannot enter the BF16 merge",
    )
    dtypes = verify_parameters(model.named_parameters(), None)["foundation_parameter_dtypes"]
    require(set(dtypes) == {"bfloat16"} and (count is None or dtypes["bfloat16"] == count), "wrong BF16 text parameter count or dtype")


def load_text_model(directory: Path, device: str, *, foundation: bool, count: int | None = PARAMETERS):
    import torch
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": device}, output_loading_info=True,
    )
    unexpected = info.get("unexpected_keys", [])
    require(
        not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs"))
        and (not unexpected or foundation and all(k.startswith(("model.visual.", "mtp.")) for k in unexpected)),
        "model load left missing, mismatched or unexpected text tensors",
    )
    bf16_weights(model, count=count)
    return model.eval()


def attach_adapter(model, adapter: Path, name: str = "default"):
    from peft import PeftModel

    adapted = PeftModel.from_pretrained(model, adapter, adapter_name=name, is_trainable=False)
    tensors = adapter_file_tensors(adapter / "adapter_model.safetensors")
    checked = verify_parameters(adapted.named_parameters(), tensors, adapter_name=name)
    require(checked["adapter_verification"]["ok"], "loaded LoRA tensors differ from the original adapter")
    require(set(checked["foundation_parameter_dtypes"]) == {"bfloat16"}, "adapter loaded over a non-BF16 Foundation")
    return adapted.eval()


def merge_once(adapted, *, count: int | None = PARAMETERS):
    require(
        list(getattr(adapted, "peft_config", {})) == ["default"]
        and any(".lora_A." in name for name, _ in adapted.named_parameters()),
        "exactly one unmerged adapter is required",
    )
    require(not any(getattr(layer, "merged", False) for layer in adapted.modules()), "adapter already merged")
    merged = adapted.merge_and_unload(safe_merge=True, adapter_names=["default"])
    bf16_weights(merged, count=count)
    require(not any(".lora_" in k for k, _ in merged.named_parameters()), "LoRA parameters survived merge")
    return merged.eval()


def set_generation_config(model) -> None:
    from transformers import GenerationConfig

    model.config.architectures = [ARCHITECTURE]
    model.config.eos_token_id = EOS
    model.config.pad_token_id = PAD
    model.config.use_cache = True
    model.generation_config = GenerationConfig(
        eos_token_id=EOS, pad_token_id=PAD, do_sample=False, use_cache=True, max_new_tokens=DETECTION_TOKENS,
    )


def shard_names(directory: Path) -> set[str]:
    index = read_json(directory / "model.safetensors.index.json")
    weights = index["weight_map"]
    files = set(weights.values())
    require(len(files) >= 2 and all(SHARD.fullmatch(n) for n in files), "invalid or unsharded Safetensors index")
    return files


def verify_shards(directory: Path) -> None:
    from safetensors import safe_open

    index = read_json(directory / "model.safetensors.index.json")["weight_map"]
    for shard in sorted(shard_names(directory)):
        with safe_open(directory / shard, framework="pt", device="cpu") as handle:
            require(set(handle.keys()) == {key for key, name in index.items() if name == shard}, "shard keys differ from the index")
            for key in handle.keys():
                tensor = handle.get_slice(key)
                require(tensor.get_dtype() == "BF16" and not any(part in key for part in ("lora_", "visual.", "mtp.")), "unexpected exported tensor")


def flat_files(directory: Path) -> set[str]:
    children = list(directory.iterdir())
    require(all(p.is_file() and not p.is_symlink() for p in children), "release directory must contain only regular files")
    return {p.name for p in children}


def write_release_manifest(directory: Path, identity: dict) -> dict:
    allowed = MODEL_FILES | shard_names(directory)
    require(flat_files(directory) == allowed, "unexpected files in BF16 export")
    files = {name: sha256(directory / name) for name in sorted(allowed)}
    manifest = {**identity, "files_sha256": files}
    (directory / MANIFEST).write_bytes(json_bytes(manifest))
    (directory / SUMS).write_text(checksum_text({**files, MANIFEST: sha256(directory / MANIFEST)}))
    return manifest


def checksum_text(files: dict) -> str:
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(files.items()))


def verify_release(directory: Path, *, packaged: bool = False) -> dict:
    files = flat_files(directory)
    manifest = read_json(directory / MANIFEST)
    expected = manifest["files_sha256"]
    core = MODEL_FILES | shard_names(directory)
    require(
        (manifest["model"], manifest["version"], manifest["foundation"]["id"], manifest["foundation"]["revision"])
        == (MODEL, VERSION, BASE, REVISION)
        and manifest["architecture"] == ARCHITECTURE and manifest["format"] == "bf16-safetensors"
        and manifest["merge_count"] == 1 and manifest["checkpoint"]["checkpoint_step"] == 200
        and manifest["prompt_sha256"] == prompt_sha256() and manifest["calibration_policy"] == CAL_POLICY,
        "manifest does not identify this release and decoding contract",
    )
    require(set(expected) == core and core | {MANIFEST, SUMS} <= files, "incomplete BF16 release allowlist")
    require(packaged or files == core | {MANIFEST, SUMS}, "unexpected release files")
    for name in sorted(core):
        require(bool(HEX.fullmatch(expected[name])) and sha256(directory / name) == expected[name], f"release digest mismatch: {name}")
    checkpoint = manifest["checkpoint"]
    calibration = checkpoint["calibration"]
    require(
        calibration["adapter_sha256"] == checkpoint["checkpoint_files_sha256"]["adapter/adapter_model.safetensors"]
        and HEX.fullmatch(calibration["source_sha256"]) is not None,
        "calibration is disconnected from the adapter or origin",
    )
    GenerationSettings(finding_logit_bias=calibration["bias"])
    if not packaged:
        sums = checksum_text({**expected, MANIFEST: sha256(directory / MANIFEST)})
        require((directory / SUMS).read_text() == sums, "invalid release checksum list")
    return manifest


def rename_new_directory(source: Path, destination: Path) -> None:
    # Linux RENAME_NOREPLACE makes committing a completed stage atomic even if another run won the race.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def generation_backend(model, tokenizer, device: str, *, foundation: bool, bias: float = 0.0, tokens: int = DETECTION_TOKENS):
    """Validate the native configuration by artifact role, then use E2's historical stop policy.

    Foundation and attached E2 load the pinned Foundation generation settings. The
    already-exported merged model has an additional PAD stop in its serialized config.
    Do not silently accept any other native stop IDs or modify either loaded model.
    HFBackend operates on a deep copy; the same effective IDs must govern both
    Transformers generation and the backend's truncation/stopped flag.
    """
    backend = HFBackend(str(MODEL), None, RuntimeSettings(device=device), GenerationSettings(max_new_tokens=tokens, finding_logit_bias=bias))
    backend._model = model
    backend._tokenizer = tokenizer
    backend._configure_generation(model)
    expected = HISTORICAL_EOS if foundation else EOS
    native = list(backend._stop_ids)
    configured = model.generation_config.eos_token_id
    valid_native = (
        configured is None or configured == HISTORICAL_EOS[0] or configured == HISTORICAL_EOS
    ) if foundation else configured == EOS
    require(
        valid_native and native == expected and backend._generation_config.eos_token_id == expected,
        "loaded generation config has wrong stop tokens for the artifact role",
    )
    require(
        tokenizer.pad_token_id == PAD and backend._generation_config.pad_token_id == PAD,
        "loaded generation config has wrong pad token",
    )
    backend._stop_ids = list(HISTORICAL_EOS)
    backend._generation_config.eos_token_id = list(HISTORICAL_EOS)
    require(
        backend._stop_ids == backend._generation_config.eos_token_id == HISTORICAL_EOS,
        "reference generation config has wrong stop tokens",
    )
    backend.release_decoding = {
        "policy": DECODING_POLICY,
        "native_stop_ids": native,
        "effective_stop_ids": list(backend._stop_ids),
        "pad_token_id": backend._generation_config.pad_token_id,
    }
    return backend


def open_release(directory: Path, manifest: dict, device: str, *, greedy: bool):
    tokenizer = load_tokenizer(directory)
    check_chat_template(tokenizer, default_non_thinking=True)
    model = load_text_model(directory, device, foundation=False)
    bias = 0.0 if greedy else manifest["checkpoint"]["calibration"]["bias"]
    return generation_backend(model, tokenizer, device, foundation=False, bias=bias)


def export(root: Path, foundation: Path, output: Path, frozen: dict, device: str) -> None:
    import gc
    import torch

    require(device.startswith("cuda:") and torch.cuda.is_available(), "export requires an explicitly selected CUDA GPU")
    torch.cuda.set_device(device)
    require(torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0] >= 22 * 1024**3, "CUDA export needs BF16 and at least 22 GiB free GPU memory")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    reset_cuda_peak_memory(torch)
    with tempfile.TemporaryDirectory(prefix=".alpha-export-", dir=output.parent) as temp:
        stage = Path(temp)
        base = load_text_model(foundation, device, foundation=True)
        adapted = attach_adapter(base, root / CHECKPOINT / "adapter")
        with torch.no_grad():
            merged = merge_once(adapted)
        set_generation_config(merged)
        merged.save_pretrained(stage, max_shard_size="4GB", save_original_format=False)
        del merged, adapted, base
        gc.collect()
        torch.cuda.empty_cache()
        copy_tokenizer(foundation, stage)
        verify_shards(stage)
        manifest = write_release_manifest(stage, {
            "model": MODEL, "version": VERSION, "classification": "Research Preview",
            "architecture": ARCHITECTURE, "format": "bf16-safetensors", "merge_count": 1,
            "foundation": {"id": BASE, "revision": REVISION, "files_sha256": frozen["foundation_files_sha256"]},
            "checkpoint": frozen["e2"], "export_code_commit": frozen["code_commit"], "freeze_sha256": frozen["freeze_sha256"],
            "calibration_policy": CAL_POLICY, "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(),
            "parser_version": PARSER_VERSION, "generation": GenerationSettings().as_dict(),
            "special_tokens": {"eos": EOS, "pad": PAD}, "export_packages": package_versions(),
        })
        verify_release(stage)
        fresh = open_release(stage, manifest, device, greedy=True)
        require(fresh._model.generation_config.do_sample is False, "fresh export did not load greedy by default")
        rename_new_directory(stage, output)


def strict_response(text: str, case: dict, *, stopped: bool) -> dict:
    if not stopped:
        return {"decision": "invalid", "error": "response did not end on a configured stop token"}
    parsed = parse_model_output(text, case, final_only=True)
    if parsed.error:
        return {"decision": "invalid", "error": "response does not satisfy the structured output contract"}
    # The historical scorer accepts normalized formatting. The released interface additionally enforces
    # the exact v2 JSON shape and spelling, without returning any discarded text.
    body = json.loads(text)
    decision = parsed.prediction["decision"]
    fields = {"decision", "evidence"}
    if decision == "finding":
        fields |= {"cwe", "start_line", "end_line"}
    if (
        set(body) != fields or body["decision"] != decision or parsed.evidence is None
        or decision == "finding" and body["cwe"] != parsed.prediction["finding"]["cwe"]
    ):
        return {"decision": "invalid", "error": "response does not satisfy the structured output contract"}
    return body


def review(backend, case: dict) -> dict:
    messages = build_messages(case)
    template = backend._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = backend._tokenizer(template, add_special_tokens=False)["input_ids"]
    require(len(ids) <= MAX_INPUT_TOKENS, f"rendered input exceeds {MAX_INPUT_TOKENS} tokens")
    result = backend.generate(messages)
    return strict_response(result.text, case, stopped=result.stopped is True and not result.interrupted)
