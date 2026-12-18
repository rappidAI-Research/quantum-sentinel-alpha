"""Model backends for QuickEval.

A backend only ever receives the rendered chat messages, never ground truth. Heavy ML
dependencies are imported lazily so validation and scoring stay lightweight.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from sentinel.eval.baseline import detect
from sentinel.eval.controlled import OPEN, ReasoningBudget, ThinkingTransition, generate_controlled
from sentinel.eval.g1_contract import GenerationBudget
from sentinel.hf_revision import RevisionUnverified, reset_cuda_peak_memory, verify_loaded_revision

# Calibrated decoding: the largest finding bias generation accepts (and calibration may choose).
MAX_FINDING_LOGIT_BIAS = 20.0
# bnb-4bit-dq: NF4 with double quantization and the compute dtype, i.e. the base QLoRA adapters are trained on
QUANTIZATION_MODES = ("none", "bnb-8bit", "bnb-4bit", "bnb-4bit-dq")
# Inference cache for autoregressive generation (docs/EVAL_INFRASTRUCTURE.md § 1). The pinned foundation ships
# use_cache=false (a training default), so without an explicit setting every decoding step re-encodes the whole
# sequence. auto: the model's own cache when the model supports one (Qwen3.5: a hybrid cache of key/value layers
# and recurrent Gated-DeltaNet state); on: the same, but an unsupported model is an error; off: no cache
# (diagnostics, and reproducing artifacts made before the cache was enabled).
KV_CACHE_MODES = ("auto", "on", "off")
# Sampled generation reseeds torch before every case from (generation.seed, case_id): a resumed run draws exactly the
# random numbers an uninterrupted run would (docs/EVAL_INFRASTRUCTURE.md § 3).
SEED_PROTOCOLS = ("per-case-v1",)


class UnsupportedCacheConfiguration(RuntimeError):
    """The requested inference cache cannot be used with this model."""


def case_seed(base_seed: int, case_id: str, protocol: str = "per-case-v1") -> int:
    """The torch seed of one case under a seed protocol: independent of case order and of earlier cases."""
    import hashlib

    if protocol not in SEED_PROTOCOLS:
        raise ValueError(f"unknown seed protocol {protocol!r}; known: {SEED_PROTOCOLS}")
    digest = hashlib.sha256(f"qsa-{protocol}\x00{base_seed}\x00{case_id}".encode("utf-8")).hexdigest()
    return int(digest[:15], 16)


def quantization_kwargs(mode: str, dtype: Any) -> dict[str, Any]:
    """BitsAndBytesConfig arguments of a quantization mode ({} for none)."""
    if mode == "none":
        return {}
    if mode in ("bnb-4bit", "bnb-4bit-dq"):
        return {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": dtype, "bnb_4bit_use_double_quant": mode == "bnb-4bit-dq"}
    return {"load_in_8bit": True}
DTYPES = ("bfloat16", "float16", "float32")
MIN_TRANSFORMERS = "5.12"  # keep in sync with the [model] extra in pyproject.toml
# The chat template ends an assistant turn with this token. The pinned foundations ship no
# generation_config.json, so the config-derived EOS is <|endoftext|>: without an explicit stop the
# model would continue into a new turn after its answer.
END_OF_TURN = "<|im_end|>"


def stop_token_ids(tokenizer: Any, configured: Any) -> list[int]:
    """End-of-turn first, then whatever EOS the model config defines (deduplicated, in order)."""
    eot = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if not isinstance(eot, int) or eot < 0 or eot == getattr(tokenizer, "unk_token_id", None):
        raise RuntimeError(f"tokenizer has no single {END_OF_TURN} token; the chat template contract does not hold")
    extra = configured if isinstance(configured, list) else ([] if configured is None else [configured])
    ids: list[int] = []
    for token_id in [eot, *extra]:
        if isinstance(token_id, int) and token_id not in ids:
            ids.append(token_id)
    return ids


def truncate_at_stop(token_ids: list[int], stop_ids: list[int]) -> list[int]:
    """Generated tokens up to (not including) the first stop token: nothing after the turn is kept."""
    stops = set(stop_ids)
    for index, token_id in enumerate(token_ids):
        if token_id in stops:
            return token_ids[:index]
    return token_ids


@dataclass(frozen=True)
class GenerationSettings:
    """Decoding settings. Must be identical across bake-off candidates."""

    max_new_tokens: int = 384
    do_sample: bool = False
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    enable_thinking: bool = False
    seed: int = 0
    # sampled decoding only (greedy runs record nothing here, so their generation record is unchanged)
    seed_protocol: str = "per-case-v1"
    # Training Optimization v1: added to the log-probability of the `finding` decision token before the
    # decision is taken (the rest of the reply is generated as usual). 0.0 = plain greedy decoding. A non-zero
    # bias is part of the evaluated model and must be chosen on the training validation split, never on the
    # development set it is selected on or on a final test (sentinel.eval.decision_scores calibrate).
    finding_logit_bias: float = 0.0
    controlled_reasoning: ReasoningBudget | None = None
    region_first_budget: GenerationBudget | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if not self.do_sample and any(v is not None for v in (self.temperature, self.top_p, self.top_k)):
            raise ValueError("temperature/top_p/top_k require do_sample=true")
        if not math.isfinite(self.finding_logit_bias) or abs(self.finding_logit_bias) > MAX_FINDING_LOGIT_BIAS:
            raise ValueError(f"finding_logit_bias must be finite and within [-{MAX_FINDING_LOGIT_BIAS}, {MAX_FINDING_LOGIT_BIAS}]")
        if self.finding_logit_bias != 0.0 and self.do_sample:
            raise ValueError("finding_logit_bias is defined for greedy decoding only")
        if self.finding_logit_bias != 0.0 and self.enable_thinking:
            # the bias forces the reply prefix right after the prompt, which would skip the reasoning block
            raise ValueError("finding_logit_bias cannot be combined with enable_thinking")
        if self.controlled_reasoning is not None and (
            not self.enable_thinking or not self.do_sample
            or self.max_new_tokens != self.controlled_reasoning.reasoning_tokens + self.controlled_reasoning.final_tokens
        ):
            raise ValueError("controlled reasoning requires sampled thinking and max_new_tokens equal to the two budgets")
        if self.region_first_budget is not None and (
            self.do_sample or self.enable_thinking or self.controlled_reasoning is not None
            or self.max_new_tokens != self.region_first_budget.total
        ):
            raise ValueError("G1 phase budgets require greedy non-thinking generation and their exact token sum")
        if self.seed_protocol not in SEED_PROTOCOLS:
            raise ValueError(f"seed_protocol must be one of {SEED_PROTOCOLS}")

    def as_dict(self) -> dict[str, Any]:
        settings = asdict(self)
        if self.controlled_reasoning is None:
            del settings["controlled_reasoning"]  # preserve native-thinking and non-thinking fingerprints
        if self.region_first_budget is None:
            del settings["region_first_budget"]
        if settings["finding_logit_bias"] == 0.0:
            del settings["finding_logit_bias"]  # plain decoding keeps the generation record of every earlier run
        if not self.do_sample:
            del settings["seed_protocol"]  # greedy decoding draws no random numbers
        return settings


@dataclass(frozen=True)
class RuntimeSettings:
    """Hardware-facing settings. May differ between candidates only with a recorded reason."""

    device: str = "cuda"
    dtype: str = "bfloat16"
    quantization: str = "none"
    kv_cache: str = "auto"  # KV_CACHE_MODES; generation only (teacher-forced scoring and training never use it)

    def __post_init__(self) -> None:
        if self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}")
        if self.quantization not in QUANTIZATION_MODES:
            raise ValueError(f"quantization must be one of {QUANTIZATION_MODES}")
        if self.kv_cache not in KV_CACHE_MODES:
            raise ValueError(f"kv_cache must be one of {KV_CACHE_MODES}")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationResult:
    text: str
    generated_tokens: int | None = None
    prompt_tokens: int | None = None
    # the reply ended on a stop token (False: it hit max_new_tokens, or generation was interrupted)
    stopped: bool | None = None
    # generation was aborted (SIGTERM / second Ctrl+C): the result is partial and must never be recorded
    interrupted: bool = False
    reasoning: dict[str, Any] | None = None
    region_generation: dict[str, Any] | None = None


class ModelBackend(Protocol):
    name: str

    def load(self) -> None: ...

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult: ...

    def describe(self) -> dict[str, Any]:
        """Runtime facts for the run artifact (library versions, GPU, resolved revision)."""
        ...

    def peak_vram_gib(self) -> float | None: ...


class BaselineBackend:
    """Label-blind regex baseline speaking the model output contract.

    Exercises prompt -> output -> parser -> scorer without a GPU. Not a security model.
    """

    name = "baseline"
    _NUMBERED = re.compile(r"^\s*\d+ \| ?(.*)$")

    def load(self) -> None:
        return None

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult:
        parts = messages[-1]["content"].split("\nCode:\n", 1)
        if len(parts) < 2:  # not a QuickEval review prompt (e.g. coding regression): no answer
            return GenerationResult(text="")
        code_lines = [m.group(1) for line in parts[1].splitlines() if (m := self._NUMBERED.match(line))]
        hit = detect("\n".join(code_lines))
        if hit is None:
            payload: dict[str, Any] = {"decision": "no_finding", "evidence": "No baseline rule matched."}
        else:
            cwe, line = hit
            payload = {
                "decision": "finding",
                "cwe": cwe,
                "start_line": line,
                "end_line": line,
                "confidence": 0.55,
                "evidence": f"Baseline rule for {cwe} matched line {line}.",
            }
        return GenerationResult(text=json.dumps(payload))

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name}

    def peak_vram_gib(self) -> float | None:
        return None


# PEFT names a loaded LoRA tensor `<module>.lora_A.<adapter name>.weight`; the adapter file stores it
# as `<module>.lora_A.weight`.
_ADAPTER_PARAMETER = re.compile(r"\.(lora_(?:A|B|embedding_A|embedding_B|magnitude_vector))\.")
_SAFETENSORS_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16"}


def adapter_file_tensors(weights: "Path") -> dict[str, dict[str, Any]]:
    """Tensor names, dtypes and shapes of a safetensors file, read from its header (no tensor data)."""
    import struct

    with weights.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    return {
        name: {"dtype": _SAFETENSORS_DTYPES.get(meta["dtype"], meta["dtype"]), "shape": list(meta["shape"])}
        for name, meta in header.items()
        if name != "__metadata__"
    }


def verify_parameters(
    named_parameters: Any, adapter_tensors: dict[str, dict[str, Any]] | None, adapter_name: str = "default"
) -> dict[str, Any]:
    """Split the loaded parameters into foundation and adapter parameters by identity, not by count.

    Without an adapter every parameter is a foundation parameter. With one, a parameter is an adapter
    parameter only if its name is a LoRA tensor; each must be exactly one tensor of the adapter file
    (same name, same shape, the file's dtype, or float32 when PEFT upcast a half-precision adapter), and
    every tensor of the file must be loaded. Everything else is a foundation parameter.
    """
    foundation: dict[str, int] = {}
    adapter: dict[str, int] = {}
    loaded: dict[str, tuple[str, list[int], int]] = {}
    for name, parameter in named_parameters:
        dtype = str(parameter.dtype).removeprefix("torch.")
        count = int(parameter.numel())
        if adapter_tensors is not None and _ADAPTER_PARAMETER.search(name):
            key = _ADAPTER_PARAMETER.sub(lambda m: f".{m.group(1)}.", name.replace(f".{adapter_name}.", ".", 1), count=1)
            loaded[key] = (dtype, list(parameter.shape), count)
            adapter[dtype] = adapter.get(dtype, 0) + count
        else:
            foundation[dtype] = foundation.get(dtype, 0) + count
    result: dict[str, Any] = {"foundation_parameter_dtypes": dict(sorted(foundation.items()))}
    if adapter_tensors is None:
        return result
    missing = sorted(set(adapter_tensors) - set(loaded))
    unexpected = sorted(set(loaded) - set(adapter_tensors))
    shape_mismatches, dtype_mismatches = [], []
    for name in sorted(set(loaded) & set(adapter_tensors)):
        dtype, shape, _ = loaded[name]
        expected = adapter_tensors[name]
        if shape != expected["shape"]:
            shape_mismatches.append(name)
        if dtype != expected["dtype"] and not (dtype == "float32" and expected["dtype"] in {"bfloat16", "float16"}):
            dtype_mismatches.append(name)
    file_dtypes: dict[str, int] = {}
    for meta in adapter_tensors.values():
        size = 1
        for dimension in meta["shape"]:
            size *= int(dimension)
        file_dtypes[meta["dtype"]] = file_dtypes.get(meta["dtype"], 0) + size
    expected_parameters = sum(file_dtypes.values())
    loaded_parameters = sum(count for _, _, count in loaded.values())
    result["adapter_parameter_dtypes"] = dict(sorted(adapter.items()))
    result["adapter_verification"] = {
        "ok": not (missing or unexpected or shape_mismatches or dtype_mismatches) and loaded_parameters == expected_parameters,
        "expected_tensors": len(adapter_tensors),
        "loaded_tensors": len(loaded),
        "expected_parameters": expected_parameters,
        "loaded_parameters": loaded_parameters,
        "file_dtypes": dict(sorted(file_dtypes.items())),
        "missing": missing[:10],
        "unexpected": unexpected[:10],
        "shape_mismatches": shape_mismatches[:10],
        "dtype_mismatches": dtype_mismatches[:10],
    }
    return result


def describe_adapter(path: "Path", model_id: str, revision: str | None) -> dict[str, Any]:
    """Identity of a LoRA adapter; refuses an adapter trained for another base model or revision."""
    import hashlib

    config_path = path / "adapter_config.json"
    weights = path / "adapter_model.safetensors"
    run_file = path / "training_run.json"
    if not config_path.is_file() or not weights.is_file():
        raise ValueError(f"{path} is not a PEFT adapter directory (adapter_config.json + adapter_model.safetensors)")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != model_id:
        raise ValueError(f"adapter was trained for {config.get('base_model_name_or_path')!r}, not {model_id!r}")
    if config.get("revision") != revision:
        raise ValueError(f"adapter was trained on revision {config.get('revision')!r}, not {revision!r}")
    # A training checkpoint (`checkpoints/step-NNNNNN/adapter`) carries checksums.json one level up: the
    # adapter files must still be exactly what the trainer wrote.
    checksums = path.parent / "checksums.json"
    parent_checksums_verified = path.name == "adapter" and checksums.is_file()
    if parent_checksums_verified:
        recorded = json.loads(checksums.read_text(encoding="utf-8"))
        names = ["adapter/adapter_model.safetensors", "adapter/adapter_config.json"]
        if run_file.is_file() or "adapter/training_run.json" in recorded:
            names.append("adapter/training_run.json")
        for name in names:
            file = path.parent / name
            actual = hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None
            if actual is None or recorded.get(name) != actual:
                raise ValueError(f"checkpoint file {name} does not match {checksums}")
    run_bytes = run_file.read_bytes() if run_file.is_file() else None
    training = json.loads(run_bytes) if run_bytes is not None else None
    if training is not None:
        if not isinstance(training, dict):
            raise ValueError("adapter training metadata must be an object")
        for key, expected in (("base_model", model_id), ("base_revision", revision)):
            if key in training and training[key] != expected:
                raise ValueError(f"adapter training metadata {key} disagrees with adapter configuration")
        layer = training.get("supervision_layer")
        if layer is not None:
            from sentinel.eval.g1_contract import PROMPT_VERSION as REGION_PROMPT_VERSION, SUPERVISION_LAYER
            from sentinel.eval.prompt import G0_PROMPT_VERSION, PROMPT_VERSION
            from sentinel.train.config import G0_LAYER, SEMANTIC_LAYER, supervision_layer_version

            contracts = {SUPERVISION_LAYER: REGION_PROMPT_VERSION, SEMANTIC_LAYER: PROMPT_VERSION, G0_LAYER: G0_PROMPT_VERSION}
            version = supervision_layer_version(layer)
            if (training.get("prompt_version") != contracts[version]
                    or layer.get("prompt_version", contracts[version]) != contracts[version]):
                raise ValueError("adapter supervision contract disagrees with its prompt version")
            if version == SEMANTIC_LAYER and layer.get("arm") not in {"control", "candidate"}:
                raise ValueError("semantic adapter requires an explicit control or candidate arm")
            if version == SEMANTIC_LAYER:
                from sentinel.eval.v7_contract import validate_training
                validate_training(training)
                if not parent_checksums_verified:
                    from sentinel.train.trainer import verify_checkpoint_files
                    # The final adapter carries its own checksums; intermediate adapters
                    # are covered by the immutable checkpoint above.
                    verify_checkpoint_files(path)
    return {
        "path": str(path),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "base_revision": config.get("revision"),
        "training_run": training,
        **({"training_run_sha256": hashlib.sha256(run_bytes).hexdigest()} if run_bytes is not None else {}),
    }


def _base_model(model: Any) -> Any:
    """The transformers model under a PEFT wrapper (the model itself otherwise)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def configure_inference_cache(model: Any, generation_config: Any, mode: str) -> dict[str, Any]:
    """Enable (or disable) the inference cache on the GENERATION config only.

    The model config is left as loaded: training (gradient checkpointing needs use_cache=false) and teacher-forced
    scoring (one forward pass, no cache needed) keep their behaviour. No cache class is forced: with
    `cache_implementation` unset, transformers builds the model's own cache (for Qwen3.5 a hybrid of key/value
    layers and recurrent Gated-DeltaNet state). Returns the provenance recorded in the run artifact."""
    if mode not in KV_CACHE_MODES:
        raise ValueError(f"kv_cache must be one of {KV_CACHE_MODES}, got {mode!r}")
    base = _base_model(model)
    config = getattr(base, "config", None)
    text_config = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    supports = getattr(type(base), "_supports_default_dynamic_cache", None)
    supported = bool(supports()) if callable(supports) else hasattr(text_config, "use_cache")
    implementation = getattr(generation_config, "cache_implementation", None)
    if mode == "on" and not supported:
        raise UnsupportedCacheConfiguration(
            f"{type(base).__name__} has no default inference cache that transformers can build; "
            "evaluate it with --kv-cache off (slow, exact reference) or --kv-cache auto"
        )
    enabled = mode != "off" and supported
    generation_config.use_cache = enabled
    return {
        "requested": mode,
        "enabled": enabled,
        "model_config_use_cache": getattr(text_config, "use_cache", None),
        "cache_implementation": implementation,  # None: the model's own cache class, never a forced one
        "default_cache_supported": supported,
        "observed": None,  # filled from the first generation (HFBackend._observe_cache)
    }


def kernel_implementations(model: Any) -> dict[str, str] | None:
    """Which implementation the model's Gated-DeltaNet / causal-conv1d hooks resolved to (transformers chooses
    the flash-linear-attention / causal-conv1d package when it imports, else its PyTorch reference). None when
    the architecture has no such hooks."""
    import inspect
    import sys

    module = sys.modules.get(type(_base_model(model)).__module__)
    names = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update")
    found: dict[str, str] = {}
    for name in names:
        function = getattr(module, name, None) if module is not None else None
        if function is None:
            continue
        implementation, seen = None, 0
        while function is not None and implementation is None and seen < 4:
            try:
                nonlocals = inspect.getclosurevars(function).nonlocals
            except (TypeError, ValueError):
                break
            implementation = nonlocals.get("implementation")
            function = getattr(function, "__wrapped__", None)
            seen += 1
        if implementation is not None:
            found[name] = f"{getattr(implementation, '__module__', '?')}.{getattr(implementation, '__qualname__', '?')}"
    return found or None


def package_versions() -> dict[str, str | None]:
    """Versions of the libraries whose kernels or numerics an evaluation depends on (no import needed)."""
    import importlib.metadata as metadata

    versions: dict[str, str | None] = {}
    for package in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "triton", "flash-linear-attention", "causal-conv1d"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


class HFBackend:
    """Hugging Face transformers backend for the Qwen3.5-architecture foundation (Ornith-1.5-9B) and compatible causal LMs."""

    name = "hf"

    def __init__(
        self,
        model_id: str,
        revision: str | None,
        runtime: RuntimeSettings,
        generation: GenerationSettings,
        adapter: "Path | None" = None,
    ):
        self.model_id = model_id
        self.revision = revision
        self.runtime = runtime
        self.generation = generation
        self.adapter = adapter
        # Set before loading so a mismatched adapter is refused without downloading the base model.
        self.adapter_info: dict[str, Any] | None = describe_adapter(adapter, model_id, revision) if adapter else None
        from sentinel.eval.v7_contract import settings
        settings((self.adapter_info or {}).get("training_run"), generation, runtime)
        self._model: Any = None
        self._tokenizer: Any = None
        self._generation_config: Any = None
        self._stop_ids: list[int] = []
        self._thinking_transition: ThinkingTransition | None = None
        self._revision_verification: dict[str, Any] | None = None
        self._parameter_verification: dict[str, Any] = {}
        self._loaded_dtype: str | None = None
        self._parameter_dtypes: dict[str, int] = {}
        self.inference_cache: dict[str, Any] | None = None
        # evaluation hooks (sentinel.eval.execution): abort check and generated-token heartbeat
        self._abort_requested: Any = None
        self._token_callback: Any = None

    def _cuda(self) -> bool:
        return self.runtime.device.startswith("cuda") or self.runtime.device == "auto"

    def load(self) -> None:
        import torch
        import transformers
        from packaging.version import Version
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if Version(transformers.__version__) < Version(MIN_TRANSFORMERS):
            raise RuntimeError(f"transformers>={MIN_TRANSFORMERS} is required, found {transformers.__version__}")
        torch.manual_seed(self.generation.seed)
        dtype = getattr(torch, self.runtime.dtype)
        kwargs: dict[str, Any] = {"revision": self.revision, "dtype": dtype, "device_map": self.runtime.device}
        if self.runtime.quantization != "none":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(**quantization_kwargs(self.runtime.quantization, dtype))
        if self._cuda():
            reset_cuda_peak_memory(torch)  # initializes CUDA and each device's allocator before resetting

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        model, info = AutoModelForCausalLM.from_pretrained(self.model_id, output_loading_info=True, **kwargs)
        # A silently re-initialized layer would make every score meaningless.
        missing = list(info.get("missing_keys") or [])
        if missing:
            raise RuntimeError(f"checkpoint is missing weights ({len(missing)}), e.g. {missing[:5]}")
        # Prove which revision was loaded from the files themselves (config._commit_hash is None for
        # the pinned Ornith checkpoint). Unverified stays None, which keeps the run non-reportable.
        try:
            self._revision_verification = verify_loaded_revision(self.model_id, self.revision) if self.revision else None
        except RevisionUnverified as exc:
            self._revision_verification = {"error": str(exc)}
        if self.adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(self.adapter), is_trainable=False)
        model.eval()
        self._model = model
        # Record what was actually loaded; the runner blocks reporting when it differs from the request.
        self._loaded_dtype = str(model.dtype).removeprefix("torch.")
        for parameter in model.parameters():
            name = str(parameter.dtype).removeprefix("torch.")
            self._parameter_dtypes[name] = self._parameter_dtypes.get(name, 0) + parameter.numel()
        # Foundation and adapter parameters are verified separately, by parameter identity.
        adapter_tensors = adapter_file_tensors(self.adapter / "adapter_model.safetensors") if self.adapter is not None else None
        self._parameter_verification = verify_parameters(model.named_parameters(), adapter_tensors)

        self._configure_generation(model)
        from sentinel.eval.v7_contract import semantic
        training = (self.adapter_info or {}).get("training_run")
        if semantic(training):
            from sentinel.eval.decision_scores import decision_token_ids
            if training["decision_token_ids"] != decision_token_ids(self._tokenizer):
                raise ValueError("loaded semantic tokenizer differs from the trained decision-token identities")

    def _configure_generation(self, model: Any) -> None:
        """The generation config of every case: decoding settings, stop tokens, pad token and inference cache. A copy
        of the model's own config; the model config itself is not changed (training and scoring are unaffected)."""
        config = copy.deepcopy(model.generation_config)
        config.max_new_tokens = self.generation.max_new_tokens
        config.do_sample = self.generation.do_sample
        config.temperature = self.generation.temperature
        config.top_p = self.generation.top_p
        config.top_k = self.generation.top_k
        self._stop_ids = self._resolve_stop_ids(model)
        config.eos_token_id = list(self._stop_ids)
        if config.pad_token_id is None:
            config.pad_token_id = self._tokenizer.pad_token_id if self._tokenizer.pad_token_id is not None else self._stop_ids[0]
        self.inference_cache = configure_inference_cache(model, config, self.runtime.kv_cache)
        self._generation_config = config
        if self.generation.controlled_reasoning is not None:
            self._thinking_transition = ThinkingTransition.from_tokenizer(self._tokenizer, self._stop_ids)

    def _resolve_stop_ids(self, model: Any) -> list[int]:
        return stop_token_ids(self._tokenizer, model.generation_config.eos_token_id)

    def reseed(self, seed: int) -> None:
        """Seed torch (CPU and every GPU) before a sampled case (seed protocol, sentinel.eval.backends.case_seed)."""
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def set_abort_check(self, check: Any) -> None:
        """`check()` -> True ends the current generation at the next token (the partial reply is discarded)."""
        self._abort_requested = check

    def set_token_callback(self, callback: Any) -> None:
        """`callback(generated_tokens)` after every decoding step: a heartbeat; no text is ever passed on."""
        self._token_callback = callback

    def _generation_hooks(self, token_offset: int = 0) -> dict[str, Any]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from transformers.generation.streamers import BaseStreamer

        hooks: dict[str, Any] = {}
        check = self._abort_requested
        if check is not None:

            class _Abort(StoppingCriteria):
                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                    return torch.full((input_ids.shape[0],), bool(check()), dtype=torch.bool, device=input_ids.device)

            hooks["stopping_criteria"] = StoppingCriteriaList([_Abort()])
        callback = self._token_callback
        if callback is not None:

            class _Count(BaseStreamer):
                def __init__(self) -> None:
                    self.prompt_seen, self.tokens = False, 0

                def put(self, value: Any) -> None:
                    if not self.prompt_seen:  # generate() first passes the prompt
                        self.prompt_seen = True
                        return
                    self.tokens += int(value.numel())
                    callback(token_offset + self.tokens)

                def end(self) -> None:
                    return None

            hooks["streamer"] = _Count()
        return hooks

    def _observe_cache(self, run: Any) -> Any:
        """Run one generation with a forward pre-hook that records what the decoding steps were fed: with a working
        cache every step after the prefill gets one new token and the model's cache object. Verifies that the
        effective behaviour is the configured one (raises otherwise) and records it."""
        base = _base_model(self._model)
        calls: list[tuple[int | None, Any]] = []

        def hook(module: Any, args: Any, kwargs: Any) -> None:
            tokens = kwargs.get("input_ids", args[0] if args else None)
            if tokens is None:
                tokens = kwargs.get("inputs_embeds")
            calls.append((int(tokens.shape[1]) if tokens is not None else None, kwargs.get("cache", kwargs.get("past_key_values"))))

        handle = base.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            output = run()
        finally:
            handle.remove()
        if len(calls) < 2 or self.inference_cache is None:
            return output  # one forward pass shows nothing about decoding: observe the next generation
        lengths = [length for length, _ in calls]
        cache = next((c for _, c in calls[1:] if c is not None), None)
        incremental = all(length == 1 and state is not None for length, state in calls[1:])
        self.inference_cache["observed"] = {
            "forward_calls": len(calls),
            "prefill_tokens": lengths[0],
            "decode_step_input_lengths": sorted({length for length in lengths[1:] if length is not None})[:5],
            "incremental_decoding": incremental,
            "cache_class": type(cache).__name__ if cache is not None else None,
            "cache_layer_classes": sorted({type(layer).__name__ for layer in getattr(cache, "layers", None) or []}) or None,
        }
        calls.clear()
        if self.inference_cache["enabled"] and not incremental:
            raise UnsupportedCacheConfiguration(
                "the inference cache is enabled but decoding re-encoded the whole sequence at every step: transformers "
                "did not use the cache. Check the transformers version, or run with --kv-cache off (slow reference)"
            )
        if not self.inference_cache["enabled"] and incremental:
            raise UnsupportedCacheConfiguration("--kv-cache off was requested, but decoding used a cache")
        return output

    def _generation_interrupted(self) -> bool:
        return bool(self._abort_requested is not None and self._abort_requested())

    def _generate_sequence(self, inputs: Any, config: Any, token_offset: int = 0, *,
                           stop_after: Any = None, first_token_processor: Any = None) -> Any:
        import torch

        hooks = self._generation_hooks(token_offset)
        if stop_after is not None:
            from transformers import StoppingCriteriaList

            hooks.setdefault("stopping_criteria", StoppingCriteriaList()).append(stop_after)
        if first_token_processor is not None:
            from transformers import LogitsProcessorList

            hooks["logits_processor"] = LogitsProcessorList([first_token_processor])

        def run() -> Any:
            with torch.inference_mode():
                return self._model.generate(**inputs, generation_config=config, **hooks)

        observed = (self.inference_cache or {}).get("observed") is not None
        return run() if observed else self._observe_cache(run)

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult:
        import torch

        template_kwargs = {"add_generation_prompt": True, "enable_thinking": self.generation.enable_thinking}
        rendered = self._tokenizer.apply_chat_template(messages, tokenize=False, **template_kwargs)
        inputs = self._tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(self._model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        from sentinel.eval.v7_contract import check_context
        check_context(self, prompt_tokens)
        if self.generation.controlled_reasoning is not None:
            if not rendered.endswith(f"{OPEN}\n"):
                raise ValueError("the assistant turn did not open the native Ornith thinking block")
            return generate_controlled(self, inputs, self.generation.controlled_reasoning)
        forced: list[int] = []
        if self.generation.finding_logit_bias != 0.0:
            forced = self._biased_decision_prefix(inputs["input_ids"])
            if forced:
                prefix = torch.tensor([forced], device=self._model.device, dtype=inputs["input_ids"].dtype)
                inputs = {"input_ids": torch.cat([inputs["input_ids"], prefix], dim=1)}
                inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        if forced and len(forced) >= self.generation.max_new_tokens:  # the forced prefix uses the whole budget
            output = inputs["input_ids"][:, : prompt_tokens + self.generation.max_new_tokens]
        else:
            output = self._generate_sequence(inputs, self._budget_after(forced))
        new_tokens = output[0, prompt_tokens:]
        if self._cuda() and torch.cuda.is_available():
            torch.cuda.synchronize()
        interrupted = self._generation_interrupted()
        token_list = [int(t) for t in new_tokens.tolist()]
        # <think>/</think> are ordinary tokens and stay in the text for the parser to strip;
        # special tokens are dropped, and nothing after the end of the turn is decoded.
        answer = truncate_at_stop(token_list, self._stop_ids)
        text = self._tokenizer.decode(answer, skip_special_tokens=True)
        if rendered.rstrip().endswith("<think>"):
            # The template opened a reasoning block; restore the tag so the parser can strip it.
            text = "<think>" + text
        return GenerationResult(
            text=text,
            generated_tokens=int(new_tokens.shape[0]),
            prompt_tokens=prompt_tokens,
            stopped=len(answer) < len(token_list),
            interrupted=interrupted,
        )

    def _budget_after(self, forced: list[int]) -> Any:
        """The generation config for the continuation after `forced` reply tokens. They are reply tokens, so they
        count toward max_new_tokens: a calibrated run gets exactly the budget of a greedy run."""
        if not forced:
            return self._generation_config
        config = copy.deepcopy(self._generation_config)
        config.max_new_tokens = self.generation.max_new_tokens - len(forced)
        return config

    def _biased_decision_prefix(self, prompt_ids: Any) -> list[int]:
        """`{"decision": "` plus the decision token chosen with the finding bias, when greedy decoding would
        start the reply with that prefix and a decision token; otherwise [] (the reply is generated unchanged)."""
        import torch

        from sentinel.eval.decision_scores import decision_token_ids
        from sentinel.train.data import DECISION_PREFIX

        prefix = list(self._tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])
        ids = decision_token_ids(self._tokenizer)
        tail = torch.tensor([prefix], device=self._model.device, dtype=prompt_ids.dtype)
        with torch.inference_mode():
            logits = self._model(input_ids=torch.cat([prompt_ids, tail], dim=1), use_cache=False).logits[0].float()
        start = int(prompt_ids.shape[1]) - 1
        if logits[start : start + len(prefix)].argmax(dim=-1).tolist() != prefix or int(logits[-1].argmax()) not in ids.values():
            return []
        logprobs = torch.log_softmax(logits[-1], dim=-1)
        scores = {d: float(logprobs[i]) + (self.generation.finding_logit_bias if d == "finding" else 0.0) for d, i in ids.items()}
        return prefix + [ids[max(scores, key=lambda d: scores[d])]]

    def describe(self) -> dict[str, Any]:
        import torch
        import transformers

        info: dict[str, Any] = {
            "backend": self.name,
            "resolved_revision": self.verified_revision(),
            "revision_verification": self._revision_verification,
            "loaded_dtype": self._loaded_dtype,
            "parameter_dtypes": dict(sorted(self._parameter_dtypes.items())),
            **self._parameter_verification,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            # Optional Gated-DeltaNet kernels change throughput, so both candidates must match.
            "fla_kernels": importlib.util.find_spec("fla") is not None,
            "causal_conv1d_kernels": importlib.util.find_spec("causal_conv1d") is not None,
            "package_versions": package_versions(),
            "kernel_implementations": kernel_implementations(self._model) if self._model is not None else None,
            "inference_cache": self.inference_cache,
        }
        if self._generation_config is not None:
            info["effective_generation_config"] = {
                key: getattr(self._generation_config, key, None)
                for key in ("max_new_tokens", "do_sample", "temperature", "top_p", "top_k", "repetition_penalty", "eos_token_id")
            }
        if self.runtime.quantization != "none":
            import bitsandbytes

            info["bitsandbytes_version"] = bitsandbytes.__version__
        return info

    def verified_revision(self) -> str | None:
        """The revision proven by file digests; never the requested revision taken on trust."""
        verification = self._revision_verification or {}
        return None if "error" in verification else verification.get("revision")

    def peak_vram_gib(self) -> float | None:
        import torch

        if not (self._cuda() and torch.cuda.is_available()):
            return None
        # Summed over visible GPUs, in case device_map spreads the model.
        return sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30
