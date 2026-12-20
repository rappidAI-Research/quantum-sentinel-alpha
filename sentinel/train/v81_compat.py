"""Garden v8.1 foundation compatibility matrix on CPU (Ornith-1.5-9B and Qwen3.5-9B).

    python -m sentinel.train.v81_compat --files ornith=DIR --files qwen=DIR --headers ornith=JSON --headers qwen=JSON

Inputs are files fetched from the pinned revisions without weights: tokenizer/config/chat-template files and the
safetensors headers (tensor names, dtypes, shapes). For each foundation it verifies every file against the pinned
SHA-256 in configs/model/*.yaml, then reports: architecture, layer layout, dtype, tokenizer and chat-template
identity, native stop ids, the decision token ids the scorer uses, and how many modules the committed LoRA target
regex selects (text-only module names, checkpoint prefix model.language_model. -> model.). Nothing here proves GPU
behavior: kernels, quantization and numerics are the separately approved GPU smoke test (docs/GARDEN_V81_ENGINEERING.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from sentinel.eval.io import PROJECT_ROOT

VERSION = "garden-v81-compat-1"
OUT = PROJECT_ROOT / "data" / "garden" / "v81" / "compatibility.json"
FOUNDATIONS = {"ornith": "configs/model/foundation.yaml", "qwen": "configs/model/foundation_qwen35_9b.yaml"}
LORA_CONFIG = "configs/train/qlora_qwen35_9b_garden_v8_control.yaml"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def foundation_row(name: str, files: Path, headers: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    pinned = yaml.safe_load((PROJECT_ROOT / FOUNDATIONS[name]).read_text())
    expected = pinned.get("files_sha256") or {}
    checked = {f: (_sha(files / f) == expected[f]) for f in sorted(expected) if (files / f).is_file()}
    cfg = json.loads((files / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    tok = AutoTokenizer.from_pretrained(str(files), local_files_only=True)
    lora = yaml.safe_load((PROJECT_ROOT / LORA_CONFIG).read_text())["lora"]
    pattern = re.compile(lora["target_modules"])
    tensors = json.loads(headers.read_text())
    modules = sorted({k.removesuffix(".weight").replace("model.language_model.", "model.", 1)
                      for k in tensors if k.endswith(".weight") and k.startswith("model.language_model.layers.")})
    targets = [m for m in modules if pattern.match(m)]
    from sentinel.eval.decision_scores import decision_token_ids
    stop = tok("<|im_end|>", add_special_tokens=False)["input_ids"]
    template = files / "chat_template.jinja"
    dtypes = sorted({v[0] for v in tensors.values() if isinstance(v, list) and v})
    return {
        "model_id": pinned["model_id"], "revision": pinned["revision"],
        "files_verified": checked, "all_present_files_match_pins": all(checked.values()) and bool(checked),
        "architecture": cfg.get("architectures"), "model_type": cfg.get("model_type"),
        "layers": text.get("num_hidden_layers"), "hidden_size": text.get("hidden_size"),
        "layer_types_sha256": hashlib.sha256(json.dumps(text.get("layer_types")).encode()).hexdigest(),
        "full_attention_layers": sum(t == "full_attention" for t in text.get("layer_types") or []),
        "dtype": text.get("dtype") or text.get("torch_dtype"), "weight_dtypes": dtypes,
        "tensor_shapes_sha256": hashlib.sha256(json.dumps(sorted((k, v[1]) for k, v in tensors.items())).encode()).hexdigest(),
        "weight_dtype_counts": {d: sum(1 for v in tensors.values() if v[0] == d) for d in dtypes},
        "non_bf16_tensors": sorted(k for k, v in tensors.items() if v[0] != "BF16")[:60],
        "rendered_sha256": rendered_prompts(tok),
        "tokenizer_sha256": _sha(files / "tokenizer.json"), "chat_template_sha256": _sha(template) if template.is_file() else None,
        "end_of_turn_ids": stop, "decision_token_ids": decision_token_ids(tok),
        "lora_target_modules": len(targets), "lora_expected": lora["expected_target_count"],
        "lora_matches_expected": len(targets) == lora["expected_target_count"]}


def rendered_prompts(tok) -> dict[str, str]:
    """SHA-256 of what the model actually sees: a detection prompt in every thinking mode and a training
    conversation (system, user, assistant reply). A template whose text differs can still render identically."""
    from sentinel.eval.prompt import PROMPT_VERSION, build_messages

    case = {"language": "Python", "file": "a.py", "context": "// callee: g — a.py:1-2\n1 | def g(x):\n2 |     return x",
            "code": "def f(x):\n    return eval(g(x))"}
    msgs = build_messages(case, PROMPT_VERSION)
    reply = {"role": "assistant", "content": '{"decision": "finding", "cwe": "CWE-95", "start_line": 2, "end_line": 2, '
                                              '"evidence": "x reaches eval"}'}
    out = {}
    for name, kw in (("default", {}), ("thinking_off", {"enable_thinking": False}), ("thinking_on", {"enable_thinking": True})):
        out[f"prompt:{name}"] = hashlib.sha256(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                                         **kw).encode()).hexdigest()
    out["training_conversation"] = hashlib.sha256(tok.apply_chat_template(msgs + [reply], tokenize=False).encode()).hexdigest()
    return out


def matrix(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    keys = ("architecture", "layers", "hidden_size", "layer_types_sha256", "tensor_shapes_sha256", "tokenizer_sha256",
            "chat_template_sha256", "rendered_sha256", "end_of_turn_ids", "decision_token_ids", "lora_target_modules",
            "dtype", "weight_dtypes")
    a, b = rows.get("ornith"), rows.get("qwen")
    same = {k: (a[k] == b[k]) for k in keys} if a and b else {}
    return {"version": VERSION, "foundations": rows, "identical_between_foundations": same,
            "cpu_verdict": ("compatible on every CPU-checkable property"
                            if same and all(v for k, v in same.items() if k not in ("chat_template_sha256", "weight_dtypes")) and all(
                                r["all_present_files_match_pins"] and r["lora_matches_expected"] for r in rows.values())
                            else "see the per-property comparison"),
            "dtype_note": "Qwen3.5-9B stores the 24 linear-attention layers' A_log and gated-norm weights (48 tensors) in F32, "
                          "Ornith-1.5-9B in BF16; shapes are identical and none is a LoRA target. Whether the loader keeps "
                          "them in FP32 is checked by the GPU smoke test (loaded dtype per tensor)",
            "chat_template_note": "the template files differ only in how earlier assistant turns with reasoning content "
                                  "are rendered; every rendered prompt and training conversation of this project is "
                                  "compared byte for byte in rendered_sha256",
            "not_checkable_on_cpu": ["NF4 quantization and bitsandbytes kernels", "fla gated-delta and causal-conv1d kernels",
                                     "bf16 numerics", "loading the weights", "checkpoint save/restore on GPU",
                                     "generation and teacher-forced scores on GPU"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.train.v81_compat")
    parser.add_argument("--files", action="append", required=True, help="name=directory (ornith|qwen)")
    parser.add_argument("--headers", action="append", required=True, help="name=safetensors-headers.json")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    files = dict(x.split("=", 1) for x in args.files)
    headers = dict(x.split("=", 1) for x in args.headers)
    result = matrix({n: foundation_row(n, Path(files[n]), Path(headers[n])) for n in sorted(files)})
    text = json.dumps(result, indent=1, sort_keys=True) + "\n"
    if args.write:
        OUT.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
