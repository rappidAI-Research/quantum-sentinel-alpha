"""A tiny random Qwen3.5 text model and a character tokenizer: the real transformers Qwen3.5 code path
(hybrid key/value + Gated-DeltaNet recurrent cache, PyTorch reference kernels) on CPU, in milliseconds.

It exercises the implementation, not the pinned 9B weights: numbers from it say nothing about GPU kernels,
bfloat16 or the foundation's behaviour (docs/EVAL_INFRASTRUCTURE.md § 7)."""

from __future__ import annotations

from typing import Any

END_OF_TURN_ID = 3


class _Encoded(dict):
    def to(self, device: Any) -> "_Encoded":
        return _Encoded({k: v.to(device) for k, v in self.items()})


class CharTokenizer:
    """Maps characters to ids 4..123; `<|im_end|>` is id 3. Enough for the backend's chat/encode/decode calls."""

    pad_token_id = 0
    unk_token_id = 1

    def convert_tokens_to_ids(self, token: str) -> int:
        return END_OF_TURN_ID if token == "<|im_end|>" else self.unk_token_id

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True, enable_thinking: bool = False) -> str:
        text = "\n".join(f"{m['role']}:{m['content'][-60:]}" for m in messages) + "\nassistant:"
        return text + ("<think>" if enable_thinking else "")

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False) -> Any:
        import torch

        ids = [4 + ord(c) % 120 for c in text][-96:]
        if return_tensors != "pt":
            return {"input_ids": ids}
        tensor = torch.tensor([ids])
        return _Encoded({"input_ids": tensor, "attention_mask": torch.ones_like(tensor)})

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


def tiny_model(seed: int = 0) -> Any:
    import torch
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    config = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, full_attention_interval=2, max_position_embeddings=512,
        use_cache=False,  # as the pinned foundation ships it
    )
    torch.manual_seed(seed)
    return Qwen3_5ForCausalLM(config).eval()


def tiny_backend(generation: Any = None, kv_cache: str = "auto", model: Any = None) -> Any:
    """An HFBackend around the tiny model, configured exactly as HFBackend.load configures a real one."""
    from sentinel.eval.backends import GenerationSettings, HFBackend, RuntimeSettings

    backend = HFBackend("tiny/qwen3_5", None, RuntimeSettings(device="cpu", dtype="float32", kv_cache=kv_cache), generation or GenerationSettings(max_new_tokens=24))
    backend._model = model if model is not None else tiny_model()
    backend._tokenizer = CharTokenizer()
    backend._configure_generation(backend._model)
    return backend


def cpu_reference_kernels():
    """Scope the reference dispatch to the test, even when GPU extensions are already imported."""
    from sentinel.eval.cache_validation import reference_kernels

    return reference_kernels()
