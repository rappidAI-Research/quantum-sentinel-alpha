"""Model configuration: the pinned foundation, its revision proof and LoRA/QLoRA.

The loading and LoRA code is shared with the historical trainer (`sentinel.train.trainer.load_pinned_causal_lm`
and `attach_lora`), so both paths load the same revision the same way. A loader is any callable
`SFTConfig -> (model, tokenizer, foundation_proof)`; tests pass a small CPU model instead of the foundation.
"""

from __future__ import annotations

from typing import Any, Callable

from sentinel.sft.config import SFTConfig

ModelLoader = Callable[[SFTConfig], tuple[Any, Any, dict[str, Any]]]


def load_foundation(config: SFTConfig) -> tuple[Any, Any, dict[str, Any]]:
    """The pinned foundation, and the proof that its files are the pinned revision (refuses otherwise)."""
    from sentinel.hf_revision import RevisionUnverified, verify_loaded_revision
    from sentinel.train.trainer import FoundationMismatch, load_pinned_causal_lm

    m = config.model
    if m.foundation_file is None:
        raise FoundationMismatch("the real loader needs a pinned foundation file")
    model, tokenizer = load_pinned_causal_lm(m.model_id, m.revision, m.quantization)
    try:
        proof = verify_loaded_revision(m.model_id, m.revision)
    except RevisionUnverified as exc:
        raise FoundationMismatch(f"loaded files are not the pinned revision {m.revision}: {exc}") from exc
    if proof.get("revision") != m.revision:
        raise FoundationMismatch(f"loaded revision {proof.get('revision')}, pinned {m.revision}")
    model.config.use_cache = False  # no KV cache while training (as E2)
    return model, tokenizer, proof


def with_lora(model: Any, config: SFTConfig) -> tuple[Any, list[str]]:
    from sentinel.train.trainer import attach_lora

    m = config.model
    return attach_lora(model, m.lora, m.quantization.mode, m.revision, config.training.gradient_checkpointing)
