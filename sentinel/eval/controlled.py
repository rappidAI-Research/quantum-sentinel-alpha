"""Two-phase reasoning for the pinned Ornith chat template.

Keep only the visible response and token accounting. The bounded intervention never fills in a prediction.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentinel.eval.backends import GenerationResult, HFBackend

PROTOCOL = "ornith-bounded-v1"
OPEN = "<think>"
CLOSE = "</think>"


@dataclass(frozen=True)
class ReasoningBudget:
    reasoning_tokens: int = 1536
    final_tokens: int = 384
    protocol: str = PROTOCOL

    def __post_init__(self) -> None:
        if self.reasoning_tokens < 1 or self.final_tokens < 1 or self.protocol != PROTOCOL:
            raise ValueError("the Ornith reasoning and final-answer budgets must be positive")


@dataclass(frozen=True)
class ThinkingTransition:
    opener: int
    closer: int
    forced_suffix: tuple[int, ...]

    @classmethod
    def from_tokenizer(cls, tokenizer: Any, stop_ids: list[int]) -> ThinkingTransition:
        messages = [{"role": "user", "content": "Template check."}]
        kwargs = {"add_generation_prompt": True, "tokenize": False}
        thinking = tokenizer.apply_chat_template(messages, enable_thinking=True, **kwargs)
        direct = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        if not thinking.endswith(f"{OPEN}\n") or direct != thinking + f"\n{CLOSE}\n\n":
            raise ValueError("loaded tokenizer does not render the pinned Ornith thinking template")

        def encode(text: str) -> list[int]:
            return list(tokenizer(text, add_special_tokens=False)["input_ids"])

        opener, closer = encode(OPEN), encode(CLOSE)
        if len(opener) != 1 or len(closer) != 1 or opener == closer or any(
            token in stop_ids or token == getattr(tokenizer, "unk_token_id", None) for token in opener + closer
        ):
            raise ValueError("thinking markers must be distinct native tokens and cannot be turn-stop tokens")
        suffix = encode(direct[len(thinking) + 1:])
        if not suffix or suffix[0] != closer[0] or any(token in stop_ids or token == opener[0] for token in suffix):
            raise ValueError("the tokenizer cannot encode the native Ornith answer transition")
        if tokenizer.decode(suffix, skip_special_tokens=False) != f"{CLOSE}\n\n":
            raise ValueError("the Ornith answer transition does not round-trip through the tokenizer")
        return cls(opener[0], closer[0], tuple(suffix))


def generate_controlled(backend: HFBackend, inputs: Any, budget: ReasoningBudget) -> GenerationResult:
    """Stop reasoning at the native closer or cap, then decode a separately budgeted answer."""
    import torch

    from sentinel.eval.backends import GenerationResult

    transition = backend._thinking_transition
    assert transition is not None
    ids = inputs["input_ids"]
    prompt_tokens = int(ids.shape[1])
    reason_config = copy.deepcopy(backend._generation_config)
    reason_config.max_new_tokens = budget.reasoning_tokens
    reason_config.eos_token_id = [transition.closer, *backend._stop_ids]
    reason_output = backend._generate_sequence(inputs, reason_config)
    reasoning = reason_output[0, prompt_tokens:].tolist()
    interrupted = backend._generation_interrupted()
    natural = bool(reasoning and reasoning[-1] == transition.closer)
    exhausted = bool(len(reasoning) == budget.reasoning_tokens and not natural
                     and reasoning[-1] not in backend._stop_ids and not interrupted)
    inserted: tuple[int, ...] = ()
    final: list[int] = []
    text = ""
    turn_stop = False
    final_exhausted = False
    failure = None
    termination = "interrupted" if interrupted else "unclosed"
    if not interrupted:
        if transition.opener in reasoning or transition.closer in reasoning[:-1]:
            failure = "nested or misplaced thinking marker"
        elif not natural and not exhausted:
            failure = "unclosed thinking block (reasoning stopped before the native closer)"
        else:
            termination = "natural" if natural else "forced"
            if exhausted:
                inserted = transition.forced_suffix
                reason_output = torch.cat((reason_output, ids.new_tensor([inserted])), dim=1)
            final_config = copy.deepcopy(backend._generation_config)
            final_config.max_new_tokens = budget.final_tokens
            final_inputs = {"input_ids": reason_output, "attention_mask": torch.ones_like(reason_output)}
            final_output = backend._generate_sequence(final_inputs, final_config, token_offset=len(reasoning))
            final = final_output[0, reason_output.shape[1]:].tolist()
            interrupted = backend._generation_interrupted()
            stop = final[-1] if final and final[-1] in backend._stop_ids else None
            turn_stop = stop == backend._stop_ids[0]
            final_exhausted = len(final) == budget.final_tokens and stop is None and not interrupted
            answer = final[:-1] if stop is not None else final
            if transition.opener in answer or transition.closer in answer:
                failure = "unexpected thinking marker in final answer"
            else:
                text = backend._tokenizer.decode(answer, skip_special_tokens=False).strip()
                if not text:
                    failure = "missing final answer"
                elif not turn_stop:
                    failure = "final-answer token budget exhausted" if final_exhausted else "incorrect final stop token"

    return GenerationResult(
        text=text,
        generated_tokens=len(reasoning) + len(final),
        prompt_tokens=prompt_tokens,
        stopped=turn_stop,
        interrupted=interrupted,
        reasoning={
            "termination": termination,
            "reasoning_tokens": len(reasoning),
            "final_tokens": len(final),
            "inserted_tokens": len(inserted),
            "reasoning_budget_exhausted": exhausted,
            "final_budget_exhausted": final_exhausted,
            "end_of_turn": turn_stop,
            "failure": failure,
        },
    )
