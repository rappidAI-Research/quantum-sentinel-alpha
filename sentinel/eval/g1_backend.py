"""Generate the actual G1 region and score the model at its decision boundary."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from sentinel.eval import g1_contract as contract
from sentinel.eval.backends import GenerationResult, HFBackend, stop_token_ids, truncate_at_stop


def text_stop_ids(tokenizer: Any, model_config: Any) -> list[int]:
    """The reduced CPU and live audits use the native turn end and the text model's EOS."""
    return stop_token_ids(tokenizer, model_config.get_text_config().eos_token_id)


class MatchedHFBackend(HFBackend):
    expected_stop_ids: list[int] | None = None
    stop_token_compatibility: dict[str, Any] | None = None

    def _resolve_stop_ids(self, model: Any) -> list[int]:
        inherited_stops = super()._resolve_stop_ids(model)
        if self.expected_stop_ids is None:
            return inherited_stops
        # from_pretrained can rebuild generation_config from the outer multimodal config.json,
        # although AutoModelForCausalLM instantiated the nested text config. Resolve from the
        # loaded text config again and accept only inherited EOS values from the frozen pair.
        generation_config = model.generation_config
        inherited = generation_config.eos_token_id
        inherited_ids = inherited if isinstance(inherited, list) else [inherited]
        stops = text_stop_ids(self._tokenizer, model.config)
        proof = {
            "inherited_eos_token_id": inherited, "inherited_stop_ids": inherited_stops,
            "text_eos_token_id": model.config.get_text_config().eos_token_id,
            "tokenizer_eos_token_id": self._tokenizer.eos_token_id,
            "forced_eos_token_id": generation_config.forced_eos_token_id,
            "frozen_stop_ids": self.expected_stop_ids, "text_stop_ids": stops,
        }
        if (stops != self.expected_stop_ids or proof["tokenizer_eos_token_id"] != stops[0]
                or not inherited_ids or any(type(token) is not int or token not in stops for token in inherited_ids)
                or proof["forced_eos_token_id"] is not None):
            raise ValueError(f"loaded stop tokens differ from the frozen CPU audit: {json.dumps(proof, sort_keys=True)}")
        self.stop_token_compatibility = proof
        return stops

    def verify_decision_ids(self, arm: str, actual: dict[str, int], expected: dict[str, int]) -> None:
        if actual != expected:
            raise ValueError(f"loaded {arm} decision token IDs differ from the frozen CPU audit: "
                             f"expected {expected}, got {actual}")
        if self.stop_token_compatibility is not None:
            print(f"{arm} frozen token check passed: " + json.dumps({
                **self.stop_token_compatibility, "effective_stop_ids": self._stop_ids, "decision_token_ids": actual,
            }, sort_keys=True), flush=True)

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        if self.stop_token_compatibility is not None:
            info["stop_token_compatibility"] = self.stop_token_compatibility
        return info


class RegionBoundary:
    """Stop only at an observed token boundary before the decision value."""

    def __init__(self, tokenizer: Any, prompt_tokens: int, stop_ids: list[int]) -> None:
        self.tokenizer = tokenizer
        self.prompt_tokens = prompt_tokens
        self.stop_ids = stop_ids
        self.tokens: list[int] = []
        self.ids: dict[str, int] | None = None
        self.ranges: contract.Region | None = None
        self.error: str | None = None

    def observe(self, token: int) -> bool:
        self.tokens.append(token)
        if token in self.stop_ids:
            self.error = "turn stopped before the region-first decision boundary"
            return True
        text = self.tokenizer.decode(self.tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        boundary = contract.decision_boundary(text)
        if boundary is None:
            return False
        stem, self.ranges = boundary
        if stem != text:
            self.error = "region/decision boundary occurred inside a generated token"
            return True
        try:
            self.ids = contract.decision_tokens(self.tokenizer, stem, self.tokens)
        except ValueError as exc:
            self.error = str(exc)
        return True

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        import torch

        if input_ids.shape[0] != 1 or input_ids.shape[1] != self.prompt_tokens + len(self.tokens) + 1:
            raise RuntimeError("G1 expects single-case autoregressive token steps")
        stopped = self.observe(int(input_ids[0, -1]))
        return torch.full((1,), stopped, dtype=torch.bool, device=input_ids.device)


class NonfiniteDecision(ValueError):
    pass


class DecisionStep:
    """Capture the first answer step's actual logits and optionally apply the frozen bias."""

    def __init__(self, prefix_length: int, decision_ids: dict[str, int], bias: float) -> None:
        self.prefix_length, self.decision_ids, self.bias = prefix_length, decision_ids, bias
        self.logprob: dict[str, float] | None = None
        self.greedy_in_decisions = False

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        if input_ids.shape[1] != self.prefix_length:
            return scores
        logits = scores[0].float()
        logp = torch.log_softmax(logits, dim=-1)
        self.logprob = {decision: float(logp[token]) for decision, token in self.decision_ids.items()}
        if not all(math.isfinite(value) for value in self.logprob.values()):
            self.logprob = None
            raise NonfiniteDecision("non-finite decision logits")
        self.greedy_in_decisions = int(logits.argmax()) in self.decision_ids.values()
        if self.bias and self.greedy_in_decisions:
            from sentinel.eval.decision_scores import with_bias

            choice = with_bias({"logprob": self.logprob}, self.bias)
            token = self.decision_ids[choice]
            result = scores.new_full(scores.shape, -math.inf)
            result[0, token] = scores[0, token]
            return result
        return scores


class G1Backend(MatchedHFBackend):
    region_first = True
    expected_decision_ids: dict[str, int] | None = None

    def load(self) -> None:
        from sentinel.eval.research import host_ready, live_readiness

        host_ready()
        super().load()
        if not self._parameter_verification.get("adapter_verification", {}).get("ok"):
            raise ValueError("loaded LoRA parameters differ from the frozen G1 adapter")
        budget = self.generation.region_first_budget
        if budget and self._model.config.get_text_config().max_position_embeddings != budget.context_tokens:
            raise ValueError("loaded text context differs from the frozen G1 budget")
        if self.expected_decision_ids is not None:
            # Tokenizer-only probe. The evaluator still scores only the model's generated region.
            stem = '{"region":[{"start_line":1,"end_line":1}],"decision":"'
            prefix = self._tokenizer(stem, add_special_tokens=False)["input_ids"]
            self.verify_decision_ids("G1", contract.decision_tokens(self._tokenizer, stem, prefix), self.expected_decision_ids)
        live_readiness(self, None)

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult:
        import torch

        if self.generation.enable_thinking or self.generation.do_sample or self.generation.controlled_reasoning is not None:
            raise ValueError("G1 requires greedy non-thinking generation")
        rendered = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        if rendered.rstrip().endswith("<think>"):
            raise ValueError("the tokenizer did not close the disabled thinking block")
        inputs = self._tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(self._model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        budget = self.generation.region_first_budget
        region_limit = budget.region_tokens if budget else contract.REGION_TOKEN_LIMIT
        answer_limit = budget.answer_tokens if budget else contract.ANSWER_TOKEN_LIMIT
        if budget and prompt_tokens + budget.total > budget.context_tokens:
            raise ValueError("G1 prompt and reserved output exceed the verified text context")

        region_config = copy.deepcopy(self._generation_config)
        region_config.max_new_tokens = region_limit
        boundary = RegionBoundary(self._tokenizer, prompt_tokens, self._stop_ids)
        prefix = self._generate_sequence(inputs, region_config, stop_after=boundary)
        region_tokens = int(prefix.shape[1]) - prompt_tokens
        missing = boundary.error
        if boundary.ids is None and not missing:
            missing = "region token limit reached without a valid decision boundary"
        elif not missing and self.expected_decision_ids is not None and boundary.ids != self.expected_decision_ids:
            missing = ("generated decision token IDs differ from the frozen CPU audit: "
                       f"expected {self.expected_decision_ids}, got {boundary.ids}")
        trace = {
            "ranges": contract.region_objects(boundary.ranges) if boundary.ranges else None,
            "region_tokens": region_tokens, "answer_tokens": 0, "ended_on_turn": False,
            "logprob": None, "greedy_in_decisions": False, "missing_score_reason": missing,
            "failure": missing,
        }
        if self._generation_interrupted():
            return GenerationResult("", region_tokens, prompt_tokens, interrupted=True)
        if missing:
            return GenerationResult("", region_tokens, prompt_tokens, stopped=False, region_generation=trace)
        assert boundary.ids is not None
        answer_config = copy.deepcopy(self._generation_config)
        answer_config.max_new_tokens = answer_limit
        decision = DecisionStep(int(prefix.shape[1]), boundary.ids, self.generation.finding_logit_bias)
        try:
            full = self._generate_sequence({"input_ids": prefix, "attention_mask": torch.ones_like(prefix)},
                                           answer_config, token_offset=region_tokens, first_token_processor=decision)
        except NonfiniteDecision as exc:
            trace.update(missing_score_reason=str(exc), failure=str(exc))
            return GenerationResult("", region_tokens, prompt_tokens, stopped=False, region_generation=trace)
        if decision.logprob is None:
            trace.update(missing_score_reason="decision step did not run", failure="decision step did not run")
        else:
            trace.update(logprob=decision.logprob, greedy_in_decisions=decision.greedy_in_decisions)
        suffix = full[0, prefix.shape[1]:].tolist()
        visible = truncate_at_stop(suffix, self._stop_ids)
        ended = len(visible) < len(suffix) and suffix[len(visible)] == self._stop_ids[0]
        if not ended:
            trace["failure"] = ("answer token limit reached" if len(visible) == answer_limit
                                else "reply did not stop on the native end-of-turn token")
        generated = boundary.tokens + visible
        response = self._tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if "<think>" in response or "</think>" in response:
            response = ""
            trace["failure"] = "unexpected thinking marker in a G1 answer"
        trace.update(answer_tokens=len(suffix), ended_on_turn=ended)
        return GenerationResult(response, region_tokens + len(suffix), prompt_tokens, stopped=ended,
                                interrupted=self._generation_interrupted(), region_generation=trace)
