"""P1 scores every condition through the same actual G1 generation step.

No output reconstruction, no label in the prompt, no alternate forward precision.
Only the autonomous arm generates the region; all arms use one identical score
step after the boundary. This does not claim to be a complete parsed response.
"""
from __future__ import annotations

import copy
import time

from sentinel.eval import g1_contract as contract
from sentinel.eval.dso2_p1_protocol import stem
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.g1_backend import G1Backend, RegionBoundary, DecisionStep, NonfiniteDecision


def prompt_text(tokenizer, messages):
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if rendered.rstrip().endswith("<think>"):
        raise ValueError("thinking is not disabled")
    return rendered


def forced_tokens(tokenizer, rendered, ranges, expected_ids):
    prefix = stem(ranges)
    base = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    region = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    full = tokenizer(rendered + prefix, add_special_tokens=False)["input_ids"]
    if full != base + region:
        raise ValueError("tokenizer merges prompt/region boundary")
    if (contract.decision_tokens(tokenizer, prefix, region) != expected_ids
            or contract.decision_tokens(tokenizer, rendered + prefix, full) != expected_ids):
        raise ValueError("forced region changes the frozen decision-token boundary")
    if tokenizer.decode(region, skip_special_tokens=False, clean_up_tokenization_spaces=False) != prefix:
        raise ValueError("region prefix does not round-trip")
    return full, len(base), len(region)


class PilotBackend(G1Backend):
    def score_region(self, messages, lines, ranges=None):
        import torch

        if (self.generation.do_sample or self.generation.enable_thinking or self.generation.finding_logit_bias
                or not self.expected_decision_ids or not self.generation.region_first_budget):
            raise ValueError("P1 requires the frozen unbiased non-thinking G1 contract")
        started = time.monotonic()
        rendered = prompt_text(self._tokenizer, messages)
        budget = self.generation.region_first_budget
        generated, prefix_tokens, missing = 0, 0, None
        if ranges is None:
            inputs = self._tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(self._model.device)
            prompt_tokens = int(inputs["input_ids"].shape[1])
            if prompt_tokens + budget.region_tokens + 1 > budget.context_tokens:
                raise ValueError("autonomous scoring exceeds frozen context")
            boundary = RegionBoundary(self._tokenizer, prompt_tokens, self._stop_ids)
            config = copy.deepcopy(self._generation_config)
            config.max_new_tokens = budget.region_tokens
            prefix = self._generate_sequence(inputs, config, stop_after=boundary)
            generated = prefix_tokens = int(prefix.shape[1]) - prompt_tokens
            if self._generation_interrupted():
                raise InterruptedError("interrupted region generation")
            if boundary.error or boundary.ids is None:
                missing = "invalid_or_incomplete_region"
            elif boundary.ids != self.expected_decision_ids:
                raise ValueError("autonomous decision tokens changed")
            else:
                try:
                    ranges = contract.checked_regions(contract.region_objects(boundary.ranges), lines)
                except ValueError:
                    missing = "out_of_bounds_region"
        else:
            ranges = contract.checked_regions(contract.region_objects(ranges), lines)
            ids, prompt_tokens, prefix_tokens = forced_tokens(self._tokenizer, rendered, ranges, self.expected_decision_ids)
            if prefix_tokens > budget.region_tokens or len(ids) + 1 > budget.context_tokens:
                raise ValueError("forced prefix exceeds frozen region/context budget")
            prefix = torch.tensor([ids], device=self._model.device)
        decision = DecisionStep(int(prefix.shape[1]), self.expected_decision_ids, 0.)
        if missing is None:
            config = copy.deepcopy(self._generation_config)
            config.max_new_tokens = 1
            try:
                answer = self._generate_sequence({"input_ids": prefix, "attention_mask": torch.ones_like(prefix)}, config,
                    token_offset=generated, first_token_processor=decision)
                generated += int(answer.shape[1]) - int(prefix.shape[1])
            except NonfiniteDecision:
                missing = "nonfinite_decision"
            if self._generation_interrupted():
                raise InterruptedError("interrupted decision step")
            if decision.logprob is None:
                missing = missing or "missing_decision_logits"
        return {"ranges": contract.region_objects(ranges) if ranges else None,
                "region_prefix_token_ids": prefix[0, prompt_tokens:].tolist(),
                "region_prefix_sha256": canonical_sha256(prefix[0, prompt_tokens:].tolist()),
                "logprob": decision.logprob if missing is None else None, "missing": missing,
                "greedy_in_decisions": decision.greedy_in_decisions,
                "prompt_tokens": prompt_tokens, "region_prefix_tokens": prefix_tokens,
                "generated_tokens": generated, "latency_seconds": time.monotonic() - started}
