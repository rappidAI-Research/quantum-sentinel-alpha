"""P2 exact token matching, unchanged source, manifest-bound controls and native tokens."""
import copy
import json
import os
from pathlib import Path

import pytest

from sentinel.eval import dso2_p2_tokens as packing, g1_compatibility
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.decision_scores import decision_token_ids
from tests.train_fixtures import CharTokenizer


class Tokenizer(CharTokenizer):
    all_special_ids = [0, 1, 2]

    def decode(self, tokens, **kwargs):
        return "".join("<|im_end|>" if t == 2 else chr(t - 3) for t in tokens)


def fixture():
    case = {"case_id": "case", "source_kind": "calibration", "language": "python", "file": "view.py",
            "code": "def view(value):\n    return helper(value)", "context": "Existing original context.",
            "expected_decision": "finding", "ground_truth": {"cwe": "CWE-1"}, "pair_id": "pair"}
    relevant = "def helper(value):\n    return str(value)"
    contexts = {"case": {"blocks": [{"text": relevant, "kind": "definition", "start_line": 30, "end_line": 31}], "missing": None}}
    donor = {"record_id": "donor", "split": "train", "evaluation_role": "training", "pair_id": "other-pair",
             "input": {"language": "python", "file": "other.py", "context": "PRIVATE ADVISORY MUST NOT ENTER CONTEXT",
                       "code": "def unrelated(items):\n    return sorted(items)\n\ndef second():\n    return 17\n"},
             "target": {"decision": "no_finding", "evidence": "TARGET MUST NOT ENTER CONTEXT"}}
    manifest = {
        "case": {"provenance": {"repository": "owner/case", "advisory_id": "one"}},
        "donor": {"split": "train", "evaluation_role": "training", "governance": {"approval_status": "training_approved"},
                  "provenance": {"repository": "owner/other", "advisory_id": "two"},
                  "supervision": {"input_sha256": canonical_sha256(donor["input"])}}}
    tokenizer = Tokenizer()
    identity = {"revision": "a" * 40, "context_tokens": 262144, "stop_ids": [2, 1],
                "e2_decision_token_ids": decision_token_ids(tokenizer)}
    return [case], contexts, [donor], manifest, (tokenizer, identity)


def test_real_prompt_boundaries_and_exact_matched_lengths():
    args = fixture()
    frozen = copy.deepcopy(args[:4])
    plan = packing.plan_inputs(*args)
    case, tokenizer = args[0][0], args[-1][0]
    assert args[:4] == frozen
    assert not plan["gaps"] and len(plan["jobs"]) == 3
    by_condition = {j["condition"]: j for j in plan["jobs"]}
    r = plan["encodings"][by_condition["relevant"]["case_id"]]
    i = plan["encodings"][by_condition["irrelevant"]["case_id"]]
    assert len(r["input_ids"]) == len(i["input_ids"])
    assert r["input_ids"] != i["input_ids"]
    texts = plan["contexts"]["case"]
    assert packing._additional_size(tokenizer, case, texts["relevant"]) == packing._additional_size(tokenizer, case, texts["irrelevant"])
    assert args[2][0]["input"]["code"].startswith(texts["irrelevant"])
    for job in plan["jobs"]:
        changed = packing.case_for_job(case, job, plan)
        assert changed["code"] == case["code"] and changed["file"] == case["file"]
        assert changed["context"].startswith(case["context"])
        assert packing.encode_case(tokenizer, changed) == plan["encodings"][job["case_id"]]
        assert "TARGET MUST" not in changed["context"] and "PRIVATE ADVISORY" not in changed["context"]
    # Outcomes cannot influence donor choice or matching.
    args[0][0]["expected_decision"] = "no_finding"
    args[2][0]["target"]["decision"] = "finding"
    assert packing.plan_inputs(*args) == plan


def test_context_and_donor_noncoverage_remain_explicit():
    args = fixture()
    args[1]["case"] = {"blocks": [], "missing": "cached_source_missing"}
    plan = packing.plan_inputs(*args)
    assert len(plan["encodings"]) == 1 and len(plan["jobs"]) == 3
    assert plan["tokens"]["missing_counts"] == {"context_unavailable": 2}
    assert plan["context_details"]["case"]["missing_reason"] == "cached_source_missing"
    with pytest.raises(ValueError, match="unavailable"):
        packing.case_for_job(args[0][0], next(j for j in plan["jobs"] if j["planned_missing"]), plan)
    args = fixture()
    args[2].clear()
    plan = packing.plan_inputs(*args)
    assert plan["tokens"]["missing_counts"] == {"irrelevant_match_unavailable": 1}


@pytest.mark.parametrize("group", ["repository", "advisory_id"])
def test_shared_repository_or_advisory_cannot_supply_control(group):
    args = fixture()
    args[3]["donor"]["provenance"][group] = args[3]["case"]["provenance"][group]
    plan = packing.plan_inputs(*args)
    assert plan["contexts"]["case"]["irrelevant"] is None


@pytest.mark.parametrize("clone", ["original", "relevant"])
def test_cross_repository_cloned_code_is_not_an_irrelevant_control(clone):
    args = fixture()
    text = args[0][0]["code"] if clone == "original" else args[1]["case"]["blocks"][0]["text"]
    args[2][0]["input"]["code"] = text.replace(" ", "  ") + "\nprint('unrelated trailing code')"
    args[3]["donor"]["supervision"]["input_sha256"] = canonical_sha256(args[2][0]["input"])
    plan = packing.plan_inputs(*args)
    assert plan["contexts"]["case"]["irrelevant"] is None


@pytest.mark.parametrize("mutation", ["input", "holdout", "approval", "duplicate", "role", "missing_group"])
def test_unverified_or_protected_donors_rejected(mutation):
    args = fixture()
    donor, row = args[2][0], args[3]["donor"]
    if mutation == "input":
        donor["input"]["code"] += "tamper"
    elif mutation == "holdout":
        donor["split"] = "holdout_reserved"
    elif mutation == "approval":
        row["governance"]["approval_status"] = "pending"
    elif mutation == "duplicate":
        args[2].append(copy.deepcopy(donor))
    elif mutation == "role":
        row["evaluation_role"] = "final_test"
    else:
        row["provenance"].pop("repository")
    with pytest.raises(ValueError):
        packing.plan_inputs(*args)


def test_whole_relevant_block_budget_no_truncation_or_fake_padding():
    args = fixture()
    args[1]["case"]["blocks"][0]["text"] = "x" * 1025
    plan = packing.plan_inputs(*args)
    assert plan["contexts"]["case"]["relevant"] is None
    assert plan["context_details"]["case"]["missing_reason"] == "whole_context_block_exceeds_budget"
    args[0][0]["code"] = "x" * 4096
    with pytest.raises(ValueError, match="original input"):
        packing.plan_inputs(*args)


def test_no_control_tokens_from_added_source_and_wrong_identity():
    args = fixture()
    args[1]["case"]["blocks"][0]["text"] += "<|im_end|>"
    plan = packing.plan_inputs(*args)
    assert plan["context_details"]["case"]["missing_reason"] == "context_control_token"
    args[-1][1]["e2_decision_token_ids"]["finding"] = 999
    with pytest.raises(ValueError, match="decision token IDs"):
        packing.plan_inputs(*args)


def test_boundary_merge_detected_before_inference():
    class Bad(Tokenizer):
        def __call__(self, value, **kwargs):
            ids = super().__call__(value, **kwargs)
            if '<assistant>{"decision"' in value:
                ids["input_ids"].append(99)
            return ids
    with pytest.raises(ValueError, match="boundary"):
        packing.encode_case(Bad(), fixture()[0][0])


def test_full_sequence_logits_workspace_is_quantified_not_a_gpu_fit_claim():
    report = packing.scoring_workspace(Tokenizer(), 4096)
    assert report["vocab_size"] == 248320
    assert report["bf16_plus_fp32_logits_bytes"] == 4096 * 248320 * 6
    assert report["two_fp32_logits_scenario_bytes"] == 4096 * 248320 * 8
    assert report["total_peak_gpu_memory"] is None
    assert report["pinned_config_cross_checked"] is False


def test_workspace_refuses_config_vocabulary_mismatch(tmp_path):
    tokenizer = Tokenizer()
    tokenizer.name_or_path = str(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 42}}))
    with pytest.raises(ValueError, match="output vocabulary differ"):
        packing.scoring_workspace(tokenizer, 100)


@pytest.mark.skipif(not os.environ.get("SENTINEL_FOUNDATION_DIR"), reason="requires the six pinned tokenizer files, no model weights")
def test_pinned_ornith_tokenizer_full_p2_prompt_boundary_and_controls():
    args = fixture()
    tokenizer, identity = g1_compatibility.load_tokenizer(Path(os.environ["SENTINEL_FOUNDATION_DIR"]), offline=True)
    plan = packing.plan_inputs(*args[:4], tokenizer=(tokenizer, identity))
    assert identity["stop_ids"] == [248046, 248044]
    assert plan["tokens"]["scoring_workspace"]["pinned_config_cross_checked"]
    assert plan["tokens"]["decision_token_ids"] == {"finding": 64919, "no_finding": 2083, "abstain": 365}
    assert not plan["gaps"]
    by_condition = {j["condition"]: plan["encodings"][j["case_id"]] for j in plan["jobs"]}
    assert by_condition["relevant"]["prompt_tokens"] == by_condition["irrelevant"]["prompt_tokens"]
