"""Aggregate-only export regression across Foundation, E2 and freshly loaded merged weights."""

from __future__ import annotations

import gc
import hashlib
import re
import math
import os
import statistics
import time
from pathlib import Path

from sentinel.alpha_release.evidence import (
    CHECKPOINT, GIB, HEX, development_cases, json_bytes, read_json, require, sha256, sha256_text,
)
from sentinel.alpha_release.model import (
    DECODING_POLICY, EOS, HISTORICAL_EOS, MANIFEST, PAD, PATCH_TOKENS, attach_adapter, generation_backend,
    load_text_model, load_tokenizer, strict_response, verify_release,
)
from sentinel.eval.backends import kernel_implementations, package_versions, reset_cuda_peak_memory
from sentinel.eval.coding_regression import CodingV1
from sentinel.eval.decision_scores import DECISIONS, HFDecisionScorer
from sentinel.eval.io import PROJECT_ROOT, assert_publicly_committable, case_set_sha256, load_jsonl, validate_cases
from sentinel.eval.metrics import score
from sentinel.eval.parse import parse_model_output
from sentinel.eval.patch import build_patch_messages, score_patch, summarize
from sentinel.eval.prompt import build_messages

QUICK = PROJECT_ROOT / "eval/sentinelbench/quickeval_v1.jsonl"
MAX_FINGERPRINTS = 4096
WINDOW = 12

# Digests of the original generated development artifacts (not the case records).
# Both record runtime.effective_generation_config.eos_token_id == [248046].
HISTORICAL_DECODING_EVIDENCE = {
    "code_commit": "56e91c3e8c5455ce7614bb508ab0576d8da6d603",
    "greedy_artifact_sha256": "c4008b89a8393f59841b89748af84cfa19e90fa98b76769558c0966e45638894",
    "calibrated_artifact_sha256": "e88763208ce9353f400ca2596b7aaad242366420540bf69b657a47d69710307f",
}
FREEZE_INPUTS = {"foundation_files_sha256", "e2", "development", "quickeval_cases_sha256"}


def validate_input_freeze(frozen: dict) -> None:
    require(
        set(frozen) == FREEZE_INPUTS | {"code_commit", "freeze_sha256"}
        and isinstance(frozen["code_commit"], str)
        and re.fullmatch(r"[0-9a-f]{40}", frozen["code_commit"]) is not None,
        "invalid input freeze structure or code commit",
    )
    body = {k: v for k, v in frozen.items() if k != "freeze_sha256"}
    require(hashlib.sha256(json_bytes(body)).hexdigest() == frozen["freeze_sha256"], "input freeze digest mismatch")


def evaluation_receipt(current: dict, original: dict, manifest: dict, manifest_sha256: str, fingerprint_sha256: str) -> dict:
    """Bind the new evaluator to the same immutable export, inputs and privacy list.

    The original export receipt is never rewritten. Only the evaluator code commit
    may differ; all originally frozen input identities must still match exactly.
    """
    validate_input_freeze(original)
    validate_input_freeze(current)
    require(all(current[k] == original[k] for k in FREEZE_INPUTS),
            "evaluation inputs differ from the original export freeze")
    require(
        manifest["export_code_commit"] == original["code_commit"]
        and manifest["freeze_sha256"] == original["freeze_sha256"]
        and manifest["foundation"]["files_sha256"] == original["foundation_files_sha256"]
        and manifest["checkpoint"] == original["e2"],
        "merged model and preflight evidence were not frozen together",
    )
    require(manifest["special_tokens"] == {"eos": EOS, "pad": PAD}, "export manifest stop/pad contract changed")
    require(HEX.fullmatch(manifest_sha256) is not None and HEX.fullmatch(fingerprint_sha256) is not None,
            "invalid manifest or privacy fingerprint digest")
    receipt = {
        "version": 1,
        "evaluation_inputs": current,
        "export_code_commit": original["code_commit"],
        "export_freeze_sha256": original["freeze_sha256"],
        "model_manifest_sha256": manifest_sha256,
        "privacy_fingerprint_file_sha256": fingerprint_sha256,
        "decoding_policy": {
            "id": DECODING_POLICY, "effective_stop_ids": list(HISTORICAL_EOS),
            "pad_token_id": PAD, "historical_evidence": dict(HISTORICAL_DECODING_EVIDENCE),
        },
    }
    receipt["evaluation_freeze_sha256"] = hashlib.sha256(json_bytes(receipt)).hexdigest()
    return receipt


def load_fingerprints(path: Path) -> frozenset[str]:
    document = read_json(path)
    require(set(document) == {"version", "authorized_scope", "window_words", "sha256"}
            and document["version"] == 1 and document["authorized_scope"] == "owned-or-explicitly-authorized"
            and document["window_words"] == WINDOW, "invalid privacy fingerprint scope or format")
    values = document["sha256"]
    require(isinstance(values, list) and 1 <= len(values) <= MAX_FINGERPRINTS
            and all(isinstance(value, str) and HEX.fullmatch(value) for value in values), "invalid or unbounded fingerprint list")
    return frozenset(values)


def matched_fingerprint(text: str, fingerprints: frozenset[str]) -> bool:
    words = text.split()
    return any(sha256_text(" ".join(words[i:i + WINDOW])) in fingerprints for i in range(len(words) - WINDOW + 1))


def timed_generation(backend, messages):
    start = time.perf_counter()
    result = backend.generate(messages)
    require(not result.interrupted, "interrupted generation cannot count toward parity")
    return result, time.perf_counter() - start


def latency(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "cases": len(values), "median_seconds": statistics.median(values),
        "p95_seconds": ordered[math.ceil(0.95 * len(values)) - 1], "total_seconds": sum(values),
    }


def detection(cases, backend, fingerprints, sample_memory):
    predictions, times, tokens = [], [], []
    public_valid = stopped = matched = 0
    output_digests = []
    for case in cases:
        reply, elapsed = timed_generation(backend, build_messages(case))
        predictions.append(parse_model_output(reply.text, case).prediction)
        public_valid += strict_response(reply.text, case, stopped=reply.stopped is True)["decision"] != "invalid"
        stopped += reply.stopped is True
        matched += matched_fingerprint(reply.text, fingerprints)
        times.append(elapsed)
        tokens.append(reply.generated_tokens)
        output_digests.append(sha256_text(reply.text))
        sample_memory()
    aggregate = {
        "metrics": score(cases, predictions).as_dict(), "latency": latency(times),
        "strict_interface_valid": public_valid, "stopped": stopped, "budget_exhausted": len(cases) - stopped,
        "generated_tokens": sum(tokens), "restricted_fingerprint_hits": matched,
    }
    return aggregate, predictions, output_digests


def patches(cases, backend, fingerprints, sample_memory):
    results, times = [], []
    matched = 0
    for case in cases:
        reply, elapsed = timed_generation(backend, build_patch_messages(case))
        results.append(score_patch(case, reply.text))
        matched += matched_fingerprint(reply.text, fingerprints)
        times.append(elapsed)
        sample_memory()
    metrics = summarize(results, cases)
    del metrics["scores"]
    metrics["latency"] = latency(times)
    metrics["restricted_fingerprint_hits"] = matched
    return metrics


def paired(before, after) -> dict:
    left, lp, lo = before
    right, rp, ro = after
    both_findings = [(a["finding"], b["finding"]) for a, b in zip(lp, rp, strict=True)
                     if a["decision"] == b["decision"] == "finding"]
    return {
        "cases": len(lp), "decision_agreement": sum(a["decision"] == b["decision"] for a, b in zip(lp, rp, strict=True)),
        "reply_agreement": sum(a == b for a, b in zip(lo, ro, strict=True)),
        "both_finding": len(both_findings),
        "cwe_agreement": sum(a["cwe"] == b["cwe"] for a, b in both_findings),
        "line_span_agreement": sum((a["start_line"], a["end_line"]) == (b["start_line"], b["end_line"]) for a, b in both_findings),
        "strict_interface_valid_delta": right["strict_interface_valid"] - left["strict_interface_valid"],
    }


def score_delta(before: list[dict], after: list[dict]) -> dict:
    changes = [abs(a["logprob"][label] - b["logprob"][label])
               for a, b in zip(before, after, strict=True) for label in DECISIONS]
    require(all(math.isfinite(x) for x in changes), "non-finite decision logits")
    n = len(before)
    return {
        "cases": n, "decision_token_logprobs": len(changes),
        "max_absolute_delta": max(changes), "mean_absolute_delta": statistics.mean(changes),
        "rmse": math.sqrt(statistics.mean(x * x for x in changes)),
        "prefix_agreement": sum(a["prefix_greedy"] == b["prefix_greedy"] for a, b in zip(before, after, strict=True)),
        "greedy_token_agreement": sum(a["greedy_token"] == b["greedy_token"] for a, b in zip(before, after, strict=True)),
    }


def qualification(
    root: Path, foundation: Path, model_path: Path, frozen: dict, device: str, fingerprints: frozenset[str],
    *, evaluation: dict,
) -> dict:
    import psutil
    import torch

    require(device.startswith("cuda:") and torch.cuda.is_available(), "qualification requires a selected CUDA GPU")
    torch.cuda.set_device(device)
    require(torch.cuda.is_bf16_supported(), "qualification requires BF16 support")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = verify_release(model_path)
    require(manifest["export_packages"] == package_versions(), "use the frozen export runtime for qualification")
    coding = CodingV1()
    coding.preflight()
    require(
        evaluation_receipt(
            evaluation["evaluation_inputs"], frozen, manifest, sha256(model_path / MANIFEST),
            evaluation["privacy_fingerprint_file_sha256"],
        ) == evaluation,
        "qualification receipt does not identify this immutable export and evaluation policy",
    )
    quick = load_jsonl(QUICK)
    validate_cases(quick)
    assert_publicly_committable(quick)
    development, patch_cases, identity = development_cases(root)
    require(identity == frozen["development"], "development identity changed after freeze")
    require(case_set_sha256(quick) == frozen["quickeval_cases_sha256"], "QuickEval changed after freeze")
    bias = manifest["checkpoint"]["calibration"]["bias"]
    process = psutil.Process(os.getpid())
    variants, predictions, numerical = {}, {}, {}
    for variant, path in (("foundation", foundation), ("e2", foundation), ("merged", model_path)):
        reset_cuda_peak_memory(torch)
        peak_rss = process.memory_info().rss

        def sample_memory():
            nonlocal peak_rss
            peak_rss = max(peak_rss, process.memory_info().rss)

        start = time.perf_counter()
        tokenizer = load_tokenizer(path)
        model = load_text_model(path, device, foundation=variant != "merged")
        if variant == "e2":
            model = attach_adapter(model, root / CHECKPOINT / "adapter")
        sample_memory()
        result = {"load_seconds": time.perf_counter() - start, "decoding": {}, "kernels": kernel_implementations(model)}
        from_foundation = variant != "merged"
        greedy = generation_backend(model, tokenizer, device, foundation=from_foundation)
        result["generation_policy"] = {"greedy": greedy.release_decoding}
        teacher_forced = HFDecisionScorer(greedy)
        numerical[variant] = [teacher_forced(case) for case in development]
        sample_memory()
        modes = ("greedy", "calibrated") if variant != "foundation" else ("greedy",)
        for mode in modes:
            backend = greedy if mode == "greedy" else generation_backend(model, tokenizer, device, foundation=from_foundation, bias=bias)
            result["generation_policy"][mode] = backend.release_decoding
            for split, cases in (("quickeval_v1_regression", quick), ("garden_v6_development", development)):
                key = (variant, mode, split)
                predictions[key] = detection(cases, backend, fingerprints, sample_memory)
                result["decoding"].setdefault(mode, {})[split] = predictions[key][0]
        patch_backend = generation_backend(model, tokenizer, device, foundation=from_foundation, tokens=PATCH_TOKENS)
        result["generation_policy"]["patch_greedy"] = patch_backend.release_decoding
        result["generation_policy"]["coding_greedy"] = greedy.release_decoding
        result["patch_development_greedy"] = patches(patch_cases, patch_backend, fingerprints, sample_memory)
        coding_result = coding.run(greedy).as_dict()
        del coding_result["details"]
        result["coding_v1_isolated_greedy"] = coding_result
        result["memory"] = {
            "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
            "host_sampled_peak_rss_gib": peak_rss / GIB,
        }
        variants[variant] = result
        del teacher_forced, patch_backend, backend, greedy, model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    comparisons = {}
    for split in ("quickeval_v1_regression", "garden_v6_development"):
        comparisons[split] = {
            "foundation_vs_e2_greedy": paired(predictions["foundation", "greedy", split], predictions["e2", "greedy", split]),
            "e2_vs_merged_greedy": paired(predictions["e2", "greedy", split], predictions["merged", "greedy", split]),
            "e2_vs_merged_calibrated": paired(predictions["e2", "calibrated", split], predictions["merged", "calibrated", split]),
            "merged_greedy_vs_calibrated": paired(predictions["merged", "greedy", split], predictions["merged", "calibrated", split]),
        }
    patch_delta = {
        key: variants["merged"]["patch_development_greedy"][key] - value
        for key, value in variants["e2"]["patch_development_greedy"].items() if key.endswith("_rate")
    }
    numerical_deltas = {
        name: score_delta(numerical[left], numerical[right]) for name, left, right in (
            ("foundation_vs_e2", "foundation", "e2"), ("e2_vs_merged", "e2", "merged"),
        )
    }
    return {
        "evidence_class": "development and technical regression",
        "model_manifest_sha256": sha256(model_path / MANIFEST), "freeze_sha256": frozen["freeze_sha256"],
        "export_code_commit": frozen["code_commit"],
        "evaluation_code_commit": evaluation["evaluation_inputs"]["code_commit"],
        "evaluation_freeze_sha256": evaluation["evaluation_freeze_sha256"],
        "decoding_policy": evaluation["decoding_policy"],
        "cases": {**identity, "quickeval": {"count": len(quick), "cases_sha256": case_set_sha256(quick)}},
        "packages": package_versions(), "gpu": torch.cuda.get_device_name(device),
        "privacy_fingerprint_count": len(fingerprints),
        "variants": variants, "paired_output_comparisons": comparisons, "patch_rate_delta_merged_minus_e2": patch_delta,
        "numerical_development": numerical_deltas,
    }
