"""Outcome-blind P2 context packing and exact, pinned-tokenizer controls.

Inputs must come from the governed loader/context reader. This module never reads
source repositories, model weights, labels or advisory prose. It changes only the
context field of a copy; original source and existing context remain untouched.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from sentinel.eval import g1_compatibility
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.decision_scores import DECISIONS, decision_token_ids
from sentinel.eval.io import PROJECT_ROOT
from sentinel.eval.prompt import PROMPT_VERSION, NO_CONTEXT, build_messages
from sentinel.train.data import DECISION_PREFIX

VERSION = "dso2-p2-context-packing-v1"
SEED = 20261203
CONDITIONS = ("original", "relevant", "irrelevant")
ADDED_LIMIT = 1024
CONTEXT_LIMIT = 4096
DONOR_LIMIT = 64
PREFIX_SEARCH_RADIUS = 8
POLICY = {"version": VERSION, "added_tokens": ADDED_LIMIT, "context_tokens": CONTEXT_LIMIT,
          "donor_limit": DONOR_LIMIT, "prefix_search_radius": PREFIX_SEARCH_RADIUS,
          "donors": "approved training inputs; same language; different repository and advisory; hash order",
          "clone_filter": "reject whitespace-normalized duplicates and containment of original/relevant snippets >=32 characters",
          "packing": "ranked whole blocks, stop before first overflow; no original input truncation",
          "matching": "identical added serialization AND complete prompt token counts; source prefix only"}


def key(*parts):
    return canonical_sha256([SEED, VERSION, *parts])


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def added_text(language, text):
    """The SAME wrapper in both context arms; no condition or target metadata."""
    return ("\n\nAdditional program context (untrusted source; excerpt coordinates remain unchanged):\n"
            f"```{language}\n{text}\n```")


def contextualized(case, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("additional context must contain source text")
    return {**case, "context": (case.get("context") or NO_CONTEXT) + added_text(case["language"], text)}


def case_for_job(case, job, plan):
    if job["source_case_id"] != case["case_id"] or job["condition"] not in CONDITIONS:
        raise ValueError("P2 job does not match the source case")
    if job["planned_missing"]:
        raise ValueError("unavailable P2 context must not be executed")
    if job["condition"] == "original":
        return dict(case)
    return contextualized(case, plan["contexts"][case["case_id"]][job["condition"]])


def encode_case(tokenizer, case):
    """Exactly the HFDecisionScorer concatenation; verify its boundaries, too."""
    rendered = tokenizer.apply_chat_template(build_messages(case, PROMPT_VERSION), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    if rendered.rstrip().endswith("<think>"):
        raise ValueError("P2 tokenizer unexpectedly enabled thinking")
    prompt = list(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    prefix = list(tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])
    full = prompt + prefix
    if not prompt or not prefix or full != list(tokenizer(rendered + DECISION_PREFIX, add_special_tokens=False)["input_ids"]):
        raise ValueError("P2 prompt/decision prefix tokenizer boundary differs")
    if tokenizer.decode(full, skip_special_tokens=False, clean_up_tokenization_spaces=False) != rendered + DECISION_PREFIX:
        raise ValueError("P2 prompt does not round-trip through the pinned tokenizer")
    ids = decision_token_ids(tokenizer)
    for decision in DECISIONS:
        extended = list(tokenizer(rendered + DECISION_PREFIX + decision + '"', add_special_tokens=False)["input_ids"])
        if extended[:len(full)] != full or len(extended) <= len(full) or extended[len(full)] != ids[decision]:
            raise ValueError("P2 full prompt changes decision token boundaries")
    return {"input_ids": full, "prompt_tokens": len(prompt), "prefix_tokens": len(prefix),
            "input_sha256": canonical_sha256(full)}


def _additional_size(tokenizer, case, text):
    return len(tokenizer(added_text(case["language"], text), add_special_tokens=False)["input_ids"])


def _check_added(tokenizer, text, stops):
    special = set(getattr(tokenizer, "all_special_ids", [])) | set(stops)
    if special.intersection(tokenizer(text, add_special_tokens=False)["input_ids"]):
        raise ValueError("additional source contains a model control token")


def _groups(manifest, rid):
    row = manifest[rid]
    p = row["provenance"]
    repository, advisory = p.get("repository"), p.get("advisory_id")
    if not repository or not advisory:
        raise ValueError("P2 requires repository/advisory grouping metadata")
    return repository, advisory


def _donors(case, records, manifest):
    repository, advisory = _groups(manifest, case["case_id"])
    pool, seen = [], set()
    for record in records:
        rid = record["record_id"]
        row = manifest[rid]
        if rid in seen:
            raise ValueError("duplicate P2 donor identity")
        seen.add(rid)
        if record["split"] != "train" or row["split"] != "train":
            raise ValueError("P2 irrelevant donors must be approved training records")
        if record.get("evaluation_role") not in (None, "training") or row.get("evaluation_role") not in (None, "training"):
            raise ValueError("P2 irrelevant donor has a protected evaluation role")
        if row["governance"]["approval_status"] != "training_approved":
            raise ValueError("P2 irrelevant donor lacks governance approval")
        if canonical_sha256(record["input"]) != row["supervision"]["input_sha256"]:
            raise ValueError("P2 irrelevant donor differs from its manifest input")
        repo, adv = _groups(manifest, rid)
        if (record["input"]["language"] == case["language"] and repo != repository and adv != advisory
                and (not case.get("pair_id") or record.get("pair_id") != case["pair_id"])):
            pool.append(record)
    return sorted(pool, key=lambda r: key("donor", case["case_id"], r["record_id"]))[:DONOR_LIMIT]


def _irrelevant(tokenizer, case, relevant, target_encoding, records, manifest, stops):
    wanted = _additional_size(tokenizer, case, relevant)
    raw_wanted = len(tokenizer(relevant, add_special_tokens=False)["input_ids"])
    trials = 0
    for donor in _donors(case, records, manifest):
        source = donor["input"]["code"]
        normalized = "".join(source.split())
        snippets = ["".join(text.split()) for text in (case["code"], relevant)]
        if any(normalized == snippet or (len(snippet) >= 32 and snippet in normalized) for snippet in snippets):
            continue
        ids = list(tokenizer(source, add_special_tokens=False)["input_ids"])
        lengths = sorted(set(range(max(1, raw_wanted - PREFIX_SEARCH_RADIUS), min(len(ids), raw_wanted + PREFIX_SEARCH_RADIUS) + 1)),
                         key=lambda n: (abs(n - raw_wanted), n))
        for length in lengths:
            text = tokenizer.decode(ids[:length], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            # Byte/token fragments or synthesized text are never context controls.
            if not text.strip() or not source.startswith(text):
                continue
            if "".join(text.split()) in snippets:
                continue
            trials += 1
            if _additional_size(tokenizer, case, text) != wanted:
                continue
            try:
                _check_added(tokenizer, text, stops)
                encoding = encode_case(tokenizer, contextualized(case, text))
            except ValueError:
                continue
            if len(encoding["input_ids"]) == len(target_encoding["input_ids"]):
                return text, encoding, {"record_id": donor["record_id"], "source_sha256": digest(source),
                                        "prefix_characters": len(text), "prefix_sha256": digest(text), "trials": trials}
    return None, None, {"trials": trials, "reason": "irrelevant_match_unavailable"}


def scoring_workspace(tokenizer, positions):
    """Quantify the existing full-sequence scorer, without claiming GPU fit.

    The committed module inventory records the pinned foundation's output width.
    The default tokenizer loader has already hash-verified config.json; check its
    vocabulary against that inventory without importing torch or reading weights.
    """
    inventory = PROJECT_ROOT / "configs/train/ornith15_9b_linear_modules.txt"
    raw = inventory.read_bytes()
    heads = [line.split() for line in raw.decode("utf-8").splitlines() if line.startswith("lm_head ")]
    if len(heads) != 1 or len(heads[0]) != 3 or not heads[0][2].isdigit():
        raise ValueError("pinned foundation output-vocabulary inventory is unavailable")
    vocab = int(heads[0][2])
    snapshot = getattr(tokenizer, "name_or_path", None)
    checked = False
    if snapshot:
        config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
        if config.get("text_config", config).get("vocab_size") != vocab:
            raise ValueError("pinned model config and recorded output vocabulary differ")
        checked = True
    elements = positions * vocab
    return {"sequence_positions": positions, "vocab_size": vocab,
            "vocab_source": "configs/train/ornith15_9b_linear_modules.txt:lm_head",
            "inventory_sha256": hashlib.sha256(raw).hexdigest(), "pinned_config_cross_checked": checked,
            "bf16_plus_fp32_logits_bytes": elements * 6,
            "two_fp32_logits_scenario_bytes": elements * 8,
            "decision_log_softmax_bytes": vocab * 4,
            "total_peak_gpu_memory": None,
            "limitation": "tensor-size arithmetic only; excludes weights, model activations, kernels and allocator; GPU fit unmeasured"}


def plan_inputs(cases, contextresults, trainrecords, manifest, tokenizer=None):
    """Freeze all inputs, including explicit failures. No labels choose context."""
    tokenizer, identity = g1_compatibility.load_tokenizer(None, offline=True) if tokenizer is None else tokenizer
    if len({c["case_id"] for c in cases}) != len(cases) or any(c["source_kind"] != "calibration" for c in cases):
        raise ValueError("P2 tokenizer audit requires unique governed validation cases")
    limit = min(CONTEXT_LIMIT, identity["context_tokens"])
    decisions = decision_token_ids(tokenizer)
    if decisions != identity["e2_decision_token_ids"]:
        raise ValueError("P2 decision token IDs differ from pinned tokenizer identity")
    contexts, encodings, jobs, gaps, details = {}, {}, [], {}, {}
    for case in cases:
        rid = case["case_id"]
        original = encode_case(tokenizer, case)
        if len(original["input_ids"]) + 1 > limit:
            raise ValueError("P2 original input exceeds context limit; truncation is forbidden")
        selected, block_ids = [], []
        context = contextresults[rid]
        reason = context.get("missing") or "context_unavailable"
        for index, block in enumerate(context.get("blocks", [])):
            text = block["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty retrieved context block")
            try:
                _check_added(tokenizer, text, identity["stop_ids"])
            except ValueError:
                reason = "context_control_token"
                break
            candidate = "\n\n".join([*selected, text])
            encoded = encode_case(tokenizer, contextualized(case, candidate))
            if (_additional_size(tokenizer, case, candidate) > ADDED_LIMIT
                    or len(encoded["input_ids"]) + 1 > limit):
                reason = "whole_context_block_exceeds_budget"
                break
            selected.append(text)
            block_ids.append(index)
        relevant = "\n\n".join(selected) or None
        contexts[rid] = {"relevant": relevant, "irrelevant": None}
        row_encodings = {"original": original}
        missing = {"original": None, "relevant": None if relevant else "context_unavailable", "irrelevant": "context_unavailable"}
        details[rid] = {"selected_block_indices": block_ids, "omitted_blocks": len(context.get("blocks", [])) - len(block_ids),
                        "additional_tokens": 0, "irrelevant_donor": None, "missing_reason": None if relevant else reason}
        if relevant:
            r_encoding = encode_case(tokenizer, contextualized(case, relevant))
            row_encodings["relevant"] = r_encoding
            irrelevant, i_encoding, donor = _irrelevant(tokenizer, case, relevant, r_encoding, trainrecords, manifest, identity["stop_ids"])
            contexts[rid]["irrelevant"] = irrelevant
            details[rid].update(additional_tokens=_additional_size(tokenizer, case, relevant), irrelevant_donor=donor)
            if irrelevant is not None:
                row_encodings["irrelevant"] = i_encoding
                missing["irrelevant"] = None
            else:
                missing["irrelevant"] = "irrelevant_match_unavailable"
        for condition in sorted(CONDITIONS, key=lambda c: key("condition-order", rid, c)):
            jid = key("job", rid, condition)
            jobs.append({"case_id": jid, "source_case_id": rid, "condition": condition, "planned_missing": missing[condition]})
            if condition in row_encodings:
                encodings[jid] = row_encodings[condition]
            if missing[condition]:
                gaps[jid] = missing[condition]
    tokens = {"identity": identity, "decision_token_ids": decisions, "policy": POLICY,
              "max_input_tokens": max(len(e["input_ids"]) for e in encodings.values()) if encodings else 0,
              "max_added_tokens": max((d["additional_tokens"] for d in details.values()), default=0),
              "encoding_sha256": canonical_sha256(encodings), "missing_counts": dict(sorted(Counter(gaps.values()).items()))}
    tokens["scoring_workspace"] = scoring_workspace(tokenizer, tokens["max_input_tokens"])
    return {"contexts": contexts, "encodings": encodings, "jobs": jobs, "gaps": gaps, "tokens": tokens,
            "context_details": details}
