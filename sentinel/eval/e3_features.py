"""E3-A/B inputs: governed examples, group-disjoint folds and one prompt-only representation pass per model.

A representation is read from the rendered E2 review prompt only: the system and user turns plus the
generation prompt. There is no assistant reply, label, sibling or evaluation metadata. The same forward pass
appends the constant decision prefix to read the three decision-token log-probabilities, which form the
existing decision-logit baseline. Causal attention keeps every prompt-position state independent of that
appended prefix. Only the predefined pooled vectors are stored; full hidden-state tensors never leave the GPU.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import inspect
import json
import math
import os
from pathlib import Path
import re
import zlib

from sentinel.eval import decision_scores as scores
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.prompt import PROMPT_VERSION, build_messages, number_lines
from sentinel.train.data import DECISION_PREFIX

DECISIONS = scores.DECISIONS
# Predefined layers as fractions of the text-layer count (32 for Ornith-1.5-9B: 16, 24, 32).
# hidden_states[L] is the final layer after the model's final norm.
LAYERS = (("mid", 1, 2), ("late", 3, 4), ("final", 1, 1))
POOLINGS = ("last_prompt_token", "code_mean")
MODELS = ("e2_step200", "foundation")  # E2 first: its historical score consistency is checked early
SPLITS = ("validation", "development", "train")
FOLDS = 5
SHARD_SIZE = 32
HASH_DIMS = 4096
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]")


def representation_names():
    return [f"{layer}.{pooling}" for layer, _, _ in LAYERS for pooling in POOLINGS]


# --------------------------------------------------------------------------------------------
# Examples and groups
# --------------------------------------------------------------------------------------------


def case_example(case, split):
    truth = case.get("ground_truth") or {}
    return {"id": case["case_id"], "split": split, "messages": build_messages(case, PROMPT_VERSION),
            "code": case["code"], "expected": case["expected_decision"], "language": case["language"],
            "pair_id": case.get("pair_id"), "cwe": truth.get("cwe"),
            "source": ((case.get("provenance") or {}).get("upstream") or {}).get("source_id")}


def training_examples(base):
    """The governed E2 detection examples: the exact training prompts, labels and verified pairs only."""
    bundle = base.verified_records
    prompts = {c["record_id"]: c["messages"][:2] for c in base.train if c["task"] == "detection"}
    rows = []
    for record in bundle.train:
        rid, target = record["record_id"], record["target"]
        messages = build_messages({"case_id": rid, **record["input"]}, PROMPT_VERSION)
        if prompts.get(rid) != messages or bundle.manifest[rid]["label"]["decision"] != target["decision"]:
            raise ValueError("a training prompt or label differs from the governed E2 detection example")
        rows.append({"id": rid, "split": "train", "messages": messages, "code": record["input"]["code"],
                     "expected": target["decision"], "language": record["input"]["language"],
                     "pair_id": base.pairs.get(rid), "cwe": target.get("cwe") if target["decision"] == "finding" else None,
                     "source": record["provenance"]["code_source_id"]})
    if len(rows) != len(prompts) or len({r["id"] for r in rows}) != len(rows) or (
            base.examples_by_task and len(rows) != base.examples_by_task["train"]["detection"]):
        raise ValueError("training examples differ from the governed E2 detection cohort")
    return rows


def complete_pairs(rows):
    """(vulnerable index, fixed index) for each pair with both members among `rows`."""
    members = defaultdict(dict)
    for index, row in enumerate(rows):
        if row.get("pair_id") and row["expected"] in ("finding", "no_finding"):
            members[row["pair_id"]][row["expected"]] = index
    return [(m["finding"], m["no_finding"]) for _, m in sorted(members.items()) if len(m) == 2]


def components(base, rows):
    """Related training examples: union of family group, pair, advisory and repository."""
    manifest = base.verified_records.manifest
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in rows:
        meta = manifest[row["id"]]
        provenance = meta["provenance"]
        keys = [f"group:{meta['group_id']}", f"pair:{meta.get('pair_id')}" if meta.get("pair_id") else None,
                f"advisory:{provenance.get('advisory_id')}" if provenance.get("advisory_id") else None,
                f"repository:{provenance.get('repository_key')}" if provenance.get("repository_key") else None]
        own = f"record:{row['id']}"
        for key in filter(None, keys):
            parent[find(own)] = find(key)
    groups = defaultdict(list)
    for row in rows:
        groups[find(f"record:{row['id']}")].append(row["id"])
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g[0]))


def assign_folds(groups, folds=FOLDS):
    """Deterministic size-balanced assignment of whole components to folds."""
    sizes, assignment = [0] * folds, {}
    for group in groups:
        k = min(range(folds), key=lambda i: (sizes[i], i))
        for rid in group:
            assignment[rid] = k
        sizes[k] += len(group)
    return assignment


def fold_summary(rows, assignment, groups):
    by_fold = defaultdict(Counter)
    for row in rows:
        by_fold[assignment[row["id"]]][row["expected"]] += 1
    pairs = complete_pairs(rows)
    if any(assignment[rows[v]["id"]] != assignment[rows[f]["id"]] for v, f in pairs):
        raise ValueError("a verified pair is split across folds")
    return {"folds": {str(k): dict(sorted(v.items())) for k, v in sorted(by_fold.items())},
            "components": len(groups), "largest_component": len(groups[0]),
            "pairs_per_fold": dict(sorted(Counter(str(assignment[rows[v]["id"]]) for v, _ in pairs).items())),
            "assignment_sha256": canonical_sha256(assignment)}


# --------------------------------------------------------------------------------------------
# Token layout and shortcut features
# --------------------------------------------------------------------------------------------


def prompt_layout(tokenizer, row):
    """Prompt token ids and the contiguous token span of the numbered source code."""
    messages = row["messages"]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), [tuple(o) for o in encoded["offset_mapping"]]
    numbered = number_lines(row["code"])
    if not numbered or not messages[1]["content"].endswith(numbered):
        raise ValueError(f"{row['id']}: the rendered prompt does not contain the numbered code once")
    # Locate the numbered code itself; tolerate a template that trims trailing whitespace of a turn.
    needle = next((n for n in (numbered, numbered.rstrip()) if n and rendered.count(n) == 1), None)
    if needle is None:
        raise ValueError(f"{row['id']}: the rendered prompt does not contain the numbered code once")
    start = rendered.index(needle)
    end = start + len(needle)
    inside = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]
    if not inside or inside != list(range(inside[0], inside[-1] + 1)) or inside[-1] >= len(ids) - 1:
        raise ValueError(f"{row['id']}: source-code tokens are not one contiguous prompt span")
    return {"input_ids": ids, "prompt_tokens": len(ids), "code": [inside[0], inside[-1] + 1]}


def decision_prefix(tokenizer):
    return list(tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])


def layout_digest(rows, layouts):
    return canonical_sha256([[r["id"], layouts[r["id"]]["input_ids"], layouts[r["id"]]["code"]] for r in rows])


def lexical_counts(row):
    """Hashed lower-case token unigrams and bigrams of the visible user turn (path, context and code)."""
    tokens = [t.lower() for t in TOKEN.findall(row["messages"][1]["content"])]
    grams = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    return Counter(zlib.crc32(g.encode("utf-8")) % HASH_DIMS for g in grams)


def length_values(row, layout):
    return [math.log1p(len(row["code"])), math.log1p(len(row["code"].splitlines())), math.log1p(layout["prompt_tokens"])]


# --------------------------------------------------------------------------------------------
# One forward pass per example
# --------------------------------------------------------------------------------------------


def layer_indices(num_layers):
    return {name: num_layers * a // b for name, a, b in LAYERS}


def _keep_last(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(base.forward).parameters else {}


def pooled(hidden, layout):
    """The predefined poolings of one layer's states ([sequence, width]); shared with E3-C training."""
    prompt, (start, end) = layout["prompt_tokens"], layout["code"]
    return {"last_prompt_token": hidden[prompt - 1].float(), "code_mean": hidden[start:end].float().mean(dim=0)}


def forward_features(model, layout, prefix, decision_ids, num_layers):
    import torch

    device = next(model.parameters()).device
    ids = torch.tensor([layout["input_ids"] + prefix], device=device)
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True, **_keep_last(model))
    hidden = out.hidden_states
    if len(hidden) != num_layers + 1:
        raise ValueError("the model returned an unexpected number of hidden states")
    features = {}
    for name, index in layer_indices(num_layers).items():
        for pooling, value in pooled(hidden[index][0], layout).items():
            features[f"{name}.{pooling}"] = value.cpu()
    logprobs = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
    decision = torch.stack([logprobs[decision_ids[d]] for d in DECISIONS]).cpu()
    if not all(bool(torch.isfinite(v).all()) for v in (*features.values(), decision)):
        raise ValueError("nonfinite representation or decision log-probability")
    return features, decision


# --------------------------------------------------------------------------------------------
# Immutable feature shards
# --------------------------------------------------------------------------------------------


class FeatureStore:
    """`<root>/<model>/<split>-<index>.safetensors`, each bound to the plan, model, split and case IDs."""

    def __init__(self, root, binding):
        self.root, self.binding = Path(root), binding

    def path(self, model, split, index):
        return self.root / model / f"{split}-{index:05d}.safetensors"

    def _metadata(self, model, split, ids):
        return {"binding": self.binding, "model": model, "split": split, "ids": json.dumps(ids)}

    def read(self, model, split, index, ids):
        from safetensors import safe_open

        path = self.path(model, split, index)
        with safe_open(str(path), framework="pt") as handle:
            if handle.metadata() != self._metadata(model, split, ids):
                raise ValueError(f"{path.name} does not bind to this plan, model, split and case order")
            return {key: handle.get_tensor(key) for key in handle.keys()}

    def write(self, model, split, index, ids, tensors):
        from safetensors.torch import save_file

        path = self.path(model, split, index)
        if path.exists():
            raise ValueError(f"{path.name} already exists; feature shards are immutable")
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp), metadata=self._metadata(model, split, ids))
        os.replace(tmp, path)

    def complete(self, model, split, rows):
        return all(self.path(model, split, i).is_file() for i in range(0, len(rows), SHARD_SIZE))

    def load(self, model, split, rows):
        import torch

        parts = [self.read(model, split, i, [r["id"] for r in rows[i:i + SHARD_SIZE]])
                 for i in range(0, len(rows), SHARD_SIZE)]
        return {key: torch.cat([p[key] for p in parts]) for key in parts[0]}


def extract_split(store, model_name, backend, rows, layouts, prefix, decision_ids, deadline_check):
    """Resumable extraction of one split; complete shards are verified and reused, never recomputed."""
    import torch

    num_layers = backend._model.config.get_text_config().num_hidden_layers
    for index in range(0, len(rows), SHARD_SIZE):
        chunk = rows[index:index + SHARD_SIZE]
        ids = [r["id"] for r in chunk]
        if store.path(model_name, rows[0]["split"], index).is_file():
            store.read(model_name, rows[0]["split"], index, ids)
            continue
        collected, decisions = defaultdict(list), []
        for row in chunk:
            deadline_check(index, len(rows))
            features, decision = forward_features(backend._model, layouts[row["id"]], prefix, decision_ids, num_layers)
            for key, value in features.items():
                collected[key].append(value)
            decisions.append(decision)
        tensors = {key: torch.stack(values) for key, values in collected.items()}
        tensors["decision_logprobs"] = torch.stack(decisions)
        tensors["prompt_tokens"] = torch.tensor([layouts[i]["prompt_tokens"] for i in ids])
        store.write(model_name, rows[0]["split"], index, ids, tensors)
        print(f"E3 {model_name} {rows[0]['split']}: {min(index + SHARD_SIZE, len(rows))}/{len(rows)}", flush=True)
    return num_layers
