"""Governance-gated training data.

Fail-closed rules (any violation raises `GovernanceError`; nothing is skipped or repaired):
- train examples come only from `train.chat.jsonl` (and, for the patch task, `train.patch.chat.jsonl`)
  in the Garden work directory, and must be exactly the rendering of `train.jsonl`;
- `train.jsonl` / `validation.jsonl` must contain exactly the records the committed manifest marks
  `training_approved` for that split (no record added, none dropped);
- every train/validation record must STILL pass the governance gate with today's registry and
  approvals (a revoked approval stops training);
- integrity against the committed manifest (`supervision` block, sentinel.garden.supervision): the
  canonical hashes of the full input (code, context, file, language) and the full target (decision,
  CWE, span, evidence text, patch) and of every rendered chat example must match. Editing any
  supervised field - not only the code or the label - is detected;
- the export files must match their `SHA256SUMS`;
- train records must be in split `train`, validation records in split `validation`; no repository
  may appear in both, and no record may come from a holdout/quarantine repository or an eval-only
  source;
- the prompt version must match the evaluation prompt;
- zero approved training records is an error, never an empty run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from sentinel import strict_json
from sentinel.data.registry import load_registry, validate_registry
from sentinel.eval import g1_contract
from sentinel.eval.prompt import PROMPT_VERSION
from sentinel.garden import g1_regions
from sentinel.garden import render, supervision
from sentinel.garden.governance import gate, load_approvals
from sentinel.garden.pipeline import PROJECT_ROOT, load_config

IGNORE_INDEX = -100
DECISION_PREFIX = '{"decision": "'  # every detection reply starts with it (sentinel.garden.render)


class GovernanceError(RuntimeError):
    """Training data is missing, unapproved or inconsistent with the governance records."""


TASKS = ("detection", "patch")


@dataclass(frozen=True)
class VerifiedRecords:
    train: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    manifest: dict[str, dict[str, Any]]
    manifest_sha256: str
    validation_export_sha256: str


@dataclass(frozen=True)
class TrainingData:
    train: list[dict[str, Any]]  # chat examples (all selected tasks)
    validation: list[dict[str, Any]]
    sha256: str  # canonical hash of train + validation examples
    record_ids: tuple[str, ...]
    repositories: int
    tasks: tuple[str, ...] = ("detection",)
    examples_by_task: dict[str, dict[str, int]] | None = None
    # record_id -> pair_id for the members of complete vulnerable/fixed pairs within train and within
    # validation (both halves present in the same split, governance-checked above). Training Optimization
    # v2 uses the train pairs for its pairwise ranking objective and the validation pairs for reporting.
    pairs: dict[str, str] = field(default_factory=dict)
    # DSO1 learning curve: the share of training advisories kept (1.0 = all) and the seed that chose them
    train_fraction: float = 1.0
    subset_seed: int = 0
    supervision_layer: dict[str, Any] | None = None
    verified_records: VerifiedRecords | None = field(default=None, repr=False, compare=False)
    cohort: dict[str, Any] | None = None
    region_budget: g1_contract.GenerationBudget | None = None
    readiness_sha256: str | None = None
    encoding_digests: dict[str, str] | None = None
    activation_sha256: str | None = None
    e2plus: dict[str, Any] | None = None
    q1: dict[str, Any] | None = None  # Q1 foundation transfer: the bound Qwen readiness (sentinel.train.q1)
    garden_v8: dict[str, Any] | None = None  # Garden v8: the bound export, arm and matched schedule


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise GovernanceError(f"missing training export {path} (run `python -m sentinel.garden curate` or `reconstruct`)")
    return _parse_rows(path.read_bytes(), path.name)


def _parse_rows(raw: bytes, name: str) -> list[dict[str, Any]]:
    rows = []
    # U+2028, U+2029 and NEL are legal in JSON strings, not JSONL delimiters.
    for number, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            row = strict_json.loads(line.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError
        except ValueError as exc:
            raise GovernanceError(f"{name}: invalid JSON record at line {number}") from exc
        rows.append(row)
    return rows


def _verify_sums(workdir: Path, names: tuple[str, ...]) -> None:
    sums_path = workdir / "SHA256SUMS"
    if not sums_path.is_file():
        raise GovernanceError(f"missing {sums_path} (regenerate the exports with curate)")
    sums = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if not name or name in sums:
            raise GovernanceError("ambiguous SHA256SUMS entry")
        sums[name] = digest
    for name in names:
        digest = hashlib.sha256((workdir / name).read_bytes()).hexdigest()
        if sums.get(name) != digest:
            raise GovernanceError(f"{name} does not match SHA256SUMS (modified after export; regenerate with curate)")


def advisory_kept(advisory_id: str, fraction: float, seed: int) -> bool:
    """Deterministic advisory-level subsample: keep an advisory when its seeded hash falls below `fraction`."""
    digest = hashlib.sha256(f"{seed}\x00{advisory_id}".encode("utf-8")).hexdigest()
    return int(digest[:15], 16) / 16**15 < fraction


def load_training_data(
    garden_config_path: Path,
    approvals: dict[str, Any] | None = None,
    tasks: tuple[str, ...] = ("detection",),
    train_fraction: float = 1.0,
    subset_seed: int = 0,
    *,
    supervision_layer: str | None = None,
    region_reviews: Path | None = None,
    retain_records: bool = False,
    semantic_sidecar: Path | None = None,
    semantic_reviews: Path | None = None,
    semantic_arm: str | None = None,
) -> TrainingData:
    """The approved training and validation examples. With `train_fraction` < 1 (DSO1 learning curve) the full,
    verified set is loaded first; only then are whole training advisories dropped. Validation is never subsampled."""
    if not 0.0 < train_fraction <= 1.0:
        raise GovernanceError(f"train_fraction must be in (0, 1], got {train_fraction}")
    unknown = set(tasks) - set(TASKS)
    if not tasks or unknown or "detection" not in tasks:
        raise GovernanceError(f"tasks must include 'detection' and only use {TASKS}, got {tasks}")
    region_first = supervision_layer == g1_contract.SUPERVISION_LAYER
    from sentinel.train.config import G0_LAYER, SEMANTIC_LAYER

    g0 = supervision_layer == G0_LAYER
    semantic = supervision_layer == SEMANTIC_LAYER
    if supervision_layer is not None and not region_first and not semantic and not g0:
        raise GovernanceError(f"unknown supervision layer: {supervision_layer}")
    if semantic and (semantic_sidecar is None or semantic_reviews is None or semantic_arm not in {"control", "candidate"}):
        raise GovernanceError("semantic layer requires sidecar, review ledger and explicit arm")
    if not semantic and any(v is not None for v in (semantic_sidecar, semantic_reviews, semantic_arm)):
        raise GovernanceError("semantic inputs require the semantic layer")
    if semantic:
        from sentinel.garden.v7_semantics import safe_local_path

        garden_config_path = safe_local_path(garden_config_path)
        semantic_sidecar = safe_local_path(semantic_sidecar)
        semantic_reviews = safe_local_path(semantic_reviews)
        retain_records = True
    if region_reviews is not None and not region_first:
        raise GovernanceError("region reviews require the Garden v7 region-first layer")
    if (region_first or semantic or g0) and (train_fraction != 1.0 or tasks != ("detection", "patch")):
        raise GovernanceError("derived supervision requires the full authorized E2 cohort and both tasks")
    if g0:
        retain_records = True
    config = load_config(garden_config_path)
    if semantic:
        safe_local_path(config.workdir)
        safe_local_path(config.committed_dir)
    workdir = config.workdir
    manifest_path = config.committed_dir / "manifest.jsonl"
    if region_first or retain_records:
        for path in (manifest_path, *(workdir / name for name in (
            "train.jsonl", "validation.jsonl", "train.chat.jsonl", "train.patch.chat.jsonl", "SHA256SUMS",
        ))):
            parts = (*path.parts, *path.resolve().parts)
            if any(mark in part.lower() for mark in ("final_test", "final-test", "holdout", "quarantine") for part in parts):
                raise GovernanceError(f"protected path refused before opening {path.name}")
            if path.resolve() != path.parent.resolve() / path.name:
                raise GovernanceError(f"unexpected symlink for {path.name}")
    if not manifest_path.is_file():
        raise GovernanceError(f"missing committed manifest {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest_rows = _parse_rows(manifest_bytes, manifest_path.name)
    manifest = {row["record_id"]: row for row in manifest_rows}
    if len(manifest) != len(manifest_rows):
        raise GovernanceError("committed manifest contains duplicate records")
    registry = load_registry()
    validate_registry(registry)
    sources = {s["source_id"]: s for s in registry["sources"]}
    approvals = load_approvals() if approvals is None else approvals

    train_records = _read_jsonl(workdir / "train.jsonl")
    validation_records = _read_jsonl(workdir / "validation.jsonl")
    chat = _read_jsonl(workdir / "train.chat.jsonl")
    if not train_records:
        raise GovernanceError(
            "no training-approved records: train.jsonl is empty. Training requires repository approvals in "
            "data/garden/approvals.yaml and approved registry sources (docs/RIGHTS_REVIEW.md)."
        )

    for split, records in (("train", train_records), ("validation", validation_records)):
        expected = {rid for rid, row in manifest.items() if row["split"] == split and row["governance"]["approval_status"] == "training_approved"}
        present = [r["record_id"] for r in records]
        if len(present) != len(set(present)):
            raise GovernanceError(f"{split}.jsonl contains duplicate records")
        if set(present) != expected:
            missing, extra = sorted(expected - set(present)), sorted(set(present) - expected)
            raise GovernanceError(
                f"{split}.jsonl does not hold exactly the manifest's approved {split} records "
                f"(missing {missing[:3]}, unexpected {extra[:3]}); regenerate with curate"
            )

    held_out_repos = {
        row["provenance"]["repository_key"] for row in manifest.values() if row["split"] in {"holdout_reserved", "temporal_quarantine"}
    }

    def check(record: dict[str, Any], split: str) -> None:
        rid = record["record_id"]
        row = manifest.get(rid)
        if row is None:
            raise GovernanceError(f"{rid} is not in the committed manifest")
        if row["governance"]["approval_status"] != "training_approved" or record["governance"]["approval_status"] != "training_approved":
            raise GovernanceError(f"{rid} is not training_approved")
        status, blockers = gate(row, sources, approvals)
        if status != "training_approved":
            raise GovernanceError(f"{rid} no longer passes the governance gate: {blockers}")
        if record["split"] != split or row["split"] != split:
            raise GovernanceError(f"{rid} is in split {record['split']}, expected {split}")
        if row["provenance"]["repository_key"] in held_out_repos:
            raise GovernanceError(f"{rid} comes from a holdout/quarantine repository")
        # Garden v4: only training and the retired development set (validation loss) may be loaded
        role = row.get("evaluation_role")
        if (role is not None and role not in {"training", "retired_development"}) or record.get("evaluation_role") != role:
            raise GovernanceError(f"{rid} has evaluation role {role!r}; it is evaluation data, never training data")
        label = row["label"]
        target = record["target"]
        for key in ("decision", "cwe", "alternate_cwes", "start_line", "end_line", "evidence_source"):
            if target.get(key) != label.get(key):
                raise GovernanceError(f"{rid} target {key}={target.get(key)!r} does not match the manifest ({label.get(key)!r})")
        for key in ("kind", "group_id", "pair_id"):
            # record structure decides which examples are derived (e.g. a patch example needs its pair)
            if record.get(key) != row.get(key):
                raise GovernanceError(f"{rid} {key}={record.get(key)!r} does not match the manifest ({row.get(key)!r})")
        if record["input"]["language"] != label.get("language"):
            raise GovernanceError(f"{rid} language does not match the manifest")
        code_hash = hashlib.sha256(record["input"]["code"].encode("utf-8")).hexdigest()
        if code_hash != row["provenance"]["content_sha256"] or code_hash != record["provenance"]["content_sha256"]:
            raise GovernanceError(f"{rid} code does not match the manifest content hash")
        bound = row.get("supervision")
        problem = supervision.manifest_supervision_problem(row)
        if problem:
            raise GovernanceError(f"{rid}: {problem}")
        if supervision.canonical_sha256(record["input"]) != bound["input_sha256"]:
            raise GovernanceError(f"{rid} input (code, context, file or language) does not match the manifest")
        if supervision.canonical_sha256(record["target"]) != bound["target_sha256"]:
            raise GovernanceError(f"{rid} target (label, span, evidence text or patch) does not match the manifest")
        if supervision.canonical_sha256(render.to_chat_example(record)) != bound["detection_example_sha256"]:
            raise GovernanceError(f"{rid} detection example does not match the manifest (prompt or rendering changed; rerun curate)")

    for record in train_records:
        check(record, "train")
    for record in validation_records:
        check(record, "validation")

    expected_chat = [render.to_chat_example(r) for r in train_records]
    if chat != expected_chat:
        raise GovernanceError("train.chat.jsonl is not the rendering of train.jsonl (regenerate with curate)")
    for example in chat:
        if example["prompt_version"] != PROMPT_VERSION:
            raise GovernanceError(f"{example['record_id']}: prompt {example['prompt_version']} != {PROMPT_VERSION}")
        if [m["role"] for m in example["messages"]] != ["system", "user", "assistant"]:
            raise GovernanceError(f"{example['record_id']}: unexpected message roles")
        if supervision.canonical_sha256(example) != manifest[example["record_id"]]["supervision"]["detection_example_sha256"]:
            raise GovernanceError(f"{example['record_id']}: chat example does not match the manifest")
    _verify_sums(workdir, ("train.jsonl", "validation.jsonl", "train.chat.jsonl", "train.patch.chat.jsonl"))

    def bound_patch_examples(records: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
        examples = supervision.patch_examples(records)
        expected = {
            rid for rid, row in manifest.items()
            if row["split"] == label
            and row["governance"]["approval_status"] == "training_approved"
            and (row.get("supervision") or {}).get("patch_eligibility") == "eligible"
        }
        produced = [e["record_id"] for e in examples]
        if set(produced) != expected or len(produced) != len(set(produced)):
            raise GovernanceError(
                f"{label} patch examples do not match the manifest's approved patch-eligible records "
                f"(missing {sorted(expected - set(produced))[:3]}, unexpected {sorted(set(produced) - expected)[:3]})"
            )
        for example in examples:
            digest = manifest[example["record_id"]]["supervision"]["patch_example_sha256"]
            if digest is None or supervision.canonical_sha256(example) != digest:
                raise GovernanceError(f"{example['record_id']}: {label} patch example is not the verified pair bound in the manifest")
        return examples

    train_patch = bound_patch_examples(train_records, "train")
    validation_patch = bound_patch_examples(validation_records, "validation")
    if _read_jsonl(workdir / "train.patch.chat.jsonl") != train_patch:
        raise GovernanceError("train.patch.chat.jsonl is not the rendering of the verified pairs in train.jsonl (regenerate with curate)")
    if "patch" in tasks and not train_patch:
        raise GovernanceError("task 'patch' selected but no approved, verified vulnerable/fixed pair exists in train.jsonl")

    train_repos = {r["provenance"]["repository_key"] for r in train_records}
    validation_repos = {r["provenance"]["repository_key"] for r in validation_records}
    if train_repos & validation_repos:
        raise GovernanceError(f"repositories in both train and validation: {sorted(train_repos & validation_repos)[:5]}")
    ids = [r["record_id"] for r in train_records + validation_records]
    if len(ids) != len(set(ids)):
        raise GovernanceError("duplicate record ids across train and validation")

    validation = [render.to_chat_example(r) for r in validation_records]
    if train_fraction < 1.0:
        # after every governance and integrity check above: a subset of verified, approved records only
        kept = {r["record_id"] for r in train_records if advisory_kept(str(r["provenance"].get("advisory_id") or r["group_id"]), train_fraction, subset_seed)}
        if not kept:
            raise GovernanceError(f"train_fraction {train_fraction} with seed {subset_seed} keeps no training record")
        train_records = [r for r in train_records if r["record_id"] in kept]
        chat = [e for e in chat if e["record_id"] in kept]
        train_patch = [e for e in train_patch if e["record_id"] in kept]
        train_repos = {r["provenance"]["repository_key"] for r in train_records}
        ids = [r["record_id"] for r in train_records + validation_records]
    train_examples, validation_examples = list(chat), list(validation)
    if "patch" in tasks:
        train_examples += train_patch
        validation_examples += validation_patch
    subset = {"train_fraction": train_fraction, "subset_seed": subset_seed} if train_fraction < 1.0 else {}
    # the full set hashes exactly as before; a subset adds its parameters (and holds other examples)
    canonical = json.dumps({"tasks": list(tasks), "train": train_examples, "validation": validation_examples, **subset}, sort_keys=True, ensure_ascii=False)
    pairs = {**complete_pairs(train_records), **complete_pairs(validation_records)}
    data = TrainingData(
        train=train_examples,
        validation=validation_examples,
        sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        record_ids=tuple(sorted(ids)),
        repositories=len(train_repos | validation_repos),
        tasks=tuple(tasks),
        examples_by_task={
            "train": {"detection": len(chat), "patch": len(train_patch) if "patch" in tasks else 0},
            "validation": {"detection": len(validation), "patch": len(validation_patch) if "patch" in tasks else 0},
        },
        pairs=pairs,
        train_fraction=train_fraction,
        subset_seed=subset_seed if train_fraction < 1.0 else 0,
    )
    if region_first or retain_records:
        bundle = VerifiedRecords(train_records, validation_records, manifest, hashlib.sha256(manifest_bytes).hexdigest(),
                                 hashlib.sha256((workdir / "validation.jsonl").read_bytes()).hexdigest())
        if region_first:
            data = _apply_regions(data, bundle, region_reviews)
        if retain_records:
            data = replace(data, verified_records=bundle)
    if semantic:
        from sentinel.train.semantic import apply_semantic_layer

        for path in (semantic_sidecar, semantic_reviews):
            safe_local_path(path)
        data = apply_semantic_layer(data, json.loads(semantic_sidecar.read_text()), json.loads(semantic_reviews.read_text()), semantic_arm)
    if g0:
        from sentinel.train.g0 import derive

        data = derive(data)
    return data


def _apply_regions(data: TrainingData, records: VerifiedRecords, path: Path | None) -> TrainingData:
    base_sha = data.cohort["base_data_sha256"] if data.cohort else data.sha256
    if base_sha != g1_regions.BASE_DATA_SHA256 or records.manifest_sha256 != g1_regions.BASE_MANIFEST_SHA256:
        raise GovernanceError("authorized Garden v6 content or manifest differs from the frozen E2 data identity")
    try:
        reviews = g1_regions.load_reviews(path, data.sha256, records.manifest_sha256)
        rendered, targets, used = {}, {}, set()
        for split, rows in (("train", records.train), ("validation", records.validation)):
            candidates, _, applied = g1_regions.derive_regions(rows, records.manifest, reviews)
            used.update(applied)
            targets[split] = {key: {"ranges": value.ranges, "source": value.source} for key, value in candidates.items()}
            rendered[split] = {row["record_id"]: g1_regions.to_region_example(row, candidates[row["record_id"]]) for row in rows}
        if set(reviews) != used:
            raise g1_regions.RegionTargetError("review ledger refers to unknown or automatically resolved records")
    except (ValueError, OSError) as exc:
        raise GovernanceError(f"Garden v7 region supervision refused: {exc}") from exc

    def replace_detection(examples: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
        return [rendered[split][e["record_id"]] if e["task"] == "detection" else e for e in examples]

    train = replace_detection(data.train, "train")
    validation = replace_detection(data.validation, "validation")
    provenance = {
        "layer": g1_contract.SUPERVISION_LAYER, "prompt_version": g1_contract.PROMPT_VERSION,
        "base_data_sha256": base_sha, "manifest_sha256": records.manifest_sha256,
        "targets_sha256": supervision.canonical_sha256(targets),
        "review_sha256": supervision.canonical_sha256(reviews), "reviewed_records": len(used),
        **({"cohort": data.cohort} if data.cohort else {}),
    }
    digest = supervision.canonical_sha256({"layer": provenance, "tasks": data.tasks, "train": train, "validation": validation})
    return replace(data, train=train, validation=validation, sha256=digest, supervision_layer=provenance)


def complete_pairs(records: list[dict[str, Any]]) -> dict[str, str]:
    """record_id -> pair_id of every vulnerable/fixed pair whose finding and no_finding halves are both in
    `records` (one split). A half without its twin is no pair."""
    halves: dict[str, dict[str, str]] = {}
    for record in records:
        decision = record["target"]["decision"]
        if record.get("pair_id") and decision in {"finding", "no_finding"}:
            halves.setdefault(record["pair_id"], {})[decision] = record["record_id"]
    return {rid: pair for pair, members in halves.items() if len(members) == 2 for rid in members.values()}


# --------------------------------------------------------------------------------------------
# Tokenization with prompt masking (no torch needed)
# --------------------------------------------------------------------------------------------


class ChatTokenizer(Protocol):
    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> Any: ...
    def __call__(self, text: str, **kwargs: Any) -> Any: ...
    def convert_tokens_to_ids(self, token: str) -> Any: ...


@dataclass(frozen=True)
class EncodedExample:
    record_id: str
    input_ids: list[int]
    labels: list[int]
    task: str = "detection"
    # detection only: the decision (finding / no_finding / abstain) and the position in input_ids of the token
    # that decides it, the first reply token after `{"decision": "` (sentinel.eval.decision_scores)
    decision: str | None = None
    decision_index: int | None = None
    # detection only: the vulnerable/fixed pair this example belongs to (TrainingData.pairs), else None
    pair_id: str | None = None
    legacy_supervised_tokens: int | None = None  # G1 only: same E2 target, without the region
    prompt_tokens: int = 0
    # field-mean-v1 only: one group per input token; prompt positions are None.
    loss_groups: tuple[str | None, ...] | None = None
    # Garden v8: per-example exposure weight on the example's normalized loss (1.0 = every earlier run)
    weight: float = 1.0

    @property
    def region_first_lengths(self) -> tuple[int, int] | None:
        if self.legacy_supervised_tokens is None or self.decision_index is None:
            return None
        return self.decision_index - self.prompt_tokens, len(self.input_ids) - self.decision_index


def encoding_sha256(examples: list[EncodedExample]) -> str:
    """Bind the example order, token IDs, loss-mask boundary and weighted decision position."""
    digest = hashlib.sha256()
    for example in examples:
        if example.loss_groups is None:
            boundary = example.prompt_tokens
            if (not 0 <= boundary < len(example.input_ids)
                    or example.labels != [IGNORE_INDEX] * boundary + example.input_ids[boundary:]):
                raise ValueError("invalid prompt mask or supervised tokens")
        payload = [example.task, example.record_id, example.prompt_tokens, example.decision_index, example.input_ids]
        if example.loss_groups is not None:
            payload.append({"loss_groups": example.loss_groups, "labels": example.labels})
        if example.weight != 1.0:  # only weighted (Garden v8) encodings bind the weight; earlier digests are unchanged
            payload.append({"weight": example.weight})
        digest.update((json.dumps(payload, separators=(",", ":")) + "\n").encode())
    return digest.hexdigest()


def with_pairs(examples: list[EncodedExample], pairs: dict[str, str]) -> list[EncodedExample]:
    """Attach pair ids to detection examples. A pair stays a pair only if both halves survived encoding."""
    tagged = [replace(e, pair_id=pairs.get(e.record_id)) if e.task == "detection" and e.decision_index is not None else e for e in examples]
    sizes: dict[str, int] = {}
    for e in tagged:
        if e.pair_id:
            sizes[e.pair_id] = sizes.get(e.pair_id, 0) + 1
    return [replace(e, pair_id=None) if e.pair_id and sizes[e.pair_id] != 2 else e for e in tagged]


def encode_target(tokenizer: ChatTokenizer, example: dict[str, Any], end_of_turn: str, *,
                  verify_boundary: bool = False, normalized: bool = False) -> EncodedExample:
    """Encode the complete target so CPU diagnostics can measure it before applying limits."""
    *prompt_messages, reply = example["messages"]
    if reply["role"] != "assistant":
        raise ValueError(f"{example['record_id']}: last message must be the assistant reply")
    # Same call as sentinel.eval.backends.HFBackend.generate: thinking disabled, generation prompt on.
    prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if prompt_text.rstrip().endswith("<think>"):
        # A template that ignores enable_thinking=False leaves a reasoning block open: the reply
        # would be trained as chain-of-thought text, and evaluation would parse something else.
        raise ValueError("chat template ignored enable_thinking=False (generation prompt ends inside <think>)")
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    reply_ids = list(tokenizer(reply["content"] + end_of_turn, add_special_tokens=False)["input_ids"])
    region_first = example.get("prompt_version") == g1_contract.PROMPT_VERSION
    if region_first or verify_boundary or normalized:
        joint = tokenizer(prompt_text + reply["content"] + end_of_turn, add_special_tokens=False)["input_ids"]
        if list(joint) != prompt_ids + reply_ids:
            raise ValueError("tokenization merges the assistant boundary")
    task = example.get("task", "detection")
    decision = decision_index = legacy_tokens = None
    if task == "detection":
        payload = strict_json.loads(reply["content"])
        decision = str(payload["decision"])
        if region_first:
            boundary = g1_contract.decision_boundary(reply["content"])
            if boundary is None:
                raise ValueError("G1 target does not have a region-first decision boundary")
            stem, _ = boundary
            prefix = list(tokenizer(stem, add_special_tokens=False)["input_ids"])
            ids = g1_contract.decision_tokens(tokenizer, stem, prefix)
            if (reply_ids[:len(prefix)] != prefix or len(reply_ids) <= len(prefix)
                    or reply_ids[len(prefix)] != ids[decision]):
                raise ValueError("G1 target's first decision token does not match the proven boundary")
            decision_index = len(prompt_ids) + len(prefix)
            del payload["region"]
            legacy_reply = json.dumps(payload, ensure_ascii=False) + end_of_turn
            legacy_tokens = len(tokenizer(legacy_reply, add_special_tokens=False)["input_ids"])
        else:
            prefix = list(tokenizer(DECISION_PREFIX, add_special_tokens=False)["input_ids"])
            if reply_ids[:len(prefix)] == prefix and len(reply_ids) > len(prefix):
                decision_index = len(prompt_ids) + len(prefix)
    groups = None
    if normalized:
        from sentinel.train.field_objective import token_groups

        stop = tokenizer.convert_tokens_to_ids(end_of_turn)
        eos = getattr(tokenizer, "eos_token_id", None)
        stops = {stop, *(eos if isinstance(eos, list) else [eos])} - {None}
        if not reply_ids or reply_ids[-1] != stop or any(token in stops for token in reply_ids[:-1]):
            raise ValueError("normalized target has a missing or premature end-of-turn token")
        # Text can round-trip while carrying active chat/control tokens. The
        # semantic protocol permits only its terminal EOT in supervised output;
        # prompts retain the exact original untrusted code unchanged.
        if set(reply_ids[:-1]).intersection(getattr(tokenizer, "all_special_ids", ())):
            raise ValueError("normalized_target_contains_control_special_token")
        if not hasattr(tokenizer, "decode") or tokenizer.decode(reply_ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False) != reply["content"]:
            raise ValueError("normalized target does not round-trip through the tokenizer")
        if region_first:
            raise ValueError("field-mean-v1 requires the decision-first contract")
        groups = (None,) * len(prompt_ids) + token_groups(tokenizer, reply["content"], end_of_turn, reply_ids, task,
                                                        None if decision_index is None else decision_index - len(prompt_ids))
    weight = example.get("weight", 1.0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0.0 < float(weight) <= 10.0:
        raise ValueError(f"{example['record_id']}: example weight must be a number in (0, 10]")
    return EncodedExample(
        record_id=example["record_id"],
        weight=float(weight),
        input_ids=prompt_ids + reply_ids,
        labels=[IGNORE_INDEX] * len(prompt_ids) + reply_ids,
        task=task,
        decision=decision,
        decision_index=decision_index,
        legacy_supervised_tokens=legacy_tokens,
        prompt_tokens=len(prompt_ids),
        loss_groups=groups,
    )


def encode_example(tokenizer: ChatTokenizer, example: dict[str, Any], max_seq_len: int, end_of_turn: str, *,
                   region_budget: g1_contract.GenerationBudget | None = None, normalized: bool = False) -> EncodedExample | None:
    """Mask the prompt and retain a complete sequence or refuse it."""
    encoded = encode_target(tokenizer, example, end_of_turn, verify_boundary=region_budget is not None, normalized=normalized)
    if len(encoded.input_ids) > max_seq_len:
        return None
    if encoded.region_first_lengths is not None:
        region, answer = encoded.region_first_lengths
        max_region = region_budget.region_tokens if region_budget else g1_contract.REGION_TOKEN_LIMIT
        max_answer = region_budget.answer_tokens if region_budget else g1_contract.ANSWER_TOKEN_LIMIT
        if region > max_region or answer > max_answer:
            raise ValueError(f"{encoded.record_id}: G1 target needs region {region}/{max_region} and answer {answer}/{max_answer} tokens")
    return encoded


def encode_all(tokenizer: ChatTokenizer, examples: list[dict[str, Any]], max_seq_len: int, end_of_turn: str, *,
               region_budget: g1_contract.GenerationBudget | None = None, normalized: bool = False) -> tuple[list[EncodedExample], list[str]]:
    eot = tokenizer.convert_tokens_to_ids(end_of_turn)
    if eot is None or (isinstance(eot, int) and eot < 0) or isinstance(eot, list):
        raise ValueError(f"end-of-turn marker {end_of_turn!r} is not a single token of this tokenizer")
    kept, dropped = [], []
    for example in examples:
        encoded = encode_example(tokenizer, example, max_seq_len, end_of_turn, region_budget=region_budget, normalized=normalized)
        if encoded is None:
            task = example.get("task", "detection")
            dropped.append(example["record_id"] if task == "detection" else f"{task}:{example['record_id']}")
        else:
            kept.append(encoded)
    return kept, dropped


def region_weight_report(examples: list[EncodedExample], weight: float) -> dict[str, Any]:
    """The decision's normalized coefficient for the same reply with and without the region."""
    from statistics import mean, median

    report = {}
    for label in g1_contract.DECISIONS:
        rows = [e for e in examples if e.decision == label and e.legacy_supervised_tokens is not None]
        if not rows:
            continue
        old = [e.legacy_supervised_tokens for e in rows]
        new = [sum(t != IGNORE_INDEX for t in e.labels) for e in rows]
        report[label] = {
            "examples": len(rows),
            "median_added_supervised_tokens": median(n - o for n, o in zip(new, old)),
            "e2_mean_decision_weight_share": mean(weight / (o - 1 + weight) for o in old),
            "g1_mean_decision_weight_share": mean(weight / (n - 1 + weight) for n in new),
        }
    return report


def pair_batches(examples: list[EncodedExample], epoch: int, seed: int) -> list[list[EncodedExample]]:
    """The per-epoch order of `batches(..., micro_batch_size=1)`, except that the two halves of a vulnerable/fixed
    pair form one micro-batch [finding, no_finding] at the position of whichever half comes first. Used by
    the pairwise ranking objective (Training Optimization v2), which needs both halves in one forward pass."""
    order = [batch[0] for batch in batches(examples, 1, epoch, seed)]
    by_pair: dict[str, dict[str, EncodedExample]] = {}
    for e in order:
        if e.pair_id:
            by_pair.setdefault(e.pair_id, {})[str(e.decision)] = e
    out: list[list[EncodedExample]] = []
    placed: set[str] = set()
    for e in order:
        if not e.pair_id:
            out.append([e])
        elif e.pair_id not in placed:
            placed.add(e.pair_id)
            members = by_pair[e.pair_id]
            out.append([members["finding"], members["no_finding"]])
    return out


def example_windows(micro_batches: list[list[EncodedExample]], examples_per_step: int) -> list[tuple[int, int]]:
    """Optimizer steps as [start, end) ranges of micro-batches holding at least `examples_per_step` examples
    each (a pair is never split; the last window of an epoch may be smaller). With one example per
    micro-batch this is exactly the trainer's grouping of `gradient_accumulation_steps` micro-batches."""
    windows, start, count = [], 0, 0
    for index, batch in enumerate(micro_batches):
        count += len(batch)
        if count >= examples_per_step:
            windows.append((start, index + 1))
            start, count = index + 1, 0
    if start < len(micro_batches):
        windows.append((start, len(micro_batches)))
    return windows


def batches(examples: list[EncodedExample], micro_batch_size: int, epoch: int, seed: int) -> list[list[EncodedExample]]:
    """Deterministic per-epoch shuffle (independent of torch), so a resumed run sees the same order."""
    # a vulnerable record can appear once per task, so the task is part of the key
    order = sorted(examples, key=lambda e: hashlib.sha256(f"{seed}\x00{epoch}\x00{e.task}\x00{e.record_id}".encode()).hexdigest())
    return [order[i : i + micro_batch_size] for i in range(0, len(order), micro_batch_size)]


def pad_batch(batch: list[EncodedExample], pad_id: int) -> dict[str, list[list[int]]]:
    width = max(len(e.input_ids) for e in batch)
    return {
        "input_ids": [e.input_ids + [pad_id] * (width - len(e.input_ids)) for e in batch],
        "labels": [e.labels + [IGNORE_INDEX] * (width - len(e.labels)) for e in batch],
        "attention_mask": [[1] * len(e.input_ids) + [0] * (width - len(e.input_ids)) for e in batch],
    }


__all__ = [
    "GovernanceError",
    "IGNORE_INDEX",
    "PROJECT_ROOT",
    "TrainingData",
    "batches",
    "complete_pairs",
    "example_windows",
    "pair_batches",
    "with_pairs",
    "encode_all",
    "encode_example",
    "load_training_data",
    "pad_batch",
]
