"""Dataset management and integrity verification for SFT.

A dataset is two JSONL files (train, validation) described by a committed manifest
``{"files": {name: {"sha256", "records"}}, "records": {record_id: sha256 of the JSONL line}}``
(the format of the Garden exports). Loading verifies every file and every line against it, so the
training data is exactly what the manifest froze. Nothing is relabelled or rewritten:

- **Exclusions** are applied in memory. An exclusion file names one-based physical lines of the train
  file and is bound to its own pinned digest and to the train file's digest
  (`data/garden/v81/quarantine_v1.json` is such a file). The original files stay unchanged.
- **Integrity checks** fail closed: duplicate record ids, a label that disagrees with the reply, identical
  prompts with different labels (within or across splits), identical prompts in train and validation,
  and groups (families) in both splits. Exact repeats with the same label and the label balance are
  reported, not changed.
- The **binding** hash covers the manifest, the exclusion file, the data settings and the ordered hashes
  of every kept record. Checkpoints and reports carry it; a resume with other data is refused.

**Task contracts.** A single-task (or task-less) configuration trains every kept record under the `detection`
contract, as before: the reply starts with `{"decision": "<label>"`. A multi-task configuration (`data.task` a
list) adds the `semantic` contract of the Garden v8 analysis records:
- the reply is one JSON object with exactly `SEMANTIC_KEYS`; its `decision` is the label, and `cwe` is null
  unless the decision is `finding`;
- every semantic record has a kept detection twin (its record id without `:semantic`) in the same split and
  group, with the same label and, for a finding, the same CWE. A semantic record whose twin was excluded is
  therefore refused, never trained.

and the `patch` contract of E2's repair task (sentinel.eval.patch, prompt `sentinel-patch-v1`):
- the system prompt is E2's patch prompt; the reply is one unified diff for the file shown, inside the excerpt's
  line numbers, that applies strictly to the excerpt (sentinel.garden.quality.apply_unified_patch);
- every patch record has a kept `finding` detection twin (its record id without `:patch`) in the same split and
  group, whose CWE and lines are the ones the patch prompt names. Its label is that twin's (`finding`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sentinel import strict_json
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.sft.config import SFTConfig
from sentinel.train.config import PROJECT_ROOT
from sentinel.train.data import DECISION_PREFIX

VERSION = "sft-dataset-1"
ROLES = ("system", "user", "assistant")
SEMANTIC_SUFFIX = ":semantic"
PATCH_SUFFIX = ":patch"
SEMANTIC_KEYS = ("security_property", "inputs", "data_flow", "conditions", "safeguards_observed",
                 "safeguards_missing", "decision", "cwe", "locations", "uncertainty")


class DataIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class Example:
    record_id: str
    messages: list[dict[str, str]]  # prompt messages + the assistant reply
    label: str
    group: str
    line: int                       # one-based physical line in its file
    record_sha256: str              # the manifest's hash of that line
    task: str = "detection"         # the contract: "detection" or "semantic"

    def as_training_example(self) -> dict[str, Any]:
        # "detection" makes the encoder locate the decision token after `{"decision": "` (sentinel.train.data);
        # a semantic example is plain next-token supervision of its analysis object
        return {"record_id": self.record_id, "task": self.task, "messages": self.messages, "weight": 1.0}


@dataclass(frozen=True)
class Dataset:
    train: list[Example]
    validation: list[Example]
    manifest_sha256: str
    exclusions_sha256: str | None
    excluded_lines: tuple[int, ...]
    binding_sha256: str
    train_identity_sha256: str      # canonical hash of the kept train record hashes in physical order
    report: dict[str, Any]
    task_identities: dict[str, str] | None = None  # the same hash per task (multi-task; the quarantine audits)

    def identity(self, task: str) -> str:
        return (self.task_identities or {}).get(task, self.train_identity_sha256)


def _resolve(path: str, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_split(directory: Path, name: str, manifest: dict[str, Any]) -> list[tuple[int, dict[str, Any], str]]:
    meta = manifest["files"].get(name)
    if meta is None:
        raise DataIntegrityError(f"{name} is not described by the manifest")
    path = directory / name
    if not path.is_file():
        raise DataIntegrityError(f"{path} is not materialized")
    raw = path.read_bytes()
    if _sha(raw) != meta["sha256"]:
        raise DataIntegrityError(f"{name} differs from the manifest (file SHA-256)")
    try:
        lines = raw.decode("utf-8").split("\n")
    except UnicodeDecodeError as exc:
        raise DataIntegrityError(f"{name} is not valid UTF-8 (byte {exc.start})") from exc
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != meta["records"]:
        raise DataIntegrityError(f"{name}: {len(lines)} lines, the manifest says {meta['records']}")
    rows = []
    for number, line in enumerate(lines, 1):
        try:
            record = strict_json.loads(line)
        except ValueError as exc:
            raise DataIntegrityError(f"{name}:{number} is not strict JSON ({exc})") from exc
        digest = _sha(line.encode("utf-8"))
        if not isinstance(record, dict) or not isinstance(record.get("record_id"), str) or not record["record_id"]:
            raise DataIntegrityError(f"{name}:{number} is not a record with a string record_id")
        if manifest["records"].get(record["record_id"]) != digest:
            raise DataIntegrityError(f"{name}:{number} differs from its manifest record hash")
        rows.append((number, record, digest))
    return rows


def _exclusions(config: SFTConfig, root: Path, train_sha256: str) -> tuple[set[int], str | None]:
    d = config.data
    if d.exclusions is None:
        return set(), None
    raw = _resolve(d.exclusions, root).read_bytes()
    if _sha(raw) != d.exclusions_sha256:
        raise DataIntegrityError("the exclusion file differs from its pinned digest")
    try:
        doc = strict_json.loads(raw)
    except ValueError as exc:
        raise DataIntegrityError(f"the exclusion file is not strict JSON ({exc})") from exc
    if doc.get("train_sha256") != train_sha256:  # required: lines mean nothing without their file
        raise DataIntegrityError("the exclusion file is not bound to this train file (train_sha256)")
    lines = doc.get("lines")
    if lines is None and "expected_groups" in doc:  # the Beta-2 quarantine format: groups of physical lines
        lines = [line for group in doc["expected_groups"] for line in group]
    if not isinstance(lines, list) or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in lines):
        raise DataIntegrityError("the exclusion file must list one-based train lines (`lines` or `expected_groups`)")
    if len(set(lines)) != len(lines):
        raise DataIntegrityError("the exclusion file lists a line twice")
    return set(lines), _sha(raw)


def _example(config: SFTConfig, number: int, record: dict[str, Any], digest: str, split: str) -> Example:
    d = config.data
    multi = isinstance(d.task, tuple)
    task = record.get("task") if multi else "detection"
    reply_source = config.reply_source(task) if multi else d.reply
    rid = record.get("record_id")
    messages = record.get("messages")
    if (not isinstance(messages, list) or len(messages) < 2
            or not all(isinstance(m, dict) and set(m) == {"role", "content"} and m["role"] in ROLES
                       and isinstance(m["content"], str) for m in messages)):
        raise DataIntegrityError(f"{split}:{number} ({rid}): messages must be {{role, content}} objects "
                                 f"with roles {ROLES} and text content")
    if messages[-1]["role"] != "assistant" or any(m["role"] == "assistant" for m in messages[:-1]):
        raise DataIntegrityError(f"{split}:{number} ({rid}): exactly the last message must be the assistant reply")
    if any(m["role"] == "system" for m in messages[1:]):
        raise DataIntegrityError(f"{split}:{number} ({rid}): a system message may only come first")
    if reply_source != "messages":
        reply = record.get(reply_source)
        if not isinstance(reply, str):
            raise DataIntegrityError(f"{split}:{number} ({rid}): reply field {reply_source!r} is not text")
        messages = [*messages[:-1], {"role": "assistant", "content": reply}]
    if task == "semantic":
        return _semantic_example(config, number, record, digest, split, messages)
    if task == "patch":
        return _patch_example(config, number, record, digest, split, messages)
    label, group = record.get(d.label_field), record.get(d.group_field)
    if label not in config.labels:
        raise DataIntegrityError(f"{split}:{number} ({rid}): label {label!r} is not one of {config.labels}")
    if not isinstance(group, str) or not group:
        raise DataIntegrityError(f"{split}:{number} ({rid}): missing group field {d.group_field!r}")
    content = messages[-1]["content"]
    try:
        # strict: a second "decision" key would make the label disagree with the supervised first token
        stated = strict_json.loads(content).get("decision") if content.startswith(DECISION_PREFIX) else None
    except (ValueError, AttributeError):
        stated = None
    if stated != label:
        raise DataIntegrityError(f"{split}:{number} ({rid}): the reply does not state the record's label first")
    return Example(record_id=rid, messages=[dict(m) for m in messages], label=label, group=group, line=number,
                   record_sha256=digest)


def _semantic_example(config: SFTConfig, number: int, record: dict[str, Any], digest: str, split: str,
                      messages: list[dict[str, str]]) -> Example:
    rid, group = record.get("record_id"), record.get(config.data.group_field)
    where = f"{split}:{number} ({rid})"
    if not rid.endswith(SEMANTIC_SUFFIX):
        raise DataIntegrityError(f"{where}: a semantic record id ends with {SEMANTIC_SUFFIX!r}")
    try:
        body = strict_json.loads(messages[-1]["content"])
    except ValueError:
        body = None
    if not isinstance(body, dict) or tuple(body) != SEMANTIC_KEYS:
        raise DataIntegrityError(f"{where}: the semantic reply must be one JSON object with the keys {SEMANTIC_KEYS}")
    label = body["decision"]
    if label not in config.labels:
        raise DataIntegrityError(f"{where}: semantic decision {label!r} is not one of {config.labels}")
    if (body["cwe"] is None) != (label != config.evaluation.positive):
        raise DataIntegrityError(f"{where}: a semantic cwe is given exactly for a {config.evaluation.positive!r}")
    if not isinstance(group, str) or not group:
        raise DataIntegrityError(f"{where}: missing group field {config.data.group_field!r}")
    return Example(record_id=rid, messages=[dict(m) for m in messages], label=label, group=group, line=number,
                   record_sha256=digest, task="semantic")


_PATCH_FINDING = re.compile(r"^Vulnerability: (\S+) at lines (\d+)-(\d+)$", re.M)


def _patch_parts(messages: list[dict[str, str]]) -> tuple[str, str, tuple[str, int, int]] | None:
    """(file, excerpt, (cwe, start, end)) of an E2 patch prompt, or None when it is not one."""
    from sentinel.eval.patch import PATCH_SYSTEM_PROMPT

    user = messages[-2]["content"] if len(messages) >= 2 else ""
    file = re.search(r"^File: (.*)$", user, re.M)
    finding = _PATCH_FINDING.search(user)
    if messages[0] != {"role": "system", "content": PATCH_SYSTEM_PROMPT} or not file or not finding or "\n\nCode:\n" not in user:
        return None
    numbered = user.split("\n\nCode:\n", 1)[1]
    code = "\n".join(re.sub(r"^\s*\d+ \| ?", "", line, count=1) for line in numbered.split("\n"))
    return file.group(1), code, (finding.group(1), int(finding.group(2)), int(finding.group(3)))


def _patch_example(config: SFTConfig, number: int, record: dict[str, Any], digest: str, split: str,
                   messages: list[dict[str, str]]) -> Example:
    from sentinel.eval.patch import PatchError, check_coordinates, parse_patch
    from sentinel.garden.quality import apply_unified_patch

    rid, group = record.get("record_id"), record.get(config.data.group_field)
    where = f"{split}:{number} ({rid})"
    if not rid.endswith(PATCH_SUFFIX):
        raise DataIntegrityError(f"{where}: a patch record id ends with {PATCH_SUFFIX!r}")
    parts = _patch_parts(messages)
    if parts is None:
        raise DataIntegrityError(f"{where}: the prompt is not E2's patch prompt (sentinel-patch-v1)")
    file, code, _ = parts
    reply = messages[-1]["content"]
    try:
        _, hunks = parse_patch(reply, file)
        check_coordinates(hunks, len(code.split("\n")))
    except PatchError as exc:
        raise DataIntegrityError(f"{where}: the reply is not a patch in the output contract ({exc})") from exc
    if apply_unified_patch(code, reply) is None:
        raise DataIntegrityError(f"{where}: the patch does not apply strictly to the excerpt")
    if not isinstance(group, str) or not group:
        raise DataIntegrityError(f"{where}: missing group field {config.data.group_field!r}")
    return Example(record_id=rid, messages=[dict(m) for m in messages], label=config.evaluation.positive, group=group,
                   line=number, record_sha256=digest, task="patch")


def _check_twins(train: list[Example], validation: list[Example], positive: str) -> dict[str, int]:
    """Every semantic or patch example needs its kept detection twin: same split, group, label and finding CWE
    (a patch also the finding's lines)."""
    detection = {e.record_id: (split, e) for split, rows in (("train", train), ("validation", validation))
                 for e in rows if e.task == "detection"}
    paired = set()
    patched = _check_patch_twins(train, validation, detection, positive)
    for split, rows in (("train", train), ("validation", validation)):
        for e in rows:
            if e.task != "semantic":
                continue
            twin_id = e.record_id[:-len(SEMANTIC_SUFFIX)]
            found = detection.get(twin_id)
            if found is None or found[0] != split:
                raise DataIntegrityError(f"{split} {e.record_id}: its detection twin {twin_id} is not a kept {split} "
                                         "record (an excluded detection record excludes its semantic twin too)")
            twin = found[1]
            twin_cwe = json.loads(twin.messages[-1]["content"]).get("cwe")
            if twin.group != e.group or twin.label != e.label or (
                    e.label == positive and json.loads(e.messages[-1]["content"])["cwe"] != twin_cwe):
                raise DataIntegrityError(f"{split} {e.record_id}: group, decision or CWE differs from its detection twin")
            paired.add(twin_id)
    out = {}
    if any(e.task == "semantic" for e in train + validation):  # unchanged for every semantic configuration
        out.update(semantic_with_twin=len(paired), detection_without_semantic_twin=len(set(detection) - paired))
    if patched is not None:
        out.update(patch_with_twin=len(patched), finding_without_patch_twin=sum(
            1 for rid, (_, e) in detection.items() if e.label == positive and rid not in patched))
    return out


def _check_patch_twins(train: list[Example], validation: list[Example], detection: dict[str, tuple[str, Example]],
                       positive: str) -> set[str] | None:
    """Every patch example repairs a kept finding: same split and group, and the CWE and lines it names are the
    finding's. None when there is no patch example."""
    patches = [(split, e) for split, rows in (("train", train), ("validation", validation)) for e in rows if e.task == "patch"]
    if not patches:
        return None
    paired = set()
    for split, e in patches:
        twin_id = e.record_id[:-len(PATCH_SUFFIX)]
        found = detection.get(twin_id)
        if found is None or found[0] != split or found[1].label != positive:
            raise DataIntegrityError(f"{split} {e.record_id}: its finding twin {twin_id} is not a kept {split} "
                                     f"{positive!r} record (an excluded finding excludes its patch too)")
        target = json.loads(found[1].messages[-1]["content"])
        named = _patch_parts(e.messages)[2]
        if found[1].group != e.group or named != (target.get("cwe"), target.get("start_line"), target.get("end_line")):
            raise DataIntegrityError(f"{split} {e.record_id}: group, CWE or lines differ from its finding twin")
        paired.add(twin_id)
    return paired


def _prompt_key(example: Example) -> str:
    return canonical_sha256(example.messages[:-1])


def integrity_report(train: list[Example], validation: list[Example], positive: str = "finding") -> dict[str, Any]:
    """Fail-closed checks over the kept examples; returns the descriptive part of the report."""
    ids = Counter(e.record_id for e in train + validation)
    duplicates = sorted(i for i, n in ids.items() if n > 1)
    if duplicates:
        raise DataIntegrityError(f"duplicate record ids: {duplicates[:3]}")
    labels_by_prompt: dict[str, set[str]] = defaultdict(set)
    splits_by_prompt: dict[str, set[str]] = defaultdict(set)
    for split, rows in (("train", train), ("validation", validation)):
        for e in rows:
            key = _prompt_key(e)
            labels_by_prompt[key].add(e.label)
            splits_by_prompt[key].add(split)
    conflicts = sum(len(v) > 1 for v in labels_by_prompt.values())
    if conflicts:
        raise DataIntegrityError(f"{conflicts} identical prompts carry different labels (apply a reviewed exclusion)")
    shared = sum(len(v) > 1 for v in splits_by_prompt.values())
    if shared:
        raise DataIntegrityError(f"{shared} prompts occur in both train and validation")
    overlap = {e.group for e in train} & {e.group for e in validation}
    if overlap:
        raise DataIntegrityError(f"{len(overlap)} groups occur in both splits, e.g. {sorted(overlap)[:3]}")
    repeats = Counter(_prompt_key(e) for e in train)
    groups = Counter(e.group for e in train)
    out = {
        "examples": {"train": len(train), "validation": len(validation)},
        "labels": {"train": dict(sorted(Counter(e.label for e in train).items())),
                   "validation": dict(sorted(Counter(e.label for e in validation).items()))},
        "groups": {"train": len(groups), "validation": len({e.group for e in validation})},
        "largest_train_group_share": round(max(groups.values()) / len(train), 4) if train else None,
        "train_exact_repeats": sum(n - 1 for n in repeats.values() if n > 1),
        "contradictory_prompts": 0, "prompts_in_both_splits": 0, "groups_in_both_splits": 0,
    }
    if any(e.task != "detection" for e in train + validation):  # multi-task: the composition and twin pairing
        out["tasks"] = {split: {task: {"examples": sum(e.task == task for e in rows),
                                       "labels": dict(sorted(Counter(e.label for e in rows if e.task == task).items()))}
                                for task in sorted({e.task for e in rows})}
                        for split, rows in (("train", train), ("validation", validation))}
        out["twins"] = _check_twins(train, validation, positive)
    return out


def load_dataset(config: SFTConfig, root: Path = PROJECT_ROOT) -> Dataset:
    d = config.data
    manifest_raw = _resolve(d.manifest, root).read_bytes()
    try:
        manifest = strict_json.loads(manifest_raw)
    except ValueError as exc:
        raise DataIntegrityError(f"the manifest is not strict JSON ({exc})") from exc
    if not isinstance(manifest.get("files"), dict) or not isinstance(manifest.get("records"), dict):
        raise DataIntegrityError("manifest needs `files` and `records`")
    directory = _resolve(d.directory, root)
    train_rows = _read_split(directory, d.train_file, manifest)
    validation_rows = _read_split(directory, d.validation_file, manifest)
    train_sha = manifest["files"][d.train_file]["sha256"]
    excluded, exclusions_sha = _exclusions(config, root, train_sha)
    if excluded and max(excluded) > len(train_rows):
        raise DataIntegrityError("an excluded line is beyond the train file")

    def keep(rows, split, skip=frozenset()):
        out, removed = [], Counter()
        for number, record, digest in rows:
            if number in skip:
                removed["excluded"] += 1
                continue
            if d.task is not None and record.get("task") not in config.tasks:
                removed["other_task"] += 1
                continue
            out.append(_example(config, number, record, digest, split))
        return out, removed

    train, removed_train = keep(train_rows, "train", excluded)
    validation, removed_validation = keep(validation_rows, "validation")
    if excluded and removed_train["excluded"] != len(excluded):
        raise DataIntegrityError("not every excluded line was a train line")
    if not train or not validation:
        raise DataIntegrityError("both splits need at least one example")
    report = integrity_report(train, validation, config.evaluation.positive)
    report["removed"] = {"train": dict(removed_train), "validation": dict(removed_validation)}
    identity = canonical_sha256([e.record_sha256 for e in train])
    by_task = ({task: canonical_sha256([e.record_sha256 for e in train if e.task == task]) for task in config.tasks}
               if isinstance(d.task, tuple) else None)
    binding = canonical_sha256({
        "version": VERSION, "manifest_sha256": _sha(manifest_raw), "exclusions_sha256": exclusions_sha,
        "data": asdict(d), "labels": list(config.labels),
        "train": [e.record_sha256 for e in train], "validation": [e.record_sha256 for e in validation]})
    report.update(version=VERSION, manifest_sha256=_sha(manifest_raw), exclusions_sha256=exclusions_sha,
                  excluded_lines=sorted(excluded), binding_sha256=binding, train_identity_sha256=identity)
    if by_task is not None:
        report["train_identity_by_task"] = by_task
    return Dataset(train=train, validation=validation, manifest_sha256=_sha(manifest_raw),
                   exclusions_sha256=exclusions_sha, excluded_lines=tuple(sorted(excluded)),
                   binding_sha256=binding, train_identity_sha256=identity, report=report, task_identities=by_task)
