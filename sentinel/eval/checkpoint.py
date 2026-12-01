"""Crash-safe incremental checkpoints of an evaluation run (docs/EVAL_INFRASTRUCTURE.md § 2).

A checkpoint is a directory next to the run artifact (`<output>.checkpoint/`):

- `manifest.json`: the compatibility fingerprint (model, revision, adapter weights, case set, prompt, parser,
  scorer, generation and runtime settings, cache mode, library versions, schema versions), the git commit and,
  after the first model load, the execution environment (GPU, CUDA, kernel implementations, effective cache).
  Written once, atomically (temporary file, fsync, rename).
- `cases.jsonl`: one line per COMPLETED case, appended and fsynced before the next case starts. Each line carries
  the case's position, its id, the record the scorer needs and a SHA-256 of that record.
- `sessions.jsonl`: one line per process that worked on the run (start, model load time, cases, tokens, why it
  stopped).

Loading tolerates exactly one kind of damage: a last line cut off by a crash or power loss (it is dropped and the
file truncated to the last complete line; that case is generated again). Anything else (a damaged line before
the last one, a duplicate case id, a case that is not in the case set or not at its position, a record whose
hash does not match) refuses the checkpoint: it is moved aside by the operator, never repaired silently.
A checkpoint made under a different fingerprint is refused with the list of what differs.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CHECKPOINT_VERSION = "1"


class CheckpointError(RuntimeError):
    """Base class: the checkpoint cannot be used as it is."""


class IncompatibleCheckpoint(CheckpointError):
    """The checkpoint was made for another model, case set, prompt or setting."""


class CorruptCheckpoint(CheckpointError):
    """The checkpoint is damaged beyond a cut-off last line."""


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    """Write `text` so that `path` holds either the old or the complete new content, never a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def differences(expected: Any, actual: Any, prefix: str = "") -> list[str]:
    """Dotted paths where two JSON values differ (first 20)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            out += differences(expected.get(key), actual.get(key), f"{prefix}{key}.")
        return out[:20]
    return [] if expected == actual else [f"{prefix.rstrip('.') or '(root)'}: checkpoint {expected!r} vs now {actual!r}"]


class EvalCheckpoint:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.manifest_path = self.directory / "manifest.json"
        self.cases_path = self.directory / "cases.jsonl"
        self.sessions_path = self.directory / "sessions.jsonl"
        self.progress_path = self.directory / "progress.json"
        self.manifest: dict[str, Any] | None = None
        self.dropped_partial_line = False

    # -- opening ---------------------------------------------------------------------------------------------

    def exists(self) -> bool:
        return self.manifest_path.is_file()

    def open(self, fingerprint: dict[str, Any], cases: list[dict[str, Any]], git: dict[str, Any], allow_code_change: bool = False) -> dict[str, dict[str, Any]]:
        """Create the checkpoint, or verify an existing one against `fingerprint` and return its completed records
        (case_id -> record). Raises IncompatibleCheckpoint / CorruptCheckpoint.

        `git` ({"commit", "dirty"}) of this session is appended to the manifest's `code_states` BEFORE any case is
        generated, so the code provenance of every session survives a crash and is aggregated into the artifact."""
        fingerprint_sha = canonical_sha256(fingerprint)
        git_commit = git.get("commit")
        state = {"commit": git_commit, "dirty": git.get("dirty"), "at": datetime.now(timezone.utc).isoformat()}
        if not self.exists():
            if self.directory.exists() and any(self.directory.iterdir()):
                raise CorruptCheckpoint(f"{self.directory} exists but has no manifest.json; move it aside to start a new run")
            self.manifest = {
                "checkpoint_version": CHECKPOINT_VERSION,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "fingerprint_sha256": fingerprint_sha,
                "fingerprint": fingerprint,
                "git_commit": git_commit,
                "code_states": [state],
                "environment": None,
            }
            atomic_write_text(self.manifest_path, json.dumps(self.manifest, indent=2, sort_keys=True) + "\n")
            self.cases_path.touch()
            return {}
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptCheckpoint(f"{self.manifest_path} cannot be read ({exc}); move {self.directory} aside to start a new run") from exc
        if manifest.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise IncompatibleCheckpoint(f"checkpoint version {manifest.get('checkpoint_version')!r}, this code writes {CHECKPOINT_VERSION!r}")
        if manifest.get("fingerprint_sha256") != fingerprint_sha:
            changed = differences(manifest.get("fingerprint"), fingerprint)
            raise IncompatibleCheckpoint(
                f"{self.directory} was made with different settings, so its cases cannot be combined with this run:\n  "
                + "\n  ".join(changed or ["fingerprint hash differs"])
                + f"\nRun with the original settings to resume, or move {self.directory} aside to start over."
            )
        if manifest.get("git_commit") != git_commit and not allow_code_change:
            raise IncompatibleCheckpoint(
                f"{self.directory} was started at commit {manifest.get('git_commit')}, the code is now at {git_commit}. "
                "Resume with the original commit, or pass --allow-code-change-on-resume (the artifact then records it "
                "and is not reportable)."
            )
        self.manifest = manifest
        completed = self._load_cases(cases)
        manifest.setdefault("code_states", [{"commit": manifest.get("git_commit"), "dirty": None, "at": manifest.get("created_at")}])
        manifest["code_states"].append(state)
        atomic_write_text(self.manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return completed

    def code_states(self) -> list[dict[str, Any]]:
        """The git commit and dirty flag of every session that opened this checkpoint (first one first)."""
        return list((self.manifest or {}).get("code_states") or [])

    def inspect_cases(self, cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Read completed rows for a runtime estimate without repairing an interrupted tail."""
        return self._load_cases(cases, repair_tail=False)

    def _load_cases(self, cases: list[dict[str, Any]], repair_tail: bool = True) -> dict[str, dict[str, Any]]:
        position = {case["case_id"]: index for index, case in enumerate(cases)}
        raw = self.cases_path.read_bytes() if self.cases_path.is_file() else b""
        completed: dict[str, dict[str, Any]] = {}
        *complete, tail = raw.split(b"\n")  # every complete line ends with a newline; `tail` is b"" unless cut off
        offset = 0
        for number, line in enumerate(complete, start=1):
            try:
                entry = json.loads(line)
                ok = isinstance(entry, dict) and isinstance(entry.get("record"), dict) and entry.get("sha256") == canonical_sha256(entry["record"])
            except (json.JSONDecodeError, UnicodeDecodeError):
                entry, ok = None, False
            if not ok:
                if number == len(complete) and not tail:
                    tail = line  # the last line is damaged and nothing follows: a cut-off write, dropped below
                    break
                raise CorruptCheckpoint(f"{self.cases_path} line {number} is damaged; move {self.directory} aside to start over")
            assert entry is not None
            case_id = entry.get("case_id")
            record = entry["record"]
            if case_id not in position:
                raise CorruptCheckpoint(f"{self.cases_path} line {number}: case {case_id!r} is not in the case set")
            if entry.get("index") != position[case_id] or record.get("case_id") != case_id:
                raise CorruptCheckpoint(f"{self.cases_path} line {number}: case {case_id!r} is not at its position in the case set")
            if case_id in completed:
                raise CorruptCheckpoint(f"{self.cases_path} line {number}: case {case_id!r} appears twice")
            completed[case_id] = record
            offset += len(line) + 1
        if tail and repair_tail:  # an interrupted append: drop it before the next write
            self._truncate(offset)
            self.dropped_partial_line = True
        return completed

    def _truncate(self, size: int) -> None:
        with self.cases_path.open("r+b") as handle:
            handle.truncate(size)
            handle.flush()
            os.fsync(handle.fileno())

    # -- environment (known after the model is loaded) ------------------------------------------------------

    def check_environment(self, environment: dict[str, Any]) -> None:
        """First session: record the environment. Later sessions: it must be the same (GPU, CUDA, kernels, cache)."""
        assert self.manifest is not None
        recorded = self.manifest.get("environment")
        if recorded is None:
            self.manifest["environment"] = environment
            atomic_write_text(self.manifest_path, json.dumps(self.manifest, indent=2, sort_keys=True) + "\n")
            return
        if recorded != environment:
            raise IncompatibleCheckpoint(
                f"{self.directory} was started in another execution environment:\n  "
                + "\n  ".join(differences(recorded, environment))
                + "\nResume on the original environment, or move the checkpoint aside to start over."
            )

    # -- writing ---------------------------------------------------------------------------------------------

    def append(self, index: int, record: dict[str, Any]) -> None:
        """Persist one completed case before the next one starts (append, flush, fsync)."""
        line = json.dumps(
            {"index": index, "case_id": record["case_id"], "record": record, "sha256": canonical_sha256(record)},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with self.cases_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def append_session(self, session: dict[str, Any]) -> None:
        with self.sessions_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(session, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def sessions(self) -> list[dict[str, Any]]:
        if not self.sessions_path.is_file():
            return []
        out = []
        for line in self.sessions_path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a cut-off session line only loses its statistics
        return out

    def write_progress(self, snapshot: dict[str, Any]) -> None:
        atomic_write_text(self.progress_path, json.dumps(snapshot, indent=1, sort_keys=True) + "\n")

    def remove(self) -> None:
        """After the final artifact is written: the checkpoint is redundant."""
        for path in (self.cases_path, self.sessions_path, self.progress_path, self.manifest_path):
            if path.exists():
                path.unlink()
        try:
            self.directory.rmdir()
        except OSError:
            pass  # something else lives there; leave it
