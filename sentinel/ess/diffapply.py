"""Strict unified-diff application in pure Python (no fuzz, no external process).

Used to rebuild corrected trees from the image's original fix without running anything from the
image. Every hunk must match its context exactly (a whitespace-insensitive retry is recorded);
results are checked against the file hashes recorded during executable verification.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(ValueError):
    pass


@dataclass
class FilePatch:
    old: str | None
    new: str | None
    hunks: list[tuple[int, list[str]]] = field(default_factory=list)
    old_no_eol: bool = False  # "\ No newline at end of file" after a removed or context line
    new_no_eol: bool = False  # ... after an added or context line


def parse(patch: str) -> list[FilePatch]:
    files: list[FilePatch] = []
    lines = patch.split("\n")
    i = 0
    current: FilePatch | None = None
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            current = None
        elif line.startswith("--- "):
            old = line[4:].split("\t")[0].strip()
            new_line = lines[i + 1] if i + 1 < len(lines) else ""
            if not new_line.startswith("+++ "):
                raise PatchError("malformed file header")
            new = new_line[4:].split("\t")[0].strip()
            current = FilePatch(None if old == "/dev/null" else old[2:] if old.startswith("a/") else old,
                                None if new == "/dev/null" else new[2:] if new.startswith("b/") else new)
            files.append(current)
            i += 2
            continue
        elif line.startswith("@@"):
            match = _HUNK.match(line)
            if not match or current is None:
                raise PatchError("hunk outside a file")
            old_start, old_len = int(match.group(1)), int(match.group(2) or "1")
            new_len = int(match.group(4) or "1")
            body, seen_old, seen_new = [], 0, 0
            i += 1
            while i < len(lines) and (seen_old < old_len or seen_new < new_len):
                row = lines[i]
                if row.startswith("\\"):
                    previous = body[-1][0] if body else " "
                    current.old_no_eol |= previous in " -"
                    current.new_no_eol |= previous in " +"
                    i += 1
                    continue
                tag = row[:1] if row else " "
                if tag not in " +-":
                    break
                body.append(tag + row[1:])
                seen_old += tag in " -"
                seen_new += tag in " +"
                i += 1
            current.hunks.append((old_start, body))
            continue
        i += 1
    for fp in files:
        for name in (fp.old, fp.new):
            if name is not None:
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts:
                    raise PatchError(f"unsafe path {name!r}")
    return files


def _apply_text(text: str, hunks: list[tuple[int, list[str]]], *, loose: bool) -> str:
    lines = text.split("\n")
    out: list[str] = []
    cursor = 0
    def same(a: str, b: str) -> bool:
        return a == b or (loose and " ".join(a.split()) == " ".join(b.split()))
    for start, body in hunks:
        old = [row[1:] for row in body if row[0] in " -"]
        new = [row[1:] for row in body if row[0] in " +"]
        anchor = max(start - 1, 0) if old else start
        candidates = [anchor] + [anchor + d for k in range(1, 200) for d in (k, -k)]
        position = next((p for p in candidates if cursor <= p <= len(lines) - len(old)
                         and all(same(lines[p + j], old[j]) for j in range(len(old)))), None)
        if position is None:
            raise PatchError(f"hunk at line {start} does not match")
        out.extend(lines[cursor:position])
        out.extend(new)
        cursor = position + len(old)
    out.extend(lines[cursor:])
    return "\n".join(out)


def apply(patch: str, root: Path, include=None) -> dict[str, str]:
    """Apply in place under `root`; returns {path: "modified"|"created"|"deleted"|"modified_loose"|"skipped"}.

    `include(path)` restricts application to the files a tree holds (e.g. extracted source files).
    """
    result = {}
    for fp in parse(patch):
        name = fp.new or fp.old
        if include is not None and not include(name):
            result[name] = "skipped"
            continue
        if fp.new is None:
            target = root / fp.old
            if target.exists():
                target.unlink()
            result[fp.old] = "deleted"
            continue
        source = root / (fp.old or fp.new)
        text = source.read_text(encoding="utf-8", errors="surrogateescape") if fp.old and source.exists() else ""
        if fp.old and not source.exists():
            raise PatchError(f"{fp.old} is missing")
        try:
            updated, state = _apply_text(text, fp.hunks, loose=False), "modified" if fp.old else "created"
        except PatchError:
            updated, state = _apply_text(text, fp.hunks, loose=True), "modified_loose"
        # end-of-file newline: text.split keeps a final "" element when the file ends with a newline
        if fp.old_no_eol and not fp.new_no_eol and not updated.endswith("\n"):
            updated += "\n"
        elif fp.new_no_eol and not fp.old_no_eol and updated.endswith("\n"):
            updated = updated[:-1]
        target = root / fp.new
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(updated, encoding="utf-8", errors="surrogateescape")
        if fp.old and fp.old != fp.new and source.exists():
            source.unlink()
        result[fp.new] = state
    return result
