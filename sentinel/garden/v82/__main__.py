"""CLI of the v8.2 integrity build (CPU, read-only on every input).

    python -m sentinel.garden.v82 build    derive the outputs and write data/garden/v82/ (never touches v8.1 files)
    python -m sentinel.garden.v82 verify   derive them again and compare byte for byte with the committed outputs
    python -m sentinel.garden.v82 summary  the committed accounting and the failed checks

Both `build` and `verify` need the private Beta-2 export under runs/garden_v81/export (its file hashes must match
the committed v8.1 manifest). `verify` exits 1 on any difference and names the differing files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from sentinel.garden.v82 import VERSION, inputs, integrity

OUTPUT_DIR = "data/garden/v82"
FILES = ("ledger.jsonl", "audit.json", "accounting.json", "exclusions.json", "comparison.json")


def _json(value: Any) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def render(paths: inputs.Paths = inputs.Paths()) -> dict[str, bytes]:
    """Every output file's bytes, deterministically (no time stamps, sorted keys, fixed seeds)."""
    loaded = inputs.load(paths)
    result = integrity.analyse(loaded)
    blobs = {"ledger.jsonl": b"".join((json.dumps(e, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                                       for e in result["ledger"]),
             **{f"{name}.json": _json(result[name]) for name in ("audit", "accounting", "exclusions", "comparison")}}
    blobs["manifest.json"] = _json({
        "version": VERSION, "derived_from_export_manifest_sha256": loaded.manifest_sha256,
        "export_files_sha256": {name: meta["sha256"] for name, meta in loaded.files.items()},
        "inputs_sha256": dict(sorted(loaded.digests.items())),
        "outputs_sha256": {name: hashlib.sha256(blobs[name]).hexdigest() for name in FILES}})
    return blobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v82")
    parser.add_argument("command", choices=("build", "verify", "summary"))
    parser.add_argument("--root", type=Path, default=None, help=argparse.SUPPRESS)  # tests
    args = parser.parse_args(argv)
    paths = inputs.Paths() if args.root is None else inputs.Paths(root=args.root)
    out = paths.path(OUTPUT_DIR)
    if args.command == "summary":
        accounting = json.loads((out / "accounting.json").read_text(encoding="utf-8"))
        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        print(json.dumps({"failed_checks": audit["failed"], "warnings": audit.get("warnings", []),
                          "accounting": accounting}, indent=1, sort_keys=True))
        return 0
    try:
        blobs = render(paths)
    except inputs.InputError as exc:
        print(f"v8.2 not built: {exc}", file=sys.stderr)
        return 2
    if args.command == "verify":
        differing = [name for name, data in blobs.items()
                     if not (out / name).is_file() or (out / name).read_bytes() != data]
        if differing:
            print(f"v8.2 differs from the committed outputs: {', '.join(differing)}", file=sys.stderr)
            return 1
        print(f"v8.2 reproduced byte for byte ({len(blobs)} files)")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for name, data in blobs.items():
        tmp = out / f".{name}.tmp"
        tmp.write_bytes(data)
        tmp.replace(out / name)
    audit = json.loads(blobs["audit.json"])
    print(f"v8.2 written to {out}: {len(blobs)} files; failed checks: {', '.join(audit['failed']) or 'none'}; "
          f"warnings: {', '.join(audit['warnings']) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
