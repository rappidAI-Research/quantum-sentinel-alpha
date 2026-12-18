"""Garden expansion candidate X1 (docs/GARDEN_X1.md).

    python -m sentinel.garden.x1 acquire              fetch the pinned sources into runs/garden_x1/src (network)
    python -m sentinel.garden.x1 build [--replace]    vulndb evidence + SVEN review area; commit the records in data/garden/x1
    python -m sentinel.garden.x1 verify               recompute and compare byte for byte with the committed records
    python -m sentinel.garden.x1 symbol-review        write data/garden/v82/symbol_review.json (input of curation r3)

`build` fetches each SVEN pair's upstream commit (train and validation buckets only) into runs/garden_x1/git.
Nothing here is training data: the review manifest's line hashes count as Garden content in sentinel.sft.gates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sentinel.garden.x1 import common, sven, vulndb


def render(root: Path, fetch=None) -> dict[str, bytes]:
    blobs = sven.build(root, fetch)
    blobs["vulndb_evidence.json"] = common.dump(vulndb.evidence(root))
    return blobs


COMMITTED = ("vulndb_evidence.json", "sven_review.json", "review_manifest.json")


def main(argv: list[str] | None = None, fetch=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.x1")
    parser.add_argument("command", choices=("acquire", "build", "verify", "symbol-review"))
    parser.add_argument("--replace", action="store_true", help="build: replace differing committed records")
    parser.add_argument("--root", type=Path, default=None, help=argparse.SUPPRESS)  # tests
    args = parser.parse_args(argv)
    root = args.root or common.project_root()
    try:
        if args.command == "acquire":
            for name in common.PINS:
                print(f"{name}: {common.acquire(root, name)} at {common.PINS[name][1]}")
            return 0
        if args.command == "symbol-review":  # the committed input of curation profile r3
            target = root / vulndb.SYMBOL_REVIEW
            target.write_bytes(common.dump(vulndb.symbol_review(root)))
            print(f"symbol review written: {target}")
            return 0
        blobs = render(root, fetch)
    except (common.X1Error, OSError) as exc:
        print(f"garden x1 not built: {exc}", file=sys.stderr)
        return 2
    data = root / common.DATA
    same = all((data / n).is_file() and (data / n).read_bytes() == blobs[n] for n in COMMITTED)
    if args.command == "verify":  # the private review area must match the committed manifest too
        review = root / sven.REVIEW_DIR
        area = all((review / n).is_file() and (review / n).read_bytes() == blobs[n] for n in ("train.jsonl", "validation.jsonl"))
        ok = same and area
        print("garden x1 reproduced byte for byte" if ok else
              ("garden x1 differs from its committed records" if not same else "the review area differs from its manifest"),
              file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1
    if not same and any((data / n).is_file() for n in COMMITTED) and not args.replace:
        print("refused: committed x1 records exist and differ; rebuild with --replace", file=sys.stderr)
        return 1
    data.mkdir(parents=True, exist_ok=True)
    for name in COMMITTED:
        (data / name).write_bytes(blobs[name])
    review = root / sven.REVIEW_DIR
    review.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "validation.jsonl"):
        (review / f".{name}.tmp").write_bytes(blobs[name])
        (review / f".{name}.tmp").replace(review / name)
    print(f"garden x1 written: {data} and {review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
