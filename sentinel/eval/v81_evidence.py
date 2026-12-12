"""Verify archived, code-free test receipts. Never execute submitted code or tests."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from sentinel.eval.v81_repair import ARMS, screen


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid evidence hash")
    return value


def read_bound(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest(expected):
        raise ValueError("evidence checksum mismatch")
    return json.loads(raw)


def evaluate(root: Path, manifest_sha256: str):
    """The reviewer supplies the independently approved digest, never read it from the bundle."""
    manifest = read_bound(root / "manifest.json", manifest_sha256)
    if set(manifest) != {"cases", "retention_sha256"} or len(manifest["cases"]) != 92:
        raise ValueError("need a complete matched archive")
    retention = read_bound(root / "retention.json", manifest["retention_sha256"])
    cases = []
    for cid, spec in manifest["cases"].items():
        if not cid or set(spec) != {"suite", "environment", "receipts"}:
            raise ValueError("invalid case binding")
        receipts = spec["receipts"]
        if set(receipts) != {"original", "corrected", *ARMS}:
            raise ValueError("missing receipts")
        case = {"id": cid}
        for role, sha in receipts.items():
            row = read_bound(root / f"{digest(sha)}.json", sha)
            if (set(row) != {"case", "role", "suite", "environment", "artifact", "log",
                             "applies", "syntax", "functional", "property"}
                    or row["case"] != cid or row["role"] != role
                    or any(row[k] != digest(spec[k]) for k in ("suite", "environment"))
                    or any(type(row[k]) is not bool for k in ("applies", "syntax"))):
                raise ValueError("unmatched test receipt")
            digest(row["artifact"])
            log = root / f"{digest(row['log'])}.log"
            if not log.stat().st_size or hashlib.sha256(log.read_bytes()).hexdigest() != row["log"]:
                raise ValueError("invalid test log")
            ready = row["applies"] and row["syntax"]
            allowed = ("pass", "fail") if ready else ("blocked",)
            if any(row[k] not in allowed for k in ("functional", "property")):
                raise ValueError("ambiguous test outcome")
            if role in ARMS:
                case[role] = {"applies": row["applies"], "syntax": row["syntax"],
                              "functional": row["functional"] == "pass", "property": row["property"] == "pass"}
            elif (not ready or row["property"] != ("fail" if role == "original" else "pass")
                  or (role == "corrected" and row["functional"] != "pass")):
                raise ValueError("non-discriminating controls")
        cases.append(case)
    return screen({"cases": cases, "retention": retention})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, args.manifest_sha256), indent=2))
