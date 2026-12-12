"""Verify archived, code-free test receipts. Never execute submitted code or tests."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from sentinel.eval.v81_repair import ARMS, CONTROL, Q1, screen


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid evidence hash")
    return value


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("ambiguous duplicate evidence field")
    return result


def read_regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or linked evidence file")
    return path.read_bytes()


def read_bound(path, expected):
    raw = read_regular(path)
    if hashlib.sha256(raw).hexdigest() != digest(expected):
        raise ValueError("evidence checksum mismatch")
    return json.loads(raw, object_pairs_hook=unique_fields)


def reference_scores():
    """Only the committed v8 stage can supply the two historical comparisons."""
    from sentinel.eval import q
    from sentinel.eval.io import PROJECT_ROOT
    from sentinel.eval.v81_cases import _verified_patches

    stage = q.stage_root("v8")
    frozen = PROJECT_ROOT / "data/garden/v8/results/q_v8.json"
    if json.loads(read_regular(stage / "shareable.json")) != json.loads(frozen.read_bytes()):
        raise ValueError("unexpected historical stage")
    scores = {}
    for arm in (CONTROL, Q1):
        records = _verified_patches(stage / arm / "patch.checkpoint", "v8", arm)
        scores[arm] = {r["case_id"]: (r["score"]["applies"], r["score"]["syntax_ok"]) for r in records}
    if list(scores[CONTROL]) != list(scores[Q1]) or len(scores[Q1]) != 92:
        raise ValueError("historical case list mismatch")
    return scores


def evaluate(root: Path, manifest_sha256: str, *, references=None):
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
        observed = {}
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
            data = read_regular(log)
            if not data or hashlib.sha256(data).hexdigest() != row["log"]:
                raise ValueError("invalid test log")
            ready = row["applies"] and row["syntax"]
            allowed = ("pass", "fail") if ready else ("blocked",)
            if any(row[k] not in allowed for k in ("functional", "property")):
                raise ValueError("ambiguous test outcome")
            if ready:
                outcome = (row["functional"], row["property"])
                if observed.setdefault(row["artifact"], outcome) != outcome:
                    raise ValueError("contradictory results for identical artifact")
            if references is not None and role in (CONTROL, Q1):
                if references[role].get(cid) != (row["applies"], row["syntax"]):
                    raise ValueError("historical case or prerequisite mismatch")
            if role in ARMS:
                case[role] = {"applies": row["applies"], "syntax": row["syntax"],
                              "functional": row["functional"] == "pass", "property": row["property"] == "pass"}
            elif (not ready or row["property"] != ("fail" if role == "original" else "pass")
                  or (role == "corrected" and row["functional"] != "pass")):
                raise ValueError("non-discriminating controls")
        cases.append(case)
    result = screen({"cases": cases, "retention": retention})
    result["historical_prerequisites_checked"] = references is not None
    if references is None:
        result["decision"] = "consistency check only"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, args.manifest_sha256, references=reference_scores()), indent=2))
