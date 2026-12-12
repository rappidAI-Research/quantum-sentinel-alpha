"""Read-only, aggregate-only inventory of frozen D4 inputs. Never acquire or materialize data."""
import hashlib
import json
import math
import sys
from collections import Counter

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.v81 import membership, repair

REPAIR = "d29cfe91a072850c1e5917f3c522feb4cc58288a63a19522c19d4e4c5a78331e"
CALIBRATION = "54416de1264d6123b72d32b94aaaa16166d58f155c094e1c2e475998ba754c87"


def metadata():
    garden = PROJECT_ROOT / "data/garden"
    train = membership.training_index(PROJECT_ROOT)
    repos = set(train.values())
    validation = set(json.loads((garden / "v81/families.json").read_bytes())["validation"])
    held = {r["family_id"]: r["repository_key"].lower() for r in
            map(json.loads, (garden / "v8/families.jsonl").read_bytes().splitlines()) if r["family_id"] in validation}
    if set(held) != validation or repos.intersection(held.values()):
        raise ValueError("validation repository overlap or incomplete inventory")
    membership.checked(repair.INDEX, REPAIR)
    index = repair.verify_index()
    if len(set(index["patch_example_sha256"].values())) != index["eligible"]:
        raise ValueError("duplicate repair record hash")
    return {"beta2": membership.BETA2, "repair_index": REPAIR, "repair_records": index["eligible"],
            "train_repositories": len(repos), "validation_repositories": len(set(held.values())),
            "train_families": len(train), "validation_families": len(held), "repository_overlap": 0}


def verify_patches(path, expected):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.split(b"\n")[:-1]]
    if (not expected or [r["record_id"] for r in rows] != sorted(expected)
            or any(r["task"] != "patch" or canonical_sha256(r) != expected[r["record_id"]] for r in rows)
            or raw != b"".join((json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode() for r in rows)):
        raise ValueError("private repair export differs from the frozen index")
    return {"records": len(rows), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def private_repairs():
    index = json.loads(membership.checked(repair.INDEX, REPAIR))
    return verify_patches(repair.PRIVATE / "patches.jsonl", index["patch_example_sha256"])


def beta():
    from sentinel.train.garden_v8 import load_export
    root = PROJECT_ROOT / "runs/garden_v81/export"
    path = PROJECT_ROOT / "data/garden/v81/export_manifest.json"
    frozen = json.loads(membership.checked(path, membership.BETA2))
    parts = load_export(root, path)["splits"]
    register = json.loads(membership.checked(path.with_name("families.json"), membership.REGISTER))
    report = {}
    for split, rows in parts.items():
        if {r["family_id"] for r in rows} != set(register[split]):
            raise ValueError("family assignment mismatch")
        decisions, prompts = Counter(), {}
        for r in rows:
            if r["task"] == "detection":
                key = canonical_sha256(r["messages"][:-1])
                if prompts.setdefault(key, r["decision"]) != r["decision"]:
                    raise ValueError("conflicting labels for identical prompts")
                decisions[r["decision"]] += 1
        name = f"{split}.jsonl"
        report[split] = {**frozen["files"][name], "bytes": (root / name).stat().st_size,
                         "tasks": dict(Counter(r["task"] for r in rows)), "decisions": dict(decisions),
                         "repeated_detection_prompts": sum(decisions.values()) - len(prompts)}
    return report


def calibration():
    from sentinel.eval import garden_v8_eval as ev
    membership.checked(ev.cohort_manifest("calibration"), CALIBRATION)
    labels = ev.load_cohort_labels("calibration")
    rows = ev.load_cohort_inputs("calibration", "B_context")
    counts = Counter(labels[r["item_id"]]["decision"] for r in rows)
    if counts != {"finding": 22, "no_finding": 22, "abstain": 11}:
        raise ValueError("invalid calibration denominators")
    return {"manifest": CALIBRATION, "counts": dict(counts)}


def ledger(doc, hours):
    def positive(value):
        return type(value) in (float, int) and math.isfinite(value) and value > 0

    if (type(doc["version"]) is not int or doc["version"] != 1 or doc["active"] is not None
            or not positive(doc["hourly_usd"]) or not doc["attempts"] or not positive(hours)):
        raise ValueError("unsettled or invalid smoke budget")
    elapsed = 0
    for attempt in doc["attempts"]:
        duration, limit = attempt["seconds"], attempt["limit_seconds"]
        if (not positive(duration) or not positive(limit) or duration > limit
                or elapsed + limit > hours * 3600 + 1e-6 or not attempt["outcome"]):
            raise ValueError("invalid reservation or accumulated budget")
        elapsed += duration
    return {"attempts": len(doc["attempts"]), "elapsed_seconds": elapsed,
            "estimated_usd": elapsed * doc["hourly_usd"] / 3600, "scope": "historical smoke only"}


def smoke_budget():
    from sentinel.train import v81_smoke
    return ledger(json.loads((v81_smoke.LEDGER / "budget.json").read_bytes()), v81_smoke.COMBINED_HOURS)


def audit():
    report = {"version": "v81-archive-audit-1", "checks": {}, "blocked": []}
    for name, check in (("metadata", metadata), ("beta", beta), ("repairs", private_repairs),
                        ("calibration", calibration), ("smoke_budget", smoke_budget)):
        try:
            report["checks"][name] = check()
        except (Exception, SystemExit) as exc:
            # No exception messages in the export: private data may appear in parse errors.
            report["blocked"].append({"check": name, "error": type(exc).__name__})
    return report


if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(1 if result["blocked"] else 0)
