"""Read-only Beta-2 exclusion audit. Never issue an approval or rewrite the export."""
import json
from collections import Counter, defaultdict

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.v8.quality import visible_sha
from sentinel.garden.v81 import membership

DATA = PROJECT_ROOT / "data/garden/v81"
PIN = "23ddb4f29a88a8c2725bf3612db570fa2480326aa47df4855ba2296d5acceb12"
HOLD = "Beta-2 quarantine v1: original plans include excluded records and cannot authorize a run"


def policy():
    doc = json.loads(membership.checked(DATA / "quarantine_v1.json", PIN))
    frozen = json.loads(membership.checked(DATA / "export_manifest.json", membership.BETA2))
    if (doc["export_manifest_sha256"] != membership.BETA2
            or doc["train_sha256"] != frozen["files"]["train.jsonl"]["sha256"]):
        raise ValueError("quarantine source mismatch")
    return doc, frozen


def _conflicts(indexed, key):
    groups = defaultdict(list)
    for position, row in indexed:
        groups[key(row)].append((position, row["decision"]))
    return {tuple(i for i, _ in group) for group in groups.values() if len({d for _, d in group}) > 1}


def _audit(parts, register, groups, hashes):
    train = parts["train"]
    new = set(register["train_new"])
    expected = {tuple(pair) for pair in groups}
    excluded = {i for pair in expected for i in pair}
    if len(expected) != 3 or len(excluded) != 6 or any(len(pair) != 2 for pair in expected):
        raise ValueError("expected three disjoint pairs")
    detection = {}
    semantic = []
    for split, rows in parts.items():
        if {r["family_id"] for r in rows} != set(register[split]):
            raise ValueError("split membership mismatch")
        twins = {r["record_id"]: r for r in rows if r["task"] == "semantic"}
        detection[split] = [(i, r) for i, r in enumerate(rows, 1) if r["task"] == "detection"]
        for _, row in detection[split]:
            twin = twins.pop(row["record_id"] + ":semantic")
            body = json.loads(twin["messages"][-1]["content"])
            semantic.append((len(semantic), {"messages": twin["messages"], "decision": body["decision"]}))
            target = json.loads(row["messages"][-1]["content"])
            if (twin["family_id"] != row["family_id"] or body["decision"] != row["decision"]
                    or (row["decision"] == "finding" and body["cwe"] != target.get("cwe"))):
                raise ValueError("inconsistent semantic sibling")
        if twins:
            raise ValueError("unmatched semantic sibling")

    keys = (lambda r: canonical_sha256(r["messages"][:-1]), visible_sha)
    # Validate complete groups before removing any member. Negative positions distinguish
    # validation rows from the one-based training positions in the signed-off policy.
    original = detection["train"] + [(-i, r) for i, r in detection["validation"]]
    for key in keys:
        if _conflicts(original, key) != expected:
            raise ValueError("conflict membership mismatch")
    selected = [train[i - 1] for i in sorted(excluded)]
    if (len({r["family_id"] for r in selected}) != 4
            or Counter(r["decision"] for r in selected) != {"finding": 3, "no_finding": 2, "abstain": 1}
            or any({train[i - 1]["family_id"] in new for i in pair} != {False, True} for pair in expected)
            or any("finding" not in {train[i - 1]["decision"] for i in pair} for pair in expected)):
        raise ValueError("unexpected conflict provenance or labels")

    # Preserve the frozen pair graph. The reviewed scope has no ranking or semantic examples.
    kept = [(i, r) for i, r in detection["train"] if i not in excluded]
    for key in keys:
        if _conflicts(kept + detection["validation"], key):
            raise ValueError("residual validation or cross-split conflict")
    broken = {r["pair_id"] for r in selected if r["pair_id"] is not None}
    return {"version": "beta2-quarantine-1", "policy_sha256": PIN, "training_approved": False,
            "excluded": len(selected), "remaining_detection": len(kept),
            "validation_detection": len(detection["validation"]), "remaining_detection_conflicts": 0,
            "semantic_siblings_outside_scope": len(selected),
            "semantic_conflicts_outside_scope": len(_conflicts(semantic, visible_sha)),
            "retained_pair_partners": sum(r["pair_id"] in broken for _, r in kept),
            "excluded_identity_sha256": canonical_sha256([[i, hashes[train[i - 1]["record_id"]]] for i in sorted(excluded)]),
            "remaining_detection_sha256": canonical_sha256([hashes[r["record_id"]] for _, r in kept])}


def audit():
    from sentinel.train.garden_v8 import load_export

    doc, frozen = policy()
    root = PROJECT_ROOT / "runs/garden_v81/export"
    register = json.loads(membership.checked(DATA / "families.json", membership.REGISTER))
    export = load_export(root, DATA / "export_manifest.json")
    if export["manifest_sha256"] != membership.BETA2:
        raise ValueError("unexpected export")
    raw = membership.checked(root / "train.jsonl", doc["train_sha256"])
    if len(raw.splitlines()) != len(export["splits"]["train"]):
        raise ValueError("ambiguous physical lines")
    return _audit(export["splits"], register, doc["expected_groups"], frozen["records"])


if __name__ == "__main__":
    try:
        print(json.dumps(audit(), sort_keys=True))
    except Exception as exc:
        raise SystemExit(f"quarantine verification blocked ({type(exc).__name__})") from None
