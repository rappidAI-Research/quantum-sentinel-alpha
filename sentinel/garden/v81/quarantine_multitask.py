"""Read-only audit of the proposed multi-task quarantine extension (data/garden/v81/quarantine_v1_multitask.json).

Quarantine v1 (owner-approved, detection only) excludes six detection rows: three groups of identical inputs with
contradictory decisions. Their semantic siblings (record id + ":semantic") carry the same contradiction and are
exactly the three semantic conflict groups the v1 audit counts outside its scope. The extension excludes them too,
with the same rule. It is a proposal: it never issues an approval and never rewrites the export.

The audit verifies, against the private export, that:
- the file is bound to quarantine v1, the frozen Beta-2 manifest and the train file;
- its groups are exactly v1's groups plus the lines of their semantic siblings, pair for pair;
- after the exclusion no detection or semantic conflict remains, within train or across splits.

It returns the identities of the kept rows per task, which the SFT gate compares with the training data.

    CUDA_VISIBLE_DEVICES="" python -B -m sentinel.garden.v81.quarantine_multitask
"""
import json
from collections import defaultdict

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.garden.v8.quality import visible_sha
from sentinel.garden.v81 import membership, quarantine

PIN = "0db97354502574c83bd7a880895f957fb1294f1557728afb9bb32a40b6333b19"
SUFFIX = ":semantic"


def policy():
    doc = json.loads(membership.checked(quarantine.DATA / "quarantine_v1_multitask.json", PIN))
    base, frozen = quarantine.policy()
    if (doc["base_policy_sha256"] != quarantine.PIN or doc["export_manifest_sha256"] != membership.BETA2
            or doc["train_sha256"] != base["train_sha256"] or doc["training_approved"] is not False):
        raise ValueError("multi-task quarantine source mismatch")
    if doc["expected_groups"][:len(base["expected_groups"])] != base["expected_groups"]:
        raise ValueError("the extension must keep quarantine v1's groups unchanged and first")
    return doc, base, frozen


def _semantic_conflicts(indexed):
    keys = (lambda r: canonical_sha256(r["messages"][:-1]), visible_sha)
    found = set()
    for key in keys:
        groups = defaultdict(list)
        for position, row in indexed:
            groups[key(row)].append((position, json.loads(row["messages"][-1]["content"])["decision"]))
        found |= {tuple(p for p, _ in g) for g in groups.values() if len({d for _, d in g}) > 1}
    return found


def _audit(parts, doc, base, hashes, detection):
    train = parts["train"]
    position = {r["record_id"]: i for i, r in enumerate(train, 1)}
    v1 = [tuple(g) for g in base["expected_groups"]]
    siblings = [tuple(position.get(train[n - 1]["record_id"] + SUFFIX) for n in g) for g in v1]
    if [tuple(g) for g in doc["expected_groups"]] != v1 + siblings:
        raise ValueError("the extension's groups are not exactly quarantine v1 plus its semantic siblings")
    excluded = {n for g in doc["expected_groups"] for n in g}
    if any(train[n - 1]["task"] != "semantic" for g in siblings for n in g):
        raise ValueError("a sibling line is not a semantic record")
    semantic_train = [(i, r) for i, r in enumerate(train, 1) if r["task"] == "semantic"]
    original = semantic_train + [(-i, r) for i, r in enumerate(parts["validation"], 1) if r["task"] == "semantic"]
    if _semantic_conflicts(original) != set(siblings):
        raise ValueError("the semantic conflict groups are not exactly the siblings")
    kept = [(i, r) for i, r in semantic_train if i not in excluded]
    validation = [(-i, r) for i, r in enumerate(parts["validation"], 1) if r["task"] == "semantic"]
    if _semantic_conflicts(kept + validation):
        raise ValueError("residual semantic conflict after the extension")
    return {"version": doc["version"], "policy_sha256": PIN, "base_policy_sha256": quarantine.PIN,
            "training_approved": False, "excluded": len(excluded),
            "remaining_detection": detection["remaining_detection"],
            "remaining_detection_sha256": detection["remaining_detection_sha256"],
            "remaining_semantic": len(kept), "remaining_semantic_conflicts": 0,
            "remaining_semantic_sha256": canonical_sha256([hashes[r["record_id"]] for _, r in kept]),
            "validation_semantic": len(validation)}


def audit():
    from sentinel.train.garden_v8 import load_export

    doc, base, frozen = policy()
    detection = quarantine.audit()  # the approved v1 audit, unchanged
    root = quarantine.PROJECT_ROOT / "runs/garden_v81/export"
    export = load_export(root, quarantine.DATA / "export_manifest.json")
    if export["manifest_sha256"] != membership.BETA2:
        raise ValueError("unexpected export")
    return _audit(export["splits"], doc, base, frozen["records"], detection)


if __name__ == "__main__":
    try:
        print(json.dumps(audit(), sort_keys=True))
    except Exception as exc:
        raise SystemExit(f"multi-task quarantine verification blocked ({type(exc).__name__}: {exc})") from None
