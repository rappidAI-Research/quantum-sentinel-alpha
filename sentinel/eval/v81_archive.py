"""Read-only, aggregate-only inventory of frozen D4 inputs. Never acquire or materialize data."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict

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


class LabelConflict(ValueError):
    """Keep beta() fail-closed while allowing a code-free summary in the audit."""

    def __init__(self, summary):
        super().__init__("conflicting labels for identical prompts")
        self.summary = summary


def _summarize(groups, additions):
    """Count complete groups once. No example, family, source or prompt hashes leave the host."""
    affected = set()
    combinations, origins = Counter(), Counter()
    same_family = records = duplicates = 0
    for group in groups:
        duplicates += len(group) - 1
        decisions = {r["decision"] for r in group}
        if len(decisions) < 2:
            continue
        records += len(group)
        families = {r["family_id"] for r in group}
        affected.update(families)
        same_family += len(families) == 1
        provenance = {"addition" if f in additions else "v8" for f in families}
        origins["mixed" if len(provenance) > 1 else next(iter(provenance))] += 1
        combinations["+".join(sorted(decisions))] += 1
    return {"unique_prompts": len(groups), "repeat_rows": duplicates,
            "conflict_groups": sum(combinations.values()), "conflict_rows": records,
            "affected_families": len(affected), "single_family_conflicts": same_family,
            "by_label_set": dict(combinations), "by_origin": dict(origins)}


def label_audit(parts, additions):
    """Compare exact pre-answer messages with the historical user-content-only check."""
    from sentinel.garden.v8.quality import visible_sha

    by_split = {}
    combined = defaultdict(list)
    for split in ("train", "validation"):
        groups = defaultdict(list)
        legacy = defaultdict(list)
        for row in parts[split]:
            if row["task"] != "detection":
                continue
            key = canonical_sha256(row["messages"][:-1])
            groups[key].append(row)
            combined[key].append(row)
            legacy[visible_sha(row)].append(row)
        counts = _summarize(groups.values(), additions)
        counts["user_content_conflict_groups"] = _summarize(legacy.values(), additions)["conflict_groups"]
        by_split[split] = counts
    shared = [g for g in combined.values() if len({r["split"] for r in g}) > 1]
    return {"by_split": by_split, "cross_split": _summarize(shared, additions),
            "overall": _summarize(combined.values(), additions)}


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
        decisions = Counter(r["decision"] for r in rows if r["task"] == "detection")
        name = f"{split}.jsonl"
        report[split] = {**frozen["files"][name], "bytes": (root / name).stat().st_size,
                         "tasks": dict(Counter(r["task"] for r in rows)), "decisions": dict(decisions)}
    labels = label_audit(parts, set(register["train_new"]))
    for split, counts in labels["by_split"].items():
        report[split]["repeated_detection_prompts"] = counts["repeat_rows"]
    report["label_audit"] = labels
    if labels["overall"]["conflict_groups"]:
        raise LabelConflict(report)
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
    report = {"version": "v81-archive-audit-2", "checks": {}, "blocked": []}
    for name, check in (("metadata", metadata), ("beta", beta), ("repairs", private_repairs),
                        ("calibration", calibration), ("smoke_budget", smoke_budget)):
        try:
            report["checks"][name] = check()
        except LabelConflict as exc:
            report["blocked"].append({"check": name, "error": "LabelConflict", "diagnostics": exc.summary})
        except (Exception, SystemExit) as exc:
            # No exception messages in the export: private data may appear in parse errors.
            issue = {"check": name, "error": type(exc).__name__}
            if isinstance(exc, FileNotFoundError):
                # Enumerate only fixed, expected paths. Never walk the private runs tree.
                expected = {
                    "beta": ("export/train.jsonl", "export/validation.jsonl"),
                    "repairs": ("repair_v1/patches.jsonl",),
                    "calibration": ("cohorts/calibration/labels.jsonl", "cohorts/calibration/inputs/B_context.jsonl"),
                    "smoke_budget": ("smoke/ledgers/combined/budget.json",),
                }
                root = PROJECT_ROOT / "runs/garden_v81"
                issue["missing"] = [f"runs/garden_v81/{p}" for p in expected.get(name, ()) if not (root / p).is_file()]
            report["blocked"].append(issue)
    return report


def summary(result):
    """One terminal-sized report, including the reasons for a nonzero exit."""
    lines = [result["version"], "passed: " + ", ".join(sorted(result["checks"]))]
    for issue in result["blocked"]:
        lines.append(f'blocked: {issue["check"]} ({issue["error"]})')
        lines.extend("  missing: " + path for path in issue.get("missing", ()))
    beta_result = result["checks"].get("beta") or next(
        (i["diagnostics"] for i in result["blocked"] if i["error"] == "LabelConflict"), None)
    if beta_result:
        labels = beta_result["label_audit"]
        for name, counts in [*labels["by_split"].items(), ("cross_split", labels["cross_split"]),
                             ("overall", labels["overall"])]:
            lines.append(f'{name}: conflicts={counts["conflict_groups"]} rows={counts["conflict_rows"]} '
                         f'families={counts["affected_families"]} single_family={counts["single_family_conflicts"]}')
            if "user_content_conflict_groups" in counts:
                lines.append(f'  user-content conflicts={counts["user_content_conflict_groups"]}')
            if counts["conflict_groups"]:
                lines.append("  origins: " + json.dumps(counts["by_origin"], sort_keys=True))
                lines.append("  labels: " + json.dumps(counts["by_label_set"], sort_keys=True))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="print a short aggregate report instead of JSON")
    args = parser.parse_args()
    result = audit()
    print(summary(result) if args.summary else json.dumps(result, indent=2, sort_keys=True))
    sys.exit(1 if result["blocked"] else 0)
