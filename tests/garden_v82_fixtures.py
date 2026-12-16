"""A harmless synthetic stand-in for every input of the Garden v8.2 integrity build (sentinel.garden.v82.inputs.Paths).

Families are tiny colour-function "advisories" in made-up repositories; the layout and record contract are those of
the real Beta-2 export, so the same loader and analysis run on them. `make_root` writes everything under a
temporary root; tests change single records or registers to inject one defect at a time.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

SYSTEM = "You review code. Reply with one JSON object."
SEMANTIC_SYSTEM = "Analyse the code. Reply with one JSON object."
DECISION = {"vulnerable": "finding", "corrected": "no_finding", "insufficient": "abstain"}
OWNER_NAME = "Example Owner Name"  # must never reach an output


def code(family: str, variant: str) -> str:
    body = {"vulnerable": f"    return colour_of({family!r} + name)",
            "corrected": f"    return colour_of({family!r} + clean(name))",
            "insufficient": f"    return pick_colour({family!r}, name)"}[variant]
    return f"def paint_{family.replace('-', '_')}(name):\n{body}"


def prompt(file: str, text: str, condition: str) -> str:
    context = "Context: // constant: PALETTE\n1 | PALETTE = ['red']\n\n" if condition == "B_context" else ""
    numbered = "\n".join(f"{i:2d} | {line}" for i, line in enumerate(text.split("\n"), 1))
    return f"Language: Python\nFile: {file}\n{context}Code:\n{numbered}"


def records(family: str, split: str, tier: str = "B", variants=("vulnerable", "corrected"), code_of=code,
            file: str | None = None) -> list[dict[str, Any]]:
    out = []
    for variant in variants:
        decision = DECISION[variant]
        target = json.dumps({"decision": decision, **({"cwe": "CWE-0"} if decision == "finding" else {}),
                             "evidence": "synthetic"})
        for condition in ("A_isolated", "B_context"):
            user = prompt(file or f"{family}.py", code_of(family, variant), condition)
            rid = f"{family}:{variant}:{condition}"
            out.append({"record_id": rid, "family_id": family, "pair_id": f"{family}:{condition}" if variant != "insufficient" else None,
                        "task": "detection", "tier": tier, "split": split, "language": "python", "variant": variant,
                        "decision": decision, "weight": 1.0, "source": "garden-approved-pypi", "control_target": target,
                        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                                     {"role": "assistant", "content": target}]})
            body = {"security_property": "colour names are cleaned", "inputs": ["name"], "data_flow": [], "conditions": [],
                    "safeguards_observed": [], "safeguards_missing": [], "decision": decision,
                    "cwe": "CWE-0" if decision == "finding" else None, "locations": [], "uncertainty": ["synthetic"]}
            out.append({"record_id": rid + ":semantic", "family_id": family, "pair_id": None, "task": "semantic",
                        "tier": tier, "split": split, "language": "python", "variant": variant, "decision": None,
                        "weight": 1.0, "source": "garden-approved-pypi", "control_target": None,
                        "messages": [{"role": "system", "content": SEMANTIC_SYSTEM}, {"role": "user", "content": user},
                                     {"role": "assistant", "content": json.dumps(body)}]})
    return out


def v8_family(family: str, split: str, repository: str, tier: str = "B", status: str = "no_regression_test",
              reason: str | None = None, pool: str = "approved") -> dict[str, Any]:
    return {"family_id": family, "split": split, "source": "garden-approved-pypi", "repository_key": repository,
            "language": "python", "tier": tier, "basis": {"A": "upstream_regression_test", "B": "deterministic_mechanism",
                                                         "C": "advisory_localized_fix"}[tier],
            "primary_cwe": "CWE-0", "advisories": [f"GHSA-{family}"], "cves": [f"CVE-{family}"],
            "fix_commits": [hashlib.sha1(family.encode()).hexdigest()],
            "verification": {"status": status, **({"reason": reason} if reason else {})},
            "verification_kind": "upstream_regression_test",
            "rights": {"pool": pool, "license": "MIT", "reviewer": OWNER_NAME}}


def default_layout() -> dict[str, Any]:
    """Three train families (one Tier A, one Tier B, one new v8.1 Tier C), one validation family."""
    return {
        "train": records("gv8-a", "train", "A") + records("gv8-b", "train", "B", ("vulnerable", "corrected", "insufficient"))
                 + records("gv81-c", "train", "C"),
        "validation": records("gv8-v", "validation", "B"),
        "v8_families": [v8_family("gv8-a", "train", "org/alpha", "A", "verified_property_difference"),
                        v8_family("gv8-b", "train", "org/beta", "B"),
                        v8_family("gv8-v", "validation", "org/vee", "B")],
        "v81_families": [{"family_id": "gv81-c", "repository_key": "org/gamma", "tier": "C"}],
        "tier_a": [],
        "approvals": ["org/alpha", "org/beta", "org/vee"],
        "approvals_v81": {"org/gamma": "approved_for_training"},
        "eval_families": ["gv8-v"],
        "ai_review": [{"family_id": "gv8-b", "verdict": "ok"}],
        "quarantines": {"quarantine_v1": [], "quarantine_v1_multitask": []},
        "attestations": {},
    }


def _write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))


def make_root(root: Path, layout: dict[str, Any] | None = None, raw_lines: dict[str, list[str]] | None = None) -> Path:
    """Write the inputs under `root`. `raw_lines` replaces a split's lines verbatim (malformed-JSON tests); the
    manifest is computed from whatever lines end up in the files."""
    layout = layout or default_layout()
    manifest: dict[str, Any] = {"version": "sentinel-garden-v81-export-1", "dataset": "synthetic", "files": {}, "records": {}}
    for split in ("train", "validation"):
        lines = (raw_lines or {}).get(split) or [json.dumps(r, sort_keys=True) for r in layout[split]]
        raw = ("\n".join(lines) + "\n").encode("utf-8")
        _write(root / "runs/garden_v81/export" / f"{split}.jsonl", raw)
        manifest["files"][f"{split}.jsonl"] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(lines)}
        for line in lines:
            try:
                rid = json.loads(line)["record_id"]
            except (ValueError, KeyError, TypeError):
                continue
            manifest["records"][rid] = hashlib.sha256(line.encode("utf-8")).hexdigest()
    _write(root / "data/garden/v81/export_manifest.json", json.dumps(manifest, sort_keys=True))
    train_sha = manifest["files"]["train.jsonl"]["sha256"]
    _write(root / "data/garden/v8/families.jsonl", "".join(json.dumps(f) + "\n" for f in layout["v8_families"]))
    _write(root / "data/garden/v8/eval_families.json", json.dumps({"families": layout["eval_families"]}))
    candidates, discovered = [], []
    for f in layout["v81_families"]:
        cid = f"PyPI:GHSA-{f['family_id']}"
        candidates.append({"candidate_id": cid, "family_id": f["family_id"], "status": "accepted", "tier": f["tier"]})
        discovered.append({"candidate_id": cid, "advisory": f"GHSA-{f['family_id']}", "aliases": [f"CVE-{f['family_id']}"],
                           "commits": [hashlib.sha1(f["family_id"].encode()).hexdigest()], "cwes": ["CWE-0"],
                           "ecosystem": "PyPI", "repository_key": f["repository_key"]})
    candidates.append({"candidate_id": "PyPI:GHSA-rejected", "status": "rejected", "stage": "build",
                       "reason": "decisive_change_outside_visible_input"})
    _write(root / "data/garden/v81/intake/second_wave/candidates.json", json.dumps(candidates))
    _write(root / "data/garden/v81/intake/second_wave/discovered.json", json.dumps({"candidates": discovered}))
    _write(root / "data/garden/v81/tier_a.json", json.dumps({"rows": layout["tier_a"]}))

    def approvals(entries):
        return yaml.safe_dump({"repositories": [
            {"repository_key": key, "decision": decision, "license_spdx": "MIT", "license_file_sha256": "0" * 64,
             "terms_status": "approved_for_project", "redistribution_status": "not_redistributed",
             "reviewer": OWNER_NAME, "reviewed_at": "2026-12-11"} for key, decision in entries]})

    _write(root / "data/garden/approvals.yaml", approvals([(k, "approved_for_training") for k in layout["approvals"]]))
    _write(root / "data/garden/v81/approvals_v81.yaml", approvals(sorted(layout["approvals_v81"].items())))
    _write(root / "data/garden/v8/qa/review.jsonl", "".join(json.dumps(
        {**r, "reviewer": "AI-assisted review (Claude); not an independent human review",
         "reviewed_export": {"train_jsonl_sha256": "f" * 64}}) + "\n" for r in layout["ai_review"]))
    _write(root / "data/garden/v81/negatives_summary.json", json.dumps({"items": [{"id": 1}]}))
    for name, groups in layout["quarantines"].items():
        _write(root / f"data/garden/v81/{name}.json", json.dumps({"decision": name, "train_sha256": train_sha,
                                                                     "expected_groups": groups}))
    for name, doc in layout["attestations"].items():
        _write(root / "data/garden/v82/reviews" / name, json.dumps(doc))
    _write(root / "data/garden/seed_v6/manifest.jsonl", "".join(json.dumps(
        {"evaluation_role": role, "governance": {"approval_status": "training_approved"}, "kind": "vulnerable",
         "group_id": f"g{i}", "provenance": {"repository_key": f"org/r{i}"}, "label": {"evidence_source": "advisory_summary"}})
        + "\n" for i, role in enumerate(("training", "training", "final_test"))))
    return root


def line_of(root: Path, record_id: str, split: str = "train") -> int:
    for number, line in enumerate((root / "runs/garden_v81/export" / f"{split}.jsonl").read_text().splitlines(), 1):
        if json.loads(line)["record_id"] == record_id:
            return number
    raise KeyError(record_id)


def record_sha(root: Path, record_id: str, split: str = "train") -> str:
    lines = (root / "runs/garden_v81/export" / f"{split}.jsonl").read_text().splitlines()
    return hashlib.sha256(lines[line_of(root, record_id, split) - 1].encode("utf-8")).hexdigest()
