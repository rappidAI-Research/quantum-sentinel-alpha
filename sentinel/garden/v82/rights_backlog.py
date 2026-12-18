"""The owner's rights backlog of already built, execution-verified Garden v8 families (a decision basis only).

`data/garden/v8/families.jsonl` holds Tier A families from PatchEval whose fix was reproduced in the isolated
verifier but whose repository is not (or not at the used revision) covered by an owner approval
(`rights.pool == "rights_pending"`). Each is classified deterministically against the master identity index
(sentinel.garden.v82.identity_index, every evaluation and cohort bucket):

- `ready_license_sha_repin`: the repository is already approved; only the license file differs at the fix commit.
- `ready_new_repo_owner_review`: no match in any bucket; the repository needs the owner's approval. The record
  names the license file at each fix commit (path, SPDX by detection, SHA-256).
- `validation_only_candidate`: a validation family (it matches its own validation bucket): never training.
- `blocked_eval_or_quarantine_overlap`: any other match, including a *soft* repository overlap with the sealed
  temporal cohort or the temporal quarantine (new intake is held to the stricter rule); locked against C1.

A secondary section lists the Tier B families whose approved repository's license file differs at the used revision,
and a template names every decision the owner would sign (`owner_decision_YYYY-MM-DD.json`). Nothing here changes
an approval file: data/garden/approvals*.yaml are read only.

    python -m sentinel.garden.v82.rights_backlog build [--out data/garden/v82/rights_backlog_v1.json]
    python -m sentinel.garden.v82.rights_backlog verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

VERSION = "garden-v82-rights-backlog-1"
OUTPUT = "data/garden/v82/rights_backlog_v1.json"
TEMPLATE = "data/garden/v82/owner_decision_template_rights_backlog_v1.json"
REGISTER = "data/garden/v8/families.jsonl"
VALIDATION_BUCKETS = frozenset({"v8_validation", "patcheval_holdout_or_validation", "v81_validation"})
CLASSES = ("ready_license_sha_repin", "ready_new_repo_owner_review", "validation_only_candidate",
           "blocked_eval_or_quarantine_overlap")


def _register(root: Path) -> list[dict[str, Any]]:
    with open(root / REGISTER, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def identity(family: dict[str, Any]) -> dict[str, Any]:
    return {"repository": family["repository_key"],
            "advisories": sorted({*(family.get("advisories") or []), *(family.get("cves") or [])}),
            "commits": list(family.get("fix_commits") or []), "family": family["family_id"]}


def classify(family: dict[str, Any], index: dict[str, Any]) -> tuple[str, dict[str, list[str]]]:
    from sentinel.garden.v82 import identity_index

    ident = identity(family)
    found = identity_index.hits(index, repository=ident["repository"], advisories=ident["advisories"],
                                commits=ident["commits"], family=ident["family"], soft=True)
    if family.get("split") != "train" or (found and set(found) <= VALIDATION_BUCKETS):
        return "validation_only_candidate", found
    if found:
        return "blocked_eval_or_quarantine_overlap", found
    if (family.get("rights") or {}).get("reason") == "approved_license_file_differs_at_used_revision":
        return "ready_license_sha_repin", found
    return "ready_new_repo_owner_review", found


def license_files(repository: str, commits: list[str], fetch: Callable | None = None) -> list[dict[str, Any]]:
    """The root license file at each fix commit: path, SHA-256 and the detected SPDX id (evidence, not approval)."""
    from sentinel.garden.licenses import detect_license_text
    from sentinel.garden.v81 import rights

    found = rights.capture(repository, commits, **({"fetch": fetch} if fetch else {}))
    out = []
    for commit in commits:
        files = found.get(commit) or {}
        if not files:
            out.append({"commit": commit, "license_file": None, "sha256": None, "spdx": "none", "category": "none"})
            continue
        name = next(n for n in rights.CANDIDATES if n in files) if any(n in files for n in rights.CANDIDATES) \
            else sorted(files)[0]
        cached = rights.CACHE / repository.replace("/", "__") / commit / name
        text = cached.read_text(encoding="utf-8", errors="replace") if cached.is_file() else ""
        spdx = detect_license_text(text) if text else "unknown"
        out.append({"commit": commit, "license_file": name, "sha256": files[name], "spdx": spdx,
                    "category": license_category(spdx)})
    return out


CATEGORY_ORDER = ("permissive", "weak_copyleft", "strong_copyleft", "unknown", "none")


def license_category(spdx: str) -> str:
    from sentinel.garden.licenses import category_of

    return category_of(spdx)


def worst_category(files: list[dict[str, Any]]) -> str:
    """The most restrictive license category over a family's fix commits (no license file counts as the worst)."""
    return max((f["category"] for f in files), key=CATEGORY_ORDER.index, default="none")


def build(root: Path, fetch: Callable | None = None) -> dict[str, Any]:
    from sentinel.garden.v82 import detection_repair, identity_index

    index = identity_index.build(root)
    approved = detection_repair.approvals(root)
    register = _register(root)
    primary = [f for f in register if f.get("tier") == "A" and f.get("source") == "patcheval-verified"
               and (f.get("rights") or {}).get("pool") == "rights_pending"]
    families = {}
    for f in sorted(primary, key=lambda f: f["family_id"]):
        cls, found = classify(f, index)
        entry = {"class": cls, "language": f.get("language"), "repository": f["repository_key"],
                 "advisories": identity(f)["advisories"], "fix_commits": identity(f)["commits"],
                 "split": f.get("split"), "rights_reason": (f.get("rights") or {}).get("reason"),
                 "register_license": (f.get("rights") or {}).get("license"),
                 "bucket_matches": found, "training_allowed": cls.startswith("ready_"),
                 "c1_locked": cls == "blocked_eval_or_quarantine_overlap"}
        if cls.startswith("ready_"):
            entry["license_at_fix_commits"] = license_files(f["repository_key"], identity(f)["commits"], fetch)
            entry["license_category"] = worst_category(entry["license_at_fix_commits"])
            approval = approved.get(f["repository_key"].lower())
            if approval:
                entry["approved_license"] = {"file": approval.get("license_file"), "spdx": approval.get("license_spdx"),
                                             "sha256": approval.get("license_file_sha256"),
                                             "approval_file": approval.get("file")}
        families[f["family_id"]] = entry
    secondary = {}
    for f in sorted(register, key=lambda f: f["family_id"]):
        rights = f.get("rights") or {}
        if f.get("tier") != "B" or rights.get("reason") != "approved_license_file_differs_at_used_revision":
            continue
        cls, found = classify(f, index)
        approval = approved.get(f["repository_key"].lower()) or {}
        secondary[f["family_id"]] = {
            "language": f.get("language"), "repository": f["repository_key"], "register_license": rights.get("license"),
            "approved_license": {"file": approval.get("license_file"), "sha256": approval.get("license_file_sha256")},
            "license_at_fix_commits": license_files(f["repository_key"], identity(f)["commits"], fetch),
            "bucket_matches": found, "class": cls}
    counts = Counter(e["class"] for e in families.values())
    by_license = Counter(e["license_category"] for e in families.values() if e["class"] == "ready_new_repo_owner_review")
    return {
        "version": VERSION,
        "inputs_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                          for p in (REGISTER, *detection_repair.APPROVALS)},
        "identity_index": {"version": identity_index.VERSION, "buckets": identity_index.describe(index)},
        "rule": "any hard or soft (repository) match outside the family's own validation bucket blocks training; "
                "matches only in validation buckets make a validation-only candidate",
        "summary": {"families": len(families), **{c: counts.get(c, 0) for c in CLASSES},
                    "repositories_to_review": len({e["repository"] for e in families.values()
                                                   if e["class"] == "ready_new_repo_owner_review"}),
                    "secondary_tier_b_license_sha_repins": len(secondary),
                    "ready_new_repo_by_license_category": {c: by_license.get(c, 0) for c in CATEGORY_ORDER}},
        "families": families,
        "secondary_tier_b_license_sha_repins": secondary,
        "note": "a decision basis; no approval file is changed and no family enters training without the owner's "
                "signed decision (template beside this file)",
    }


def template(backlog: dict[str, Any], backlog_sha256: str) -> dict[str, Any]:
    """What the owner signs: one decision per ready family and per secondary repin; nothing filled in."""
    def options(cls: str) -> list[str]:
        if cls == "ready_license_sha_repin":
            return ["repin_license_sha", "keep_excluded"]
        return ["approve_repository", "keep_excluded"]

    ready = {fid: {"repository": e["repository"], "class": e["class"], "license_category": e["license_category"],
                   "options": options(e["class"]), "decision": None}
             for fid, e in backlog["families"].items() if e["class"].startswith("ready_")}
    secondary = {fid: {"repository": e["repository"], "options": ["repin_license_sha", "keep_excluded"],
                       "decision": None} for fid, e in backlog["secondary_tier_b_license_sha_repins"].items()
                 if not e["bucket_matches"]}
    return {"version": "garden-v82-owner-decision-template-1", "file_name": "owner_decision_YYYY-MM-DD.json",
            "decided_at": None, "decided_by": None, "channel": None,
            "basis": {"rights_backlog": OUTPUT, "sha256": backlog_sha256},
            "decisions": {"patcheval_tier_a": ready, "secondary_tier_b_license_sha_repins": secondary},
            "never_decidable_here": {
                "validation_only_candidate": sorted(f for f, e in backlog["families"].items()
                                                    if e["class"] == "validation_only_candidate"),
                "blocked_eval_or_quarantine_overlap": sorted(f for f, e in backlog["families"].items()
                                                             if e["class"] == "blocked_eval_or_quarantine_overlap")},
            "note": "unsigned: a decision changes nothing until the owner records it; approvals*.yaml stay unchanged"}


def dump(value: Any) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    from sentinel.train.config import PROJECT_ROOT

    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v82.rights_backlog")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or PROJECT_ROOT / OUTPUT
    blob = dump(build(PROJECT_ROOT))
    tmpl = dump(template(json.loads(blob), hashlib.sha256(blob).hexdigest()))
    if args.command == "verify":
        same = out.is_file() and out.read_bytes() == blob and (PROJECT_ROOT / TEMPLATE).read_bytes() == tmpl
        print("rights backlog reproduced" if same else "rights backlog differs", file=sys.stdout if same else sys.stderr)
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    (PROJECT_ROOT / TEMPLATE).write_bytes(tmpl)
    print(json.dumps(json.loads(blob)["summary"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
