"""Garden v8.2 detection + repair export (`dr`): E2's two tasks on the curated v8.2 data, nothing else.

Detection: every detection record of the curated candidate BASE_PROFILE (r5, garden-v82-curation-5), byte for byte.
No semantic record. Execution evidence stays family-level (r2 to r4 never write it into a record's tier).

Repair (task `patch`, E2's name and contract, sentinel.eval.patch, prompt `sentinel-patch-v1`): one example per
curated family and split, built from that family's own vulnerable/corrected detection pair, as E2's supervision
built its patch examples from a verified vulnerable/fixed pair (sentinel.garden.supervision.patch_case):
- the input is the vulnerable record's file, context and excerpt, the finding's CWE and lines, and the finding's
  evidence sentence as the advisory text (E2: `advisory_summary = target["evidence"]`);
- the target is the unified diff that turns the vulnerable excerpt into the corrected excerpt, with the excerpt's
  line numbers. Both excerpts are the curated records' inputs (comment lines that narrate the fix are blanked in
  both), so the patch is exactly what the model sees change;
- one example per curated pair condition the family has: B_context (with the reconstructed context) and A_isolated
  (the function only), as the detection records come in both. The two are views of the same verified fix, not two
  independent fixes: `repair_families` counts the independent ones.

An example is kept only if, in order (the first failing check is recorded):
1. the family has both pair members (`pair_incomplete`);
2. both name the same file (`file_differs`);
3. the diff is non-empty, satisfies E2's output contract and applies strictly, reproducing the corrected excerpt
   exactly (`patch_not_in_contract`, `patch_does_not_reproduce_fix`);
4. it adds no syntax error (`patch_adds_syntax_error`, the scorer's strict check);
5. it changes a line within 2 lines of the finding's span (`patch_outside_finding_span`, the scorer's rule);
6. it shares no advisory or fix commit with a Garden v6 record outside the training role (`evaluation_identifier`):
   the Q patch cases are such records;
7. the repository's license file at every fix commit and at its parent equals the file the owner's approval is bound
   to (`license_not_bound_at_commit`, checked on the upstream commits; `rights_unverifiable` when they cannot be read
   or the register abbreviates a SHA); where the family pins its file hashes (PatchEval), those files must be the
   ones at the parent and the fix (`revision_unconfirmed`);
8. its prompt is not identical to an earlier example's (`duplicate_prompt`).

Evidence is recorded per example, never transferred to it: `fix_execution_verified_whole_change` (the executed fix
changes no code outside this function, so the verified change is this patch up to blanked comments),
`fix_execution_verified_partial_change` (the fix changes code elsewhere too: the execution does not cover this
patch alone), `fix_verified_pending_review`, `fix_verified_owner_reviewed_property` (matched Vitest assertions the
owner accepted against the property), `static_mechanism_in_function` (Tier B: a catalogued safeguard added in
this function). No patch here is shown to remove the vulnerability (security_verified stays false, as in E2).

    python -m sentinel.garden.v82.detection_repair rights [--replace]  check the license files upstream (network);
                                                                       commit data/garden/v82/dr/rights.json
    python -m sentinel.garden.v82.detection_repair build [--replace]   write the export and the committed record
    python -m sentinel.garden.v82.detection_repair verify              recompute; compare with the committed record
    python -m sentinel.garden.v82.detection_repair materialize         write the export only on a byte-identical match

`build`, `verify`, `materialize` and the gate's audit read the committed rights record and need no network; the
record is bound to the approval files it was checked against (`rights` re-checks it upstream).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from sentinel.eval import patch as patch_contract
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.garden import quality
from sentinel.garden.gitsource import GitError, UpstreamRepo
from sentinel.garden.v82 import curate, inputs

VERSION = "garden-v82-detection-repair-4"
DATASET = "sentinel-garden-v82-detection-repair"
BASE_PROFILE = "r5"  # r3 (r2 plus the Tier C families with a reviewed Go vulndb symbol) on the re-run evidence
                    # of data/garden/v82/execution_v2.json, plus the owner's property review (curate.PROFILES)
EXPORT_DIR = "runs/garden_v82/export_dr"
MANIFEST = "data/garden/v82/dr/export_manifest.json"
SELECTION = "data/garden/v82/dr/selection.json"
RIGHTS = "data/garden/v82/dr/rights.json"
GIT_CACHE = "runs/garden_v82/git"
PATCH_SUFFIX = ":patch"
APPROVALS = ("data/garden/approvals.yaml", "data/garden/v81/approvals_v81.yaml")
_HEADER = re.compile(r"^(Language|File): (.*)$", re.M)
_NUMBERED = re.compile(r"^\s*\d+ \| ?")


class RepairError(RuntimeError):
    pass


def split_prompt(user: str) -> tuple[str, str, str | None, str]:
    """(language, file, context or None, excerpt) of a detection prompt (sentinel.eval.prompt.USER_TEMPLATE)."""
    from sentinel.eval.prompt import NO_CONTEXT

    head, numbered = user.split("\n\nCode:\n", 1)
    fields = dict(_HEADER.findall(head.split("\nContext: ", 1)[0]))
    context = head.split("\nContext: ", 1)[1]
    code = "\n".join(_NUMBERED.sub("", line, count=1) for line in numbered.split("\n"))
    if prompt_user(fields["Language"], fields["File"], context, code) != user:
        raise RepairError("a detection prompt does not round-trip through the prompt template")
    return fields["Language"], fields["File"], (None if context == NO_CONTEXT else context), code


def prompt_user(language: str, file: str, context: str, code: str) -> str:
    from sentinel.eval.prompt import USER_TEMPLATE, number_lines

    return USER_TEMPLATE.format(language=language, file=file, context=context, numbered_code=number_lines(code))


def reference_patch(file: str, before: str, after: str) -> str:
    return "\n".join(difflib.unified_diff(before.split("\n"), after.split("\n"), f"a/{file}", f"b/{file}",
                                          lineterm="", n=3))


def patch_record(finding: dict[str, Any], corrected: dict[str, Any]) -> tuple[dict[str, Any] | None, str | int]:
    """The repair example of one pair and its changed-line count, or None and the first failing check (2-5)."""
    language, file, context, before = split_prompt(finding["messages"][1]["content"])
    language_c, file_c, _, after = split_prompt(corrected["messages"][1]["content"])
    if (language, file) != (language_c, file_c):
        return None, "file_differs"
    target = json.loads(finding["messages"][-1]["content"])
    diff = reference_patch(file, before, after)
    try:
        if not diff:
            raise patch_contract.PatchError("empty")
        _, hunks = patch_contract.parse_patch(diff, file)
        patch_contract.check_coordinates(hunks, len(before.split("\n")))
    except patch_contract.PatchError:
        return None, "patch_not_in_contract"
    applied = quality.apply_unified_patch(before, diff)
    if applied is None or applied.rstrip("\n") != after.rstrip("\n"):
        return None, "patch_does_not_reproduce_fix"
    lang = finding["language"]
    if patch_contract.syntax_errors(lang, after) > patch_contract.syntax_errors(lang, before):
        return None, "patch_adds_syntax_error"
    if not patch_contract._touches(hunks, target["start_line"], target["end_line"]):
        return None, "patch_outside_finding_span"
    case = {"language": language, "file": file, "context": context, "code": before,
            "finding": {"cwe": target["cwe"], "start_line": target["start_line"], "end_line": target["end_line"]},
            "advisory_summary": target["evidence"]}
    messages = patch_contract.build_patch_messages(case) + [{"role": "assistant", "content": diff}]
    return {"record_id": finding["record_id"] + PATCH_SUFFIX, "family_id": finding["family_id"], "pair_id": None,
            "task": "patch", "tier": finding["tier"], "split": finding["split"], "language": finding["language"],
            "variant": "patch", "decision": None, "weight": 1.0, "source": finding["source"], "messages": messages,
            "control_target": None}, patch_contract.changed_line_count(hunks)


def evaluation_identifiers(root: Path) -> tuple[set[str], set[str]]:
    """Advisories and fix/vulnerable revisions of every Garden v6 record outside the training role (development,
    validation, holdout, external benchmark, temporal quarantine): the Q patch and detection cases are among them."""
    ids, commits = set(), set()
    with open(root / "data/garden/seed_v6/manifest.jsonl", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r["evaluation_role"] == "training":
                continue
            p = r["provenance"]
            ids |= {p["advisory_id"], *(p.get("aliases") or [])}
            commits |= {c for c in (p.get("fixed_revision"), p.get("vulnerable_revision")) if c}
    return ids, commits


def approvals(root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in APPROVALS:
        with open(root / name, encoding="utf-8") as handle:
            for entry in yaml.safe_load(handle)["repositories"]:
                key = entry["repository_key"].lower()
                if entry.get("decision") == "blocked" or key not in out:
                    out[key] = {**entry, "file": name}
    return out


def license_binding(repo: UpstreamRepo, commits: list[str], entry: dict[str, Any] | None,
                    expected: list[tuple[str, str, str]] = ()) -> dict[str, Any]:
    """The approval's license file at every fix commit and its parent (Garden builds the vulnerable excerpt from the
    fix's parent and the corrected one from the fix). Where the family records the file hashes of both sides
    (PatchEval's line map), those files must be the ones at the first parent and the fix: otherwise the excerpts come from
    other revisions and the check does not cover them (`revision_unconfirmed`)."""
    if entry is None or entry.get("decision") != "approved_for_training":
        return {"status": "not_approved"}
    found: dict[str, str | None] = {}
    sides: dict[str, set[str]] = {"vulnerable": set(), "fixed": set()}
    for commit in sorted(commits):
        info = repo.ensure_commit(commit)
        if not info.parents:
            return {"status": "unverifiable", "reason": "fix_commit_without_parent", "fix_commit": commit}
        # the first parent, as Garden builds it (sentinel.garden.v81.intake: a merge commit is the merged change)
        for side, revision in (("vulnerable", info.parents[0]), ("fixed", commit)):
            files = {f.path: f.sha256 for f in repo.root_license_files(revision)}
            found[revision] = files.get(entry["license_file"])
            for kind, path, sha in expected:
                if kind == side:
                    try:
                        if hashlib.sha256(repo.blob_bytes(revision, path)).hexdigest() == sha:
                            sides[side].add(path)
                    except GitError:
                        pass
    out = {"license_file": entry["license_file"], "approval_file": entry["file"],
           "license_spdx": entry.get("license_spdx"), "fix_commits": sorted(commits),
           "matches_at": sorted(r for r, sha in found.items() if sha == entry["license_file_sha256"])}
    if any(path not in sides[kind] for kind, path, _ in expected):
        return {**out, "status": "revision_unconfirmed"}
    bound = all(sha == entry["license_file_sha256"] for sha in found.values())
    return {**out, "status": "bound" if bound else "mismatch"}


def recorded_files(meta: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(side, path, sha256) of the files a family's line map pins (PatchEval families); empty otherwise."""
    targets = (((meta.get("rebuild") or {}).get("line_map") or {}).get("targets")) or []
    return sorted({(t["side"], t["file_path"], t["file_sha256"]) for t in targets
                   if t.get("side") in ("vulnerable", "fixed") and t.get("file_sha256") and t.get("file_path")})


def candidates(paths: inputs.Paths) -> tuple[dict[str, bytes], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """The r2 blobs, their rows per split, and one entry per family and split after checks 1-6, each with its
    repair record when it passed them (no network)."""
    from sentinel.garden.x1 import common

    root = paths.root
    base = curate.render(paths, BASE_PROFILE)
    rows = {split: [json.loads(l) for l in base[f"{split}.jsonl"].decode("utf-8").splitlines()]
            for split in ("train", "validation")}
    v8 = common.v8_families(root)
    family_evidence = json.loads(base["selection.json"])["family_evidence"]
    ev_ids, ev_commits = evaluation_identifiers(root)
    out = []
    for split in ("train", "validation"):
        pairs: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        for r in rows[split]:
            if r["task"] == "detection" and r["decision"] in ("finding", "no_finding"):
                pairs.setdefault((r["family_id"], r["record_id"].rsplit(":", 1)[1]), {})[r["decision"]] = r
        for fid, condition in sorted(pairs):
            pair = pairs[(fid, condition)]
            entry: dict[str, Any] = {"family_id": fid, "split": split, "condition": condition}
            out.append(entry)
            if set(pair) != {"finding", "no_finding"}:
                entry["excluded"] = "pair_incomplete"
                continue
            record, outcome = patch_record(pair["finding"], pair["no_finding"])
            if record is None:
                entry["excluded"] = outcome
                continue
            meta = common.family_meta(root, fid, v8)
            if meta is None:
                raise RepairError(f"{fid}: family metadata not found")
            if (set(meta.get("advisories") or []) | set(meta.get("cves") or [])) & ev_ids or set(meta.get("fix_commits") or []) & ev_commits:
                entry["excluded"] = "evaluation_identifier"
                continue
            entry.update(_record=record, changed_lines=outcome, evidence=evidence(meta, family_evidence.get(fid, {})),
                         repository=meta["repository_key"].lower(), fix_commits=sorted(meta["fix_commits"]),
                         _files=recorded_files(meta))
    return base, rows, out


def _approvals_sha256(root: Path) -> str:
    return canonical_sha256({name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in APPROVALS})


def check_rights(paths: inputs.Paths = inputs.Paths(), fetch=None) -> dict[str, Any]:
    """The owner's approval and its license file at the fix commit and its parent, per repair candidate (network)."""
    root = paths.root
    approved = approvals(root)
    cache = root / GIT_CACHE
    fetch = fetch or (lambda key: UpstreamRepo(cache, f"https://github.com/{key}.git", key))
    families = {}
    for entry in candidates(paths)[2]:
        if "_record" not in entry or entry["family_id"] in families:  # one check per family, for all its conditions
            continue
        if any(not re.fullmatch(r"[0-9a-f]{40}", c) for c in entry["fix_commits"]):
            families[entry["family_id"]] = {"status": "unverifiable", "reason": "abbreviated_fix_commit_in_register"}
            continue
        try:
            families[entry["family_id"]] = license_binding(fetch(entry["repository"]), entry["fix_commits"],
                                                           approved.get(entry["repository"]), entry["_files"])
        except GitError:
            families[entry["family_id"]] = {"status": "unverifiable", "reason": "upstream_unavailable"}
    return {"version": VERSION, "approvals_sha256": _approvals_sha256(root), "families": dict(sorted(families.items())),
            "summary": dict(sorted(Counter(f["status"] for f in families.values()).items()))}


def build(paths: inputs.Paths = inputs.Paths()) -> dict[str, bytes]:
    """The export files, the manifest and the selection record, byte for byte (no network: the committed rights)."""
    base, rows, entries = candidates(paths)
    try:
        rights = json.loads(paths.path(RIGHTS).read_bytes())
    except FileNotFoundError as exc:
        raise RepairError("no committed rights record: python -m sentinel.garden.v82.detection_repair rights") from exc
    if rights["approvals_sha256"] != _approvals_sha256(paths.root):
        raise RepairError("the approval files changed since the rights check: run `rights --replace` as a new decision")
    examples: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    decisions: dict[str, Any] = {}
    seen_prompts: set[str] = set()
    for entry in entries:
        record = entry.pop("_record", None)
        entry.pop("_files", None)
        fid = entry["family_id"]
        decisions[f"{fid}/{entry['condition']}"] = entry
        if record is None:
            continue
        if fid not in rights["families"]:
            raise RepairError(f"{fid}: missing from the rights record: run `rights --replace`")
        entry["rights"] = rights["families"][fid]
        if entry["rights"]["status"] != "bound":
            entry["excluded"] = {"mismatch": "license_not_bound_at_commit", "not_approved": "license_not_bound_at_commit",
                                 "revision_unconfirmed": "revision_unconfirmed"}.get(entry["rights"]["status"],
                                                                                     "rights_unverifiable")
            continue
        prompt = canonical_sha256(record["messages"][:-1])
        if prompt in seen_prompts:
            entry["excluded"] = "duplicate_prompt"
            continue
        seen_prompts.add(prompt)
        entry["record_id"] = record["record_id"]
        examples[entry["split"]].append(record)
    return _render(paths, base, rows, examples, decisions)


def evidence(meta: dict[str, Any], e: dict[str, Any]) -> str:
    """The evidence for the patch itself: the curated family evidence and how much of the fix the patch is."""
    if "promotion" in e:
        return "fix_verified_pending_review"
    if "property_review" in e:  # matched Vitest assertions, accepted against the property by the owner
        return "fix_verified_owner_reviewed_property"
    if e.get("status") == "verified_property_difference":
        outside = ((meta.get("target") or {}).get("changed_lines_outside_target")) or {}
        return "fix_execution_verified_partial_change" if outside else "fix_execution_verified_whole_change"
    if e.get("tier") == "B":
        return "static_mechanism_in_function"
    if "symbol_review" in e:  # the reviewed report names this function as vulnerable; the patch itself is unverified
        return "human_reviewed_vulnerable_function"
    return f"tier_{e.get('tier')}"


def _render(paths: inputs.Paths, base: dict[str, bytes], rows: dict[str, list[dict[str, Any]]],
            examples: dict[str, list[dict[str, Any]]], decisions: dict[str, Any]) -> dict[str, bytes]:
    blobs: dict[str, bytes] = {}
    base_manifest = base["export_manifest.json"]
    manifest: dict[str, Any] = {"version": VERSION, "dataset": DATASET, "derived_from": {
        "profile": BASE_PROFILE, "export_manifest_sha256": hashlib.sha256(base_manifest).hexdigest()},
        "files": {}, "records": {}}
    for split in ("train", "validation"):
        detection = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows[split] if r["task"] == "detection"]
        repair = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in sorted(examples[split], key=lambda r: r["record_id"])]
        base_lines = {json.loads(l)["record_id"]: l for l in base[f"{split}.jsonl"].decode("utf-8").splitlines()}
        if any(base_lines[json.loads(l)["record_id"]] != l for l in detection):
            raise RepairError("a detection line differs from its r2 line")
        lines = detection + repair
        raw = ("\n".join(lines) + "\n").encode("utf-8")
        blobs[f"{split}.jsonl"] = raw
        manifest["files"][f"{split}.jsonl"] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(lines)}
        for line in lines:
            manifest["records"][json.loads(line)["record_id"]] = hashlib.sha256(line.encode("utf-8")).hexdigest()
    kept = {s: [d for d in decisions.values() if d["split"] == s and "record_id" in d] for s in ("train", "validation")}
    summary = {split: {
        "detection": dict(sorted(Counter(r["decision"] for r in rows[split] if r["task"] == "detection").items())),
        "repair": len(examples[split]),
        "repair_by_evidence": dict(sorted(Counter(d["evidence"] for d in kept[split]).items())),
        "repair_by_language": dict(sorted(Counter(r["language"] for r in examples[split]).items())),
        "repair_by_tier": dict(sorted(Counter(r["tier"] for r in examples[split]).items())),
        "repair_excluded": dict(sorted(Counter(d["excluded"] for d in decisions.values()
                                               if d["split"] == split and "excluded" in d).items())),
        "repair_families": len({d["family_id"] for d in kept[split]}),
        "repair_by_condition": dict(sorted(Counter(d["condition"] for d in kept[split]).items())),
        "families": len({r["family_id"] for r in rows[split] if r["task"] == "detection"})}
        for split in ("train", "validation")}
    selection = {"version": VERSION, "dataset": DATASET, "summary": summary,
                 "repair": dict(sorted(decisions.items())),
                 "evidence_note": ("evidence is per repair example; family execution evidence covers the patch only when "
                                   "the fix changes no other code (fix_execution_verified_whole_change). No patch is "
                                   "shown to remove the vulnerability.")}
    blobs["export_manifest.json"] = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")
    blobs["selection.json"] = (json.dumps(selection, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    return blobs


def identities(paths: inputs.Paths = inputs.Paths()) -> dict[str, Any]:
    """Read-only audit for the governed gate: the committed manifest reproduces, and the kept train rows per task."""
    blobs = build(paths)
    committed = paths.path(MANIFEST).read_bytes()
    if blobs["export_manifest.json"] != committed:
        raise RepairError("the detection + repair export does not reproduce its committed manifest")
    out: dict[str, Any] = {"manifest_sha256": hashlib.sha256(committed).hexdigest()}
    for task in ("detection", "patch"):
        lines = [l for l in blobs["train.jsonl"].decode("utf-8").splitlines() if json.loads(l)["task"] == task]
        out[f"remaining_{task}"] = len(lines)
        out[f"remaining_{task}_sha256"] = canonical_sha256([hashlib.sha256(l.encode("utf-8")).hexdigest() for l in lines])
    return out


def main(argv: list[str] | None = None, fetch=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v82.detection_repair")
    parser.add_argument("command", choices=("rights", "build", "verify", "materialize"))
    parser.add_argument("--replace", action="store_true", help="rights/build: replace a differing committed record")
    parser.add_argument("--root", type=Path, default=None, help=argparse.SUPPRESS)  # tests
    args = parser.parse_args(argv)
    paths = inputs.Paths() if args.root is None else inputs.Paths(root=args.root)
    if args.command == "rights":
        record = (json.dumps(check_rights(paths, fetch), indent=1, sort_keys=True) + "\n").encode("utf-8")
        target = paths.path(RIGHTS)
        if target.is_file() and target.read_bytes() != record and not args.replace:
            print("refused: the committed rights record differs; re-check with --replace as a new decision", file=sys.stderr)
            return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(record)
        print(f"rights record written: {json.loads(record)['summary']}")
        return 0
    try:
        blobs = build(paths)
    except (inputs.InputError, curate.CurationError, RepairError, OSError) as exc:
        print(f"detection + repair export not built: {exc}", file=sys.stderr)
        return 2
    manifest, selection = paths.path(MANIFEST), paths.path(SELECTION)
    same = (manifest.is_file() and manifest.read_bytes() == blobs["export_manifest.json"]
            and selection.is_file() and selection.read_bytes() == blobs["selection.json"])
    if args.command == "verify":
        print("detection + repair export reproduced byte for byte" if same else
              "detection + repair export differs from its committed record", file=sys.stdout if same else sys.stderr)
        return 0 if same else 1
    if args.command == "materialize" and not same:
        print("refused: the rebuilt export differs from the committed record; nothing written", file=sys.stderr)
        return 1
    if args.command == "build" and manifest.is_file() and not same and not args.replace:
        print("refused: a committed record exists and differs; rebuild with --replace as a new decision", file=sys.stderr)
        return 1
    out = paths.path(EXPORT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "validation.jsonl"):
        (out / f".{name}.tmp").write_bytes(blobs[name])
        (out / f".{name}.tmp").replace(out / name)
    if args.command == "build":
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_bytes(blobs["export_manifest.json"])
        selection.write_bytes(blobs["selection.json"])
    print(f"detection + repair export written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
