"""E2+ intake. Freeze metadata first; inspect only rights-cleared, exact training blobs offline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any

from sentinel.data.registry import load_registry, validate_registry
from sentinel.eval.dso2_p2_context import ContextIntegrityError, ContextUnavailable, OfflineGit
from sentinel.garden import render
from sentinel.garden.build import _blocks_excerpt
from sentinel.garden.governance import gate, load_approvals
from sentinel.garden.pipeline import PROJECT_ROOT, file_sha256, load_config
from sentinel.garden.supervision import canonical_sha256
from sentinel.garden.v7_review import _read_private_json, publish_private_json
from sentinel.garden.v7_semantics import safe_local_path

VERSION = "e2plus-intake-v1"
AMENDMENT = PROJECT_ROOT / "data/garden/e2plus"
GARDEN = PROJECT_ROOT / "configs/garden/seed_v6.yaml"
HOME_DIR = Path("runs/garden/e2plus")
LANGUAGES = {"python": "py", "javascript": "js", "typescript": "ts", "go": "go"}
SOURCES = {"ghsa-osv-fix-commits", "morefixes-cve-fix-commits"}
MANIFEST_DIGESTS = (
    "1d26d71ae82e93eac7be61cd8d3cb8ca23e2fad4921d3a46c62b150f35408a96",
    "fb05494fa2760725b73a3bb3092701dcc682229bb7ce4e1fbc44de28a5ce9d89",
    "4b08c5e66349f04b573d86b01b34e7fc63a2de1b1877f1c9e01451217324685c",
    "7f48761b11b64e2535702ea18663032bf9119c7968d46bc02a74c5c97964f3a6",
    "407f32b0c585f3534cc5b0c273f4c7353c492b745b5a5670e95dddf1f9473716",
    "ca7b9cd43c4c99515ecf269d842cb99d4a5f1ab39de3a436eb38febc41ffee54",
)
SHA256 = re.compile(r"[0-9a-f]{64}")
REPO_KEY = re.compile(r"[a-z0-9_.-]+/[a-z0-9_.-]+")
CONCENTRATION_LIMIT = 3  # pairs from one repository in the reviewed training arm
LENGTH_RATIO_LIMIT = 2.5
LABEL_HINT = re.compile(r"\b(?:CVE-\d{4}-\d+|GHSA-[a-z0-9-]+|CWE-\d+|security fix)\b", re.I)
CONTROL_TOKEN = re.compile(r"<\|[^<>\n]+\|>")


class IntakeError(ValueError):
    pass


def _identity(row):
    p = row["provenance"]
    return {
        ("repository", p.get("repository_key")),
        *[("advisory", a.casefold()) for a in (p.get("advisory_id"), *p.get("aliases", [])) if a],
        *[("revision", p.get(k)) for k in ("vulnerable_revision", "fixed_revision", "excerpt_revision")],
        *[("code", p.get(k)) for k in ("content_sha256", "normalized_sha256")],
        ("patch", row["label"].get("patch_sha256")),
        ("id", row["record_id"]),
    } - {(name, None) for name in ("repository", "revision", "code", "patch")}


def _is_training(row):
    return row["split"] == "train" and row.get("evaluation_role") in {"training", None}


def _potential(row):
    p = row["provenance"]
    return (_is_training(row) and row.get("evaluation_role") == "training"
            and row["kind"] in {"vulnerable", "post_fix"} and row["pair_id"]
            and row["quality"]["status"] == "accepted" and not row["quality"]["failed_checks"]
            and row["governance"]["approval_status"] == "pending_review"
            and p["license"]["category"] == "permissive" and p["license"]["files"]
            and p["code_source_id"] in SOURCES and row["label"]["language"] in LANGUAGES)


def _pair_check(pair):
    if len(pair) != 2 or [r["kind"] for r in pair] != ["vulnerable", "post_fix"]:
        return False
    v, f = pair
    vp, fp = v["provenance"], f["provenance"]
    vl, fl = v["label"], f["label"]
    return (v["pair_id"] == f["pair_id"] and v["group_id"] == f["group_id"]
            and vl["decision"] == "finding" and fl["decision"] == "no_finding"
            and vl["language"] == fl["language"] and vl["lines"] > 0 and fl["lines"] > 0
            and 1 <= vl["start_line"] <= vl["end_line"] <= vl["lines"]
            and all(vp[k] == fp[k] for k in ("repository_key", "file_path", "advisory_id",
                                             "fixed_revision", "vulnerable_revision", "code_source_id"))
            and vp["excerpt_revision"] == vp["vulnerable_revision"]
            and fp["excerpt_revision"] == fp["fixed_revision"]
            and vp["normalized_sha256"] != fp["normalized_sha256"])


def select_pairs(versions):
    """Use only the committed, code-free inventory, including old split reservations."""
    base = versions[-1]
    forbidden = set().union(*(_identity(r) for rows in versions for r in rows if not _is_training(r)))
    used = set().union(*(_identity(r) - {("repository", r["provenance"]["repository_key"])} for r in base
                         if r["governance"]["approval_status"] == "training_approved"))
    pending = defaultdict(list)
    for row in base:
        if _potential(row):
            pending[row["pair_id"]].append(row)
    reasons = Counter()
    seen = set()
    selected = []
    for _, values in sorted(pending.items()):
        pair = sorted(values, key=lambda row: row["kind"] != "vulnerable")
        if not _pair_check(pair):
            reasons["incomplete_or_inconsistent_pair"] += 1
            continue
        identity = set().union(*(_identity(r) for r in pair))
        if identity & forbidden:
            reasons["historical_split_overlap"] += 1
            continue
        # A repository can supply an independent train-only advisory.
        identity = {item for item in identity if item[0] != "repository"}
        if identity & (used | seen):
            reasons["duplicate_training_or_candidate_identity"] += 1
            continue
        seen |= identity
        selected.append(pair)
    return selected, dict(reasons)


def catalog():
    versions = []
    for index, digest in enumerate(MANIFEST_DIGESTS, 1):
        path = safe_local_path(PROJECT_ROOT / f"data/garden/seed_v{index}/manifest.jsonl")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise IntakeError("a frozen Garden manifest differs")
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
        if len({r["record_id"] for r in rows}) != len(rows):
            raise IntakeError("a frozen Garden manifest contains duplicate records")
        versions.append(rows)
    pairs, reasons = select_pairs(versions)
    # Retain low priority candidates for review, but never activate length outliers
    # or overly concentrated accepted cohorts just to reach a target count.
    pairs.sort(key=lambda g: (
        max(r["label"]["lines"] for r in g) / min(r["label"]["lines"] for r in g),
        canonical_sha256(g[0]["pair_id"]),
    ))
    repos = Counter()
    entries = []
    for v, f in pairs:
        lang = v["label"]["language"]
        repo = v["provenance"]["repository_key"]
        length_ratio = max(v["label"]["lines"], f["label"]["lines"]) / min(v["label"]["lines"], f["label"]["lines"])
        priority = length_ratio <= LENGTH_RATIO_LIMIT and repos[repo] < CONCENTRATION_LIMIT
        repos[repo] += priority
        entries.append({"pair_id": v["pair_id"], "record_ids": [v["record_id"], f["record_id"]], "language": lang,
                        "source": v["provenance"]["code_source_id"], "priority": priority})
    return {"version": VERSION, "garden_manifests": list(MANIFEST_DIGESTS),
            "pairs": entries, "omitted_pair_groups": reasons}, pairs


def cleanroom():
    path = safe_local_path(AMENDMENT / "cleanroom.json")
    document = _read_private_json(path)
    rows = document["cases"]
    if document["version"] != "e2plus-cleanroom-v1" or not rows:
        raise IntakeError("invalid cleanroom catalog")
    identifiers, bodies = set(), set()
    for row in rows:
        if (set(row) != {"record_id", "language", "entry", "code", "evidence", "property", "checks"}
                or row["record_id"] in identifiers or not re.fullmatch(r"ep-[a-z0-9-]+", row["record_id"])
                or row["language"] not in LANGUAGES or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", row["entry"])
                or not row["code"].strip() or not row["evidence"].strip() or not row["property"].strip()
                or len(row["checks"]) < 3 or row["code"] in bodies):
            raise IntakeError("invalid or duplicate cleanroom case")
        identifiers.add(row["record_id"])
        bodies.add(row["code"])
    return rows, file_sha256(path)


def registry_sources():
    registry = load_registry()
    validate_registry(registry)
    return {entry["source_id"]: entry for entry in registry["sources"]}


def _excerpt_from_blob(git, row):
    p = row["provenance"]
    value, _ = git.blob(p["excerpt_revision"], p["file_path"])
    try:
        source = value.decode("utf-8")
    except UnicodeError as exc:
        raise ContextUnavailable("non_utf8_source") from exc
    n = len(source.splitlines())
    ranges = p["excerpt_file_lines"]
    if not ranges or any(len(r) != 2 or not 1 <= r[0] <= r[1] <= n for r in ranges):
        raise ContextIntegrityError("invalid_excerpt_coordinates")
    if any(left[1] >= right[0] for left, right in zip(ranges, ranges[1:])):
        raise ContextIntegrityError("invalid_excerpt_range_order")
    code = _blocks_excerpt(source, ranges)
    if (hashlib.sha256(code.encode()).hexdigest() != p["content_sha256"]
            or len(code.splitlines()) != row["label"]["lines"]):
        # Some historical fixed excerpts removed noise lines. Never guess which lines.
        raise ContextIntegrityError("excerpt_identity_refused")
    return code


def materialize_pair(pair, approvals, sources, cache):
    if not _pair_check(pair) or not all(_potential(row) for row in pair):
        raise IntakeError("not a frozen training candidate pair")
    for row in pair:
        state, blockers = gate(row, sources, approvals)
        if state != "training_approved":
            # Never include paths, repository names or license text in aggregate refusal messages.
            return None, blockers[0].split(":")[0]
    p = pair[0]["provenance"]
    repo = p["repository_key"]
    if not REPO_KEY.fullmatch(repo) or any(part in {".", ".."} for part in repo.split("/")):
        raise IntakeError("invalid upstream repository identity")
    approval = approvals[repo]
    reviewed = {approval["license_file_sha256"], *approval.get("additional_license_file_sha256s", [])}
    from sentinel.garden.licenses import category_of
    if category_of(approval["license_spdx"]) != "permissive":
        return None, "outside_permissive_intake"
    try:
        with TemporaryDirectory(prefix="sentinel-e2plus-git-") as directory:
            git = OfflineGit(safe_local_path(cache / repo.replace("/", "__")), directory)
            for revision in {p["vulnerable_revision"], p["fixed_revision"]}:
                license_data, _ = git.blob(revision, approval["license_file"], limit=256_000)
                if hashlib.sha256(license_data).hexdigest() not in reviewed:
                    return None, "license_revision_hash_mismatch"
            return [_excerpt_from_blob(git, row) for row in pair], None
    except (ContextUnavailable, ContextIntegrityError) as exc:
        return None, str(exc)


def review_rows(rights_path=None, *, source_queue=None):
    doc, pairs = catalog()
    if doc != _read_private_json(AMENDMENT / "upstream-candidates.json"):
        raise IntakeError("committed upstream candidate catalog does not reproduce")
    policy_cases, cleanroom_hash = cleanroom()
    rights = load_approvals()
    if rights_path:
        for key, reviewed in load_approvals(safe_local_path(rights_path)).items():
            if rights.get(key, {}).get("decision") != "blocked":
                rights[key] = reviewed
    sources = registry_sources()
    cache = safe_local_path(load_config(GARDEN).workdir / "cache/git")
    reasons, rows = Counter(), []
    for entry, pair in zip(doc["pairs"], pairs, strict=True):
        if not entry["priority"]:
            reasons["length_or_concentration_reserve"] += 2
            continue
        codes, blocker = materialize_pair(pair, rights, sources, cache)
        if blocker:
            reasons[blocker] += 2
            if source_queue is not None:
                p = pair[0]["provenance"]
                source_queue.append({"pair_id": entry["pair_id"], "record_ids": entry["record_ids"],
                                     "repository_key": p["repository_key"], "license": p["license"],
                                     "source": entry["source"], "file": p["file_path"],
                                     "revisions": [p["vulnerable_revision"], p["fixed_revision"]],
                                     "reason": blocker})
            continue
        for row, code in zip(pair, codes, strict=True):
            rows.append({"record_id": row["record_id"], "pair_id": row["pair_id"],
                         "language": row["label"]["language"], "label": row["label"], "code": code,
                         "origin": "upstream", "binding_sha256": canonical_sha256(row)})
    for case in policy_cases:
        rows.append({"record_id": case["record_id"], "pair_id": None, "language": case["language"],
                     "label": {"decision": "no_finding"}, "code": case["code"], "origin": "cleanroom",
                     "binding_sha256": canonical_sha256(case),
                     "property": case["property"], "proposed_evidence": case["evidence"], "checks": case["checks"]})
    return rows, {
        "version": VERSION, "intake_sha256": canonical_sha256(doc), "cleanroom_sha256": cleanroom_hash,
        "upstream_pairs": len(pairs), "upstream_priority_pairs": sum(e["priority"] for e in doc["pairs"]),
        "cleanroom_negatives": len(policy_cases), "candidate_detection_tasks": 2 * len(pairs) + len(policy_cases),
        "candidate_by_language": dict(Counter(e["language"] for e in doc["pairs"] for _ in range(2))
                                      + Counter(row["language"] for row in policy_cases)),
        "upstream_pairs_by_source": dict(Counter(e["source"] for e in doc["pairs"])),
        "priority_pairs_by_language": dict(Counter(e["language"] for e in doc["pairs"] if e["priority"])),
        "upstream_repositories": len({g[0]["provenance"]["repository_key"] for g in pairs}),
        "upstream_pair_length_direction": dict(Counter(
            "equal" if v["label"]["lines"] == f["label"]["lines"] else
            "fixed_longer" if f["label"]["lines"] > v["label"]["lines"] else "finding_longer"
            for v, f in pairs)),
        "upstream_unavailable_by_record": dict(reasons), "visible_for_review": len(rows),
        "semantic_approvals_created": 0, "protected_source_reads": 0,
    }


def accepted_examples(rows, ledger, intake_sha):
    """Review membership is exact, with no silent dropping of one pair member."""
    if (ledger.get("version") != VERSION or ledger.get("intake_sha256") != intake_sha
            or not isinstance(ledger.get("reviews"), list)):
        raise IntakeError("review ledger does not bind this intake")
    by_id = {row["record_id"]: row for row in rows}
    pairs = defaultdict(set)
    for row in rows:
        if row["pair_id"]:
            pairs[row["pair_id"]].add(row["record_id"])
    accepted, seen = {}, set()
    for entry in ledger["reviews"]:
        rid = entry.get("record_id")
        row = by_id.get(rid)
        if rid in seen or row is None or entry.get("binding_sha256") != row["binding_sha256"]:
            raise IntakeError("duplicate, stale or unavailable review binding")
        seen.add(rid)
        if entry.get("status") == "pending":
            continue
        if entry.get("status") in {"rejected", "insufficient_context", "disputed"}:
            if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
                raise IntakeError("review outcome requires a reason")
            continue
        if entry.get("status") != "accepted":
            raise IntakeError("unknown review status")
        actor = entry.get("actor")
        if (not isinstance(actor, dict) or set(actor) != {"type", "id"} or actor["type"] != "human"
                or not isinstance(actor["id"], str) or not actor["id"].strip()
                or entry.get("attestation") != "reviewed_visible_code_and_frozen_label"):
            raise IntakeError("accepted labels require a named qualified human reviewer")
        try:
            if datetime.fromisoformat(entry["timestamp"]).utcoffset() is None:
                raise ValueError("timezone missing")
        except (ValueError, KeyError, TypeError) as exc:
            raise IntakeError("accepted review requires a timestamp with timezone") from exc
        evidence, anchors = entry.get("evidence"), entry.get("anchors")
        if (entry.get("scope") != "visible_excerpt_only" or entry.get("decision") != row["label"]["decision"]
                or not isinstance(evidence, str) or not 20 <= len(evidence.strip()) <= 500
                or not isinstance(anchors, list) or not 1 <= len(anchors) <= 8
                or any(not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span)
                       or not 1 <= span[0] <= span[1] <= len(row["code"].splitlines()) for span in anchors)):
            raise IntakeError("review must preserve the label and ground evidence in visible lines")
        label = row["label"]
        if LABEL_HINT.search(row["code"]) or LABEL_HINT.search(evidence):
            raise IntakeError("excerpt carries a possible label or fix hint")
        if CONTROL_TOKEN.search(row["code"]) or CONTROL_TOKEN.search(evidence):
            raise IntakeError("candidate contains a chat control token")
        if label["decision"] == "finding" and not any(
                start <= label["end_line"] and end >= label["start_line"] for start, end in anchors):
            raise IntakeError("review does not substantiate the frozen finding span")
        # No advisory, revision, repository, test outcome or other answer hint in model inputs.
        record = {"record_id": rid, "input": {"language": row["language"], "file": "snippet." + LANGUAGES[row["language"]],
                                            "context": "", "code": row["code"]},
                  "target": {**label, "evidence": evidence.strip()}}
        if not render.reply_matches_contract(record):
            raise IntakeError("E2 response contract differs from the accepted label")
        accepted[rid] = {**row, "chat": render.to_chat_example(record)}
    if any(set(accepted) & members and (len(members) != 2 or not members <= set(accepted)) for members in pairs.values()):
        raise IntakeError("accepted training views require both independently reviewed pair members")
    return [accepted[rid] for rid in sorted(accepted)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("intake", "prepare"))
    parser.add_argument("--rights", type=Path, help="separate reviewed Garden approvals file for candidate inspection")
    parser.add_argument("--out", type=Path, default=HOME_DIR / "intake.json")
    args = parser.parse_args(argv)
    try:
        source_queue = [] if args.stage == "prepare" else None
        rows, summary = review_rows(args.rights, source_queue=source_queue)
        if args.stage == "prepare":
            output = safe_local_path(args.out)
            output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            publish_private_json({"summary": summary, "rights_and_cache_queue": source_queue, "records": rows, "ledger": {
                "version": VERSION, "intake_sha256": summary["intake_sha256"],
                "reviews": [{"record_id": row["record_id"], "binding_sha256": row["binding_sha256"], "status": "pending"}
                            for row in rows],
            }}, output)
        print(json.dumps(summary, sort_keys=True))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"E2+ intake refused: {type(exc).__name__}\n")


if __name__ == "__main__":
    main()
