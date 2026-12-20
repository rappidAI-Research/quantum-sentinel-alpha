"""One private E2+ rights decision package and code-free data/format audit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

from sentinel.eval.dso2_p2_context import ContextIntegrityError, ContextUnavailable, OfflineGit
from sentinel.garden import e2plus, e2plus_authored, render
from sentinel.garden.code import normalized_tokens, shingles
from sentinel.garden.governance import gate, load_approvals
from sentinel.garden.v7_review import publish_private_json
from sentinel.garden.v7_semantics import safe_local_path

VERSION = "e2plus-review-v2"
# Only standard root license/notice names, not an arbitrary manifest path.
LICENSE = re.compile(r"(?:licen[cs]e|copying|notice)(?:[-_.][a-z0-9._-]+)?", re.I)


def license_witness(git, revisions, names):
    observations = []
    for revision in sorted(revisions):
        for name, fixed_digests in sorted(names.items()):
            if not LICENSE.fullmatch(name):
                observations.append({"revision": revision, "file": name, "status": "needs_file_scope_review"})
                continue
            try:
                raw, object_id = git.blob(revision, name, limit=256_000)
                digest = sha256(raw).hexdigest()
                observations.append({"revision": revision, "file": name, "sha256": digest, "git_blob": object_id,
                                     "status": "matches_frozen_license" if digest in fixed_digests else "different_license_bytes"})
            except (ContextIntegrityError, ContextUnavailable) as exc:
                observations.append({"revision": revision, "file": name, "status": str(exc)})
    return observations


def consolidated(rights_path=None):
    catalog, pairs = e2plus.catalog()
    rows, summary = e2plus.review_rows(rights_path)
    source_rows = {r["record_id"]: r for r in rows if r["origin"] == "upstream"}
    original = load_approvals()
    rights = dict(original)
    if rights_path:
        rights.update({k: v for k, v in load_approvals(safe_local_path(rights_path)).items()
                       if original.get(k, {}).get("decision") != "blocked"})
    sources = e2plus.registry_sources()
    cache = safe_local_path(e2plus.load_config(e2plus.GARDEN).workdir / "cache/git")
    repositories, counts = defaultdict(list), Counter()
    for entry, pair in zip(catalog["pairs"], pairs, strict=True):
        p = pair[0]["provenance"]
        repositories[p["repository_key"]].append((entry, pair))
    result = []
    for repo, entries in sorted(repositories.items()):
        if not e2plus.REPO_KEY.fullmatch(repo) or any(p in {".", ".."} for p in repo.split("/")):
            raise ValueError("invalid frozen repository identity")
        path = safe_local_path(cache / repo.replace("/", "__"))
        materialized, missing, license_rows, pair_rows = 0, 0, {}, []
        # Read only frozen root license evidence before repository approval. Code
        # materialization remains solely under the existing source and rights gate.
        repo_cache = path.is_dir()
        git, cache_note = None, "cached_repository_missing"
        with TemporaryDirectory(prefix="e2plus-license-") as work:
            if repo_cache:
                try:
                    git = OfflineGit(path, work)
                    cache_note = "cached_repository_present"
                except (ContextUnavailable, ContextIntegrityError) as exc:
                    cache_note = str(exc)
            for entry, pair in entries:
                p = pair[0]["provenance"]
                revisions = {p["vulnerable_revision"], p["fixed_revision"]}
                recorded = defaultdict(set)
                for member in pair:
                    for license_file in member["provenance"]["license"]["files"]:
                        recorded[license_file["path"]].add(license_file["sha256"])
                gates = [gate(r, sources, rights) for r in pair]
                cleared = all(state == "training_approved" for state, _ in gates)
                blocked = any(state == "excluded" for state, _ in gates)
                if git and not blocked:
                    evidence = []
                    for revision in sorted(revisions):
                        for name, digests in sorted(recorded.items()):
                            key = (revision, name, tuple(sorted(digests)))
                            if key not in license_rows:
                                license_rows[key] = license_witness(git, {revision}, {name: digests})[0]
                            evidence.append(license_rows[key])
                else:
                    evidence = []
                found = all(r["record_id"] in source_rows for r in pair)
                materialized += found
                missing += not found
                flags = [component for component in p["file_path"].lower().split("/")[:-1]
                         if component in {"vendor", "vendored", "third_party", "third-party", "external", "deps"}]
                scope = ("manual_file_scope_check_required" if not flags else "vendored_or_external_path_requires_review")
                pair_rows.append({"pair_id": entry["pair_id"], "record_ids": entry["record_ids"],
                    "priority": entry["priority"], "source": entry["source"], "language": entry["language"],
                    "subject_file": p["file_path"], "revisions": sorted(revisions),
                    "recorded_licenses": {name: sorted(digests) for name, digests in sorted(recorded.items())},
                    "observations": [[o["revision"], o["file"], o["status"]] for o in evidence],
                    "rights_blockers": sorted({b for _, blockers in gates for b in blockers}),
                    "code_state": ("verified_excerpts" if found else "reserve_not_opened" if not entry["priority"]
                                   else "cleared_but_unavailable_or_identity_refused" if cleared else "not_opened_rights"),
                    "applicability": scope})
        counts["cache_repository_present"] += repo_cache
        counts["verified_excerpt_pairs"] += materialized
        for o in license_rows.values():
            counts[o["status"]] += 1
        counts["scope_review_signaled_pairs"] += sum(
            r["applicability"] == "vendored_or_external_path_requires_review" for r in pair_rows)
        previous = original.get(repo)
        decision = [{"decision": previous["decision"], "license_file": previous.get("license_file"),
                     "reviewed_license_sha256": previous.get("license_file_sha256"),
                     "other_reviewed_hashes": previous.get("additional_license_file_sha256s", [])}] if previous else []
        result.append({"repository": repo, "cache_state": cache_note,
                       "existing_governance_evidence": decision, "pairs": pair_rows,
                       "license_bytes_observations": list(license_rows.values()),
                       "verified_pairs": materialized, "not_verified_pairs": missing})
    return rows, summary, result, dict(counts)


def _dist(values):
    values = list(values)
    return {"count": len(values), "median": median(values) if values else None,
            "min": min(values, default=None), "max": max(values, default=None)}


def _metadata_profile(rows):
    by_decision = Counter(r["label"]["decision"] for r in rows)
    # This is the best constant prediction per known source on the same
    # descriptors, a shortcut potential, not a held-out model accuracy.
    origins = defaultdict(Counter)
    for r in rows:
        origins[r["provenance"]["code_source_id"]][r["label"]["decision"]] += 1
    return {"records": len(rows), "labels": dict(by_decision),
            "by_language": dict(Counter(r["label"]["language"] for r in rows)),
            "cwe": dict(Counter(r["label"]["cwe"] for r in rows if r["label"]["cwe"])),
            "code_lines": {label: _dist(r["label"]["lines"] for r in rows if r["label"]["decision"] == label)
                           for label in sorted(by_decision)},
            "repositories": len({r["provenance"]["repository_key"] for r in rows}),
            "max_records_per_repo": max(Counter(r["provenance"]["repository_key"] for r in rows).values(), default=0),
            "source_label_counts": {k: dict(v) for k, v in sorted(origins.items())},
            "source_majority_in_sample": sum(max(v.values()) for v in origins.values()) / len(rows) if rows else None,
            "overall_majority": max(by_decision.values()) / len(rows) if rows else None,
            "complete_pairs": sum(v == {"finding", "no_finding"} for v in _pair_labels(rows).values())}


def _pair_labels(rows):
    result = defaultdict(set)
    for r in rows:
        if r["pair_id"]:
            result[r["pair_id"]].add(r["label"]["decision"])
    return result


def _lexical_split_screen(rows, references):
    table = defaultdict(list)
    for row in references:
        inp = row["input"]
        tokens = normalized_tokens(inp["language"], inp["code"])
        table[inp["language"]].append((row.get("family_id"), tokens, shingles(tokens)))
    exact = near = within = 0
    for row in rows:
        inp = row["input"]
        tokens = normalized_tokens(inp["language"], inp["code"])
        grams = shingles(tokens)
        for group, old, grams_old in table[inp["language"]]:
            overlap = len(grams & grams_old)
            close = bool(overlap and overlap >= .90 * (len(grams) + len(grams_old) - overlap))
            if group and group == row.get("family_id"):
                within += close
            else:
                exact += tokens == old
                near += close and tokens != old
        # Append to compare each within-set pair once, when not in references.
        table[inp["language"]].append((row.get("family_id"), tokens, grams))
    return {"exact_outside_family": exact, "near_outside_family_0_90": near, "near_inside_family_0_90": within}


def _visible_profile(rows, tokenizer=None):
    from sentinel.train import e2plus as training
    profile = {"count": len(rows), "context_nonempty": sum(bool(r["input"]["context"]) for r in rows),
               "unit_file_names": sum(r["input"]["file"].startswith("snippet.") for r in rows),
               "languages": dict(Counter(r["input"]["language"] for r in rows)),
               "cwe": dict(Counter(r["target"]["cwe"] for r in rows if r["target"].get("cwe"))),
               "labels": dict(Counter(r["target"]["decision"] for r in rows)),
               "code_lines": {label: _dist(len(r["input"]["code"].splitlines()) for r in rows
                                           if r["target"]["decision"] == label)
                              for label in sorted({r["target"]["decision"] for r in rows})}}
    # Bounded descriptive cues only; no fit or outcome-based selection.
    profile["lexical_cues_by_label"] = {label: {
        "function_literal": sum(bool(re.search(r"func\(\)|=>\s*boolean|lambda|=>\s*\{", r["input"]["code"]))
                                for r in rows if r["target"]["decision"] == label),
        "has_comment": sum(bool(re.search(r"(?m)^\s*(?:#|//|/\*)", r["input"]["code"]))
                           for r in rows if r["target"]["decision"] == label),
        "mentions_expected": sum(bool(re.search(r"\bexpected\b", r["input"]["code"]))
                                  for r in rows if r["target"]["decision"] == label),
    } for label in profile["labels"]}
    if tokenizer and rows:
        encoded = training.encode(tokenizer, [render.to_chat_example(r) for r in rows])
        profile["prompt_tokens"] = _dist(e.prompt_tokens for e in encoded)
        profile["response_tokens"] = _dist(len(e.input_ids) - e.prompt_tokens for e in encoded)
        profile["decision_share"] = training.decision_shares(encoded)
    return profile


def _historical_metadata_screen(authored):
    # Read the committed metadata only. The use of historic content hashes is
    # an exclusion check; no protected code or labels are given to the corpus.
    code_hashes, normalized_hashes = set(), set()
    for row in authored:
        inp = row["input"]
        code_hashes.add(sha256(inp["code"].encode()).hexdigest())
        normalized_hashes.add(sha256(" ".join(normalized_tokens(inp["language"], inp["code"])).encode()).hexdigest())
    matched = 0
    for version, expected in enumerate(e2plus.MANIFEST_DIGESTS, 1):
        path = safe_local_path(e2plus.PROJECT_ROOT / f"data/garden/seed_v{version}/manifest.jsonl")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("the historical exclusion metadata differs from its frozen identity")
        for line in raw.splitlines():
            prov = json.loads(line)["provenance"]
            matched += (prov.get("content_sha256") in code_hashes or prov.get("normalized_sha256") in normalized_hashes)
    if matched:
        raise ValueError("authored examples overlap historical Garden exclusion metadata")
    return {"manifests": len(e2plus.MANIFEST_DIGESTS), "exact_or_normalized_identity_overlap": matched,
            "protected_source_reads": 0}


def quality(tokenizer_dir=None):
    from sentinel.train import e2plus as training
    catalog, pairs = e2plus.catalog()
    manifest = e2plus.PROJECT_ROOT / "data/garden/seed_v6/manifest.jsonl"
    raw = safe_local_path(manifest).read_bytes()
    if sha256(raw).hexdigest() != e2plus.MANIFEST_DIGESTS[-1]:
        raise ValueError("E2 metadata identity differs")
    baseline_meta = [row for line in raw.splitlines() if (row := json.loads(line))["split"] == "train"
                     and row["governance"]["approval_status"] == "training_approved" and row.get("evaluation_role") == "training"]
    _, families, groups = e2plus_authored.load_dataset()
    authored = [e2plus_authored.as_render_record(r) | {"family_id": r["family_id"]} for group in groups.values()
                for r in group.values() if r["split"] == "candidate_train"]
    optional_eval = [e2plus_authored.as_render_record(r) | {"family_id": r["family_id"]} for group in groups.values()
                     for r in group.values() if r["split"] == "authored_eval_only"]
    original = e2plus.cleanroom()[0]
    v1 = [{"record_id": r["record_id"], "input": {"file": "snippet." + e2plus.LANGUAGES[r["language"]],
           "context": "", "language": r["language"], "code": r["code"]},
           "target": {"decision": "no_finding", "evidence": r["evidence"]}} for r in original]
    tokenizer = training.load_tokenizer(tokenizer_dir) if tokenizer_dir else None
    status, e2_rows = "private_baseline_export_unavailable", []
    if (e2plus.load_config(e2plus.GARDEN).workdir / "train.jsonl").is_file():
        bundle = training.load_base().verified_records
        e2_rows = bundle.train
        status = "verified_exact_v6"
    cross = _lexical_split_screen(optional_eval, authored)
    if cross["exact_outside_family"]:
        raise ValueError("exact normalized authored duplication crosses family boundaries")
    v6_snippet_names = sum(bool(re.fullmatch(r"snippet\.(?:py|js|ts|go)", r["provenance"]["file_path"].split("/")[-1]))
                           for r in baseline_meta)
    return {"version": VERSION,
            "baseline_e2_metadata": _metadata_profile(baseline_meta),
            "upstream_priority_metadata": _metadata_profile([r for entry, pair in zip(catalog["pairs"], pairs, strict=True)
                                                           for r in pair if entry["priority"]]),
            "upstream_input_shift": {"planned_file": "language-specific snippet.ext", "context_nonempty": False,
                                     "response": "requires independent evidence; no measured length claims before review"},
            "filename_origin_probe": {"rule": "snippet extension signals a normalized new example",
                "e2_v6_files_marked": v6_snippet_names, "e2_v6_files": len(baseline_meta),
                "planned_upstream_marked": 2 * sum(e["priority"] for e in catalog["pairs"])},
            "baseline_input_status": status,
            "baseline_e2_visible": _visible_profile(e2_rows, tokenizer) if e2_rows else None,
            "authored_v1": _visible_profile(v1, tokenizer),
            "authored_v2_candidate": _visible_profile(authored, tokenizer),
            "authored_v2_split_counts": dict(Counter(s["split"] for s in families.values())),
            "authored_v2_near_duplicate_screen": cross,
            "authored_v2_historical_exclusion_screen": _historical_metadata_screen(authored + optional_eval),
            "authored_v2_vs_v1": _lexical_split_screen(authored, v1),
            "authored_v2_vs_e2": _lexical_split_screen(authored, e2_rows) if e2_rows else None,
            "authored_v2_missing_dependency_parameter": sum(not s.get("fact_symbol") for s in families.values()),
            "authored_v2_eligible": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rights", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows, summary, repositories, evidence = consolidated(args.rights)
    data = quality(args.tokenizer_dir)
    output = safe_local_path(args.out)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    doc = {"version": VERSION, "intake": summary, "evidence_counts": evidence, "data_quality": data,
           "repositories": repositories, "records": rows, "ledger": {"version": e2plus.VERSION,
               "intake_sha256": summary["intake_sha256"], "reviews": [
                   {"record_id": r["record_id"], "binding_sha256": r["binding_sha256"], "status": "pending"} for r in rows]}}
    publish_private_json(doc, output)
    print(json.dumps({k: doc[k] for k in ("version", "intake", "evidence_counts", "data_quality")}, sort_keys=True))


if __name__ == "__main__":
    main()
