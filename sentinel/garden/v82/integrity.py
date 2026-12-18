"""The v8.2 analysis: pure functions over `inputs.Inputs` (no file access, deterministic).

Evidence kinds, kept apart everywhere:

- mechanical_validation: manifest hashes, strict parsing, schema, identity, label/target consistency, twin pairing.
  Says that a record is well-formed and internally consistent, nothing about whether its label is true.
- automated_assessment: static mechanism evidence (Tier B catalog matching) and the AI-assisted review sample of
  Garden v8. Automated judgments, never human verification.
- execution_evidence: a PoC or the fix's own regression test fails on the vulnerable tree and passes after the fix
  (Tier A, or the v8.1 Tier-A outcomes recorded as evidence only).
- independent_human_review: a committed attestation of an independent human reviewer bound to the record's SHA-256
  (data/garden/v82/reviews). None exists.

Review status of each record, first match wins:

    quarantined             an owner-approved quarantine excludes the line
    disputed                contradictory annotations without an approved resolution (identical input with other
                            decisions; a proposed but unapproved quarantine), or an attestation rejecting the label
    unresolved              evidence questions the label without settling it: identical code in another family
                            with another decision, an execution outcome that does not support the label, an
                            attestation marked uncertain, or a record that fails mechanical validation
    independently_reviewed  an attestation confirms the label
    mechanically_verified   a finding/no_finding detection label backed by execution evidence for its property
    automatically_generated everything else: labels derived from the fix history (or generated analyses) with
                            mechanical validation, and at most automated assessment
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from typing import Any

from sentinel import strict_json
from sentinel.garden.v82 import VERSION
from sentinel.garden.v82.inputs import EXPORT_FILES, Inputs, Row

TASKS = ("detection", "semantic")
TIERS = ("A", "B", "C")
DECISIONS = ("finding", "no_finding", "abstain")
LANGUAGES = ("python", "javascript", "typescript", "go")
CONDITIONS = ("A_isolated", "B_context")
VARIANT_DECISION = {"vulnerable": "finding", "corrected": "no_finding", "insufficient": "abstain"}
RECORD_KEYS = {"record_id", "family_id", "pair_id", "task", "tier", "split", "language", "variant", "decision",
               "weight", "source", "messages", "control_target"}
SEMANTIC_SUFFIX = ":semantic"
SEMANTIC_KEYS = ("security_property", "inputs", "data_flow", "conditions", "safeguards_observed", "safeguards_missing",
                 "decision", "cwe", "locations", "uncertainty")
STATUSES = ("quarantined", "disputed", "unresolved", "independently_reviewed", "mechanically_verified",
            "automatically_generated")
ATTESTATION_VERSION = "garden-v82-review-1"
ATTESTATION_VERDICTS = {"label_confirmed": "independently_reviewed", "label_rejected": "disputed",
                        "uncertain": "unresolved"}
NEAR_DUPLICATE = 0.8          # 5-token shingle Jaccard of the code section, across families
CROSS_SPLIT_SIMILARITY = 0.7  # the v8 leakage gate's threshold
MINHASH_PERMUTATIONS, MINHASH_BANDS, MINHASH_SEED = 64, 16, 20261216
EXAMPLES = 20
_LINE_NUMBER = re.compile(r"^\s*\d+ \| ?")
_TOKEN = re.compile(r"\w+|[^\w\s]")
_SHA = re.compile(r"^[0-9a-f]{40}$")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_section(user: str) -> str:
    """The analysed code of a prompt (after `Code:`), without the line-number gutter and trailing blanks."""
    head, sep, body = user.partition("\nCode:\n")
    body = body if sep else user
    return "\n".join(_LINE_NUMBER.sub("", line).rstrip() for line in body.split("\n")).strip("\n")


def shingles(text: str, k: int = 5) -> frozenset[int]:
    tokens = _TOKEN.findall(text)
    grams = [" ".join(tokens[i:i + k]) for i in range(max(1, len(tokens) - k + 1))] if tokens else [""]
    return frozenset(int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "big") for g in grams)


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def similar_pairs(units: dict[Any, frozenset[int]], threshold: float) -> list[tuple[Any, Any, float]]:
    """Pairs of units with Jaccard >= threshold: MinHash/LSH candidates (fixed seed), each verified exactly.
    Deterministic; may miss pairs only far below the band threshold (about 0.5 for 16 bands of 4)."""
    keys = sorted(units, key=repr)
    prime = (1 << 61) - 1
    rnd = random.Random(MINHASH_SEED)
    coefficients = [(rnd.randrange(1, prime), rnd.randrange(0, prime)) for _ in range(MINHASH_PERMUTATIONS)]
    signatures = [[min((a * x + b) % prime for x in units[k]) for a, b in coefficients] for k in keys]
    rows = MINHASH_PERMUTATIONS // MINHASH_BANDS
    candidates: set[tuple[int, int]] = set()
    for band in range(MINHASH_BANDS):
        buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for index, signature in enumerate(signatures):
            buckets[tuple(signature[band * rows:(band + 1) * rows])].append(index)
        for members in buckets.values():
            candidates.update(itertools.combinations(members, 2))
    out = []
    for i, j in sorted(candidates):
        score = jaccard(units[keys[i]], units[keys[j]])
        if score >= threshold:
            out.append((keys[i], keys[j], round(score, 4)))
    return out


class _UnionFind:
    def __init__(self, items) -> None:
        self.parent = {item: item for item in items}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> list[list[Any]]:
        out: dict[Any, list[Any]] = defaultdict(list)
        for item in self.parent:
            out[self.find(item)].append(item)
        return sorted((sorted(g) for g in out.values()), key=lambda g: (-len(g), g))


# ---------------------------------------------------------------------------------------------- record checks
def _target_decision(text: Any) -> str | None:
    try:
        value = strict_json.loads(text) if isinstance(text, str) else None
    except ValueError:
        return None
    return value.get("decision") if isinstance(value, dict) else None


def record_problems(row: Row) -> list[str]:
    """Mechanical validation of one record (empty when it passes): strict JSON, v8 export contract, identity,
    label/target consistency and, for semantic records, the analysis-object contract."""
    if row.record is None:
        return [f"malformed:{row.error}"]
    r = row.record
    problems = []
    if set(r) != RECORD_KEYS:
        problems.append("schema:keys")
        return problems
    rid, family = r["record_id"], r["family_id"]
    if not isinstance(rid, str) or not isinstance(family, str):
        return ["schema:identity_type"]
    parts = rid.split(":")
    semantic = r["task"] == "semantic"
    expected_parts = 4 if semantic else 3
    if (len(parts) != expected_parts or parts[0] != family or parts[1] != r["variant"] or parts[2] not in CONDITIONS
            or (semantic and parts[3] != "semantic")):
        problems.append("identity:record_id_structure")
    if r["split"] != row.split:
        problems.append("schema:split_differs_from_file")
    if r["task"] not in TASKS or r["tier"] not in TIERS or r["language"] not in LANGUAGES:
        problems.append("schema:domain")
    if r["variant"] not in VARIANT_DECISION:
        problems.append("schema:variant")
    weight = r["weight"]
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 < float(weight) <= 10:
        problems.append("schema:weight")
    messages = r["messages"]
    if (not isinstance(messages, list) or len(messages) < 2
            or not all(isinstance(m, dict) and set(m) == {"role", "content"} and isinstance(m["content"], str)
                       for m in messages)
            or messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user"):
        problems.append("schema:messages")
        return problems
    expected = VARIANT_DECISION.get(r["variant"])
    if semantic:
        if r["decision"] is not None or r["control_target"] is not None or r["pair_id"] is not None:
            problems.append("label:semantic_carries_detection_fields")
        try:
            body = strict_json.loads(messages[-1]["content"])
        except ValueError:
            body = None
        if not isinstance(body, dict) or tuple(body) != SEMANTIC_KEYS:
            problems.append("label:semantic_object_keys")
        elif body["decision"] != expected:
            problems.append("label:semantic_decision_differs_from_variant")
        elif (body["cwe"] is None) != (body["decision"] != "finding"):
            problems.append("label:semantic_cwe_rule")
    else:
        if r["decision"] != expected:
            problems.append("label:decision_differs_from_variant")
        if _target_decision(messages[-1]["content"]) != r["decision"]:
            problems.append("label:target_decision_differs")
        if _target_decision(r["control_target"]) != r["decision"]:
            problems.append("label:control_target_decision_differs")
    return problems


def _decision(record: dict[str, Any]) -> str | None:
    if record["task"] == "detection":
        return record["decision"]
    return _target_decision(record["messages"][-1]["content"])


# ---------------------------------------------------------------------------------------------- the build
def analyse(inputs: Inputs) -> dict[str, Any]:
    """Everything v8.2 derives: {"ledger": [...], "audit": {...}, "accounting": {...}, "exclusions": {...},
    "comparison": {...}}."""
    rows = inputs.rows
    checks: list[dict[str, Any]] = []

    def check(name: str, kind: str, ok: bool | str | None, count: Any, method: str, examples: list[Any] | None = None,
              note: str | None = None) -> None:
        """ok: True pass, False fail, None info (a finding, not a requirement), or "warn" (a requirement met only
        in a weaker form; listed separately, never hidden among the passes)."""
        checks.append({"check": name, "evidence_kind": kind,
                       "status": ok if isinstance(ok, str) else "info" if ok is None else ("pass" if ok else "fail"),
                       "count": count,
                       "method": method, **({"examples": sorted(examples, key=repr)[:EXAMPLES]} if examples else {}),
                       **({"note": note} if note else {})})

    # --- manifest ------------------------------------------------------------------------------------------
    manifest, files = inputs.manifest, inputs.files
    file_mismatch = [name for name in EXPORT_FILES
                     if (manifest.get("files") or {}).get(name) != {"sha256": files[name]["sha256"],
                                                                    "records": files[name]["lines"]}]
    check("manifest_file_hashes", "mechanical_validation", not file_mismatch, len(file_mismatch),
          "SHA-256 and line count of each export file against the export manifest", file_mismatch)
    manifest_records = manifest.get("records") or {}
    line_ids = [r.record["record_id"] for r in rows if r.record is not None and isinstance(r.record.get("record_id"), str)]
    hash_mismatch = [f"{r.split}:{r.line}" for r in rows
                     if r.record is None or manifest_records.get(r.record.get("record_id")) != r.sha256]
    missing_from_files = sorted(set(manifest_records) - set(line_ids))
    check("manifest_record_hashes", "mechanical_validation", not hash_mismatch and not missing_from_files
          and len(manifest_records) == len(rows), {"lines": len(rows), "manifest_records": len(manifest_records),
                                                  "mismatched_lines": len(hash_mismatch),
                                                  "manifest_records_without_line": len(missing_from_files)},
          "every line's SHA-256 equals its manifest entry, and every manifest entry has exactly one line",
          hash_mismatch + missing_from_files)
    duplicate_ids = sorted(k for k, n in Counter(line_ids).items() if n > 1)
    check("record_ids_unique", "mechanical_validation", not duplicate_ids, len(duplicate_ids),
          "record_id unique across both splits (the manifest is keyed by it)", duplicate_ids)

    # --- per-record mechanical validation --------------------------------------------------------------------
    problems = {(r.split, r.line): record_problems(r) for r in rows}
    failing = {k: v for k, v in problems.items() if v}
    check("record_contract", "mechanical_validation", not failing, len(failing),
          "strict JSON (no duplicate keys or non-finite numbers), the v8 export contract, record identity, label "
          "versus variant, target and control-target decisions, the semantic analysis-object contract",
          [f"{s}:{n} {','.join(v)}" for (s, n), v in failing.items()])
    valid = [r for r in rows if not problems[(r.split, r.line)]]
    by_id = {r.record["record_id"]: r for r in valid}
    missing_twins = sorted(rid for rid, r in by_id.items() if r.record["task"] == "semantic"
                           and (rid.removesuffix(SEMANTIC_SUFFIX) not in by_id
                                or by_id[rid.removesuffix(SEMANTIC_SUFFIX)].split != r.split))
    check("semantic_twins", "mechanical_validation", not missing_twins, len(missing_twins),
          "every X:semantic record has its detection twin X in the same split", missing_twins)

    # --- provenance --------------------------------------------------------------------------------------------
    families = inputs.families
    export_families: dict[str, list[Row]] = defaultdict(list)
    for r in valid:
        export_families[r.record["family_id"]].append(r)
    unregistered = sorted(f for f in export_families if f not in families)
    check("family_registration", "mechanical_validation", not unregistered, len(unregistered),
          "every exported family has a committed register entry (v8 families.jsonl or the v8.1 intake list)",
          unregistered)
    register_mismatch = []
    for fid, members in export_families.items():
        reg = families.get(fid)
        if reg is None:
            continue
        for r in members:
            rec = r.record
            if (reg["split"] != r.split or reg["tier"] != rec["tier"]
                    or (reg["language"] is not None and reg["language"] != rec["language"])
                    or (reg["source"] is not None and reg["source"] != rec["source"])):
                register_mismatch.append(rec["record_id"])
    check("register_consistency", "mechanical_validation", not register_mismatch, len(register_mismatch),
          "split, tier, language and source of every record equal its family's register", register_mismatch)
    exported = {f: families[f] for f in export_families if f in families}
    abbreviated = sorted(f for f, reg in exported.items() if any(not _SHA.match(c) for c in reg["fix_commits"]))
    no_commit = sorted(f for f, reg in exported.items() if not reg["fix_commits"])
    unpinned = [f for f in abbreviated if not exported[f]["content_pinned"]]
    # an abbreviated commit is a provenance gap; with the analysed file pinned by SHA-256 the content is still fixed
    check("source_revisions", "mechanical_validation",
          False if no_commit or unpinned else ("warn" if abbreviated else True), {
        "families": len(exported), "fix_commit_recorded_exactly": sum(reg["fix_commit_recorded"] for reg in exported.values()),
        "only_candidate_commits_committed": sum(not reg["fix_commit_recorded"] for reg in exported.values()),
        "abbreviated_commit": len(abbreviated), "without_commit": len(no_commit),
        "content_pinned_by_file_sha256": sum(reg["content_pinned"] for reg in exported.values())},
          "fix commits are full 40-hex SHAs; the v8 register records the commit each family was built from, the "
          "committed v8.1 intake list only the advisory's candidate commits (the used one is in the private register)",
          abbreviated + no_commit)
    commit_families: dict[str, set[str]] = defaultdict(set)
    alias_families: dict[str, set[str]] = defaultdict(set)
    for fid, reg in exported.items():
        for c in reg["fix_commits"]:
            commit_families[c].add(fid)
        for a in reg["aliases"]:
            alias_families[a].add(fid)
    shared_commits = {c: sorted(fs) for c, fs in commit_families.items() if len(fs) > 1}
    shared_aliases = {a: sorted(fs) for a, fs in alias_families.items() if len(fs) > 1}
    check("shared_fix_commits", "mechanical_validation", None, len(shared_commits),
          "families built from the same fix commit (distinct advisories may share one commit)",
          [f"{c}: {' '.join(fs)}" for c, fs in shared_commits.items()])
    check("shared_advisory_aliases", "mechanical_validation", not shared_aliases, len(shared_aliases),
          "no advisory, CVE or GHSA identifier belongs to two families", [f"{a}: {' '.join(fs)}" for a, fs in shared_aliases.items()])

    # --- rights --------------------------------------------------------------------------------------------------
    rights_problems = sorted(f for f, reg in exported.items() if reg["rights"]["status"] != "owner_approved")
    licenses = Counter(reg["rights"].get("license") or "unknown" for reg in exported.values())
    constraints = Counter((reg["rights"].get("terms"), reg["rights"].get("redistribution")) for reg in exported.values())
    check("rights", "owner_rights_decision", not rights_problems, {
        "families_with_owner_training_approval": len(exported) - len(rights_problems),
        "families_without": len(rights_problems), "licenses": dict(sorted(licenses.items())),
        "terms_and_redistribution": {f"{t} / {d}": n for (t, d), n in sorted(constraints.items(), key=repr)}},
          "each family's repository has the owner's recorded decision `approved_for_training` (a human rights and "
          "licensing decision, not an annotation review); the license file was bound at the used revision by the "
          "intake at build time and is not re-checked here (the trees are not materialized)", rights_problems,
          note="redistribution_status is `not_redistributed` for every approval: the dataset and derived "
               "artifacts are for this project only")

    # --- duplicates, contradictions, code identity -------------------------------------------------------------
    prompt_groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in valid:
        prompt = _sha(json.dumps(r.record["messages"][:-1], sort_keys=True, ensure_ascii=False))
        prompt_groups[(r.split, prompt)].append(r)
    identical_conflicts, identical_same = [], []
    for members in prompt_groups.values():
        if len(members) > 1:
            (identical_conflicts if len({_decision(m.record) for m in members}) > 1 else identical_same).append(members)
    detection_units: dict[tuple[str, str], dict[str, Any]] = {}
    for r in valid:
        rec = r.record
        if rec["task"] != "detection":
            continue
        unit = (rec["family_id"], rec["variant"])
        code = code_section(rec["messages"][-2]["content"])
        entry = detection_units.setdefault(unit, {"split": r.split, "decision": rec["decision"], "codes": set()})
        entry["codes"].add(_sha(code))
        entry.setdefault("text", code)
    code_owners: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for unit, entry in detection_units.items():
        for digest in entry["codes"]:
            code_owners[digest].add(unit)
    code_conflict_units, code_duplicate_units = set(), set()
    code_conflicts, code_duplicates = [], []
    for digest, owners in sorted(code_owners.items()):
        if len({u[0] for u in owners}) < 2:
            continue
        decisions = {detection_units[u]["decision"] for u in owners}
        label = " ".join(f"{f}:{v}={detection_units[(f, v)]['decision']}" for f, v in sorted(owners))
        if len(decisions) > 1:
            code_conflict_units |= owners
            code_conflicts.append(label)
        else:
            code_duplicate_units |= owners
            code_duplicates.append(label)
    near = similar_pairs({u: shingles(e["text"]) for u, e in detection_units.items()}, CROSS_SPLIT_SIMILARITY)
    near_cross_family = [(a, b, s) for a, b, s in near if a[0] != b[0]]
    near_dup = [(a, b, s) for a, b, s in near_cross_family if s >= NEAR_DUPLICATE]
    cross_split_near = [(a, b, s) for a, b, s in near_cross_family if detection_units[a]["split"] != detection_units[b]["split"]]

    # a quarantine names physical lines of one train file: it applies only to the file it is bound to (on any other
    # file its line numbers point at unrelated records; `quarantines_reverified` then fails)
    bound = [q for q in inputs.quarantines if q["train_sha256"] == files["train.jsonl"]["sha256"]]
    approved_quarantine_lines = {n for q in bound if q["approved"] for g in q["groups"] for n in g}
    proposed_quarantine_lines = {n for q in bound if not q["approved"] for g in q["groups"] for n in g}
    uncovered = [m for members in identical_conflicts for m in members
                 if not (m.split == "train" and m.line in approved_quarantine_lines | proposed_quarantine_lines)]
    check("identical_input_contradictions", "mechanical_validation", not uncovered, {
        "groups": len(identical_conflicts), "records": sum(len(m) for m in identical_conflicts),
        "not_covered_by_a_quarantine": len(uncovered)},
          "records of one split with identical system and user messages but different decisions; each must be "
          "covered by a quarantine (approved or proposed)",
          [" ".join(f"{m.record['record_id']}={_decision(m.record)}" for m in g) for g in identical_conflicts])
    check("identical_input_duplicates", "mechanical_validation", None, {
        "groups": len(identical_same), "records_beyond_the_first": sum(len(m) - 1 for m in identical_same)},
          "identical system and user messages with the same decision (repeated supervision, reduced independence)",
          [" ".join(m.record["record_id"] for m in g) for g in identical_same])
    check("code_identity_label_conflicts", "automated_assessment", None, {
        "code_texts": len(code_conflicts), "units": len(code_conflict_units)},
          "the same analysed code (normalized, line numbers removed) in detection units of different families with "
          "different decisions; the prompts differ in file or context, so the exact-input check cannot see them. "
          "Labels are property-scoped (fix history) while the detection prompt asks for any weakness",
          code_conflicts)
    check("code_identity_duplicates", "automated_assessment", None, {
        "code_texts": len(code_duplicates), "units": len(code_duplicate_units)},
          "the same analysed code in detection units of different families with the same decision", code_duplicates)
    check("near_duplicates_across_families", "automated_assessment", None, {
        "pairs": len(near_dup), "units": len({u for a, b, _ in near_dup for u in (a, b)}),
        "with_different_decisions": sum(detection_units[a]["decision"] != detection_units[b]["decision"] for a, b, _ in near_dup)},
          f"5-token shingle Jaccard >= {NEAR_DUPLICATE} between the code of detection units of different families "
          f"(MinHash/LSH candidates, seed {MINHASH_SEED}, verified exactly)",
          [f"{a[0]}:{a[1]} {b[0]}:{b[1]} {s}" for a, b, s in near_dup])

    # --- split separation ---------------------------------------------------------------------------------------
    by_split: dict[str, dict[str, set[str]]] = {s: defaultdict(set) for s in ("train", "validation")}
    for fid, members in export_families.items():
        split = members[0].split
        reg = families.get(fid) or {}
        by_split[split]["families"].add(fid)
        if reg:
            by_split[split]["repositories"].add(reg["repository_key"].lower())
            by_split[split]["aliases"] |= set(reg["aliases"])
            by_split[split]["fix_commits"] |= set(reg["fix_commits"])
    for (split, prompt), members in prompt_groups.items():
        by_split[split]["prompts"].add(prompt)
    for unit, entry in detection_units.items():
        by_split[entry["split"]]["code"] |= entry["codes"]
    overlaps = {key: sorted(by_split["train"][key] & by_split["validation"][key])
                for key in ("families", "repositories", "aliases", "fix_commits", "prompts", "code")}
    family_split_mixed = sorted(f for f, members in export_families.items() if len({m.split for m in members}) > 1)
    check("split_separation", "mechanical_validation",
          not any(overlaps.values()) and not family_split_mixed and not cross_split_near,
          {**{k: len(v) for k, v in overlaps.items()}, "families_in_both_files": len(family_split_mixed),
           f"code_pairs_jaccard_ge_{CROSS_SPLIT_SIMILARITY}": len(cross_split_near)},
          "train and validation share no family, repository, advisory alias, fix commit, identical prompt, identical "
          f"code or code pair with Jaccard >= {CROSS_SPLIT_SIMILARITY}",
          [*(f"{k}: {v}" for k, vs in overlaps.items() for v in vs), *family_split_mixed])
    validation_families = sorted(by_split["validation"]["families"])
    outside_frozen = sorted(set(validation_families) - set(inputs.eval_families))
    check("validation_is_frozen_evaluation_families", "mechanical_validation", not outside_frozen, {
        "validation_families": len(validation_families), "frozen_v8_evaluation_families": len(inputs.eval_families),
        "outside_the_frozen_list": len(outside_frozen)},
          "every validation family is one of the v8 evaluation families frozen before training", outside_frozen,
          note="protected cohorts (C1/C2, sealed confirmation, holdout) are disjoint by the frozen split policy; "
               "they are protected material and were not read")

    # --- evidence per family -------------------------------------------------------------------------------------
    attested: dict[str, list[dict[str, Any]]] = defaultdict(list)
    attestation_problems = []
    for doc in inputs.attestations:
        if (doc.get("version") != ATTESTATION_VERSION or doc.get("human") is not True
                or doc.get("independent_of_implementation") is not True
                or not all(isinstance(doc.get(k), str) and doc[k] for k in ("reviewer_id", "qualification", "reviewed_at", "method"))):
            attestation_problems.append(f"{doc.get('file')}: not a valid independent human review attestation")
            continue
        for item in doc.get("items") or []:
            row = by_id.get(item.get("record_id"))
            if row is None or item.get("record_sha256") != row.sha256 or item.get("verdict") not in ATTESTATION_VERDICTS:
                attestation_problems.append(f"{doc.get('file')}: {item.get('record_id')} is not bound to the current record")
                continue
            attested[item["record_id"]].append({"verdict": item["verdict"], "file": doc.get("file")})
    check("independent_human_review", "independent_human_review", not attestation_problems, {
        "attestation_files": len(inputs.attestations), "records_attested": len(attested),
        "rejected_attestations": len(attestation_problems)},
          f"committed attestations (version {ATTESTATION_VERSION}, human, independent of the implementation, bound "
          "to each record's SHA-256); automated or AI-assisted reviews never count", attestation_problems,
          note=None if attested else "no independent human review of any annotation exists")
    ai_families = {f: v for f, v in inputs.ai_review.items() if f in export_families}
    current_train_sha = files["train.jsonl"]["sha256"]
    check("ai_assisted_review_scope", "automated_assessment", None, {
        "families_sampled": len(inputs.ai_review), "of_them_in_this_export": len(ai_families),
        "verdicts": dict(sorted(Counter(v["verdict"] for v in ai_families.values()).items())),
        "reviewed_this_export": sum(v["reviewed_export_sha256"] == current_train_sha for v in ai_families.values())},
          "the Garden v8 AI-assisted review sample: automated assessment of an earlier export version; it is "
          "recorded per family and never counted as human review")

    family_execution: dict[str, dict[str, Any]] = {}
    for fid, reg in exported.items():
        family_execution[fid] = reg["execution"]
    newer_than_tier = sorted(f for f, e in family_execution.items()
                             if e.get("status") == "verified_property_difference" and exported[f]["tier"] != "A")
    check("execution_evidence", "execution_evidence", None, {
        "families": dict(sorted(Counter(e.get("status") or "none" for e in family_execution.values()).items())),
        "verified_but_export_tier_not_A": len(newer_than_tier)},
          "the verifier outcome per family: a PoC or the fix's regression test fails on the vulnerable tree and passes "
          "after the original fix (`verified_property_difference`); v8.1 outcomes are evidence only and were never "
          "folded into the frozen export's tier", newer_than_tier)

    # --- the ledger --------------------------------------------------------------------------------------------
    quarantine_of: dict[int, dict[str, Any]] = {}
    for q in sorted(bound, key=lambda q: q["approved"]):  # an approved quarantine wins over a proposal
        for group in q["groups"]:          # that repeats its lines (the multi-task extension contains quarantine v1)
            for n in group:
                quarantine_of[n] = q
    code_conflict_unit_set = set(code_conflict_units)
    duplicate_prompt_ids = {m.record["record_id"] for g in identical_same for m in g}
    conflict_prompt_ids = {m.record["record_id"] for g in identical_conflicts for m in g}
    near_dup_units = {u for a, b, _ in near_dup for u in (a, b)}
    ledger = []
    for r in rows:
        key = (r.split, r.line)
        rec = r.record or {}
        rid = rec.get("record_id") if isinstance(rec.get("record_id"), str) else f"{r.split}:{r.line}"
        fid, task, variant = rec.get("family_id"), rec.get("task"), rec.get("variant")
        condition = rid.split(":")[2] if rid.count(":") >= 2 else None
        reg = families.get(fid) if isinstance(fid, str) else None
        unit = (fid, variant)
        issues = [*problems[key]]
        evidence: dict[str, Any] = {"mechanical_validation": "fail" if problems[key] else "pass",
                                    "automated_assessment": [], "execution": None, "independent_human_review": None}
        if reg is not None:
            if reg["tier"] == "B":
                evidence["automated_assessment"].append("static_mechanism")
            if fid in ai_families:
                v = ai_families[fid]
                evidence["automated_assessment"].append(
                    f"ai_assisted_review:{v['verdict']}" + ("" if v["reviewed_export_sha256"] == current_train_sha
                                                           else ":earlier_export"))
            execution = reg["execution"]
            evidence["execution"] = execution.get("status")
            if execution.get("status") == "verified_property_difference" and reg["tier"] != "A":
                issues.append("execution_evidence_newer_than_export_tier")
            if any(not _SHA.match(c) for c in reg["fix_commits"]):
                issues.append("abbreviated_fix_commit")
            if any(len(commit_families[c]) > 1 for c in reg["fix_commits"]):
                issues.append("shared_fix_commit")
        if rid in duplicate_prompt_ids:
            issues.append("identical_input_same_label")
        if rid in conflict_prompt_ids:
            issues.append("identical_input_contradiction")
        if unit in code_conflict_unit_set:
            issues.append("code_identical_across_families_label_conflict")
        if unit in code_duplicate_units:
            issues.append("code_identical_across_families_same_label")
        if unit in near_dup_units:
            issues.append("near_duplicate_across_families")
        evidence["automated_assessment"].sort()
        attestation = attested.get(rid)
        if attestation:
            evidence["independent_human_review"] = sorted(a["verdict"] for a in attestation)
        # review status, first match wins (module docstring)
        q = quarantine_of.get(r.line) if r.split == "train" else None
        verdicts = set(evidence["independent_human_review"] or [])
        execution_status = evidence["execution"] or ""
        if q is not None and q["approved"]:
            status = "quarantined"
        elif q is not None or "label_rejected" in verdicts or (rid in conflict_prompt_ids):
            status = "disputed"
            if q is not None:
                issues.append("quarantine_proposed_not_approved")
        elif (problems[key] or unit in code_conflict_unit_set or execution_status == "unsupported_or_disputed"
              or "uncertain" in verdicts):
            status = "unresolved"
            if execution_status == "unsupported_or_disputed":
                issues.append(f"execution_does_not_support_label:{(reg or {}).get('execution', {}).get('reason')}")
        elif "label_confirmed" in verdicts:
            status = "independently_reviewed"
        elif (task == "detection" and variant in ("vulnerable", "corrected")
              and execution_status == "verified_property_difference"):
            status = "mechanically_verified"
        else:
            status = "automatically_generated"
        origin = ("generated_analysis" if task == "semantic" else
                  {"vulnerable": "fix_history_before_fix", "corrected": "fix_history_after_fix",
                   "insufficient": "context_withheld_by_construction"}.get(variant, "unknown"))
        ledger.append({"record_id": rid, "sha256": r.sha256, "split": r.split, "line": r.line, "task": task,
                       "family_id": fid, "variant": variant, "condition": condition,
                       "decision": _decision(rec) if not problems[key] else rec.get("decision"),
                       "label_origin": origin, "evidence": evidence, "issues": sorted(set(issues)),
                       "review_status": status})

    # --- exclusions ----------------------------------------------------------------------------------------------
    rows_at = {(r.split, r.line): r for r in rows}
    quarantine_records = []
    for q in inputs.quarantines:
        groups = []
        for group in q["groups"]:
            members = [rows_at.get(("train", n)) for n in group]
            ok = (all(m is not None and m.record is not None for m in members)
                  and len({_sha(json.dumps(m.record["messages"][:-1], sort_keys=True, ensure_ascii=False)) for m in members}) == 1
                  and len({_decision(m.record) for m in members}) > 1)
            groups.append({"lines": group, "records": [m.record["record_id"] if m and m.record else None for m in members],
                           "decisions": [_decision(m.record) if m and m.record else None for m in members],
                           "reverified_identical_input_contradiction": ok})
        quarantine_records.append({"name": q["name"], "file": q["file"], "sha256": q["sha256"],
                                   "status": "owner-approved" if q["approved"] else "PROPOSED, not approved",
                                   "decision": q["decision"], "bound_to_train_sha256": q["train_sha256"] == current_train_sha,
                                   "groups": groups})
    check("quarantines_reverified", "mechanical_validation",
          all(g["reverified_identical_input_contradiction"] for q in quarantine_records for g in q["groups"])
          and all(q["bound_to_train_sha256"] for q in quarantine_records),
          {q["name"]: len(q["groups"]) for q in quarantine_records},
          "each quarantine group is recomputed from the export: identical input, different decisions, and the file is "
          "bound to this train file")
    flagged = {(e["split"], e["line"]) for e in ledger if e["review_status"] in ("disputed", "unresolved")}
    twins = {e["record_id"]: e for e in ledger}
    proposed = set(flagged)
    for e in ledger:  # a semantic record never trains without its twin: propose both together
        if (e["split"], e["line"]) in flagged:
            other = twins.get(e["record_id"] + SEMANTIC_SUFFIX) or twins.get(e["record_id"].removesuffix(SEMANTIC_SUFFIX))
            if other is not None:
                proposed.add((other["split"], other["line"]))
    proposed -= {("train", n) for n in approved_quarantine_lines}
    propose = sorted(proposed)
    exclusions = {
        "version": VERSION,
        "quarantines": quarantine_records,
        "never_in_the_export": inputs.not_in_export,
        "proposed_by_v82": {
            "status": "PROPOSED, not approved; it changes no training run (an owner decision and a pinned exclusion "
                      "file are required, as for quarantine v1)",
            "rule": "records whose review status is disputed or unresolved, with their detection or semantic twin; "
                    "lines already in the approved quarantine are not repeated",
            "lines": {split: [n for s, n in propose if s == split] for split in ("train", "validation")},
            "records": len(propose),
            "by_review_status": dict(sorted(Counter(e["review_status"] for e in ledger
                                                    if (e["split"], e["line"]) in proposed).items())),
        },
    }
    audit = {"version": VERSION, "export_manifest_sha256": inputs.manifest_sha256, "checks": checks,
             "failed": [c["check"] for c in checks if c["status"] == "fail"],
             "warnings": [c["check"] for c in checks if c["status"] == "warn"]}
    accounting = account(inputs, ledger, detection_units, code_owners, near_dup, export_families, exported,
                         shared_commits, identical_same)
    return {"ledger": ledger, "audit": audit, "accounting": accounting, "exclusions": exclusions,
            "comparison": compare_versions(inputs, accounting)}


# ---------------------------------------------------------------------------------------------- accounting
def account(inputs: Inputs, ledger: list[dict[str, Any]], detection_units: dict[tuple[str, str], dict[str, Any]],
            code_owners: dict[str, set[tuple[str, str]]], near_dup: list[tuple[Any, Any, float]],
            export_families: dict[str, list[Row]], exported: dict[str, dict[str, Any]],
            shared_commits: dict[str, list[str]], identical_same: list[list[Row]]) -> dict[str, Any]:
    """Counts with the evidence behind each; exported rows are not used as a proxy for independent information."""
    splits = ("train", "validation")

    def by(entries, key) -> dict[str, int]:
        return dict(sorted(Counter(key(e) for e in entries).items()))

    unit_texts = {u: e["codes"] for u, e in detection_units.items()}
    distinct_code = {split: len({d for u, ds in unit_texts.items() if detection_units[u]["split"] == split for d in ds})
                     for split in splits}
    union = _UnionFind(detection_units)
    for owners in code_owners.values():
        owners = sorted(owners)
        for other in owners[1:]:
            union.union(owners[0], other)
    for a, b, _ in near_dup:
        union.union(a, b)
    clusters = union.groups()
    families = _UnionFind(export_families)
    for fs in shared_commits.values():
        for other in fs[1:]:
            families.union(fs[0], other)
    for group in clusters:
        fids = sorted({u[0] for u in group})
        for other in fids[1:]:
            families.union(fids[0], other)
    family_clusters = families.groups()
    family_split = {f: members[0].split for f, members in export_families.items()}
    repositories = {split: Counter(exported[f]["repository_key"].lower() for f in export_families
                                   if f in exported and family_split[f] == split) for split in splits}
    status = {split: by([e for e in ledger if e["split"] == split], lambda e: f"{e['task']}/{e['review_status']}")
              for split in splits}
    detection_train = [e for e in ledger if e["split"] == "train" and e["task"] == "detection"]
    return {
        "version": VERSION,
        "physical_records": {"count": by(ledger, lambda e: f"{e['split']}/{e['task']}"), "total": len(ledger),
                             "evidence": "lines of the manifest-verified export files"},
        "derived_records": {
            "semantic_analyses": sum(e["task"] == "semantic" for e in ledger),
            "second_condition_renderings": sum(e["task"] == "detection" for e in ledger) - len(detection_units),
            "abstention_items": sum(e["task"] == "detection" and e["variant"] == "insufficient" for e in ledger),
            "evidence": "a semantic record is generated from its detection twin; each (family, variant) is rendered in "
                        "up to two conditions (A_isolated, B_context); an abstention item is the unchanged caller of a "
                        "pair, constructed from that pair"},
        "underlying_code_cases": {
            "family_variant_units": {s: sum(1 for e in detection_units.values() if e["split"] == s) for s in splits},
            "distinct_code_texts": distinct_code,
            "clusters_after_cross_family_identity_and_near_duplicates": {
                s: sum(1 for g in clusters if detection_units[g[0]]["split"] == s) for s in splits},
            "evidence": f"detection units (family, variant); code compared after removing line numbers; clusters join "
                        f"identical code and Jaccard >= {NEAR_DUPLICATE} across families"},
        "duplicates": {
            "identical_input_same_label_records_beyond_first": sum(len(g) - 1 for g in identical_same),
            "evidence": "identical system and user messages with the same decision in one split"},
        "independent_units": {
            "families": {s: sum(1 for f in family_split.values() if f == s) for s in splits},
            "family_clusters": {s: sum(1 for g in family_clusters if family_split[g[0]] == s) for s in splits},
            "repositories": {s: len(repositories[s]) for s in splits},
            "largest_repository_family_share": {
                s: round(max(repositories[s].values()) / sum(repositories[s].values()), 4) if repositories[s] else None
                for s in splits},
            "evidence": "family clusters join families that share a fix commit or identical/near-duplicate code; "
                        "repositories are the coarsest independent unit (findings cluster by repository)"},
        "review_status": status,
        "evidence_levels_detection_train": {
            "independent_human_review": sum(e["evidence"]["independent_human_review"] is not None for e in detection_train),
            "execution_verified_label": sum(e["review_status"] == "mechanically_verified" for e in detection_train),
            "static_mechanism_only": sum("static_mechanism" in e["evidence"]["automated_assessment"]
                                         and e["review_status"] == "automatically_generated" for e in detection_train),
            "fix_history_or_construction_only": sum(e["review_status"] == "automatically_generated"
                                                    and "static_mechanism" not in e["evidence"]["automated_assessment"]
                                                    for e in detection_train),
            "quarantined_disputed_or_unresolved": sum(e["review_status"] in ("quarantined", "disputed", "unresolved")
                                                      for e in detection_train),
            "evidence": "each train detection record counted once, at its strongest evidence"},
        "human_review": {
            "annotations_independently_reviewed": sum(e["review_status"] == "independently_reviewed" for e in ledger),
            "rights_decisions_by_the_owner": {"families": sum(1 for f in exported.values()
                                                              if f["rights"]["status"] == "owner_approved"),
                                              "repositories": len({f["repository_key"].lower() for f in exported.values()
                                                                   if f["rights"]["status"] == "owner_approved"})},
            "evidence": "annotation review needs a committed independent attestation (none exists); the owner's "
                        "repository decisions are licensing decisions, not label reviews"},
        "annotation_origin": by(ledger, lambda e: e["label_origin"]),
    }


def compare_versions(inputs: Inputs, accounting: dict[str, Any]) -> dict[str, Any]:
    """Garden v6 (E2's training data), v8.1 Beta-2 and v8.2 from committed metadata (no content)."""
    v6 = inputs.v6_training
    evidence_sources = Counter((r.get("label") or {}).get("evidence_source") for r in v6)
    return {
        "version": VERSION,
        "garden_v6_e2_training": {
            "records": len(v6), "kinds": dict(sorted(Counter(r.get("kind") for r in v6).items())),
            "groups": len({r.get("group_id") for r in v6}),
            "repositories": len({(r.get("provenance") or {}).get("repository_key") for r in v6}),
            "label_evidence_sources": dict(sorted(evidence_sources.items())),
            "independent_human_review": "not performed (docs/GARDEN_V6.md)",
            "execution_evidence": "none recorded per record",
            "note": "training-role, training-approved records of the committed v6 manifest (detection; E2 also "
                    "trained patch examples); evaluation-role rows are not used"},
        "garden_v81_beta2": {
            "records": accounting["physical_records"]["total"],
            "train_families": accounting["independent_units"]["families"]["train"],
            "train_repositories": accounting["independent_units"]["repositories"]["train"],
            "independent_human_review": "not performed",
            "ai_assisted_review": "120 Garden v8 families on an earlier export version (automated assessment)",
            "contradictions_found_before_v82": "3 identical-input groups (quarantine v1) and their 3 semantic siblings"},
        "garden_v82": {
            "train_family_clusters": accounting["independent_units"]["family_clusters"]["train"],
            "train_code_case_clusters": accounting["underlying_code_cases"][
                "clusters_after_cross_family_identity_and_near_duplicates"]["train"],
            "evidence_levels_detection_train": {k: v for k, v in accounting["evidence_levels_detection_train"].items()
                                                if k != "evidence"},
            "new_in_v82": ["per-record review status and evidence by kind", "code-identity conflicts across families",
                           "near-duplicate and family-cluster accounting", "re-verified quarantines",
                           "attestation format for independent human review"]},
    }
