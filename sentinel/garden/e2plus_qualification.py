"""Private family review and explicit authorization for the authored E2+ pilot."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path

from sentinel.garden import e2plus_authored as authored, render
from sentinel.garden.e2plus import CONTROL_TOKEN, LABEL_HINT
from sentinel.garden.supervision import canonical_sha256
from sentinel.garden.v7_review import _nonempty, _timestamp

VERSION = "e2plus-authored-v2-qualification"
REVIEW_ATTESTATION = "reviewed_all_four_visible_cases_and_property_scope"
AUTHORIZE = "authorize_authored_v2_matched_data"


def _human(document, role):
    actor = document.get("actor")
    if (not isinstance(actor, dict) or set(actor) != {"type", "id"}
            or actor["type"] != "human" or not _nonempty(actor["id"])):
        raise ValueError(f"{role} requires a named human actor")
    _timestamp(document.get("timestamp"))


def prepare(proof, proof_sha256):
    """Validate a local verifier report and expose only training candidates."""
    from sentinel.garden.e2plus_review import _historical_metadata_screen, _lexical_split_screen

    manifest, families, groups = authored.load_dataset()
    expected = {
        "version": authored.VERSION, "manifest_sha256": authored.FROZEN_MANIFEST_SHA,
        "inputs": manifest["files"], "verification_code_sha256": sha256(Path(authored.__file__).read_bytes()).hexdigest(),
        "isolation": authored.CONTAINER_ISOLATION, "image": authored.IMAGE,
        "families": len(families), "examples": manifest["records"], "human_approvals": 0, "eligible_training": 0,
    }
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError("authored qualification requires the current isolated property verification report")
    languages = proof.get("by_language")
    if not isinstance(languages, dict) or set(languages) != set(authored.LANGUAGES):
        raise ValueError("property report must cover every authored language")
    total = 0
    for language, report in languages.items():
        cases = list(authored.invocation_suite(families, groups, language))
        _, driver = authored.driver_source(cases, language)
        checks = sum(len(calls) for _, _, calls in cases)
        if (not isinstance(report, dict) or report.get("checks") != checks or report.get("examples") != len(cases)
                or report.get("driver_sha256") != sha256(driver.encode()).hexdigest()
                or not _nonempty(report.get("runtime"))):
            raise ValueError(f"property report does not bind all {language} checks")
        total += checks
    if proof.get("checks") != total:
        raise ValueError("property report has an incomplete assertion count")

    candidates, blanks = {}, []
    for family_id in manifest["train_candidate_families"]:
        suite = families[family_id]
        if suite["split"] != "candidate_train" or any(
                row["split"] != "candidate_train" for row in groups[family_id].values()):
            raise ValueError("authored review may only include frozen training candidates")
        candidate = {"family": suite, "members": groups[family_id]}
        candidates[family_id] = candidate
        blanks.append({"family_id": family_id, "binding_sha256": canonical_sha256(candidate), "status": "pending"})
    training = [authored.as_render_record(row) | {"family_id": key}
                for key in candidates for row in groups[key].values()]
    evaluation = [authored.as_render_record(row) | {"family_id": key}
                  for key in manifest["eval_only_families"] for row in groups[key].values()]
    overlap = _lexical_split_screen(evaluation, training)
    if (overlap["exact_outside_family"] or overlap["near_outside_family_0_90"]
            or _historical_metadata_screen(training)["exact_or_normalized_identity_overlap"]):
        raise ValueError("authored training candidates overlap evaluation or historical corpus identities")
    bindings = {"manifest_sha256": authored.FROZEN_MANIFEST_SHA, "verification_sha256": proof_sha256}
    return {"version": VERSION, "bindings": bindings, "families": candidates,
            "ledger": {"version": VERSION, "bindings": bindings, "reviews": blanks}}


def qualify(package, reviews, authorization, reviews_sha256):
    """Admit all four members of each genuinely reviewed candidate family."""
    if (authorization.get("version") != VERSION or authorization.get("decision") != AUTHORIZE
            or authorization.get("bindings") != {**package["bindings"], "reviews_sha256": reviews_sha256}):
        raise ValueError("separate owner authorization must bind the authored manifest, proof and reviewed ledger")
    _human(authorization, "owner authorization")
    if (reviews.get("version") != VERSION or reviews.get("bindings") != package["bindings"]
            or not isinstance(reviews.get("reviews"), list)):
        raise ValueError("authored review ledger does not bind the candidate package")
    blanks = {row["family_id"]: row for row in package["ledger"]["reviews"]}
    selected, seen, status_counts = [], set(), Counter()
    for review in reviews["reviews"]:
        if not isinstance(review, dict) or not isinstance(review.get("family_id"), str):
            raise ValueError("each authored review needs a candidate family identity")
        family_id = review["family_id"]
        if (family_id in seen or family_id not in blanks
                or review.get("binding_sha256") != blanks[family_id]["binding_sha256"]):
            raise ValueError("duplicate, stale or evaluation-only authored family in review ledger")
        seen.add(family_id)
        status = review.get("status")
        if status not in ("pending", "accepted", "rejected", "insufficient_context", "disputed"):
            raise ValueError("unknown authored family review status")
        status_counts[status] += 1
        if status == "pending":
            continue
        _human(review, "authored family review")
        if status in {"rejected", "insufficient_context", "disputed"}:
            if not _nonempty(review.get("reason")):
                raise ValueError("an excluded family needs a scope or label reason")
            continue
        if status != "accepted" or review.get("attestation") != REVIEW_ATTESTATION:
            raise ValueError("accepted families require an explicit semantic review")
        members = package["families"][family_id]["members"]
        assessment = review.get("assessment")
        if not isinstance(assessment, dict) or set(assessment) != set(members):
            raise ValueError("a family review must assess all four visible variants")
        for role, row in sorted(members.items()):
            record = authored.as_render_record(row)
            label = row["target"]
            result = assessment[role]
            if not isinstance(result, dict):
                raise ValueError("invalid authored variant assessment")
            evidence = result.get("evidence")
            anchors = result.get("anchors")
            line_count = len(row["input"]["code"].splitlines())
            if (result.get("decision") != label["decision"] or not _nonempty(evidence)
                    or not 20 <= len(evidence.strip()) <= 500 or LABEL_HINT.search(evidence) or CONTROL_TOKEN.search(evidence)
                    or not isinstance(anchors, list) or not 1 <= len(anchors) <= 8
                    or any(not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span)
                           or not 1 <= span[0] <= span[1] <= line_count for span in anchors)
                    or (role == "finding" and (result.get("cwe") != label["cwe"] or not any(
                        start <= label["end_line"] and end >= label["start_line"] for start, end in anchors)))):
                raise ValueError("authored review must support the frozen label and ground evidence in visible lines")
            target = {**label, "evidence": evidence.strip()}
            record["target"] = target
            if not render.reply_matches_contract(record):
                raise ValueError("authored evidence does not preserve the E2 response contract")
            selected.append({"record_id": record["record_id"], "pair_id": row["pair_id"], "label": target,
                             "family_id": family_id, "origin": authored.VERSION,
                             "language": row["input"]["language"], "code": row["input"]["code"],
                             "chat": render.to_chat_example(record)})
    if seen != set(blanks):
        raise ValueError("retain a review status for every training candidate family")
    if not selected:
        raise ValueError("zero authored-v2 records are eligible; no complete family has passed human review")
    return selected, {"eligible_records": len(selected), "family_statuses": dict(status_counts),
                      "languages": dict(Counter(row["language"] for row in selected)),
                      "decisions": dict(Counter(row["label"]["decision"] for row in selected))}
