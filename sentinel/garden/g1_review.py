"""Verify unresolved G1 training regions in a private, interactive terminal."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

from sentinel.eval import g1_contract as contract
from sentinel.eval.checkpoint import atomic_write_text
from sentinel.eval.g1_preflight import load_frozen_audit_data
from sentinel.eval.patch import parse_patch
from sentinel.eval.preflight import refuse_protected
from sentinel.eval.prompt import number_lines
from sentinel.garden import code, g1_regions, supervision
from sentinel.train.data import GovernanceError, VerifiedRecords

DEFAULT_LEDGER = Path("artifacts/g1/region-reviews.json")
DELETION_BASIS = "visible_deletion_site"


def fixed_anchor(fixed: dict[str, Any], vulnerable: dict[str, Any] | None) -> int | None:
    """Suggest a surviving, nontrivial line from the verified finding span next to a removal."""
    if vulnerable is None or supervision.patch_eligibility(vulnerable, fixed) != "eligible":
        return None
    before, after = vulnerable["input"]["code"], fixed["input"]["code"]
    before_lines, after_lines = before.splitlines(), after.splitlines()
    _, hunks = parse_patch(vulnerable["target"]["patch"], vulnerable["input"]["file"])
    removed = {line for hunk in hunks for line in hunk.removed}
    added = {line for hunk in hunks for line in hunk.added}
    start, end = vulnerable["target"]["start_line"], vulnerable["target"]["end_line"]
    if not contract.valid_span(start, end, len(before_lines)):
        return None
    language = fixed["input"]["language"]
    evidence_removals = {n for n in removed if start <= n <= end} - code.trivial_lines(language, before)
    if not evidence_removals:
        return None
    old_kept = [n for n in range(1, len(before_lines) + 1) if n not in removed]
    new_kept = [n for n in range(1, len(after_lines) + 1) if n not in added]
    if [before_lines[n - 1] for n in old_kept] != [after_lines[n - 1] for n in new_kept]:
        return None
    trivial = code.trivial_lines(language, after)
    anchors = [new for old, new in zip(old_kept, new_kept, strict=True)
               if start <= old <= end and new not in trivial and (old - 1 in evidence_removals or old + 1 in evidence_removals)]
    return anchors[0] if len(anchors) == 1 else None


def terminal_text(text: str) -> str:
    """Display private data without letting it emit terminal controls."""
    return "".join(char if char.isprintable() or char == "\t" else f"\\u{{{ord(char):x}}}" for char in text)


def show_case(record: dict[str, Any], manifest: dict[str, Any], sibling: dict[str, Any] | None, reason: str) -> None:
    source, provenance = record["input"], manifest["provenance"]
    print("\n" + terminal_text(f"{record['record_id']} | {reason}"))
    print(f"Input SHA-256 {manifest['supervision']['input_sha256']}")
    print(terminal_text(f"{source['language']} | {source['file']} | {provenance['repository']} @ {provenance['excerpt_revision']}"))
    print(terminal_text(f"Advisory {provenance.get('advisory_id') or '(none)'} | Pair {record.get('pair_id') or '(none)'}"))
    print(terminal_text(f"Localization method {(manifest.get('localization') or {}).get('method', '(none)')}"))
    if sibling is not None:
        label = sibling["target"]
        print(terminal_text(f"Approved sibling {sibling['record_id']} | {label['cwe']} at old lines {label['start_line']}-{label['end_line']}"))
    print("Approved corrected excerpt")
    print(terminal_text(source["context"]))
    print("\n".join(terminal_text(line) for line in number_lines(source["code"]).splitlines()))


def parse_ranges(value: str, record: dict[str, Any]) -> contract.Region:
    ranges = []
    for part in value.split(","):
        match = re.fullmatch(r"([0-9]+)(?:\s*-\s*([0-9]+))?", part.strip())
        if match is None:
            raise ValueError("enter inclusive ranges such as 12-15,18 in ascending order")
        ranges.append({"start_line": int(match[1]), "end_line": int(match[2] or match[1])})
    source = record["input"]["code"]
    checked = contract.checked_regions(ranges, len(source.splitlines()))
    trivial = code.trivial_lines(record["input"]["language"], source)
    if any(all(line in trivial for line in range(start, end + 1)) for start, end in checked):
        raise ValueError("each range must contain a visible nontrivial code line")
    return checked


def human_choice(record: dict[str, Any], sibling: dict[str, Any] | None, suggestion: int | None) -> tuple[contract.Region, str] | str | None:
    menu = ("[a] select suggestion, " if suggestion is not None else "") + "[r] enter ranges, [s] leave unresolved, [q] quit"
    while True:
        action = input(f"{menu} > ").strip().lower()
        if action == "q":
            return None
        if action == "s":
            return input("Reason for leaving unresolved (Enter keeps the audit reason) > ").strip()
        if action == "a" and suggestion is not None:
            ranges, basis = ((suggestion, suggestion),), DELETION_BASIS
        elif action == "r":
            try:
                ranges = parse_ranges(input("Corrected-excerpt lines such as 12-15,18 > "), record)
            except ValueError as exc:
                print(exc)
                continue
            bases = sorted(g1_regions.REVIEW_BASES if sibling is not None else g1_regions.REVIEW_BASES - {DELETION_BASIS})
            basis = input(f"Basis ({', '.join(bases)}) > ").strip()
            if basis not in bases:
                print("Select one of the listed bases.")
                continue
        else:
            continue
        chosen = ", ".join(str(start) if start == end else f"{start}-{end}" for start, end in ranges)
        if input(f"Type confirm to attest that fixed lines {chosen} are relevant ({basis}) > ").strip() == "confirm":
            return ranges, basis
        print("No attestation saved. Choose again, skip or quit.")


def review_session(path: Path, base_sha: str, bundle: VerifiedRecords, case_id: str | None = None) -> None:
    reviews = g1_regions.load_reviews(path if path.exists() else None, base_sha, bundle.manifest_sha256)
    _, unresolved, used = g1_regions.derive_regions(bundle.train, bundle.manifest, reviews, diagnostic=True)
    _, _, used_in_validation = g1_regions.derive_regions(bundle.validation, bundle.manifest, reviews, diagnostic=True)
    if set(reviews) != used | used_in_validation:
        raise ValueError("review ledger refers to unknown or automatically resolved records")
    train = {r["record_id"]: r for r in bundle.train}
    paired = supervision.pairs_by_id(bundle.train)
    if case_id is not None and case_id not in unresolved:
        raise ValueError("--case must name an unresolved training record")
    queue = [rid for rid, reason in sorted(unresolved.items())
             if (case_id is None or rid == case_id) and reason in g1_regions.REVIEWABLE_REASONS
             and train[rid]["kind"] == "post_fix" and train[rid]["target"]["decision"] == "no_finding"]
    confirmed = 0
    notes = {}
    try:
        if queue:
            reviewer = input("Your name or reviewer ID > ").strip()
            if not reviewer or not reviewer.isprintable():
                raise ValueError("a nonempty printable reviewer identity is required")
            print("Confirm only a visible deletion site, visible control, or visible decision context you can verify.")
        for rid in queue:
            record, row = train[rid], bundle.manifest[rid]
            sibling = paired.get(record.get("pair_id"), {}).get("vulnerable")
            reason = unresolved[rid]
            show_case(record, row, sibling, reason)
            suggestion = fixed_anchor(record, sibling)
            if suggestion is None:
                print("No defensible automatic anchor. Verify a relevant visible span yourself or leave it unresolved.")
            else:
                print(f"Suggested fixed line {suggestion}. It survives next to a removal in the approved finding span. Verify its relevance.")
            choice = human_choice(record, sibling, suggestion)
            if choice is None:
                break
            if isinstance(choice, str):
                if choice:
                    notes[rid] = choice
                continue
            ranges, basis = choice
            reviews[rid] = {"record_id": rid, "input_sha256": row["supervision"]["input_sha256"],
                            "region": contract.region_objects(ranges), "basis": basis,
                            "reviewer": reviewer, "date": date.today().isoformat()}
            ledger = {"schema_version": "g1-region-reviews-v1", "base_data_sha256": base_sha,
                      "manifest_sha256": bundle.manifest_sha256, "reviews": [reviews[key] for key in sorted(reviews)]}
            atomic_write_text(path, json.dumps(ledger, indent=2, sort_keys=True) + "\n")
            del unresolved[rid]
            confirmed += 1
            print(f"Saved confirmed region for {rid}.")
    except (EOFError, KeyboardInterrupt):
        print("\nReview stopped. Confirmations already saved remain in the ledger.")
    print(f"\nConfirmed this session: {confirmed}. Training records still unresolved: {len(unresolved)}.")
    for rid, reason in sorted(unresolved.items()):
        note = f" | Reviewer deferred: {terminal_text(notes[rid])}" if rid in notes else ""
        print(f"{rid} | {reason}{note}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region-reviews", type=Path, default=DEFAULT_LEDGER, help="local G1 ledger to resume or create")
    parser.add_argument("--case", help="review just this unresolved training record")
    args = parser.parse_args(argv)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("open a private interactive AWS terminal to review source")
    path = args.region_reviews
    lock_path = path.with_name(path.name + ".lock")
    try:
        refuse_protected(path, [])
        refuse_protected(lock_path, [])
        if path.is_symlink() or lock_path.is_symlink():
            raise ValueError("the review ledger or lock must not be a symlink")
        data, bundle = load_frozen_audit_data()
        prior_umask = os.umask(0o077)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with lock_path.open("a", encoding="utf-8") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                review_session(path, data.sha256, bundle, args.case)
        finally:
            os.umask(prior_umask)
    except BlockingIOError:
        parser.exit(2, "G1 review refused: another session is editing the ledger\n")
    except (OSError, ValueError, GovernanceError) as exc:
        parser.exit(2, f"G1 review refused: {exc}\n")


if __name__ == "__main__":
    main()
