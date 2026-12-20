"""Garden v8.1 rights: the owner's second decision (confirm the second wave, exclude two groups) is applied once,
schema-valid, bound to the first decision, and default-deny for the excluded repositories."""
import hashlib
import json

import pytest
import yaml

from sentinel.garden.v81 import rights


def _entry(repo):
    return {"repository_key": repo, "decision": "approved_for_training", "license_spdx": "MIT", "license_file": "LICENSE",
            "license_file_sha256": "a" * 64, "terms_status": "approved_for_project",
            "redistribution_status": "not_redistributed", "reviewer": "owner", "reviewed_at": "2026-12-11",
            "evidence_urls": [f"https://github.com/{repo}/blob/0/LICENSE"], "notes": "first decision."}


def _setup(tmp_path):
    approvals = tmp_path / "approvals_v81.yaml"
    approvals.write_text("# header line\n" + yaml.safe_dump({"approvals_version": "1.0", "repositories": [
        _entry("o/keep"), _entry("o/unknown"), _entry("o/differs"), _entry("o/both")]}, sort_keys=False))
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps({
        "approvals_sha256": hashlib.sha256(approvals.read_bytes()).hexdigest(),
        "license_file_differs_between_fix_commits": ["o/differs", "o/both"],
        "unresolved_no_entry": [{"repository_key": "o/missing"}],
        "repositories": [{"repository_key": r, "advisories": n, "category": c} for r, n, c in
                         (("o/keep", 3, "strong_copyleft"), ("o/unknown", 2, "unknown"), ("o/differs", 5, "permissive"),
                          ("o/both", 7, "unknown"))]}))
    return approvals, decision, tmp_path / "confirmation.json"


def test_confirmation_blocks_exactly_the_excluded_groups_and_keeps_the_rest(tmp_path):
    approvals, decision, confirmation = _setup(tmp_path)
    out = rights.confirm_second_wave(approvals=approvals, decision_path=decision, confirmation=confirmation)
    doc = yaml.safe_load(approvals.read_text())
    by = {e["repository_key"]: e for e in doc["repositories"]}
    assert by["o/keep"]["decision"] == "approved_for_training" and "stays approved" in by["o/keep"]["notes"]
    for repo in ("o/unknown", "o/differs", "o/both"):
        assert by[repo]["decision"] == "blocked" and by[repo]["terms_status"] == "blocked"
    assert "not recognized and the license file differs" in by["o/both"]["notes"]
    assert approvals.read_text().startswith("# header line\n")
    assert out["blocked_repositories"] == 3 and out["blocked_advisories"] == 14 and out["approved_advisories"] == 3
    assert out["approved_by_category"] == {"strong_copyleft": 1} and out["unchanged_without_entry"] == ["o/missing"]
    assert out["statement"] == rights.CONFIRMATION_STATEMENT
    again = rights.confirm_second_wave(approvals=approvals, decision_path=decision, confirmation=confirmation)
    assert again["status"] == "already_applied"


def test_confirmation_refuses_changed_approvals(tmp_path):
    approvals, decision, confirmation = _setup(tmp_path)
    approvals.write_text(approvals.read_text() + "\n")
    with pytest.raises(SystemExit, match="changed since the recorded first decision"):
        rights.confirm_second_wave(approvals=approvals, decision_path=decision, confirmation=confirmation)
    approvals, decision, confirmation = _setup(tmp_path)
    rights.confirm_second_wave(approvals=approvals, decision_path=decision, confirmation=confirmation)
    approvals.write_text(approvals.read_text().replace("stays approved", "edited"))
    with pytest.raises(SystemExit, match="refusing to apply twice"):
        rights.confirm_second_wave(approvals=approvals, decision_path=decision, confirmation=confirmation)
