"""The owner's rights backlog: deterministic classification against every evaluation and cohort bucket, automatic
lock of any family that touches C1, a holdout or a benchmark, and a decision template that changes nothing."""
import hashlib
import json

import pytest

from sentinel.garden.v82 import identity_index as ii
from sentinel.garden.v82 import rights_backlog as rb


def _index(**buckets):
    index = {}
    for name, (partitioned, kwargs) in buckets.items():
        bucket = ii._empty(partitioned, "test")
        ii._add(bucket, **kwargs)
        index[name] = bucket
    return index


def _family(fid="gv8-pe-cve-2099-0001", repo="org/clean", split="train", reason="repository_not_owner_approved"):
    return {"family_id": fid, "repository_key": repo, "advisories": [], "cves": [fid.replace("gv8-pe-", "").upper()],
            "fix_commits": ["c" * 40], "split": split, "tier": "A", "source": "patcheval-verified",
            "rights": {"pool": "rights_pending", "reason": reason}}


@pytest.mark.parametrize("bucket, partitioned, kwargs", [
    ("v81_sealed_cohort_repo_disjoint", True, {"repository": "org/injected"}),       # C1
    ("final_test", True, {"repository": "org/injected"}),
    ("previous_holdout", True, {"repository": "org/injected"}),
    ("external_benchmark", False, {"advisories": ["CVE-2099-0001"]}),
    ("eval_ossf_cve_benchmark", False, {"commits": ["c" * 40]}),
    ("temporal_quarantine", False, {"repository": "org/injected"}),                  # a soft repository overlap
    ("v81_sealed_cohort_temporal", False, {"repository": "org/injected"}),
])
def test_any_family_touching_an_evaluation_or_cohort_bucket_is_locked(bucket, partitioned, kwargs):
    index = _index(**{bucket: (partitioned, kwargs)})
    cls, found = rb.classify(_family(repo="org/injected"), index)
    assert cls == "blocked_eval_or_quarantine_overlap" and bucket in found


def test_clean_repin_and_validation_families_are_classified_deterministically():
    index = _index(v8_validation=(True, {"repository": "org/val", "family": "gv8-pe-cve-2099-0002"}),
                   final_test=(True, {"repository": "org/held"}))
    assert rb.classify(_family(), index) == ("ready_new_repo_owner_review", {})
    assert rb.classify(_family(reason="approved_license_file_differs_at_used_revision"), index)[0] == \
        "ready_license_sha_repin"
    assert rb.classify(_family("gv8-pe-cve-2099-0002", repo="org/val", split="validation"), index)[0] == \
        "validation_only_candidate"
    # a validation family that also touches a holdout is still never training
    cls, _ = rb.classify(_family("gv8-pe-cve-2099-0002", repo="org/held", split="validation"), index)
    assert cls == "validation_only_candidate"


def test_license_files_are_read_at_each_fix_commit(tmp_path, monkeypatch):
    from sentinel.garden.v81 import rights

    monkeypatch.setattr(rights, "CACHE", tmp_path)
    texts = {"LICENSE": b"MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy"}
    calls = []

    def fetch(url):
        calls.append(url)
        return texts.get(url.rsplit("/", 1)[1]) if "/aaaa" in url else None

    files = rb.license_files("org/x", ["aaaa" + "0" * 36, "bbbb" + "0" * 36], fetch=fetch)
    assert files[0]["license_file"] == "LICENSE" and files[0]["spdx"] == "MIT" and files[0]["category"] == "permissive"
    assert files[0]["sha256"] == hashlib.sha256(texts["LICENSE"]).hexdigest()
    assert files[1] == {"commit": "bbbb" + "0" * 36, "license_file": None, "sha256": None, "spdx": "none",
                        "category": "none"}
    assert rb.worst_category(files) == "none" and rb.worst_category(files[:1]) == "permissive"


def test_the_committed_backlog_matches_the_audit_and_leaves_the_approvals_alone():
    from sentinel.train.config import PROJECT_ROOT

    before = {p: hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest()
              for p in ("data/garden/approvals.yaml", "data/garden/v81/approvals_v81.yaml")}
    backlog = json.loads((PROJECT_ROOT / rb.OUTPUT).read_text())
    s = backlog["summary"]
    assert (s["families"], s["ready_license_sha_repin"], s["ready_new_repo_owner_review"],
            s["validation_only_candidate"], s["blocked_eval_or_quarantine_overlap"]) == (43, 3, 26, 4, 10)
    assert s["secondary_tier_b_license_sha_repins"] == 11
    assert all(e["c1_locked"] and not e["training_allowed"] for e in backlog["families"].values()
               if e["class"] == "blocked_eval_or_quarantine_overlap")
    assert all(not e["training_allowed"] for e in backlog["families"].values()
               if e["class"] == "validation_only_candidate")
    assert backlog["inputs_sha256"]["data/garden/approvals.yaml"] == before["data/garden/approvals.yaml"]
    template = json.loads((PROJECT_ROOT / rb.TEMPLATE).read_text())
    decisions = template["decisions"]["patcheval_tier_a"]
    assert len(decisions) == 29 and all(d["decision"] is None for d in decisions.values())
    assert template["decided_by"] is None and template["basis"]["sha256"] == hashlib.sha256(
        (PROJECT_ROOT / rb.OUTPUT).read_bytes()).hexdigest()
    assert set(template["never_decidable_here"]["blocked_eval_or_quarantine_overlap"]) == {
        f for f, e in backlog["families"].items() if e["class"] == "blocked_eval_or_quarantine_overlap"}
    text = json.dumps(backlog) + json.dumps(template)
    assert "reviewer" not in text  # the register's reviewer names never reach these files
