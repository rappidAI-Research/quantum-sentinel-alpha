"""Garden expansion candidate X1 on harmless synthetic inputs: Go vulndb symbol evidence, the SVEN review area
(upstream re-tracing, every exclusion rule, contract validity, rights blockers, determinism) and the training gate."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from sentinel.garden.gitsource import UpstreamRepo
from sentinel.garden.x1 import __main__ as cli
from sentinel.garden.x1 import common, sven, vulndb
from sentinel.train.config import PROJECT_ROOT

TRAIN, VALIDATION, HOLDOUT = "example-org/repo0", "example-org/repo21", "example-org/repo11"
BEFORE = '''def find_user(db, name):
    query = "SELECT * FROM users WHERE name = '%s'" % name
    cursor = db.cursor()
    cursor.execute(query)
    return cursor.fetchall()
'''
AFTER = '''def find_user(db, name):
    query = "SELECT * FROM users WHERE name = %s"
    cursor = db.cursor()
    cursor.execute(query, (name,))
    return cursor.fetchall()
'''
GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "GIT_AUTHOR_DATE": "2021-03-01T00:00:00Z",
           "GIT_COMMITTER_DATE": "2021-03-01T00:00:00Z"}


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, env=GIT_ENV, check=True, capture_output=True, text=True).stdout.strip()


MIT = """MIT License

Copyright (c) 2021 Example

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
"""


def _upstream(path: Path, before=BEFORE, after=AFTER, license_text=MIT):
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    _git(path, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(path, "config", "uploadpack.allowFilter", "true")
    (path / "LICENSE").write_text(license_text)
    (path / "app").mkdir()
    (path / "app/db.py").write_text("import os\n\n\n" + before)
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "init")
    (path / "app/db.py").write_text("import os\n\n\n" + after)
    _git(path, "commit", "-q", "-am", "use parameters")
    return _git(path, "rev-parse", "HEAD")


def _root(tmp_path, families=(), eval_families=(), v82_code="def unrelated():\n    return 1\n", pools=((), ()), blocked=()):
    root = tmp_path / "root"
    for rel in ("configs/garden/split_policy.yaml",):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PROJECT_ROOT / rel, root / rel)
    (root / "data/garden/v8").mkdir(parents=True)
    (root / "data/garden/v81").mkdir(parents=True)
    (root / "data/garden/seed_v6").mkdir(parents=True)
    (root / "data/garden/v82").mkdir(parents=True)
    (root / "data/garden/approvals.yaml").write_text("approvals_version: '1.0'\nrepositories: []\n")
    (root / "data/garden/v81/approvals_v81.yaml").write_text(json.dumps({"approvals_version": "1.0", "repositories": [
        {"repository_key": k, "decision": "blocked"} for k in blocked]}))
    (root / "data/ess/pilot_v1").mkdir(parents=True)
    (root / "data/ess/pilot_v1/exclusions.json").write_text(json.dumps({"repositories": [], "fix_commits": []}))
    for name, rows in zip(("cohorts", "cohorts_v2"), pools):
        (root / "data/garden/v81" / name).mkdir(parents=True)
        (root / "data/garden/v81" / name / "pool.json").write_text(json.dumps({"candidates": [
            {"repository_key": k, "commits": c} for k, c in rows]}))
    (root / "data/garden/v8/families.jsonl").write_text("".join(json.dumps(f) + "\n" for f in families))
    (root / "data/garden/v8/eval_families.json").write_text(json.dumps({"families": list(eval_families)}))
    (root / "data/garden/seed_v6/candidates.jsonl").write_text(json.dumps({"fix_commit": "0" * 40}) + "\n")
    (root / "data/garden/v82/export_manifest.json").write_text("{}")
    row = {"record_id": "gv8-x:vulnerable:A_isolated", "family_id": "gv8-x", "task": "detection", "language": "python",
           "decision": "finding", "messages": [{"role": "system", "content": "s"},
                                               {"role": "user", "content": "Code:\n" + v82_code}]}
    (root / common.V82_EXPORT).mkdir(parents=True)
    (root / common.V82_EXPORT / "train.jsonl").write_text(json.dumps(row) + "\n")
    (root / common.V82_EXPORT / "validation.jsonl").write_text("")
    return root


def _sven(tmp_path, items):
    base = tmp_path / "sven/data_train_val"
    for split_name in ("train", "val"):
        (base / split_name).mkdir(parents=True, exist_ok=True)
    rows = {}
    for split_name, cwe, item in items:
        rows.setdefault((split_name, cwe), []).append(item)
    for (split_name, cwe), group in rows.items():
        (base / split_name / f"{cwe}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in group))
    return tmp_path / "sven"


def _item(key, sha, before=BEFORE, after=AFTER, func="find_user", path="app/db.py"):
    return {"commit_link": f"github.com/{key}/commit/{sha}", "file_name": path, "func_name": func,
            "func_src_before": before, "func_src_after": after, "vul_type": "cwe-089", "line_changes": {}}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    sha = _upstream(upstream)
    calls = []

    def fetch(key):
        calls.append(key)
        return UpstreamRepo(tmp_path / "cache", upstream.as_uri(), key)

    def make(items, **root_kwargs):
        root = _root(tmp_path, **root_kwargs)
        source = _sven(tmp_path, items)
        monkeypatch.setattr(common, "pinned_source", lambda r, name: source)
        return root

    return {"sha": sha, "fetch": fetch, "calls": calls, "make": make, "upstream": upstream}


def _review(blobs):
    return json.loads(blobs["sven_review.json"])


def test_a_curated_pair_becomes_two_contract_valid_review_records_with_blockers(setup):
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"]))])
    blobs = sven.build(root, setup["fetch"])
    review = _review(blobs)
    (pair,) = review["pairs"]
    assert pair["status"] == "review" and pair["reasons"] == []
    assert pair["blockers"] == ["source_not_owner_approved", "rights_pending:permissive"]
    rows = [json.loads(l) for l in blobs["train.jsonl"].decode().splitlines()]
    assert [r["decision"] for r in rows] == ["finding", "no_finding"] or [r["decision"] for r in rows] == ["no_finding", "finding"]
    finding = next(r for r in rows if r["decision"] == "finding")
    target = json.loads(finding["messages"][-1]["content"])
    assert (target["cwe"], target["start_line"], target["end_line"]) == ("CWE-89", 2, 4)
    assert finding["tier"] == "C" and finding["source"] == "sven-python" and finding["split"] == "train"
    assert "find_user" in finding["messages"][1]["content"] and "File: app/db.py" in finding["messages"][1]["content"]
    assert review["summary"]["training_approved"] == 0
    manifest = json.loads(blobs["review_manifest.json"])
    assert manifest["status"] == "review_only_not_training_approved"
    assert set(manifest["records"]) == set(pair["records"]) == {r["record_id"] for r in rows}
    line_hashes = {hashlib.sha256(l.encode()).hexdigest() for l in blobs["train.jsonl"].decode().splitlines()}
    assert set(manifest["records"].values()) == line_hashes
    assert sven.build(root, setup["fetch"]) == blobs  # deterministic


def test_an_owner_approval_bound_to_the_license_file_leaves_only_the_source_blocker(setup):
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"]))])
    text = (setup["upstream"] / "LICENSE").read_bytes()
    (root / "data/garden/approvals.yaml").write_text(json.dumps({"approvals_version": "1.0", "repositories": [
        {"repository_key": TRAIN, "decision": "approved_for_training", "license_file": "LICENSE",
         "license_file_sha256": hashlib.sha256(text).hexdigest()}]}))
    assert _review(sven.build(root, setup["fetch"]))["pairs"][0]["blockers"] == ["source_not_owner_approved"]
    (root / "data/garden/approvals.yaml").write_text(json.dumps({"approvals_version": "1.0", "repositories": [
        {"repository_key": TRAIN, "decision": "approved_for_training", "license_file": "LICENSE",
         "license_file_sha256": "f" * 64}]}))
    assert "approval_license_mismatch" in _review(sven.build(root, setup["fetch"]))["pairs"][0]["blockers"]


def test_a_copy_that_differs_from_upstream_is_excluded(setup):
    changed = BEFORE.replace("users", "accounts")
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"], before=changed))])
    pair = _review(sven.build(root, setup["fetch"]))["pairs"][0]
    assert pair["status"] == "excluded" and pair["reasons"] == ["upstream_differs_from_source_copy"]


def test_holdout_repositories_are_never_fetched_and_validation_ones_stay_validation(setup):
    root = setup["make"]([("train", "cwe-089", _item(HOLDOUT, setup["sha"])),
                          ("val", "cwe-089", _item(VALIDATION, setup["sha"]))])
    blobs = sven.build(root, setup["fetch"])
    pairs = {p["repository"]: p for p in _review(blobs)["pairs"]}
    assert pairs[HOLDOUT]["reasons"] == ["split_bucket:holdout_reserved"] and HOLDOUT not in setup["calls"]
    assert pairs[VALIDATION]["status"] == "review" and blobs["train.jsonl"] == b""
    assert all(json.loads(l)["split"] == "validation" for l in blobs["validation.jsonl"].decode().splitlines())


def test_garden_families_evaluation_repositories_and_near_duplicates_are_excluded(setup):
    family = {"family_id": "gv8-e", "repository_key": TRAIN, "fix_commits": [setup["sha"]], "language": "python"}
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"]))], families=[family])
    assert _review(sven.build(root, setup["fetch"]))["pairs"][0]["reasons"] == ["fix_commit_already_garden_family"]
    shutil.rmtree(root)
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"]))],
                         families=[{**family, "fix_commits": ["1" * 40]}], eval_families=["gv8-e"])
    assert _review(sven.build(root, setup["fetch"]))["pairs"][0]["reasons"] == ["evaluation_repository"]
    shutil.rmtree(root)
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"]))], v82_code=BEFORE)
    assert _review(sven.build(root, setup["fetch"]))["pairs"][0]["reasons"] == ["near_duplicate_of_curated_v82"]


def test_a_duplicate_pair_and_a_comment_only_change_are_excluded(tmp_path, monkeypatch, setup):
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"])), ("train", "cwe-078", _item(TRAIN, setup["sha"]))])
    pairs = _review(sven.build(root, setup["fetch"]))["pairs"]
    assert sorted(p["status"] for p in pairs) == ["excluded", "review"]
    assert [p["reasons"] for p in pairs if p["status"] == "excluded"] == [["duplicate_within_source"]]
    commented = tmp_path / "commented"
    sha = _upstream(commented, before=BEFORE, after=BEFORE.replace("    cursor = db", "    # fixed injection\n    cursor = db"))

    def fetch(key):
        return UpstreamRepo(tmp_path / "cache2", commented.as_uri(), key)

    root2 = _root(tmp_path / "second")
    source = _sven(tmp_path / "second", [("train", "cwe-089", _item(TRAIN, sha, after=BEFORE.replace(
        "    cursor = db", "    # fixed injection\n    cursor = db")))])
    monkeypatch.setattr(common, "pinned_source", lambda r, name: source)
    assert _review(sven.build(root2, fetch))["pairs"][0]["reasons"] == ["no_code_change_after_blanking_comments"]


def test_the_cli_lifecycle_refuses_silent_replacement(setup, monkeypatch):
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"]))])
    monkeypatch.setattr(vulndb, "evidence", lambda r: {"families": {}})
    argv = ["--root", str(root)]
    assert cli.main(["build", *argv], fetch=setup["fetch"]) == 0
    assert (root / sven.REVIEW_DIR / "train.jsonl").is_file()
    assert cli.main(["verify", *argv], fetch=setup["fetch"]) == 0
    monkeypatch.setattr(vulndb, "evidence", lambda r: {"families": {"changed": 1}})
    assert cli.main(["verify", *argv], fetch=setup["fetch"]) == 1
    assert cli.main(["build", *argv], fetch=setup["fetch"]) == 1
    assert cli.main(["build", *argv, "--replace"], fetch=setup["fetch"]) == 0


# ------------------------------------------------------------------------------------------------ vulndb evidence
REPORT = {"id": "GO-2024-0001", "ghsas": ["GHSA-aaaa-bbbb-cccc"], "review_status": "REVIEWED",
          "modules": [{"module": "example.org/m", "packages": [{"package": "example.org/m/p", "symbols": ["Reader.Read", "Parse"]}],
                       "fix_links": ["https://github.com/example-org/m/commit/" + "a" * 40]}]}


def _family(name, owner=None, commit="a" * 40):
    return {"family_id": "gv8-go", "language": "go", "advisories": ["GHSA-aaaa-bbbb-cccc"], "fix_commits": [commit],
            "target": {"vulnerable_unit": {"name": name, "owner": owner}}}


def test_vulndb_classification_is_per_family_and_conservative():
    assert vulndb.classify(REPORT, _family("Parse")) == ("reviewed_symbol_names_target", True)
    assert vulndb.classify(REPORT, _family("Read", "Reader")) == ("reviewed_symbol_names_target", True)
    assert vulndb.classify(REPORT, _family("Read", "Writer"))[0] == "reviewed_symbols_name_other_functions"
    assert vulndb.classify(REPORT, _family("Parse", commit="b" * 40)) == ("reviewed_symbol_names_target_other_fix_link", False)
    assert vulndb.classify({**REPORT, "review_status": "UNREVIEWED"}, _family("Parse"))[0] == "unreviewed"
    no_symbols = {**REPORT, "modules": [{"module": "m", "packages": [{"package": "p", "derived_symbols": ["Parse"]}]}]}
    assert vulndb.classify(no_symbols, _family("Parse"))[0] == "reviewed_without_symbols"  # derived symbols never count
    assert vulndb.classify(None, _family("Parse"))[0] == "no_report"


def test_vulndb_evidence_counts_finding_records_and_changes_no_record(tmp_path, monkeypatch):
    import yaml

    source = tmp_path / "vulndb"
    (source / "data/reports").mkdir(parents=True)
    (source / "data/reports/GO-2024-0001.yaml").write_text(yaml.safe_dump(REPORT))
    root = _root(tmp_path, families=[_family("Parse")])
    rows = [{"family_id": "gv8-go", "task": "detection", "decision": d, "record_id": f"r{i}"}
            for i, d in enumerate(("finding", "no_finding", "abstain"))]
    monkeypatch.setattr(common, "pinned_source", lambda r, name: source)
    monkeypatch.setattr(common, "export_rows", lambda r, export_dir=common.V82_EXPORT: rows)
    out = vulndb.evidence(root)
    assert out["families"]["gv8-go"] == {"class": "reviewed_symbol_names_target", "report": "GO-2024-0001",
                                         "fix_commit_listed": True, "finding_records": 1}
    assert out["summary"]["finding_records_by_class"] == {"reviewed_symbol_names_target": 1}


# ------------------------------------------------------------------------------------------------ the training gate
def test_x1_review_lines_count_as_garden_content_so_an_ungoverned_manifest_cannot_train_them(tmp_path):
    from sentinel.sft import gates

    assert "data/garden/x1/review_manifest.json" in gates.OPTIONAL_GARDEN_MANIFESTS
    for name, records in (("data/garden/v8/export_manifest.json", {}), ("data/garden/v81/export_manifest.json", {}),
                          ("data/garden/x1/review_manifest.json", {"gx1-sven-a:vulnerable:A_isolated": "9" * 64})):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps({"records": records}))
    assert "9" * 64 in gates.garden_record_hashes(tmp_path)


def test_the_committed_x1_records_never_approve_training():
    """CI check on the committed records (when built): review only, every review pair blocked."""
    data = PROJECT_ROOT / common.DATA
    if not (data / "sven_review.json").is_file():
        pytest.skip("x1 not built")
    review = json.loads((data / "sven_review.json").read_text())
    manifest = json.loads((data / "review_manifest.json").read_text())
    assert review["summary"]["training_approved"] == 0 and manifest["status"] == "review_only_not_training_approved"
    assert all("source_not_owner_approved" in p["blockers"] for p in review["pairs"] if p["status"] == "review")
    assert all(p["reasons"] for p in review["pairs"] if p["status"] == "excluded")
    assert sum(len(p.get("records", {})) for p in review["pairs"]) == len(manifest["records"])


def test_evaluation_reservations_owner_blocks_and_abbreviated_garden_commits_exclude(setup):
    """Review findings: the v8.1 cohort pools (repositories and commits), an owner's block and a register that keeps
    an abbreviated fix SHA all exclude the pair before anything is fetched or written."""
    item = [("train", "cwe-089", _item(TRAIN, setup["sha"]))]
    for kwargs, reason in (({"pools": (((TRAIN, []),), ())}, "evaluation_repository"),
                           ({"pools": ((), (("other/repo", [setup["sha"]]),))}, "evaluation_commit"),
                           ({"blocked": (TRAIN,)}, "repository_blocked_by_owner"),
                           ({"families": [{"family_id": "gv8-s", "repository_key": TRAIN, "fix_commits": [setup["sha"][:10]],
                                           "language": "python"}]}, "fix_commit_already_garden_family")):
        root = setup["make"](item, **kwargs)
        setup["calls"].clear()
        assert _review(sven.build(root, setup["fetch"]))["pairs"][0]["reasons"] == [reason]
        assert setup["calls"] == []
        shutil.rmtree(root)


def test_verify_fails_on_a_stale_review_area(setup, monkeypatch):
    root = setup["make"]([("train", "cwe-089", _item(TRAIN, setup["sha"]))])
    monkeypatch.setattr(vulndb, "evidence", lambda r: {"families": {}})
    assert cli.main(["build", "--root", str(root)], fetch=setup["fetch"]) == 0
    (root / sven.REVIEW_DIR / "train.jsonl").write_text("stale\n")
    assert cli.main(["verify", "--root", str(root)], fetch=setup["fetch"]) == 1


def test_acquire_recovers_from_an_interrupted_fetch(tmp_path, monkeypatch):
    upstream = tmp_path / "src-repo"
    pin = _upstream(upstream)
    monkeypatch.setitem(common.PINS, "sven", (upstream.as_uri(), pin))
    root = tmp_path / "root"
    half = root / common.RUNS / "src" / "sven"
    half.mkdir(parents=True)
    _git(half, "init", "-q")
    _git(half, "remote", "add", "origin", "https://example.invalid/unreachable.git")  # a fetch that never finished
    assert common.acquire(root, "sven") == half and common.pinned_source(root, "sven") == half


def test_vulndb_matches_receivers_exactly_and_ignores_withdrawn_reports(tmp_path):
    import yaml

    assert not vulndb.names_target(["Parse"], "Parse", "Decoder")  # a function is not the method Decoder.Parse
    assert not vulndb.names_target(["Reader.Read"], "Read", None)  # nor a method a function
    assert vulndb.names_target(["*Reader.Read"], "Read", "*Reader")
    (tmp_path / "data/reports").mkdir(parents=True)
    (tmp_path / "data/reports/GO-2024-0002.yaml").write_text(yaml.safe_dump({**REPORT, "id": "GO-2024-0002", "withdrawn": "2025-01-01"}))
    (tmp_path / "data/reports/GO-2023-0003.yaml").write_text(yaml.safe_dump(
        {"id": "GO-2023-0003", "review_status": "REVIEWED", "cve_metadata": {"id": "CVE-2023-0001"}, "modules": []}))
    reports, alias = vulndb.load_reports(tmp_path)
    assert "GO-2024-0002" not in reports and alias == {"CVE-2023-0001": ["GO-2023-0003"]}


def _report(rid, *, reviewed=True, symbols=("Parse",), fix="https://github.com/org/repo/commit/" + "a" * 40,
            cves=(), derived=()):
    return {"id": rid, "review_status": "REVIEWED" if reviewed else "UNREVIEWED", "cves": list(cves),
            "modules": [{"module": "github.com/org/repo", "packages": [
                {"package": "github.com/org/repo/p", "symbols": list(symbols), "derived_symbols": list(derived)}]}],
            "references": [{"fix": fix}] if fix else []}


def test_vulndb_candidates_need_a_reviewed_report_with_symbols_and_a_fix_commit():
    from sentinel.garden.x1 import vulndb_candidates as vc

    reports = {"GO-1": _report("GO-1"), "GO-2": _report("GO-2", reviewed=False),
               "GO-3": _report("GO-3", symbols=(), derived=("Derived",)),  # derived symbols never count
               "GO-4": _report("GO-4", fix="https://github.com/org/repo/pull/12"),  # a pull request is no commit
               "GO-5": _report("GO-5", cves=("CVE-2099-1",))}
    selected, reasons = vc.select(reports, built={"CVE-2099-1"})
    assert [c["report"] for c in selected] == ["GO-1"]
    assert reasons == {"not_reviewed": 1, "no_symbols": 1, "no_fix_commit_link": 1, "already_built": 1}
    assert selected[0]["repository"] == "org/repo" and selected[0]["fix_commits"] == ["a" * 40]


def test_vulndb_routes_follow_the_split_cutoff_and_the_identity_index():
    from sentinel.garden.x1 import vulndb_candidates as vc

    cut = "2026-07-01T00:00:00Z"
    c = {"report": "GO-1"}
    pre, post = {"a" * 40: "2026-06-29T10:00:00+00:00"}, {"a" * 40: "2026-07-02T10:00:00+00:00"}
    route = lambda **k: vc.route(c, cutoff=cut, rights="approved_repository", **k)  # noqa: E731
    assert route(bucket="holdout_reserved", committed=pre, matches={}) == "excluded_holdout_or_validation_bucket"
    assert route(bucket="train", committed=None, matches={}) == "commit_unavailable"
    assert route(bucket="train", committed=post, matches={}) == "post_cutoff_eval_quarantine_only"
    assert route(bucket="train", committed={**pre, "b" * 40: post["a" * 40]}, matches={}) == \
        "post_cutoff_eval_quarantine_only"  # any fix commit after the cutoff
    assert route(bucket="train", committed=pre, matches={"final_test": ["repository"]}) == \
        "blocked_eval_or_cohort_overlap"
    assert route(bucket="train", committed=pre, matches={"v81_cohorts_v2": ["repository"]},
                 non_binding=frozenset({"v81_cohorts_v2"})) == "reserved_for_evaluation_pending_owner"
    assert route(bucket="train", committed=pre, matches={}) == "train_candidate_pending_rights"


def test_the_committed_vulndb_candidates_route_the_brief_examples():
    data = json.loads((PROJECT_ROOT / "data/garden/x1/vulndb_candidates.json").read_text())
    by = data["candidates"]
    assert data["temporal_cutoff"] == "2026-07-01T00:00:00Z"
    assert by["GO-2026-7150"]["route"] == "post_cutoff_eval_quarantine_only"  # gobwas/ws, fixed 2026-12-13
    assert by["GO-2026-7125"]["route"] == "reserved_for_evaluation_pending_owner"  # spicedb: proposed reservation
    assert all(e["route"] == "excluded_holdout_or_validation_bucket" for e in by.values() if e["bucket"] != "train")
    assert sum(data["summary"]["by_route"].values()) == data["summary"]["candidates"] == len(by)
