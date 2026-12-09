"""Sentinel Garden v8 factory: split rules, isolation contract, regression-test discovery, acquisition filters,
tiers, grounded targets, leakage control and assembly. CPU only: no Docker, no network."""
import json
import subprocess
from pathlib import Path

import pytest

from sentinel.ess import context as cx
from sentinel.garden.v8 import acquire, assemble, common, factory, regress, semantic


def test_split_rules_follow_the_frozen_policy():
    keys = [f"owner{i}/repo{i}" for i in range(400)]
    buckets = {common.bucket(k) for k in keys}
    assert buckets == {"train", "validation", "holdout_reserved"}
    train = next(k for k in keys if common.bucket(k) == "train")
    assert common.split_for(train, "2024-01-01T00:00:00Z") == "train"
    assert common.split_for(train, "2026-08-01T00:00:00Z") == "temporal_quarantine"
    holdout = next(k for k in keys if common.bucket(k) == "holdout_reserved")
    assert common.split_for(holdout, "2020-01-01T00:00:00Z") == "holdout_reserved"


def test_pilot_and_evaluation_role_exclusion():
    pilot = common.pilot()
    some_cve = sorted(pilot["cves"])[0]
    assert common.pilot_excluded(some_cve, "x/y")
    assert common.pilot_excluded(None, sorted(pilot["repositories"])[0].upper())
    assert not common.pilot_excluded("CVE-1999-0001", "nobody/nothing")
    index = {"records": {"advisories": {"CVE-1": {("development", "excluded"), ("training", "training_approved")}}}}
    assert common.eval_role_overlap(index, {"advisories": {"CVE-1"}}) == ["development"]
    assert common.eval_role_overlap(index, {"advisories": {"CVE-1"}}, "validation") == ["training"]
    old = {"records": {"advisories": {"CVE-3": {("train", "n/a")}}}}  # Garden v1-v5 role spelling
    assert common.eval_role_overlap(old, {"advisories": {"CVE-3"}}) == []
    assert common.eval_role_overlap(index, {"advisories": {"CVE-2"}}) == []


def test_regression_containers_are_isolated_with_read_only_mounts():
    args = regress.container_args("n", Path("/x/tree"))
    joined = " ".join(args)
    assert "--network none" in joined and "--cap-drop ALL" in joined and "--cap-add" not in args
    mounts = [args[i + 1] for i, a in enumerate(args) if a == "--mount"]
    assert len(mounts) == 2 and all(m.endswith(",readonly") for m in mounts)
    assert args[-1] == regress.GO_IMAGE and "--privileged" not in args
    assert "GOPROXY=off" in args and "GOTOOLCHAIN=local" in args
    node = regress.node_container_args("n", Path("/x/tree"))
    assert node[-1] == regress.NODE_IMAGE and sum(a == "--mount" for a in node) == 1
    assert not any(a.startswith("GO") for a in node)
    good = ("IFACES=lo,\nCapEff=0000000000000000\nCapBnd=0000000000000000\nNoNewPrivs=1\nSeccomp=2\n"
            "UIDMAP=0 100000 65536;\nPROXY=0\nSOCKET=0\nMOUNTS=/,/dev,/gomodcache,/proc,/src,/sys,/tmp,\n")
    assert regress.check_probe(good) == []
    assert regress.check_probe(good.replace("CapEff=0000000000000000", "CapEff=000000000000001b"))
    assert regress.check_probe(good.replace("/src,", "/src,/etc/secret,"))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def test_go_regression_tests_are_the_ones_the_fix_changed(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "go.mod").write_text("module example.com/m\n\ngo 1.22\n")
    (repo / "p").mkdir()
    (repo / "p" / "a.go").write_text("package p\n\nfunc Clean(s string) string { return s }\n")
    (repo / "p" / "a_test.go").write_text('package p\n\nimport "testing"\n\nfunc TestOld(t *testing.T) {}\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "parent")
    parent = _git(repo, "rev-parse", "HEAD")
    (repo / "p" / "a.go").write_text('package p\n\nimport "strings"\n\nfunc Clean(s string) string { return strings.ReplaceAll(s, "..", "") }\n')
    (repo / "p" / "a_test.go").write_text('package p\n\nimport "testing"\n\nfunc TestOld(t *testing.T) {}\n\n'
                                          'func TestNoTraversal(t *testing.T) {\n\tif Clean("../x") != "/x" {\n\t\tt.Fatal("x")\n\t}\n}\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = _git(repo, "rev-parse", "HEAD")
    files = regress.changed(repo, parent, fix)
    assert ("M", "p/a_test.go") in files and ("M", "p/a.go") in files
    assert regress.changed_go_tests(repo, parent, fix, files) == {"p": ["TestNoTraversal"]}
    out = tmp_path / "tree"
    assert regress.archive(repo, parent, out) == 3
    assert regress.module_root(out, "p") == "."


def test_js_runner_detection_and_api_error_guard(tmp_path):
    (tmp_path / "package.json").write_text(json.dumps({"devDependencies": {"mocha": "^10"}, "scripts": {"test": "mocha"}}))
    assert regress.js_runner(tmp_path, ".") == "mocha"
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": "node --test test/"}}))
    assert regress.js_runner(tmp_path, ".") == "node-test"
    assert regress.js_project(tmp_path, "test/a.test.js") == "."
    assert regress.JS_TEST_FILE.search("lib/__tests__/x.spec.ts") and not regress.JS_TEST_FILE.search("lib/x.js")
    assert regress.API_ERROR.search("TypeError: sanitize is not a function")


def test_acquisition_keeps_source_manifests_and_licenses_only():
    assert acquire.keep("pkg/a.go", "go") and acquire.keep("go.mod", "go") and acquire.keep("LICENSE", "go")
    assert not acquire.keep("pkg/a_test.go", "go") and not acquire.keep("vendor/x/a.go", "go")
    assert not acquire.keep("README.md", "go") and not acquire.keep("src/a.py", "go")
    assert acquire.keep("src/index.ts", "javascript") and not acquire.keep("node_modules/x/i.js", "javascript")


def test_changed_comments_are_blanked_without_moving_lines():
    vul = "def f(x):\n    run(x)\n"
    fixed = "def f(x):\n    # prevent shell injection (security fix)\n    run(quote(x))\n"
    out, n = semantic.blank_changed_comments("python", fixed, vul)
    assert n == 1 and out.split("\n")[1] == "" and len(out.split("\n")) == len(fixed.split("\n"))
    same, n2 = semantic.blank_changed_comments("go", "// docs\nfunc f() {}\n", "// docs\nfunc g() {}\n")
    assert n2 == 0 and same.startswith("// docs")


def _fact(kind, unit, line, claim="c", callee=None, basis="deterministic_syntax"):
    return {"kind": kind, "unit": unit, "basis": basis, "claim": claim, "callee": callee,
            "evidence": {"file": "a.py", "line": line, "text_sha256": "0" * 64}}


def _built(vul_facts, fix_facts):
    return {"record": {"target": {"vulnerable_unit": {"name": "run", "lines": [10, 20]},
                                  "corrected_unit": {"name": "run", "lines": [10, 22]}}},
            "facts": {"vulnerable": vul_facts, "corrected": fix_facts},
            "labels": {"insufficient": {"withheld_callee": "run"}}}


def test_tier_b_needs_a_mechanism_change_and_cwe_consistency():
    flow = _fact("def_use", "run", 14, "identifiers name (parameters or values assigned from them) occur in", "system")
    sink = _fact("sink", "run", 14, "system matches the sink catalog", "system", "heuristic_catalog")
    guard = _fact("early_exit", "run", 12, "run returns or raises early when `not valid(name)` holds")
    tier_b = semantic.mechanism(_built([flow, sink], [flow, sink, guard]), ["CWE-78"])
    assert tier_b["tier_b"] and tier_b["consistent_sinks"] == ["system"] and tier_b["new_guards"]
    assert not semantic.mechanism(_built([flow, sink], [flow, sink]), ["CWE-78"])["tier_b"]  # nothing changed
    other = _fact("def_use", "run", 14, "identifiers name (parameters or values assigned from them) occur in", "log")
    assert not semantic.mechanism(_built([other], [other, guard]), ["CWE-89"])["tier_b"]  # no SQL sink
    assert semantic.mechanism(_built([other], [other, guard]), ["CWE-285"])["tier_b"]  # authorization: guard


def test_targets_follow_the_detection_contract_and_cite_visible_facts():
    flow = _fact("def_use", "run", 14, "identifiers name (parameters or values assigned from them) occur in", "system")
    built = _built([flow], [_fact("sanitizer", "run", 13, "quote matches", "quote", "heuristic_catalog")])
    text = semantic.evidence("vulnerable", built, "OS Command Injection", [4, 5], ["CWE-78"])
    assert "`system` at line 5" in text and "quote" not in text  # fix-only names never appear
    reply = semantic.target("finding", "CWE-78", [4, 5], text)
    assert reply.startswith('{"decision": "finding"') and json.loads(reply)["start_line"] == 4
    assert json.loads(semantic.target("no_finding", None, None, "ok")) == {"decision": "no_finding", "evidence": "ok"}
    assert semantic._relative_claim("the call at line 14 under line 3", 10, 20) == "the call at line 5 under line 3"


def test_rights_pool_is_bound_to_the_approved_license_file(tmp_path, monkeypatch):
    (tmp_path / "LICENSE").write_text("MIT License\n")
    import hashlib
    digest = hashlib.sha256(b"MIT License\n").hexdigest()
    monkeypatch.setattr(factory, "approvals", lambda: {"a/b": {"license_file": "LICENSE", "license_file_sha256": digest,
                                                                "license_spdx": "MIT", "reviewer": "r", "reviewed_at": "d"}})
    assert factory.rights("A/B", tmp_path)["pool"] == "approved"
    (tmp_path / "LICENSE").write_text("Changed\n")
    assert factory.rights("a/b", tmp_path)["reason"] == "approved_license_file_differs_at_used_revision"
    assert factory.rights("c/d", tmp_path)["pool"] == "rights_pending"


def _family(fid, tier, code, advisory, split="train"):
    rec = {"record_id": f"{fid}:vulnerable:A_isolated", "family_id": fid, "task": "detection", "variant": "vulnerable",
           "condition": "A_isolated", "decision": "finding", "tier": tier, "language": "python", "pair_id": f"{fid}:A",
           "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "Language: Python\nFile: a.py\n"
                         "Context: None provided.\n\nCode:\n" + code},
                        {"role": "assistant", "content": json.dumps({"decision": "finding", "cwe": "CWE-78",
                                                                     "start_line": 1, "end_line": 1,
                                                                     "evidence": "`helper_fn` reaches os.system"})}]}
    return {"family_id": fid, "status": "built", "tier": tier, "split": split, "language": "python",
            "advisories": [advisory], "cves": [], "repository_key": f"r/{fid}", "records": [rec],
            "rights": {"pool": "approved"}}


def test_selection_deduplicates_by_advisory_and_near_duplicate_code(monkeypatch):
    monkeypatch.setattr(assemble.overlap, "garden_index", lambda: {"records": {"advisories": {}}})
    monkeypatch.setattr(assemble, "_pilot_shingles", lambda: [])
    code = " 1 | def run(name):\n 2 |     return os.system('ls ' + name)\n"
    other = " 1 | def parse(data, limit):\n 2 |     total = 0\n 3 |     for item in data:\n 4 |         total += item\n"
    fams = [_family("f1", "C", code, "GHSA-1"), _family("f2", "A", code, "GHSA-2"),
            _family("f3", "B", other, "GHSA-2"), _family("f4", "B", other, "GHSA-4", split="holdout_reserved"),
            _family("f5", "C", other, "GHSA-5")]
    kept, decisions = assemble.select(fams)
    assert [f["family_id"] for f in kept] == ["f2", "f5"]
    assert decisions["f1"] == "excluded:near_duplicate_of:f2"
    assert decisions["f3"] == "excluded:same_advisory_as:f2"
    assert decisions["f4"] == "excluded:split_holdout_reserved"
    regrounded, changed = assemble.grounding_fix(kept[0]["records"][0])
    assert changed and "helper_fn" not in regrounded["messages"][-1]["content"]


def test_context_extraction_is_reused_unchanged():
    assert cx.VERSION == "ess-context-v1" and semantic.TIER_WEIGHTS == {"A": 1.0, "B": 0.75, "C": 0.4}


def _pair_record(fid, decision, lines):
    code = "\n".join(f"{i:>2} | x = {i}" for i in range(1, lines + 1))
    return {"record_id": f"{fid}:{decision}", "family_id": fid, "task": "detection", "decision": decision,
            "pair_id": f"{fid}:A", "messages": [{"role": "system", "content": "s"},
                                                {"role": "user", "content": "Code:\n" + code}, {"role": "assistant", "content": "{}"}]}


def test_ranking_pairs_carry_no_length_signal():
    records = []
    for i in range(6):  # vulnerable shorter
        records += [_pair_record(f"s{i}", "finding", 5), _pair_record(f"s{i}", "no_finding", 9)]
    for i in range(2):  # vulnerable longer
        records += [_pair_record(f"l{i}", "finding", 9), _pair_record(f"l{i}", "no_finding", 5)]
    records += [_pair_record("e0", "finding", 7), _pair_record("e0", "no_finding", 7)]
    report = assemble.balance_pairs(records)
    assert report == {"pairs": 9, "vulnerable_shorter": 6, "vulnerable_longer": 2, "equal_length": 1, "kept_for_ranking": 5}
    paired = {r["pair_id"] for r in records if r["pair_id"]}
    assert len(paired) == 5 and len(records) == 18  # nothing dropped; 4 pairs became unpaired SFT examples
    shorter = sum(p.startswith("s") for p in paired)
    assert shorter == sum(p.startswith("l") for p in paired) == 2


def test_committed_family_metadata_holds_no_code():
    family = {"family_id": "f", "records": [{"messages": []}],
              "mechanism": {"tier_b": True, "new_guards": ["the call to Run is nested under `if !isSafe(path)`"],
                            "new_safeguards": ["Clean"], "removed_sinks": [], "sink_classes": ["path"],
                            "consistent_sinks": ["Join"]}}
    public = assemble.public_family(family)
    assert "records" not in public and "isSafe" not in json.dumps(public)
    assert public["mechanism"]["new_guards"] == 1 and len(public["mechanism"]["new_guards_sha256"][0]) == 64


def test_teacher_answers_are_validated_against_evidence_not_agreement(monkeypatch):
    from sentinel.garden.v8 import teacher
    record = {"messages": [{"role": "system", "content": "s"},
                           {"role": "user", "content": "Code:\n 1 | def run(name):\n 2 |     os.system(name)"},
                           {"role": "assistant", "content": json.dumps({"decision": "finding", "cwe": "CWE-78",
                                                                        "start_line": 2, "end_line": 2, "evidence": "x"})}]}
    good = {k: [] for k in teacher.FIELDS} | {"decision": "finding", "cwe": "CWE-78", "locations": [[2, 2]],
                                              "security_property": "run must not allow command injection"}
    assert teacher.validate(json.dumps(good), record) == {"accepted": True, "problems": []}
    wrong = {**good, "decision": "no_finding"}
    assert "decision_contradicts_verified_label" in teacher.validate(json.dumps(wrong), record)["problems"]
    invented = {**good, "data_flow": ["`sanitize_cmd` is bypassed at line 7"]}
    problems = teacher.validate(json.dumps(invented), record)["problems"]
    assert "cites_invisible_lines" in problems and any(p.startswith("names_") for p in problems)
    monkeypatch.delenv(teacher.APPROVAL, raising=False)
    with pytest.raises(SystemExit, match="GARDEN_V8_TEACHER_APPROVED"):
        teacher.main(["send", "--provider", "anthropic/claude-opus-5-5"])


def test_committed_v8_export_is_consistent_with_its_metadata():
    manifest = json.loads((common.DATA / "export_manifest.json").read_text())
    stats = json.loads((common.DATA / "stats.json").read_text())
    assert set(manifest["files"]) == {"train.jsonl", "validation.jsonl"}
    assert sum(f["records"] for f in manifest["files"].values()) == len(manifest["records"])
    families = [json.loads(l) for l in (common.DATA / "families.jsonl").read_text().splitlines()]
    approved = [f for f in families if f["rights"]["pool"] == "approved"]
    assert len(approved) == stats["approved"]["families"]
    assert all(f["split"] in ("train", "validation") and f["tier"] in "ABC" for f in families)
    assert not any(common.pilot_excluded(c, f["repository_key"]) for f in families for c in f["cves"] or [None])
    frozen = json.loads((common.DATA / "eval_families.json").read_text())
    assert frozen["frozen_before_training"] and set(frozen["families"]) == {f["family_id"] for f in families
                                                                            if f["split"] == "validation"}
    for f in families:  # tier A only with an executable verification on record
        assert (f["tier"] == "A") == (f["verification"]["status"] == "verified_property_difference")
