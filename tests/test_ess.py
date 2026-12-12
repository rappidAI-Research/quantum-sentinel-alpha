"""ESS-0/ESS-1: source pins, Garden overlap screen, isolated verification and its classification, tree
extraction, patch application, context extraction, corpus variants, acceptance, metrics and the frozen
committed pilot. CPU only: no Docker daemon, no network, no GPU."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from sentinel.ess import context as cx, corpus, diffapply, ess1, overlap, patcheval, pilot, verify

# --------------------------------------------------------------------------------------------
# Source pins and normalization
# --------------------------------------------------------------------------------------------


def _row(**over):
    row = {"cve_id": "CVE-2099-0001", "cve_description": "text", "repo": "https://github.com/Acme/Widget",
           "patch_url": ["https://github.com/Acme/Widget/commit/" + "a" * 40], "programming_language": "Python",
           "cwe_info": {"CWE-78": {"name": "OS Command Injection"}, "CWE-20": {"name": "Improper Input Validation"}},
           "vul_func": [{"id": "v1", "commit": "abc1234", "file_path": "pkg/run.py", "start_line": 3, "end_line": 5,
                         "snippet": "def run(x):\n    os.system(x)\n"}],
           "fix_func": [{"id": "f1", "commit": "a" * 40, "file_path": "pkg/run.py", "start_line": 3, "end_line": 6,
                         "snippet": "def run(x):\n    subprocess.run([x])\n"}],
           "image_url": "ghcr.io/patcheval-cve/patcheval-cve:cve-2099-0001"}
    row.update(over)
    return row


def test_normalize_hashes_snippets_keeps_cwe_order_and_refuses_unsafe_paths():
    case = patcheval.normalize(_row())
    assert case["repository_key"] == "acme/widget" and case["cwes"] == ["CWE-78", "CWE-20"]
    assert case["fix_commits"] == ["a" * 40] and case["language"] == "python" and case["all_targets_are_source"]
    assert all("snippet" not in t and len(t["snippet_sha256"]) == 64 for t in case["targets"])
    bad = _row(vul_func=[{**_row()["vul_func"][0], "file_path": "../etc/passwd"}])
    with pytest.raises(patcheval.SourceError):
        patcheval.normalize(bad)


def test_committed_source_pins_cover_all_230_images_by_digest():
    images = json.loads(patcheval.IMAGES_PATH.read_text())["images"]
    assert len(images) == 230
    assert all(v["digest"].startswith("sha256:") and len(v["digest"]) == 71 for v in images.values())
    assert patcheval.HF_REVISION == "edb26a207545fcc416c03151f90464670bfc906e"
    assert patcheval.image_ref("CVE-2021-23376").startswith(patcheval.IMAGE_REPOSITORY + "@sha256:")


# --------------------------------------------------------------------------------------------
# Garden overlap screen (identifiers only)
# --------------------------------------------------------------------------------------------


def _garden(tmp_path):
    root = tmp_path / "garden"
    (root / "seed_v6").mkdir(parents=True)
    records = [
        {"split": "train", "evaluation_role": "training", "governance": {"approval_status": "training_approved"},
         "provenance": {"repository_key": "trained/alpha", "advisory_id": "GHSA-aaaa-bbbb-cccc", "aliases": ["CVE-2099-1111"],
                        "fixed_revision": "b" * 40, "content_sha256": "c" * 64}},
        {"split": "validation", "evaluation_role": "development", "governance": {"approval_status": "excluded"},
         "provenance": {"repository_key": "seen/beta", "aliases": ["CVE-2099-2222"], "fixed_revision": "d" * 40}},
    ]
    (root / "seed_v6" / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (root / "seed_v6" / "candidates.jsonl").write_text(json.dumps({"repository": "https://github.com/cand/delta",
                                                                   "aliases": ["CVE-2099-3333"]}) + "\n")
    return overlap.garden_index(root)


def _case(cve="CVE-2099-9999", repo="fresh/gamma", commit="e" * 40, snippet_hash="f" * 64):
    return {"cve": cve, "repository_key": repo, "fix_commits": [commit],
            "targets": [{"commit": commit[:7], "snippet_sha256": snippet_hash}]}


def test_overlap_excludes_cve_commit_and_code_hash_and_tiers_repositories(tmp_path):
    index = _garden(tmp_path)
    fresh = overlap.screen(_case(), index)
    assert not fresh["excluded"] and fresh["tier"] == 1
    assert overlap.screen(_case(cve="CVE-2099-1111"), index)["reasons"] == ["cve_in_garden_records"]
    assert "commit_in_garden_records" in overlap.screen(_case(commit="b" * 40), index)["reasons"]
    assert "code_hash_in_garden_records" in overlap.screen(_case(snippet_hash="c" * 64), index)["reasons"]
    assert overlap.screen(_case(repo="trained/alpha"), index)["tier"] == 3
    assert overlap.screen(_case(repo="seen/beta"), index)["tier"] == 2
    assert overlap.screen(_case(repo="fork/alpha"), index)["reasons"] == ["same_repository_name_in_garden_records"]
    # candidate lists are flags, never exclusions: those advisories never became records
    flagged = overlap.screen(_case(repo="cand/delta", cve="CVE-2099-3333"), index)
    assert not flagged["excluded"] and set(flagged["flags"]) == {"repository_in_other_garden_files", "cve_in_other_garden_files"}


# --------------------------------------------------------------------------------------------
# Isolation contract and outcome classification
# --------------------------------------------------------------------------------------------


def test_container_arguments_are_network_less_unprivileged_and_digest_pinned():
    args = verify.container_args("n", "img@sha256:" + "0" * 64)
    joined = " ".join(args)
    assert "--network none" in joined and "--cap-drop ALL" in joined and "no-new-privileges" in joined
    assert [args[i + 1] for i, a in enumerate(args) if a == "--cap-add"] == list(verify.ADDED_CAPABILITIES)
    assert "--privileged" not in args and "--mount" not in args and "-v" not in args and "--volume" not in args
    assert "--pull" in args and args[args.index("--pull") + 1] == "never"
    assert all(f"{v}=" in args for v in verify.PROXY_VARIABLES)


GOOD_PROBE = ("IFACES=lo,\nCapEff=000000000000001b\nCapBnd=000000000000001b\nNoNewPrivs=1\nSeccomp=2\n"
              "UIDMAP=0 100000 65536;\nPROXY=0\nSOCKET=0\nMOUNTS=/,/dev,/dev/pts,/etc/hostname,/etc/hosts,/proc,/sys,/tmp,\n")


def test_probe_accepts_only_the_required_isolation():
    assert verify.check_probe(GOOD_PROBE) == []
    assert verify.check_probe(GOOD_PROBE.replace("IFACES=lo,", "IFACES=lo,eth0,"))
    assert verify.check_probe(GOOD_PROBE.replace("000000000000001b\nCapBnd", "00000000a80425fb\nCapBnd"))
    assert verify.check_probe(GOOD_PROBE.replace("0 100000 65536", "0 0 4294967295"))
    assert verify.check_probe(GOOD_PROBE.replace("SOCKET=0", "SOCKET=1"))
    assert verify.check_probe(GOOD_PROBE.replace("/tmp,", "/tmp,/host,"))
    assert verify.check_probe(GOOD_PROBE.replace("NoNewPrivs=1", "NoNewPrivs=0"))


def _run(text, code, timed_out=False):
    return {"exit_code": code, "timed_out": timed_out, "output_tail": text, "analysis": verify.analyze_output(text)}


GO_FAIL = "--- FAIL: TestNoInjection (0.01s)\n    x_test.go:12: shell syntax executed\nFAIL\nFAIL\tpkg\t0.1s\n"
GO_OK = "ok  \tpkg\t0.1s\n"


def test_classification_is_conservative():
    assert verify.classify(_run(GO_FAIL, 1), _run(GO_OK, 0))["status"] == "verified_property_difference"
    assert verify.classify(_run(GO_OK, 0), _run(GO_OK, 0))["reason"] == "poc_passes_on_vulnerable_tree"
    assert verify.classify(_run(GO_FAIL, 1), _run(GO_FAIL, 1))["status"] == "unsupported_or_disputed"
    build = "# pkg\n./x.go:3:2: undefined: Foo\nFAIL\tpkg [build failed]\n"
    assert verify.classify(_run(build, 1), _run(GO_OK, 0))["status"] == "incomplete"
    assert verify.classify(_run(GO_FAIL, None, True), _run(GO_OK, 0))["reason"] == "vulnerable_timeout"
    patch = "error: patch failed: a.go:3\nerror: a.go: patch does not apply\n"
    assert verify.classify(_run(GO_FAIL, 1), _run(patch, 1))["reason"] == "reference_fix_not_applicable"
    net = GO_FAIL + "dial tcp: lookup proxy.golang.org: no such host\n"
    assert verify.classify(_run(net, 1), _run(GO_OK, 0))["status"] == "incomplete"
    loopback = GO_FAIL + "WRN tcp server :2022 not listening: dial tcp :2022: connect: connection refused\n"
    assert verify.classify(_run(loopback, 1), _run(GO_OK, 0))["status"] == "verified_property_difference"
    ava = ("\x1b[31m   2 failed\x1b[39m\n   5 passed\n\n   1. blocks 0010.0000.0000.0001\n   2. blocks 127.1\n")
    assert verify.classify(_run(ava, 1), _run("   7 passed\n", 0))["status"] == "verified_property_difference"


def test_optional_module_warnings_and_payload_syntax_errors_are_not_environment_failures():
    vul = ("CoverageWarning: Couldn't import C tracer: No module named 'coverage.tracer'\n"
           "E   AssertionError: payload executed\nSyntaxError raised by payload\n"
           "FAILED tests/test_x.py::test_payload\n==== 1 failed, 2 passed in 0.1s ====\n")
    fixed = "==== 3 passed in 0.1s ====\n"
    assert verify.classify(_run(vul, 1), _run(fixed, 0))["status"] == "verified_property_difference"
    collect = "ERROR collecting tests/test_x.py\nE   ModuleNotFoundError: No module named 'acme'\n==== 1 error in 0.1s ====\n"
    assert verify.classify(_run(collect, 2), _run(fixed, 0))["status"] == "incomplete"


def test_script_pocs_need_a_controlled_failure_and_a_clean_pass():
    assert verify.poc_kind("cd x && go test -run ^TestA$ ./pkg") == "framework"
    assert verify.poc_kind("/env/bin/python poc.py") == "script"
    ok = verify.classify(_run("boundary crossed: wrote ../escape.txt\nexit status 1\n", 1), _run("boundary kept\n", 0), "script")
    assert ok["status"] == "verified_property_difference" and ok["reason"].startswith("script_poc")
    crash = "Traceback (most recent call last):\n  File \"poc.py\", line 3\nNameError: x\n"
    assert verify.classify(_run(crash, 1), _run("fine\n", 0), "script")["status"] == "incomplete"
    assert verify.classify(_run("boundary crossed\n", 1), _run("fine\n", 0), "framework")["status"] == "incomplete"
    explicit = "FAIL: attacker-controlled configuration crossed a command execution boundary\n"
    assert verify.classify(_run(explicit, 1), _run("PASS: no command executed\n", 0), "script")["status"] == "verified_property_difference"


def _tar(entries):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name)
            if kind == "link":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                archive.addfile(info)
            else:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    buffer.seek(0)
    return buffer


def test_tree_extraction_keeps_source_license_and_private_files_and_nothing_else(tmp_path):
    stream = _tar([("workspace/repo/src/a.py", b"x = 1\n", "file"), ("workspace/repo/LICENSE", b"MIT License\n", "file"),
                   ("workspace/repo/node_modules/m/index.js", b"bad\n", "file"),
                   ("workspace/repo/poc/sample.js", b"poc\n", "file"), ("workspace/repo/README.md", b"r\n", "file"),
                   ("workspace/repo/evil.py", b"", "link"), ("workspace/../../escape.py", b"x\n", "file"),
                   ("workspace/fix.patch", b"diff\n", "file"), ("workspace/poc/files/t.py", b"t\n", "file"),
                   ("workspace/vul-run.sh", b"cd /workspace/repo\n", "file")])
    target, private = tmp_path / "t", tmp_path / "p"
    verify.extract_tree(stream, "repo", target, private)
    assert sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()) == ["LICENSE", "src/a.py"]
    assert sorted(p.relative_to(private).as_posix() for p in private.rglob("*") if p.is_file()) == [
        "fix.patch", "poc/files/t.py", "vul-run.sh"]
    assert not (tmp_path.parent / "escape.py").exists()
    manifest = verify.tree_manifest(target)
    assert list(manifest["manifest"]) == ["src/a.py"]  # license files are tracked separately
    assert verify.repository_directory("set -e\ncd /workspace/repo\nnpm test\n") == "repo"
    assert verify.patch_paths("diff --git a/x/y.go b/x/y.go\ndiff --git a/../z b/../z\n") == ["x/y.go"]


# --------------------------------------------------------------------------------------------
# Patch application (pure Python)
# --------------------------------------------------------------------------------------------


def test_unified_diff_application_is_exact_and_handles_end_of_file(tmp_path):
    (tmp_path / "a.txt").write_text("one\ntwo\nthree")
    patch = ("diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,3 +1,3 @@\n one\n-two\n-three\n"
             "\\ No newline at end of file\n+TWO\n+three\n")
    assert diffapply.apply(patch, tmp_path) == {"a.txt": "modified"}
    assert (tmp_path / "a.txt").read_text() == "one\nTWO\nthree\n"
    new = "diff --git a/n.py b/n.py\n--- /dev/null\n+++ b/n.py\n@@ -0,0 +1,2 @@\n+x = 1\n+y = 2\n"
    assert diffapply.apply(new, tmp_path) == {"n.py": "created"} and (tmp_path / "n.py").read_text() == "x = 1\ny = 2\n"
    stale = "--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n-missing\n+x\n zzz\n"
    with pytest.raises(diffapply.PatchError):
        diffapply.apply(stale, tmp_path)
    with pytest.raises(diffapply.PatchError):
        diffapply.parse("--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n")


# --------------------------------------------------------------------------------------------
# Context extraction
# --------------------------------------------------------------------------------------------

PY_VULN = '''import os
from .util import clean

LIMIT = 10


def handler(request):
    name = request.args.get("name")
    return run(name)


def run(name):
    if len(name) > LIMIT:
        return None
    return os.system("ls " + name)
'''
PY_FIXED = PY_VULN.replace('return os.system("ls " + name)', 'safe = clean(name)\n    return os.system("ls " + safe)')
UTIL = "def clean(value):\n    return value.replace(';', '')\n"


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_python_context_resolves_callers_callees_constants_and_facts(tmp_path):
    root = _tree(tmp_path / "v", {"pkg/app.py": PY_FIXED, "pkg/util.py": UTIL, "pkg/__init__.py": ""})
    repo = cx.Repository(root, "python")
    unit = cx.target_unit(repo, "pkg/app.py", 13, 18)
    assert unit.name == "run" and unit.params == ["name"]
    ctx = cx.context_for(repo, unit)
    roles = {(b.role, b.name) for b in ctx["blocks"]}
    assert ("callee", "clean") in roles and ("caller", "handler") in roles and ("constant", "LIMIT") in roles
    facts = cx.facts_for(repo, [unit])
    kinds = {(f["kind"], f["basis"]) for f in facts}
    assert ("early_exit", "deterministic_syntax") in kinds and ("def_use", "deterministic_syntax") in kinds
    assert ("sink", "heuristic_catalog") in kinds and ("sanitizer", "heuristic_catalog") in kinds
    assert all(len(f["evidence"]["text_sha256"]) == 64 for f in facts)
    handler = cx.target_unit(repo, "pkg/app.py", 7, 9)
    assert any(f["kind"] == "input_source" and f["basis"] == "heuristic_catalog" for f in cx.facts_for(repo, [handler]))


def test_javascript_and_go_context(tmp_path):
    js = _tree(tmp_path / "js", {"lib/a.js": "const { esc } = require('./b');\nfunction show(x) {\n  return esc(x);\n}\n"
                                              "function page(req) {\n  return show(req.query.q);\n}\n",
                                 "lib/b.js": "function esc(v) {\n  return v;\n}\nmodule.exports = { esc };\n"})
    repo = cx.Repository(js, "javascript")
    unit = cx.target_unit(repo, "lib/a.js", 2, 4)
    roles = {(b.role, b.name, b.file) for b in cx.context_for(repo, unit)["blocks"]}
    assert ("callee", "esc", "lib/b.js") in roles and ("caller", "page", "lib/a.js") in roles
    go = _tree(tmp_path / "go", {"go.mod": "module example.com/m\n\ngo 1.22\n",
                                 "p/a.go": "package p\n\nfunc Run(x string) string {\n\tif x == \"\" {\n\t\treturn \"\"\n\t}\n\treturn quote(x)\n}\n",
                                 "p/b.go": "package p\n\nfunc quote(v string) string {\n\treturn v\n}\n",
                                 "main.go": "package main\n\nimport \"example.com/m/p\"\n\nfunc main() {\n\tp.Run(\"a\")\n}\n"})
    repo = cx.Repository(go, "go")
    unit = cx.target_unit(repo, "p/a.go", 3, 8)
    roles = {(b.role, b.name) for b in cx.context_for(repo, unit)["blocks"]}
    assert ("callee", "quote") in roles and ("caller", "main") in roles
    assert [d["name"] for d in cx.dependency_facts(go)] == []


# --------------------------------------------------------------------------------------------
# Corpus: variants, labels, identical-input abstention and leakage control
# --------------------------------------------------------------------------------------------


def _family(tmp_path):
    vuln = {"pkg/app.py": PY_VULN.replace("# none", ""), "pkg/util.py": UTIL, "pkg/__init__.py": ""}
    fixed = {**vuln, "pkg/app.py": PY_FIXED + "\n# CVE-2099-0001 fixed\n"}
    case = tmp_path / "case"
    _tree(case / "vulnerable", vuln)
    _tree(case / "fixed", fixed)
    candidate = {"cve": "CVE-2099-0001", "family_id": "ess-cve-2099-0001", "language": "python",
                 "primary_cwe": "CWE-78", "cwes": ["CWE-78", "CWE-20"], "image": "img@sha256:" + "0" * 64}
    outcome = {"patch": {"paths": ["pkg/app.py"]},
               "line_map": {"targets": [{"side": "vulnerable", "file_path": "pkg/app.py", "lines": [13, 16]}]},
               "vulnerable_run": {"exit_code": 1, "analysis": {"failed_tests": ["t::x"]}},
               "fixed_run": {"exit_code": 0, "analysis": {"failed_tests": []}}}
    return candidate, outcome, case


def test_corpus_builds_matched_variants_without_leaking_labels(tmp_path):
    candidate, outcome, case = _family(tmp_path)
    built = corpus.build_family(candidate, outcome, case)
    record, inputs, labels = built["record"], built["inputs"], built["labels"]
    assert record["status"] == "built" and record["variants"] == ["corrected", "insufficient", "vulnerable"]
    assert labels["vulnerable"]["decision"] == "finding" and labels["vulnerable"]["cwe"] == "CWE-78"
    assert labels["corrected"]["decision"] == "no_finding" and labels["insufficient"]["decision"] == "abstain"
    assert set(inputs) == set(corpus.CONDITIONS)
    for condition, items in inputs.items():
        for variant, item in items.items():
            assert set(item) == {"item_id", "condition", "language", "file", "context", "code"}
            text = json.dumps(item)
            assert "CVE-2099" not in text and "finding" not in text and "CWE" not in text
            assert item["item_id"] == corpus.item_id(candidate["family_id"], variant) and variant not in item["item_id"]
    assert inputs["A_isolated"]["vulnerable"]["context"] is None
    assert "callee: clean" not in (inputs["B_context"]["vulnerable"]["context"] or "")
    assert "callee: clean" in inputs["B_context"]["corrected"]["context"]
    assert "Analysis facts" in inputs["C_context_facts"]["corrected"]["context"]
    # the abstention item is the caller with the decisive definition withheld, identical in both trees
    assert inputs["B_context"]["insufficient"]["code"].startswith("def handler")
    assert "<definition not provided>" in inputs["B_context"]["insufficient"]["context"]
    rows = corpus.supervision({"family_id": candidate["family_id"]}, candidate, outcome, built, {"CWE-78": "OS Command Injection"})
    vulnerable = next(r for r in rows if r["variant"] == "vulnerable")
    assert vulnerable["safeguards_missing"] and vulnerable["conclusions"][0]["basis"] == "verified_execution"
    public = pilot.public_supervision(vulnerable)
    assert all("claim" not in f for s in pilot.FACT_SECTIONS for f in public[s])


def test_redaction_removes_advisory_identifiers():
    text, n = corpus.redact("// see CVE-2021-1234 and GHSA-abcd-efgh-ijkl https://nvd.nist.gov/vuln/detail/x")
    assert n == 3 and "CVE-" not in text and "GHSA-" not in text and "nvd" not in text


# --------------------------------------------------------------------------------------------
# Acceptance: frozen order, quotas, one family per repository, CWE cap, redistribution
# --------------------------------------------------------------------------------------------


def _plan(entries, quotas):
    return {"order": [e[0] for e in entries], "quotas": quotas, "target_families": sum(quotas.values()),
            "candidates": [{"cve": c, "language": l, "repository_key": r, "primary_cwe": w} for c, l, r, w in entries]}


def _ok():
    return {"verification": {"status": "verified_property_difference"}, "line_map": {"status": "exact"},
            "build": {"status": "built"}}


def test_acceptance_is_a_pure_function_of_plan_and_outcomes(monkeypatch):
    monkeypatch.setattr(pilot, "CWE_CAP", 2)
    entries = [("C1", "go", "r1", "CWE-1"), ("C2", "go", "r1", "CWE-2"), ("C3", "python", "r3", "CWE-1"),
               ("C4", "go", "r4", "CWE-1"), ("C5", "go", "r5", "CWE-3"), ("C6", "python", "r6", "CWE-4")]
    plan = _plan(entries, {"go": 2, "python": 2})
    outcomes = {c: _ok() for c, *_ in entries}
    outcomes["C6"] = {"verification": {"status": "incomplete", "reason": "x"}}
    state = pilot.accepted(plan, outcomes)
    assert state["decisions"]["C2"] == "verified_not_selected:repository_already_selected"
    assert state["decisions"]["C4"] == "verified_not_selected:cwe_cap"
    assert state["decisions"]["C6"].startswith("rejected:incomplete")
    # python is exhausted with an open slot, but go has no verified surplus either: nothing moves
    assert state["slot_moves"] == [] and state["selected"] == ["C1", "C3", "C5"]
    more = {**outcomes, "C7": _ok()}
    plan7 = _plan(entries + [("C7", "go", "r7", "CWE-5")], {"go": 2, "python": 2})
    moved = pilot.accepted(plan7, more)
    assert moved["slot_moves"] == [["python", "go"]] and moved["decisions"]["C7"] == "selected"
    assert pilot.accepted(plan, dict(reversed(list(outcomes.items())))) == state
    unbuilt = {**outcomes, "C5": {**_ok(), "build": {"status": "excluded", "reason": "target_exceeds_150_lines"}}}
    assert pilot.accepted(plan, unbuilt)["decisions"]["C5"] == "rejected:build_target_exceeds_150_lines"


def test_frozen_plan_and_committed_pilot_are_consistent():
    plan = pilot.load_plan()
    assert plan["counts"]["cases"] == 230 and len(plan["order"]) == plan["counts"]["eligible"]
    assert all(not c["screen"]["excluded"] for c in plan["candidates"] if c["cve"] in plan["order"])
    families = [json.loads(l) for l in (pilot.DATA / "families.jsonl").read_text().splitlines()]
    labels = ess1.load_labels()
    manifest = json.loads((pilot.DATA / "inputs_manifest.json").read_text())
    assert set(manifest["conditions"]) == set(corpus.CONDITIONS)
    for condition in corpus.CONDITIONS:
        assert set(manifest["conditions"][condition]) == set(labels)
    assert {l["family_id"] for l in labels.values()} == {f["family_id"] for f in families}
    for family in families:
        assert family["verification"]["status"] == "verified_property_difference" and family["status"] == "built"
        assert family["fixed_tree_reproducible"] and family["cve"] in plan["order"]
        assert "snippet" not in json.dumps(family)
    exclusions = json.loads((pilot.DATA / "exclusions.json").read_text())
    assert sorted(exclusions["cves"]) == sorted(f["cve"] for f in families)
    for line in (pilot.DATA / "supervision.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert all("claim" not in f for s in pilot.FACT_SECTIONS for f in row[s])
    summary = json.loads((pilot.DATA / "summary.json").read_text())
    assert summary["corpus"]["families"] == len(families) and summary["human_review"].startswith("none")


# --------------------------------------------------------------------------------------------
# ESS-1 metrics, criteria and gating
# --------------------------------------------------------------------------------------------


def _scored(family, expected, f, n=0.0, a=-5.0, language="go"):
    return {"family": family, "expected": expected, "logprob": {"finding": f, "no_finding": n, "abstain": a},
            "language": language}


def test_score_metrics_exclude_each_vulnerable_items_own_twin():
    rows = [_scored("a", "finding", 2), _scored("a", "no_finding", 1), _scored("b", "finding", 0.5),
            _scored("b", "no_finding", 0.8), _scored("a", "abstain", -3, a=1)]
    m = ess1.score_metrics(rows)
    assert m["cross_pair_auc"] == 0.5  # (a vs b-fix: win) + (b vs a-fix: loss); twins excluded
    assert m["matched_pair_auc"] == 0.5 and m["roc_auc"] == 0.5 and m["abstain_auc"] == 1.0
    assert ess1.recall_at_fpr([3, 2, 1], [2.5, 0], 0.5) == 1.0
    assert ess1.recall_at_fpr([3, 2, 1], [2.5, 0], 0.0) == pytest.approx(1 / 3)


def test_contrast_is_deterministic_and_advancement_follows_the_frozen_rule():
    a = [r for f in "abcdef" for r in (_scored(f, "finding", 0.1), _scored(f, "no_finding", 0.2))]
    c = [r for f in "abcdef" for r in (_scored(f, "finding", 2.0), _scored(f, "no_finding", 0.1))]
    first = ess1.contrast({"A_isolated": a, "C_context_facts": c}, "A_isolated", "C_context_facts", "cross_pair_auc")
    assert first == ess1.contrast({"A_isolated": a, "C_context_facts": c}, "A_isolated", "C_context_facts", "cross_pair_auc")
    assert first["estimate"] == 1.0 and first["ci95"][0] > 0
    arm = {"scores": {"A_isolated": {}, "C_context_facts": {}},
           "contrasts": [{"contrast": "C_context_facts - A_isolated", "metric": "cross_pair_auc", "estimate": 0.06},
                         {"contrast": "C_context_facts - A_isolated", "metric": "recall_at_fpr_0.10", "estimate": 0.12}],
           "generated": {"A_isolated": {"unsupported_claim_rate": 0.1}, "C_context_facts": {"unsupported_claim_rate": 0.12}},
           "families": {"C_context_facts": {"non_negative_share": 0.7}},
           "by_language": {"C_context_facts": {"go": {"families": 6, "cross_pair_auc_change": 0.02}}}}
    replication = {"contrasts": [{"contrast": "C_context_facts - A_isolated", "metric": "cross_pair_auc", "estimate": 0.01}]}
    assert ess1.advancement({"arms": {ess1.PRIMARY_ARM: arm, "qwen_q1_step200": replication}})["status"] == "signal"
    arm["contrasts"][0]["estimate"] = 0.04
    assert ess1.advancement({"arms": {ess1.PRIMARY_ARM: arm, "qwen_q1_step200": replication}})["status"] == "no_signal"


def test_unsupported_claims_and_generated_metrics():
    assert ess1.unsupported_claims("`run_cmd` passes `user_input` to os.system", "def run_cmd(user_input): os.system(x)") == {
        "checked": 3, "unsupported": 0}
    assert ess1.unsupported_claims("calls `sanitize_path` first", "def f(): pass")["unsupported"] == 1
    labels = {"v": {"localization": [[3, 4]], "cwe": "CWE-78", "alternate_cwes": []}, "f": {"localization": []}}
    rows = [{"item_id": "v", "family": "x", "expected": "finding", "decision": "finding", "cwe": "CWE-78",
             "start_line": 4, "end_line": 5, "evidence": "x", "visible": "x"},
            {"item_id": "f", "family": "x", "expected": "no_finding", "decision": "finding", "cwe": "CWE-78",
             "start_line": 1, "end_line": 1, "evidence": "x", "visible": "x"}]
    m = ess1.generation_metrics(rows, labels)
    assert m["strict_recall"] == 1.0 and m["false_positive_rate"] == 1.0 and m["precision"] == 0.5


def test_gpu_inference_requires_separate_approval(monkeypatch):
    monkeypatch.delenv(ess1.APPROVAL, raising=False)
    with pytest.raises(SystemExit, match="ESS1_GPU_APPROVED"):
        ess1.run_arm(ess1.PRIMARY_ARM)
    assert ess1.PREREGISTRATION["frozen_before_inference"] and ess1.PREREGISTRATION["matched_fpr"] == 0.10


def test_lexical_baseline_is_leave_one_family_out():
    items = [{"item_id": i, "code": code, "context": None} for i, code in
             (("v1", "exec(a)"), ("f1", "exec(quote(a))"), ("v2", "exec(b)"), ("f2", "exec(quote(b))"))]
    labels = {"v1": {"family_id": "1", "decision": "finding"}, "f1": {"family_id": "1", "decision": "no_finding"},
              "v2": {"family_id": "2", "decision": "finding"}, "f2": {"family_id": "2", "decision": "no_finding"}}
    scores = ess1.lexical_scores(items, labels)
    assert scores["v1"] > scores["f1"] and scores["v2"] > scores["f2"]


def test_budget_requires_the_pinned_tokenizer(tmp_path):
    fake = tmp_path / "tokenizer.json"
    fake.write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        corpus.Budget(fake)
    assert hashlib.sha256(b"{}").hexdigest() != corpus.TOKENIZER_SHA256


def test_gpu_runner_resumes_per_item_and_reports_without_code(tmp_path, monkeypatch):
    """The ESS-1 runner with a fixture backend: scores, generations, resume and the aggregate report."""
    from types import SimpleNamespace
    from sentinel.eval import decision_scores

    data, inputs, out = tmp_path / "data", tmp_path / "inputs", tmp_path / "out"
    data.mkdir(), inputs.mkdir()
    labels, manifest = [], {"conditions": {}}
    families = [f"fam{i}" for i in range(4)]
    for condition in corpus.CONDITIONS:
        rows = []
        for f in families:
            for variant, decision in (("vulnerable", "finding"), ("corrected", "no_finding")):
                code = "def f(x):\n    os.system(x)\n" if variant == "vulnerable" else "def f(x):\n    run([x])\n"
                rows.append({"item_id": corpus.item_id(f, variant), "condition": condition, "language": "Python",
                             "file": "a.py", "context": None if condition == "A_isolated" else "ctx", "code": code})
                if condition == "A_isolated":
                    labels.append({"item_id": corpus.item_id(f, variant), "family_id": f, "variant": variant,
                                   "decision": decision, "language": "python", "cwe": "CWE-78" if decision == "finding" else None,
                                   "alternate_cwes": [], "localization": [[2, 2]]})
        (inputs / f"{condition}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["conditions"][condition] = {r["item_id"]: hashlib.sha256(ess1.canonical(r).encode()).hexdigest() for r in rows}
    (data / "labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in labels))
    (data / "inputs_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(ess1, "DATA", data)
    monkeypatch.setattr(ess1, "OUT", out)

    class Backend:
        generation = SimpleNamespace(max_new_tokens=384)
        calls = 0

        def load(self):
            pass

        def generate(self, messages):
            Backend.calls += 1
            vulnerable = "os.system" in messages[-1]["content"]
            text = ('{"decision": "finding", "cwe": "CWE-78", "start_line": 2, "end_line": 2, "evidence": "`x` reaches os.system"}'
                    if vulnerable else '{"decision": "no_finding", "evidence": "argument list, no shell"}')
            return SimpleNamespace(text=text, interrupted=False)

    class Scorer:
        ids = {"finding": 1, "no_finding": 2, "abstain": 3}

        def __init__(self, backend, prompt_version):
            pass

        def __call__(self, case):
            vulnerable = "os.system" in case["code"]
            bonus = 0.0 if case["context"] is None else 1.0
            return {"logprob": {"finding": (1.0 + bonus) if vulnerable else -1.0, "no_finding": 0.0, "abstain": -3.0},
                    "prefix_greedy": True}

    monkeypatch.setattr(ess1, "_backend", lambda arm: (Backend(), SimpleNamespace(model_id="m", revision="r"),
                                                       {"weights_sha256": "w"}))
    monkeypatch.setattr(decision_scores, "HFDecisionScorer", Scorer)
    monkeypatch.setenv(ess1.APPROVAL, "1")
    ess1.run_arm(ess1.PRIMARY_ARM, inputs_dir=inputs, log=lambda *_: None)
    first = Backend.calls
    ess1.run_arm(ess1.PRIMARY_ARM, inputs_dir=inputs, log=lambda *_: None)
    assert first == 8 * len(corpus.CONDITIONS) and Backend.calls == first  # resumed: nothing regenerated
    result = ess1.report(arms=(ess1.PRIMARY_ARM,), inputs_dir=inputs)
    arm = result["arms"][ess1.PRIMARY_ARM]
    assert arm["scores"]["A_isolated"]["cross_pair_auc"] == 1.0
    assert arm["generated"]["A_isolated"]["strict_recall"] == 1.0
    assert arm["generated"]["A_isolated"]["unsupported_claim_rate"] == 0.0
    assert "os.system" not in json.dumps(result)
