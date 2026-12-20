"""Runner revision 5: the three-state contract (Base, Base+Tests, Gold+Tests) never promotes an import, syntax,
collection or environment failure, a skipped or uncollected target, stale build artifacts or an unparseable report;
the structured report parsers work without any output tail; the language profiles pick toolchains and refuse
silent cgo skips."""
import json

import pytest

from sentinel.garden.v8 import three_state as ts

JUNIT_OK = """<testsuites><testsuite name="pytest" tests="2">
<testcase classname="tests.test_x" name="test_ok"/>
<testcase classname="tests.test_x" name="test_guard"/>
</testsuite></testsuites>"""
JUNIT_ASSERT = """<testsuites><testsuite name="pytest" tests="2">
<testcase classname="tests.test_x" name="test_ok"/>
<testcase classname="tests.test_x" name="test_guard"><failure message="AssertionError: assert 'x' == 'y'">
def test_guard(): assert sanitize('x') == 'y'</failure></testcase>
</testsuite></testsuites>"""
JUNIT_IMPORT = """<testsuites><testsuite name="pytest" tests="1">
<testcase classname="" name="tests.test_x"><error message="collection failure">ImportError while importing test module
E   ImportError: cannot import name 'sanitize' from 'app'</error></testcase>
</testsuite></testsuites>"""
JUNIT_SKIPPED = """<testsuites><testsuite name="pytest" tests="2">
<testcase classname="tests.test_x" name="test_ok"/>
<testcase classname="tests.test_x" name="test_guard"><skipped message="needs libfoo"/></testcase>
</testsuite></testsuites>"""
JUNIT_EMPTY = """<testsuites><testsuite name="pytest" tests="0"></testsuite></testsuites>"""


def junit(text):
    return ts.parse_junit(text, exit_code=0)


def test_junit_reports_are_parsed_by_test_name_and_failure_kind():
    report = junit(JUNIT_ASSERT)
    assert report.parsed and report.collected == 2
    assert report.tests["tests.test_x::test_guard"] == {"status": "failed", "kind": "assertion",
                                                        "message": report.tests["tests.test_x::test_guard"]["message"]}
    crashed = junit(JUNIT_IMPORT)
    assert crashed.tests == {} and ts.failure_kind(crashed.collection_errors[0]) == "import"
    assert junit(JUNIT_SKIPPED).tests["tests.test_x::test_guard"]["status"] == "skipped"
    assert not ts.parse_junit("FAILED tests/test_x.py::test_guard - AssertionError").parsed  # a tail is no report


def test_the_three_states_admit_only_an_assertion_failure_that_the_fix_turns_into_a_pass():
    verdict = ts.admit(junit(JUNIT_OK), junit(JUNIT_ASSERT), junit(JUNIT_OK))
    assert verdict["status"] == "verified_property_difference"
    assert verdict["target_tests"] == ["tests.test_x::test_guard"]
    # (ii) an ImportError on the vulnerable tree is never Tier A
    assert ts.admit(junit(JUNIT_OK), junit(JUNIT_IMPORT), junit(JUNIT_OK))["status"] == "incomplete"
    import_in_test = JUNIT_ASSERT.replace("AssertionError: assert 'x' == 'y'", "ImportError: cannot import name 'q'")
    verdict = ts.admit(junit(JUNIT_OK), junit(import_in_test), junit(JUNIT_OK))
    assert verdict == {"status": "incomplete", "reason": "base_tests_failure_is_import", "contract": ts.VERSION,
                       "tests": ["tests.test_x::test_guard"]}
    # (iii) the target must be collected and pass on the fix, not be skipped; zero collected tests never pass
    assert ts.admit(junit(JUNIT_OK), junit(JUNIT_ASSERT), junit(JUNIT_SKIPPED))["reason"] == "target_test_skipped_on_gold"
    assert ts.admit(junit(JUNIT_OK), junit(JUNIT_ASSERT), junit(JUNIT_EMPTY))["reason"] == "gold_tests_collected_nothing"
    # (i) a base that cannot start (environment or import crash) cannot be judged
    assert ts.admit(junit(JUNIT_IMPORT), junit(JUNIT_ASSERT), junit(JUNIT_OK))["reason"].startswith("base_does_not_start")
    # (iv) stale build output and (v) an unparseable report
    assert ts.admit(junit(JUNIT_OK), junit(JUNIT_ASSERT), junit(JUNIT_OK), fresh_artifacts=False)["reason"] == \
        "stale_artifacts"
    tail = ts.parse_junit("FAILED test_guard - AssertionError", exit_code=1)
    assert ts.admit(junit(JUNIT_OK), tail, junit(JUNIT_OK))["reason"] == "unstructured_report"
    # the fix's own test fails on the fix, or never fails before it: no evidence for the label
    assert ts.admit(junit(JUNIT_OK), junit(JUNIT_ASSERT), junit(JUNIT_ASSERT))["reason"] == "reference_fix_fails_poc"
    assert ts.admit(junit(JUNIT_OK), junit(JUNIT_OK), junit(JUNIT_OK))["reason"] == "poc_passes_on_vulnerable_tree"
    # a target restricted to the fix's own tests
    assert ts.admit(junit(JUNIT_OK), junit(JUNIT_ASSERT), junit(JUNIT_OK), target_names={"test_other"})["status"] != \
        "verified_property_difference"
    # a timed-out state is never evidence
    timed_out = ts.parse_junit(JUNIT_ASSERT, exit_code=None, timed_out=True)
    assert ts.admit(junit(JUNIT_OK), timed_out, junit(JUNIT_OK)) == {
        "status": "incomplete", "reason": "timeout", "contract": ts.VERSION, "state": "base_tests"}


def _go(events):
    return "\n".join(json.dumps(e) for e in events)


def test_go_json_reports_separate_build_failures_from_test_failures():
    passed = _go([{"Action": "run", "Package": "p", "Test": "TestGuard"},
                  {"Action": "pass", "Package": "p", "Test": "TestGuard"}, {"Action": "pass", "Package": "p"}])
    failed = _go([{"Action": "run", "Package": "p", "Test": "TestGuard"},
                  {"Action": "output", "Package": "p", "Test": "TestGuard", "Output": "    x_test.go:9: got 1, want 0\n"},
                  {"Action": "fail", "Package": "p", "Test": "TestGuard"}, {"Action": "fail", "Package": "p"}])
    build = "# p\n./x_test.go:4:2: undefined: Sanitize\n" + _go([{"Action": "fail", "Package": "p"}])
    base = ts.parse_go_json(passed)
    assert base.tests == {"p.TestGuard": {"status": "passed"}}
    assert ts.parse_go_json(failed).tests["p.TestGuard"]["kind"] == "assertion"
    broken = ts.parse_go_json(build)
    assert broken.tests == {} and ts.failure_kind(broken.collection_errors[0]) == "syntax"
    assert ts.admit(base, ts.parse_go_json(failed), base)["status"] == "verified_property_difference"
    assert ts.admit(base, broken, base)["reason"].startswith("base_tests_collection_failure")
    skipped = _go([{"Action": "skip", "Package": "p", "Test": "TestGuard"}, {"Action": "pass", "Package": "p"}])
    assert ts.admit(base, ts.parse_go_json(failed), ts.parse_go_json(skipped))["status"] == "incomplete"
    assert not ts.parse_go_json("ok  	p	0.01s").parsed


def test_jest_vitest_and_mocha_json_reports():
    def jest(status, message=""):
        return json.dumps({"testResults": [{"name": "/w/test/a.test.js", "status": "failed" if status == "failed" else "passed",
                                            "assertionResults": [{"fullName": "guards input", "status": status,
                                                                  "failureMessages": [message] if message else []}]}]})

    ok, bad = ts.parse_jest_vitest(jest("passed")), ts.parse_jest_vitest(jest("failed", "expect(received).toBe(expected)"))
    assert ts.admit(ok, bad, ok)["status"] == "verified_property_difference"
    api = ts.parse_jest_vitest(jest("failed", "TypeError: sanitize is not a function"))
    assert ts.admit(ok, api, ok)["reason"] == "base_tests_failure_is_api"
    unloaded = ts.parse_jest_vitest(json.dumps({"testResults": [{"name": "/w/test/a.test.js", "status": "failed",
                                                                  "message": "Cannot find module '../lib/sanitize'",
                                                                  "assertionResults": []}]}))
    assert ts.admit(ok, unloaded, ok)["reason"] == "base_tests_collection_failure:module_not_found"
    mocha_ok = ts.parse_mocha(json.dumps({"stats": {"failures": 0}, "tests": [{"fullTitle": "x guards", "file": "t.js",
                                                                               "err": {}}], "pending": []}))
    mocha_bad = ts.parse_mocha(json.dumps({"stats": {"failures": 1}, "tests": [
        {"fullTitle": "x guards", "file": "t.js", "err": {"name": "AssertionError", "message": "expected 1 to equal 0"}}]}))
    assert ts.admit(mocha_ok, mocha_bad, mocha_ok)["status"] == "verified_property_difference"
    hook = ts.parse_mocha(json.dumps({"stats": {"failures": 1}, "tests": [], "pending": []}))
    assert hook.collection_errors and not ts.parse_mocha("1 passing").parsed


def test_language_profiles_pick_toolchains_and_never_skip_cgo_silently():
    assert ts.go_toolchain("module m\n\ngo 1.21\n", "1.22.5") is None
    assert ts.go_toolchain("module m\n\ngo 1.23\n", "1.22.5") == "go1.23.0"
    assert ts.go_toolchain("module m\ngo 1.22\ntoolchain go1.24.1\n", "1.22.5") == "go1.24.1"
    cgo = {"a.go": 'package a\n\nimport "C"\n', "b.go": "//go:build linux && cgo\n\npackage a\n", "c.go": "package a\n"}
    assert ts.go_requires_cgo(cgo) == ["a.go", "b.go"]
    assert ts.python_version(">=3.7,<3.10") == "3.9" and ts.python_version(">=3.8") == "3.12"
    assert ts.python_version("~=3.10") == "3.12" and ts.python_version(">=3.13") is None
    assert ts.python_version(None) == "3.12" and ts.python_version("!=3.12.*,>=3.9") == "3.11"
    pm = ts.js_package_manager({"pnpm-lock.yaml", "package.json"}, {"packageManager": "pnpm@9.1.0"})
    assert pm == {"manager": "pnpm", "declared": "pnpm", "workspaces": False, "consistent": True}
    assert ts.js_package_manager({"yarn.lock"}, {"workspaces": ["packages/*"]})["workspaces"] is True
    assert ts.stale_dist({"main": "./dist/index.js"}, {"src/index.ts"}) == "dist/index.js"
    assert ts.stale_dist({"main": "index.js"}, {"index.js"}) is None
    assert ts.stale_dist({"exports": {".": {"import": "./lib/x.mjs"}}}, {"lib/x.mjs"}) is None


@pytest.mark.parametrize("message, kind", [
    ("ModuleNotFoundError: No module named 'foo'", "module_not_found"),
    ("SyntaxError: invalid syntax", "syntax"),
    ("AttributeError: module 'app' has no attribute 'escape'", "api"),
    ("AssertionError: expected 'a' to equal 'b'", "assertion"),
    ("x_test.go:12: Not equal: expected: 1 actual: 2", "assertion"),
    ("ENOTFOUND registry.npmjs.org", "environment"),
    ("panic: runtime error", "other"),
])
def test_failure_kinds(message, kind):
    assert ts.failure_kind(message) == kind


def test_go_test_failures_are_test_level_and_mocha_reports_survive_console_output():
    failed = _go([{"Action": "run", "Package": "p", "Test": "TestDoS"},
                  {"Action": "output", "Package": "p", "Test": "TestDoS", "Output": "    x_test.go:9: took too long\n"},
                  {"Action": "fail", "Package": "p", "Test": "TestDoS"}, {"Action": "fail", "Package": "p"}])
    assert ts.parse_go_json(failed).tests["p.TestDoS"]["kind"] == "assertion"  # t.Error output of any wording
    noisy = 'console output from a test\n{ "not": "the report" }\n' + json.dumps(
        {"stats": {"failures": 0}, "tests": [{"fullTitle": "x", "file": "t.js", "err": {}}], "pending": []}, indent=2)
    report = ts.parse_mocha(noisy)
    assert report.parsed and report.tests == {"t.js::x": {"status": "passed"}}
    assert ts.failure_kind("Failed: DID NOT RAISE <class 'ValueError'>") == "assertion"


def test_an_incomplete_run_never_proves_or_disputes_a_fix():
    base, before, after = junit(JUNIT_OK), junit(JUNIT_ASSERT), junit(JUNIT_OK)
    assert ts.admit(base, ts.Report(False, timed_out=True), after)["reason"] == "timeout"
    assert ts.admit(base, ts.Report(True), after)["status"] == "incomplete"
    after.exit_code = 137
    assert ts.admit(base, before, after)["reason"] == "abnormal_exit"
    after.exit_code = 1
    assert ts.admit(base, before, after)["reason"] == "unexplained_exit"
    after.exit_code = 0
    before.tests["second"] = {"status": "failed", "kind": "environment"}
    assert ts.admit(base, before, after)["status"] == "incomplete"
    before.tests["second"]["kind"] = "assertion"
    assert ts.admit(base, before, after)["reason"] == "target_test_not_in_gold"
    after.tests["second"] = {"status": "skipped"}
    assert ts.admit(base, before, after)["reason"] == "target_test_skipped_on_gold"


def test_reject_ambiguous_names_and_go_crash():
    test = {"fullName": "control", "status": "passed"}
    repeated = ts.parse_jest_vitest(json.dumps({"testResults": [{"assertionResults": [test, test]}]}))
    assert repeated.collection_errors
    assert ts.parse_mocha(json.dumps({"tests": [{"fullTitle": "a"}, {"fullTitle": "a"}]})).collection_errors
    ok = {"Package": "p", "Test": "TestLong", "Action": "pass"}
    assert ts.parse_go_json(_go([ok, ok])).collection_errors
    panic = ts.parse_go_json(_go([{**ok, "Action": "output", "Output": "panic: failed"},
                                  {**ok, "Action": "fail"}]))
    passing = ts.parse_go_json(_go([ok]))
    assert ts.admit(passing, panic, passing)["status"] == "incomplete"
    before = ts.Report(True, {"p.TestLong": {"status": "failed", "kind": "assertion"}})
    assert ts.admit(passing, before, passing, target_names={".TestL"})["status"] == "incomplete"
    assert ts.admit(passing, before, passing, target_names={".TestLong"})["status"] == "verified_property_difference"


def test_fix_must_preserve_passing_controls():
    base, before, after = junit(JUNIT_OK), junit(JUNIT_ASSERT), junit(JUNIT_OK)
    before.tests["control"] = {"status": "passed"}
    assert ts.admit(base, before, after)["reason"] == "control_missing_on_gold"
    after.tests["control"] = {"status": "failed", "kind": "assertion"}
    assert ts.admit(base, before, after)["reason"] == "control_failed_on_gold"
