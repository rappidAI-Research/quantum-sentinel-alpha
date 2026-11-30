"""DSO1 CPU diagnostics (sentinel.eval.dso1_audit): data properties and decision-score analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sentinel.eval import dso1_audit as audit


def record(rid: str, decision: str, code: str, *, kind: str | None = None, pair: str | None = None, cwe: str | None = "CWE-79",
           evidence: str = "Example vulnerable to XSS", context: str = "None provided.", published: str = "2025-01-01") -> dict:
    return {
        "record_id": rid,
        "kind": kind or {"finding": "vulnerable", "no_finding": "post_fix", "abstain": "caller_abstention"}[decision],
        "pair_id": pair,
        "input": {"code": code, "context": context, "language": "python", "file": "a.py"},
        "target": {"decision": decision, "cwe": cwe if decision == "finding" else None, "alternate_cwes": [], "evidence": evidence,
                   "evidence_source": "advisory_summary" if decision == "finding" else "derived_template"},
        "provenance": {"code_source_id": "ghsa-osv-fix-commits", "repository_key": "acme/example", "packages": ["example"],
                       "advisory_id": f"GHSA-{rid}", "published": published},
    }


VULN = "def f(x):\n    return render(x)\n"
FIXED = "def f(x):\n    x = escape(x)\n    return render(x)\n"
WITHHELD = "Function `f`. Defined elsewhere in a.py and not shown: `def escape(v)`. File imports: html"


@pytest.fixture()
def workdir(tmp_path: Path) -> Path:
    train = [record("t1", "finding", VULN, pair="p1"), record("t2", "no_finding", FIXED, pair="p1"),
             record("t3", "finding", "eval(x)\n", evidence="`eval` runs attacker input.", cwe="CWE-94")]
    validation = [record("v1", "finding", VULN, pair="q1"), record("v2", "no_finding", FIXED, pair="q1")]
    development = [
        record("d1", "finding", VULN, pair="r1"), record("d2", "no_finding", FIXED, pair="r1", context=WITHHELD),
        record("d3", "finding", "def g(y):\n    return y\n", pair="r2", cwe="CWE-22"), record("d4", "no_finding", "def g(y):\n  return y\n", pair="r2"),
        record("d5", "finding", "os.system(cmd)\n", cwe="CWE-999", published="2026-09-01"),
        record("d6", "abstain", "h(z)\n", context=WITHHELD),
    ]
    (tmp_path / "development").mkdir()
    for name, rows in (("train.jsonl", train), ("validation.jsonl", validation), ("development/records.jsonl", development)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # a final test next to them must never be read
    (tmp_path / "final_test.jsonl").write_text("not json\n", encoding="utf-8")
    return tmp_path


def test_data_report_measures_evidence_pairs_and_context(workdir: Path) -> None:
    report = audit.data_report(audit.load_sets(workdir))
    train = report["per_set"]["train"]
    assert train["real_findings"] == 2
    assert train["real_finding_evidence"]["title_like"]["n"] == 1  # "Example vulnerable to XSS"
    assert train["real_finding_evidence"]["names_package_or_repository"]["n"] == 1
    assert train["real_finding_evidence"]["names_a_code_identifier"]["n"] == 1  # `eval`
    assert train["pair_diff"]["fix_only_adds_lines"]["n"] == 1 and train["pair_diff"]["fixed_longer"]["n"] == 1
    dev = report["per_set"]["development"]
    assert dev["pair_diff"]["identical_after_normalization"]["n"] == 1  # d3/d4 differ in whitespace only
    assert dev["pair_diff"]["fix_calls_withheld_helper"]["n"] == 1  # escape is withheld in d2's context
    assert dev["abstain_with_withheld_code_in_context"]["n"] == 1
    assert dev["findings_published_after_foundation_release"]["n"] == 1
    assert dev["cwe_trained"] == {"<5": 1, "never": 2}


def scores(path: Path, values: dict[str, tuple[float, str]], expected: dict[str, str]) -> Path:
    rows = [{"case_id": cid, "expected": expected[cid], "pair_id": None, "decision": d,
             "logprob": {"finding": s, "no_finding": 0.0, "abstain": -5.0}, "prefix_greedy": True, "greedy_in_decisions": True}
            for cid, (s, d) in values.items()]
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return path


EXPECTED = {"d1": "finding", "d2": "no_finding", "d3": "finding", "d4": "no_finding", "d5": "finding", "d6": "abstain"}


def test_score_report_separates_ranking_pairs_and_length(workdir: Path, tmp_path: Path) -> None:
    a = scores(tmp_path / "a.json", {"d1": (2.0, "finding"), "d2": (1.0, "finding"), "d3": (-1.0, "no_finding"), "d4": (0.5, "no_finding"),
                                     "d5": (-2.0, "abstain"), "d6": (-3.0, "abstain")}, EXPECTED)
    b = scores(tmp_path / "b.json", {"d1": (2.0, "finding"), "d2": (-1.0, "no_finding"), "d3": (1.0, "finding"), "d4": (0.0, "no_finding"),
                                     "d5": (-2.0, "no_finding"), "d6": (-3.0, "abstain")}, EXPECTED)
    report = audit.scores_report(audit.load_sets(workdir), {"A": a, "B": b})
    ra = report["runs"]["A"]
    # positives 2, -1, -2 against negatives 1, 0.5: only the 2.0 finding ranks above both
    assert ra["auc_finding_vs_no_finding"] == pytest.approx(2 / 6, abs=1e-4)
    assert ra["pairs"]["pairs"] == 2
    assert ra["pairs"]["ordering"]["vulnerable_above_fix"] == 0.5
    assert ra["pairs"]["ordering_fixed_half_longer"] == {"pairs": 1, "vulnerable_above_fix": 1.0}
    assert ra["pairs"]["ordering_fixed_half_not_longer"] == {"pairs": 1, "vulnerable_above_fix": 0.0}
    assert ra["abstain"] == {"cases": 1, "recall": 1.0, "findings_abstained": 1, "negatives_abstained": 0}
    assert ra["diagnostic_recall_at_fpr"]["0.05"] == pytest.approx(1 / 3, abs=1e-4)
    # 3 findings x 2 negatives = 6 comparisons, 2 of them twins; across pairs: d1 (2.0) beats d4 (0.5),
    # d3 (-1.0) loses to d2 (1.0); d5 (-2.0) loses to both
    assert ra["pairs"]["comparisons"] == 6 and ra["pairs"]["within_pair_share_of_comparisons"] == pytest.approx(2 / 6, abs=1e-4)
    assert ra["pairs"]["auc_cross_pairs"] == pytest.approx(1 / 4, abs=1e-4)
    assert ra["pairs"]["at_decisions"]["both_flagged"] == 1 and ra["pairs"]["at_decisions"]["both_missed"] == 1
    cross = report["cross_run"]
    assert cross["detected_by_no_run"] == 1 and cross["never_detected_case_ids"] == ["d5"]
    assert cross["pair_transitions"]["A->B"] == {"both_flagged->discriminated": 1, "both_missed->discriminated": 1}


def test_recall_at_fpr_never_exceeds_the_allowed_false_positives() -> None:
    rows = [{"expected": "finding", "logprob": {"finding": s, "no_finding": 0.0}} for s in (3, 2, 1, 0.5)]
    rows += [{"expected": "no_finding", "logprob": {"finding": s, "no_finding": 0.0}} for s in (2.5, 0.8, 0.1, -1, -2, -3, -4, -5, -6, -7)]
    assert audit.recall_at_fpr(rows, 0.0) == 0.25  # only 3 lies above the top negative 2.5
    assert audit.recall_at_fpr(rows, 0.10) == 0.75  # one false positive allowed: cut at 0.8
    assert audit.recall_at_fpr(rows, 0.20) == 1.0


def test_scores_must_cover_the_development_cases(workdir: Path, tmp_path: Path) -> None:
    partial = scores(tmp_path / "p.json", {"d1": (1.0, "finding")}, EXPECTED)
    with pytest.raises(ValueError, match="not scored on the cases of this split"):
        audit.scores_report(audit.load_sets(workdir), {"P": partial})
    run_artifact = tmp_path / "run.json"
    run_artifact.write_text(json.dumps({"predictions": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a decision-score file"):
        audit.scores_report(audit.load_sets(workdir), {"R": run_artifact})


def test_the_audit_never_reads_a_final_test_or_holdout() -> None:
    assert set(audit.SETS) == {"train", "validation", "development"}
    assert not any("final" in p or "holdout" in p for p in audit.SETS.values())


def test_semantic_lines_know_comments_per_language() -> None:
    go = "func f(p *int) {\n\t// note\n\t*p = 1\n\t/* block\n\t * still comment\n\t */\n\treturn\n}"
    assert audit.semantic_lines(go, "go") == ["funcf(p*int){", "", "*p=1", "", "", "", "return", "}"]
    js = "class A {\n  #count = 0;\n  *items() { yield 1; }\n}"
    assert audit.semantic_lines(js, "javascript") == ["classA{", "#count=0;", "*items(){yield1;}", "}"]
    py = "def f():\n    # comment\n    return '#'\n"
    assert audit.semantic_lines(py, "python") == ["deff():", "", "return'#'"]


def test_a_go_dereference_change_is_a_semantic_change() -> None:
    vulnerable = record("a", "finding", "func f(p *int) {\n\t*p = 1\n}\n", pair="p")
    fixed = record("b", "no_finding", "func f(p *int) {\n\t*p = 2\n}\n", pair="p")
    vulnerable["input"]["language"] = fixed["input"]["language"] = "go"
    profile = audit.pair_profile(vulnerable, fixed)
    assert profile["semantic_lines_changed"] == 2 and not profile["identical_after_normalization"]


def test_withheld_names_read_every_signature_form() -> None:
    context = (
        "Function `f`. Defined elsewhere in a.js and not shown: `var randomNumber = function(max)`; "
        "`FormData.prototype._generateBoundary = function ()`; `loadMap(file, prev)`; `async fetchAll(url)`; "
        "`func (c *Client) Do(req *Request) error`; `def escape(value)`. Called in this file by: `main`. File imports: x"
    )
    assert audit.withheld_names(context) == {"randomNumber", "_generateBoundary", "loadMap", "fetchAll", "Do", "escape"}
    assert audit.withheld_names("None provided.") == set()


def pair_rows(flags: dict[str, tuple[bool, bool]]) -> list[dict]:
    rows = []
    for pid, (v, f) in flags.items():
        rows.append({"case_id": f"{pid}v", "pair_id": pid, "expected": "finding", "decision": "finding" if v else "no_finding"})
        rows.append({"case_id": f"{pid}f", "pair_id": pid, "expected": "no_finding", "decision": "finding" if f else "no_finding"})
    return rows


def test_threshold_shift_check_bounds_what_a_moved_threshold_can_explain() -> None:
    a = pair_rows({"p1": (True, False), "p2": (False, False), "p3": (False, False)})
    lower = pair_rows({"p1": (True, False), "p2": (True, False), "p3": (True, True)})  # nested: more flags only
    check = audit.threshold_shift_check(a, lower)
    assert check["delta_discriminated"] == 1 and check["max_delta_from_a_threshold_shift"] == 2
    assert check["explainable_by_a_threshold_shift"]
    both = pair_rows({"p1": (True, True), "p2": (False, False), "p3": (False, False)})
    better = pair_rows({"p1": (True, False), "p2": (True, False), "p3": (True, False)})  # fixes cleared while findings rise
    check = audit.threshold_shift_check(both, better)
    assert check["delta_discriminated"] == 3 and check["delta_fixed_halves_flagged"] == -1
    assert not check["explainable_by_a_threshold_shift"]
    assert check["gain_exceeds_threshold_bound"] and not check["flags_nested"]


def test_threshold_shift_check_looks_at_the_cases_not_only_the_counts() -> None:
    # review round 1 (PR #23): equal counts, swapped cases -- no threshold can both add and remove flags
    a = pair_rows({"p1": (True, False), "p2": (False, False)})
    b = pair_rows({"p1": (False, False), "p2": (True, False)})
    check = audit.threshold_shift_check(a, b)
    assert check["delta_discriminated"] == 0 and check["max_delta_from_a_threshold_shift"] == 0
    assert check["halves_newly_flagged"] == 1 and check["halves_newly_cleared"] == 1
    assert not check["flags_nested"] and not check["explainable_by_a_threshold_shift"]


def test_within_pair_auc_compares_each_function_with_its_own_fix_only(workdir: Path, tmp_path: Path) -> None:
    # review round 1 (PR #23): pairs (1, 0) and (11, 10) are perfectly ordered within pairs; comparing every
    # vulnerable half with every fix would give 0.75
    expected = {"d1": "finding", "d2": "no_finding", "d3": "finding", "d4": "no_finding", "d5": "finding", "d6": "abstain"}
    path = scores(tmp_path / "w.json", {"d1": (1.0, "finding"), "d2": (0.0, "no_finding"), "d3": (11.0, "finding"), "d4": (10.0, "finding"),
                                        "d5": (-2.0, "no_finding"), "d6": (-3.0, "abstain")}, expected)
    pairs = audit.scores_report(audit.load_sets(workdir), {"W": path})["runs"]["W"]["pairs"]
    assert pairs["auc_within_pairs_only"] == 1.0 and pairs["ordering"]["vulnerable_above_fix"] == 1.0


def test_scores_can_be_analyzed_on_the_validation_split(workdir: Path, tmp_path: Path) -> None:
    expected = {"v1": "finding", "v2": "no_finding"}
    path = scores(tmp_path / "val.json", {"v1": (1.0, "finding"), "v2": (-1.0, "no_finding")}, expected)
    report = audit.scores_report(audit.load_sets(workdir), {"V": path}, split="validation")
    assert report["split"] == "validation" and report["runs"]["V"]["pairs"]["ordering"]["vulnerable_above_fix"] == 1.0
    with pytest.raises(ValueError, match="split must be"):
        audit.scores_report(audit.load_sets(workdir), {"V": path}, split="final_test")
