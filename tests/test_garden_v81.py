"""Garden v8.1 (docs/GARDEN_V81_RCA.md): integrity audit, case matrix, surface baselines, hard-negative rules,
CWE refinement, cohort sizing and sealing, and the ESS C/D diagnostic path. CPU only; no model is loaded and no
run artifact of the AWS host is needed (everything below uses committed files or synthetic data)."""
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.eval import garden_v8_eval as gv8
from sentinel.eval import v81_audit, v81_cases
from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.v81 import build, cohorts, forensics, negatives, surface

SCRIPT = PROJECT_ROOT / "scripts" / "garden_v8_aws.sh"


# --------------------------------------------------------------------------------------------
# A1 integrity audit (committed result files)
# --------------------------------------------------------------------------------------------
def test_every_central_number_of_the_brief_matches_the_result_files():
    rows = v81_audit.verify_claims()
    assert len(rows) == 16 and all(r["verified"] for r in rows)


def test_published_subsets_equal_the_full_comparison_and_the_q_checksum_holds():
    p = v81_audit.provenance()
    assert p["validation_v8_arms"]["identical_to_full_comparison"]
    assert p["validation_historical"]["identical_to_full_comparison"]
    assert p["q_step200"]["result_sha256_verified"]


def test_committed_integrity_report_is_reproducible():
    committed = json.loads(v81_audit.OUT.read_text())
    assert committed == json.loads(json.dumps(v81_audit.audit(), sort_keys=True))


def test_spearman_handles_order_reversal_and_ties():
    a = {"x": 1.0, "y": 2.0, "z": 3.0, "w": 4.0}
    assert v81_audit.spearman(a, a) == pytest.approx(1.0)
    assert v81_audit.spearman(a, {k: -v for k, v in a.items()}) == pytest.approx(-1.0)
    assert v81_audit.spearman({"x": 1, "y": 1, "z": 2}, {"x": 1, "y": 2, "z": 3}) == pytest.approx(0.8660254, rel=1e-6)


def test_power_from_interval_widths():
    result = {"arms": {"a": {"scores": {c: {"families": 100} for c in v81_audit.CONDITIONS}}},
              "comparisons": {"b - a": {c: [{"metric": "cross_pair_auc", "ci95": [-0.0392, 0.0392], "estimate": 0.0}]
                                        for c in v81_audit.CONDITIONS}}}
    row = v81_audit.contrast_power(result)["cross_pair_auc:B_context"]
    assert row["median_se"] == pytest.approx(0.02, abs=1e-4)
    assert row["mde_80"] == pytest.approx(2.8016 * 0.02, abs=1e-3)
    assert row["families_needed"]["0.03"] == pytest.approx(100 * (2.8016 * 0.02 / 0.03) ** 2, abs=1)


def test_no_contrast_survives_holm_and_metrics_use_different_scores():
    audit = json.loads(v81_audit.OUT.read_text())
    assert audit["multiplicity"]["validation"]["holm_survivors"] == []
    assert audit["multiplicity"]["ess"]["holm_survivors"] == []
    d = v81_audit.score_definitions()
    assert d["cross_pair_auc"]["uses_two_way_score"] and d["recall_at_fpr"]["uses_three_way_margin"]


# --------------------------------------------------------------------------------------------
# A3 surface baselines
# --------------------------------------------------------------------------------------------
def _brute(items, scores):
    pos = [i for i in items if i["decision"] == "finding"]
    neg = [i for i in items if i["decision"] == "no_finding"]
    w = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0  # noqa: E731
    cross = [w(scores[p["item_id"]], scores[n["item_id"]]) for p in pos for n in neg if p["family_id"] != n["family_id"]]
    same = [w(scores[p["item_id"]], scores[n["item_id"]]) for p in pos for n in neg if p["family_id"] == n["family_id"]]
    return sum(cross) / len(cross), sum(same) / len(same)


def test_pair_metrics_match_brute_force_including_ties():
    rng = random.Random(3)
    items, scores = [], {}
    for f in range(30):
        for d in ("finding", "no_finding"):
            iid = f"{f}:{d}"
            items.append({"item_id": iid, "family_id": f"f{f}", "decision": d})
            scores[iid] = float(rng.randint(0, 6))
    m = surface.pair_metrics(items, scores)
    cross, matched = _brute(items, scores)
    assert m["cross_pair_auc"] == pytest.approx(cross) and m["matched_pair_auc"] == pytest.approx(matched)


def test_surface_features_and_scorers():
    f = surface.features("def f(p):\n    if not ok(p):\n        raise ValueError()\n    # sanitize input\n    return open(escape(p))")
    assert f["guards"] == 1 and f["exits"] >= 1 and f["comment_security_words"] == 1 and f["safeguard_words"] >= 1
    assert surface.SCORERS["shorter_is_vulnerable"]({"code_lines": 3}) > surface.SCORERS["shorter_is_vulnerable"]({"code_lines": 9})


def test_forensics_helpers():
    from collections import Counter
    assert forensics.tvd(Counter(a=2, b=2), Counter(a=2, b=2)) == 0
    assert forensics.tvd(Counter(a=1), Counter(b=1)) == 1
    h = forensics.hierarchy()
    assert forensics.class_of("CWE-79", h) == "CWE-74" and forensics.class_of("CWE-20", h) == "CWE-20"
    items = [{"decision": "no_finding", "condition": "B_context", "evidence": f"The relevant input is checked before use (line {n})."}
             for n in range(5)]
    t = forensics.evidence_templates(items, {})
    assert t["no_finding"]["distinct_templates"] == 1 and t["no_finding"]["top5_share"] == 1.0


# --------------------------------------------------------------------------------------------
# A2 case matrix (synthetic artifacts with the real artifact layout)
# --------------------------------------------------------------------------------------------
@pytest.fixture()
def synthetic_eval(tmp_path, monkeypatch):
    from sentinel.ess import ess1

    labels, inputs = {}, {"A_isolated": [], "B_context": []}
    for f in range(12):
        for variant, decision in (("vulnerable", "finding"), ("corrected", "no_finding"), ("insufficient", "abstain")):
            for c in inputs:
                iid = f"gv8e-{f:02d}{variant[0]}{c[0]}"
                labels[iid] = {"item_id": iid, "family_id": f"fam{f}", "decision": decision, "language": "go", "tier": "B",
                               "cwe": "CWE-22" if decision == "finding" else None,
                               "localization": [[3, 4]] if decision == "finding" else []}
                inputs[c].append({"item_id": iid, "condition": c, "language": "Go", "file": "a.go",
                                  "context": None if c == "A_isolated" else "ctx", "code": "func a(p string) {\n if p == \"\" {\n  return\n }\n os.Open(p)\n}"})
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    monkeypatch.setattr(gv8, "ROOT", tmp_path)
    monkeypatch.setattr(gv8, "MANIFEST", manifest)
    monkeypatch.setattr(gv8, "load_labels", lambda: labels)
    monkeypatch.setattr(gv8, "load_inputs", lambda c: inputs[c])
    monkeypatch.setattr(ess1, "load_labels", lambda: {})
    monkeypatch.setattr(ess1, "load_inputs", lambda c, *a, **k: (_ for _ in ()).throw(OSError("no ESS inputs here")))
    monkeypatch.setattr(v81_cases, "MATRIX", tmp_path / "matrix.jsonl")
    monkeypatch.setattr(v81_cases, "MATRIX_MANIFEST", tmp_path / "matrix.json")
    import hashlib
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rng = random.Random(5)
    for arm in ("qwen_v8_primary", "qwen_v8_control", "ornith_e2_step200", "qwen_q1_step200", "qwen_q1_step346"):
        out = tmp_path / "v8_validation" / arm
        out.mkdir(parents=True)
        (out / "run.json").write_text(json.dumps({"inputs_manifest_sha256": sha}))
        for c, rows in inputs.items():
            with open(out / f"{c}.jsonl", "w") as fh:
                for i in rows:
                    lab = labels[i["item_id"]]
                    lp = {"finding": rng.gauss(1.0 if lab["decision"] == "finding" else 0.0, 1), "no_finding": 0.0, "abstain": -0.5}
                    d = max(lp, key=lp.get)
                    fh.write(json.dumps({"item_id": i["item_id"], "condition": c, "logprob": lp, "decision": d,
                                         "cwe": "CWE-23" if d == "finding" else None, "start_line": 5 if d == "finding" else None,
                                         "end_line": 5 if d == "finding" else None, "evidence": "calls `os.Open` with `q`"}) + "\n")
    return labels


def test_case_matrix_is_code_free_complete_and_analyzable(synthetic_eval):
    meta = v81_cases.export()
    assert meta["rows"] == 72 and len(meta["included"]["v8_validation"]["B_context"]) == 5
    text = v81_cases.MATRIX.read_text()
    assert "os.Open(p)" not in text and "calls `os.Open`" not in text  # no code, no reply text
    result = v81_cases.analyze(v81_cases.load_matrix(v81_cases.MATRIX, v81_cases.MATRIX_MANIFEST))
    arm = result["arms"]["qwen_v8_primary"]
    assert set(arm["attribution"]) <= {"calibration", "discrimination", "schema"}
    assert arm["error_types"].get("cwe_related_not_exact", 0) > 0  # CWE-23 is a MITRE child of CWE-22
    assert "qwen_v8_primary - qwen_v8_control" in result["pairwise"]


def test_case_matrix_skips_incomplete_conditions_and_detects_tampering(synthetic_eval):
    path = gv8.ROOT / "v8_validation" / "qwen_v8_primary" / "B_context.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    meta = v81_cases.export()
    assert "qwen_v8_primary" not in meta["included"]["v8_validation"]["B_context"]
    v81_cases.MATRIX.write_text(v81_cases.MATRIX.read_text() + "\n")
    with pytest.raises(ValueError, match="differs"):
        v81_cases.load_matrix(v81_cases.MATRIX, v81_cases.MATRIX_MANIFEST)


def test_cwe_relation():
    h = forensics.hierarchy()
    assert v81_cases._cwe_relation("CWE-22", "CWE-22", h) == "exact"
    assert v81_cases._cwe_relation("CWE-23", "CWE-22", h) == "child_of_label"
    assert v81_cases._cwe_relation("CWE-74", "CWE-79", h) == "parent_of_label"
    assert v81_cases._cwe_relation("CWE-89", "CWE-22", h) == "unrelated"


# --------------------------------------------------------------------------------------------
# B2 hard negatives: structural relations only
# --------------------------------------------------------------------------------------------
def _call(name, line, arguments="", text="", conditions=()):
    return SimpleNamespace(name=name, line=line, arguments=arguments, text=text or f"{name}({arguments})",
                           conditions=list(conditions), receiver=None)


def _unit(calls, params=("p",), exits=()):
    return SimpleNamespace(params=list(params), calls=calls, early_exits=list(exits), start=1, end=20, name="u")


def test_negative_rules_accept_structural_protection():
    nested = _unit([_call("abspath", 1, "q = os.path.abspath(p)", text="q = os.path.abspath(p)"),
                    _call("startswith", 2, "if q.startswith(base):"), _call("open", 3, "q", conditions=[(2, "q.startswith(base)")])])
    assert negatives.qualifies(nested, "path", negatives.STRONG["path"])["relation"] == "nested"
    unnormalized = _unit([_call("startswith", 2, "if p.startswith(base):"), _call("open", 3, "p", conditions=[(2, "p.startswith(base)")])])
    assert negatives.qualifies(unnormalized, "path", negatives.STRONG["path"]) is None  # bypassable with ".."
    inline = _unit([_call("Base", 2, "(p)"), _call("Open", 2, "filepath.Base(p)")])
    assert negatives.qualifies(inline, "path", {"Base"})["relation"] == "inline"
    assigned = _unit([_call("escape", 2, "p", text="safe = escape(p)"), _call("write", 3, "safe, p")])
    assert negatives.qualifies(assigned, "markup", negatives.STRONG["markup"])["relation"] == "assigned"
    exit_ = _unit([_call("is_safe_url", 2, "url=p"), _call("redirect", 5, "p")], exits=[(2, "not is_safe_url(url=p)")])
    outer = _unit([_call("abspath", 1, "q = abspath(p)", text="q = abspath(p)"), _call("startswith", 5, "if q.startswith(base):"),
                   _call("open", 6, "other", conditions=[(2, 'if not url.startswith("http")')])])
    assert negatives.qualifies(outer, "path", negatives.STRONG["path"]) is None  # unrelated outer condition
    keyword = _unit([_call("basename", 2, "file_name=os.path.basename(p),", text="file_name=os.path.basename(p),"),
                     _call("open", 4, "file_name")])
    assert negatives.qualifies(keyword, "path", negatives.STRONG["path"]) is None  # keyword argument, not assignment
    assert not negatives.STRONG["deserialize"].match("hasOwnProperty")
    assert negatives.qualifies(exit_, "redirect", negatives.STRONG["redirect"])["relation"] == "exit"


def test_negative_rules_reject_unrelated_or_literal_checks():
    shared_name_only = _unit([_call("basename", 2, "p", text="name = basename(p)"), _call("open", 3, "p")])
    assert negatives.qualifies(shared_name_only, "path", negatives.STRONG["path"]) is None
    literal = _unit([_call("startswith", 2, '"http"'), _call("open", 3, "p", conditions=[(2, 'p.startswith("http")')])])
    assert negatives.qualifies(literal, "path", negatives.STRONG["path"]) is None
    after = _unit([_call("open", 2, "p"), _call("safe_join", 3, "p")])
    assert negatives.qualifies(after, "path", negatives.STRONG["path"]) is None
    not_param = _unit([_call("Base", 2, "x"), _call("Open", 2, "Base(x)")], params=("other",))
    assert negatives.qualifies(not_param, "path", {"Base"}) is None
    normalization_only = _unit([_call("abspath", 2, "p", text="q = abspath(p)"), _call("open", 3, "q")])
    assert negatives.qualifies(normalization_only, "path", negatives.STRONG["path"]) is None
    assert not negatives.STRONG["redirect"].match("validate_on_submit")


def test_strong_safeguards_use_only_class_appropriate_fix_safeguards():
    family = {"mechanism": {"new_safeguards": ["test", "Clean", "safe_join", "escape"], "sink_classes": ["path"]}}
    assert negatives.strong_safeguards(family) == {"path": {"safe_join"}}


def test_literal_prefix_checks_are_not_safeguards_in_python_and_javascript_call_sites():
    assert not negatives.meaningful_guard(_call("startswith", 2, 'if file_path.startswith("http"):'))
    assert not negatives.meaningful_guard(_call("startsWith", 2, '("{")'))
    assert negatives.meaningful_guard(_call("startswith", 2, "if p.startswith(base + os.sep):"))
    assert negatives.meaningful_guard(_call("HasPrefix", 2, "(path, root)")) is True
    assert not negatives.meaningful_guard(_call("HasPrefix", 2, '(path, "/dev/")'))


# --------------------------------------------------------------------------------------------
# B5 CWE refinement
# --------------------------------------------------------------------------------------------
def test_cwe_refinement_needs_mechanism_evidence_and_a_mitre_descendant():
    h = build.hierarchy()
    fam = {"primary_cwe": "CWE-77", "tier": "B", "language": "python",
           "mechanism": {"consistent_sinks": ["Popen"], "sink_classes": ["exec"]}}
    assert build.refine_cwe(fam, h)["cwe"] == "CWE-78"
    assert build.refine_cwe({**fam, "tier": "C"}, h) is None                          # no deterministic evidence
    assert build.refine_cwe({**fam, "mechanism": {"consistent_sinks": ["eval", "Popen"], "sink_classes": ["exec"]}}, h) is None
    assert build.refine_cwe({**fam, "primary_cwe": "CWE-20", "mechanism": {"consistent_sinks": ["innerHTML"],
                                                                            "sink_classes": ["markup"]}}, h) is None  # 79 is not under 20
    assert build.refine_cwe({**fam, "primary_cwe": "CWE-78"}, h) is None              # already Base


def test_apply_refinement_rewrites_targets_only():
    record = {"record_id": "r", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": json.dumps(
        {"decision": "finding", "cwe": "CWE-77", "start_line": 1, "end_line": 1, "evidence": "lacks a safeguard against Command"})}],
        "control_target": json.dumps({"decision": "finding", "cwe": "CWE-77", "start_line": 1, "end_line": 1, "evidence": "x"})}
    out = build.apply_refinement(record, {"cwe": "CWE-78", "from": "CWE-77"}, {"CWE-77": "Command", "CWE-78": "OS Command"})
    target = json.loads(out["messages"][-1]["content"])
    assert target["cwe"] == "CWE-78" and "OS Command" in target["evidence"] and out["messages"][0] == record["messages"][0]
    assert json.loads(out["control_target"])["cwe"] == "CWE-78" and json.loads(record["control_target"])["cwe"] == "CWE-77"


def test_security_comments_are_blanked_with_line_numbers_kept():
    code, n = build.blank_security_comments("a = 1\n# verify against path traversal\nb = 2\n# plain note")
    assert n == 1 and code.split("\n") == ["a = 1", "", "b = 2", "# plain note"]


# --------------------------------------------------------------------------------------------
# C cohorts: sizing and sealing
# --------------------------------------------------------------------------------------------
def test_sizing_formulas():
    assert cohorts.families_needed(0.0274, 67, 0.03) == 439
    assert cohorts.negatives_for_fpr(0.10, 0.03, design_effect=1.0) == 385
    assert json.loads(cohorts.POWER.read_text()) == cohorts.power()


def test_partition_is_deterministic_and_close_to_its_shares():
    keys = [f"npm:GHSA-{i:05d}" for i in range(4000)]
    roles = [cohorts.role_of(k) for k in keys]
    assert roles == [cohorts.role_of(k) for k in keys]
    assert abs(roles.count("confirmation") / len(keys) - cohorts.PARTITION["confirmation"]) < 0.03


def test_committed_seal_lists_no_confirmation_member():
    doc = json.loads(cohorts.SEAL.read_text())
    assert doc["confirmation_commitments"] and all(len(c) == 64 for c in doc["confirmation_commitments"])
    listed = {k for c in doc["cohorts"].values() for k in c["calibration"]}
    assert all(cohorts.role_of(k) == "calibration" for k in listed)


# --------------------------------------------------------------------------------------------
# A5 ESS C/D diagnostic
# --------------------------------------------------------------------------------------------
def _wrapper(tmp_path: Path, *argv: str):
    record = tmp_path / "argv.json"
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\n{sys.executable} -c 'import json,sys; json.dump(sys.argv[1:], open(\"{record}\", \"w\"))' \"$@\"\n")
    fake.chmod(0o755)
    done = subprocess.run(["bash", str(SCRIPT), *argv], capture_output=True, text=True,
                          env={**os.environ, "GARDEN_V8_PYTHON": str(fake)}, timeout=60)
    return done.returncode, json.loads(record.read_text()) if record.is_file() else []


def test_wrapper_forwards_the_cd_case_set_and_new_cpu_stages(tmp_path):
    code, argv = _wrapper(tmp_path, "eval-cases", "--arm", "qwen_v8_primary", "--cases", "ess_cd")
    assert code == 0 and argv == ["-B", "-m", "sentinel.eval.garden_v8_eval", "run", "--arm", "qwen_v8_primary", "--cases", "ess_cd"]
    code, argv = _wrapper(tmp_path, "v81-report-cd")
    assert code == 0 and argv == ["-B", "-m", "sentinel.eval.garden_v8_eval", "report", "--cases", "ess_cd"]


def test_cd_run_needs_both_approvals(monkeypatch):
    monkeypatch.delenv(gv8.APPROVAL, raising=False)
    with pytest.raises(SystemExit):
        gv8.run("qwen_v8_primary", "ess_cd")
    monkeypatch.setenv(gv8.APPROVAL, "1")
    monkeypatch.delenv("ESS1_GPU_APPROVED", raising=False)
    with pytest.raises(SystemExit, match="ESS1_GPU_APPROVED"):
        gv8.run("qwen_v8_primary", "ess_cd")


def test_cd_run_appends_only_c_and_d_into_the_ab_artifact(tmp_path, monkeypatch):
    from sentinel.ess import ess1

    monkeypatch.setenv(gv8.APPROVAL, "1")
    monkeypatch.setenv("ESS1_GPU_APPROVED", "1")
    monkeypatch.setattr(gv8, "ROOT", tmp_path)
    monkeypatch.setattr(ess1, "OUT", tmp_path / "ess1")
    seen = {}
    monkeypatch.setattr(ess1, "run_arm", lambda arm, conditions, **kw: seen.update(arm=arm, conditions=conditions, **kw) or tmp_path)
    gv8.run("qwen_v8_primary", "ess_cd")
    assert seen["conditions"] == gv8.CD_CONDITIONS and seen["out_root"] == tmp_path / "ess"


def test_reuse_of_identical_ess1_cd_artifacts(tmp_path, monkeypatch):
    from sentinel.ess import ess1

    monkeypatch.setattr(gv8, "ROOT", tmp_path / "v8")
    monkeypatch.setattr(ess1, "OUT", tmp_path / "ess1")
    expected = {"C_context_facts": ["i1", "i2"], "D_oracle_context": ["i1", "i2"]}
    monkeypatch.setattr(ess1, "load_inputs", lambda c, *a, **k: [{"item_id": i} for i in expected[c]])
    src, dst = tmp_path / "ess1" / "ornith_e2_step200", tmp_path / "v8" / "ess" / "ornith_e2_step200"
    src.mkdir(parents=True), dst.mkdir(parents=True)
    (src / "run.json").write_text(json.dumps({"adapter_weights_sha256": "a"}))
    (dst / "run.json").write_text(json.dumps({"adapter_weights_sha256": "a"}))
    (src / "C_context_facts.jsonl").write_text('{"item_id": "i1"}\n{"item_id": "i2"}\n')
    (src / "D_oracle_context.jsonl").write_text('{"item_id": "i1"}\n')  # incomplete: never copied
    assert gv8.reuse_ess1_cd("ornith_e2_step200", log=lambda *_: None) == ["C_context_facts"]
    assert not (dst / "D_oracle_context.jsonl").exists()
    (dst / "run.json").write_text(json.dumps({"adapter_weights_sha256": "b"}))
    (dst / "C_context_facts.jsonl").unlink()
    assert gv8.reuse_ess1_cd("ornith_e2_step200", log=lambda *_: None) == []


def test_context_utility_contrasts_conditions_of_one_arm():
    rng = random.Random(1)
    def rows(shift):
        out = []
        for f in range(20):
            for e in ("finding", "no_finding"):
                out.append({"family": f"f{f}", "expected": e, "language": "go",
                            "logprob": {"finding": rng.gauss(shift if e == "finding" else 0, 1), "no_finding": 0.0, "abstain": -3.0}})
        return out
    result = gv8.context_utility({"A_isolated": rows(0.5), "B_context": rows(1.0), "D_oracle_context": rows(3.0)})
    assert set(result) == {"B_context - A_isolated", "D_oracle_context - B_context"}
    d = {e["metric"]: e for e in result["D_oracle_context - B_context"]}
    assert d["cross_pair_auc"]["estimate"] > 0


# --------------------------------------------------------------------------------------------
# B/C: the committed v8.1 manifests are consistent and disjoint from every evaluation cohort
# --------------------------------------------------------------------------------------------
def test_committed_v81_manifest_and_family_register_are_consistent_and_leak_free():
    manifest = json.loads(build.MANIFEST.read_text())
    assert manifest["version"] == build.EXPORT_VERSION
    assert sum(f["records"] for f in manifest["files"].values()) == len(manifest["records"])
    v8 = json.loads((PROJECT_ROOT / "data/garden/v8/export_manifest.json").read_text())
    assert manifest["derived_from"] and set(v8["records"]) - set(manifest["records"]) == set()  # nothing of v8 dropped
    families = json.loads((build.DATA / "families.json").read_text())
    evaluation = build.evaluation_identifiers()
    assert not set(families["train"]) & evaluation["families"]
    assert not set(families["train"]) & set(families["validation"])
    negatives_doc = json.loads(negatives.SUMMARY.read_text())
    assert set(families["train_hard_negative_units"]) <= {i["negative_id"] for i in negatives_doc["items"]}
    assert all(i["split"] == "train" for i in negatives_doc["items"])
    stats = json.loads((build.DATA / "stats.json").read_text())
    assert stats["hard_negative_units"] == len(families["train_hard_negative_units"])


# --------------------------------------------------------------------------------------------
# Rights: the owner's decision is bound to real license files and never touches v8
# --------------------------------------------------------------------------------------------
def test_v81_approvals_are_schema_valid_bound_and_separate_from_v8():
    import yaml
    from jsonschema import Draft202012Validator
    from sentinel.garden.governance import APPROVALS_SCHEMA_PATH
    from sentinel.garden.v8 import factory
    from sentinel.garden.v81 import rights

    doc = yaml.safe_load(rights.APPROVALS.read_text())
    Draft202012Validator(json.loads(APPROVALS_SCHEMA_PATH.read_text())).validate(doc)
    decision = json.loads(rights.DECISION.read_text())
    keys = {e["repository_key"] for e in doc["repositories"]}
    assert len(keys) == len(doc["repositories"]) == decision["approved_entries"]
    assert keys.isdisjoint({u["repository_key"] for u in decision["unresolved_no_entry"]})
    assert decision["scope"]["repositories"] == decision["approved_entries"] + len(decision["unresolved_no_entry"])
    assert all(e["reviewed_at"] == rights.DECISION_DATE and len(e["license_file_sha256"]) == 64 for e in doc["repositories"])
    v8 = {e["repository_key"] for e in yaml.safe_load(factory.APPROVALS.read_text())["repositories"]}
    assert factory.APPROVALS.name == "approvals.yaml" and keys.isdisjoint(v8)


def test_rights_capture_and_decision_without_network(tmp_path, monkeypatch):
    from sentinel.garden.v81 import rights

    monkeypatch.setattr(rights, "CACHE", tmp_path)
    mit = b"Permission is hereby granted, free of charge, to any person obtaining a copy of this software"
    def fetch(url):
        if url.endswith("/c1/LICENSE"):
            return mit
        if url.endswith("/c2/LICENSE"):
            return mit + b" changed"
        return None
    files = rights.capture("o/r", ["c1", "c2"], fetch=fetch)
    entry, note = rights.decide("o/r", {"advisories": ["npm:A", "npm:B"], "commits": ["c1", "c2"]}, files, "Owner")
    assert entry["license_spdx"] == "MIT" and entry["license_file"] == "LICENSE"
    assert note["license_file_differs_at_commits"] == ["c2"]
    none, issue = rights.decide("o/x", {"advisories": ["npm:C"], "commits": ["c9"]}, {"c9": {}}, "Owner")
    assert none is None and issue["issue"] == "no_root_license_file_found_at_any_fix_commit"


def test_final_results_provenance_and_claims_are_checked_from_every_metric_source(tmp_path):
    result = {"stage": "v8", "status": "completed", "git": "4c7bc16", "arms": {
        "ornith_e2_step200": {"scores": {"development": {"accuracy": 0.6025, "precision": 0.7581, "recall": 0.4159,
                                                         "false_positive_rate": 0.1515, "cross_pair_auc": 0.728}},
                              "generated_development": {"strict_recall": 0.1416}, "patch": {"applies_rate": 0.587}}}}
    path = tmp_path / "final.json"
    path.write_text(json.dumps({"result": result, "result_sha256": v81_audit.canonical_sha256(result)}))
    out = v81_audit.verify_final_results(path)
    assert out["result_sha256_verified"] and out["stage"] == "v8"
    e2 = [c for c in out["claims"] if c["arm"] == "ornith_e2_step200"]
    assert all(c["verified"] for c in e2) and e2[0]["sources"] == ["scores.development (calibrated)"]
    assert not any(c["verified"] for c in out["claims"] if c["arm"] == "qwen_v8_primary")  # arm absent: unverified
    path.write_text(json.dumps({"result": result, "result_sha256": "0" * 64}))
    assert not v81_audit.verify_final_results(path)["result_sha256_verified"]


def test_q_stage_export_is_code_free_and_feeds_the_patch_taxonomy(tmp_path, monkeypatch):
    root = tmp_path / "v8"
    arm = root / "qwen_v8_primary"
    arm.mkdir(parents=True)
    (root / "shareable.json").write_text("{}")
    rows = [{"case_id": f"c{i}", "expected": e, "language": "Go", "pair_id": f"p{i // 2}", "cwe": "CWE-22" if e == "finding" else None,
             "logprob": {"finding": -0.1 if e == "finding" else -2.0, "no_finding": -1.0, "abstain": -3.0}, "decision": "finding"}
            for i, e in enumerate(["finding", "no_finding"] * 3)]
    (arm / "development-scores.json").write_text(json.dumps({"rows": rows}))
    (arm / "development-generated.json").write_text(json.dumps({"predictions": [
        {"case_id": "c0", "prediction": {"decision": "finding", "finding": {"cwe": "CWE-23", "start_line": 3, "end_line": 4}},
         "output": "SECRET CODE"}]}))
    (arm / "patch.checkpoint").write_text("\n".join(json.dumps(r) for r in [
        {"case_id": "p1", "output": "SECRET PATCH", "score": {"well_formed": True, "applies": False}},
        {"case_id": "p2", "output": "x", "score": {"well_formed": True, "applies": True, "syntax_ok": True, "touches_span": True,
                                                  "exact_match": True}}, "not json"]))
    monkeypatch.setattr(v81_cases, "Q_MATRIX", tmp_path / "q.jsonl")
    monkeypatch.setattr(v81_cases, "Q_MANIFEST", tmp_path / "q.json")
    meta = v81_cases.export_q({"v8": root})
    text = (tmp_path / "q.jsonl").read_text()
    assert "SECRET" not in text and meta["stages"] == {"v8": ["qwen_v8_primary"]}
    loaded = v81_cases.load_matrix(tmp_path / "q.jsonl", tmp_path / "q.json")
    c0 = next(r for r in loaded if r["item_id"] == "c0")
    assert c0["arms"]["v8:qwen_v8_primary"]["cwe"] == "CWE-23" and c0["family_id"] == "p0"
    assert v81_cases.patch_taxonomy(loaded) == {"v8:qwen_v8_primary": {"does_not_apply": 1, "exact_or_normalized_match": 1}}
    analysis = v81_cases.analyze([r for r in loaded if r["cases"] != "q:patch"])
    assert analysis["arms"]["v8:qwen_v8_primary"]["items"] == 6
