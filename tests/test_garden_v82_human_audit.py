"""The blind stratified Tier B audit on synthetic families: deterministic stratified sampling with inclusion
probabilities, training-only purity (fail closed on any evaluation or cohort match), strict blindness of the
packet, and exact scoring (Cohen's kappa, Wilson and Clopper-Pearson intervals, Horvitz-Thompson weighting)."""
import json
import math

import pytest

from sentinel.garden.v82 import human_audit as ha
from sentinel.garden.v82.detection_repair import prompt_user


def _rows(fid, language="Python", patch=True):
    def detection(variant, code, decision):
        user = prompt_user(language, "app/views.py", "// caller: run — app/main.py:1-2\n1 | run()", code)
        reply = json.dumps({"decision": decision, "cwe": "CWE-89", "start_line": 2, "end_line": 2, "evidence": "x"})
        return {"record_id": f"{fid}:{variant}:B_context", "task": "detection", "split": "train", "family_id": fid,
                "tier": "B", "decision": decision,
                "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": user},
                             {"role": "assistant", "content": reply}]}

    rows = [detection("vulnerable", "def q(x):\n    return db.raw(x)", "finding"),
            detection("corrected", "def q(x):\n    return db.raw(escape(x))", "no_finding")]
    if patch:
        rows.append({"record_id": f"{fid}:vulnerable:B_context:patch", "task": "patch", "split": "train",
                     "family_id": fid, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                                                    {"role": "assistant", "content": "--- a/app/views.py\n+++ b/app/views.py"}]})
    return rows


def _members(sizes):
    members = []
    for (origin, language), count in sizes.items():
        for i in range(count):
            fid = f"{origin}-{language}-{i:03d}"
            members.append({"family_id": fid, "origin": origin, "language": language,
                            "repository": f"org/repo-{len(members):03d}",
                            "advisories": [f"CVE-2020-{i:05d}"], "cwes": ["CWE-89"], "fix_commits": ["a" * 40],
                            "target": {"file": "app/views.py", "vulnerable_unit": {"name": "q"},
                                       "corrected_unit": {"name": "q"}},
                            "register_tier": "B", "run_status": "no_regression_test" if i % 2 else "incomplete",
                            "detection_rows": 2 + i % 3, "vulndb_class": None, "rows": _rows(fid)})
    return members


SIZES = {("v8_register", "python"): 30, ("v8_register", "go"): 12, ("v81_intake", "javascript"): 3,
         ("v81_intake", "typescript"): 1}


def test_allocation_is_proportional_with_one_per_stratum_and_exact_total():
    sizes = {("a", "x"): 100, ("b", "x"): 10, ("c", "x"): 1}
    alloc = ha.allocate(sizes, 20)
    assert sum(alloc.values()) == 20 and alloc[("c", "x")] == 1 and alloc[("a", "x")] >= 17
    assert all(alloc[h] <= sizes[h] for h in alloc)
    with pytest.raises(ha.AuditError):
        ha.allocate(sizes, 112)


def test_the_sample_is_deterministic_stratified_and_carries_inclusion_probabilities():
    members = _members(SIZES)
    a, b = ha.draw(members, 20, seed=5), ha.draw(members, 20, seed=5)
    assert [m["family_id"] for m in a] == [m["family_id"] for m in b]
    assert [m["audit_item_id"] for m in a] == [f"item-{i:03d}" for i in range(1, 21)]
    assert ha.draw(members, 20, seed=6) != a
    by = {}
    for m in a:
        by.setdefault(m["stratum"], []).append(m)
    for stratum, group in by.items():
        assert {m["inclusion_probability"] for m in group} == {round(group[0]["n_h"] / group[0]["N_h"], 6)}
        assert len(group) == group[0]["n_h"]
    assert by["v81_intake/typescript"][0]["inclusion_probability"] == 1.0  # a one-family stratum is always drawn
    # both run states are in the population and can be drawn (no_regression_test and incomplete included)
    assert {m["run_status"] for m in a} == {"no_regression_test", "incomplete"}


def test_population_members_are_training_families_without_any_evaluation_or_cohort_match():
    index = {"final_test": {"repositories": {"org/held"}, "advisories": set(), "commits": set(), "families": set(),
                            "repository_partitioned": True, "source": "t", "available": True},
             "temporal_quarantine": {"repositories": {"org/ok"}, "advisories": {"CVE-2099-0001"}, "commits": set(),
                                     "families": set(), "repository_partitioned": False, "source": "t",
                                     "available": True}}
    meta = {"split": "train", "language": "python", "repository_key": "org/ok", "advisories": ["GHSA-x"],
            "fix_commits": ["b" * 40], "tier": "B", "target": {}}
    entry = ha.family_entry("f1", meta, _rows("f1"), {"tier": "B", "status": "incomplete"}, None, True, index)
    assert entry["origin"] == "v8_register"  # a repository shared with the temporal quarantine alone is no match
    with pytest.raises(ha.AuditError, match="final_test"):
        ha.family_entry("f2", {**meta, "repository_key": "org/held"}, _rows("f2"), {}, None, True, index)
    with pytest.raises(ha.AuditError, match="temporal_quarantine"):
        ha.family_entry("f3", {**meta, "cves": ["CVE-2099-0001"]}, _rows("f3"), {}, None, True, index)
    with pytest.raises(ha.AuditError, match="not a training family"):
        ha.family_entry("f4", {**meta, "split": "validation"}, _rows("f4"), {}, None, True, index)
    assert ha.static_only({"tier": "B", "status": "incomplete"})
    for evidence in ({"tier": "A"}, {"tier": "B", "status": "verified_property_difference"},
                     {"tier": "B", "promotion": "pending"}, {"tier": "C", "symbol_review": "x"}):
        assert not ha.static_only(evidence)


def test_the_blind_packet_never_shows_a_label_tier_or_mechanism():
    members = _members(SIZES)
    blobs = ha.render_sample(members, 20, 5, {"x": "y"}, {"matches": 0})
    items = [json.loads(line) for line in blobs[ha.PACKET_FILE].decode().splitlines()]
    assert len(items) == 20 and all(ha.leaks(item) == [] for item in items)
    text = blobs[ha.PACKET_FILE].decode()
    for word in ('"tier"', "no_finding", '"decision"', "static_mechanism", "new_guards", "v8_register", "family_id"):
        assert word not in text, word
    item = items[0]
    assert item["before_fix"]["code"].startswith("def q") and "escape" in item["after_fix"]["code"]
    assert item["fix_commits"][0]["url"].startswith("https://github.com/org/")
    assert ha.leaks({"target": {"file": "f", "tier": "B"}}) == ["target.tier"]  # any forbidden key, at any depth
    assert ha.blind_item({**ha.draw(members, 20, 5)[0], "target": {"file": "f", "tier": "B"}})["target"] == {
        "file": "f", "function_before_fix": None, "function_after_fix": None}  # only named fields are copied
    member = ha.draw(members, 20, 5)[0]
    reply = [dict(r) for r in member["rows"]]
    reply[-1] = {**reply[-1], "messages": reply[-1]["messages"][:2] + [{"role": "assistant",
                                                                         "content": '{"decision": "finding"}'}]}
    with pytest.raises(ha.AuditError, match="leaks"):
        ha.blind_item({**member, "rows": reply})  # a Garden reply in a field fails closed
    key = json.loads(blobs[ha.KEY_FILE])
    assert {e["audit_item_id"] for e in key["items"]} == {i["audit_item_id"] for i in items}
    manifest = json.loads(blobs["manifest"])
    assert manifest["files_sha256"][ha.PACKET_FILE] and "family" not in json.dumps(manifest["strata"])
    assert ha.render_sample(members, 20, 5, {"x": "y"}, {"matches": 0}) == blobs  # byte for byte


def test_kappa_wilson_clopper_pearson_and_horvitz_thompson_are_exact():
    # 50 items: 20 both yes, 5 yes/no, 10 no/yes, 15 both no -> po .7, pe .5, kappa .4
    a = ["y"] * 20 + ["y"] * 5 + ["n"] * 10 + ["n"] * 15
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert ha.cohen_kappa(a, b) == 0.4 and ha.cohen_kappa(a, a) == 1.0
    k, n, z = 12, 20, ha.Z95
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert ha.wilson(k, n) == [round(centre - half, 4), round(centre + half, 4)]
    low, high = ha.clopper_pearson(12, 20)
    tail_low = sum(math.comb(20, i) * low ** i * (1 - low) ** (20 - i) for i in range(12, 21))
    tail_high = sum(math.comb(20, i) * high ** i * (1 - high) ** (20 - i) for i in range(13))
    assert tail_low == pytest.approx(0.025, abs=2e-4) and tail_high == pytest.approx(0.025, abs=2e-4)
    assert ha.clopper_pearson(0, 10)[0] == 0.0 and ha.clopper_pearson(10, 10)[1] == 1.0
    # Horvitz-Thompson: stratum A (N 10, n 2: one correct), stratum B (N 2, n 2: both correct)
    entries = [{"audit_item_id": "1", "inclusion_probability": 0.2, "detection_rows": 4, "stratum": "A", "N_h": 10},
               {"audit_item_id": "2", "inclusion_probability": 0.2, "detection_rows": 2, "stratum": "A", "N_h": 10},
               {"audit_item_id": "3", "inclusion_probability": 1.0, "detection_rows": 1, "stratum": "B", "N_h": 2},
               {"audit_item_id": "4", "inclusion_probability": 1.0, "detection_rows": 1, "stratum": "B", "N_h": 2}]
    correct = {"1", "3", "4"}
    assert ha._ht(entries, correct, False) == round((5 + 1 + 1) / (5 + 5 + 1 + 1), 4)  # 7 / 12
    assert ha._ht(entries, correct, True) == round((20 + 1 + 1) / (20 + 10 + 1 + 1), 4)  # 22 / 32
    assert ha._stratified_ci(entries, correct)["estimate"] == round(10 / 12 * 0.5 + 2 / 12 * 1.0, 4)


def test_two_synthetic_reviews_and_an_adjudication_score_end_to_end(tmp_path):
    members = _members(SIZES)
    blobs = ha.render_sample(members, 20, 5, {}, {"matches": 0})
    key = json.loads(blobs[ha.KEY_FILE])
    ids = [e["audit_item_id"] for e in key["items"]]

    def write(name, reviewer, verdicts):
        path = tmp_path / name
        path.write_text("".join(json.dumps({"audit_item_id": i, "reviewer_id": reviewer, "verdict": v}) + "\n"
                                for i, v in zip(ids, verdicts)))
        return path

    a = write("a.jsonl", "rev-a", ["correct"] * 16 + ["wrong_commit"] * 2 + ["insufficient_context"] * 2)
    b = write("b.jsonl", "rev-b", ["correct"] * 15 + ["partial_repair_patch"] + ["wrong_commit"] * 2 + ["correct"] * 2)
    adjudication = tmp_path / "adj.jsonl"
    adjudication.write_text("".join(json.dumps({"audit_item_id": i, "adjudicator_id": "adj", "verdict": "correct"}) + "\n"
                                    for i in ids[15:16] + ids[18:20]))
    result = ha.score(key, a, b, adjudication)
    assert result["items"] == 20 and result["unresolved"] == 0 and result["adjudicated"] == 3
    assert result["raw_agreement"] == 0.85 and result["final_categories"] == {"correct": 18, "wrong_commit": 2}
    assert result["weighted_correctness"]["unweighted"]["label_correct"] == 18
    assert set(result["by_stratum"]) == {m for m in {e["stratum"] for e in key["items"]}}
    without = ha.score(key, a, b)
    assert without["unresolved"] == 3 and without["weighted_correctness"]["unweighted"]["resolved"] == 17
    # schema and independence are enforced
    with pytest.raises(ha.AuditError, match="different reviewers"):
        ha.score(key, a, write("c.jsonl", "rev-a", ["correct"] * 20))
    with pytest.raises(ha.AuditError, match="unknown verdict"):
        ha.score(key, a, write("d.jsonl", "rev-b", ["looks fine"] * 20))
    with pytest.raises(ha.AuditError, match="not reviewed"):
        ha.score(key, a, write("e.jsonl", "rev-b", ["correct"] * 19))
    adjudication.write_text(json.dumps({"audit_item_id": ids[18], "adjudicator_id": "rev-a", "verdict": "correct"}))
    with pytest.raises(ha.AuditError, match="third person"):
        ha.score(key, a, b, adjudication)


def test_the_committed_sample_manifest_reproduces():
    from sentinel.train.config import PROJECT_ROOT

    manifest = json.loads((PROJECT_ROOT / ha.MANIFEST).read_text())
    assert manifest["n"] == 120 and manifest["population_size"] == 280 and manifest["purity"]["matches"] == 0
    assert sum(s["n_h"] for s in manifest["strata"].values()) == 120
    assert "family" not in json.dumps(manifest).replace("family_level", "")
    if not (PROJECT_ROOT / ha.EXPORT / "train.jsonl").is_file():
        pytest.skip("the private export is materialized on the build host only")
    assert ha.sample(PROJECT_ROOT, 120, verify=True) == {"reproduced": True}
