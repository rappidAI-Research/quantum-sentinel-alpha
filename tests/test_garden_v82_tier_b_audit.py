"""The Tier B reliability audit: agreement with definitive execution outcomes per tier, with Wilson intervals; a
measurement only (synthetic register)."""
from sentinel.garden.v82 import tier_b_audit as audit


def _family(tier, source="garden-approved-go", language="go", origin="v8", guards=1):
    return {"tier": tier, "source": source, "language": language, "origin": origin,
            "mechanism": {"new_guards": ["g"] * guards, "new_safeguards": [], "removed_sinks": [], "consistent_sinks": []}}


def test_only_definitive_outcomes_are_gold_and_rates_carry_wilson_intervals(tmp_path):
    families = {"b1": _family("B"), "b2": _family("B"), "b3": _family("B", language="python"),
                "c1": _family("C", guards=0), "b4": _family("B"), "b5": _family("B"), "b6": _family("B")}
    execution = {"b1": {"status": "verified_property_difference"}, "b2": {"status": "unsupported_or_disputed"},
                 "b3": {"status": "verified_property_difference"}, "c1": {"status": "unsupported_or_disputed"},
                 "b4": {"status": "no_regression_test"}, "b5": {"status": "incomplete"},
                 "b6": {"status": "verified_property_difference", "reason": "matched_vitest_assertion_difference"}}
    out = audit.audit(tmp_path, families, execution)
    b = out["by_register_tier"]["B"]
    # no_regression_test, incomplete and an outcome pending review against the property are not gold
    assert b["all"]["agree"] == 2 and b["all"]["gold"] == 3
    assert out["pending_review_not_gold_by_register_tier"] == {"B": 1}
    assert b["language:python"] == {"agree": 1, "gold": 1, "rate": 1.0, "wilson95": audit.wilson(1, 1)}
    assert b["kind:guard"]["gold"] == 3 and "kind:guard" not in out["by_register_tier"]["C"]
    assert out["by_register_tier"]["C"]["all"]["agree"] == 0
    # sensitivity: a disagreement whose test also fails on the fixed tree (the reason from the register) drops out
    families["b2"]["verification"] = {"reason": "reference_fix_fails_poc"}
    execution["b2"]["origin"] = "register"
    sens = audit.audit(tmp_path, families, execution)["sensitivity_without_reference_fix_failures"]["by_register_tier"]
    assert sens["B"]["all"]["agree"] == 2 and sens["B"]["all"]["gold"] == 2
    low, high = audit.wilson(2, 3)
    assert 0 < low < 2 / 3 < high < 1 and audit.wilson(0, 0) is None


def test_v1_is_unchanged_and_v2_keeps_gold_owner_accepted_and_pending_apart(tmp_path):
    families = {"b1": _family("B"), "b2": _family("B"), "c1": _family("C", guards=0), "c2": _family("C", guards=0),
                "c3": _family("C", guards=0), "c4": _family("C", guards=0)}
    vitest = {"status": "verified_property_difference", "reason": "matched_vitest_assertion_difference"}
    execution = {"b1": {"status": "verified_property_difference"}, "b2": {"status": "unsupported_or_disputed"},
                 "c1": {"status": "verified_property_difference"}, "c2": dict(vitest), "c3": dict(vitest),
                 "c4": {"status": "no_regression_test"}}
    v1 = audit.audit(tmp_path, families, execution)
    assert v1["version"] == audit.VERSION == "garden-v82-tier-b-audit-1"
    assert not {"sample_design", "owner_accepted_vitest_not_gold_by_register_tier"} & set(v1)
    assert v1["pending_review_not_gold_by_register_tier"] == {"C": 2}
    v2 = audit.audit(tmp_path, families, execution, v2=True, owner_accepted={"c2"}, inputs={"x": "y"})
    assert v2["version"] == "garden-v82-tier-b-audit-2" and v2["inputs_sha256"] == {"x": "y"}
    assert v2["by_register_tier"]["C"]["all"]["gold"] == 1  # owner-accepted Vitest is never main-table gold
    assert v2["owner_accepted_vitest_not_gold_by_register_tier"] == {"C": {"families": 1, "ids": ["c2"]}}
    assert v2["pending_review_not_gold_by_register_tier"] == {"C": 1}
    sens = v2["sensitivity_with_owner_accepted_vitest_as_agreement"]["by_register_tier"]["C"]["all"]
    assert (sens["agree"], sens["gold"]) == (2, 2)
    design = v2["sample_design"]
    assert design["random"] is False and "not a random draw" in design["statement"]
    assert design["eligible_families_by_register_tier"] == {"B": 2, "C": 4}
    assert design["gold_families_by_register_tier"] == {"B": 2, "C": 1}
    assert design["gold_fraction_by_register_tier"] == {"B": 1.0, "C": 0.25}
    # everything v1 reports is the same in v2 except the version and gold definition
    shared = set(v1) - {"version", "gold", "pending_review_not_gold_by_register_tier"}
    assert all(v1[k] == v2[k] for k in shared if k != "by_register_tier")


def test_both_committed_audits_reproduce_byte_for_byte():
    import pytest

    from sentinel.train.config import PROJECT_ROOT

    if not (PROJECT_ROOT / "runs/garden_v81/export/train.jsonl").is_file():
        pytest.skip("the private Beta-2 export is materialized on the build host only")
    assert audit.main(["verify"]) == 0 and audit.main(["verify", "--v2"]) == 0
