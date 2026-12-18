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
