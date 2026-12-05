"""Public-safe historical writer fixtures for the read-only v7 quality audit."""
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from sentinel.garden import v7_quality as quality
from sentinel.garden.supervision import canonical_sha256
from sentinel.garden.v7_semantics import build_sidecar
from sentinel.train.data import VerifiedRecords
from tests.train_fixtures import _records


def bundle_with(train_groups=3, validation_groups=1):
    train, validation = [], []
    for split, count, dest in (("train", train_groups, train), ("validation", validation_groups, validation)):
        for i in range(count):
            records = _records(f"private-{split}/fixture-{i}", f"GHSA-{split}-private-{i}", split)
            for record in records:
                record["provenance"]["aliases"] = [f"CVE-2099-{1000 + i + (100 if split == 'validation' else 0)}"]
            dest.extend(records)
    return rebind(train, validation)


def rebind(train, validation):
    manifest = {r["record_id"]: {"supervision": {"input_sha256": canonical_sha256(r["input"])}} for r in train + validation}
    bundle = VerifiedRecords(train, validation, manifest, "a" * 64, "b" * 64)
    return bundle, build_sidecar(bundle, "c" * 64)


def test_aggregates_are_private_safe_and_originals_unchanged():
    bundle, sidecar = bundle_with()
    before = deepcopy((bundle, sidecar))
    public, private = quality.audit_quality(bundle, sidecar)
    assert (bundle, sidecar) == before
    exported = json.dumps(public, sort_keys=True)
    for record in bundle.train + bundle.validation:
        for value in (record["record_id"], record["pair_id"], record["provenance"]["repository_key"],
                      record["provenance"]["advisory_id"], record["input"]["code"], record["target"]["evidence"]):
            if value:
                assert value not in exported
    assert public["semantic_evidence"]["context_sufficiency"]["unknown"] == len(bundle.train + bundle.validation)
    assert public["semantic_evidence"]["independently_adjudicated_semantic_records"] == 0
    assert public["duplicates"]["exact_code"]["groups"] > 0
    assert private["duplicates"]["exact_groups"]
    assert public["exclusions"]["records_removed"] == 0
    assert public["pairs"]["complete_same_split_pairs"] == 4
    assert public["shortcut_diagnostics"]["probes"]["metadata"]["fit_groups"] == 3
    assert public["shortcut_diagnostics"]["probes"]["metadata"]["train_grouped_oof"]["n"] == len(bundle.train)
    assert public["composition"]["train"]["concentration"]["cwe"]["groups"] >= 1
    assert quality.audit_quality(bundle, sidecar) == (public, private)


def test_train_fit_only_and_advisory_connected_components(monkeypatch):
    bundle, _ = bundle_with()
    # A validation repository links two otherwise distinct training repositories.
    a, b = bundle.train[0]["provenance"]["advisory_id"], bundle.train[3]["provenance"]["advisory_id"]
    bundle.validation[0]["provenance"]["advisory_id"] = a
    bundle.validation[1]["provenance"]["advisory_id"] = b
    bundle, sidecar = rebind(bundle.train, bundle.validation)
    real_predict = quality.probes.predict
    calls = []

    def spy(fit, test):
        calls.append((fit, test))
        assert all(r["split"] == "train" for r in fit)
        return real_predict(fit, test)

    monkeypatch.setattr(quality.probes, "predict", spy)
    public, private = quality.audit_quality(bundle, sidecar)
    assert calls
    groups = private["shortcut_diagnostics"]["components"]
    assert groups[bundle.train[0]["record_id"]] == groups[bundle.train[3]["record_id"]]
    for fit, test in calls:
        assert {groups[r["case_id"]] for r in fit}.isdisjoint(groups[r["case_id"]] for r in test)
    for result in public["shortcut_diagnostics"]["probes"].values():
        assert result["validation"]["status"] == "not_estimable"
        assert result["validation"]["overlapping_component_records_unscored"] == len(bundle.validation)


def test_shared_advisory_alias_joins_repository_components():
    bundle, _ = bundle_with(2, 1)
    bundle.train[0]["provenance"]["aliases"] = ["CVE-2099-12345"]
    bundle.validation[0]["provenance"]["aliases"] = ["CVE-2099-12345"]
    bundle, sidecar = rebind(bundle.train, bundle.validation)
    public, private = quality.audit_quality(bundle, sidecar)
    components = private["shortcut_diagnostics"]["components"]
    assert components[bundle.train[0]["record_id"]] == components[bundle.validation[0]["record_id"]]
    assert "CVE-2099-12345" not in json.dumps(public)
    assert public["train_validation_overlap"]["advisory"] > 0
    assert public["shortcut_diagnostics"]["probes"]["target_structure"]["validation"]["n"] == 0


def test_tiny_and_empty_groups_explicitly_not_estimable():
    bundle, sidecar = bundle_with(1, 0)
    public, _ = quality.audit_quality(bundle, sidecar)
    for result in public["shortcut_diagnostics"]["probes"].values():
        assert result["train_grouped_oof"]["status"] == "not_estimable"
        assert result["train_grouped_oof"]["accuracy"] is None
        assert result["validation"]["accuracy"] is None
    empty_bundle, empty_sidecar = bundle_with(0, 0)
    empty, _ = quality.audit_quality(empty_bundle, empty_sidecar)
    assert empty["composition"]["train"]["records"] == 0


def test_protected_splits_and_duplicate_sidecars_fail_closed():
    bundle, sidecar = bundle_with(1, 0)
    bundle.train[0]["split"] = "holdout_reserved"
    with pytest.raises(ValueError, match="quality_requires_train_validation_only"):
        quality.audit_quality(bundle, sidecar)
    bundle, sidecar = bundle_with(1, 0)
    sidecar["records"].append(deepcopy(sidecar["records"][0]))
    with pytest.raises(ValueError, match="quality_invalid_semantic_sidecar"):
        quality.audit_quality(bundle, sidecar)


def test_invalid_annotation_errors_do_not_echo_private_text():
    bundle, sidecar = bundle_with(1, 0)
    sidecar["records"][0]["candidate"]["status"] = "private-source-payload"
    with pytest.raises(ValueError) as error:
        quality.audit_quality(bundle, sidecar)
    assert str(error.value) == "quality_invalid_semantic_sidecar"


def test_manifest_extras_never_inspected_and_no_host_parser(monkeypatch):
    bundle, sidecar = bundle_with(1, 0)

    class Protected(dict):
        def __getitem__(self, _):
            raise AssertionError("protected record accessed")

    bundle.manifest["protected-id"] = Protected()
    def parser_forbidden(*args, **kwargs):
        raise AssertionError("host parser invoked")
    monkeypatch.setattr(quality.code, "normalized_sha256", parser_forbidden)
    monkeypatch.setattr(quality.code, "normalized_tokens", parser_forbidden)
    public, _ = quality.audit_quality(bundle, sidecar)
    assert public["composition"]["train"]["records"] == len(bundle.train)


def test_duplicates_conflicts_missing_normalization_and_bounded_near_search(monkeypatch):
    bundle, _ = bundle_with(2, 1)
    # A same-code contradiction requires review; never automatically remove it.
    bundle.train[3]["input"]["code"] = bundle.train[0]["input"]["code"]
    bundle.train[3]["target"]["decision"] = "no_finding"
    bundle.train[3]["provenance"]["normalized_sha256"] = bundle.train[0]["provenance"]["normalized_sha256"]
    del bundle.train[4]["provenance"]["normalized_sha256"]
    bundle, sidecar = rebind(bundle.train, bundle.validation)
    monkeypatch.setattr(quality, "NEAR_COMPARISON_LIMIT", 1)
    public, private = quality.audit_quality(bundle, sidecar)
    assert public["duplicates"]["exact_code"]["different_labels"] > 0
    assert public["duplicates"]["normalized_code"]["different_labels"] > 0
    assert public["duplicates"]["normalized_hashes_missing"] == 1
    assert public["duplicates"]["near"]["comparisons"] == 1
    assert public["duplicates"]["near"]["comparison_limit_reached"]
    assert not public["duplicates"]["near"]["complete_search"]
    assert any(g["different_labels"] for g in private["duplicates"]["exact_groups"])
    assert public["exclusions"]["labels_changed"] == 0


def test_target_shape_does_not_consume_label_words_or_identifiers():
    row = {"original": {"label": {"decision": "finding", "cwe": "CWE-89"}},
           "mechanical_facts": {"status": "available", "facts": [{"fact_id": "secret-id"}], "unknowns": []},
           "semantic_claims": [{"text": "vulnerable", "role": "security", "source_refs": [{"start_line": 2, "end_line": 3}]}],
           "candidate": {"text": "finding", "status": "pending"}, "review_status": "pending"}
    features = quality.target_structure_features(row, 10)
    changed = deepcopy(row)
    changed["original"]["label"] = {"decision": "abstain", "cwe": "CWE-999"}
    changed["semantic_claims"][0]["text"] = "fully safe and harmless"
    changed["mechanical_facts"]["facts"][0]["fact_id"] = "another-id"
    changed["candidate"]["text"] = "neutral"  # same structural shape
    assert features == quality.target_structure_features(changed, 10)
    assert not any(word in " ".join(features) for word in ("finding", "abstain", "CWE", "secret-id", "vulnerable"))
    changed["candidate"]["text"] = "- A:\n- B:\n" * 30
    assert features != quality.target_structure_features(changed, 10)


def test_shape_probe_detects_synthetic_group_generalizing_signal():
    # Hold out entire repositories; only annotation size predicts this artificial label.
    fit, test = [], []
    for i in range(12):
        label = "finding" if i % 2 else "no_finding"
        row = {"candidate": {"text": "X " * (100 if i % 2 else 1), "status": "pending"},
               "mechanical_facts": {"facts": []}, "semantic_claims": []}
        prepared = {"case_id": str(i), "expected": label, "features": quality.target_structure_features(row, 10)}
        (fit if i < 8 else test).append(prepared)
    predicted = quality.probes.predict(fit, test)
    assert all(r["decision"] == r["expected"] for r in predicted)


def test_bound_syntax_facts_and_disputed_claims_do_not_prove_security():
    from sentinel.garden._v7_fact_worker import analyze
    bundle, _ = bundle_with(2, 0)
    packets = {r["record_id"]: analyze({"code": r["input"]["code"], "language": r["input"]["language"], "start_line": 1})
               for r in bundle.train}
    sidecar = build_sidecar(bundle, "c" * 64, packets)
    claim = deepcopy(sidecar["records"][0]["semantic_claims"][0])
    claim.update(text="Unverified synthetic semantic hypothesis.", status="contradicted", evidence_domain="visible_semantics")
    rid = sidecar["records"][0]["original"]["record_id"]
    sidecar = build_sidecar(bundle, "c" * 64, packets, claims_by_record={rid: [claim]})
    public, private = quality.audit_quality(bundle, sidecar)
    semantic = public["semantic_evidence"]
    assert semantic["coordinate_bound_facts"] > 0
    assert semantic["claim_states"]["contradicted"] == 1
    assert semantic["disputed_records"] == 1
    assert semantic["independently_adjudicated_semantic_records"] == 0
    assert semantic["context_sufficiency"] == {"unknown": len(bundle.train)}
    assert semantic["same_code_annotation_variation_groups"] > 0
    assert private["same_code_annotation_variation_ids"]
    assert claim["text"] not in json.dumps(public)


def test_import_does_not_load_model_stack():
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run([sys.executable, "-c", "import sys; import sentinel.garden.v7_quality; "
                             "assert not any(k.startswith(('torch', 'transformers', 'sentinel.model')) for k in sys.modules)"],
                             cwd=root, text=True, capture_output=True)
    assert process.returncode == 0, process.stderr


def test_exact_paired_power_analytic_boundaries():
    # Six unanimous discordances are the first two-sided .05 rejection:
    # 2 / 2**6=.03125; five unanimous discordances still give .0625.
    assert quality.exact_paired_power(5, 1, 1) == 0
    assert quality.exact_paired_power(6, 1, 1) == 1
    assert quality.exact_paired_power(6, .5, .5) == pytest.approx(.5 ** 6)
    assert quality.exact_paired_power(6, 0, 1) == pytest.approx(1 / 64)
    assert quality.exact_paired_power(6, -1, 1) == 0
    assert quality.exact_paired_power(0, .1, .2) == 0
    assert quality.exact_paired_power(20, 0, 0) == 0
    # With nine discordances, eight or nine wins reject at two-sided .05.
    assert quality.exact_paired_power(9, .1, 1) == pytest.approx(9 * .55 ** 8 * .45 + .55 ** 9)
    assert quality.exact_paired_power(6, 1, 1, alpha=.03125) == 1
    assert quality.exact_paired_power(6, 1, 1, alpha=.03124) == 0


@pytest.mark.parametrize("n,delta,q,alpha", [(8, .2, .4, .2), (9, .1, .4, .05), (7, 0, .5, .1)])
def test_exact_paired_power_matches_independent_multinomial_enumeration(n, delta, q, alpha):
    # Independent reference enumerates improved/worsened/unchanged joint counts,
    # not the implementation's conditional-binomial factorization.
    total = 0.0
    for wins in range(n + 1):
        for losses in range(n - wins + 1):
            if wins <= losses:
                continue
            discordant = wins + losses
            pvalue = 2 * sum(math.comb(discordant, k) for k in range(losses + 1)) / 2 ** discordant
            if pvalue <= alpha:
                unchanged = n - discordant
                count = math.factorial(n) / math.factorial(wins) / math.factorial(losses) / math.factorial(unchanged)
                total += count * ((q + delta) / 2) ** wins * ((q - delta) / 2) ** losses * (1 - q) ** unchanged
    assert quality.exact_paired_power(n, delta, q, alpha) == pytest.approx(total, abs=1e-14)


def test_power_probabilities_stable_at_extremes_and_null_is_directional():
    for n, p in ((0, .5), (1000, .001), (1000, .999), (1000, .5), (20, 0), (20, 1)):
        values = quality._binomial_probabilities(n, p)
        assert len(values) == n + 1
        assert all(0 <= v <= 1 and math.isfinite(v) for v in values)
        assert math.fsum(values) == pytest.approx(1, abs=1e-14)
    assert 0 < quality.exact_paired_power(100, 0, 1) <= .025
    scenarios = [quality.exact_paired_power(70, delta, .2) for delta in (0, .05, .1, .2)]
    assert scenarios == sorted(scenarios)
    assert all(0 <= power <= 1 for power in scenarios)


@pytest.mark.parametrize("args", [(-1, .1, .2), (True, .1, .2), (1.5, .1, .2),
                                  (10, .3, .2), (10, -.3, .2), (10, 0, -1), (10, 0, 2),
                                  (10, float("nan"), .2), (10, .1, float("inf")),
                                  (10, .1, .2, 0), (10, .1, .2, 1)])
def test_power_rejects_invalid_hypothetical_probability_models(args):
    with pytest.raises(ValueError, match="paired_power"):
        quality.exact_paired_power(*args)


def test_prospective_lattice_and_explicit_hypothetical_scenarios():
    development = quality.prospective_feasibility(113, 99)
    validation = quality.prospective_feasibility(70, 58)
    for report, tp, strict, fp in ((development, 12, 6, 1), (validation, 7, 4, 1)):
        assert report["status"] == "planning_only"
        lattice = report["discrete_thresholds"]
        assert lattice["recall"]["minimum_net_additional_true_positives"] == tp
        assert lattice["strict_recall"]["minimum_net_additional_strict_hits"] == strict
        assert lattice["fpr"]["maximum_net_additional_false_positives"] == fp
        assert [x["hypothetical_discordance"] for x in report["paired_recall_scenarios"]] == [.1, .2, .4]
        assert all(x["hypothetical_true_improvement"] == .1 for x in report["paired_recall_scenarios"])
    empty = quality.prospective_feasibility(0, 0)
    assert empty["discrete_thresholds"]["recall"]["minimum_net_additional_true_positives"] is None
    assert empty["discrete_thresholds"]["fpr"]["maximum_net_additional_false_positives"] is None
    assert all(x["power"] is None for x in empty["paired_recall_scenarios"])
    with pytest.raises(ValueError, match="planning"):
        quality.prospective_feasibility(-1, 5)
    bundle, sidecar = bundle_with(2, 1)
    planning = quality.audit_quality(bundle, sidecar)[0]["prospective_planning"]
    assert planning["positive_cases"] == sum(r["target"]["decision"] == "finding" for r in bundle.validation)
    assert planning["negative_cases"] == sum(r["target"]["decision"] == "no_finding" for r in bundle.validation)
    assert "actual governed validation" in planning["denominator_source"]
