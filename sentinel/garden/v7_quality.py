"""Read-only v7 quality diagnostics over an already governed train/validation bundle.

No acquisition, protected exports, parser invocation, label repair, or exclusions.
Public output contains bounded category/count/metric summaries only. The companion
private result contains identities for local investigation, never source excerpts.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from typing import TYPE_CHECKING, Any

from sentinel.eval import dso2_baselines as probes
from sentinel.eval.dso2_analysis import distribution, ratio
from sentinel.eval.dso1_audit import _identifiers, evidence_profile, pair_profile, withheld_names
from sentinel.garden import code
from sentinel.garden.analysis import source_of
from sentinel.garden.render import assistant_reply
from sentinel.garden.v7_semantics import SemanticError, validate_sidecar

if TYPE_CHECKING:
    from sentinel.train.data import VerifiedRecords

VERSION = "garden-v7-quality-v1"
SEED = 1234
NEAR_COMPARISON_LIMIT = 100_000
NEAR_DETAIL_LIMIT = 10_000
LABELS = ("finding", "no_finding", "abstain")
LANGUAGES = {"python", "javascript", "typescript", "go"}


def _binomial_probabilities(n: int, probability: float) -> list[float]:
    """Stable binomial probabilities centered on the mode, including endpoints."""
    values = [0.0] * (n + 1)
    if probability in (0.0, 1.0):
        values[n if probability == 1.0 else 0] = 1.0
        return values
    mode = min(n, int((n + 1) * probability))
    values[mode] = math.exp(math.lgamma(n + 1) - math.lgamma(mode + 1) - math.lgamma(n - mode + 1)
                            + mode * math.log(probability) + (n - mode) * math.log1p(-probability))
    for k in range(mode, 0, -1):
        values[k - 1] = values[k] * k / (n - k + 1) * (1 - probability) / probability
    for k in range(mode, n):
        values[k + 1] = values[k] * (n - k) / (k + 1) * probability / (1 - probability)
    total = math.fsum(values)
    return [value / total for value in values]


def exact_paired_power(n: int, improvement: float, discordance: float, alpha: float = .05) -> float:
    """Exact-binomial paired McNemar planning power for a positive conclusion.

    D ~ Binomial(n,q); conditional improved cases W ~ Binomial(D,(q+delta)/(2q)).
    Reject only W>D/2 and the ordinary two-sided exact McNemar p<=alpha. This
    integrates every possible D and W, with floating-point probability arithmetic
    and integer/rational exact rejection boundaries; no normal approximation,
    Monte Carlo, observed effect estimate, or continuity correction is used.
    Cases are assumed independent: repository correlation can reduce real power.
    """
    if type(n) is not int or n < 0:
        raise ValueError("paired_power_nonnegative_integer_denominator_required")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (improvement, discordance, alpha)):
        raise ValueError("paired_power_finite_probabilities_required")
    if not 0 <= discordance <= 1 or not -discordance <= improvement <= discordance or not 0 < alpha < 1:
        raise ValueError("paired_power_invalid_probability_relationship")
    if n == 0 or discordance == 0:
        return 0.0
    threshold = Fraction(str(alpha))
    win_probability = (discordance + improvement) / (2 * discordance)
    terms = []
    for d, probability in enumerate(_binomial_probabilities(n, discordance)):
        if not probability or d == 0:
            continue
        # Find the largest lower-tail count rejected by the two-sided exact test.
        # Symmetry gives the corresponding positive upper-tail cutoff.
        tail_count, combination, cutoff = 0, 1, None
        for losses in range((d - 1) // 2 + 1):
            tail_count += combination
            if 2 * tail_count * threshold.denominator > (1 << d) * threshold.numerator:
                break
            cutoff = d - losses
            combination = combination * (d - losses) // (losses + 1)
        if cutoff is not None:
            conditional = _binomial_probabilities(d, win_probability)
            terms.append(probability * math.fsum(conditional[cutoff:]))
    return min(1.0, max(0.0, math.fsum(terms)))


def prospective_feasibility(positives: int, negatives: int) -> dict[str, Any]:
    """Count lattice and hypothetical paired recall power, never adoption gates.

    Supply actual authorized validation denominators, or explicitly identify
    historical protocol denominators at the call site. Baseline correct counts
    and repository dependence are unknown here; sufficient room for net gains
    is not established by these arithmetic thresholds.
    """
    if any(type(n) is not int or n < 0 for n in (positives, negatives)):
        raise ValueError("planning_nonnegative_integer_denominators_required")
    recall_gain = (positives + 9) // 10 if positives else None
    strict_gain = (positives + 19) // 20 if positives else None
    fp_increase = negatives // 50 if negatives else None
    return {"status": "planning_only", "positive_cases": positives, "negative_cases": negatives,
            "discrete_thresholds": {
                "recall": {"proposed_gain_pp": 10, "minimum_net_additional_true_positives": recall_gain,
                           "attainable_gain_pp": 100 * recall_gain / positives if positives else None},
                "strict_recall": {"illustrative_gain_pp": 5, "minimum_net_additional_strict_hits": strict_gain,
                                  "attainable_gain_pp": 100 * strict_gain / positives if positives else None},
                "fpr": {"proposed_maximum_degradation_pp": 2, "maximum_net_additional_false_positives": fp_increase,
                        "attainable_degradation_pp": 100 * fp_increase / negatives if negatives else None}},
            "paired_recall_scenarios": [
                {"hypothetical_true_improvement": .10, "hypothetical_discordance": q,
                 "improved_case_probability": (q + .10) / 2,
                 "worsened_case_probability": (q - .10) / 2,
                 "power": exact_paired_power(positives, .10, q) if positives else None}
                for q in (.10, .20, .40)],
            "test": "two-sided exact McNemar alpha=.05, rejection in positive direction only; sum binomial discordant count and conditional wins",
            "limitations": ["hypothetical effects and discordance only; not observed model effects or probability of pilot success",
                            "independent paired cases assumed; repository clustering and multiplicity are not modeled",
                            "recall power is not joint power for recall, FPR, strict recall, or all advancement criteria",
                            "baseline headroom, semantic review reliability, and independent confirmation remain unknown",
                            "count thresholds are prospective planning examples, not frozen adoption criteria or a power guarantee"]}


def _bucket(n: int) -> int:
    return min(20, int(math.log2(max(1, n))))


def _count(values):
    return dict(sorted(Counter(values).items()))


def _concentration(values):
    counts = Counter(values)
    n = sum(counts.values())
    return {"groups": len(counts), "largest_share": ratio(max(counts.values(), default=0), n),
            "top5_share": ratio(sum(sorted(counts.values(), reverse=True)[:5]), n),
            "group_sizes": _count(counts.values())}


def target_structure_features(row: dict[str, Any], source_lines: int) -> set[str]:
    """Oracle-only shape, never target label, CWE, role, text tokens, or claim meaning.

    Annotation text contributes length and formatting only. Field presence is from
    a fixed allowlist; arbitrary key names, fact names and source identifiers never
    become features. The probe cannot establish faithful semantic reasoning.
    """
    mechanics = row.get("mechanical_facts", {})
    claims = row.get("semantic_claims", [])
    candidate = row.get("candidate", {})
    text = candidate.get("text", "")
    context = row.get("context_assessment", {})
    features = {f"facts={_bucket(len(mechanics.get('facts', [])) + 1)}",
                f"claims={_bucket(len(claims) + 1)}",
                f"chars={_bucket(len(text))}", f"words={_bucket(len(text.split()))}",
                f"lines={_bucket(len(text.splitlines()))}",
                f"sentences={min(8, len(re.findall(r'[.!?](?:\s|$)', text)))}",
                f"bullets={min(8, sum(bool(re.match(r'^\s*[-*]', line)) for line in text.splitlines()))}",
                f"colons={min(8, text.count(':'))}", f"quotes={min(8, text.count(chr(34)))}",
                f"unknowns={min(8, len(mechanics.get('unknowns', [])))}",
                f"unavailable={min(8, len(context.get('unavailable', [])))}"}
    for key in ("mechanical_facts", "semantic_claims", "candidate", "context_assessment"):
        features.add(f"present_{key}={int(bool(row.get(key)))}")
    features.add(f"text_empty={int(not text.strip())}")
    features.add(f"facts_empty={int(not mechanics.get('facts'))}")
    features.add(f"claims_empty={int(not claims)}")
    for key, value, allowed in (
        ("candidate_status", candidate.get("status"), {"pending", "approved", "rejected"}),
        ("mechanical_status", mechanics.get("status"), {"available", "unresolved"}),
        ("review_status", row.get("review_status"), {"pending", "approved", "rejected", "disputed"}),
    ):
        features.add(f"{key}={value if value in allowed else 'other'}")
    spans = [(ref["start_line"], ref["end_line"]) for claim in claims for ref in claim.get("source_refs", [])]
    # Union of source coordinates is a geometric property, not exploitability.
    covered = set()
    for first, last in spans:
        covered.update(range(max(1, first), min(source_lines, last) + 1))
    features.update({f"refs={min(16, len(spans))}",
                     f"coverage_decile={min(10, int(10 * len(covered) / max(1, source_lines)))}",
                     f"first_quartile={min(3, int(4 * (min(covered) - 1) / max(1, source_lines))) if covered else 'missing'}"})
    return features


def _duplicate_audit(records):
    exact, normalized, buckets = defaultdict(list), defaultdict(list), defaultdict(list)
    shingles, indexed = {}, {r["record_id"]: r for r in records}
    missing_normalized = 0
    for row in records:
        rid, text, language = row["record_id"], row["input"]["code"], row["input"]["language"]
        exact[(language, hashlib.sha256(text.encode()).hexdigest())].append(rid)
        # The governed loader already binds these original normalization hashes.
        # Re-parsing private code on the host would bypass parser isolation.
        digest = row["provenance"].get("normalized_sha256")
        if digest:
            normalized[(language, digest)].append(rid)
        else:
            missing_normalized += 1
        grams = code.shingles(re.findall(r"\w+|[^\s\w]", text), 5)
        shingles[rid] = grams
        for value in sorted(grams)[:4]:
            buckets[(language, value)].append(rid)

    def summarize(groups):
        counts, conflicts, private = Counter(), 0, []
        for members in groups.values():
            if len(members) < 2:
                continue
            split_counts = Counter(indexed[r]["split"] for r in members)
            for split, n in split_counts.items():
                counts[split + "/" + split] += n * (n - 1) // 2
            for a, b in combinations(sorted(split_counts), 2):
                counts[a + "/" + b] += split_counts[a] * split_counts[b]
            labels = Counter(indexed[r]["target"]["decision"] for r in members)
            conflicts += sum(a * b for a, b in combinations(labels.values(), 2))
            private.append({"record_ids": sorted(members), "different_labels": len(labels) > 1})
        return {"groups": len(private), "pair_counts": dict(sorted(counts.items())),
                "different_labels": conflicts}, private

    exact_summary, exact_private = summarize(exact)
    normalized_summary, normalized_private = summarize(normalized)
    seen, hits, counts, conflicts = set(), [], Counter(), 0
    capped = False
    for bucket in sorted(buckets):
        for a, b in combinations(sorted(buckets[bucket]), 2):
            if (a, b) in seen:
                continue
            if len(seen) >= NEAR_COMPARISON_LIMIT:
                capped = True
                break
            seen.add((a, b))
            score = code.jaccard(shingles[a], shingles[b])
            if score >= 0.85:
                counts["/".join(sorted((indexed[a]["split"], indexed[b]["split"])))] += 1
                conflict = indexed[a]["target"]["decision"] != indexed[b]["target"]["decision"]
                conflicts += conflict
                if len(hits) < NEAR_DETAIL_LIMIT:
                    hits.append({"record_ids": [a, b], "jaccard": score, "different_labels": conflict,
                                 "same_pair": bool(indexed[a].get("pair_id")) and indexed[a].get("pair_id") == indexed[b].get("pair_id")})
        if capped:
            break
    return ({"exact_code": exact_summary, "normalized_code": normalized_summary,
             "normalized_hashes_missing": missing_normalized,
             "normalization": "original governed provenance hashes; no host parser invocation",
             "near": {"comparisons": len(seen), "comparison_limit": NEAR_COMPARISON_LIMIT,
                      "comparison_limit_reached": capped, "pair_counts": dict(sorted(counts.items())),
                      "different_labels": conflicts,
                      "method": "same-language 5-token lexical shingles, 4 bottom-hash candidates, Jaccard >= .85; bounded approximate recall",
                      "complete_search": False},
             "interpretation": "same code or near-identical code with conflicting labels requires context/label review; pair halves are retained"},
            {"exact_groups": exact_private, "normalized_groups": normalized_private, "near_pairs": hits,
             "near_details_truncated": sum(counts.values()) > len(hits)})


def _metadata(record):
    prov, inp = record["provenance"], record["input"]
    rid = record["record_id"]
    lines = len(inp["code"].splitlines())
    context = inp.get("context", "")
    return {"repository": prov.get("repository_key") or prov.get("repository") or "missing:" + rid,
            "advisory": prov.get("advisory_id") or record.get("group_id") or "missing:" + rid,
            "language": inp["language"] if inp["language"] in LANGUAGES else "other",
            "source": source_of(record), "lines": lines,
            "length": "1-20" if lines <= 20 else "21-60" if lines <= 60 else "61-160" if lines <= 160 else "161+",
            "context": "withheld_definitions" if withheld_names(context) else "present" if context.strip() else "empty",
            "cwe": record["target"].get("cwe") if re.fullmatch(r"CWE-\d{1,5}", record["target"].get("cwe") or "") else "none_or_other"}


def _probe_audit(records, sidecars, metadata):
    # An advisory's aliases must join the same repository/advisory component too.
    # Reuse DSO2's union-find with synthetic internal edges, then retain real IDs.
    edges = dict(metadata)
    for row in records:
        rid = row["record_id"]
        for index, alias in enumerate(sorted(set(row["provenance"].get("aliases", [])))):
            edges[(rid, index)] = {**metadata[rid], "advisory": alias}
    components = probes.components(edges)
    groups = {rid: components[rid] for rid in metadata}
    train = [r for r in records if r["split"] == "train"]
    validation = [r for r in records if r["split"] == "validation"]
    train_groups = {groups[r["record_id"]] for r in train}
    # Seeded balanced assignment avoids accidentally empty hash folds on tiny sets.
    ordered = sorted(train_groups, key=lambda group: hashlib.sha256(f"{SEED}\0{group}".encode()).hexdigest())
    nfold = min(5, len(ordered))
    fold_by_group = {group: index % nfold for index, group in enumerate(ordered)}
    result, private = {}, {}
    for mode in ("metadata", "lexical", "structural", "target_structure"):
        prepared = []
        for row in records:
            rid = row["record_id"]
            features = (target_structure_features(sidecars[rid], metadata[rid]["lines"]) if mode == "target_structure"
                        else probes.case_features({"code": row["input"]["code"]}, metadata[rid], None, mode))
            prepared.append({"case_id": rid, "expected": row["target"]["decision"], "features": features,
                             "split": row["split"]})
        fit_rows = [r for r in prepared if r["split"] == "train"]
        oof, majority_oof, fold_counts = [], [], []
        for fold in range(nfold if nfold > 1 else 0):
            fit = [r for r in fit_rows if fold_by_group[groups[r["case_id"]]] != fold]
            held = [r for r in fit_rows if fold_by_group[groups[r["case_id"]]] == fold]
            oof.extend(probes.predict(fit, held))
            majority = max(LABELS, key=lambda label: sum(r["expected"] == label for r in fit))
            majority_oof.extend({"case_id": r["case_id"], "expected": r["expected"], "decision": majority} for r in held)
            fold_counts.append({"fit_records": len(fit), "held_records": len(held),
                                "fit_classes": _count(r["expected"] for r in fit),
                                "held_classes": _count(r["expected"] for r in held)})
        external = [r for r in prepared if r["split"] == "validation" and groups[r["case_id"]] not in train_groups]
        predictions = probes.predict(fit_rows, external) if fit_rows else []
        majority = max(LABELS, key=lambda label: sum(r["expected"] == label for r in fit_rows))
        majority_external = [{"case_id": r["case_id"], "expected": r["expected"], "decision": majority}
                             for r in external] if fit_rows else []
        result[mode] = {"privileged_target_features": mode == "target_structure", "fit_records": len(fit_rows),
                        "fit_groups": len(train_groups), "folds": fold_counts,
                        "support_status": "limited_groups" if len(train_groups) < 5 else "exploratory",
                        "train_grouped_oof": {**probes.baseline_summary(oof, len(fit_rows), len(train)),
                                               "train_majority_accuracy": probes.baseline_summary(majority_oof, len(fit_rows), len(train))["accuracy"],
                                               "status": "estimated" if oof else "not_estimable"},
                        "validation": {**probes.baseline_summary(predictions, len(external), len(validation)),
                                       "train_majority_accuracy": probes.baseline_summary(majority_external, len(external), len(validation))["accuracy"],
                                       "status": "estimated" if predictions else "not_estimable",
                                       "overlapping_component_records_unscored": len(validation) - len(external)}}
        private[mode] = {"train_oof": oof, "validation": predictions}
    return {"seed": SEED, "method": "DSO2 Laplace-smoothed presence Naive Bayes; up to 5 repository/advisory-component folds; no tuning",
            "fit_scope": "train only; validation never contributes learned vocabulary or parameters",
            "interpretation": "target structure is an oracle annotation diagnostic, not deployable inference evidence; weak probes do not establish absence of shortcuts",
            "probes": result}, {"predictions": private, "components": groups,
                                  "fold_by_record": {rid: fold_by_group.get(group) for rid, group in groups.items()}}


def _identities(row):
    p = row["provenance"]
    return {"repository": {p.get("repository_key") or p.get("repository")} - {None, ""},
            "advisory": {p.get("advisory_id"), *p.get("aliases", [])} - {None, ""},
            "commit": {p.get(k) for k in ("vulnerable_revision", "fixed_revision", "excerpt_revision")} - {None, ""},
            "pair": {row.get("pair_id")} - {None, ""}, "group": {row.get("group_id")} - {None, ""}}


def audit_quality(bundle: VerifiedRecords, sidecar: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit ONLY the caller's verified cohort; never scan bundle.manifest for extras.

    This is not a governance loader or semantic adjudicator. Sidecars must validate
    against the same immutable originals; diagnostic failures cannot repair them.
    """
    records = sorted([*bundle.train, *bundle.validation], key=lambda r: r["record_id"])
    if len({r["record_id"] for r in records}) != len(records):
        raise ValueError("quality_duplicate_record_identity")
    if any(r.get("split") != split for split in ("train", "validation") for r in getattr(bundle, split)):
        raise ValueError("quality_requires_train_validation_only")
    if any(r["target"]["decision"] not in LABELS for r in records):
        raise ValueError("quality_invalid_label")
    try:
        validate_sidecar(sidecar, bundle, sidecar["base_data_sha256"])
    except (SemanticError, KeyError, TypeError, ValueError):
        raise ValueError("quality_invalid_semantic_sidecar") from None
    sidecars = {r["original"]["record_id"]: r for r in sidecar["records"]}
    metadata = {r["record_id"]: _metadata(r) for r in records}
    duplicate_public, duplicate_private = _duplicate_audit(records)
    probe_public, probe_private = _probe_audit(records, sidecars, metadata)
    composition = {}
    for split in ("train", "validation"):
        members = [r for r in records if r["split"] == split]
        metas = [metadata[r["record_id"]] for r in members]
        evidence = [evidence_profile(r) for r in members if r["kind"] == "vulnerable" and r["target"]["decision"] == "finding"]
        composition[split] = {"records": len(members), "labels": _count(r["target"]["decision"] for r in members),
            "languages": _count(m["language"] for m in metas), "sources": _count(m["source"] for m in metas),
            "cwes": _count(m["cwe"] for m in metas),
            "source_labels": {source: _count(r["target"]["decision"] for r in members if metadata[r["record_id"]]["source"] == source)
                              for source in sorted({m["source"] for m in metas})},
            "concentration": {key: _concentration(m[key] for m in metas) for key in ("repository", "advisory", "source", "language", "cwe")},
            "historical_evidence_heuristics": {"real_findings": len(evidence),
                **{key: sum(e[key] for e in evidence) for key in ("title_like", "names_package_or_repository", "names_a_code_identifier")},
                "interpretation": "reused DSO1 surface heuristics, not semantic label validation"},
            "lengths_by_label": {label: {
                "code_chars": distribution([len(r["input"]["code"]) for r in members if r["target"]["decision"] == label]),
                "code_lines": distribution([len(r["input"]["code"].splitlines()) for r in members if r["target"]["decision"] == label]),
                "context_chars": distribution([len(r["input"].get("context", "")) for r in members if r["target"]["decision"] == label]),
                "historical_detection_target_chars": distribution([len(assistant_reply(r)) for r in members if r["target"]["decision"] == label]),
                "patch_chars": distribution([len(r["target"].get("patch") or "") for r in members if r["target"]["decision"] == label]),
                "annotation_chars": distribution([len(sidecars[r["record_id"]]["candidate"]["text"]) for r in members if r["target"]["decision"] == label]),
                "fact_counts": distribution([len(sidecars[r["record_id"]]["mechanical_facts"]["facts"]) for r in members if r["target"]["decision"] == label]),
                "claim_counts": distribution([len(sidecars[r["record_id"]]["semantic_claims"]) for r in members if r["target"]["decision"] == label]),
            } for label in LABELS}}
    overlap, overlap_private = {}, {}
    for key in ("repository", "advisory", "commit", "pair", "group"):
        train = set().union(*(_identities(r)[key] for r in bundle.train))
        validation = set().union(*(_identities(r)[key] for r in bundle.validation))
        overlap[key] = len(train & validation)
        overlap_private[key] = sorted(train & validation)
    pairs = defaultdict(list)
    for r in records:
        if r.get("pair_id"):
            pairs[r["pair_id"]].append(r)
    differences, incomplete = [], []
    for pid, members in sorted(pairs.items()):
        positive = [r for r in members if r["target"]["decision"] == "finding"]
        negative = [r for r in members if r["target"]["decision"] == "no_finding"]
        if len(positive) != 1 or len(negative) != 1 or len(members) != 2 or len({r["split"] for r in members}) != 1:
            incomplete.append(pid)
            continue
        a, b = positive[0]["input"]["code"], negative[0]["input"]["code"]
        # Privileged fixed halves are used only for this retrospective audit,
        # never as a feature of an inference input or target-structure classifier.
        fixed_only = _identifiers(b) - _identifiers(a)
        annotation_ids = _identifiers(sidecars[positive[0]["record_id"]]["candidate"]["text"])
        differences.append({"pair_id": pid, "line_delta_fixed_minus_vulnerable": len(b.splitlines()) - len(a.splitlines()),
                            "char_delta_fixed_minus_vulnerable": len(b) - len(a),
                            "fixed_only_identifier_in_annotation": bool(fixed_only & annotation_ids),
                            **pair_profile(positive[0], negative[0])})
    rows = list(sidecars.values())
    claims = [c for r in rows for c in r["semantic_claims"]]
    semantics = {"sidecar_validation": "passed", "coordinate_bound_facts": sum(len(r["mechanical_facts"]["facts"]) for r in rows),
                 "mechanical_status": _count(r["mechanical_facts"]["status"] for r in rows),
                 "claims": len(claims), "claim_states": _count(c["status"] for c in claims),
                 "claim_domains": _count(c["evidence_domain"] for c in claims),
                 "candidate_status": _count(r["candidate"]["status"] for r in rows),
                 "candidate_kinds": _count(r["candidate"]["kind"] for r in rows),
                 "disputed_records": sum(r["disputed"] for r in rows),
                 "context_sufficiency": {"unknown": len(rows)},
                 "independently_adjudicated_semantic_records": 0,
                 "interpretation": "coordinate/hash and reference validation establishes binding, not attacker control, reachability, exploitability or safety; human review is pending"}
    variation = []
    for group in duplicate_private["exact_groups"]:
        signatures = {_annotation_signature(sidecars[rid]) for rid in group["record_ids"]}
        if len(signatures) > 1:
            variation.append(group["record_ids"])
    semantics["same_code_annotation_variation_groups"] = len(variation)
    semantics["same_code_annotation_variation_method"] = "claim-text-role-assumptions-status-domain-v2"
    semantics["same_code_annotation_variation_interpretation"] = "different annotations of identical visible code require context review, not automatic contradiction adjudication"
    public = {"version": VERSION, "scope": "authorized train and validation only; protected data not inspected",
              "composition": composition, "duplicates": duplicate_public, "train_validation_overlap": overlap,
              "pairs": {"groups": len(pairs), "complete_same_split_pairs": len(differences),
                        "incomplete_or_ambiguous_pairs": len(incomplete),
                        "fixed_longer_lines": sum(d["line_delta_fixed_minus_vulnerable"] > 0 for d in differences),
                        "semantic_lines_changed_heuristic": distribution([d["semantic_lines_changed"] for d in differences]),
                        "at_most_two_semantic_lines_heuristic": sum(d["semantic_lines_changed"] <= 2 for d in differences),
                        "fix_calls_withheld_helper_heuristic": sum(d["fix_calls_withheld_helper"] for d in differences),
                        "context_differs": sum(d["context_differs"] for d in differences),
                        "fixed_only_identifier_in_annotation_heuristic": sum(d["fixed_only_identifier_in_annotation"] for d in differences),
                        "privileged_information_interpretation": "fixed-only identifier overlap is a review flag, not proof of leakage; absence cannot establish independent annotation provenance",
                        "line_delta_fixed_minus_vulnerable": distribution([d["line_delta_fixed_minus_vulnerable"] for d in differences]),
                        "char_delta_fixed_minus_vulnerable": distribution([d["char_delta_fixed_minus_vulnerable"] for d in differences])},
              "semantic_evidence": semantics, "shortcut_diagnostics": probe_public,
              "prospective_planning": {
                  "denominator_source": "actual governed validation records supplied to this audit",
                  **prospective_feasibility(composition["validation"]["labels"].get("finding", 0),
                                            composition["validation"]["labels"].get("no_finding", 0))},
              "exclusions": {"records_removed": 0, "labels_changed": 0,
                             "policy": "diagnostic only; overlapping validation groups unscored by probes, not removed"}}
    private = {"duplicates": duplicate_private, "overlap_identities": overlap_private, "pair_differences": differences,
               "incomplete_pair_ids": incomplete, "shortcut_diagnostics": probe_private,
               "same_code_annotation_variation_ids": variation}
    return public, private


def _annotation_signature(row):
    """Private comparison of annotation content, excluding case-bound references."""
    return tuple((c["text"], c["role"], tuple(c["assumptions"]), c["status"], c["evidence_domain"])
                 for c in row["semantic_claims"])
