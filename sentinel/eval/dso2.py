"""Read-only CPU diagnostics of governed DSO2 archives. New private outputs only.

No model loading, downloads, training, CUDA, or execution of analyzed source code.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

from jsonschema.exceptions import ValidationError

from sentinel.eval import dso2_analysis as analysis, dso2_baselines as baselines
from sentinel.eval import dso2_archive as archive, g1_compare as compare, decision_scores as scores
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.garden import g1_regions, render
from sentinel.garden.pipeline import load_config
from sentinel.train import reduced
from sentinel.train.config import load_train_config
from sentinel.train.data import load_training_data

VERSION = "dso2-cpu-diagnostics-v1"
SEED = 1234
HISTORY = {
    "V3": ("to1/e0", "qlora_ornith15_9b.yaml", None),
    "V6-E0": ("to1/e0", "qlora_ornith15_9b_v6.yaml", 180),
    "E2": ("to1/decision_w10", "qlora_ornith15_9b_v6_to1_decision_w10.yaml", 180),
    "E3": ("to1/detection_only", "qlora_ornith15_9b_v6_to1_detection_only.yaml", 180),
    "F1": ("to2/pair_rank", "qlora_ornith15_9b_v6_to2_pair_rank.yaml", 180),
    "F2": ("to2/lr5e-5", "qlora_ornith15_9b_v6_to2_lr5e-5.yaml", 180),
    "X-S": ("dso1/seed2", "qlora_ornith15_9b_v6_dso1_seed2.yaml", 180),
    "X-L": ("dso1/half_data", "qlora_ornith15_9b_v6_dso1_half_data.yaml", 90),
}
ERRORS = (ValidationError, OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, AssertionError, RecursionError)


def guard_tree(path):
    archive.safe_path(path)
    if path.is_dir():
        for directory, folders, files in os.walk(path, followlinks=False):
            for name in folders + files:
                archive.safe_path(Path(directory) / name)


def guard_data(config_path=None):
    config = load_config(config_path or compare.GARDEN)
    for path in (config.committed_dir / "manifest.jsonl", *(config.workdir / name for name in (
        "train.jsonl", "validation.jsonl", "train.chat.jsonl", "train.patch.chat.jsonl", "SHA256SUMS",
        "development/dev.eval_cases.jsonl",
    )), reduced.MANIFEST, reduced.READINESS):
        archive.safe_path(path)


def score_source_diagnostics(doc, cohort):
    """Code-free evidence, not an integrity verdict. Never fill absent row fields.

    TO1 through be9d6d2 omitted both source fields; 874e815 added them without
    changing scores_version=1. Garden's code_source_id -> upstream.source_id
    projection did not change. Explicit nulls/conflicts are not that old format.
    """
    rows = doc.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return {"layout": "malformed_rows"}
    expected = {case["case_id"]: case["provenance"]["upstream"]["source_id"] for case in cohort.cases}
    counts = Counter(absent=0, null=0, matching=0, conflicting=0, unknown_case=0)
    for row in rows:
        if not isinstance(row.get("case_id"), str) or row["case_id"] not in expected:
            counts["unknown_case"] += 1
        elif "source" not in row:
            counts["absent"] += 1
        elif row["source"] is None:
            counts["null"] += 1
        elif row["source"] == expected[row["case_id"]]:
            counts["matching"] += 1
        else:
            counts["conflicting"] += 1
    summary = doc.get("summary")
    has_summary_source = isinstance(summary, dict) and "by_source" in summary
    old_fields = {"case_id", "expected", "language", "pair_id", "cwe", "logprob", "greedy_in_decisions", "prefix_greedy", "decision"}
    legacy = (doc.get("scores_version") == "1" and bool(rows) and counts["absent"] == len(rows)
              and all(set(row) == old_fields for row in rows)
              and isinstance(summary, dict) and not has_summary_source and "matched" not in doc and "git" not in doc)
    modern = bool(rows) and counts["matching"] == len(rows) and has_summary_source
    return {"layout": "to1-v1-pre-source" if legacy else "v1-source-recorded" if modern else "unsupported-or-conflicting",
            "rows": len(rows), "source_fields": dict(counts), "summary_by_source_present": has_summary_source,
            "source_recorded": modern, "source_reconstructed": False}


def verify_score_semantics(doc, cohort):
    if doc.get("scores_version") != scores.SCORES_VERSION:
        raise ValueError("unsupported historical score version")
    if [r["case_id"] for r in doc["rows"]] != [c["case_id"] for c in cohort.cases]:
        raise ValueError("recorded score order differs from frozen cohort")
    rows = compare._legacy_rows(doc, cohort)
    source = score_source_diagnostics(doc, cohort)
    if source["layout"] not in ("to1-v1-pre-source", "v1-source-recorded"):
        raise ValueError("score source differs from verified cases or uses an unsupported historical layout")
    for row in rows:
        analysis.validate_logits(row["logprob"])
        decision = row["decision"]
        if decision not in scores.DECISIONS or max(row["logprob"].values()) - row["logprob"][decision] > 1.1e-6:
            raise ValueError("recorded decision contradicts its rounded logits")
        if any(type(row[key]) is not bool for key in ("prefix_greedy", "greedy_in_decisions")):
            raise ValueError("missing decision coverage evidence")
    expected_summary = scores.summarize(rows)
    if source["layout"] == "to1-v1-pre-source":
        # Exact pre-874e815 writer projection. Compare every historical metric;
        # do not mutate the artifact, enrich rows, or relax a present claim.
        del expected_summary["by_source"]
    if doc.get("summary") != expected_summary:
        raise ValueError("recorded score summary differs")
    return rows


def verify_generation_semantics(doc):
    budget = doc["generation"].get("region_first_budget")
    for row in doc["predictions"]:
        trace = row.get("region_first")
        if not trace:
            continue
        for key in ("region_tokens", "answer_tokens"):
            if type(trace[key]) is not int or trace[key] < 0 or (budget and trace[key] > budget[key]):
                raise ValueError("phase token count outside frozen budget")
        if trace["logprob"] is not None:
            analysis.validate_logits(trace["logprob"])
        if trace["failure"] and row["prediction"]["decision"] != "invalid":
            raise ValueError("generation failure has valid prediction")
        if row["prediction"]["decision"] != "invalid" and not trace["ended_on_turn"]:
            raise ValueError("valid answer did not reach native stop")
        if (trace["logprob"] is not None and trace["greedy_in_decisions"]
                and row["prediction"]["decision"] != "invalid" and not doc["generation"].get("finding_logit_bias", 0.)):
            if max(trace["logprob"].values()) - trace["logprob"][row["prediction"]["decision"]] > 1e-6:
                raise ValueError("greedy parsed decision contradicts boundary scores")


def matched(arm, step, cohort, control, candidate, receipt):
    cfg = reduced.config_for(arm, SEED)
    guard_tree(cfg.output_dir / f"checkpoints/step-{step:06d}")
    archive.read(cfg.output_dir / "run.json")
    if arm == "e2":
        path = compare.reduced_reference_path(SEED, cohort.name, step)
        doc = archive.read(path)
        compare.reduced_reference(SEED, cohort, control, receipt, step)
        return {"rows": verify_score_semantics(doc, cohort), "document": None, "sha256": archive.digest(path),
                "lineage": "matched receipt, checkpoint, cohort and score semantics verified"}
    path = compare.evaluation_output(True, step) / f"seed{SEED}-{cohort.name}.json"
    archive.read(path)
    doc = compare.model_run(path, cohort, SEED, candidate, receipt, step=step)
    verify_generation_semantics(doc)
    return {"rows": compare.generated_rows(doc, cohort.cases), "document": doc, "sha256": archive.digest(path),
            "lineage": "matched receipt, checkpoint, parser, metrics and boundary semantics verified"}


def public_metadata(sets, bundle):
    private = {split: analysis.features(cases, bundle.manifest) for split, cases in sets.items()}
    public = copy.deepcopy(private)
    mapping = {}
    for key in ("source", "repository", "advisory", "kind"):
        values = sorted({str(r[key]) for group in private.values() for r in group.values()})
        mapping[key] = {v: f"{key}-{i+1:03d}" for i, v in enumerate(values)}
        for group in public.values():
            for row in group.values():
                row[key] = mapping[key][str(row[key])]
    return private, public, mapping


def oracle_log(arm, step, cohort):
    cfg = reduced.config_for(arm, SEED)
    guard_tree(cfg.output_dir / f"checkpoints/step-{step:06d}")
    state = archive.read(cfg.output_dir / f"checkpoints/step-{step:06d}/state.json")
    run = archive.read(cfg.output_dir / "run.json")
    key = "oracle_region_decision" if arm == "g1" else "decision"
    entries = [e["validation"][key] for e in state.get("evaluations", []) if e["step"] == step and key in e.get("validation", {})]
    later = [e["validation"][key] for e in run["state"].get("evaluations", []) if e["step"] == step and key in e.get("validation", {})]
    if not entries or not later or any(e != entries[-1] for e in entries + later):
        raise ValueError("checkpoint and run validation measurements absent or inconsistent")
    entry = entries[-1]
    if entry["examples"] != len(cohort.cases):
        raise ValueError("oracle denominator differs")
    fields = ("accuracy", "recall", "false_positive_rate", "finding_rate", "mean_finding_margin",
              "mean_finding_margin_on_findings", "mean_finding_margin_on_negatives")
    if any(type(entry[k]) not in (int, float) or not math.isfinite(entry[k]) for k in fields):
        raise ValueError("invalid oracle metrics")
    if any(not 0 <= entry[k] <= 1 for k in ("accuracy", "recall", "false_positive_rate", "finding_rate")):
        raise ValueError("oracle rate outside probability bounds")
    return {"procedure": "NF4 training-model target-prefix teacher forcing, three-token argmax", "examples": entry["examples"],
            **{k: entry[k] for k in fields}, "case_level_oracle": "unavailable in aggregate training log",
            "checkpoint_state_sha256": archive.digest(cfg.output_dir / f"checkpoints/step-{step:06d}/state.json")}


def history_scores(path, cohort, cfg=None, data=None, quantization="none"):
    doc = archive.read(path)
    model = doc["model"]
    pinned = reduced.config_for("e2", SEED)
    if (doc["scores_version"] != scores.SCORES_VERSION or model["id"] != pinned.model_id
            or model["revision"] != pinned.revision or model["dtype"] != "bfloat16" or model["quantization"] != quantization):
        raise ValueError("historical score contract differs")
    # decision_scores v1 predates the matched-run wrapper: its writer never
    # recorded git. The matched wrapper adds git AND matched provenance. Do not
    # fabricate a commit or mistake the training commit for evaluation code.
    if "git" in doc or "matched" in doc:
        evaluation_commit = archive.commit(doc)
    else:
        evaluation_commit = None
    provenance = {"format": "matched-scores-v1" if "matched" in doc else "decision-scores-v1",
                  "evaluation_commit": evaluation_commit,
                  "evaluation_code_verified": evaluation_commit is not None}
    backend = doc.get("backend") or {}
    if (backend.get("resolved_revision", pinned.revision) != pinned.revision
            or backend.get("loaded_dtype", "bfloat16") != "bfloat16"):
        raise ValueError("historical loaded model contradicts its declaration")
    token_ids = doc["decision_token_ids"]
    if (set(token_ids) != set(scores.DECISIONS) or len(set(token_ids.values())) != 3
            or any(type(v) is not int or v < 0 for v in token_ids.values())):
        raise ValueError("historical decision token contract malformed")
    rows = verify_score_semantics(doc, cohort)
    provenance["score_writer_layout"] = score_source_diagnostics(doc, cohort)
    if cfg is None:
        if model.get("adapter") is not None:
            raise ValueError("foundation contains an adapter")
        return {"rows": rows, "sha256": archive.digest(path), "document": None, "historical_provenance": provenance,
                "lineage": "foundation declaration and cohort verified; historical runtime claim"}
    from sentinel.train.trainer import verify_checkpoint_files, checkpoint_provenance, check_resume_provenance
    from sentinel.eval.backends import describe_adapter

    match = re.fullmatch(re.escape(cfg.run_name) + r"__step-(\d{6})\.json", path.name)
    if match is None:
        raise ValueError("unexpected historical filename")
    step = int(match[1])
    root = cfg.output_dir / f"checkpoints/step-{step:06d}"
    guard_tree(root)
    run = archive.read(cfg.output_dir / "run.json")
    if (run["seed"] != cfg.training.seed or run["config"]["sha256"] != cfg.sha256 or run["data"]["sha256"] != data.sha256
            or archive.read(root / "state.json")["step"] != step):
        raise ValueError("historical training identity differs")
    verify_checkpoint_files(root)
    check_resume_provenance(root, checkpoint_provenance(cfg, data))
    identity = describe_adapter(root / "adapter", cfg.model_id, cfg.revision)
    adapter = model["adapter"]
    if (adapter["adapter_model_sha256"] != identity["weights_sha256"] or adapter["base_revision"] != cfg.revision
            or Path(adapter["path"]).parts[-4:] != (root / "adapter").parts[-4:] or not adapter["verification"]["ok"]):
        raise ValueError("historical adapter differs")
    return {"rows": rows, "sha256": archive.digest(path), "document": None, "step": step,
            "historical_provenance": provenance,
            "lineage": "governance, training, checkpoint and score semantics verified; runtime declaration; evaluation commit may be unrecorded"}


class Diagnostic:
    def __init__(self):
        self.public = {"format": VERSION, "scope": "exploratory CPU analysis of existing evidence", "checks": {}, "runs": {},
                       "comparisons": {}, "missing": {}, "seed": SEED, "primary_step": 200, "exploratory_step": 340}
        self.private = {"format": VERSION, "errors": {}, "cases": {}, "comparisons": {}}
        self.verified = {}

    def attempt(self, key, function, *args):
        try:
            value = function(*args)
        except FileNotFoundError as exc:
            self.public["checks"][key] = {"status": "missing"}
            self.private["errors"][key] = str(exc)
        except ERRORS as exc:
            self.public["checks"][key] = {"status": "rejected", "error_type": type(exc).__name__}
            self.private["errors"][key] = str(exc)
        else:
            self.public["checks"][key] = {"status": "verified"}
            return value
        return None

    def add_run(self, key, result, cohort, meta, targets):
        item = analysis.score_report(result["rows"], cohort.cases, meta)
        item.update(sha256=result["sha256"], lineage=result["lineage"])
        if "historical_provenance" in result:
            item["historical_provenance"] = result["historical_provenance"]
        if result["document"] is not None:
            item["generated"] = analysis.generated_report(result["document"], cohort.cases, meta)
            item["regions"] = analysis.region_report(cohort.cases, targets, result["document"])
            self.private.setdefault("generated_cases", {})[key] = analysis.case_diagnostics(result["document"], cohort.cases, meta)
        else:
            item["generated"] = {"status": "unavailable", "reason": "scores contain no comparable generated CWE or location"}
        self.public["runs"][key] = item
        self.private["cases"][key] = result["rows"]
        self.verified[key] = result

    def compare_runs(self, keys, cohort, meta):
        for a, b in combinations(keys, 2):
            name = a + "__vs__" + b
            result = analysis.paired_comparison(analysis.token_rows(self.verified[a]["rows"]),
                                                analysis.token_rows(self.verified[b]["rows"]), cohort.cases, meta)
            self.private["comparisons"][name] = result.pop("private_cases")
            result["procedure"] = "three-token decisions; G1 conditions on its own generated region"
            self.public["comparisons"][name] = result
            if all(self.verified[k]["document"] is not None for k in (a, b)):
                parsed = analysis.paired_comparison(self.verified[a]["rows"], self.verified[b]["rows"], cohort.cases, meta)
                self.private["comparisons"][name + "/generated"] = parsed.pop("private_cases")
                parsed["procedure"] = "parsed generated decisions"
                self.public["comparisons"][name + "/generated"] = parsed


def numeric_weight(value):
    fields = ("examples", "median_added_supervised_tokens", "e2_mean_decision_weight_share", "g1_mean_decision_weight_share")
    result = {}
    for label in scores.DECISIONS:
        if label not in value:
            continue
        selected = {k: value[label][k] for k in fields}
        if any(type(n) not in (int, float) or not math.isfinite(n) or n < 0 for n in selected.values()):
            raise ValueError("invalid decision coefficient measurement")
        result[label] = selected
    return result


def original_data():
    return reduced.load_training_data(reduced.GARDEN, tasks=("detection", "patch"), retain_records=True)


def safe_dataset(sets, metadata, targets, bundle):
    result = baselines.dataset_report(sets, metadata, targets, bundle)
    for split in sets:
        raw = result[split]["evidence_sources"]
        result[split]["evidence_sources"] = {f"evidence-{i+1:03d}": n for i, (_, n) in enumerate(sorted(raw.items()))}
    return result


def collect(report=None):
    report = report or Diagnostic()
    guard_data()
    report.public["archive_lineage"] = archive.inventory()  # explicitly not scientific verification
    views = report.attempt("governance/matched", reduced.load_matched_views, reduced.MANIFEST)
    if views is None:
        report.public["missing"]["dependent_analyses"] = "blocked by governance or cohort integrity"
        return report
    control, candidate = views
    receipt = report.attempt("receipt/e2", compare.check_receipt, reduced.READINESS, control)
    other = report.attempt("receipt/g1", compare.check_receipt, reduced.READINESS, candidate)
    bundle = control.verified_records
    original = report.attempt("governance/original", original_data)
    cohorts = {split: report.attempt("cohort/" + split, compare.read_cohort, bundle, split) for split in compare.SPLIT_COUNTS}
    sets = {"train": [render.to_eval_case(r) for r in bundle.train],
            **{name: c.cases for name, c in cohorts.items() if c is not None}}
    private_meta, metadata, mapping = public_metadata(sets, bundle)
    report.private.update(metadata=private_meta, group_key=mapping)
    regions, _, _ = g1_regions.derive_regions(bundle.train, bundle.manifest, {}, diagnostic=True)
    targets = {"train": {rid: value.ranges for rid, value in regions.items()}}
    for split, cohort in cohorts.items():
        if cohort is not None:
            targets[split] = compare._verified_targets(cohort, bundle, None, g1_regions.BASE_DATA_SHA256)
    report.public["dataset"] = safe_dataset(sets, metadata, targets, bundle)
    report.public["target_regions"] = {split: analysis.region_report(cases, targets[split]) for split, cases in sets.items()}
    full = sets
    if original is not None:
        full = {**sets, "train": [render.to_eval_case(r) for r in original.verified_records.train]}
        resolved, unresolved, _ = g1_regions.derive_regions(original.verified_records.train, original.verified_records.manifest, {}, diagnostic=True)
        full_targets = {**targets, "train": {rid: v.ranges for rid, v in resolved.items()}}
        _, full_meta, full_keys = public_metadata(full, original.verified_records)
        report.public["original_garden_v6"] = {
            "data_sha256": original.sha256, "composition": safe_dataset(full, full_meta, full_targets, original.verified_records),
            "region_unresolved_count": len(unresolved), "region_resolved_count": len(resolved),
            "region_unresolved_reasons": dict(Counter(reason if reason in g1_regions.REVIEWABLE_REASONS or reason == "identical model input with opposite labels" else "other_derivation_failure" for reason in unresolved.values())),
            "region_derivation_sources": dict(Counter(v.source for v in resolved.values())),
            "target_regions": analysis.region_report(full["train"], full_targets["train"])}
        report.private.update(original_region_unresolved=unresolved, original_group_key=full_keys)
        measured = analysis.audit.data_report({"train": original.verified_records.train, "validation": original.verified_records.validation})
        report.public["supervision_evidence"] = {split: {k: v for k, v in item.items() if k in (
            "real_findings", "real_finding_evidence", "median_evidence_words", "pairs", "pair_diff",
            "findings_with_withheld_code_in_context", "abstain_with_withheld_code_in_context")}
            for split, item in measured["per_set"].items()}
    report.public["duplicates"] = report.attempt("dataset/duplicates", baselines.duplicate_report, full)
    if set(sets) == {"train", "validation", "development"}:
        report.public["baselines"] = report.attempt("dataset/baselines", baselines.baselines, sets, metadata, targets)
    if receipt is None or other is None or receipt != other:
        report.public["missing"]["matched_evaluations"] = "blocked by readiness verification"
    else:
        control, candidate = (compare.bind_readiness(d, receipt) for d in (control, candidate))
        report.public["readiness_sha256"] = canonical_sha256(receipt)
        report.public["decision_weight"] = {arm: {split: numeric_weight(receipt["token_audit"]["arms"][arm][split]["decision_weight"])
                                            for split in ("train", "validation")} for arm in ("e2", "g1")}
        report.public["oracle_training_logs"] = {}
        for arm in ("e2", "g1"):
            for step in compare.REDUCED_STEPS:
                successes = []
                for split, cohort in cohorts.items():
                    if cohort is None:
                        continue
                    key = f"matched/{arm}/{step}/{split}"
                    result = report.attempt(key, matched, arm, step, cohort, control, candidate, receipt)
                    if result is not None:
                        report.add_run(key, result, cohort, metadata[split], targets[split])
                        successes.append(split)
                if "validation" in successes:
                    report.public["oracle_training_logs"][f"{arm}/{step}"] = report.attempt(
                        f"oracle/{arm}/{step}", oracle_log, arm, step, cohorts["validation"])
        for split, cohort in cohorts.items():
            if cohort is not None:
                report.compare_runs([k for k in report.verified if k.startswith("matched/") and k.endswith("/" + split)], cohort, metadata[split])
    keys = [f"matched/{arm}/200/{split}" for arm in ("e2", "g1") for split in cohorts]
    if all(k in report.verified for k in keys):
        rows = {arm: {split: report.verified[f"matched/{arm}/200/{split}"]["rows"] for split in cohorts} for arm in ("e2", "g1")}
        sizes = {split: {r["case_id"]: len(r["region_first"]["ranges"] or []) for r in report.verified[f"matched/g1/200/{split}"]["document"]["predictions"]} for split in cohorts}
        available = all(compare.summaries(rows[arm][split], cohorts[split].cases)["cross_pair_auc"] is not None
                        for arm in ("e2", "g1") for split in cohorts)
        report.public["primary_seed1234_original_gate"] = (compare.adoption(rows["e2"], rows["g1"], cohorts, sizes) if available
            else {"passed": False, "status": "inconclusive_missing_scores_or_cross_pairs"})
    report.attempt("history/collection", historical, report, cohorts, metadata, targets)
    report.public["missing"].update(causal_oracle_interventions="requires separately approved matched BF16 inference",
        independent_human_adjudication="unavailable", second_seed="owner suspended",
        ordinary_code_prevalence="unmeasured", new_foundation_measurements="requires approval")
    return report


def historical(report, cohorts, metadata, targets):
    root = compare.PROJECT_ROOT
    for split, cohort in cohorts.items():
        if cohort is None:
            continue
        path = root / "runs/eval/dso1/foundation" / ("dev-bf16.json" if split == "development" else "cal-bf16.json")
        key = "history/Foundation/" + split
        found = report.attempt(key, history_scores, path, cohort)
        if found is not None:
            report.add_run(key, found, cohort, metadata[split], targets[split])
    for label, (folder, filename, start) in HISTORY.items():
        cfg = load_train_config(root / "configs/train" / filename)
        dirs = {s: root / "runs/eval" / folder / ("dev-bf16" if s == "development" else "cal-bf16") for s in cohorts}
        available = {s: sorted(archive.safe_path(p).glob(cfg.run_name + "__step-*.json")) for s, p in dirs.items()}
        if not any(available.values()):
            report.public["checks"]["history/" + label] = {"status": "missing"}
            continue
        guard_data(root / cfg.data.garden_config)
        data = report.attempt("history/" + label + "/governance", load_training_data,
                              root / cfg.data.garden_config, None, cfg.data.tasks, cfg.data.train_fraction, cfg.data.subset_seed)
        if data is None:
            continue
        plateau = {}
        for split, files in available.items():
            cohort = cohorts[split]
            if cohort is None:
                continue
            values = []
            for path in files:
                match = re.fullmatch(re.escape(cfg.run_name) + r"__step-(\d{6})\.json", path.name)
                if match is None:
                    continue
                step = int(match[1])
                key = f"history/{label}/{step}/{split}"
                found = report.attempt(key, history_scores, path, cohort, cfg, data)
                if found is not None:
                    report.add_run(key, found, cohort, metadata[split], targets[split])
                    auc = report.public["runs"][key]["ranking"]["global_auc"]
                    if start is not None and step >= start and auc is not None:
                        values.append((step, auc))
            run = report.attempt(f"history/{label}/{split}/run", archive.read, cfg.output_dir / "run.json")
            expected = []
            if run is not None and start is not None:
                end = run["state"]["step"]
                expected = sorted({n for n in range(cfg.training.save_every_steps, end + 1, cfg.training.save_every_steps) if n >= start} | ({end} if end >= start else set()))
            complete = bool(expected) and [n for n, _ in values] == expected
            plateau[split] = {"policy": "fixed recorded plateau schedule" if start is not None else "no plateau policy; fixed checkpoints only", "from_step": start, "steps": [n for n, _ in values], "expected_steps": expected, "complete": complete,
                "plateau_global_auc": sum(v for _, v in values) / len(values) if complete else None,
                "available_checkpoint_mean": sum(v for _, v in values) / len(values) if values else None}
        report.public.setdefault("historical_plateau", {})[label] = plateau
    historical_precision(report, cohorts, metadata, targets)
    from sentinel.eval.dso2_history import historical_generated
    historical_generated(report, cohorts, metadata)
    for split, cohort in cohorts.items():
        if cohort is not None:
            keys = [k for k in report.verified if k.startswith("history/") and k.endswith("/" + split) and ("/200/" in k or "/Foundation/" in k)]
            report.compare_runs(keys, cohort, metadata[split])
    report.public["missing"]["F0_averaged_adapters"] = "separate averaged-adapter provenance; not certified by fixed-checkpoint diagnostics"


def historical_precision(report, cohorts, metadata, targets):
    cohort = cohorts.get("development")
    if cohort is None:
        return
    root = compare.PROJECT_ROOT
    folder = root / "runs/eval/to2/f0/e2-dev-nf4dq"
    if not archive.safe_path(folder).is_dir():
        report.public["checks"]["history/F0-NF4"] = {"status": "missing"}
        return
    cfg = load_train_config(root / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml")
    guard_data(root / cfg.data.garden_config)
    data = report.attempt("history/F0-NF4/governance", load_training_data, root / cfg.data.garden_config, None, cfg.data.tasks)
    if data is None:
        return
    for step in (160, 200, 240, 330):
        key = f"precision/F0-NF4/{step}/development"
        path = folder / f"{cfg.run_name}__step-{step:06d}.json"
        found = report.attempt(key, history_scores, path, cohort, cfg, data, "bnb-4bit-dq")
        if found is not None:
            report.add_run(key, found, cohort, metadata["development"], targets["development"])
            bf16 = f"history/E2/{step}/development"
            if bf16 in report.verified:
                report.compare_runs([bf16, key], cohort, metadata["development"])
                report.public["comparisons"][bf16 + "__vs__" + key]["procedure"] = "same-checkpoint BF16 vs NF4 numerical sensitivity; not model improvement"


def publish(report):
    root = archive.safe_path(compare.PROJECT_ROOT / "runs/eval/dso2")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".diagnostic-", dir=root))
    destination = temporary.with_name(temporary.name[1:])
    report.public["matched_complete"] = all(report.public["checks"].get(f"matched/{arm}/{step}/{split}", {}).get("status") == "verified"
                                             for arm in ("e2", "g1") for step in compare.REDUCED_STEPS for split in compare.SPLIT_COUNTS)
    report.private["complete_aggregates"] = copy.deepcopy(report.public)
    for item in [*report.public["runs"].values(), *report.public.get("historical_generated", {}).values()]:
        item.get("ranking", {}).pop("scored_subset_curve", None)
        for part in (item, item.get("generated", {})):
            if "by" in part:
                for field in ("repository", "advisory"):
                    groups = part["by"].pop(field, {})
                    part["by"][field + "_group_sizes"] = analysis.distribution([g["n"] for g in groups.values()])
    for name, value in (("shareable.json", report.public), ("private.json", report.private)):
        with (temporary / name).open("x", encoding="utf-8") as stream:
            os.chmod(stream.name, 0o600)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    os.rename(temporary, destination)
    return destination


def main():
    print("DSO2 CPU: verifying governance and archived evaluations", flush=True)
    report = Diagnostic()
    try:
        collect(report)
    except ERRORS as exc:
        report.public["checks"]["workflow"] = {"status": "rejected", "error_type": type(exc).__name__}
        report.private["errors"]["workflow"] = str(exc)
    destination = publish(report)
    failures = sum(c["status"] != "verified" for c in report.public["checks"].values())
    print(f"Matched evaluations complete = {report.public['matched_complete']}. Unavailable/rejected checks = {failures}.")
    print(f"Shareable aggregate: {destination / 'shareable.json'}")
    print(f"Private diagnostics stay local: {destination / 'private.json'}")
    # Optional historical evidence must not veto an independently verified
    # matched investigation. All rejected history remains visible in both reports.
    required_ok = all(c["status"] == "verified" for key, c in report.public["checks"].items()
                      if not key.startswith(("history/", "generated/", "precision/")))
    return 0 if report.public["matched_complete"] and report.public.get("archive_lineage", {}).get("consistent") and required_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
