"""Historical generated artifacts retain their own prompt/calibration contracts."""
from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

from sentinel.eval import decision_scores as scores, runner
from sentinel.eval.io import case_set_sha256, case_set_summary
from sentinel.eval.metrics import SCORER_VERSION, score
from sentinel.eval.parse import PARSER_VERSION, parse_model_output
from sentinel.eval.prompt import prompt_sha256


def generated(path, cohort, cfg, data, validation, calibration_root=None):
    from sentinel.eval import dso2
    from sentinel.eval.backends import describe_adapter
    from sentinel.train.trainer import verify_checkpoint_files, checkpoint_provenance, check_resume_provenance

    dso2.archive.read(path)
    doc = runner.load_artifact(path)
    model, contract = doc["model"], doc["contract"]
    pinned = dso2.reduced.config_for("e2", 1234)
    if ((model["id"], model["revision"], model["backend"]) != (pinned.model_id, pinned.revision, "hf")
            or contract["parser_version"] != PARSER_VERSION or contract["scorer_version"] != SCORER_VERSION
            or contract["prompt_sha256"] != prompt_sha256(contract["prompt_version"])
            or doc["cases"]["sha256"] != case_set_sha256(cohort.cases)
            or any(doc["cases"][k] != v for k, v in case_set_summary(cohort.cases).items())
            or doc["generation"]["enable_thinking"] or doc["generation"]["do_sample"]):
        raise ValueError("historical generated contract differs")
    if not doc["reportable"] or runner.reportability_blockers(doc, True):
        raise ValueError("historical runtime or reportability proof incomplete")
    identity, step = None, None
    if cfg is None:
        if model.get("adapter"):
            raise ValueError("foundation result has an adapter")
    else:
        adapter = model.get("adapter") or {}
        suffix = Path(adapter.get("path", "")).parts[-4:]  # identifier only, never opened
        if len(suffix) != 4 or suffix[:2] != (cfg.run_name, "checkpoints") or suffix[-1] != "adapter" or not re.fullmatch(r"step-\d{6}", suffix[2]):
            raise ValueError("historical checkpoint declaration differs")
        step = int(suffix[2][5:])
        root = cfg.output_dir / "checkpoints" / suffix[2]
        dso2.guard_tree(root)
        state = dso2.archive.read(root / "state.json")
        run = dso2.archive.read(cfg.output_dir / "run.json")
        if (state["step"] != step or run["seed"] != cfg.training.seed or run["config"]["sha256"] != cfg.sha256 or run["data"]["sha256"] != data.sha256):
            raise ValueError("historical training identity differs")
        verify_checkpoint_files(root)
        check_resume_provenance(root, checkpoint_provenance(cfg, data))
        identity = describe_adapter(root / "adapter", cfg.model_id, cfg.revision)
        if (adapter.get("weights_sha256") != identity["weights_sha256"] or adapter.get("config_sha256") != identity["config_sha256"]
                or (identity.get("training_run") or {}).get("prompt_version", contract["prompt_version"]) != contract["prompt_version"]):
            raise ValueError("historical adapter digest or prompt differs")
    execution = doc.get("execution")
    if execution is not None:
        fingerprint = execution["fingerprint"]
        adapter = model.get("adapter") or {}
        expected_model = {"id": model["id"], "revision": model["revision"], "backend": model["backend"],
                          "adapter_weights_sha256": adapter.get("weights_sha256"),
                          "adapter_config_sha256": adapter.get("config_sha256")}
        if (execution["fingerprint_sha256"] != dso2.canonical_sha256(fingerprint)
                or fingerprint["model"] != expected_model or fingerprint["contract"] != contract
                or fingerprint["cases"] != {"sha256": case_set_sha256(cohort.cases), "count": len(cohort.cases)}
                or fingerprint["generation"] != doc["generation"] or fingerprint["calibration"] != doc.get("calibration")
                or any(doc["runtime"].get(k) != v for k, v in fingerprint["runtime"].items())):
            raise ValueError("historical execution fingerprint differs")
    calibration = doc.get("calibration")
    if calibration:
        if calibration_root is None or cfg is None or validation is None:
            raise ValueError("historical calibration source unavailable")
        name = f"{cfg.run_name}__step-{step:06d}.json"
        cal_path = calibration_root / "calibration" / name
        cal = dso2.archive.read(cal_path)
        raw_path = calibration_root / "cal-bf16" / name
        dso2.history_scores(raw_path, validation, cfg, data)
        raw = dso2.archive.read(raw_path)
        # The v1 CLI adds a `scores` source link to the pure helper's document.
        # Validate that link when present; never strip it without checking it.
        expected_cal = scores.calibration_document(raw, cal["max_fpr"])
        if "scores" in cal:
            source = cal["scores"]
            if (set(source) != {"path", "sha256"} or source["sha256"] != dso2.archive.digest(raw_path)
                    or Path(source["path"]).parts[-2:] != raw_path.parts[-2:]):
                raise ValueError("historical calibration source link differs")
            expected_cal["scores"] = source
        if cal != expected_cal:
            raise ValueError("calibration does not reproduce from verified validation scores")
        bias = scores.check_calibration(cal, model_id=cfg.model_id, revision=cfg.revision,
            quantization=doc["runtime"]["quantization"], dtype=doc["runtime"]["dtype"], adapter_weights_sha256=identity["weights_sha256"])
        if (calibration["calibration_version"] != cal["calibration_version"] or calibration["max_fpr"] != cal["max_fpr"]
                or calibration["sha256"] != dso2.archive.digest(cal_path) or calibration["bias"] != bias
                or calibration["cases"] != {k: cal["cases"][k] for k in ("path", "sha256", "count", "kind")}
                or doc["generation"].get("finding_logit_bias", 0.) != bias):
            raise ValueError("historical calibration binding differs")
    predictions = doc["predictions"]
    if [(r["case_id"], r["expected_decision"]) for r in predictions] != [(c["case_id"], c["expected_decision"]) for c in cohort.cases]:
        raise ValueError("historical generated membership or order differs")
    if doc["metrics"] != score(cohort.cases, [r["prediction"] for r in predictions]).as_dict():
        raise ValueError("historical recorded metrics differ")
    for row, case in zip(predictions, cohort.cases, strict=True):
        parsed = parse_model_output(row["output"], case)
        if parsed.prediction != row["prediction"] or parsed.evidence != row["evidence"]:
            raise ValueError("historical output cannot reproduce prediction (including truncated archives)")
    return {"document": doc, "sha256": dso2.archive.digest(path), "step": step,
            "lineage": "schema, governance, checkpoint, calibration, parser and metrics verified"}


def historical_generated(report, cohorts, metadata):
    from sentinel.eval import dso2
    from sentinel.eval.compare import comparability

    cohort = cohorts.get("development")
    if cohort is None:
        return
    root = dso2.compare.PROJECT_ROOT
    candidates = [(label, root / "runs/eval" / folder / "runs", filename) for label, (folder, filename, _) in dso2.HISTORY.items()]
    candidates.extend((label, root / "runs/eval/dev-v6/runs", filename) for label, filename in (
        ("V3-legacy", "qlora_ornith15_9b.yaml"), ("V6", "qlora_ornith15_9b_v6.yaml"), ("Foundation", None)))
    verified = []
    for label, folder, filename in candidates:
        paths = sorted(dso2.archive.safe_path(folder).glob("*.json"))
        if not paths:
            report.public["checks"][f"generated/{label}"] = {"status": "missing"}
            continue
        cfg = dso2.load_train_config(root / "configs/train" / filename) if filename else None
        data = None
        if cfg is not None:
            dso2.guard_data(root / cfg.data.garden_config)
            data = report.attempt(f"generated/{label}/governance", dso2.load_training_data,
                root / cfg.data.garden_config, None, cfg.data.tasks, cfg.data.train_fraction, cfg.data.subset_seed)
            if data is None:
                continue
        for index, path in enumerate(paths):
            header = report.attempt(f"generated/{label}/file-{index}/read", dso2.archive.read, path)
            if header is None:
                continue
            adapter = header.get("model", {}).get("adapter") or {}
            parts = Path(adapter.get("path", "")).parts
            if (cfg and cfg.run_name not in parts) or (cfg is None and adapter):
                continue
            key = f"generated/{label}/file-{index}"
            found = report.attempt(key, generated, path, cohort, cfg, data, cohorts.get("validation"), folder.parent)
            if found is None:
                continue
            doc = found["document"]
            report.public.setdefault("historical_generated", {})[key] = {
                "step": found["step"], "calibrated": bool(doc.get("calibration")), "sha256": found["sha256"],
                "contract": doc["contract"], "lineage": found["lineage"],
                **dso2.analysis.generated_report(doc, cohort.cases, metadata["development"])}
            report.private["cases"][key] = dso2.analysis.case_diagnostics(doc, cohort.cases, metadata["development"])
            verified.append((key, found))
    for (a, first), (b, second) in combinations(verified, 2):
        if first["step"] not in (None, 200) or second["step"] not in (None, 200):
            continue
        problems, _ = comparability(first["document"], second["document"])
        key = a + "__vs__" + b
        if problems or any(first["document"]["runtime"].get(k) != second["document"]["runtime"].get(k) for k in ("dtype", "quantization")):
            report.public["comparisons"][key] = {"status": "incomparable", "reason": "historical contract or representation differs"}
            continue
        rows = [[{"case_id": c["case_id"], "expected": c["expected_decision"], "decision": r["prediction"]["decision"], "logprob": None}
                 for c, r in zip(cohort.cases, item["document"]["predictions"], strict=True)] for item in (first, second)]
        result = dso2.analysis.paired_comparison(*rows, cohort.cases, metadata["development"])
        report.private["comparisons"][key] = result.pop("private_cases")
        result["procedure"] = "comparable historical parsed responses; no scores or ordering inferred"
        report.public["comparisons"][key] = result
