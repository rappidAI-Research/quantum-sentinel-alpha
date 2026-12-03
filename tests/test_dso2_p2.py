"""P2 integration through original E2 governance, checkpoint and historical v1 files.

No adapter/model is deserialized. The miniature approved fixture cannot reproduce
the historical 58-pair numerical baseline: its _read_reference call uses the seed-2
branch solely to omit that fixed aggregate assertion, retaining every format,
adapter, case, score and provenance validator. Production always calls seed 1234.
"""
import builtins
import copy
import hashlib
import json
from dataclasses import replace

import pytest

from sentinel.eval import dso2, dso2_p2 as p2, dso2_p2_context as context
from sentinel.eval import decision_scores as scores, g1_compare as compare, g1_compatibility
from sentinel.eval.backends import describe_adapter
from sentinel.eval.prompt import PROMPT_VERSION
from sentinel.eval.sandbox import IsolationUnavailable
from sentinel.garden import g1_regions
from sentinel.train import reduced
from sentinel.train.data import GovernanceError
from sentinel.train.trainer import _file_digests, checkpoint_provenance
from tests.test_dso2_archive import put
from tests.test_dso2_p2_tokens import Tokenizer
from tests.test_g1_reduced import verified


@pytest.fixture
def original_e2(verified, tmp_path, monkeypatch):
    garden, data = verified
    # Give the synthetic approved training set a genuinely different donor body;
    # otherwise GardenWorkdir intentionally clones the same sample across repos.
    donor = next(r for r in garden.train if r["target"]["decision"] == "abstain")
    donor["input"]["code"] = "def unrelated_measurements(values):\n    ordered = sorted(values)\n    return ordered[0] if ordered else 0\n"
    donor["provenance"]["content_sha256"] = hashlib.sha256(donor["input"]["code"].encode()).hexdigest()
    garden.write()
    data = reduced.load_training_data(garden.config_path, tasks=("detection", "patch"), retain_records=True)
    monkeypatch.setattr(g1_regions, "BASE_DATA_SHA256", data.sha256)
    monkeypatch.setattr(g1_regions, "BASE_MANIFEST_SHA256", data.verified_records.manifest_sha256)
    original_config = compare.config_for(1234, legacy=True)
    cfg = replace(original_config, output_dir=tmp_path / "runs/train" / original_config.run_name)
    monkeypatch.setattr(compare, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(compare, "GARDEN", garden.config_path)
    monkeypatch.setattr(compare, "WORK", garden.workdir)
    monkeypatch.setattr(compare, "SPLIT_COUNTS", {"validation": (len(data.verified_records.validation), 1)})
    # This still runs the real governed loader; only fixture approvals are passed.
    monkeypatch.setattr(compare, "load_training_data", reduced.load_training_data)
    monkeypatch.setattr(compare, "config_for", lambda seed, **kwargs: cfg)
    real_read_reference = compare._read_reference

    def miniature_reference(seed, *args, **kwargs):
        assert seed == 1234
        return real_read_reference(2, *args, **kwargs)

    monkeypatch.setattr(compare, "_read_reference", miniature_reference)
    cohort = compare.read_cohort(data.verified_records, "validation")
    git = {"commit": "d" * 40, "dirty": False}
    monkeypatch.setattr(p2, "git_state", lambda: git)
    put(cfg.output_dir / "run.json", {
        "git": git, "status": "completed", "seed": 1234, "config": {"sha256": cfg.sha256},
        "data": {"sha256": data.sha256}, "state": {"step": 346},
        "foundation": {"loaded_revision": cfg.revision},
    })
    checkpoint = cfg.output_dir / "checkpoints/step-000200"
    adapter = checkpoint / "adapter"
    provenance = checkpoint_provenance(cfg, data)
    put(checkpoint / "state.json", {"step": 200})
    put(checkpoint / "provenance.json", provenance)
    put(adapter / "adapter_config.json", {"base_model_name_or_path": cfg.model_id, "revision": cfg.revision})
    put(adapter / "training_run.json", {**provenance, "prompt_version": PROMPT_VERSION})
    (adapter / "adapter_model.safetensors").write_bytes(b"not a tensor; CPU must only hash this")
    (checkpoint / "optimizer.pt").write_bytes(b"not a pickle; never deserialize")
    put(checkpoint / "checksums.json", _file_digests(checkpoint))
    identity = describe_adapter(adapter, cfg.model_id, cfg.revision)
    tokenizer = Tokenizer()
    proof = {"revision": cfg.revision, "context_tokens": 8192, "stop_ids": [2, 1],
             "e2_decision_token_ids": scores.decision_token_ids(tokenizer)}
    monkeypatch.setattr(g1_compatibility, "load_tokenizer", lambda _, **kwargs: (tokenizer, proof))
    rows = scores.score_rows(cohort.cases, lambda _: {
        "logprob": {"finding": -2., "no_finding": -1., "abstain": -3.}, "greedy_token": "no_finding"})
    # Actual historical CLI v1 shape: no git or matched wrapper, old EOS metadata.
    raw_path = compare.reference_file(1234, "validation", cfg.run_name)
    raw = {
        "scores_version": "1", "model": {"id": cfg.model_id, "revision": cfg.revision,
            "dtype": "bfloat16", "quantization": "none", "adapter": {
                "path": str(adapter), "base_revision": cfg.revision,
                "adapter_model_sha256": identity["weights_sha256"], "verification": {"ok": True}}},
        "backend": {"resolved_revision": cfg.revision, "loaded_dtype": "bfloat16",
                    "effective_generation_config": {"eos_token_id": [2, 1]}},
        "cases": {"kind": "calibration", "path": str(cohort.path),
                  "count": len(cohort.cases), "sha256": cohort.source_sha256},
        "decision_token_ids": proof["e2_decision_token_ids"], "rows": rows, "summary": scores.summarize(rows),
    }
    put(raw_path, raw)
    calibration = scores.calibration_document(raw, .15)
    calibration["scores"] = {"path": str(raw_path), "sha256": dso2.archive.digest(raw_path)}
    cal_path = raw_path.parent.parent / "calibration" / raw_path.name
    put(cal_path, calibration)
    return {"garden": garden, "data": data, "cfg": cfg, "cohort": cohort, "checkpoint": checkpoint,
            "adapter": adapter, "raw_path": raw_path, "cal_path": cal_path, "calibration": calibration,
            "proof": proof, "tokenizer": tokenizer, "git": git}


def _snapshot(fixture):
    roots = (fixture["garden"].root, fixture["cfg"].output_dir,
             fixture["raw_path"].parent.parent)
    return {p: p.read_bytes() for root in roots for p in root.rglob("*") if p.is_file()}


def test_original_full_cohort_real_validation_and_cli_calibration_are_read_only(original_e2, monkeypatch):
    f = original_e2
    before = _snapshot(f)
    original_import = builtins.__import__

    def no_model_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "peft", "huggingface_hub"}:
            pytest.fail("original E2 provenance validation attempted model loading")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_model_import)
    first = p2.verified_inputs()
    second = p2.verified_inputs()
    assert first["data"].sha256 == second["data"].sha256 == f["data"].sha256
    assert first["data"].cohort is None and first["data"].supervision_layer is None
    assert first["adapter"] == f["adapter"]
    assert first["bias"] == f["calibration"]["bias"]
    assert first["reference_sha256"] == dso2.archive.digest(f["raw_path"])
    assert first["calibration"]["scores"]["sha256"] == first["reference_sha256"]
    assert first["reference_decision_ids"] == f["proof"]["e2_decision_token_ids"]
    assert p2.binding(first)["checkpoint_step"] == 200
    assert all(path.read_bytes() == value for path, value in before.items())


@pytest.mark.parametrize("mutation", [
    "seed", "step", "data", "adapter", "optimizer", "provenance", "raw_adapter", "raw_step", "precision",
    "split", "case_hash", "id_only", "summary", "calibration_bias", "calibration_source", "calibration_model",
])
def test_original_e2_rejects_real_artifact_mismatches(original_e2, mutation):
    f = original_e2
    if mutation in {"adapter", "optimizer"}:
        path = f["adapter"] / "adapter_model.safetensors" if mutation == "adapter" else f["checkpoint"] / "optimizer.pt"
        path.write_bytes(b"corrupt")
    else:
        if mutation in {"seed", "data"}:
            path = f["cfg"].output_dir / "run.json"
        elif mutation in {"step", "provenance"}:
            path = f["checkpoint"] / ("state.json" if mutation == "step" else "provenance.json")
        elif mutation.startswith("calibration_"):
            path = f["cal_path"]
        else:
            path = f["raw_path"]
        doc = json.loads(path.read_text())
        if mutation == "seed":
            doc["seed"] = 2
        elif mutation == "step":
            doc["step"] = 340
        elif mutation == "data":
            doc["data"]["sha256"] = "0" * 64
        elif mutation == "provenance":
            doc["data_sha256"] = "0" * 64
        elif mutation == "raw_adapter":
            doc["model"]["adapter"]["adapter_model_sha256"] = "0" * 64
        elif mutation == "raw_step":
            doc["model"]["adapter"]["path"] = str(f["adapter"]).replace("step-000200", "step-000340")
        elif mutation == "precision":
            doc["model"]["quantization"] = "nf4"
        elif mutation == "split":
            doc["cases"]["kind"] = "development"
        elif mutation == "case_hash":
            doc["cases"]["sha256"] = "0" * 64
        elif mutation == "id_only":
            doc["rows"] = [{"case_id": row["case_id"]} for row in doc["rows"]]
        elif mutation == "summary":
            doc["summary"]["greedy"]["recall"] = .77
        elif mutation == "calibration_bias":
            doc["bias"] += 1
        elif mutation == "calibration_source":
            doc["scores"]["sha256"] = "0" * 64
        elif mutation == "calibration_model":
            doc["model"]["adapter_weights_sha256"] = "0" * 64
        put(path, doc)
    with pytest.raises(dso2.ERRORS):
        p2.verified_inputs()


def test_original_e2_refuses_revoked_approval_and_corrupted_export(original_e2):
    f = original_e2
    f["garden"].approvals.clear()
    with pytest.raises(GovernanceError):
        p2.verified_inputs()


def test_original_e2_refuses_changed_data_without_modifying_manifest(original_e2):
    f = original_e2
    manifest = f["garden"].committed / "manifest.jsonl"
    before = manifest.read_bytes()
    path = f["garden"].workdir / "train.jsonl"
    path.write_text(path.read_text().replace('"split": "train"', '"split": "validation"', 1))
    with pytest.raises(GovernanceError):
        p2.verified_inputs()
    assert manifest.read_bytes() == before


def test_original_calibration_v1_without_cli_link_remains_compatible(original_e2):
    f = original_e2
    doc = json.loads(f["cal_path"].read_text())
    del doc["scores"]
    put(f["cal_path"], doc)
    assert p2.verified_inputs()["bias"] == f["calibration"]["bias"]


def test_consistently_recomputed_calibration_cannot_change_original_fpr_policy(original_e2):
    f = original_e2
    raw = json.loads(f["raw_path"].read_text())
    altered = scores.calibration_document(raw, .2)
    altered["scores"] = {"path": str(f["raw_path"]), "sha256": dso2.archive.digest(f["raw_path"])}
    put(f["cal_path"], altered)
    with pytest.raises(ValueError, match="calibration|FPR"):
        p2.verified_inputs()


def test_historical_scoring_token_ids_must_match_pinned_cpu_encoding(original_e2):
    f = original_e2
    raw = json.loads(f["raw_path"].read_text())
    raw["decision_token_ids"]["finding"] += 1000
    put(f["raw_path"], raw)
    calibration = scores.calibration_document(raw, .15)
    calibration["scores"] = {"path": str(f["raw_path"]), "sha256": dso2.archive.digest(f["raw_path"])}
    put(f["cal_path"], calibration)
    inputs = p2.verified_inputs()
    contexts = {c["case_id"]: {"blocks": [], "missing": "cached_source_missing"}
                for c in p2.protocol.select(inputs["cohort"].cases)}
    with pytest.raises(ValueError, match="score-token contract"):
        p2.make_plan(inputs, contexts, {}, f["git"], 1.861, {"measurement": None, "rejected": []})
    assert not (p2.root() / "plan.json").exists()


def test_real_preflight_no_context_is_blocked_private_and_preserves_history(original_e2, monkeypatch, capsys):
    f = original_e2
    before = _snapshot(f)

    def unavailable(self):
        raise IsolationUnavailable("fixture isolation unavailable")

    monkeypatch.setattr(context.ContainerExecutor, "preflight", unavailable)
    monkeypatch.setattr(context, "load_approvals", lambda: f["garden"].approvals)
    original_import = builtins.__import__

    def no_gpu(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "peft", "huggingface_hub"}:
            pytest.fail("blocked CPU preflight attempted model or download import")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_gpu)
    assert p2.main(["preflight"]) == 2
    assert not (p2.root() / "plan.json").exists()
    assert not (p2.root() / "budget.json").exists()
    reports = list((p2.root() / "preflights").glob("*/shareable.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert report["gpu_approved"] is False
    assert "insufficient_genuine_context_and_exact_matched_control_coverage" in report["blockers"]
    assert "verified_original_e2_latency_missing" in report["blockers"]
    plan = json.loads(reports[0].with_name("private-plan.json").read_text())
    assert all(c == {"relevant": None, "irrelevant": None} for c in plan["contexts"].values())
    assert len(plan["jobs"]) == len(plan["case_ids"]) * 3
    assert all(job["planned_missing"] for job in plan["jobs"] if job["condition"] != "original")
    output = capsys.readouterr()
    public = reports[0].read_text() + output.out + output.err
    for record in f["data"].verified_records.validation:
        assert record["record_id"] not in public and record["input"]["code"] not in public
    assert all(path.read_bytes() == value for path, value in before.items())
    assert all(p.stat().st_mode & 0o077 == 0 for p in (reports[0].parent, reports[0], reports[0].with_name("private-plan.json")))
    # Repeating the same CPU audit must not activate a GPU plan or change history.
    assert p2.main(["preflight"]) == 2
    assert len(list((p2.root() / "preflights").glob("*/shareable.json"))) == 1
    assert all(path.read_bytes() == value for path, value in before.items())


@pytest.fixture
def prepared_e2(original_e2, monkeypatch):
    f = original_e2
    inputs = p2.verified_inputs()
    cases = p2.protocol.select(inputs["cohort"].cases)
    # Retrieval and Docker/Git are integration-tested in test_dso2_p2_context;
    # here freeze the root orchestration through real token packing and controls.
    retrieved = {c["case_id"]: {
        "blocks": [{"text": "def helper():\n    return 17\n", "start_line": 30, "end_line": 31}],
        "missing": None, "source_sha256": "a" * 64, "method": "fixture-independent-definition",
    } for c in cases}
    audit = {"cases": len(cases), "with_context": len(cases), "missing_reasons": {},
             "isolation_available": True, "parser_probe_passed": True}
    timing = {"measurement": {"sha256": "c" * 64, "p90_seconds": 1., "max_seconds": 2.,
                              "median_prompt_tokens": 1000}, "rejected": []}
    monkeypatch.setattr(context, "retrieve_context", lambda *a, **k: (copy.deepcopy(retrieved), copy.deepcopy(audit)))
    monkeypatch.setattr(p2, "historical_timing", lambda _: copy.deepcopy(timing))
    plan = p2.make_plan(inputs, retrieved, audit, f["git"], 1.861, timing)
    assert not plan["blockers"]
    return f, inputs, cases, plan, retrieved, timing


def test_full_root_preflight_freeze_and_revalidation_without_model_loading(prepared_e2, monkeypatch):
    f, inputs, cases, plan, _, _ = prepared_e2
    before = _snapshot(f)
    assert p2.preflight(1.861) == 0
    stored = dso2.archive.read(p2.root() / "plan.json")
    assert stored == plan
    assert p2.verify_plan(stored, inputs) == cases
    assert p2.preflight(1.861) == 0
    assert len(stored["encodings"]) == len(cases) * 3
    for case in cases:
        jobs = {j["condition"]: j for j in stored["jobs"] if j["source_case_id"] == case["case_id"]}
        original = p2.case_for_job(case, jobs["original"], stored)
        relevant = p2.case_for_job(case, jobs["relevant"], stored)
        irrelevant = p2.case_for_job(case, jobs["irrelevant"], stored)
        assert original == case
        assert relevant["code"] == irrelevant["code"] == case["code"]
        assert relevant["context"].startswith(case["context"])
        assert irrelevant["context"].startswith(case["context"])
        assert stored["encodings"][jobs["relevant"]["case_id"]]["prompt_tokens"] == stored["encodings"][jobs["irrelevant"]["case_id"]]["prompt_tokens"]
    assert not (p2.root() / "budget.json").exists()
    assert all(path.read_bytes() == value for path, value in before.items())


@pytest.mark.parametrize("mutation", ["policy", "input", "token", "calibration", "git", "source", "timing", "hourly"])
def test_frozen_plan_rejects_changed_inputs_or_runtime_assumptions(prepared_e2, mutation):
    _, inputs, _, original, retrieved, timing = prepared_e2
    plan = copy.deepcopy(original)
    if mutation == "policy":
        plan["protocol"]["max_seconds"] += 1
    elif mutation == "input":
        plan["selection_sha256"] = "0" * 64
    elif mutation == "token":
        next(iter(plan["encodings"].values()))["input_ids"][0] += 1
    elif mutation == "calibration":
        plan["binding"]["bias"] += 1
    elif mutation == "git":
        plan["git"]["commit"] = "e" * 40
    elif mutation == "source":
        next(iter(retrieved.values()))["source_sha256"] = "0" * 64
    elif mutation == "timing":
        timing["measurement"]["sha256"] = "0" * 64
    elif mutation == "hourly":
        plan["hourly_usd"] = float("nan")
    with pytest.raises(ValueError):
        p2.verify_plan(plan, inputs)


def test_new_context_cannot_silently_replace_an_active_plan(prepared_e2):
    _, _, _, _, retrieved, _ = prepared_e2
    assert p2.preflight(1.861) == 0
    path = p2.root() / "plan.json"
    before = path.read_bytes()
    next(iter(retrieved.values()))["source_sha256"] = "0" * 64
    assert p2.preflight(1.861) == 2
    assert path.read_bytes() == before


def historical_to1_layout(fixture):
    """The two-field delta proven by the literal be9d6d2 golden fixture."""
    raw = json.loads(fixture["raw_path"].read_text())
    for row in raw["rows"]:
        del row["source"]
    del raw["summary"]["by_source"]
    put(fixture["raw_path"], raw)
    cal = json.loads(fixture["cal_path"].read_text())
    cal["scores"]["sha256"] = dso2.archive.digest(fixture["raw_path"])
    put(fixture["cal_path"], cal)


def test_actual_to1_pre_source_format_through_complete_p2_reference_path(original_e2):
    historical_to1_layout(original_e2)
    before = _snapshot(original_e2)
    inputs = p2.verified_inputs()
    layout = inputs["historical_score_provenance"]["score_writer_layout"]
    assert layout["layout"] == "to1-v1-pre-source" and not layout["source_recorded"]
    assert inputs["historical_score_provenance"]["evaluation_commit"] is None
    assert inputs["bias"] == original_e2["calibration"]["bias"]
    assert all(path.read_bytes() == value for path, value in before.items())


def test_legacy_scores_pass_all_preflight_and_resume_proofs(prepared_e2, capsys):
    f, *_ = prepared_e2
    historical_to1_layout(f)
    before = _snapshot(f)
    assert p2.preflight(1.861) == 0
    plan = dso2.archive.read(p2.root() / "plan.json")
    assert plan["historical_score_provenance"]["score_writer_layout"]["layout"] == "to1-v1-pre-source"
    assert p2.verify_plan(plan, p2.verified_inputs())
    assert p2.preflight(1.861, diagnostic_only=True) == 0
    assert all(path.read_bytes() == value for path, value in before.items())
    assert "Code-free diagnostic report:" in capsys.readouterr().out


def test_diagnostics_collect_multiple_independent_failures_without_private_leakage(prepared_e2, monkeypatch, capsys):
    from sentinel.eval.dso2_p2_preflight import collect, publish
    f, *_ = prepared_e2
    raw = json.loads(f["raw_path"].read_text())
    raw["rows"][0]["source"] = "PRIVATE-BOGUS-SOURCE"
    raw["summary"] = scores.summarize(raw["rows"])
    put(f["raw_path"], raw)
    cal = json.loads(f["cal_path"].read_text())
    cal["bias"] += 1
    put(f["cal_path"], cal)
    monkeypatch.setattr(p2, "historical_timing", lambda _: {"measurement": None, "rejected": []})
    before = _snapshot(f)
    plan, public, private = collect(1.861)
    assert plan is None and not public["ready"]
    assert public["evidence"]["historical_score_source"]["source_fields"]["conflicting"] == 1
    assert public["checks"]["score_semantics"]["status"] == "rejected"
    assert public["checks"]["calibration_consistency"]["status"] == "rejected"
    assert public["checks"]["two_hour_feasibility"]["status"] == "rejected"
    assert public["checks"]["context_token_matching"]["status"] == "verified"
    destination = publish(public, private)
    serialized = (destination / "shareable.json").read_text() + capsys.readouterr().out
    assert "PRIVATE-BOGUS-SOURCE" not in serialized
    for record in f["data"].verified_records.validation:
        assert record["record_id"] not in serialized and record["input"]["code"] not in serialized
    assert not (p2.root() / "plan.json").exists()
    assert not (p2.root() / "budget.json").exists()
    assert all(path.read_bytes() == value for path, value in before.items())
    assert all(path.stat().st_mode & 0o077 == 0 for path in (destination, *destination.iterdir()))


def test_diagnose_never_activates_or_replaces_a_plan(prepared_e2):
    old_error = p2.private_root() / "private-error.json"
    old_error.write_text('{"historical_error":"preserve this evidence"}\n')
    error_bytes = old_error.read_bytes()
    assert p2.main(["diagnose"]) == 0
    assert not (p2.root() / "plan.json").exists()
    assert not (p2.root() / "budget.json").exists()
    assert p2.main(["preflight"]) == 0
    path = p2.root() / "plan.json"
    before = path.read_bytes()
    assert p2.main(["diagnose"]) == 0
    assert path.read_bytes() == before
    assert old_error.read_bytes() == error_bytes


def test_identical_diagnostics_reuse_existing_bytes_and_changed_file_is_refused(prepared_e2):
    from sentinel.eval.dso2_p2_preflight import collect, publish
    _, public, private = collect(1.861)
    destination = publish(public, private)
    stats = {p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in destination.iterdir()}
    assert publish(public, private) == destination
    assert all((p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) == value for p, value in stats.items())
    path = destination / "shareable.json"
    path.write_text('{"tampered":true}\n')
    with pytest.raises(ValueError, match="existing P2 diagnostic"):
        publish(public, private)
    assert path.read_text() == '{"tampered":true}\n'


@pytest.mark.parametrize("error_type,status", [(FileNotFoundError, "missing"), (ModuleNotFoundError, "rejected")])
def test_failed_governance_blocks_context_reads_but_reports_tokenizer_failure(original_e2, monkeypatch, error_type, status):
    from sentinel.eval.dso2_p2_preflight import collect
    original_e2["garden"].approvals.clear()
    monkeypatch.setattr(context, "retrieve_context", lambda *a: pytest.fail("must not read source after governance rejection"))
    def missing(*a, **k):
        raise error_type("PRIVATE-TOKENIZER-PATH")
    monkeypatch.setattr(g1_compatibility, "load_tokenizer", missing)
    plan, public, private = collect(1.861)
    assert plan is None
    assert public["checks"]["governed_full_cohort"]["status"] == "rejected"
    assert public["checks"]["pinned_tokenizer"]["status"] == status
    assert public["checks"]["authorized_context"]["status"] == "blocked"
    assert "PRIVATE-TOKENIZER-PATH" not in json.dumps(public)
    assert "PRIVATE-TOKENIZER-PATH" in json.dumps(private)
