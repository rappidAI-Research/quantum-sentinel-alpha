"""P1 contracts, real governed archive formats, interrupted runs and isolation."""
import copy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.eval import dso2, dso2_p1 as p1, dso2_p1_protocol as protocol
from sentinel.eval import dso2_p1_backend as backend, dso2_p1_static as static
from sentinel.eval import g1_compare as compare, g1_compatibility, runner
from sentinel.eval._p1_static_worker import propose
from sentinel.eval.checkpoint import EvalCheckpoint, canonical_sha256
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE
from sentinel.eval.prompt import build_messages
from tests.test_dso2 import scientific_archive, verified, put
from tests.test_g1_pipeline import DecodeTokenizer


@pytest.fixture
def prepared(scientific_archive, monkeypatch):
    monkeypatch.setattr(p1, "git_state", lambda: {"commit": "d" * 40, "dirty": False})
    inputs = p1.verified_inputs()
    cases = protocol.select(inputs[2].cases)
    proposals = {c["case_id"]: {"ranges": ((1, 1),), "missing": None, "screen": "abstain", "method": "fixture"} for c in cases}
    plan = p1.make_plan(inputs, proposals, {"available": True, "policy_sha256": "a" * 64}, p1.git_state(), 1.861)
    put(p1.private_root() / "plan.json", plan)
    return inputs, json.loads(json.dumps(plan)), cases


def observation(job, logprob=None, missing=None):
    ranges = job["ranges"] or [{"start_line": 1, "end_line": 1}]
    ids = DecodeTokenizer()(protocol.stem(compare.contract.checked_regions(ranges, None)))["input_ids"]
    return {**job, "ranges": job["ranges"] or [{"start_line": 1, "end_line": 1}],
            "logprob": logprob or {"finding": -2., "no_finding": -1., "abstain": -3.},
            "missing": missing, "greedy_in_decisions": True,
            "prompt_tokens": 30, "region_prefix_tokens": len(ids),
            "region_prefix_token_ids": ids, "region_prefix_sha256": canonical_sha256(ids),
            "generated_tokens": len(ids)+1 if job["condition"] == "autonomous" else 1, "latency_seconds": 1.}


def test_historical_writer_v1_no_git_and_cli_source(scientific_archive, tmp_path):
    _, cohort, data, _, _, configs = scientific_archive
    original = json.loads(compare.reduced_reference_path(1234, "validation", 200).read_text())
    doc = copy.deepcopy(original)
    doc.pop("git")
    doc.pop("matched")
    cfg = configs["e2", 1234]
    path = tmp_path / f"{cfg.run_name}__step-000200.json"
    put(path, doc)
    result = dso2.history_scores(path, cohort, cfg, data)
    assert result["historical_provenance"] == {"format": "decision-scores-v1", "evaluation_commit": None, "evaluation_code_verified": False,
        "score_writer_layout": {"layout": "v1-source-recorded", "rows": len(cohort.cases),
            "source_fields": {"absent": 0, "null": 0, "matching": len(cohort.cases), "conflicting": 0, "unknown_case": 0},
            "summary_by_source_present": True, "source_recorded": True, "source_reconstructed": False}}
    assert result["rows"] == original["rows"]
    doc["git"] = {"dirty": True, "commit": "d" * 40}
    put(path, doc)
    with pytest.raises(ValueError):
        dso2.history_scores(path, cohort, cfg, data)
    doc.pop("git")
    doc["matched"] = original["matched"]
    put(path, doc)
    with pytest.raises(KeyError):
        dso2.history_scores(path, cohort, cfg, data)


def test_optional_history_rejection_is_visible_not_matched_veto(scientific_archive, monkeypatch, tmp_path):
    def historical(report, *args):
        report.attempt("history/old/missing_field", lambda: {}["missing"])
    monkeypatch.setattr(dso2, "historical", historical)
    assert dso2.main() == 0
    report = json.loads(next((tmp_path / "runs/eval/dso2").glob("diagnostic-*/shareable.json")).read_text())
    assert report["checks"]["history/old/missing_field"] == {"status": "rejected", "error_type": "KeyError"}
    assert report["matched_complete"]


def test_optional_history_collection_exception_is_contained(scientific_archive, monkeypatch):
    def broken(*args):
        raise ValueError("unsupported optional history format")
    monkeypatch.setattr(dso2, "historical", broken)
    report = dso2.collect()
    assert report.public["checks"]["history/collection"]["status"] == "rejected"
    assert len(p1.verified_inputs()[-1]) == 8


def test_freeze_governance_real_eight_formats_and_no_source_exports(prepared):
    inputs, plan, cases = prepared
    assert len(inputs[-1]) == 8
    assert p1.verify_plan(plan, inputs) == cases
    assert len(plan["jobs"]) == len(cases) * 20
    assert len({j["case_id"] for j in plan["jobs"]}) == len(plan["jobs"])
    raw = json.dumps(plan)
    assert all(c["code"] not in raw for c in cases)
    assert plan["protocol"]["primary_step"] == 200 and not plan["protocol"]["full_answer_checks"]


@pytest.mark.parametrize("field", ["binding", "git", "packages", "protocol", "case_ids", "jobs", "tokens", "timing", "static_analyzer_sha256"])
def test_changed_plan_rejected(prepared, field):
    inputs, plan, _ = prepared
    plan[field] = [] if field in ("case_ids", "jobs") else {}
    with pytest.raises((ValueError, KeyError, TypeError)):
        p1.verify_plan(plan, inputs)


def test_selection_order_independent_and_language_balanced():
    cases = []
    for language in ("python", "javascript", "typescript", "go"):
        for index in range(10):
            for label in ("finding", "no_finding"):
                cases.append({"case_id": f"{language}-{index}-{label}", "pair_id": f"{language}-{index}",
                              "expected_decision": label, "language": language, "source_kind": "calibration"})
        for index in range(5):
            cases.append({"case_id": f"{language}-abstain-{index}", "expected_decision": "abstain", "language": language, "source_kind": "calibration"})
    selected = protocol.select(cases)
    assert selected == protocol.select(list(reversed(cases)))
    assert len(selected) == 64 and len(compare.complete_pairs(selected)) == 24
    assert all(sum(c["language"] == lang for c in selected) == 16 for lang in ("python", "javascript", "typescript", "go"))
    bad = copy.deepcopy(cases)
    bad[0]["source_kind"] = "holdout"
    with pytest.raises(ValueError):
        protocol.select(bad)


@pytest.mark.parametrize("lines,oracle", [(1, ((1, 1),)), (5, ((1, 2), (3, 5))), (100, ((3, 5), (15, 20), (75, 76)))])
def test_random_regions_preserve_geometry_without_labels(lines, oracle):
    for draw in range(3):
        region = protocol.randomized("record", lines, "geometry_random", draw, oracle)
        compare.contract.checked_regions(compare.contract.region_objects(region), lines)
        assert [b-a for a,b in region] == [b-a for a,b in oracle]
        assert region == protocol.randomized("record", lines, "geometry_random", draw, oracle)
        blind = protocol.randomized("record", lines, "random", draw)
        assert len(blind) == 1 and blind[0][1] - blind[0][0] + 1 == math.ceil(lines/5)
    with pytest.raises(ValueError):
        protocol.randomized("bad", 1, "geometry_random", 0, ((1, 2),))


@pytest.mark.parametrize("language,source", [("python", "def check(x):\n    return eval(x)\n"),
    ("javascript", "function check(x) {\nreturn eval(x);\n}"), ("typescript", "function check(x: string) {\nreturn eval(x);\n}"),
    ("go", "func check(x string) {\nexec.Command(x)\n}")])
def test_static_only_visible_source_never_executes(language, source, tmp_path):
    result = propose({"code": source, "language": language})
    assert result["ranges"] and result["screen"] == "finding"
    malicious = f"__import__('pathlib').Path({str(tmp_path / 'pwn')!r}).write_text('executed')"
    propose({"code": malicious, "language": "python"})
    assert not (tmp_path / "pwn").exists()
    with pytest.raises(ValueError):
        propose({"code": source, "language": language, "cwe": "CWE-79"})


def test_static_comments_and_isolation_unavailable(monkeypatch):
    assert propose({"language": "javascript", "code": '// eval(x)\nconst text="eval(x)";'})["ranges"] is None
    def unavailable(self):
        raise static.IsolationUnavailable("no daemon; not permission to run on host")
    monkeypatch.setattr(static.ContainerExecutor, "preflight", unavailable)
    result, proof = static.proposals([{"case_id": "case", "code": "eval(x)", "language": "python"}])
    assert not proof["available"] and result["case"]["missing"] == "static_isolation_unavailable"


def test_cpu_preflight_and_gpu_gate(prepared, monkeypatch, capsys):
    inputs, plan, cases = prepared
    monkeypatch.setattr(p1.static, "proposals", lambda _: (plan["proposals"], plan["static_isolation"]))
    assert p1.preflight(1.861) == 0
    assert "no GPU work started" in capsys.readouterr().out
    monkeypatch.delenv("DSO2_P1_GPU_APPROVED", raising=False)
    monkeypatch.setattr(p1.PilotBackend, "load", lambda self: pytest.fail("GPU approval was bypassed"))
    assert p1.main(["run"]) == 2
    assert p1.main(["_worker", "--seconds", "100", "--elapsed-before", "0"]) == 2


def test_coverage_random_draw_denominators_uncertainty(prepared):
    inputs, plan, cases = prepared
    rows = [observation(j) for j in plan["jobs"]]
    meta = dso2.analysis.features(cases, inputs[0].verified_records.manifest)
    result = protocol.summarize(rows, plan["jobs"], cases, meta)
    random = result["conditions"]["200/random"]
    assert random["cases"] == len(cases) and random["scheduled_scores"] == len(cases)*3
    assert random["strict_ordering"] == 0 and random["ties"] == len(compare.complete_pairs(cases))
    for label, values in random["matrix_expected_counts_across_draws"].items():
        assert sum(values.values()) == pytest.approx(sum(c["expected_decision"] == label for c in cases))
    missing_job = next(j for j in plan["jobs"] if j["step"] == 200 and j["condition"] == "random")
    rows = [r for r in rows if r["case_id"] != missing_job["case_id"]]
    partial = protocol.summarize(rows, plan["jobs"], cases, meta)
    assert not partial["complete"] and partial["conditions"]["200/random"]["score_coverage"] < 1
    assert all(c["code"] not in json.dumps(partial) for c in cases)


def test_random_margin_average_is_not_draw_level_pseudoreplication(prepared):
    inputs, plan, cases = prepared
    labels = {c["case_id"]: c["expected_decision"] for c in cases}
    rows = [observation(j) for j in plan["jobs"]]
    for row in rows:
        finding = labels[row["source_case_id"]] == "finding"
        if row["condition"] == "oracle":
            row["logprob"] = {"finding": -.2 if finding else -3., "no_finding": -3. if finding else -.2, "abstain": -4.}
        elif row["condition"] == "geometry_random":
            row["logprob"] = {"finding": (-11. if row["draw"] == 2 else -1.) if finding else -2.,
                              "no_finding": (-1. if row["draw"] == 2 else -2.) if finding else -1., "abstain": -4.}
    meta = dso2.analysis.features(cases, inputs[0].verified_records.manifest)
    report = protocol.summarize(rows, plan["jobs"], cases, meta)
    assert report["conditions"]["200/oracle"]["strict_ordering"] == 1
    assert report["conditions"]["200/geometry_random"]["strict_ordering"] == 0
    assert report["conditions"]["200/geometry_random"]["recall"] == pytest.approx(2/3)
    assert report["contrasts"]["200/oracle-minus-geometry_random"]["ordering_difference"] == 1
    assert report["contrasts"]["200/oracle-minus-geometry_random"]["total_pairs"] == len(compare.complete_pairs(cases))


def test_budget_and_missing_score_stopping(prepared):
    _, plan, _ = prepared
    rows = [observation(j) for j in plan["jobs"]]
    assert p1.stop_reason(rows, plan["jobs"], 10, 10, 600) == "total_budget_exhausted"
    for row in rows[:2]:
        row["logprob"], row["missing"] = None, "missing_decision_logits"
    assert p1.stop_reason(rows[:20], plan["jobs"], 0, 10000, 600) == "unexpected_missing_score_ceiling"
    for row in rows:
        row["logprob"] = {"finding": -2., "no_finding": -1., "abstain": -3.}
        row["latency_seconds"] = 100
    first_step = [r for r in rows if r["step"] == 200]
    assert p1.stop_reason(first_step, plan["jobs"], 1, 100, 600) == "measured_runtime_infeasible"


@pytest.mark.parametrize("mutation", ["step", "source_case_id", "draw", "condition", "nan", "bounds", "missing", "tokens", "forced_region"])
def test_malformed_observations_fail_closed(prepared, mutation):
    _, plan, cases = prepared
    job = next(j for j in plan["jobs"] if j["condition"] == "oracle")
    case = next(c for c in cases if c["case_id"] == job["source_case_id"])
    row = observation(job)
    if mutation in ("step", "draw"):
        row[mutation] += 1
    elif mutation in ("source_case_id", "condition"):
        row[mutation] = "unknown"
    elif mutation == "nan":
        row["logprob"]["finding"] = float("nan")
    elif mutation in ("bounds", "forced_region"):
        row["ranges"] = [{"start_line": 9999, "end_line": 9999}]
    elif mutation == "tokens":
        row["generated_tokens"] = 2
    else:
        row["missing"] = "not allowed"
    with pytest.raises(ValueError):
        p1.validate_observation(row, job, case, plan)


def test_pinned_tokenizer_all_intervention_stems():
    if not os.environ.get("SENTINEL_FOUNDATION_DIR"):
        pytest.skip("pinned tokenizer cache unavailable; AWS CPU preflight must run this gate")
    tokenizer, identity = g1_compatibility.load_tokenizer(Path(os.environ["SENTINEL_FOUNDATION_DIR"]), offline=True)
    case = {"code": "def f(x):\n    return x\n", "language": "python", "file": "example.py", "context": ""}
    rendered = backend.prompt_text(tokenizer, build_messages(case, compare.contract.PROMPT_VERSION))
    for region in (((1, 1),), ((1, 2),), ((1, 1), (2, 2))):
        full, prompt, count = backend.forced_tokens(tokenizer, rendered, region, identity["e2_decision_token_ids"])
        assert len(full) == prompt + count and count > 0
    assert identity["stop_ids"] == [248046, 248044]


def test_scoring_common_generation_step_and_boundary_failures():
    torch = pytest.importorskip("torch")
    class Tokenizer(DecodeTokenizer):
        def __call__(self, value, *, return_tensors=None, **kwargs):
            ids = super().__call__(value, **kwargs)
            if return_tensors is None:
                return ids
            tensor = torch.tensor([ids["input_ids"]])
            return SimpleNamespace(to=lambda _: {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)})
    class Script(backend.PilotBackend):
        region_text = protocol.stem(((1, 1),))
        score_calls = 0
        def _generate_sequence(self, inputs, config, token_offset=0, *, stop_after=None, first_token_processor=None):
            ids = inputs["input_ids"]
            if stop_after:
                for token in self._tokenizer(self.region_text)["input_ids"][:config.max_new_tokens]:
                    ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
                    if bool(stop_after(ids, None)):
                        break
            else:
                assert config.max_new_tokens == 1
                self.score_calls += 1
                logits = torch.zeros(1, 256)
                logits[0, first_token_processor.decision_ids["finding"]] = 4.
                first_token_processor(ids, logits)
                ids = torch.cat((ids, logits.argmax(-1).reshape(1,1)), dim=1)
            return ids
    budget = compare.contract.GenerationBudget(192, 384, 8192)
    instance = Script("m", None, runner.RuntimeSettings(device="cpu"), runner.GenerationSettings(max_new_tokens=budget.total, region_first_budget=budget))
    instance._tokenizer, instance._model, instance._stop_ids = Tokenizer(), SimpleNamespace(device="cpu"), [2,1]
    instance._generation_config = SimpleNamespace(max_new_tokens=1)
    prefix = protocol.stem(((1,1),))
    instance.expected_decision_ids = compare.contract.decision_tokens(instance._tokenizer, prefix, instance._tokenizer(prefix)["input_ids"])
    messages = [{"role": "user", "content": "visible source only"}]
    auto = instance.score_region(messages, 3)
    forced = instance.score_region(messages, 3, ((1,1),))
    assert auto["logprob"] == forced["logprob"] and instance.score_calls == 2
    assert auto["generated_tokens"] == auto["region_prefix_tokens"] + 1
    assert forced["generated_tokens"] == 1
    instance.region_text = "x"*200
    bad = instance.score_region(messages, 3)
    assert bad["missing"] == "invalid_or_incomplete_region" and bad["logprob"] is None
    assert instance.score_calls == 2
    instance.region_text = protocol.stem(((99,99),))
    assert instance.score_region(messages, 3)["missing"] == "out_of_bounds_region"


def test_real_worker_interrupt_resume_environment_and_private_output(prepared, monkeypatch):
    import time
    inputs, plan, cases = prepared
    before = {path: path.read_bytes() for path in compare.PROJECT_ROOT.rglob("*") if path.is_file()}
    monkeypatch.setenv("DSO2_P1_GPU_APPROVED", "1")
    monkeypatch.setattr(p1.signal, "setitimer", lambda *args: None)
    monkeypatch.setattr(p1, "release_backend", lambda _: None)
    calls, loads = [], []
    fail = [True]
    class Fake:
        def __init__(self, *args, adapter):
            self.step = int(adapter.parent.name.removeprefix("step-"))
        def set_abort_check(self, fn):
            self.abort = fn
        def load(self):
            loads.append(self.step)
        def describe(self):
            return {"resolved_revision": plan["binding"]["model"]["revision"], "loaded_dtype": "bfloat16",
                    "adapter_verification": {"ok": True}, "gpu_name": "fixture", "cuda_version": "fixture",
                    "inference_cache": {"enabled": True, "cache_implementation": "native"}}
        def score_region(self, messages, lines, ranges):
            if len(calls) == 3 and fail[0]:
                fail[0] = False
                raise InterruptedError("simulated token interruption")
            calls.append(self.step)
            ids = DecodeTokenizer()(protocol.stem(ranges or ((1,1),)))["input_ids"]
            return {"ranges": compare.contract.region_objects(ranges or ((1,1),)),
                    "logprob": {"finding": -2., "no_finding": -1., "abstain": -3.}, "missing": None,
                    "greedy_in_decisions": True,
                    "prompt_tokens": len(DecodeTokenizer()(backend.prompt_text(DecodeTokenizer(), messages))["input_ids"]),
                    "region_prefix_tokens": len(ids),
                    "region_prefix_token_ids": ids, "region_prefix_sha256": canonical_sha256(ids),
                    "generated_tokens": len(ids)+1 if ranges is None else 1, "latency_seconds": 1.}
    monkeypatch.setattr(p1, "PilotBackend", Fake)
    ledger = {"version": 1, "hourly_usd": 1.861, "attempts": [],
              "active": {"stage": "pilot", "name": protocol.VERSION, "started_unix": time.time(), "limit_seconds": 9000}}
    put(p1.root() / "budget.json", ledger)
    args = SimpleNamespace(seconds=9000, elapsed_before=0)
    assert p1.worker(args) == INCOMPLETE_EXIT_CODE
    initial = p1.read_observations(plan, cases)
    assert len(initial) == 3
    # A torn final append is recovered by the existing checkpoint writer on resume.
    checkpoint = EvalCheckpoint(p1.root() / "observations.checkpoint")
    with checkpoint.cases_path.open("ab") as stream:
        stream.write(b'{"partial":')
    assert p1.worker(args) == 0
    records = p1.read_observations(plan, cases)
    assert len(records) == len(plan["jobs"]) == len(calls)
    assert loads == [200, 200, 340]
    assert records[:3] == initial
    report = json.loads((p1.root() / "shareable.json").read_text())
    assert report["complete"] and report["conditions"]["200/oracle"]["score_coverage"] == 1
    assert all(c["code"] not in json.dumps(report) and c["case_id"] not in json.dumps(report) for c in cases)
    assert all(path.read_bytes() == value for path, value in before.items())
    manifest = json.loads(checkpoint.manifest_path.read_text())
    manifest["environment"]["loaded_dtype"] = "float32"
    put(checkpoint.manifest_path, manifest)
    with pytest.raises(ValueError, match="environment"):
        p1.read_observations(plan, cases)


def test_hard_ceiling_persists_across_attempts(tmp_path):
    from sentinel.eval.research_budget import locked_budget, BudgetExhausted
    with locked_budget(tmp_path, 3*1.861, 1.861, 3, 180) as budget:
        active = {"stage": "pilot", "name": protocol.VERSION, "limit_seconds": 10800, "started_unix": 0}
        budget._finish(active, 10800, "watchdog")
    with locked_budget(tmp_path, 3*1.861, 1.861, 3, 180) as resumed:
        assert resumed.available("pilot") == 0
        with pytest.raises(BudgetExhausted):
            resumed.run(["must-never-launch"], "pilot", protocol.VERSION)


def test_real_container_static_worker():
    executor = static.ContainerExecutor()
    try:
        executor.preflight()
    except static.IsolationUnavailable as exc:
        pytest.skip(str(exc))
    result, proof = static.proposals([{"case_id": "case", "code": 'def f(x):\n    return eval(x)\n', "language": "python"}])
    assert proof["available"] and result["case"]["ranges"] == ((1,2),)
    assert result["case"]["screen"] == "finding"
