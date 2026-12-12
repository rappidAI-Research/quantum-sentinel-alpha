"""P2 immutable observations and a real interrupted worker with a CPU scorer.

No test here claims to validate L40S inference. The execution loop, checkpoint
format, supervised budget reservation and replay validators are the real ones.
"""
import copy
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

import sentinel.eval
from sentinel.eval import dso2_p2_runtime as runtime
from sentinel.eval.checkpoint import EvalCheckpoint, canonical_sha256
from sentinel.eval.decision_scores import DECISIONS, HFDecisionScorer
from sentinel.eval.execution import INCOMPLETE_EXIT_CODE
from sentinel.eval.prompt import PROMPT_VERSION, build_messages
from sentinel.eval.research_budget import ExperimentBudget, write_json
from sentinel.train.data import DECISION_PREFIX


class Tokenizer:
    def __call__(self, value, **kwargs):
        return {"input_ids": list(value.encode("utf-8"))}

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False and kwargs["add_generation_prompt"] is True
        return "\n".join(message["content"] for message in messages) + "\nassistant\n"


def encoded(tokenizer, case):
    rendered = tokenizer.apply_chat_template(build_messages(case, PROMPT_VERSION), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    prompt = tokenizer(rendered)["input_ids"]
    prefix = tokenizer(DECISION_PREFIX)["input_ids"]
    ids = prompt + prefix
    return {"input_ids": ids, "input_sha256": canonical_sha256(ids), "prompt_tokens": len(prompt), "prefix_tokens": len(prefix)}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    module = ModuleType("sentinel.eval.dso2_p2")
    policy = ModuleType("sentinel.eval.dso2_p2_protocol")
    policy.VERSION, policy.POLICY = "p2-runtime-fixture-v1", {"primary_step": 200}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, policy.__name__, policy)
    monkeypatch.setattr(sentinel.eval, "dso2_p2", module, raising=False)
    monkeypatch.setattr(sentinel.eval, "dso2_p2_protocol", policy, raising=False)
    folder = tmp_path / "p2"
    folder.mkdir(mode=0o700)
    cases = [{"case_id": f"case-{index}", "language": "python", "file": "example.py",
              "code": "def f(x):\n    return helper(x)\n", "context": "existing context",
              "expected_decision": "finding" if index % 2 else "no_finding", "source_kind": "calibration"}
             for index in range(10)]
    tokenizer = Tokenizer()
    identity = {"stop_ids": [248046, 248044], "sha256": "a" * 64}
    plan = {"git": {"commit": "d" * 40, "dirty": False}, "protocol": policy.POLICY,
            "tokens": {"identity": identity, "decision_token_ids": {decision: ord(decision[0]) for decision in DECISIONS}},
            "binding": {"model": {"revision": "e" * 40}}, "hourly_usd": 1.861,
            "timing": {"feasible_estimate": True}, "encodings": {}, "contexts": {}, "jobs": []}

    def case_for_job(case, job, frozen):
        extra = frozen["contexts"][case["case_id"]].get(job["condition"])
        return {**case, "context": case["context"] + ("\nadditional source\n" + extra if extra else "")}

    for case in cases:
        plan["contexts"][case["case_id"]] = {"relevant": "def helper(x):\n    return int(x)",
                                             "irrelevant": "def unrelated(x):\n    return len(x)"}
        for condition in ("original", "relevant", "irrelevant"):
            job = {"case_id": case["case_id"] + "/" + condition, "source_case_id": case["case_id"],
                   "condition": condition, "planned_missing": None}
            plan["jobs"].append(job)
            plan["encodings"][job["case_id"]] = encoded(tokenizer, case_for_job(case, job, plan))
    module.private_root = module.root = lambda: folder
    module.verified_inputs = lambda: "verified inputs"
    module.verify_plan = lambda supplied, inputs: cases if supplied == plan and inputs == "verified inputs" else (_ for _ in ()).throw(ValueError("plan changed"))
    module.case_for_job = case_for_job
    module.encode_job = lambda tok, case, job, frozen: encoded(tok, case_for_job(case, job, frozen))
    reports = []
    module.save_report = lambda frozen, rows, selected, inputs, reason: reports.append((copy.deepcopy(rows), reason))
    monkeypatch.setattr(runtime.g1_compatibility, "load_tokenizer", lambda *a, **k: (tokenizer, identity))
    monkeypatch.setattr(runtime.signal, "setitimer", lambda *a: None)
    monkeypatch.setattr(runtime, "release_backend", lambda _: None)
    write_json(folder / "plan.json", plan)
    (folder / "plan.json").chmod(0o600)
    monkeypatch.setenv("DSO2_P2_GPU_APPROVED", "1")
    return SimpleNamespace(module=module, policy=policy, folder=folder, plan=plan, cases=cases,
                           tokenizer=tokenizer, identity=identity, reports=reports)


def row_for(job, plan):
    encoding = plan["encodings"][job["case_id"]]
    return {**job, "missing": None, "logprob": {"finding": -2., "no_finding": -1., "abstain": -3.},
            **{key: encoding[key] for key in ("input_sha256", "prompt_tokens", "prefix_tokens")},
            "generated_tokens": 0, "prefix_greedy": True, "greedy_in_decisions": True,
            "greedy_token": "no_finding", "latency_seconds": 1.}


def reserve(fixture, elapsed=0, seconds=100):
    write_json(fixture.folder / "budget.json", {"version": 1, "hourly_usd": 1.861,
        "attempts": [{"stage": "pilot", "seconds": elapsed}] if elapsed else [],
        "active": {"stage": "pilot", "name": fixture.policy.VERSION, "limit_seconds": seconds, "started_unix": 0.}})
    return SimpleNamespace(seconds=seconds, elapsed_before=elapsed)


@pytest.mark.parametrize("mutation", ["negative", "nonfinite", "price", "missing_start", "wrong_name", "active_limit"])
def test_cpu_budget_inspection_rejects_bad_ledger_without_recovery(prepared, mutation):
    reserve(prepared, elapsed=12)
    path = prepared.folder / "budget.json"
    raw = path.read_bytes()
    ledger = json.loads(raw)
    if mutation == "negative":
        ledger["attempts"][0]["seconds"] = -1
    elif mutation == "nonfinite":
        ledger["attempts"][0]["seconds"] = float("nan")
    elif mutation == "price":
        ledger["hourly_usd"] = 2.0
    elif mutation == "missing_start":
        del ledger["active"]["started_unix"]
    elif mutation == "wrong_name":
        ledger["active"]["name"] = "other"
    else:
        ledger["active"]["limit_seconds"] = 7201
    with pytest.raises(ValueError):
        runtime.budget_state(ledger, 1.861)
    assert path.read_bytes() == raw


def test_cpu_budget_inspection_does_not_close_interrupted_reservation(prepared):
    reserve(prepared, elapsed=12)
    path = prepared.folder / "budget.json"
    raw = path.read_bytes()
    state = runtime.budget_state(json.loads(raw), 1.861)
    assert state == {"recorded_seconds": 12, "remaining_seconds_upper_bound": 7188,
                     "reservation_pending_recovery": True, "recovery_performed": False}
    assert path.read_bytes() == raw


@pytest.mark.parametrize("entry,value", [("source_case_id", "wrong"), ("condition", "wrong"),
    ("missing", "fabricated"), ("generated_tokens", 1), ("prompt_tokens", -1), ("prefix_tokens", False),
    ("input_sha256", "wrong"), ("prefix_greedy", None), ("greedy_token", "finding"),
    ("greedy_in_decisions", False), ("latency_seconds", float("nan"))])
def test_observation_identity_and_schema_rejected(prepared, entry, value):
    job = prepared.plan["jobs"][0]
    row = row_for(job, prepared.plan)
    row[entry] = value
    with pytest.raises(ValueError):
        runtime.validate_observation(row, job, prepared.plan)


def test_incomplete_nonfinite_and_planned_missing(prepared):
    job = prepared.plan["jobs"][0]
    row = row_for(job, prepared.plan)
    row["logprob"]["finding"] = float("nan")
    with pytest.raises(ValueError, match="log probabilities"):
        runtime.validate_observation(row, job, prepared.plan)
    row = row_for(job, prepared.plan)
    row.pop("greedy_token")
    with pytest.raises(ValueError, match="incomplete"):
        runtime.validate_observation(row, job, prepared.plan)
    missing_job = {**job, "planned_missing": "context_unavailable"}
    missing = runtime.missing_observation(missing_job)
    runtime.validate_observation(missing, missing_job, prepared.plan)
    missing["logprob"] = row_for(job, prepared.plan)["logprob"]
    with pytest.raises(ValueError):
        runtime.validate_observation(missing, missing_job, prepared.plan)


def test_approval_gate_precedes_artifact_and_model_access(monkeypatch):
    monkeypatch.delenv("DSO2_P2_GPU_APPROVED", raising=False)
    monkeypatch.setattr(runtime, "load_backend", lambda *a: pytest.fail("model access before approval"))
    with pytest.raises(ValueError, match="separate owner"):
        runtime.run()
    with pytest.raises(ValueError, match="separate owner"):
        runtime.worker(SimpleNamespace(seconds=10, elapsed_before=0))


@pytest.mark.parametrize("seconds,elapsed", [(7201, 0), (100, 7150), (float("nan"), 0), (100, -1), (None, 0), (True, 0)])
def test_worker_cumulative_budget_args_rejected(prepared, seconds, elapsed):
    with pytest.raises(ValueError, match="ceiling"):
        runtime.worker(SimpleNamespace(seconds=seconds, elapsed_before=elapsed))


def test_worker_requires_matching_active_reservation(prepared):
    args = reserve(prepared)
    ledger = json.loads((prepared.folder / "budget.json").read_text())
    ledger["active"]["name"] = "another experiment"
    write_json(prepared.folder / "budget.json", ledger)
    with pytest.raises(ValueError, match="supervisor"):
        runtime.worker(args)


def test_hard_budget_invalid_rate_and_first_eight_runtime_projection(prepared):
    jobs = prepared.plan["jobs"]
    rows = [row_for(job, prepared.plan) for job in jobs]
    assert runtime.stop_reason([], jobs, 10, 10) == "total_budget_exhausted"
    for row in rows[:2]:
        row["logprob"] = None
    assert runtime.stop_reason(rows[:20], jobs, 1, 1000) == "unexpected_missing_score_ceiling"
    rows = [row_for(job, prepared.plan) for job in jobs]
    for row in rows:
        row["latency_seconds"] = 20
    assert runtime.stop_reason(rows[:24], jobs, 40, 100) == "measured_runtime_infeasible"
    assert runtime.stop_reason(rows[:23], jobs, 40, 100) is None


def test_real_worker_interrupt_resume_and_existing_sources_unchanged(prepared, monkeypatch):
    sentinel = prepared.folder.parent / "historical-adapter.bin"
    sentinel.write_bytes(b"never modify")
    calls, loads = [], []
    should_interrupt = [True]

    def load(*_):
        loads.append(True)
        backend = SimpleNamespace(_tokenizer=prepared.tokenizer)

        def score(case):
            if should_interrupt[0] and len(calls) == 4:
                should_interrupt[0] = False
                raise InterruptedError("simulated operator interruption")
            calls.append((case["case_id"], case["context"]))
            return {"logprob": {"finding": -2., "no_finding": -1., "abstain": -3.},
                    "greedy_token": "no_finding", "prefix_greedy": True}
        return backend, score

    environment = {"verified_revision": "e" * 40, "loaded_dtype": "bfloat16", "adapter_verified": True,
                   "inference_cache_enabled": True, "gpu_name": "fixture, not GPU validation"}
    monkeypatch.setattr(runtime, "load_backend", load)
    monkeypatch.setattr(runtime, "execution_environment", lambda _: environment)
    assert runtime.worker(reserve(prepared)) == INCOMPLETE_EXIT_CODE
    assert len(runtime.read_observations(prepared.plan, prepared.cases)) == 4
    assert prepared.reports[-1][1] == "interrupted"
    # A torn last write is ignored by read-only replay; normal resume repairs it.
    path = prepared.folder / "observations.checkpoint/cases.jsonl"
    with path.open("ab") as stream:
        stream.write(b'{"case_id":"incomplete')
    before_replay = path.read_bytes()
    assert len(runtime.read_observations(prepared.plan, prepared.cases)) == 4
    assert path.read_bytes() == before_replay
    assert runtime.worker(reserve(prepared, elapsed=2, seconds=98)) == 0
    assert len(calls) == len(prepared.plan["jobs"]) and len(loads) == 2
    assert len(runtime.read_observations(prepared.plan, prepared.cases)) == len(calls)
    assert prepared.reports[-1][1] is None
    assert sentinel.read_bytes() == b"never modify"
    assert (prepared.folder / "plan.json").stat().st_mode & 0o077 == 0
    assert path.stat().st_mode & 0o077 == 0
    # Fully completed resume performs no further model load.
    assert runtime.worker(reserve(prepared, elapsed=4, seconds=96)) == 0
    assert len(loads) == 2


def test_replay_rejects_environment_and_plan_changes(prepared):
    checkpoint = EvalCheckpoint(prepared.folder / "observations.checkpoint")
    checkpoint.open({"p2_plan_sha256": canonical_sha256(prepared.plan)}, prepared.plan["jobs"], prepared.plan["git"])
    checkpoint.check_environment({"verified_revision": "e" * 40, "loaded_dtype": "float16",
                                  "adapter_verified": True, "inference_cache_enabled": True})
    checkpoint.append(0, row_for(prepared.plan["jobs"][0], prepared.plan))
    with pytest.raises(ValueError, match="environment"):
        runtime.read_observations(prepared.plan, prepared.cases)
    changed = copy.deepcopy(prepared.plan)
    changed["binding"]["model"]["revision"] = "f" * 40
    with pytest.raises(ValueError, match="frozen plan"):
        runtime.read_observations(changed, prepared.cases)


def test_nonfinite_score_stays_missing_not_repaired(prepared):
    job = prepared.plan["jobs"][0]
    scorer = lambda _: {"logprob": {"finding": float("nan"), "no_finding": -1., "abstain": -3.},
                        "greedy_token": "no_finding", "prefix_greedy": True}
    row = runtime.score_observation(SimpleNamespace(_tokenizer=prepared.tokenizer), scorer, prepared.cases[0], job, prepared.plan)
    assert row["logprob"] is None and row["missing"] == "nonfinite_decision"
    assert row["generated_tokens"] == 0 and not row["prefix_greedy"]


def test_existing_e2_teacher_forced_scorer_same_precision_boundary_all_conditions(prepared):
    torch = pytest.importorskip("torch")
    seen = []

    class Model:
        device = "cpu"

        def __call__(self, *, input_ids, use_cache):
            assert use_cache is False
            seen.append(input_ids[0].tolist())
            logits = torch.full((1, input_ids.shape[1], 256), -10., dtype=torch.bfloat16)
            logits[0, -1, ord("f")] = -1.
            logits[0, -1, ord("n")] = 2.
            logits[0, -1, ord("a")] = 0.
            return SimpleNamespace(logits=logits)

    backend = SimpleNamespace(_tokenizer=prepared.tokenizer, _model=Model(), generation=SimpleNamespace(enable_thinking=False))
    scorer = HFDecisionScorer(backend)
    rows = [runtime.score_observation(backend, scorer, prepared.cases[0], job, prepared.plan)
            for job in prepared.plan["jobs"][:3]]
    assert all(row["greedy_token"] == "no_finding" and row["generated_tokens"] == 0 for row in rows)
    assert all(row["logprob"] == rows[0]["logprob"] for row in rows)
    assert seen == [prepared.plan["encodings"][job["case_id"]]["input_ids"] for job in prepared.plan["jobs"][:3]]


def test_supervisor_recovers_report_without_model_reload(prepared, monkeypatch):
    def budget_run(self, command, stage, name):
        assert command[-2:] == ["sentinel.eval.dso2_p2", "_worker"]
        assert stage == "pilot" and name == prepared.policy.VERSION
        assert self.limit_seconds == runtime.CEILING_SECONDS
        assert self.pilot_limit_seconds == runtime.CEILING_SECONDS
        return INCOMPLETE_EXIT_CODE
    monkeypatch.setattr(ExperimentBudget, "run", budget_run)
    monkeypatch.setattr(runtime, "load_backend", lambda *a: pytest.fail("supervisor report loaded a model"))
    assert runtime.run() == INCOMPLETE_EXIT_CODE
    assert prepared.reports[-1] == ([], "supervisor_exit_75")


@pytest.mark.parametrize("hourly", [0, -1, True, float("nan"), float("inf"), "1.861"])
def test_invalid_frozen_pricing_rejected(hourly):
    with pytest.raises(ValueError, match="hourly rate"):
        runtime.checked_hourly({"hourly_usd": hourly})


def test_cpu_report_requires_no_gpu_approval_or_model_and_preserves_completion(prepared, monkeypatch):
    monkeypatch.delenv("DSO2_P2_GPU_APPROVED", raising=False)
    monkeypatch.setattr(runtime, "load_backend", lambda *a: pytest.fail("CPU report loaded a model"))
    assert runtime.report() == INCOMPLETE_EXIT_CODE
    assert prepared.reports[-1] == ([], "incomplete_cpu_replay")
    checkpoint = EvalCheckpoint(prepared.folder / "observations.checkpoint")
    checkpoint.open({"p2_plan_sha256": canonical_sha256(prepared.plan)}, prepared.plan["jobs"], prepared.plan["git"])
    checkpoint.check_environment({"verified_revision": "e" * 40, "loaded_dtype": "bfloat16",
                                  "adapter_verified": True, "inference_cache_enabled": True})
    for index, job in enumerate(prepared.plan["jobs"]):
        checkpoint.append(index, row_for(job, prepared.plan))
    before = checkpoint.cases_path.read_bytes()
    assert runtime.report() == 0
    assert prepared.reports[-1][1] is None
    assert checkpoint.cases_path.read_bytes() == before
