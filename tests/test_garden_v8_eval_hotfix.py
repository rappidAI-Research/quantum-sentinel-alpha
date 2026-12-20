"""Garden v8 evaluation hotfix: wrapper argument forwarding, historical backend initialization (E2 through
`g1_compare`, as the Q pipeline's `g0.inputs`), the seven registered arms, and approval, budget, resume and
provenance enforcement on the evaluation path. CPU only; no model is loaded."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.eval import garden_v8_eval as gv8
from sentinel.eval.io import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "scripts" / "garden_v8_aws.sh"


# --------------------------------------------------------------------------------------------
# 1. Bash wrapper argument forwarding
# --------------------------------------------------------------------------------------------
def _wrapper(tmp_path: Path, *argv: str) -> tuple[int, list[str], str]:
    record = tmp_path / "argv.json"
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\n{sys.executable} -c 'import json,sys; json.dump(sys.argv[1:], open(\"{record}\", \"w\"))' \"$@\"\n")
    fake.chmod(0o755)
    done = subprocess.run(["bash", str(SCRIPT), *argv], capture_output=True, text=True,
                          env={**os.environ, "GARDEN_V8_PYTHON": str(fake)}, timeout=60)
    return done.returncode, json.loads(record.read_text()) if record.is_file() else [], done.stderr


@pytest.mark.parametrize("arm", gv8.ARMS)
@pytest.mark.parametrize("cases", ["v8_validation", "ess"])
def test_eval_cases_forwards_the_arm_and_every_other_option(tmp_path, arm, cases):
    code, argv, _ = _wrapper(tmp_path, "eval-cases", "--arm", arm, "--cases", cases, "--max-hours", "2")
    assert code == 0
    assert argv == ["-B", "-m", "sentinel.eval.garden_v8_eval", "run", "--arm", arm, "--cases", cases, "--max-hours", "2"]


def test_eval_cases_without_an_arm_is_refused(tmp_path):
    code, argv, err = _wrapper(tmp_path, "eval-cases", "--cases", "ess")
    assert code == 2 and argv == [] and "--arm" in err


@pytest.mark.parametrize("argv, expected", [
    (("train", "--arm", "primary", "--max-hours", "9"),
     ["-B", "-m", "sentinel.train.garden_v8", "train", "--config", "configs/train/qlora_qwen35_9b_garden_v8_primary.yaml",
      "--max-hours", "9"]),
    (("plan", "--arm", "control"),
     ["-B", "-m", "sentinel.train.garden_v8", "plan", "--config", "configs/train/qlora_qwen35_9b_garden_v8_control.yaml"]),
    (("eval", "--stage", "v8"), ["-B", "-m", "sentinel.eval.q", "eval", "--stage", "v8"]),
    (("eval-check", "--arm", "qwen_q1_step346"),
     ["-B", "-m", "sentinel.eval.garden_v8_eval", "check", "--arm", "qwen_q1_step346"]),
    (("eval-check",), ["-B", "-m", "sentinel.eval.garden_v8_eval", "check"]),
])
def test_other_wrapper_commands_are_unchanged(tmp_path, argv, expected):
    code, recorded, _ = _wrapper(tmp_path, *argv)
    assert code == 0 and recorded == expected


# --------------------------------------------------------------------------------------------
# 2. Historical backend initialization
# --------------------------------------------------------------------------------------------
@pytest.fixture
def recorded(monkeypatch):
    """Stand-ins for everything that touches checkpoints, Garden data or a GPU; the call contracts are recorded."""
    from sentinel.eval import dso2, g1_compare, g1_compatibility, q
    from sentinel.eval import dso2_archive as archive

    calls: dict[str, list] = {"pinned": [], "q1": [], "backend": [], "guards": []}
    base = SimpleNamespace(name="garden-v6-legacy")
    monkeypatch.setattr(g1_compare, "load_data", lambda reviews, **kw: (calls["guards"].append(("load_data", reviews, kw)), base)[1])

    def pinned(seed, data, *, legacy=False, step=200):
        calls["pinned"].append((seed, data, legacy, step))
        return Path("/e2/step-000200/adapter"), {"weights_sha256": "e2" * 32, "config_sha256": "c" * 64}
    monkeypatch.setattr(g1_compare, "_pinned_checkpoint", pinned)
    monkeypatch.setattr(archive, "safe_path", lambda p: calls["guards"].append(("safe_path", str(p))) or p)
    monkeypatch.setattr(dso2, "guard_tree", lambda p: calls["guards"].append(("guard_tree", str(p))))
    monkeypatch.setattr(q, "q1_readiness", lambda: (None, "q1-data", None))

    def q1_checkpoint(cfg, data, step):
        calls["q1"].append((cfg.run_name, data, step))
        return Path(f"/q1/step-{step:06d}/adapter"), {"weights_sha256": f"{step:064d}", "checkpoint_step": step}
    monkeypatch.setattr(q, "q1_checkpoint", q1_checkpoint)
    monkeypatch.setattr(g1_compatibility, "load_tokenizer",
                        lambda *a, **kw: (None, {"stop_ids": [7], "e2_decision_token_ids": {"finding": 1}}))

    class Backend:
        def __init__(self, cfg, adapter, runtime, generation, proof, stops):
            self.cfg, self.adapter, self.loaded = cfg, adapter, False
            calls["backend"].append((cfg.model_id, cfg.revision, str(adapter), stops))

        def load(self):
            raise AssertionError("no model may be loaded in these tests")
    monkeypatch.setattr(q, "QBackend", Backend)
    return calls


def test_e2_backend_resolves_through_g1_compare_exactly_as_the_q_pipeline(recorded):
    from sentinel.eval import compare
    from sentinel.ess import ess1
    from sentinel.train.config import E2_CONFIG, load_train_config

    assert not hasattr(compare, "_pinned_checkpoint")  # the module the defective import named has no such contract
    backend, cfg, identity = ess1._backend("ornith_e2_step200")
    e2 = load_train_config(E2_CONFIG)
    assert cfg.sha256 == e2.sha256 and backend.adapter == Path("/e2/step-000200/adapter")
    assert recorded["pinned"] == [(1234, recorded["pinned"][0][1], True, 200)]  # g0.SEED, legacy E2 data, Step 200
    assert ("load_data", None, {"legacy": True}) in recorded["guards"]
    assert any(g[0] == "guard_tree" and g[1].endswith("checkpoints/step-000200") for g in recorded["guards"])
    assert identity["weights_sha256"] == "e2" * 32 and backend.label == "ESS-1 ornith_e2_step200"


@pytest.mark.parametrize("arm, step", [("qwen_q1_step200", 200), ("qwen_q1_step346", 346)])
def test_q1_backends_use_the_q_pipeline_checkpoint(recorded, arm, step):
    from sentinel.ess import ess1
    from sentinel.train.config import Q1_CONFIG, load_train_config

    backend, cfg, identity = ess1._backend(arm)
    assert cfg.sha256 == load_train_config(Q1_CONFIG).sha256
    assert recorded["q1"] == [(cfg.run_name, "q1-data", step)] and identity["checkpoint_step"] == step


def test_historical_loader_refuses_v8_arms(recorded):
    from sentinel.ess import ess1

    with pytest.raises(ValueError, match="not a historical arm"):
        ess1._backend("qwen_v8_primary")


def test_all_seven_registered_arms_resolve_to_their_own_checkpoint(recorded, monkeypatch):
    from sentinel.eval import q

    seen = []
    monkeypatch.setattr(gv8, "checkpoint", lambda name, step: (seen.append((name, step)),
                                                               (Path(f"/v8/{name}/{step}/adapter"), {"weights_sha256": f"{name}{step}"}))[1])
    assert len(gv8.ARMS) == 7 and set(q.STAGES["v8"]) | set(q.STAGES["v8-step200"]) == set(gv8.ARMS)
    identities = {}
    for arm in gv8.ARMS:
        instance, cfg, identity = gv8.backend(arm)
        identities[arm] = identity["weights_sha256"]
        expected_model = ("ornith", "qwen")[arm != "ornith_e2_step200"]
        assert cfg.model_id == load_model_id(expected_model) and not instance.loaded
    assert seen == [("primary", "final"), ("control", "final"), ("primary", 200), ("control", 200)]
    assert len(set(identities.values())) == 7  # no two arms share an adapter


def load_model_id(foundation):
    from sentinel.eval import q
    from sentinel.train.config import load_train_config

    return load_train_config(q.FOUNDATIONS[foundation]).model_id


def test_check_reports_identity_against_existing_artifacts(recorded, tmp_path, monkeypatch):
    monkeypatch.setattr(gv8, "ROOT", tmp_path)
    ok = tmp_path / "v8_validation" / "qwen_q1_step200"
    ok.mkdir(parents=True)
    _, cfg, identity = gv8.backend("qwen_q1_step200")
    ok.joinpath("run.json").write_text(json.dumps({"adapter_weights_sha256": identity["weights_sha256"],
                                                   "model_id": cfg.model_id, "revision": cfg.revision}))
    bad = tmp_path / "ess" / "qwen_q1_step346"
    bad.mkdir(parents=True)
    bad.joinpath("run.json").write_text(json.dumps({"adapter_weights_sha256": "0" * 64, "model_id": cfg.model_id,
                                                    "revision": cfg.revision}))
    monkeypatch.setattr(gv8, "load_inputs", _items)
    rows = "".join(json.dumps({"item_id": f"i{n}"}) + "\n" for n in range(3))
    ok.joinpath("A_isolated.jsonl").write_text(rows)
    ok.joinpath("B_context.jsonl").write_text(rows.split("\n")[0] + "\n")
    result = gv8.check(("qwen_q1_step200", "qwen_q1_step346", "ornith_e2_step200"))
    assert result["qwen_q1_step200"]["completion"]["v8_validation"] == {"A_isolated": "complete", "B_context": "1/3"}
    assert result["qwen_q1_step200"]["artifacts"] == {"v8_validation": "matches"}
    assert result["qwen_q1_step346"]["status"] == "artifact_identity_mismatch"
    assert result["ornith_e2_step200"]["status"] == "resolved"


def test_a_fresh_python_process_resolves_e2_without_the_import_defect():
    """The budgeted evaluation runs the arm in a child interpreter (an in-process patch never reaches it).
    Here the real, unpatched loader runs in a fresh process; on a host without the E2 checkpoint it may fail
    on missing data or checkpoints, but never on the old import."""
    code = ("from sentinel.ess import ess1\n"
            "try:\n    ess1._backend('ornith_e2_step200')\n"
            "except AttributeError as exc:\n    print('IMPORT_DEFECT', exc); raise SystemExit(3)\n"
            "except Exception as exc:\n    print('UNAVAILABLE', type(exc).__name__)\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=600,
                          env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    assert done.returncode == 0, done.stdout + done.stderr[-2000:]
    assert "IMPORT_DEFECT" not in done.stdout


# --------------------------------------------------------------------------------------------
# 3. Approval, budget, subprocess command, resume and provenance
# --------------------------------------------------------------------------------------------
def test_gpu_runs_require_their_approvals(monkeypatch):
    monkeypatch.delenv(gv8.APPROVAL, raising=False)
    with pytest.raises(SystemExit, match=gv8.APPROVAL):
        gv8.main(["run", "--arm", "ornith_e2_step200"])
    monkeypatch.setenv(gv8.APPROVAL, "1")
    monkeypatch.delenv("ESS1_GPU_APPROVED", raising=False)
    with pytest.raises(SystemExit, match="ESS1_GPU_APPROVED"):
        gv8.run("ornith_e2_step200", "ess")
    with pytest.raises(SystemExit, match="capped"):
        gv8.main(["run", "--arm", "ornith_e2_step200", "--max-hours", "99"])


def test_supervisor_launches_the_worker_with_the_arm_and_the_worker_needs_its_reservation(tmp_path, monkeypatch):
    from sentinel.eval import research_budget

    monkeypatch.setenv(gv8.APPROVAL, "1")
    monkeypatch.setattr(gv8, "ROOT", tmp_path)
    launched = {}

    class Ledger:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def run(self, command, stage, name):
            launched.update(command=command, stage=stage, name=name)
            return 0
    monkeypatch.setattr(research_budget, "locked_budget", lambda *a, **kw: Ledger())
    assert gv8.main(["run", "--arm", "ornith_e2_step200", "--cases", "ess", "--max-hours", "2"]) == 0
    assert launched["command"][1:] == ["-B", "-m", "sentinel.eval.garden_v8_eval", "_worker", "--arm", "ornith_e2_step200",
                                       "--cases", "ess", "--max-hours", "2.0", "--hourly-usd", str(gv8.HOURLY_USD)]
    assert launched["name"] == f"{gv8.VERSION}:ess:ornith_e2_step200" and launched["stage"] == "evaluation"
    # the worker refuses without the supervisor's active reservation, and runs with it
    worker = ["_worker", "--arm", "ornith_e2_step200", "--cases", "ess", "--max-hours", "2", "--seconds", "600",
              "--elapsed-before", "0"]
    with pytest.raises(SystemExit, match="budget reservation"):
        gv8.main(worker)
    ledger = tmp_path / "ledgers" / "ess-ornith_e2_step200"
    ledger.mkdir(parents=True)
    ledger.joinpath("budget.json").write_text(json.dumps({"active": {"name": launched["name"], "limit_seconds": 600.0}}))
    ran = []
    monkeypatch.setattr(gv8, "run", lambda arm, cases: ran.append((arm, cases)) or Path("x"))
    assert gv8.main(worker) == 0 and ran == [("ornith_e2_step200", "ess")]


def _items(condition):
    return [{"item_id": f"i{n}", "condition": condition, "language": "Python", "file": "a.py", "context": None,
             "code": "def f(x):\n    return x"} for n in range(3)]


def test_interrupted_case_run_resumes_without_duplicates_and_refuses_a_different_adapter(tmp_path, monkeypatch):
    from sentinel.eval import decision_scores as scores
    from sentinel.ess import ess1

    monkeypatch.setenv(ess1.APPROVAL, "1")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")

    class Scorer:
        ids = {"finding": 1, "no_finding": 2, "abstain": 3}

        def __init__(self, backend, **kw):
            pass

        def __call__(self, case):
            return {"logprob": {"finding": -0.1, "no_finding": -2.0, "abstain": -3.0}, "prefix_greedy": True}
    monkeypatch.setattr(scores, "HFDecisionScorer", Scorer)
    stop = {"after": 2, "n": 0}

    def factory(weights):
        def make(arm):
            def generate(messages):
                stop["n"] += 1
                interrupted = stop["after"] is not None and stop["n"] > stop["after"]
                return SimpleNamespace(text='{"decision": "no_finding", "evidence": "ok"}', interrupted=interrupted)
            backend = SimpleNamespace(load=lambda: None, generate=generate, generation=SimpleNamespace(max_new_tokens=512))
            return backend, SimpleNamespace(model_id="m", revision="r"), {"weights_sha256": weights}
        return make
    args = dict(out_root=tmp_path / "out", loader=_items, manifest=manifest, arms=gv8.ARMS)
    with pytest.raises(SystemExit, match="interrupted"):
        ess1.run_arm("ornith_e2_step200", ("A_isolated",), log=lambda _: None, backend_factory=factory("a" * 64), **args)
    stop.update(after=None)
    ess1.run_arm("ornith_e2_step200", ("A_isolated",), log=lambda _: None, backend_factory=factory("a" * 64), **args)
    rows = (tmp_path / "out" / "ornith_e2_step200" / "A_isolated.jsonl").read_text().splitlines()
    assert sorted(json.loads(r)["item_id"] for r in rows) == ["i0", "i1", "i2"]
    with pytest.raises(SystemExit, match="another configuration"):
        ess1.run_arm("ornith_e2_step200", ("A_isolated",), log=lambda _: None, backend_factory=factory("b" * 64), **args)
