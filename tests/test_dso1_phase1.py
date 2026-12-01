"""DSO1 Phase 1 tooling (docs/DSO1_AUDIT.md § 8): learning-curve subset, seed-2 config, zero-shot probe cases,
thinking / sampling options, generated-run comparison and the GPU script. CPU only."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from sentinel.eval import dso1_audit as audit
from sentinel.eval.decision_scores import PROBE_SOURCE_KIND, analyze, probe_cases
from sentinel.train.config import ConfigError, load_train_config
from sentinel.train.data import advisory_kept

ROOT = Path(__file__).resolve().parents[1]
E2 = ROOT / "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml"


def write_config(tmp_path: Path, **data: Any) -> Path:
    document = yaml.safe_load(E2.read_text())
    document["data"].update(data)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


def test_train_fraction_is_validated_and_recorded_only_when_used(tmp_path: Path) -> None:
    full = load_train_config(E2)
    assert full.data.train_fraction == 1.0 and "train_fraction" not in full.as_dict()["data"]  # E2 records what it did
    half = load_train_config(write_config(tmp_path, train_fraction=0.5, subset_seed=7))
    assert half.as_dict()["data"]["train_fraction"] == 0.5 and half.as_dict()["data"]["subset_seed"] == 7
    for bad in ({"train_fraction": 0}, {"train_fraction": 1.5}, {"train_fraction": True}, {"subset_seed": 3}, {"train_fraction": 0.5, "subset_seed": "x"}):
        with pytest.raises(ConfigError):
            load_train_config(write_config(tmp_path, **bad))


def test_dso1_configs_change_one_variable_against_e2() -> None:
    base = yaml.safe_load(E2.read_text())
    expected = {"qlora_ornith15_9b_v6_dso1_seed2.yaml": {"training.seed"}, "qlora_ornith15_9b_v6_dso1_half_data.yaml": {"data.train_fraction", "data.subset_seed"}}
    for name, variables in expected.items():
        document = yaml.safe_load((ROOT / "configs/train" / name).read_text())
        changed = set()
        for section in set(base) | set(document):
            if isinstance(base.get(section), dict) and isinstance(document.get(section), dict):
                changed |= {f"{section}.{k}" for k in set(base[section]) | set(document[section]) if base[section].get(k) != document[section].get(k)}
            elif base.get(section) != document.get(section):
                changed.add(section)
        assert changed - {"run_name", "output_dir"} == variables, name
        config = load_train_config(ROOT / "configs/train" / name)
        assert config.run_name.startswith("qsa-qlora-ornith15-9b-v6-dso1-") and config.output_dir.name == config.run_name


def test_advisory_subsample_is_deterministic_and_close_to_the_fraction() -> None:
    ids = [f"GHSA-{i:04d}" for i in range(4000)]
    kept = [i for i in ids if advisory_kept(i, 0.5, 1234)]
    assert kept == [i for i in ids if advisory_kept(i, 0.5, 1234)]
    assert 0.46 < len(kept) / len(ids) < 0.54
    assert kept != [i for i in ids if advisory_kept(i, 0.5, 99)]
    assert all(advisory_kept(i, 1.0, 0) for i in ids[:50])


def test_a_subset_keeps_whole_advisories_and_never_touches_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentinel.train.data as train_data
    from sentinel.train.data import GovernanceError, load_training_data
    from tests.train_fixtures import GardenWorkdir, _records, approval_for, approved_registry

    monkeypatch.setattr(train_data, "load_registry", approved_registry)
    garden = GardenWorkdir()
    second = _records("example/second", "GHSA-8888-9999-aaaa", "train")
    garden.train += second
    garden.approvals.update({r["provenance"]["repository_key"]: approval_for(r) for r in second})
    try:
        garden.write()
        full = load_training_data(garden.config_path, approvals=garden.approvals, tasks=("detection", "patch"))
        again = load_training_data(garden.config_path, approvals=garden.approvals, tasks=("detection", "patch"), train_fraction=1.0)
        assert full.sha256 == again.sha256 and full.train_fraction == 1.0
        advisories = {r["provenance"]["advisory_id"] for r in garden.train}
        seed = next(s for s in range(500) if sum(advisory_kept(a, 0.5, s) for a in advisories) == 1)
        half = load_training_data(garden.config_path, approvals=garden.approvals, tasks=("detection", "patch"), train_fraction=0.5, subset_seed=seed)
        kept = next(a for a in advisories if advisory_kept(a, 0.5, seed))
        expected_ids = {r["record_id"] for r in garden.train if r["provenance"]["advisory_id"] == kept}
        assert {e["record_id"] for e in half.train} == expected_ids  # detection and patch examples of the kept advisory only
        assert half.validation == full.validation and half.sha256 != full.sha256
        assert (half.train_fraction, half.subset_seed) == (0.5, seed)
        assert set(half.pairs) - {r["record_id"] for r in garden.validation} <= expected_ids
        none = next(s for s in range(500) if not any(advisory_kept(a, 0.01, s) for a in advisories))
        with pytest.raises(GovernanceError, match="keeps no training record"):
            load_training_data(garden.config_path, approvals=garden.approvals, train_fraction=0.01, subset_seed=none)
    finally:
        garden.cleanup()


def test_probe_cases_are_train_or_validation_pairs_for_the_foundation_only() -> None:
    from sentinel.eval.io import validate_cases
    from tests.train_fixtures import _records

    records = _records("example/webapp", "GHSA-2222-3333-4444", "train") + _records("example/second", "GHSA-8888-9999-aaaa", "train")
    for r in records:
        r["evaluation_role"] = "training"
    cases = probe_cases(records, pairs=5, seed=1)
    pairs = {c["pair_id"] for c in cases}
    assert cases and len(cases) == 2 * len(pairs) and all(c["source_kind"] == PROBE_SOURCE_KIND for c in cases)
    assert {c["expected_decision"] for c in cases} == {"finding", "no_finding"}
    validate_cases(cases)
    one = probe_cases(records, pairs=1, seed=1)
    assert len(one) == 2 and one == probe_cases(records, pairs=1, seed=1)
    development = [{**r, "split": "development", "evaluation_role": "development"} for r in records]
    with pytest.raises(ValueError, match="train or validation"):
        probe_cases(development, pairs=1, seed=1)
    with pytest.raises(ValueError, match="train or validation"):
        probe_cases([{**records[0], "evaluation_role": "final_test"}], pairs=1, seed=1)


def _probe_file(tmp_path: Path) -> Path:
    from tests.train_fixtures import _records

    records = _records("example/webapp", "GHSA-2222-3333-4444", "train")
    path = tmp_path / "probe.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in probe_cases(records, pairs=1, seed=1)))
    return path


def test_no_adapter_is_ever_run_or_scored_on_probe_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from sentinel.eval import decision_scores, run_model

    probe = _probe_file(tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    with pytest.raises(SystemExit) as raised:
        run_model.main(["--model", "m/x", "--revision", "a" * 40, "--cases", str(probe), "--adapter", str(adapter), "--output", str(tmp_path / "o.json")])
    assert raised.value.code == 2 and "never an adapter" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="never an adapter"):
        decision_scores.main(["score", "--model", "m/x", "--revision", "a" * 40, "--cases", str(probe), "--adapter", str(adapter), "--output", str(tmp_path / "s.json")])


def test_thinking_and_sampling_settings_are_validated() -> None:
    from sentinel.eval.backends import GenerationSettings

    settings = GenerationSettings(enable_thinking=True, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=4096)
    assert settings.as_dict()["enable_thinking"] is True and "finding_logit_bias" not in settings.as_dict()
    with pytest.raises(ValueError, match="enable_thinking"):
        GenerationSettings(enable_thinking=True, finding_logit_bias=-0.5)
    with pytest.raises(ValueError, match="do_sample"):
        GenerationSettings(temperature=0.6)


def test_run_model_rejects_an_invalid_sampling_combination(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from sentinel.eval import run_model

    with pytest.raises(SystemExit) as raised:
        run_model.main(["--model", "m/x", "--revision", "a" * 40, "--cases", str(_probe_file(tmp_path)), "--temperature", "0.6", "--output", str(tmp_path / "o.json")])
    assert raised.value.code == 2 and "do_sample" in capsys.readouterr().err


ENVIRONMENT = {"gpu_name": "NVIDIA L40S", "cuda_version": "13.2", "kernel_implementations": {"causal_conv1d_fn": "causal_conv1d.x"}, "inference_cache_enabled": True, "cache_implementation": None}


def artifact(decisions: dict[str, str], expected: dict[str, str], environment: dict[str, Any] | None = ENVIRONMENT) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model": {"id": "ornith-ai/Ornith-1.5-9B", "revision": "a" * 40},
        "runtime": {"dtype": "bfloat16", "quantization": "none", "kv_cache": "auto", "package_versions": {"torch": "2.15.0", "transformers": "5.24.1"}},
        "predictions": [{"case_id": c, "expected_decision": expected[c], "prediction": {"decision": d}, "generated_tokens": 10} for c, d in decisions.items()],
    }
    if environment is not None:
        out["execution"] = {"environment": environment}
    return out


def test_generated_runs_of_different_or_unrecorded_environments_are_not_combined(tmp_path: Path) -> None:
    cases = [{"case_id": "v0", "pair_id": "p0", "expected_decision": "finding"}, {"case_id": "f0", "pair_id": "p0", "expected_decision": "no_finding"}]
    expected = {c["case_id"]: c["expected_decision"] for c in cases}
    decisions = {"v0": "finding", "f0": "no_finding"}
    (tmp_path / "new.json").write_text(json.dumps(artifact(decisions, expected)))
    (tmp_path / "legacy.json").write_text(json.dumps(artifact(decisions, expected, environment=None)))
    (tmp_path / "nocache.json").write_text(json.dumps(artifact(decisions, expected, environment={**ENVIRONMENT, "inference_cache_enabled": False})))
    with pytest.raises(ValueError, match="before checkpointed execution"):
        audit.runs_report(cases, {"A": tmp_path / "legacy.json", "B": tmp_path / "new.json"})
    with pytest.raises(ValueError, match="another environment"):
        audit.runs_report(cases, {"A": tmp_path / "nocache.json", "B": tmp_path / "new.json"})
    mixed = audit.runs_report(cases, {"A": tmp_path / "legacy.json", "B": tmp_path / "new.json"}, allow_mixed_environments=True)
    assert mixed["environment"].startswith("not checked")
    assert audit.runs_report(cases, {"A": tmp_path / "new.json", "B": tmp_path / "new.json"})["environment"] == "identical"


def test_generated_runs_are_compared_case_by_case_and_pair_by_pair(tmp_path: Path) -> None:
    cases = []
    for i in range(6):
        cases += [{"case_id": f"v{i}", "pair_id": f"p{i}", "expected_decision": "finding"}, {"case_id": f"f{i}", "pair_id": f"p{i}", "expected_decision": "no_finding"}]
    expected = {c["case_id"]: c["expected_decision"] for c in cases}
    # A flags every case (no pair discriminated); B clears four fixes and loses one vulnerable half
    a = {c: "finding" for c in expected}
    b = dict(a, f0="no_finding", f1="no_finding", f2="no_finding", f3="no_finding", v5="invalid")
    (tmp_path / "a.json").write_text(json.dumps(artifact(a, expected)))
    (tmp_path / "b.json").write_text(json.dumps(artifact(b, expected)))
    report = audit.runs_report(cases, {"A": tmp_path / "a.json", "B": tmp_path / "b.json"})
    ra, rb = report["runs"]["A"], report["runs"]["B"]
    assert ra["pairs"]["both_flagged"] == 6 and ra["balanced_accuracy"] == 0.5
    assert rb["pairs"]["discriminated"] == 4 and rb["invalid"] == 1 and rb["recall"]["value"] == pytest.approx(5 / 6, abs=1e-4)
    versus = report["comparisons"]["A->B"]
    assert versus["cases"] == {"a_only_correct": 1, "b_only_correct": 4, "mcnemar_exact_p": pytest.approx(0.375, abs=1e-3)}
    assert versus["pairs"]["b_only_discriminated"] == 4 and versus["pairs"]["a_only_discriminated"] == 0
    low, high = versus["balanced_accuracy_delta_bootstrap95"]
    assert low <= versus["balanced_accuracy_delta"] <= high
    (tmp_path / "c.json").write_text(json.dumps(artifact({"v0": "finding"}, expected)))
    with pytest.raises(ValueError, match="exactly these cases"):
        audit.runs_report(cases, {"A": tmp_path / "a.json", "C": tmp_path / "c.json"})


def test_plateau_can_start_later_or_earlier_than_step_180(tmp_path: Path) -> None:
    cases = [{"case_id": "v", "expected_decision": "finding", "pair_id": "p"}, {"case_id": "f", "expected_decision": "no_finding", "pair_id": "p"}]
    paths = []
    for step in (80, 100, 180):
        rows = [{"case_id": "v", "expected": "finding", "pair_id": "p", "decision": "finding", "logprob": {"finding": 1.0, "no_finding": 0.0, "abstain": -5.0}, "prefix_greedy": True, "greedy_in_decisions": True},
                {"case_id": "f", "expected": "no_finding", "pair_id": "p", "decision": "no_finding", "logprob": {"finding": -1.0, "no_finding": 0.0, "abstain": -5.0}, "prefix_greedy": True, "greedy_in_decisions": True}]
        path = tmp_path / f"run__step-{step:06d}.json"
        path.write_text(json.dumps({"model": {"adapter": {"path": f"runs/train/run/checkpoints/step-{step:06d}/adapter"}}, "rows": rows}))
        paths.append(path)
    assert analyze(paths, cases)["plateau"]["run"]["checkpoints"] == 1  # default: from step 180, as before
    assert analyze(paths, cases, plateau_from_step=90)["plateau"]["run"] == {**analyze(paths, cases, plateau_from_step=90)["plateau"]["run"], "from_step": 90, "checkpoints": 2}


def test_the_dso1_gpu_script_never_reads_test_sets_or_runs_an_adapter_on_probe_cases() -> None:
    env = {**os.environ, "DRY_RUN": "1"}
    printed = ""
    for stage in (["x0"], ["xf"], ["x2"], ["train", "seed2"], ["train", "half_data"], ["evaluate", "seed2"], ["evaluate", "half_data"]):
        result = subprocess.run(["bash", str(ROOT / "scripts/dso1_gpu.sh"), *stage], capture_output=True, text=True, env=env, check=True)
        printed += result.stderr
    assert "final_test" not in printed and "holdout" not in printed
    probe_runs = [line for line in printed.splitlines() if "probe-" in line and "run_model" in line]
    assert len(probe_runs) == 6 and not any("--adapter" in line for line in probe_runs)
    assert sum("--enable-thinking" in line for line in probe_runs) == 2
    assert "--plateau-from-step 90" in printed and "configs/train/qlora_ornith15_9b_v6_dso1_half_data.yaml" in printed
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(["bash", str(ROOT / "scripts/dso1_gpu.sh"), "final"], capture_output=True, text=True, env=env, check=True)


def test_unanswered_negatives_never_count_as_correct(tmp_path: Path) -> None:
    # review round 2 (PR #23): an invalid or abstained reply on a fix is not a true negative, and a pair whose fix
    # is unanswered is not discriminated (as in sentinel.eval.metrics)
    cases = [{"case_id": "v0", "pair_id": "p0", "expected_decision": "finding"}, {"case_id": "f0", "pair_id": "p0", "expected_decision": "no_finding"},
             {"case_id": "v1", "pair_id": "p1", "expected_decision": "finding"}, {"case_id": "f1", "pair_id": "p1", "expected_decision": "no_finding"}]
    expected = {c["case_id"]: c["expected_decision"] for c in cases}
    answered = {"v0": "finding", "f0": "no_finding", "v1": "finding", "f1": "no_finding"}
    unanswered = {"v0": "finding", "f0": "invalid", "v1": "finding", "f1": "abstain"}
    (tmp_path / "a.json").write_text(json.dumps(artifact(answered, expected)))
    (tmp_path / "u.json").write_text(json.dumps(artifact(unanswered, expected)))
    report = audit.runs_report(cases, {"A": tmp_path / "a.json", "U": tmp_path / "u.json"})
    u = report["runs"]["U"]
    assert u["balanced_accuracy"] == 0.5 and u["pairs"]["discriminated"] == 0 and u["pairs"]["fix_not_answered"] == 2
    assert report["runs"]["A"]["balanced_accuracy"] == 1.0
    versus = report["comparisons"]["A->U"]
    assert versus["cases"]["a_only_correct"] == 2 and versus["pairs"]["a_only_discriminated"] == 2
    assert versus["balanced_accuracy_delta"] == -0.5


def test_every_pair_of_generated_runs_is_compared(tmp_path: Path) -> None:
    # review round 3 (PR #23): B - C (thinking vs the sampling control) must be tested directly, not only via A
    cases = [{"case_id": "v0", "pair_id": "p0", "expected_decision": "finding"}, {"case_id": "f0", "pair_id": "p0", "expected_decision": "no_finding"}]
    expected = {c["case_id"]: c["expected_decision"] for c in cases}
    for name, decisions in (("a", {"v0": "finding", "f0": "finding"}), ("c", {"v0": "no_finding", "f0": "no_finding"}), ("b", {"v0": "finding", "f0": "no_finding"})):
        (tmp_path / f"{name}.json").write_text(json.dumps(artifact(decisions, expected)))
    report = audit.runs_report(cases, {"A": tmp_path / "a.json", "C": tmp_path / "c.json", "B": tmp_path / "b.json"})
    assert set(report["comparisons"]) == {"A->C", "A->B", "C->B"}
    assert report["comparisons"]["C->B"]["balanced_accuracy_delta"] == 0.5 and report["comparisons"]["C->B"]["pairs"]["b_only_discriminated"] == 1


def test_x2_preflight_is_bounded_and_never_touches_test_sets() -> None:
    env = {**os.environ, "DRY_RUN": "1"}
    printed = subprocess.run(["bash", str(ROOT / "scripts/dso1_gpu.sh"), "x2-preflight"], capture_output=True, text=True, env=env, check=True).stderr
    commands = [line for line in printed.splitlines() if "sentinel.eval.preflight" in line]
    assert len(commands) == 5 and all("probe-train.jsonl" in c and "--adapter" not in c for c in commands)
    assert sum("--case-limit 4" in c for c in commands) == 2
    assert sum("--paired-diagnostics" in c and "--thinking-probe" in c for c in commands) == 3
    assert sum("--reference-kernels" in c and "--fixed-prefix-only" in c for c in commands) == 2
    assert any("NVIDIA_TF32_OVERRIDE=0" in c and "--dtype float32" in c for c in commands)
    assert "cache-equivalence" in printed and "final_test" not in printed and "holdout" not in printed


def test_x2_preflight_reruns_every_check_and_fails_on_any_problem(tmp_path: Path) -> None:
    # review round 1 (PR #24): an earlier report (even a failed one) never stands in for a check
    import shutil

    (tmp_path / "scripts").mkdir()
    for name in ("dso1_gpu.sh", "to1_gpu.sh"):
        shutil.copy(ROOT / "scripts" / name, tmp_path / "scripts" / name)
    fake = tmp_path / "bin"
    fake.mkdir()
    log = tmp_path / "calls.log"
    # a stand-in python: probe-case export succeeds, the cache-equivalence check reports a problem (exit 1)
    (fake / "python").write_text(f"""#!/usr/bin/env bash
echo "$*" >> {log}
case "$*" in *cache-equivalence*) exit 1 ;; esac
for a in "$@"; do last=$a; done
case "$*" in *probe-cases*|*preflight*) touch "$last" ;; esac
exit 0
""")
    (fake / "python").chmod(0o755)
    preflight = tmp_path / "runs/eval/dso1/x2/preflight/v2"
    preflight.mkdir(parents=True)
    for name in ("perf-A.json", "perf-B.json", "cache-optimized-bf16.json", "cache-reference-bf16.json", "cache-reference-fp32.json"):
        (preflight / name).write_text('{"status": "ok"}')  # stale reports from an earlier invocation
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}
    result = subprocess.run(["bash", str(tmp_path / "scripts/dso1_gpu.sh"), "x2-preflight"], capture_output=True, text=True, env=env)
    calls = log.read_text()
    assert result.returncode == 1 and "do not start x2" in result.stderr
    assert calls.count("sentinel.eval.preflight perf") == 2 and calls.count("sentinel.eval.preflight cache-equivalence") == 3  # all five ran again


def test_x2_resumes_through_run_model_and_reports_only_after_all_variants() -> None:
    env = {**os.environ, "DRY_RUN": "1", "MAX_WALL_HOURS": "6"}
    printed = subprocess.run(["bash", str(ROOT / "scripts/dso1_gpu.sh"), "x2"], capture_output=True, text=True, env=env, check=True).stderr
    lines = printed.splitlines()
    runs = [i for i, line in enumerate(lines) if "sentinel.eval.run_model" in line]
    reports = [i for i, line in enumerate(lines) if "dso1_audit runs" in line]
    assert len(runs) == 6 and len(reports) == 2 and max(runs) < min(reports)
    order = [("think-sampled" if "--enable-thinking" in lines[i] else "nothink-sampled" if "--do-sample" in lines[i] else "nothink-greedy") for i in runs]
    assert order == ["nothink-greedy"] * 2 + ["nothink-sampled"] * 2 + ["think-sampled"] * 2  # long variant last
    assert all("--max-wall-hours 6" in lines[i] and "--progress-title" in lines[i] for i in runs)
    thinking = [lines[i] for i in runs if "--enable-thinking" in lines[i]]
    assert all("--max-new-tokens 4096" in t and "--temperature 0.6 --top-p 0.95 --top-k 20" in t for t in thinking)  # pre-registered, unchanged


def test_x2_legacy_moves_unfingerprinted_artifacts_and_keeps_new_ones(tmp_path: Path) -> None:
    import shutil

    (tmp_path / "scripts").mkdir()
    for name in ("dso1_gpu.sh", "to1_gpu.sh"):
        shutil.copy(ROOT / "scripts" / name, tmp_path / "scripts" / name)
    runs = tmp_path / "runs/eval/dso1/x2/runs"
    runs.mkdir(parents=True)
    (runs / "train-nothink-greedy.json").write_text(json.dumps({"predictions": []}))
    (runs / "train-nothink-sampled.json").write_text(json.dumps({"predictions": [], "execution": {"environment": {}}}))
    subprocess.run(["bash", str(tmp_path / "scripts/dso1_gpu.sh"), "x2-legacy"], capture_output=True, text=True, check=True)
    legacy = list((tmp_path / "runs/eval/dso1/x2").glob("legacy-*"))
    assert len(legacy) == 1 and (legacy[0] / "train-nothink-greedy.json").is_file() and (legacy[0] / "README.txt").is_file()
    assert not (runs / "train-nothink-greedy.json").exists() and (runs / "train-nothink-sampled.json").exists()


def test_generated_runs_of_different_code_are_not_combined(tmp_path: Path) -> None:
    # review round 3 (PR #24): the evaluation code is part of the environment a comparison requires to be equal
    cases = [{"case_id": "v0", "pair_id": "p0", "expected_decision": "finding"}, {"case_id": "f0", "pair_id": "p0", "expected_decision": "no_finding"}]
    expected = {c["case_id"]: c["expected_decision"] for c in cases}
    decisions = {"v0": "finding", "f0": "no_finding"}
    for name, commit in (("old", "a" * 40), ("new", "b" * 40)):
        a = artifact(decisions, expected)
        a["execution"]["code_states"] = [{"commit": commit, "dirty": False}]
        (tmp_path / f"{name}.json").write_text(json.dumps(a))
    with pytest.raises(ValueError, match="another environment"):
        audit.runs_report(cases, {"A": tmp_path / "old.json", "B": tmp_path / "new.json"})


def test_a_resumed_run_of_the_same_clean_code_is_compared_with_an_uninterrupted_one(tmp_path: Path) -> None:
    # review round 4 (PR #24): code_states has one entry per session; the signature compares the distinct states,
    # so a variant resumed at the same clean commit is not refused, while another commit or a dirty session is
    cases = [{"case_id": "v0", "pair_id": "p0", "expected_decision": "finding"}, {"case_id": "f0", "pair_id": "p0", "expected_decision": "no_finding"}]
    expected = {c["case_id"]: c["expected_decision"] for c in cases}
    decisions = {"v0": "finding", "f0": "no_finding"}
    clean = {"commit": "a" * 40, "dirty": False}
    for name, states in (
        ("whole", [clean]),
        ("resumed", [clean, dict(clean)]),
        ("dirty", [clean, {**clean, "dirty": True}]),
        ("other", [clean, {"commit": "b" * 40, "dirty": False}]),
    ):
        a = artifact(decisions, expected)
        a["execution"]["code_states"] = states
        (tmp_path / f"{name}.json").write_text(json.dumps(a))
    report = audit.runs_report(cases, {"A": tmp_path / "whole.json", "C": tmp_path / "resumed.json", "B": tmp_path / "whole.json"})
    assert report["environment"] == "identical"
    for name in ("dirty", "other"):
        with pytest.raises(ValueError, match="another environment"):
            audit.runs_report(cases, {"A": tmp_path / "whole.json", "B": tmp_path / f"{name}.json"})
