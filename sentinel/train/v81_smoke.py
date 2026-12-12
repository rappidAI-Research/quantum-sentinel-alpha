"""Garden v8.1 GPU scratch smoke test for both foundations (separate approval GARDEN_V81_SMOKE_APPROVED=1).

Per foundation, with the real arm's configuration, trainer code path, kernels and data:

- **qwen**: `d1_qwen_v81_control_s1234`; **ornith**: `d2_ornith_v81_control_s1234`.
- **Scratch data:** the arm's first 32 matched training examples (2 optimizer steps of 16) and first 8 validation
  examples. They are re-bound with their own readiness and encoding digests, `binding.smoke = true` and
  `total_steps = 2`. A scratch checkpoint therefore can never be resumed into, evaluated as, or unseal for the real
  arm, and the real arm's directory is never touched (all output under runs/garden_v81/smoke/).
- **Run A (uninterrupted):** 2 steps, a checkpoint after each.
- **Run B (crash and resume):** the same in a worker that is killed with SIGKILL as soon as step 2 is logged (after
  its optimizer update, before its checkpoint). A new worker then resumes from the step-1 checkpoint to step 2.
- **Comparison:** run B's final adapter against run A's (maximum absolute tensor difference, exact match reported)
  and the step-2 loss.
- **Foundation record:** the loaded dtype of the gated-DeltaNet `A_log` and norm parameters (Qwen ships 48 of them in
  F32, Ornith in BF16), device placement and kernels as the trainer verified them.

One budget ledger covers the whole smoke (2 h total including reproduction); every worker runs under it. The trainer accepts
the smoke binding only with GARDEN_V81_SMOKE_APPROVED=1; GARDEN_V81_TRAIN_APPROVED does not unlock it, and the smoke
approval does not unlock real training.

    GARDEN_V81_SMOKE_APPROVED=1 python -m sentinel.train.v81_smoke run --foundation qwen
    GARDEN_V81_SMOKE_APPROVED=1 python -m sentinel.train.v81_smoke run --foundation ornith
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from sentinel.eval.io import PROJECT_ROOT

VERSION = "garden-v81-smoke-1"
APPROVAL = "GARDEN_V81_SMOKE_APPROVED"
ROOT = PROJECT_ROOT / "runs" / "garden_v81" / "smoke"
ARMS = {"qwen": "d1_qwen_v81_control_s1234", "ornith": "d2_ornith_v81_control_s1234"}
STEPS, EXAMPLES, VALIDATION = 2, 32, 8
CRASH_AT_STEP = 2
DEFAULT_HOURS, CEILING_HOURS, HOURLY_USD = 1.0, 1.5, 1.861
# One ledger for every smoke stage (both foundations and the evaluation reproduction): their combined wall time and
# estimated cost can never exceed this, however often the stages are started or resumed.
COMBINED_HOURS = 2.0
LEDGER = ROOT / "ledgers" / "combined"
ADAPTER_TOLERANCE = 1e-3  # max |difference| of resumed vs uninterrupted LoRA weights (bf16 kernels are not bitwise)
DTYPE_PATTERN = re.compile(r"(A_log|norm\.weight)$")


def require_approval() -> None:
    if os.environ.get(APPROVAL) != "1":
        raise SystemExit(f"the Garden v8.1 GPU smoke test needs {APPROVAL}=1 (separate approval)")


def is_smoke_dir(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def scratch_config(config: Any, run: str) -> Any:
    """The arm's configuration with 2 steps, a checkpoint per step and its own directory and digest."""
    training = replace(config.training, max_steps=STEPS, num_epochs=1, save_every_steps=1, eval_every_steps=STEPS,
                       keep_last_checkpoints=STEPS, logging_every_steps=1)
    digest = hashlib.sha256(json.dumps({"smoke": VERSION, "base_config_sha256": config.sha256, "run": run,
                                        "steps": STEPS}, sort_keys=True).encode()).hexdigest()
    return replace(config, training=training, output_dir=ROOT / config.data.garden_v8["arm"] / run, sha256=digest,
                   run_name=f"{config.run_name}-smoke-{run}")


def scratch_data(config: Any, tokenizer: Any) -> Any:
    """The real arm's bound data reduced to 2 steps and re-bound (own readiness, smoke flag)."""
    from sentinel.garden.supervision import canonical_sha256
    from sentinel.train import garden_v8
    from sentinel.train.data import encode_all, encoding_sha256

    data = garden_v8.load_arm(config, tokenizer)
    train, validation = data.train[:EXAMPLES], data.validation[:VALIDATION]
    if len(train) != EXAMPLES:
        raise ValueError("the arm has fewer training examples than the smoke test needs")
    max_len, eot = config.data.max_seq_len, config.data.end_of_turn
    encoded_train, dropped_train = encode_all(tokenizer, train, max_len, eot)
    encoded_validation, dropped_validation = encode_all(tokenizer, validation, max_len, eot)
    if dropped_train or dropped_validation:
        raise ValueError("a smoke example exceeds max_seq_len")
    digests = {"train": encoding_sha256(encoded_train), "validation": encoding_sha256(encoded_validation)}
    binding = {**data.garden_v8, "smoke": True, "smoke_version": VERSION, "total_steps": STEPS,
               "primary_total_steps": STEPS, "train_examples": len(train), "validation_examples": len(validation),
               "dropped_overlength": {"train": [], "validation": []}, "parent_readiness_sha256": data.readiness_sha256}
    return replace(data, train=train, validation=validation,
                   sha256=canonical_sha256({"train": train, "validation": validation}),
                   record_ids=tuple(r["record_id"] for r in train),
                   examples_by_task={"detection": {"train": len(train), "validation": len(validation)}},
                   readiness_sha256=canonical_sha256({"binding": binding, "encoding_digests": digests}),
                   encoding_digests=digests, garden_v8=binding)


def crash_logger(step: int = CRASH_AT_STEP, kill: Callable[[], None] | None = None) -> Callable[[str], None]:
    """A trainer log callback that hard-kills its own process when `step` is logged: after that step's optimizer
    update, before its checkpoint (no cleanup, no interrupt checkpoint), like a lost instance."""
    def log(message: str) -> None:
        print(message, flush=True)
        try:
            entry = json.loads(message)
        except ValueError:
            return
        if isinstance(entry, dict) and entry.get("step") == step and "loss" in entry:
            (kill or (lambda: os.kill(os.getpid(), signal.SIGKILL)))()
    return log


def recording_loader(sink: dict[str, Any]) -> Callable[[Any], tuple[Any, Any]]:
    """The trainer's own foundation loader, recording the loaded dtype of the gated-DeltaNet A_log/norm tensors."""
    from sentinel.train.trainer import load_foundation_model

    def load(config: Any) -> tuple[Any, Any]:
        model, tokenizer = load_foundation_model(config)
        dtypes: dict[str, int] = {}
        for name, parameter in model.named_parameters():
            if DTYPE_PATTERN.search(name) and "linear_attn" in name:
                key = str(parameter.dtype).removeprefix("torch.")
                dtypes[key] = dtypes.get(key, 0) + 1
        sink["linear_attention_dtypes"] = dtypes
        return model, tokenizer
    return load


def compare_state(a: Path, b: Path) -> dict[str, Any]:
    """Optimizer state of two checkpoints (trainer_state.pt): every tensor's maximum absolute difference."""
    import torch

    x = torch.load(a / "trainer_state.pt", weights_only=True)["optimizer"]["state"]
    y = torch.load(b / "trainer_state.pt", weights_only=True)["optimizer"]["state"]
    if not x or set(x) != set(y):
        return {"identical_keys": False, "max_abs_diff": None}
    worst = 0.0
    for k in x:
        if not x[k] or x[k].keys() != y[k].keys():
            return {"identical_keys": False, "max_abs_diff": None}
        for name, value in x[k].items():
            if hasattr(value, "float"):
                other = y[k][name]
                if value.shape != other.shape or value.dtype != other.dtype:
                    return {"identical_keys": False, "max_abs_diff": None}
                diff = float((value.float() - other.float()).abs().max())
                if not math.isfinite(diff):
                    raise ValueError("nonfinite optimizer state")
                worst = max(worst, diff)
            elif value != y[k][name]:
                return {"identical_keys": False, "max_abs_diff": None}
    return {"identical_keys": True, "parameters": len(x), "max_abs_diff": worst}


def compare_adapters(a: Path, b: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    x, y = load_file(str(a / "adapter_model.safetensors")), load_file(str(b / "adapter_model.safetensors"))
    if not x or set(x) != set(y):
        return {"identical_keys": False, "max_abs_diff": None, "exact": False}
    if any(x[k].shape != y[k].shape or x[k].dtype != y[k].dtype for k in x):
        return {"identical_keys": False, "max_abs_diff": None, "exact": False}
    diffs = [float((x[k].float() - y[k].float()).abs().max()) for k in sorted(x)]
    if not all(map(math.isfinite, diffs)):
        raise ValueError("nonfinite adapter")
    worst = max(diffs)
    return {"identical_keys": True, "tensors": len(diffs), "max_abs_diff": worst, "exact": worst == 0.0}


def worker(foundation: str, run: str, *, resume: bool, crash: bool, tokenizer_dir: Path | None = None) -> int:
    require_approval()
    from sentinel.train import garden_v8, trainer
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    base = load_train_config(GARDEN_V81_CONFIGS[ARMS[foundation]])
    tokenizer = garden_v8._tokenizer(base, tokenizer_dir)
    data = scratch_data(base, tokenizer)
    config = scratch_config(base, run)
    record: dict[str, Any] = {}
    result = trainer.train(config, data, resume=resume, model_loader=recording_loader(record), project_root=PROJECT_ROOT,
                           log=crash_logger() if crash else print)
    (config.output_dir / f"foundation-{'resume' if resume else 'start'}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"status": result.get("status"), "schedule": result.get("schedule")}))
    return 0 if result.get("status") == "completed" else 3


def runtime_reference_check(versions: dict[str, Any]) -> dict[str, Any]:
    """The run's package versions against the qualified host's frozen preflight reference (when one exists)."""
    from sentinel.train import v81_preflight

    if not v81_preflight.REFERENCE.is_file():
        return {"reference": None, "matches": None}
    reference = json.loads(v81_preflight.REFERENCE.read_text()).get("packages") or {}
    drift = {k: {"reference": reference[k], "run": versions.get(k)} for k in versions
             if k in reference and reference[k] != versions.get(k)}
    return {"reference": str(v81_preflight.REFERENCE), "matches": not drift, "drift": drift}


def report(foundation: str) -> dict[str, Any]:
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    arm = ARMS[foundation]
    pinned = load_train_config(GARDEN_V81_CONFIGS[arm]).revision
    a, b = ROOT / arm / "uninterrupted", ROOT / arm / "resumed"
    runs = {name: json.loads((d / "run.json").read_text()) for name, d in (("uninterrupted", a), ("resumed", b))}
    loss = {name: (r.get("state") or {}).get("history", [{}])[-1].get("loss") for name, r in runs.items()}
    foundation_record = json.loads((a / "foundation-start.json").read_text()) if (a / "foundation-start.json").is_file() else {}
    step = lambda d, n: d / "checkpoints" / f"step-{n:06d}"  # noqa: E731
    out = {"version": VERSION, "foundation": foundation, "arm": arm, "pinned_revision": pinned,
           "loaded_revisions": {name: (r.get("foundation") or {}).get("loaded_revision") for name, r in runs.items()},
           "status": {name: r.get("status") for name, r in runs.items()},
           "resumed_from": runs["resumed"].get("resumed_from"),
           "step1_adapter": compare_adapters(step(a, 1) / "adapter", step(b, 1) / "adapter"),
           "training_moved_weights": compare_adapters(step(a, 1) / "adapter", a / "adapter"),
           "adapter": compare_adapters(a / "adapter", b / "adapter"),
           "optimizer_state": compare_state(step(a, STEPS), step(b, STEPS)),
           "final_step_loss": loss, "foundation_record": foundation_record,
           "placement": runs["uninterrupted"].get("foundation"), "versions": runs["uninterrupted"].get("versions"),
           "runtime_reference": runtime_reference_check(runs["uninterrupted"].get("versions") or {})}
    checks = {
        "completed": all(s == "completed" for s in out["status"].values()),
        "pinned_revision": all(r == pinned for r in out["loaded_revisions"].values()),
        "resumed_from_step_1": str(out["resumed_from"] or "").endswith("step-000001"),
        "step_1_states_equal": out["step1_adapter"]["identical_keys"]
                               and (out["step1_adapter"]["max_abs_diff"] or 0.0) <= ADAPTER_TOLERANCE,
        "training_changed_the_adapter": (out["training_moved_weights"]["max_abs_diff"] or 0.0) > 0.0,
        "resumed_adapter_matches": out["adapter"]["identical_keys"] and out["adapter"]["max_abs_diff"] is not None
                                   and out["adapter"]["max_abs_diff"] <= ADAPTER_TOLERANCE,
        "optimizer_state_matches": out["optimizer_state"]["identical_keys"]
                                   and (out["optimizer_state"]["max_abs_diff"] or 0.0) <= ADAPTER_TOLERANCE,
        "runtime_matches_reference": out["runtime_reference"]["matches"] is not False,
    }
    out["checks"], out["passed"] = checks, all(checks.values())
    (ROOT / arm / "smoke_report.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    return out


def combined_budget(hourly_usd: float):
    from sentinel.eval.research_budget import locked_budget

    if not math.isfinite(hourly_usd) or hourly_usd <= 0:
        raise ValueError("invalid hourly rate")
    return locked_budget(LEDGER, COMBINED_HOURS * hourly_usd, hourly_usd, COMBINED_HOURS, 60)


def supervise(foundation: str, hours: float, hourly_usd: float, tokenizer_dir: Path | None = None) -> dict[str, Any]:
    """Run A, run B (killed, then resumed), then the comparison. Every stage runs under the one combined smoke ledger
    (COMBINED_HOURS across both foundations and the reproduction), and the sequence stops at the first failure."""
    require_approval()
    if not math.isfinite(hours) or not 0 < hours <= CEILING_HOURS:
        raise SystemExit(f"the smoke test is capped at {CEILING_HOURS:g} h")
    arm = ARMS[foundation]
    if (ROOT / arm).exists():
        raise SystemExit(f"{ROOT / arm} exists; move it aside (earlier smoke artifacts are never overwritten)")
    name = f"{VERSION}:{arm}"
    base = [sys.executable, "-B", "-m", "sentinel.train.v81_smoke", "_worker", "--foundation", foundation]
    if tokenizer_dir:
        base += ["--tokenizer-dir", str(tokenizer_dir)]
    codes: dict[str, int] = {}
    with combined_budget(hourly_usd) as ledger:
        ledger.limit_seconds = min(COMBINED_HOURS * 3600, ledger.elapsed() + hours * 3600)
        codes["uninterrupted"] = ledger.run(base + ["--run", "uninterrupted"], "smoke", name)
        if codes["uninterrupted"] != 0:
            raise SystemExit(f"run A failed (exit {codes['uninterrupted']}); the crash and resume stages were not started")
        codes["crash"] = ledger.run(base + ["--run", "resumed", "--crash"], "smoke", name)
        if codes["crash"] != -signal.SIGKILL:
            raise SystemExit(f"the crash worker did not die at step {CRASH_AT_STEP} (exit {codes['crash']}); "
                             "the resume stage was not started")
        codes["resume"] = ledger.run(base + ["--run", "resumed", "--resume"], "smoke", name)
        if codes["resume"] != 0:
            raise SystemExit(f"the resume worker failed (exit {codes['resume']})")
    return {"exit_codes": codes, **report(foundation)}


REPRO_ARM, REPRO_ITEMS, REPRO_TOLERANCE, REPRO_HOURS = "qwen_v8_control", 10, 0.05, 0.5


def _repro_reference(arm: str, items: int, condition: str):
    from sentinel.ess import ess1
    from sentinel.eval import garden_v8_eval as g
    from sentinel.train import v81_qualification as qualification

    directory = g.ROOT / "ess" / arm
    path = directory / f"{condition}.jsonl"
    if not path.is_file():
        raise SystemExit(f"no recorded ESS scores for {arm} ({path})")
    inputs = ess1.load_inputs(condition)
    rows = g._rows(directory, condition, {}, {i["item_id"] for i in inputs})
    if not rows or len(inputs) < items:
        raise SystemExit("incomplete ESS reproduction reference")
    return (inputs[:items], {r["item_id"]: r for r in rows}, json.loads((directory / "run.json").read_bytes()),
            {"run_sha256": qualification.sha256(directory / "run.json"), "scores_sha256": qualification.sha256(path),
             "inputs_manifest_sha256": qualification.sha256(ess1.DATA / "inputs_manifest.json"), "condition": condition})


def _compare_repro(chosen, recorded, actual):
    ids = [row["item_id"] for row in chosen]
    if set(actual) != set(ids):
        raise ValueError("the ESS reproduction examples differ")
    diffs = []
    for item in ids:
        got, want = actual[item], recorded[item]["logprob"]
        if (set(want) != {"finding", "no_finding", "abstain"} or set(want) != set(got)
                or not all(type(v) in (float, int) and math.isfinite(v) for v in (*want.values(), *got.values()))):
            raise ValueError("invalid decision scores")
        diffs.append(max(abs(got[k] - want[k]) for k in want))
    return diffs


def eval_repro(arm: str = REPRO_ARM, items: int = REPRO_ITEMS, condition: str = "B_context", *,
               resume_attempt: str | None = None) -> dict[str, Any]:
    """Score the original ESS B rows again on the qualified host."""
    require_approval()
    from sentinel.eval import decision_scores, garden_v8_eval as g
    from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
    from sentinel.train import v81_qualification as qualification

    proof = qualification.verify(resume_attempt)
    chosen, recorded, header, reference = _repro_reference(arm, items, condition)
    backend, cfg, identity = g.backend(arm)
    expected = {"arm": arm, "model_id": cfg.model_id, "revision": cfg.revision,
                "adapter_weights_sha256": identity["weights_sha256"], "prompt_sha256": prompt_sha256(PROMPT_VERSION),
                "inputs_manifest_sha256": reference["inputs_manifest_sha256"]}
    if any(header.get(k) != v for k, v in expected.items()):
        raise SystemExit("ESS reproduction identity mismatch")
    backend.load()
    scorer = decision_scores.HFDecisionScorer(backend, prompt_version=PROMPT_VERSION)
    if scorer.ids != header["decision_token_ids"]:
        raise ValueError("ESS reproduction decision tokens differ")
    actual = {item["item_id"]: scorer({"case_id": item["item_id"], **{k: item[k] for k in
                                      ("language", "file", "context", "code")}})["logprob"] for item in chosen}
    result = repro_verdict(arm, _compare_repro(chosen, recorded, actual), identity)
    return {**result, "qualification": proof, "reference": reference, "scores": actual,
            "checkpoint_step": identity["checkpoint_step"]}


def require_eval_repro() -> None:
    """Verify the qualified reproduction and its original inputs before ESS C/D GPU work."""
    from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
    from sentinel.train import trainer, v81_qualification as qualification
    from sentinel.train.config import GARDEN_V8_CONFIGS, load_train_config

    path = ROOT / "eval_repro/report.json"
    if not path.is_file():
        raise SystemExit("ESS C/D needs the qualified eval-repro report")
    result = json.loads(path.read_bytes())
    proof = result["qualification"]
    controlled = proof["controlled_ornith"]
    qualification.require(proof == qualification.verify(controlled["attempt"] if controlled is not None else None),
                          "evaluation reproduction qualification no longer matches")
    reservations = [row for row in qualification.ledger_attempts()
                    if row["stage"] == "smoke" and row["name"] == f"{VERSION}:eval-repro"]
    qualification.require(reservations and reservations[-1]["outcome"] == "exit 0"
                          and 0 < reservations[-1]["seconds"] <= reservations[-1]["limit_seconds"]
                          and result["reservation_sha256"] == qualification.json_sha256(
                              {k: v for k, v in reservations[-1].items() if k not in ("seconds", "outcome")}),
                          "evaluation reproduction is not bound to a successful combined smoke ledger attempt")
    chosen, recorded, header, reference = _repro_reference(REPRO_ARM, REPRO_ITEMS, "B_context")
    cfg = load_train_config(GARDEN_V8_CONFIGS["control"])
    run = json.loads((cfg.output_dir / "run.json").read_bytes())
    step = result["checkpoint_step"]
    qualification.require(type(step) is int and step > 0 and run["status"] == "completed"
                          and step == run["state"]["step"], "historical reproduction checkpoint is no longer the final one")
    checkpoint = cfg.output_dir / "checkpoints" / f"step-{step:06d}"
    trainer.verify_checkpoint_files(checkpoint)
    adapter = qualification.sha256(checkpoint / "adapter/adapter_model.safetensors")
    qualification.require(result["reference"] == reference and header["arm"] == REPRO_ARM
                          and header["model_id"] == cfg.model_id and header["revision"] == cfg.revision
                          and header["adapter_weights_sha256"] == adapter
                          and header["prompt_sha256"] == prompt_sha256(PROMPT_VERSION)
                          and header["inputs_manifest_sha256"] == reference["inputs_manifest_sha256"],
                          "historical ESS reference changed")
    recomputed = repro_verdict(REPRO_ARM, _compare_repro(chosen, recorded, result["scores"]), {"weights_sha256": adapter})
    qualification.require(recomputed["passed"] and all(result.get(k) == v for k, v in recomputed.items()),
                          "ESS evaluation reproduction failed the existing tolerance")


def repro_verdict(arm: str, diffs: list[float], identity: dict[str, Any] | None = None) -> dict[str, Any]:
    worst = max(diffs) if diffs else None
    return {"version": VERSION, "arm": arm, "items": len(diffs), "max_abs_logprob_diff": worst,
            "tolerance": REPRO_TOLERANCE, "passed": bool(diffs) and worst <= REPRO_TOLERANCE,
            "adapter_weights_sha256": (identity or {}).get("weights_sha256")}


def supervise_repro(hourly_usd: float, resume_attempt: str | None = None) -> dict[str, Any]:
    require_approval()
    out = ROOT / "eval_repro"
    if (out / "report.json").exists():
        raise SystemExit(f"{out / 'report.json'} exists; move it aside")
    from sentinel.train import v81_qualification as qualification

    qualification.verify(resume_attempt)
    if not (LEDGER / "budget.json").is_file():
        raise SystemExit("the original combined smoke ledger is required")
    name = f"{VERSION}:eval-repro"
    command = [sys.executable, "-B", "-m", "sentinel.train.v81_smoke", "_repro"]
    if resume_attempt is not None:
        command += ["--resume-attempt", resume_attempt]
    with combined_budget(hourly_usd) as ledger:
        code = ledger.run(command, "smoke", name)
    if code != 0 or not (out / "report.json").is_file():
        raise SystemExit(f"the evaluation reproduction did not complete (exit {code})")
    return json.loads((out / "report.json").read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.train.v81_smoke")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--foundation", choices=sorted(ARMS), required=True)
    r.add_argument("--max-hours", type=float, default=DEFAULT_HOURS)
    r.add_argument("--hourly-usd", type=float, default=HOURLY_USD)
    r.add_argument("--tokenizer-dir", type=Path)
    e = sub.add_parser("eval-repro", help=f"re-score {REPRO_ITEMS} recorded ESS items of {REPRO_ARM} on this host")
    e.add_argument("--hourly-usd", type=float, default=HOURLY_USD)
    e.add_argument("--resume-attempt", help="validated controlled Ornith run in the smoke directory")
    qualification = sub.add_parser("qualify", help="verify the existing foundation smoke evidence without running a model")
    qualification.add_argument("--resume-attempt")
    q = sub.add_parser("_repro")
    q.add_argument("--resume-attempt")
    q.add_argument("--seconds", type=float)
    q.add_argument("--elapsed-before", type=float)
    w = sub.add_parser("_worker")
    w.add_argument("--foundation", choices=sorted(ARMS), required=True)
    w.add_argument("--run", choices=("uninterrupted", "resumed"), required=True)
    w.add_argument("--resume", action="store_true")
    w.add_argument("--crash", action="store_true")
    w.add_argument("--tokenizer-dir", type=Path)
    w.add_argument("--seconds", type=float)
    w.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    if args.command == "run":
        from sentinel.train.v81_preflight import REFERENCE, run
        if not REFERENCE.is_file() or not run([ARMS[args.foundation]], gpu=True, smoke=True)["ready"]:
            raise SystemExit("smoke requires a successful GPU preflight with frozen runtime reference")
        result = supervise(args.foundation, args.max_hours, args.hourly_usd, args.tokenizer_dir)
        print(json.dumps(result, indent=1, sort_keys=True, default=str))
        return 0 if result["passed"] else 4
    if args.command == "qualify":
        from sentinel.train import v81_qualification
        print(json.dumps(v81_qualification.verify(args.resume_attempt), indent=1, sort_keys=True))
        return 0
    if args.command == "eval-repro":
        print(json.dumps(supervise_repro(args.hourly_usd, args.resume_attempt), indent=1, sort_keys=True))
        return 0
    if args.command == "_repro":
        budget = LEDGER / "budget.json"
        active = (json.loads(budget.read_text()) if budget.is_file() else {}).get("active") or {}
        if (args.seconds is None or active.get("stage") != "smoke" or active.get("name") != f"{VERSION}:eval-repro"
                or active.get("limit_seconds") != args.seconds):
            raise SystemExit("the reproduction worker runs only under its supervisor's budget reservation")
        signal.setitimer(signal.ITIMER_REAL, args.seconds)
        from sentinel.eval.research_budget import write_json
        from sentinel.train import v81_qualification as qualification

        result = eval_repro(resume_attempt=args.resume_attempt)
        result["reservation_sha256"] = qualification.json_sha256(active)
        path = ROOT / "eval_repro/report.json"
        if path.exists():
            raise SystemExit("the existing evaluation reproduction report must be preserved")
        write_json(path, result)
        return 0 if result["passed"] else 4
    budget = LEDGER / "budget.json"
    active = (json.loads(budget.read_text()) if budget.is_file() else {}).get("active") or {}
    if args.seconds is None or active.get("name") != f"{VERSION}:{ARMS[args.foundation]}" or active.get("limit_seconds") != args.seconds:
        raise SystemExit("the smoke worker runs only under its supervisor's budget reservation")
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    return worker(args.foundation, args.run, resume=args.resume, crash=args.crash, tokenizer_dir=args.tokenizer_dir)


if __name__ == "__main__":
    raise SystemExit(main())
