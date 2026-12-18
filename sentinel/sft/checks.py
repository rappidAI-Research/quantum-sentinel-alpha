"""Operator checks around a training run: `preflight` before it, `verify` after it.

    python -m sentinel.sft preflight CONFIG [--cpu]
    python -m sentinel.sft verify CONFIG

Both run every check and report all of them, each failure with what to do; neither trains, loads the model,
downloads anything or touches the budget. Statuses: ok; warn (read it, it does not block); blocked (an owner
decision is missing); fail (fix it first); skipped.

`preflight` covers the preconditions of `train`. Owner approvals are reported as present or missing, never set;
the governance checks run with the approvals assumed, so an engineering defect (a wrong exclusion file, kept rows
that differ from the audit) is told apart from a decision the owner has not taken yet. `--cpu` runs only the
host-independent checks and skips the GPU host's: it shows CPU readiness, not a qualified GPU host. Even a clean
preflight on the GPU host loads no weights onto the GPU; the run's own start (model load, full GPU placement,
optimized kernels, first steps) remains the final check.

`verify` checks a finished run's artifacts: run.json, every retained checkpoint (checksums and binding), the final
adapter (a standard PEFT LoRA adapter on the pinned base, which an 8-bit or NF4 base loads without custom code),
the final evaluation, the rendered report and the closed budget ledger.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Any, Callable

from sentinel.sft import checkpoint as ckpt
from sentinel.sft import gates
from sentinel.sft.config import SFTConfig
from sentinel.sft.dataset import Dataset, load_dataset
from sentinel.train.config import PROJECT_ROOT

VERSION = "sft-checks-1"
EXIT = {"ready": 0, "verified": 0, "blocked": 4, "fail": 1}


class _Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, status: str, detail: Any, action: str | None = None) -> None:
        self.items.append({"check": name, "status": status, "detail": detail, **({"action": action} if action else {})})

    def skip(self, names: tuple[str, ...], why: str) -> None:
        for name in names:
            self.add(name, "skipped", why)

    def verdict(self, good: str) -> str:
        statuses = {c["status"] for c in self.items}
        return "fail" if "fail" in statuses else "blocked" if "blocked" in statuses else good


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _data(config: SFTConfig, checks: _Checks, root: Path) -> Dataset | None:
    try:
        dataset = load_dataset(config, root)
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        checks.add("data", "fail", _error(exc),
                   f"materialize the export unchanged at {config.data.directory} (its files must hash to the "
                   f"manifest {config.data.manifest}); run `python -m sentinel.sft check-data {config.path}` for "
                   "the full report")
        return None
    checks.add("data", "ok", {"binding_sha256": dataset.binding_sha256, "train": len(dataset.train),
                              "validation": len(dataset.validation), "excluded_lines": len(dataset.excluded_lines),
                              **({"train_identity_by_task": dataset.task_identities} if dataset.task_identities else {})})
    return dataset


def _ledger(config: SFTConfig, checks: _Checks, *, finished: bool) -> None:
    from sentinel.sft.budget import summary

    directory = config.output_dir / "budget"
    path = directory / "budget.json"
    limit = round(config.budget.max_hours * 3600.0, 3)
    if not path.is_file():
        if finished:
            checks.add("budget", "fail", f"no ledger at {path}", "the run's budget record is missing; inspect the directory")
        else:
            checks.add("budget", "ok", f"no ledger yet: the configured {config.budget.max_hours:g} h apply")
        return
    from sentinel.sft.budget import VERSION as BUDGET_VERSION

    try:
        ledger = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(ledger, dict) or not {"limit_seconds", "spent_seconds", "extensions"} <= set(ledger):
            raise ValueError("not a budget ledger")
    except (OSError, ValueError) as exc:
        checks.add("budget", "fail", f"{path} is unreadable: {_error(exc)}",
                   "the ledger is never repaired silently: inspect it with the GPU host's records")
        return
    if ledger.get("version") != BUDGET_VERSION:
        checks.add("budget", "fail", {"ledger_version": ledger.get("version"), "expected": BUDGET_VERSION},
                   "this ledger was written by another budget version; `train` refuses it")
        return
    if ledger.get("configured_limit_seconds") != limit:
        checks.add("budget", "fail", {"ledger": ledger.get("configured_limit_seconds"), "configuration": limit},
                   "restore the configuration the run started with; a budget is raised only with budget-extend")
        return
    running = False
    if (directory / "budget.lock").is_file():
        with open(directory / "budget.lock") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lock, fcntl.LOCK_UN)
            except OSError:
                running = True
    if running:
        checks.add("budget", "fail", "an attempt of this run is running now (it holds the budget lock)",
                   "wait for it to end; never start a second attempt on the same directory")
    elif ledger.get("active"):
        checks.add("budget", "fail", {"unclosed_attempt": ledger["active"]},
                   f"an attempt died without closing its entry: take its duration from the GPU host's records, then "
                   f"`python -m sentinel.sft budget-recover {config.path} --charge-seconds S --note TEXT`")
    elif ledger["spent_seconds"] >= ledger["limit_seconds"] and not finished:
        checks.add("budget", "blocked", summary(ledger),
                   f"owner decision: `python -m sentinel.sft budget-extend {config.path} --add-hours H --note TEXT` "
                   "(or --new-total-hours T)")
    else:
        checks.add("budget", "ok", summary(ledger))


def preflight(config: SFTConfig, *, cpu: bool = False, environ: dict[str, str] | None = None,
              root: Path = PROJECT_ROOT, tokenizer_loader: Callable[[SFTConfig], tuple[Any, dict[str, str]]] | None = None,
              real: bool = True) -> dict[str, Any]:
    """Every precondition of `train` on this host (see the module docstring). The CLI's `train` always loads the
    pinned foundation, so `real` stays True there; tests pass False for `train(model_loader=...)` and replace the
    pinned tokenizer with `tokenizer_loader`."""
    from sentinel.sft.train import (READINESS_DIR, TrainingError, _check_readiness, _encode, _live,
                                    _prepare_directory, binding, load_pinned_tokenizer)
    from sentinel.train import v81_preflight

    env = os.environ if environ is None else environ
    checks = _Checks()
    checks.add("config", "ok", {"path": str(config.path), "sha256": config.sha256, "run_name": config.run_name,
                                "tasks": list(config.tasks), "foundation": f"{config.model.model_id}@{config.model.revision}"})
    if real and config.model.foundation_file is None:
        checks.add("foundation", "fail", "no pinned foundation file (model.foundation)",
                   "`train` loads the pinned foundation through its committed pin file (configs/model/*.yaml); "
                   "a configuration with only model_id and revision is for tests")
    dataset = _data(config, checks, root)

    governed = False
    if dataset is None:
        checks.skip(("governance", "approvals"), "needs the data")
    else:
        needed = gates.required_approvals(config, dataset, real_foundation=real)
        governed = gates.BINDING_APPROVAL in needed
        try:  # with every approval assumed: what remains is an engineering defect, never a missing decision
            checked = gates.authorize_training(config, dataset, real_foundation=real, environ=needed)
        except Exception as exc:  # noqa: BLE001
            checks.add("governance", "fail", _error(exc),
                       "an engineering defect, not a missing approval: the configuration, its exclusion file or the "
                       "export differ from what the governance pins (docs/SFT_PIPELINE.md, governed datasets)")
        else:
            quarantine = checked.get("quarantine") or {}
            checks.add("governance", "ok", {"governed_dataset": checked.get("governed_dataset"),
                                            **{k: v for k, v in quarantine.items() if k.startswith("remaining_")}})
        missing = sorted(k for k, v in needed.items() if env.get(k) != v)
        if missing:
            checks.add("approvals", "blocked", {"required": sorted(needed), "missing": missing},
                       "owner decision; preflight never sets approvals. The owner exports "
                       + ", ".join(f"{k}={needed[k]}" for k in missing))
        else:
            checks.add("approvals", "ok", sorted(needed) or "none needed")

    for name, result, action in (
            ("git", v81_preflight.check_git(root),
             "commit or stash the tracked changes: the foundation trains only from a clean committed checkout"),
            ("packages", v81_preflight.check_packages(),
             f"install the versions frozen in {v81_preflight.REFERENCE} (see detail.drift_from_reference)")):
        status = result["status"]
        if status == "fail" and not real:
            status = "warn"  # the synthetic path does not require them
        checks.add(name, status, result["detail"], action if result["status"] == "fail" else None)

    tokenizer = None
    if real or tokenizer_loader is not None:
        try:
            tokenizer, files = (tokenizer_loader or (lambda c: load_pinned_tokenizer(c, offline=True)))(config)
        except Exception as exc:  # noqa: BLE001
            checks.add("tokenizer", "fail", _error(exc),
                       f"prefetch the pinned tokenizer files on a host with network access: `python -m sentinel.sft "
                       f"plan {config.path} --online` (only the tokenizer files; their digests are checked against "
                       "the foundation pin)")
        else:
            checks.add("tokenizer", "ok", files)
    else:
        checks.skip(("tokenizer",), "a test model, not the pinned foundation")

    estimate = None
    if dataset is None or tokenizer is None:
        checks.skip(("readiness",), "needs the data and the tokenizer")
    else:
        record = READINESS_DIR / f"{config.run_name}.json"
        try:
            live = _live(config, dataset, _encode(tokenizer, dataset, config))
            committed = _check_readiness(config, dataset, live, governed)
        except Exception as exc:  # noqa: BLE001 - TrainingError, or an encoding error of a record
            checks.add("readiness", "fail", str(exc) if isinstance(exc, TrainingError) else _error(exc),
                       f"run `python -m sentinel.sft plan {config.path}` on this host and compare it with {record}: "
                       "encoding_sha256 or label_token_ids point at another tokenizer or data, config_sha256 or "
                       "schedule at another configuration. Never rewrite the committed record to match a host.")
        else:
            if committed is None:
                checks.add("readiness", "warn", "no committed CPU readiness record",
                           f"commit one with `python -m sentinel.sft plan {config.path} --write`")
            else:
                estimate = json.loads(Path(committed).read_text(encoding="utf-8")).get("estimate")
                checks.add("readiness", "ok", {"record": committed, "schedule": live["schedule"],
                                               "dropped_overlength": live["dropped_overlength"], "estimate": estimate})

    resumable = None
    if dataset is None:
        checks.skip(("output_directory",), "needs the data (the checkpoint binding includes it)")
    else:
        bound = binding(config, dataset)
        try:
            _prepare_directory(config, False, bound)
            checks.add("output_directory", "ok", f"fresh start in {config.output_dir}")
        except TrainingError as fresh:
            if "already holds checkpoints" not in str(fresh):
                checks.add("output_directory", "fail", str(fresh),
                           f"`python -m sentinel.sft verify {config.path}` if it is finished; a new run needs a new "
                           "run_name and output_dir")
            else:
                try:
                    latest = _prepare_directory(config, True, bound)
                    resumable = ckpt.verify(latest, bound).step
                    checks.add("output_directory", "ok", f"resumable from {latest.name}: train with --resume")
                except Exception as exc:  # noqa: BLE001
                    checks.add("output_directory", "fail", _error(exc),
                               "the latest checkpoint does not verify against this configuration and data; it is "
                               "never repaired: inspect it, or start a new run directory")
        except Exception as exc:  # noqa: BLE001 - e.g. an unreadable run.json
            checks.add("output_directory", "fail", _error(exc),
                       f"inspect {config.output_dir / 'run.json'}; run records are never repaired")
    _ledger(config, checks, finished=False)
    if estimate and checks.items[-1]["status"] == "ok" and resumable is None:  # a fresh start: the whole schedule
        path = config.output_dir / "budget" / "budget.json"
        ledger = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        remaining = (config.budget.max_hours if ledger is None
                     else (ledger["limit_seconds"] - ledger["spent_seconds"]) / 3600)
        if estimate["hours"] > remaining:
            checks.add("budget_estimate", "warn", {"estimate_hours": estimate["hours"], "remaining_hours": round(remaining, 2)},
                       "the CPU estimate exceeds the remaining budget; the run would stop at the limit (resumable)")

    host = ("gpu", "cuda_kernels", "bitsandbytes", "disk", "ram", "weights")
    if cpu:
        checks.skip(host, "--cpu: the GPU host's checks were not run")
    elif not real:
        checks.skip(host, "a test model, not the pinned foundation")
    else:
        _host(config, checks, root)

    verdict = checks.verdict("ready")
    statement = ("CPU checks only (--cpu): this shows CPU readiness; the GPU host is not checked or qualified."
                 if cpu else "Every checked precondition holds on this host. Nothing was loaded onto the GPU; the "
                 "run's start (model load, full GPU placement, optimized kernels) remains the final check."
                 if verdict == "ready" else "Not ready: see the checks marked fail or blocked.")
    return {"version": VERSION, "kind": "preflight", "scope": "cpu" if cpu else "host", "run_name": config.run_name,
            "config_sha256": config.sha256, "verdict": verdict, "statement": statement, "checks": checks.items}


def _host(config: SFTConfig, checks: _Checks, root: Path) -> None:
    from sentinel.train import v81_preflight

    gpu = v81_preflight.check_gpu()
    checks.add("gpu", gpu["status"], gpu["detail"], None if gpu["status"] == "ok" else
               f"a CUDA GPU with at least {v81_preflight.MIN_VRAM_GB:g} GB, visible to nvidia-smi, is required")
    kernels = v81_preflight.check_cuda_kernels()
    checks.add("cuda_kernels", kernels["status"], kernels["detail"], None if kernels["status"] == "ok" else
               "install the CUDA build of torch and the recurrent-layer kernels (flash-linear-attention, "
               "causal-conv1d) at the reference versions; without them the run falls back to the slow reference "
               "kernels, which `train` refuses")
    if config.model.quantization.mode == "none":
        checks.add("bitsandbytes", "skipped", "no quantization configured")
    else:
        try:
            import bitsandbytes

            checks.add("bitsandbytes", "ok", {"version": bitsandbytes.__version__})
        except Exception as exc:  # noqa: BLE001
            checks.add("bitsandbytes", "fail", _error(exc), "install bitsandbytes (NF4 quantization of the foundation)")
    disk = v81_preflight.check_disk("train", root)
    checks.add("disk", disk["status"], disk["detail"], None if disk["status"] == "ok" else
               "free disk space for the checkpoints, optimizer states and logs")
    ram = v81_preflight.check_ram()
    checks.add("ram", ram["status"], ram["detail"])
    checks.add(*_weights(config))


def _weights(config: SFTConfig) -> tuple[str, str, Any, str | None]:
    """The pinned foundation's files in the local Hugging Face cache (present and sized; their digests are
    verified when the model loads, `sentinel.hf_revision.verify_loaded_revision`)."""
    from huggingface_hub import try_to_load_from_cache

    from sentinel.hf_revision import pinned_digests

    m = config.model
    pinned = pinned_digests(m.model_id, m.revision) or {}
    action = (f"download the pinned revision once on this host: `huggingface-cli download {m.model_id} --revision "
              f"{m.revision}` (the digests are checked when the model loads)")
    if not pinned:
        return "weights", "fail", f"no committed file digests for {m.model_id}@{m.revision}", action
    missing, size = [], 0
    for name in pinned:
        path = try_to_load_from_cache(m.model_id, name, revision=m.revision)
        if isinstance(path, str) and Path(path).is_file():
            size += Path(path).stat().st_size
        else:
            missing.append(name)
    if missing:
        return "weights", "fail", {"missing": missing, "pinned_files": len(pinned)}, action
    return "weights", "ok", {"files": len(pinned), "gb": round(size / 1e9, 2)}, None


def verify(config: SFTConfig, *, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """The finished run's artifacts (see the module docstring)."""
    from sentinel.eval.backends import describe_adapter
    from sentinel.sft import report
    from sentinel.sft.train import READINESS_DIR, binding
    from sentinel.train.trainer import verify_checkpoint_files

    checks = _Checks()
    out = config.output_dir
    run_file = out / "run.json"
    try:
        run = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        run = None
        checks.add("run", "fail", _error(exc), f"no readable run.json in {out}")
    if run is not None:
        if run.get("status") == "completed":
            checks.add("run", "ok", {"status": "completed", "state": run.get("state")})
        else:
            checks.add("run", "fail", {"status": run.get("status"), "state": run.get("state"), "error": run.get("error")},
                       f"the run is not complete: `python -m sentinel.sft train {config.path} --resume` (after "
                       "budget-extend if it stopped at the budget)")
    dataset = _data(config, checks, root)
    bound = binding(config, dataset) if dataset is not None else None
    if run is not None and bound is not None:
        changed = sorted(k for k in set(bound) | set(run.get("binding") or {}) if (run.get("binding") or {}).get(k) != bound.get(k))
        checks.add("binding", "fail" if changed else "ok", {"differs": changed} if changed else bound,
                   "run.json was written for another configuration or data" if changed else None)
    else:
        checks.skip(("binding",), "needs run.json and the data")

    adapter = None
    if bound is None or run is None or run.get("status") != "completed":
        checks.skip(("checkpoints", "adapter"), "needs a completed run and the data")
    else:
        bad = []
        for path in ckpt.checkpoints(out):
            try:
                verify_checkpoint_files(path)
                ckpt.verify(path, bound)
            except Exception as exc:  # noqa: BLE001
                bad.append(f"{path.name}: {_error(exc)}")
        found = [p.name for p in ckpt.checkpoints(out)]
        checks.add("checkpoints", "fail" if bad else "ok", {"failed": bad} if bad else {"verified": found},
                   "a checkpoint differs from what was written; it is never repaired" if bad else None)
        try:
            adapter = ckpt.final_adapter(out, bound)
            described = describe_adapter(adapter, config.model.model_id, config.model.revision)
            peft = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
            extra = {k: peft.get(k) for k in ("modules_to_save", "trainable_token_indices") if peft.get(k)}
            if peft.get("peft_type") != "LORA" or extra:
                raise ValueError(f"not a plain LoRA adapter: peft_type {peft.get('peft_type')}, {extra}")
            checks.add("adapter", "ok", {"path": str(adapter), "weights_sha256": described["weights_sha256"],
                                         "base": f"{peft.get('base_model_name_or_path')}@{peft.get('revision')}",
                                         "rank": peft.get("r"), "target_modules": peft.get("target_modules"),
                                         "format": "plain PEFT LoRA (no saved modules or extra heads): loads onto "
                                                   "an 8-bit or NF4 base with PeftModel.from_pretrained"})
        except Exception as exc:  # noqa: BLE001
            checks.add("adapter", "fail", _error(exc), "the final adapter does not verify; it is never repaired")

    if run is None:
        checks.skip(("final_evaluation", "readiness", "report"), "needs run.json")
    else:
        step = (run.get("state") or {}).get("step")
        final = [e for e in run.get("evaluations") or [] if e.get("step") == step and "skipped" not in e]
        checks.add("final_evaluation", "ok" if final else "warn",
                   {k: final[-1].get(k) for k in ("step", "validation_loss", "roc_auc")} if final else
                   {"step": step, "evaluations": [e.get("step") for e in run.get("evaluations") or []]},
                   None if final else f"no evaluation of the final step: `python -m sentinel.sft evaluate "
                                      f"{config.path}` (needs {gates.EVAL_APPROVAL}=1)")
        record = READINESS_DIR / f"{config.run_name}.json"
        readiness = run.get("readiness") or {}
        if record.is_file():
            committed = json.loads(record.read_text(encoding="utf-8"))
            keys = ("config_sha256", "data_binding_sha256", "encoding_sha256", "label_token_ids", "schedule")
            differs = [k for k in keys if committed.get(k) != readiness.get(k)]
            checks.add("readiness", "fail" if differs else "ok", {"differs": differs} if differs else str(record),
                       f"the run did not train what {record} records" if differs else None)
        else:
            checks.add("readiness", "warn", f"no committed record {record}")
        report_file = out / "report.md"
        if not report_file.is_file():
            checks.add("report", "fail", f"missing {report_file}",
                       f"render it from run.json: `python -m sentinel.sft report {config.path}`")
        elif report_file.read_text(encoding="utf-8") != report.render(run):
            # run.json is the record and report.md only its rendering; an earlier renderer (e.g. the detection
            # run's) differs legitimately, so this is reported, and nothing historical is rewritten here
            checks.add("report", "warn", f"{report_file} differs from the current rendering of run.json (an earlier "
                       "renderer, or edited)", f"`python -m sentinel.sft report {config.path}` re-renders it; it "
                       "overwrites report.md, so keep the old file first if it was shared")
        else:
            checks.add("report", "ok", str(report_file))
    _ledger(config, checks, finished=True)
    verdict = checks.verdict("verified")
    return {"version": VERSION, "kind": "verify", "run_name": config.run_name, "config_sha256": config.sha256,
            "verdict": verdict, "statement": "The run's artifacts verify; this says nothing about model quality."
            if verdict == "verified" else "Not verified: see the checks marked fail.", "checks": checks.items}


def render(result: dict[str, Any]) -> str:
    """The human-readable lines of a preflight or verify result."""
    lines = [f"{result['kind']} {result['run_name']}: {result['verdict'].upper()}"]
    for c in result["checks"]:
        detail = c["detail"] if isinstance(c["detail"], str) else json.dumps(c["detail"], sort_keys=True)
        lines.append(f"  {c['status']:8} {c['check']:17} {detail[:160]}")
        if c.get("action"):
            lines.append(f"  {'':8} {'':17} -> {c['action']}")
    lines.append(result["statement"])
    return "\n".join(lines)
