"""Training execution: one conventional SFT loop.

Mean token loss over the assistant reply (the label's first token optionally weighted,
`training.decision_token_weight`, as E2), AdamW, cosine schedule with warmup, gradient accumulation
aligned to each epoch, gradient clipping, a deterministic per-epoch order (`sentinel.train.data.batches`).

Every attempt runs under the run's budget ledger, taken before run.json is touched; an evaluation starts only if
the remaining budget covers the previous one's duration (otherwise it is recorded as skipped). It writes `run.json` atomically at the start, at every
checkpoint and at the end, whatever the outcome. The loop stops:
- when the schedule is complete: final evaluation and checkpoint, status `completed`;
- when the budget is spent: checkpoint, status `stopped_budget`; resumable after the owner extends the ledger
  (`python -m sentinel.sft budget-extend`, recorded with a note; the configuration and its binding stay unchanged);
- on a non-finite loss or gradient norm: status `failed`, before the optimizer step, so no weight and no
  checkpoint ever holds that state (a non-finite validation score fails the run the same way);
- on an interruption or any error: status `interrupted` / `failed`; the last checkpoint stays valid.

Training the real foundation first passes CPU preconditions, before the budget, run.json or any GPU memory is
touched: a clean committed checkout, installed packages equal to the host's frozen runtime reference (when one
exists), the pinned tokenizer files and the committed CPU readiness. Loading then requires full GPU placement and
the optimized kernels (sentinel.sft.model).

Resuming verifies the last checkpoint's checksums and binding (configuration, data, model) before the model is
loaded, then continues where it stopped with the same order, schedule, optimizer and RNG state. On CPU this is
bit-exact (tested); on a GPU, non-deterministic kernels can make it numerically close rather than identical.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sentinel.sft import checkpoint as ckpt
from sentinel.sft import evaluate, gates
from sentinel.sft.budget import Budget
from sentinel.sft.config import SFTConfig
from sentinel.sft.dataset import Dataset, load_dataset
from sentinel.sft.model import ModelLoader, load_foundation, require_full_gpu, with_lora
from sentinel.train.config import PROJECT_ROOT

VERSION = "sft-train-1"
MAX_DROPPED_FRACTION = 0.01
READINESS_VERSION = "sft-readiness-1"
READINESS_DIR = PROJECT_ROOT / "data" / "sft"
# Runtime estimate on the AWS L40S, the basis of every committed Garden v8/v8.1 plan: 45 s per optimizer step
# of 16 examples at 4,096 tokens, scaled by the mean tokens per example (an estimate, not a measurement).
SECONDS_PER_STEP, REFERENCE_TOKENS = 45.0, 4096


class TrainingError(RuntimeError):
    pass


def binding(config: SFTConfig, dataset: Dataset) -> dict[str, Any]:
    return {"pipeline": VERSION, "config_sha256": config.sha256, "data_binding_sha256": dataset.binding_sha256,
            "model_id": config.model.model_id, "revision": config.model.revision}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _encode(tokenizer: Any, dataset: Dataset, config: SFTConfig) -> tuple[list, list, dict[str, list[str]]]:
    from sentinel.train.data import encode_all

    eot, limit = config.model.end_of_turn, config.data.max_seq_len
    train, dropped_train = _twins_dropped_together(
        *encode_all(tokenizer, [e.as_training_example() for e in dataset.train], limit, eot))
    validation, dropped_validation = _twins_dropped_together(
        *encode_all(tokenizer, [e.as_training_example() for e in dataset.validation], limit, eot))
    for split, kept, dropped in (("train", train, dropped_train), ("validation", validation, dropped_validation)):
        if len(dropped) > MAX_DROPPED_FRACTION * (len(kept) + len(dropped)):
            raise TrainingError(f"{split}: {len(dropped)} examples exceed {limit} tokens (more than 1 %)")
        if any(e.decision_index is None for e in kept if e.task == "detection"):
            raise TrainingError(f"{split}: a detection reply does not start with its label after the decision prefix")
    return train, validation, {"train": dropped_train, "validation": dropped_validation}


def _twins_dropped_together(kept: list, dropped: list[str]) -> tuple[list, list[str]]:
    """A semantic or patch example never trains without its detection twin (dataset.py): when the twin is dropped as
    overlong, the dependent example goes too, and counts as dropped."""
    from sentinel.sft.dataset import PATCH_SUFFIX, SEMANTIC_SUFFIX

    gone = set(dropped)
    suffix = {"semantic": SEMANTIC_SUFFIX, "patch": PATCH_SUFFIX}
    orphans = {e.record_id: e.task for e in kept
               if e.task in suffix and e.record_id.removesuffix(suffix[e.task]) in gone}
    if not orphans:
        return kept, dropped
    return ([e for e in kept if e.record_id not in orphans],
            dropped + [f"{task}:{rid}" for rid, task in sorted(orphans.items())])


def load_pinned_tokenizer(config: SFTConfig, *, offline: bool = True) -> tuple[Any, dict[str, str]]:
    """The foundation's tokenizer files at the pinned revision, each verified against the committed digests."""
    import hashlib

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from sentinel.hf_revision import TOKENIZER_FILES, pinned_digests

    m = config.model
    pinned = pinned_digests(m.model_id, m.revision) or {}
    directory = Path(snapshot_download(m.model_id, revision=m.revision, allow_patterns=list(TOKENIZER_FILES),
                                       local_files_only=offline))
    verified = {}
    for name in TOKENIZER_FILES:
        path = directory / name
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name not in pinned or pinned[name].sha256 != digest:
            raise TrainingError(f"{name} does not match the pinned foundation's digest")
        verified[name] = digest
    if "tokenizer.json" not in verified:
        raise TrainingError("the pinned tokenizer.json is missing")
    return AutoTokenizer.from_pretrained(str(directory), local_files_only=True), verified


def readiness(config: SFTConfig, dataset: Dataset, tokenizer: Any, tokenizer_files: dict[str, str]) -> dict[str, Any]:
    """CPU readiness of a run: data binding, tokenization, schedule and cost estimate. Committed under
    data/sft/<run_name>.json, it is what the GPU host must reproduce before training (see train)."""
    from sentinel.train.data import encoding_sha256

    train_examples, validation_examples, dropped = _encode(tokenizer, dataset, config)
    schedule = _schedule(len(train_examples), config)
    tokens = [len(e.input_ids) for e in train_examples]
    mean = sum(tokens) / len(tokens)
    seconds = schedule["total_steps"] * SECONDS_PER_STEP * mean / REFERENCE_TOKENS
    report = dataset.report
    multi = {}
    if isinstance(config.data.task, tuple):  # multi-task only, so a single-task record stays byte-identical
        multi = {"tasks": list(config.tasks), "composition": {
            task: {"train": sum(e.task == task for e in train_examples),
                   "validation": sum(e.task == task for e in validation_examples),
                   "train_mean_tokens": round(sum(len(e.input_ids) for e in train_examples if e.task == task)
                                              / max(1, sum(e.task == task for e in train_examples)), 1),
                   "supervised_mean": round(sum(sum(1 for x in e.labels if x != -100) for e in train_examples
                                                if e.task == task) / max(1, sum(e.task == task for e in train_examples)), 1)}
            for task in config.tasks}, "train_identity_by_task": dataset.task_identities}
    return {**multi,
        "version": READINESS_VERSION, "run_name": config.run_name, "config_sha256": config.sha256,
        "data_binding_sha256": dataset.binding_sha256, "train_identity_sha256": dataset.train_identity_sha256,
        "data": {k: report[k] for k in ("examples", "labels", "groups", "excluded_lines", "train_exact_repeats",
                                        "largest_train_group_share", "manifest_sha256", "exclusions_sha256")},
        "tokenizer_files_sha256": tokenizer_files,
        "encoding_sha256": {"train": encoding_sha256(train_examples), "validation": encoding_sha256(validation_examples)},
        "dropped_overlength": {k: len(v) for k, v in dropped.items()},
        "label_token_ids": evaluate.label_token_ids(train_examples + validation_examples, config.labels),
        "schedule": schedule,
        "tokens": {"train_mean": round(mean, 1), "train_max": max(tokens),
                   "supervised_mean": round(sum(sum(1 for x in e.labels if x != -100) for e in train_examples) / len(tokens), 1)},
        "estimate": {"basis": f"{SECONDS_PER_STEP:.0f} s per step of 16 examples at {REFERENCE_TOKENS} tokens, scaled by "
                              f"mean tokens per example; evaluation not included",
                     "hours": round(seconds / 3600, 2), "usd": round(seconds / 3600 * config.budget.hourly_usd, 2)},
    }


def _check_readiness(config: SFTConfig, dataset: Dataset, live: dict[str, Any], governed: bool) -> str | None:
    path = READINESS_DIR / f"{config.run_name}.json"
    if not path.is_file():
        if governed:
            raise TrainingError(f"a governed dataset trains only against its committed CPU readiness ({path})")
        return None
    committed = json.loads(path.read_text(encoding="utf-8"))
    keys = ("config_sha256", "data_binding_sha256", "encoding_sha256", "label_token_ids", "schedule",
            "dropped_overlength")
    differs = [k for k in keys if committed.get(k) != live.get(k)]
    if differs:
        raise TrainingError(f"this host differs from the committed CPU readiness in {', '.join(differs)}: run "
                            f"`python -m sentinel.sft plan {config.path}` here and compare it with {path} "
                            "(never rewrite the committed record to match a host)")
    return str(path)


def _schedule(n_train: int, config: SFTConfig) -> dict[str, int]:
    t = config.training
    micro = math.ceil(n_train / t.micro_batch_size)
    per_epoch = math.ceil(micro / t.gradient_accumulation_steps)
    total = per_epoch * t.num_epochs
    return {"micro_batches_per_epoch": micro, "steps_per_epoch": per_epoch,
            "total_steps": min(total, t.max_steps) if t.max_steps else total}


def _live(config: SFTConfig, dataset: Dataset, encoded: tuple[list, list, dict[str, list[str]]]) -> dict[str, Any]:
    """What a host derives from config, data and tokenizer; compared with the committed CPU readiness."""
    from sentinel.train.data import encoding_sha256

    train_examples, validation_examples, dropped = encoded
    return {"config_sha256": config.sha256, "data_binding_sha256": dataset.binding_sha256,
            "encoding_sha256": {"train": encoding_sha256(train_examples), "validation": encoding_sha256(validation_examples)},
            "label_token_ids": evaluate.label_token_ids(train_examples + validation_examples, config.labels),
            "schedule": _schedule(len(train_examples), config),
            "dropped_overlength": {k: len(v) for k, v in dropped.items()}}


def foundation_preconditions(config: SFTConfig, dataset: Dataset, governed: bool, root: Path = PROJECT_ROOT
                             ) -> dict[str, Any]:
    """CPU checks before the real foundation is trained; raises TrainingError on the first failure."""
    from sentinel.train import v81_preflight

    git = v81_preflight.check_git(root)
    if git["status"] != "ok":
        raise TrainingError(f"training the foundation needs a clean committed checkout: {git['detail']}; commit or "
                            "stash the tracked changes")
    packages = v81_preflight.check_packages()
    if packages["status"] == "fail":
        raise TrainingError(f"installed packages differ from the host's frozen runtime reference: "
                            f"{packages['detail'].get('drift_from_reference')}; install the versions in "
                            f"{v81_preflight.REFERENCE}")
    try:  # the host's HF_HUB_OFFLINE decides whether a missing snapshot may be fetched; the digests pin the files
        tokenizer, files = load_pinned_tokenizer(config, offline=False)
    except TrainingError:
        raise
    except Exception as exc:  # noqa: BLE001 - e.g. an empty cache on an offline host
        raise TrainingError(f"the pinned tokenizer files are not available ({type(exc).__name__}: {exc}); prefetch "
                            f"them with `python -m sentinel.sft plan CONFIG --online`") from exc
    encoded = _encode(tokenizer, dataset, config)
    live = _live(config, dataset, encoded)
    return {"git": git["detail"], "packages": packages, "tokenizer": tokenizer, "tokenizer_files_sha256": files,
            "encoded": encoded, "live": live, "committed_readiness": _check_readiness(config, dataset, live, governed)}


def _prepare_directory(config: SFTConfig, resume: bool, bound: dict[str, Any]) -> Path | None:
    """The checkpoint to resume from, or None for a fresh start. A directory whose earlier attempt ended before its
    first optimizer step (e.g. the model failed to load) starts again: there is nothing to resume and nothing to lose,
    its run.json goes into the attempt history, and the budget ledger keeps counting. A completed run, or one with
    checkpoints, is never restarted."""
    out = config.output_dir
    existing = ckpt.checkpoints(out)
    previous = json.loads((out / "run.json").read_text(encoding="utf-8")) if (out / "run.json").is_file() else None
    if resume:
        if not existing:
            raise TrainingError(f"--resume: no checkpoint in {out / 'checkpoints'}; start without --resume")
        state = ckpt.verify(existing[-1], bound)  # before any model is loaded
        run = json.loads((out / "run.json").read_text(encoding="utf-8")) if (out / "run.json").is_file() else {}
        if run.get("status") == "completed":
            raise TrainingError("the run is complete; nothing to resume")
        if state.step == 0:
            raise TrainingError("invalid checkpoint step")
        return existing[-1]
    if previous is not None and previous.get("status") == "completed":
        raise TrainingError(f"{out} holds a completed run")
    if existing:
        raise TrainingError(f"{out} already holds checkpoints; resume it or choose a new output directory")
    if previous is not None and (previous.get("state") or {}).get("step", 0) != 0:
        raise TrainingError(f"{out}: the earlier attempt reached step {previous['state']['step']} but its checkpoints "
                            "are gone; inspect it, or choose a new output directory")
    return None


def train(config: SFTConfig, *, resume: bool = False, model_loader: ModelLoader | None = None,
          environ: dict[str, str] | None = None, log: Callable[[str], None] = print,
          on_step: Callable[[ckpt.RunState], None] | None = None, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Run (or resume) the configured training. `model_loader` replaces the pinned foundation (tests only);
    `on_step` is called after every optimizer step (tests use it to interrupt a run)."""
    import torch
    from transformers import get_cosine_schedule_with_warmup

    from sentinel.train.data import batches
    from sentinel.train.trainer import (_to_tensors, _versions, accumulation_window, example_losses, git_state,
                                        seed_everything)

    dataset = load_dataset(config, root)
    real = model_loader is None
    approvals = gates.authorize_training(config, dataset, real_foundation=real, environ=environ)
    bound = binding(config, dataset)
    resume_from = _prepare_directory(config, resume, bound)
    governed = "governed_dataset" in approvals
    pre = foundation_preconditions(config, dataset, governed, root) if real else None
    out = config.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # the budget lock and ledger are checked before anything is written: a refused attempt leaves run.json as it was
    budget = Budget(out / "budget", config.budget.max_hours, config.budget.hourly_usd).__enter__()
    run: dict[str, Any] = {
        "version": VERSION, "status": "running", "run_name": config.run_name, "binding": bound,
        "started_at": datetime.now(timezone.utc).isoformat(), "resumed_from": str(resume_from) if resume_from else None,
        "config": config.as_dict(), "data": dataset.report, "approvals": approvals,
        "git": git_state(root), "versions": _versions(), "attempt_history": [],
    }
    previous = out / "run.json"
    if previous.is_file():  # a resume, or a restart after an attempt that never reached a checkpoint
        earlier = json.loads(previous.read_text(encoding="utf-8"))
        run["attempt_history"] = earlier.get("attempt_history", []) + [
            {k: earlier.get(k) for k in ("status", "started_at", "error", "git", "state")}]
    status, error, state = "failed", None, None
    try:
        try:
            _write_json(out / "run.json", run)
            t = config.training
            seed_everything(t.seed)
            if pre is not None:
                run["preconditions"] = {"git": pre["git"], "packages": pre["packages"],
                                        "tokenizer_files_sha256": pre["tokenizer_files_sha256"]}
            model, loaded_tokenizer, proof = (model_loader or load_foundation)(config)
            if pre is not None:  # full GPU placement and optimized kernels, or the budget is spent on a slow fallback
                proof = {**proof, **require_full_gpu(model)}
            run["foundation"] = {"model_id": config.model.model_id, "revision": config.model.revision, "proof": proof}
            if pre is not None:  # the verified pinned tokenizer; the loader's copy must agree on the special tokens
                tokenizer, encoded, live = pre["tokenizer"], pre["encoded"], pre["live"]
                eot = config.model.end_of_turn
                if ([loaded_tokenizer.convert_tokens_to_ids(eot), loaded_tokenizer.pad_token_id, loaded_tokenizer.eos_token_id]
                        != [tokenizer.convert_tokens_to_ids(eot), tokenizer.pad_token_id, tokenizer.eos_token_id]):
                    raise TrainingError("the loaded tokenizer differs from the verified pinned tokenizer")
                committed = pre["committed_readiness"]
            else:
                tokenizer, encoded = loaded_tokenizer, _encode(loaded_tokenizer, dataset, config)
                live = _live(config, dataset, encoded)
                committed = _check_readiness(config, dataset, live, governed)
            train_examples, validation_examples, dropped = encoded
            run["data"]["dropped_overlength"] = dropped
            token_ids = live["label_token_ids"]
            run["readiness"] = {**live, "committed": committed}
            groups = {e.record_id: e.group for e in dataset.train + dataset.validation}
            model, targets = with_lora(model, config)
            named = model.peft_config["default"].base_model_name_or_path
            if named != config.model.model_id:  # the adapter must name its base model (evaluation checks it)
                raise TrainingError(f"the loaded model is named {named!r}, the configuration {config.model.model_id!r}")
            run["composition"] = {task: {"train": sum(e.task == task for e in train_examples),
                                         "validation": sum(e.task == task for e in validation_examples)}
                                  for task in sorted({e.task for e in train_examples + validation_examples})}
            run["lora"] = {"target_modules": len(targets),
                           "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
            schedule = _schedule(len(train_examples), config)
            run["schedule"] = schedule
            total = schedule["total_steps"]
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                          lr=t.learning_rate, weight_decay=t.weight_decay)
            scheduler = get_cosine_schedule_with_warmup(optimizer, int(total * t.warmup_ratio), total)
            state = ckpt.load(model, optimizer, scheduler, resume_from, bound) if resume_from else ckpt.RunState()
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            saved_step = state.step if resume_from else None

            eval_seconds = 0.0  # duration of the last evaluation: one is started only if the budget still covers it

            def evaluation() -> None:
                nonlocal eval_seconds
                if budget.remaining() <= eval_seconds:
                    state.evaluations.append({"step": state.step, "skipped": "budget"})
                    log(json.dumps({"step": state.step, "evaluation": "skipped: budget"}))
                    return
                begun = time.monotonic()
                result = {"step": state.step, **evaluate.validation(model, validation_examples, groups, token_ids,
                                                                     pad_id, t.micro_batch_size, config)}
                state.evaluations.append(result)
                eval_seconds = time.monotonic() - begun
                log(json.dumps({k: result[k] for k in ("step", "validation_loss", "roc_auc")}))

            def checkpoint() -> None:
                nonlocal saved_step
                if saved_step != state.step:
                    ckpt.save(model, optimizer, scheduler, state, out, t.keep_last_checkpoints, bound)
                    saved_step = state.step
                run["state"] = {"step": state.step, "epoch": state.epoch}
                run["history"], run["evaluations"] = state.history, state.evaluations
                _write_json(out / "run.json", run)

            model.train()
            device = model.device
            optimizer.zero_grad(set_to_none=True)
            accumulated, step_loss, started = 0, 0.0, time.monotonic()
            stopped = False
            while state.step < total and not stopped:
                order = batches(train_examples, t.micro_batch_size, state.epoch, t.seed)
                for index in range(state.batch_in_epoch, len(order)):
                    inputs = _to_tensors(order[index], pad_id, device)
                    logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
                    per_example = example_losses(logits, inputs["labels"], order[index], t.decision_token_weight)
                    window = accumulation_window(index, len(order), t.gradient_accumulation_steps)
                    loss = sum(value for value, _ in per_example) / len(per_example) / window
                    if not math.isfinite(float(loss.detach())):
                        raise TrainingError(f"non-finite loss at step {state.step + 1}; no checkpoint of this state")
                    loss.backward()
                    step_loss += float(loss.detach())
                    accumulated += 1
                    if accumulated < window:
                        continue
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), t.max_grad_norm))
                    if not math.isfinite(grad_norm):  # before the step: no weight ever holds a non-finite update
                        raise TrainingError(f"non-finite gradient norm at step {state.step + 1}; "
                                            "no update and no checkpoint of this state")
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    state.step += 1
                    state.batch_in_epoch = index + 1
                    if state.step % t.logging_every_steps == 0:
                        entry = {"step": state.step, "epoch": state.epoch, "loss": round(step_loss, 6),
                                 "learning_rate": scheduler.get_last_lr()[0], "grad_norm": round(grad_norm, 5),
                                 "seconds": round(time.monotonic() - started, 3)}
                        state.history.append(entry)
                        log(json.dumps(entry))
                    accumulated, step_loss = 0, 0.0
                    if state.step % t.eval_every_steps == 0 and state.step < total:
                        evaluation()
                    if state.step % t.save_every_steps == 0 and state.step < total:
                        checkpoint()
                    if on_step is not None:
                        on_step(state)
                    if state.step >= total:
                        break
                    if budget.remaining() <= 0:
                        checkpoint()
                        stopped = True
                        break
                if not stopped and state.batch_in_epoch >= len(order):
                    state.epoch += 1
                    state.batch_in_epoch = 0
            if stopped:
                status = "stopped_budget"
            else:
                if not state.evaluations or state.evaluations[-1]["step"] != state.step:
                    evaluation()
                checkpoint()
                status = "completed"
        except KeyboardInterrupt:
            status, error = "interrupted", "interrupted"
            raise
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            budget.close(status)
            if state is not None:
                run.update(state={"step": state.step, "epoch": state.epoch}, history=state.history,
                           evaluations=state.evaluations)
            run.update(status=status, error=error, finished_at=datetime.now(timezone.utc).isoformat(),
                       budget={k: budget.ledger.get(k) for k in ("limit_seconds", "spent_seconds", "spent_usd")})
            _write_json(out / "run.json", run)
            from sentinel.sft import report

            try:  # the report is derived; it must never mask the run's own outcome or error
                report.write(out)
            except Exception as exc:  # noqa: BLE001
                log(f"report.md not written: {type(exc).__name__}: {exc}")
    finally:
        budget.__exit__(None, None, None)  # releases the lock (the attempt was closed above)
    return run
