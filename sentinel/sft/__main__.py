"""CLI of the SFT pipeline.

    python -m sentinel.sft check-config CONFIG            parse and validate; print the digest (CPU)
    python -m sentinel.sft check-data CONFIG              verify the data, apply exclusions, integrity report (CPU)
    python -m sentinel.sft plan CONFIG [--write] [--online]
                                                          CPU readiness with the pinned tokenizer; --write commits it
                                                          to data/sft/<run_name>.json (the GPU host must match it)
    python -m sentinel.sft preflight CONFIG [--cpu]       every precondition of `train`, each failure with what to do;
                                                          --cpu skips the GPU host's checks (exit 0 ready, 4 only
                                                          owner decisions missing, 1 failure)
    python -m sentinel.sft train CONFIG [--resume]        train the pinned foundation (owner approvals required)
    python -m sentinel.sft evaluate CONFIG [--step N]     score a checkpoint on the validation split (approval)
    python -m sentinel.sft sweep-validation CONFIG [--out PATH]
                                                          every verified checkpoint on the validation split only
                                                          (approval; observation, never checkpoint selection)
    python -m sentinel.sft report CONFIG                  render report.md from run.json (CPU)
    python -m sentinel.sft verify CONFIG                  check a finished run's artifacts (checkpoints, final
                                                          adapter, evaluation, report, budget ledger; CPU)
    python -m sentinel.sft budget-recover CONFIG --charge-seconds S --note TEXT
                                                          close an attempt that died unclosed (SIGKILL)
    python -m sentinel.sft budget-extend CONFIG (--add-hours H | --new-total-hours T) --note TEXT
                                                          the owner's recorded extension of a run's budget: H hours
                                                          added to the current limit, or T hours as the new limit
                                                          for all attempts together
"""

from __future__ import annotations

import argparse
import json
import sys

from sentinel.sft.config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.sft")
    parser.add_argument("command", choices=("check-config", "check-data", "plan", "preflight", "train", "evaluate", "report",
                                                "verify", "budget-recover", "budget-extend", "sweep-validation"))
    parser.add_argument("config")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--step", type=int, help="checkpoint step to evaluate (default: the latest)")
    parser.add_argument("--charge-seconds", type=float)
    parser.add_argument("--hours", type=float, help=argparse.SUPPRESS)  # ambiguous; refused with an explanation
    parser.add_argument("--add-hours", type=float, help="budget-extend: hours added to the current limit")
    parser.add_argument("--new-total-hours", type=float, help="budget-extend: the new limit for all attempts together")
    parser.add_argument("--note", default="")
    parser.add_argument("--write", action="store_true", help="plan: write the readiness record")
    parser.add_argument("--online", action="store_true", help="plan: allow downloading the pinned tokenizer files")
    parser.add_argument("--cpu", action="store_true", help="preflight: only the host-independent checks")
    parser.add_argument("--split", default="validation", help="sweep-validation: only `validation` is accepted")
    parser.add_argument("--out", help="sweep-validation: output file (default <output_dir>/validation_sweep.json)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "check-config":
        print(json.dumps({"config_sha256": config.sha256, **config.as_dict()}, indent=1, sort_keys=True))
        return 0
    if args.command == "check-data":
        from sentinel.sft.dataset import load_dataset

        report = load_dataset(config).report
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0
    if args.command == "plan":
        from sentinel.sft.dataset import load_dataset
        from sentinel.sft.train import READINESS_DIR, load_pinned_tokenizer, readiness

        tokenizer, files = load_pinned_tokenizer(config, offline=not args.online)
        record = readiness(config, load_dataset(config), tokenizer, files)
        text = json.dumps(record, indent=1, sort_keys=True) + "\n"
        if args.write:
            READINESS_DIR.mkdir(parents=True, exist_ok=True)
            (READINESS_DIR / f"{config.run_name}.json").write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    if args.command in ("preflight", "verify"):
        from sentinel.sft import checks

        result = checks.preflight(config, cpu=args.cpu) if args.command == "preflight" else checks.verify(config)
        print(checks.render(result), file=sys.stderr)
        print(json.dumps(result, indent=1, sort_keys=True))
        return checks.EXIT[result["verdict"]]
    if args.command == "train":
        import signal

        from sentinel.sft.train import train

        def terminate(*_):  # SIGTERM (e.g. an instance stop) ends the attempt like Ctrl-C: ledger closed, run.json written
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, terminate)
        from sentinel.sft.budget import BudgetError
        from sentinel.sft.checkpoint import CheckpointMismatch
        from sentinel.sft.dataset import DataIntegrityError
        from sentinel.sft.gates import ApprovalRequired
        from sentinel.sft.train import TrainingError
        from sentinel.train.trainer import FoundationMismatch

        try:
            run = train(config, resume=args.resume, log=lambda line: print(line, flush=True))
        except (ApprovalRequired, BudgetError, CheckpointMismatch, DataIntegrityError, FoundationMismatch,
                TrainingError) as exc:
            print(f"training refused or stopped: {exc}\n`python -m sentinel.sft preflight {args.config}` lists every "
                  "precondition with what to do; run.json records an attempt that had started", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            from sentinel.sft import checkpoint as ckpt

            hint = ("the last checkpoint is intact: rerun with --resume" if ckpt.checkpoints(config.output_dir)
                    else "no checkpoint was written: rerun without --resume")
            print(f"interrupted; {hint}", file=sys.stderr)
            return 3
        return 0 if run["status"] == "completed" else 3
    if args.command == "evaluate":
        from sentinel.sft import checkpoint as ckpt
        from sentinel.sft.evaluate import evaluate_checkpoint

        found = ckpt.checkpoints(config.output_dir)
        chosen = [p for p in found if args.step is None or p.name == f"step-{args.step:06d}"]
        if not chosen:
            print("no such checkpoint", file=sys.stderr)
            return 2
        from sentinel.sft.evaluate import EvaluationError

        run_file = config.output_dir / "run.json"
        try:
            run = json.loads(run_file.read_text(encoding="utf-8")) if run_file.is_file() else {}
        except ValueError:
            run = {"status": "unreadable run.json"}
        step = (run.get("state") or {}).get("step")
        final = run.get("status") == "completed" and step is not None and chosen[-1].name == f"step-{step:06d}"
        try:
            result = evaluate_checkpoint(config, chosen[-1])
        except EvaluationError as exc:
            print(f"evaluation failed: {exc}", file=sys.stderr)
            return 3
        # an intermediate or unfinished checkpoint must never be read as the run's result
        print(json.dumps({"run_status": run.get("status"), "final_checkpoint": final, **result}, indent=1, sort_keys=True))
        return 0
    if args.command == "sweep-validation":
        from sentinel.sft.checkpoint import CheckpointMismatch
        from sentinel.sft.evaluate import EvaluationError, sweep_validation
        from sentinel.sft.gates import ApprovalRequired

        try:
            record = sweep_validation(config, split=args.split, out=args.out)
        except (ValueError, EvaluationError, ApprovalRequired, CheckpointMismatch) as exc:
            print(f"sweep refused: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(record, indent=1, sort_keys=True))
        return 0
    if args.command == "budget-recover":
        from sentinel.sft.budget import BudgetError, recover, summary

        if args.charge_seconds is None:
            parser.error("budget-recover needs --charge-seconds")
        try:
            ledger = recover(config.output_dir / "budget", args.charge_seconds, args.note)
        except BudgetError as exc:
            print(f"budget not changed: {exc}", file=sys.stderr)
            return 2
        print(summary(ledger), file=sys.stderr)
        print(json.dumps(ledger, indent=1, sort_keys=True))
        return 0
    if args.command == "budget-extend":
        from sentinel.sft.budget import BudgetError, extend, summary

        if args.hours is not None:
            print("--hours is ambiguous (an added allowance, or the new total?) and is not accepted: give "
                  "--add-hours H to add H hours to the current limit, or --new-total-hours T to set the limit "
                  "for all attempts together to T hours", file=sys.stderr)
            return 2
        try:
            ledger = extend(config.output_dir / "budget", args.note, add_hours=args.add_hours,
                            new_total_hours=args.new_total_hours)
        except BudgetError as exc:
            print(f"budget not changed: {exc}", file=sys.stderr)
            return 2
        print(summary(ledger), file=sys.stderr)
        print(json.dumps(ledger, indent=1, sort_keys=True))
        return 0
    from sentinel.sft import report

    print(report.write(config.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
