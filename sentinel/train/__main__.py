"""QLoRA training CLI.

    python -m sentinel.train --dry-run          # config + governance + data checks, no model, no GPU
    python -m sentinel.train --dry-run --check-tokens   # + encode every example with the pinned tokenizer (small files only)
    python -m sentinel.train                    # train (CUDA GPU; downloads the pinned foundation)
    python -m sentinel.train --resume           # continue from the latest checkpoint

Exit codes: 0 ok, 1 failed, 2 governance/data refusal, 3 CUDA out of memory, 4 interrupted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

from sentinel.train.config import DEFAULT_TRAIN_CONFIG, NORMALIZED_OBJECTIVE, SEMANTIC_LAYER, PROJECT_ROOT, ConfigError, load_train_config
from sentinel.eval import g1_contract
from sentinel.train.data import GovernanceError, load_training_data


def token_report(config, data, tokenizer_dir: Path | None) -> str:  # type: ignore[no-untyped-def]
    """Encode every train/validation example exactly as the trainer does and report the token budget."""
    from statistics import median

    from transformers import AutoTokenizer

    from sentinel.train.data import encode_all, region_weight_report

    source = str(tokenizer_dir) if tokenizer_dir else config.model_id
    if (data.supervision_layer or data.cohort) and tokenizer_dir:
        from sentinel.train.g1 import verify_tokenizer_directory

        verify_tokenizer_directory(tokenizer_dir, config)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=None if tokenizer_dir else config.revision)
    lines = []

    for split, examples in (("train", data.train), ("validation", data.validation)):
        kept, dropped = encode_all(tokenizer, examples, config.data.max_seq_len, config.data.end_of_turn,
                                   region_budget=data.region_budget,
                                   normalized=config.objective is not None and config.objective.normalization == NORMALIZED_OBJECTIVE)
        lengths = [len(e.input_ids) for e in kept]
        supervised = sum(sum(1 for t in e.labels if t >= 0) for e in kept)
        lines.append(
            f"tokens {split}: {len(kept)} kept, {len(dropped)} dropped at {config.data.max_seq_len}; "
            f"median {median(lengths) if lengths else 0:g}, max {max(lengths, default=0)}, total {sum(lengths):,}, "
            f"supervised {supervised:,}" + (f"; dropped {dropped[:5]}" if dropped else "")
        )
        if dropped and (data.supervision_layer or data.cohort):
            raise ValueError(f"G1 protocol refuses to drop {len(dropped)} {split} examples at max_seq_len")
        if (data.supervision_layer or {}).get("layer") == g1_contract.SUPERVISION_LAYER:
            lines.append(f"{split} decision weight: " + json.dumps(region_weight_report(kept, 10.0), sort_keys=True))
        if config.objective is not None and config.objective.normalization == NORMALIZED_OBJECTIVE:
            from sentinel.train.field_objective import audit

            lines.append(f"{split} normalized objective: " + json.dumps(audit(kept, config.objective.decision_group_share), sort_keys=True))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.train", description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="validate config, governance and data; load no model")
    parser.add_argument(
        "--check-tokens",
        action="store_true",
        help="with --dry-run: encode every example with the foundation tokenizer at the pinned revision (no weights)",
    )
    parser.add_argument("--tokenizer-dir", type=Path, help="local copy of the pinned tokenizer files for --check-tokens (offline)")
    parser.add_argument("--region-reviews", type=Path, help="local reviewer attestations for unresolved G1 regions")
    parser.add_argument("--semantic-sidecar", type=Path)
    parser.add_argument("--semantic-reviews", type=Path)
    parser.add_argument("--semantic-approval", type=Path)
    parser.add_argument("--semantic-approval-sha256", help="immutable activation receipt file SHA256")
    parser.add_argument("--semantic-preflight", type=Path, help="successful Garden v7 CPU readiness receipt")
    parser.add_argument("--semantic-preflight-sha256", help="immutable CPU readiness receipt file SHA256")
    parser.add_argument("--cohort-manifest", type=Path, help="frozen AWS exclusions for the matched reduced cohort")
    parser.add_argument("--g1-readiness", type=Path, help="frozen G1 data and existing E2/X-S reference receipt")
    parser.add_argument("--g1-smoke", action="store_true", help="authorized G1 GPU forward/backward smoke without optimizer steps")
    parser.add_argument("--g1-smoke-report", type=Path, help="write or verify the G1 smoke receipt")
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in output_dir")
    parser.add_argument("--allow-dirty", action="store_true", help="permit a run from uncommitted code (recorded in run.json)")
    args = parser.parse_args(argv)

    try:
        config = load_train_config(args.config)
    except (ConfigError, ValueError) as exc:
        print(f"invalid training config: {exc}", file=sys.stderr)
        return 1
    if config.e2plus_arm is not None:
        parser.error("E2+ uses the SHA-bound sentinel.train.e2plus workflow")
    if config.data.garden_v8 is not None:
        parser.error("Garden v8 uses the SHA-bound sentinel.train.garden_v8 workflow (plan / train)")
    semantic = config.data.supervision_layer == SEMANTIC_LAYER
    controlled = config.data.supervision_layer == g1_contract.SUPERVISION_LAYER or config.data.cohort is not None
    if not semantic and any(v is not None for v in (args.semantic_sidecar, args.semantic_reviews, args.semantic_approval, args.semantic_approval_sha256,
                                                  args.semantic_preflight, args.semantic_preflight_sha256)):
        parser.error("semantic options require the explicit semantic supervision layer")
    if controlled and not args.dry_run and os.environ.get("G1_GPU_APPROVED") != "1":
        parser.error("G1 GPU stages require separate owner approval (G1_GPU_APPROVED=1)")
    if bool(config.data.cohort) != bool(args.cohort_manifest) or (config.data.cohort and args.region_reviews):
        parser.error("reduced configs require their frozen --cohort-manifest and cannot use region reviews")
    try:
        if args.cohort_manifest:
            from sentinel.train import reduced

            arm = "g1" if config.data.supervision_layer else "e2"
            if config.sha256 != reduced.config_for(arm, config.training.seed).sha256:
                raise GovernanceError("use the frozen reduced-arm training configuration")
            control, candidate = reduced.load_matched_views(args.cohort_manifest)
            data = candidate if arm == "g1" else control
        else:
            data = load_training_data(
                PROJECT_ROOT / config.data.garden_config,
                tasks=config.data.tasks,
                train_fraction=config.data.train_fraction,
                subset_seed=config.data.subset_seed,
                supervision_layer=config.data.supervision_layer,
                region_reviews=args.region_reviews,
                retain_records=config.data.supervision_layer is not None,
                semantic_sidecar=args.semantic_sidecar,
                semantic_reviews=args.semantic_reviews,
                semantic_arm=config.data.semantic_arm,
            )
    except (GovernanceError, OSError, ValueError) as exc:
        print(f"refused (governance): {exc}", file=sys.stderr)
        return 2
    if controlled and (not args.dry_run or (data.cohort and args.check_tokens)):
        from sentinel.eval.g1_compare import bind_readiness, check_receipt

        if args.g1_readiness is None:
            parser.error("G1 needs --g1-readiness from the frozen CPU preflight")
        try:
            data = bind_readiness(data, check_receipt(args.g1_readiness, data))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    print(
        f"foundation {config.model_id}@{config.revision}; train {len(data.train)} / validation {len(data.validation)} "
        f"approved examples from {data.repositories} repositories (tasks {', '.join(data.tasks)}: {data.examples_by_task}); "
        f"data sha256 {data.sha256[:12]}"
    )
    if args.check_tokens:
        try:
            print(token_report(config, data, args.tokenizer_dir))
        except ValueError as exc:
            print(f"refused (tokenization): {exc}", file=sys.stderr)
            return 1
    if config.init_adapter is not None:
        from sentinel.train.trainer import InitAdapterMismatch, check_init_adapter

        try:
            info = check_init_adapter(config, PROJECT_ROOT)
        except InitAdapterMismatch as exc:
            print(f"refused (initial adapter): {exc}", file=sys.stderr)
            return 2
        print(f"initial adapter {info['checkpoint']} (step {info['step']}, weights sha256 {info['weights_sha256'][:12]}); new optimizer and schedule")
    if data.supervision_layer:
        print("supervision " + json.dumps(data.supervision_layer, sort_keys=True))
    if not controlled and (args.g1_smoke or args.g1_readiness or args.g1_smoke_report):
        parser.error("G1 options require a G1 configuration")
    if args.g1_smoke and (args.dry_run or args.resume):
        parser.error("--g1-smoke is a standalone stage")
    if args.dry_run:
        print("dry run: configuration, governance and data checks passed; no model loaded")
        return 0
    if semantic:
        if any(value is None for value in (args.semantic_preflight, args.semantic_preflight_sha256, args.semantic_approval, args.semantic_approval_sha256)):
            parser.error("semantic training requires SHA-bound CPU readiness and separate owner activation receipts")

    from sentinel.train.trainer import EXIT_INTERRUPTED, EXIT_OOM, git_state, train

    if git_state(PROJECT_ROOT)["dirty"] and not args.allow_dirty:
        print("refused: uncommitted changes; commit them or pass --allow-dirty (recorded in run.json)", file=sys.stderr)
        return 1
    guard = nullcontext()
    if controlled and not args.g1_smoke:
        from sentinel.train.g1 import check_gpu_smoke, exclusive_training_run

        if args.g1_smoke_report is None:
            parser.error("G1 training needs --g1-smoke-report from the approved GPU smoke stage")
        try:
            check_gpu_smoke(args.g1_smoke_report, config, data)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        guard = exclusive_training_run(config, resume=args.resume)
    import torch

    try:
        if args.g1_smoke:
            from sentinel.train.g1 import gpu_smoke

            from sentinel.eval.checkpoint import atomic_write_text

            result = gpu_smoke(config, data)
            output = json.dumps(result, indent=2, sort_keys=True) + "\n"
            if args.g1_smoke_report is not None:
                atomic_write_text(args.g1_smoke_report, output)
            print(output.rstrip())
            return 0
        with guard:
            run = train(config, data, resume=args.resume, project_root=PROJECT_ROOT,
                        **({"semantic_approval": args.semantic_approval, "semantic_approval_sha256": args.semantic_approval_sha256,
                            "semantic_preflight": args.semantic_preflight, "semantic_preflight_sha256": args.semantic_preflight_sha256} if semantic else {}))
    except GovernanceError as exc:
        print(f"refused (governance): {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; resume with --resume", file=sys.stderr)
        return EXIT_INTERRUPTED
    except torch.cuda.OutOfMemoryError:
        print(f"CUDA out of memory; see {config.output_dir / 'run.json'} for the hint and resume with --resume", file=sys.stderr)
        return EXIT_OOM
    except Exception as exc:  # noqa: BLE001 - recorded in run.json, reported here
        print(f"training failed: {type(exc).__name__}: {exc} (details in {config.output_dir / 'run.json'})", file=sys.stderr)
        return 1
    print(f"completed: adapter in {run['adapter']['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
