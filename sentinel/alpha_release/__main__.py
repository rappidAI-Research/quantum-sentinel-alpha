"""Quantum Sentinel Alpha v0.1.0 Research Preview release preparation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from sentinel.alpha_release.evidence import (
    development_cases, json_bytes, read_json, require, resources, sha256, verify_e2, verify_foundation,
)
from sentinel.alpha_release.model import (
    LANGUAGES, MANIFEST, check_chat_template, export, load_tokenizer, open_release, review, verify_release,
)
from sentinel.alpha_release.qualification import QUICK, evaluation_receipt, load_fingerprints, qualification
from sentinel.eval.io import PROJECT_ROOT, assert_publicly_committable, case_set_sha256, load_jsonl, validate_cases
from sentinel.eval.runner import git_state


def write_new(path: Path, document: dict) -> None:
    with path.open("xb") as handle:
        handle.write(json_bytes(document))


def freeze(args, *, exporting: bool = False) -> dict:
    git = git_state()
    require(bool(git["commit"]) and git["dirty"] is False, "run from a clean, committed release worktree")
    foundation = verify_foundation(args.foundation)
    e2 = verify_e2(args.research_root, foundation)
    _, _, development = development_cases(args.research_root)
    quick = load_jsonl(QUICK)
    validate_cases(quick)
    assert_publicly_committable(quick)
    check_chat_template(load_tokenizer(args.foundation), default_non_thinking=False)
    identity = {
        "code_commit": git["commit"], "foundation_files_sha256": foundation, "e2": e2,
        "development": development, "quickeval_cases_sha256": case_set_sha256(quick),
    }
    if args.command in {"preflight", "export"}:
        resources(args.output, 24 if exporting else 4)
    identity["freeze_sha256"] = hashlib.sha256(json_bytes(identity)).hexdigest()
    return identity


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("preflight", "export", "evaluation-preflight", "evaluate"):
        sub = commands.add_parser(name)
        sub.add_argument("--research-root", type=Path, required=True)
        sub.add_argument("--foundation", type=Path, required=True)
        sub.add_argument("--freeze", type=Path, required=True,
                         help="export freeze for preflight/export; separate evaluation freeze otherwise")
        if name in {"export", "evaluate"}:
            sub.add_argument("--device", required=True)
        if name in {"preflight", "export"}:
            sub.add_argument("--output", type=Path, required=True, help="new merged export directory")
        else:
            sub.add_argument("--export-freeze", type=Path, required=True, help="original immutable CPU/export freeze")
            sub.add_argument("--model", type=Path, required=True)
            sub.add_argument("--privacy-fingerprints", type=Path, required=True)
            if name == "evaluate":
                sub.add_argument("--report", type=Path, required=True)
    infer = commands.add_parser("infer")
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--file", type=Path, required=True)
    infer.add_argument("--language", choices=LANGUAGES, required=True)
    infer.add_argument("--device", default="cpu")
    infer.add_argument("--greedy", action="store_true")
    infer.add_argument("--context")
    from sentinel.alpha_release.publication import add_publication_commands

    add_publication_commands(commands)
    return cli


def main() -> int:
    cli = parser()
    args = cli.parse_args()
    try:
        if args.command == "infer":
            if (args.model / "README.md").is_file():
                from sentinel.alpha_release.publication import verify_package

                verify_package(args.model)
                manifest = read_json(args.model / MANIFEST)
            else:
                manifest = verify_release(args.model)
            code = args.file.read_text(encoding="utf-8")
            require(bool(code.strip()), "empty source excerpt")
            case = {"case_id": "local", "file": args.file.name, "language": args.language, "code": code, "context": args.context}
            result = review(open_release(args.model, manifest, args.device, greedy=args.greedy), case)
            print(json.dumps(result, ensure_ascii=False))
            return 2 if result["decision"] == "invalid" else 0
        if args.command in {"package", "upload-private", "publish-existing"}:
            from sentinel.alpha_release.publication import publication_command

            publication_command(args)
            return 0
        args.research_root = args.research_root.resolve(strict=True)
        args.foundation = args.foundation.resolve(strict=True)
        expected = freeze(args, exporting=args.command == "export")
        if args.command == "preflight":
            write_new(args.freeze, expected)
            print(f"CPU preflight verified; freeze SHA-256 {expected['freeze_sha256']}. Publication remains blocked.")
            return 0
        if args.command == "export":
            require(read_json(args.freeze) == expected, "inputs or release code differ from the CPU freeze")
            export(args.research_root, args.foundation, args.output, expected, args.device)
            print(f"Private BF16 export verified: {args.output}")
        else:
            require(args.freeze.resolve() != args.export_freeze.resolve(), "evaluation freeze must be separate from the original export freeze")
            original = read_json(args.export_freeze)
            # CPU preflight checks every exported byte; qualification independently
            # rehashes the export again before running any model comparisons.
            manifest = verify_release(args.model) if args.command == "evaluation-preflight" else read_json(args.model / MANIFEST)
            fingerprint_digest = sha256(args.privacy_fingerprints)
            fingerprints = load_fingerprints(args.privacy_fingerprints)
            require(sha256(args.privacy_fingerprints) == fingerprint_digest, "privacy fingerprint input changed during load")
            receipt = evaluation_receipt(expected, original, manifest, sha256(args.model / MANIFEST), fingerprint_digest)
            ancestry = subprocess.run(
                ["git", "merge-base", "--is-ancestor", original["code_commit"], expected["code_commit"]],
                cwd=PROJECT_ROOT, capture_output=True, timeout=30,
            )
            require(ancestry.returncode == 0, "evaluation code must descend from the original export commit")
            if args.command == "evaluation-preflight":
                write_new(args.freeze, receipt)
                print(f"CPU evaluation preflight verified; evaluation freeze SHA-256 {receipt['evaluation_freeze_sha256']}. Publication remains blocked.")
            else:
                require(read_json(args.freeze) == receipt, "inputs, evaluator code, export or privacy file differ from the evaluation freeze")
                require(not args.report.exists() and not args.report.is_symlink() and args.report.parent.is_dir(), "evaluation report destination must be new")
                report = qualification(args.research_root, args.foundation, args.model, original, args.device, fingerprints, evaluation=receipt)
                require(sha256(args.privacy_fingerprints) == fingerprint_digest, "privacy fingerprint file changed during qualification")
                report["privacy_fingerprint_file_sha256"] = fingerprint_digest
                write_new(args.report, report)
                print(f"Private development and regression report: {args.report}")
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Release command blocked: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
