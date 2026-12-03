"""Build the allowlisted package and stage it in an approved private Hub repository."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import yaml

from sentinel.alpha_release.evidence import HEX, VERSION, read_json, require, sha256
from sentinel.alpha_release.model import MANIFEST, SUMS, checksum_text, flat_files, rename_new_directory, verify_release

DOCS = frozenset({"README.md", "LICENSE", "LICENSE-ORNITH", "LICENSE-QWEN", "NOTICE"})
GATES = frozenset({"rights", "technical_qualification", "independent_preview", "disclosure_review", "owner_artifact_approval"})
QWEN_LICENSE_SHA256 = "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a"


def reviewed_documents(directory: Path) -> None:
    require(flat_files(directory) == DOCS, "reviewed documentation directory does not match the allowlist")
    require(all(0 < (directory / name).stat().st_size <= 1024**2 for name in DOCS), "document is empty or unexpectedly large")
    require(sha256(directory / "LICENSE-QWEN") == QWEN_LICENSE_SHA256, "Qwen license does not match the referenced revision")
    readme = (directory / "README.md").read_text()
    require(readme.startswith("---\n") and "\n---\n" in readme[4:], "reviewed card requires Hugging Face YAML metadata")
    metadata = yaml.safe_load(readme[4:].split("\n---\n", 1)[0])
    require(
        isinstance(metadata, dict) and isinstance(metadata.get("license"), str)
        and metadata["license"] not in {"", "unknown", "pending"} and "RELEASE CARD DRAFT" not in readme,
        "reviewed card is missing a resolved license or still carries the draft marker",
    )


def package(model: Path, docs: Path, output: Path) -> None:
    manifest = verify_release(model)
    reviewed_documents(docs)
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir(), "package destination must be new")
    names = set(manifest["files_sha256"]) | {MANIFEST}
    require(shutil.disk_usage(output.parent).free > sum((model / name).stat().st_size for name in names), "insufficient space to stage package")
    with tempfile.TemporaryDirectory(prefix=".alpha-package-", dir=output.parent) as temp:
        stage = Path(temp)
        for directory, files in ((model, names), (docs, DOCS)):
            for name in sorted(files):
                shutil.copyfile(directory / name, stage / name)
        files = {name: sha256(stage / name) for name in sorted(names | DOCS)}
        (stage / SUMS).write_text(checksum_text(files))
        verify_package(stage)
        rename_new_directory(stage, output)


def verify_package(directory: Path) -> dict[str, str]:
    manifest = verify_release(directory, packaged=True)
    names = set(manifest["files_sha256"]) | {MANIFEST} | DOCS
    require(flat_files(directory) == names | {SUMS}, "package contains files outside the distribution allowlist")
    files = {**manifest["files_sha256"], **{n: sha256(directory / n) for n in DOCS | {MANIFEST}}}
    require((directory / SUMS).read_text() == checksum_text(files), "package checksums are incorrect")
    return {**files, SUMS: sha256(directory / SUMS)}


def verify_approval(path: Path, directory: Path, repo_id: str) -> None:
    receipt = read_json(path)
    require(
        receipt["version"] == VERSION and receipt["hf_repo"] == repo_id and receipt["visibility"] == "private"
        and receipt["package_checksums_sha256"] == sha256(directory / SUMS)
        and receipt["model_manifest_sha256"] == sha256(directory / MANIFEST)
        and set(receipt["decisions"]) == GATES,
        "approval receipt is not bound to this exact private package and target",
    )
    for name in GATES:
        gate = receipt["decisions"][name]
        require(gate["decision"] == "approved" and all(isinstance(gate[k], str) and gate[k].strip() for k in ("reviewer", "date"))
                and HEX.fullmatch(gate["evidence_sha256"]) is not None, f"missing signed-off release evidence: {name}")
    require(
        receipt["decisions"]["independent_preview"]["reviewer"] != receipt["decisions"]["owner_artifact_approval"]["reviewer"],
        "independent preview and owner approval require different reviewers",
    )


def git_blob_id(path: Path) -> str:
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_remote(info, directory: Path, files: dict[str, str], *, complete: bool) -> set[str]:
    require(info.private is True and bool(info.sha), "Hub destination must already exist and be private")
    names = set()
    for entry in info.siblings:
        name = entry.rfilename
        if name == ".gitattributes":
            continue
        require(name in files, "Hub repository has files outside the allowlist")
        require(entry.size == (directory / name).stat().st_size, f"existing Hub file has unexpected size: {name}")
        verify = entry.lfs.sha256 == files[name] if entry.lfs else entry.blob_id == git_blob_id(directory / name)
        require(verify, f"existing Hub file differs from the frozen package: {name}")
        names.add(name)
    require(not complete or names == set(files), "private Hub revision is incomplete")
    return names


def upload_private(directory: Path, repo_id: str, approval: Path) -> str:
    from huggingface_hub import HfApi

    files = verify_package(directory)
    verify_approval(approval, directory, repo_id)
    api = HfApi(endpoint="https://huggingface.co")
    current = api.model_info(repo_id, revision="main", files_metadata=True)
    present = verify_remote(current, directory, files, complete=False)
    tags = {tag.name: tag.target_commit for tag in api.list_repo_refs(repo_id).tags}
    require(VERSION not in tags or tags[VERSION] == current.sha and present == set(files), "release tag already points to another revision")
    if present != set(files):
        api.upload_folder(
            repo_id=repo_id, folder_path=directory, repo_type="model", revision="main",
            parent_commit=current.sha, allow_patterns=sorted(files), commit_message=f"Stage Quantum Sentinel Alpha {VERSION} privately",
        )
    final = api.model_info(repo_id, revision="main", files_metadata=True)
    verify_remote(final, directory, files, complete=True)
    if VERSION not in tags:
        api.create_tag(repo_id, tag=VERSION, revision=final.sha, exist_ok=False)
    tagged = api.model_info(repo_id, revision=VERSION, files_metadata=True)
    require(tagged.sha == final.sha, "Hub tag does not resolve to the verified revision")
    verify_remote(tagged, directory, files, complete=True)
    return tagged.sha


def add_publication_commands(commands) -> None:
    stage = commands.add_parser("package")
    stage.add_argument("--model", type=Path, required=True)
    stage.add_argument("--reviewed-docs", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    upload = commands.add_parser("upload-private")
    upload.add_argument("--package", type=Path, required=True)
    upload.add_argument("--hf-repo", required=True)
    upload.add_argument("--approval", type=Path, required=True)


def publication_command(args) -> None:
    if args.command == "package":
        package(args.model, args.reviewed_docs, args.output)
        print(f"Prepared package SHA256SUMS digest: {sha256(args.output / SUMS)}")
    else:
        verified = upload_private(args.package, args.hf_repo, args.approval)
        print(f"Verified private Hub revision: {verified}")
