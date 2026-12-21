"""Build the allowlisted package and verify authorized Hub staging or release."""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from pathlib import Path

import yaml

from sentinel.alpha_release.evidence import HEX, PROJECT_ROOT, VERSION, json_bytes, read_json, require, sha256
from sentinel.alpha_release.model import MANIFEST, SUMS, checksum_text, flat_files, rename_new_directory, verify_release

DOCS = frozenset({"README.md", "LICENSE", "LICENSE-ORNITH", "LICENSE-QWEN", "NOTICE"})
PUBLIC_REPO = "rappidai-research/quantum-sentinel-alpha"
# The canonical Hub's already-public, documentation-only revision. This is a
# one-time migration anchor, not an extension of the distribution allowlist.
PUBLIC_DOCS_HEAD = "35b2408eed64fb42918fe8f7f3f66d3227b22381"
PUBLIC_DOCS_BASELINE = {
    ".gitattributes": (1519, "a6344aac8c09253b3b630fb776ae94478aa0275b"),
    "README.md": (15706, "78499e08ca3dcc168f2af83405751f53c33ab0a7"),
    "NOTICE.md": (4156, "ddc49e0fdfac78f3d4510506fff5a582d0f720f6"),
    "CITATION.cff": (463, "1d7e2f786a25222e68c1cd4f6038a678cbf135c1"),
}
LEGACY_NOTICE = "NOTICE.md"
PUBLICATION = PROJECT_ROOT / "docs/release/alpha-v0.1.0"
EVIDENCE = "evidence.v1.json"
CALIBRATION = "calibration.json"
SUPPORT = frozenset({"INFERENCE.md", "CITATION.cff", "performance.svg", "decision-scores.svg", "architecture.svg"})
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
        for name in sorted(SUPPORT):
            shutil.copyfile(PUBLICATION / "huggingface" / name, stage / name)
        shutil.copyfile(PUBLICATION / EVIDENCE, stage / EVIDENCE)
        (stage / CALIBRATION).write_bytes(calibration_record(manifest, sha256(stage / MANIFEST)))
        files = {name: sha256(stage / name) for name in sorted(names | DOCS | SUPPORT | {EVIDENCE, CALIBRATION})}
        (stage / SUMS).write_text(checksum_text(files))
        verify_package(stage)
        rename_new_directory(stage, output)


def calibration_record(manifest: dict, manifest_sha256: str) -> bytes:
    return json_bytes({
        **manifest["checkpoint"]["calibration"], "policy": manifest["calibration_policy"],
        "release_manifest_sha256": manifest_sha256,
    })


def verify_package(directory: Path) -> dict[str, str]:
    manifest = verify_release(directory, packaged=True)
    supporting = DOCS | SUPPORT | {MANIFEST, EVIDENCE, CALIBRATION}
    names = set(manifest["files_sha256"]) | supporting
    require(flat_files(directory) == names | {SUMS}, "package contains files outside the distribution allowlist")
    require((directory / CALIBRATION).read_bytes() == calibration_record(manifest, sha256(directory / MANIFEST)),
            "packaged calibration does not match the release manifest")
    require(sha256(directory / EVIDENCE) == sha256(PUBLICATION / EVIDENCE), "package evidence differs from the release checkout")
    files = {**manifest["files_sha256"], **{n: sha256(directory / n) for n in supporting}}
    require((directory / SUMS).read_text() == checksum_text(files), "package checksums are incorrect")
    return {**files, SUMS: sha256(directory / SUMS)}


def verify_approval(path: Path, directory: Path, repo_id: str, *, public: bool = False) -> dict:
    receipt = read_json(path)
    gates = GATES | {"public_visibility", "independent_exact_package_load"} if public else GATES
    require(
        receipt["version"] == VERSION and receipt["hf_repo"] == repo_id and receipt["visibility"] == ("public" if public else "private")
        and receipt["package_checksums_sha256"] == sha256(directory / SUMS)
        and receipt["model_manifest_sha256"] == sha256(directory / MANIFEST)
        and set(receipt["decisions"]) == gates,
        "approval receipt is not bound to this exact package, visibility and target",
    )
    for name in gates:
        gate = receipt["decisions"][name]
        require(gate["decision"] == "approved" and all(isinstance(gate[k], str) and gate[k].strip() for k in ("reviewer", "date"))
                and HEX.fullmatch(gate["evidence_sha256"]) is not None, f"missing signed-off release evidence: {name}")
    require(
        receipt["decisions"]["independent_preview"]["reviewer"] != receipt["decisions"]["owner_artifact_approval"]["reviewer"],
        "independent preview and owner approval require different reviewers",
    )
    if public:
        owner = receipt["decisions"]["owner_artifact_approval"]["reviewer"]
        require(
            receipt["decisions"]["public_visibility"]["reviewer"] == owner
            and receipt["decisions"]["independent_exact_package_load"]["reviewer"] != owner
            and re.fullmatch(r"[0-9a-f]{40}", receipt["expected_public_head"]) is not None,
            "public release requires an exact target head and owner authorization with a separate fresh-load reviewer",
        )
    return receipt


def git_blob_id(path: Path) -> str:
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_remote(info, directory: Path, files: dict[str, str], *, complete: bool, private: bool = True) -> set[str]:
    require(info.private is private and bool(info.sha), "existing Hub destination has unexpected visibility")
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
    require(not complete or names == set(files), "Hub revision is incomplete")
    return names


def verify_public_docs_baseline(info, expected_head: str) -> None:
    """Permit replacing only the exact, owner-approved documentation baseline."""
    require(info.private is False and info.sha == expected_head == PUBLIC_DOCS_HEAD,
            "documentation migration requires the exact owner-approved public baseline head")
    require(info.siblings is not None, "public documentation baseline lacks file metadata")
    entries = {entry.rfilename: entry for entry in info.siblings}
    require(len(entries) == len(info.siblings) and set(entries) == set(PUBLIC_DOCS_BASELINE),
            "public documentation baseline has unexpected files")
    for name, (size, blob) in PUBLIC_DOCS_BASELINE.items():
        entry = entries[name]
        require(entry.lfs is None and entry.size == size and entry.blob_id == blob,
                f"public documentation baseline file differs: {name}")


def upload(directory: Path, repo_id: str, approval: Path, *, public: bool = False) -> str:
    from huggingface_hub import HfApi

    files = verify_package(directory)
    require(not public or repo_id == PUBLIC_REPO, "public release target must be the existing canonical repository")
    receipt = verify_approval(approval, directory, repo_id, public=public)
    api = HfApi(endpoint="https://huggingface.co")
    current = api.model_info(repo_id, revision="main", files_metadata=True)
    migrating = public and current.sha == PUBLIC_DOCS_HEAD
    if migrating:
        verify_public_docs_baseline(current, receipt["expected_public_head"])
        # These files are the old card, attribution and citation, not a partial
        # upload of the package. Replace them only in the final gated commit.
        present: set[str] = set()
    else:
        present = verify_remote(current, directory, files, complete=False, private=not public)
        if public and current.sha != receipt["expected_public_head"]:
            require(present == set(files), "public Hub revision changed before publication or is incomplete")
    tags = {tag.name: tag.target_commit for tag in api.list_repo_refs(repo_id).tags}
    require(VERSION not in tags or tags[VERSION] == current.sha and present == set(files), "release tag already points to another revision")
    if present != set(files):
        if public:
            from huggingface_hub import CommitOperationAdd, CommitOperationDelete

            operations = [
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=directory / name)
                for name in sorted(set(files) - present)
            ]
            if migrating:
                # The reviewed NOTICE replaces this exact legacy NOTICE.md.
                # No other remote deletion is authorized.
                operations.append(CommitOperationDelete(path_in_repo=LEGACY_NOTICE, is_folder=False))
            # The public transition must be one atomic, parent-leased commit;
            # upload_folder may split large uploads into multiple commits.
            api.create_commit(
                repo_id=repo_id, repo_type="model", revision="main",
                parent_commit=current.sha, operations=operations,
                commit_message=f"Publish Quantum Sentinel Alpha ({VERSION})",
            )
        else:
            api.upload_folder(
                repo_id=repo_id, folder_path=directory, repo_type="model", revision="main",
                parent_commit=current.sha, allow_patterns=sorted(files),
                commit_message=f"Stage Quantum Sentinel Alpha ({VERSION}) privately",
            )
    final = api.model_info(repo_id, revision="main", files_metadata=True)
    verify_remote(final, directory, files, complete=True, private=not public)
    if VERSION not in tags:
        api.create_tag(repo_id, tag=VERSION, revision=final.sha, exist_ok=False)
    tagged = api.model_info(repo_id, revision=VERSION, files_metadata=True)
    require(tagged.sha == final.sha, "Hub tag does not resolve to the verified revision")
    verify_remote(tagged, directory, files, complete=True, private=not public)
    return tagged.sha


def add_publication_commands(commands) -> None:
    stage = commands.add_parser("package")
    stage.add_argument("--model", type=Path, required=True)
    stage.add_argument("--reviewed-docs", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    for name in ("upload-private", "publish-existing"):
        command = commands.add_parser(name)
        command.add_argument("--package", type=Path, required=True)
        command.add_argument("--approval", type=Path, required=True)
        if name == "upload-private":
            command.add_argument("--hf-repo", required=True)



def publication_command(args) -> None:
    if args.command == "package":
        package(args.model, args.reviewed_docs, args.output)
        print(f"Prepared package SHA256SUMS digest: {sha256(args.output / SUMS)}")
    else:
        public = args.command == "publish-existing"
        verified = upload(args.package, PUBLIC_REPO if public else args.hf_repo, args.approval, public=public)
        print(f"Verified Hub revision: {verified}")
