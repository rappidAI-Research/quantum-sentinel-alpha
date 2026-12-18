"""PatchEval-Verified source pins, loading and deterministic candidate order.

The dataset JSON holds upstream code snippets and NVD text, so it is downloaded at a pinned
revision and verified by SHA-256, never committed. Only identifiers derived from it are committed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

from sentinel.eval.io import PROJECT_ROOT

HF_DATASET = "ByteDance/PatchEval"
HF_REVISION = "edb26a207545fcc416c03151f90464670bfc906e"
HF_FILES = {
    "patcheval_verified.json": "3def4303176d4d7e323a47345546121c03be6499354f85cb90a782afe74b9224",
    "README.md": "eb451bc22825fa84e5b67bcc6c5bbeeffa18decca12802db783b201908a7c154",
}
GITHUB_REPOSITORY = "https://github.com/bytedance/PatchEval"
GITHUB_COMMIT = "b43285cdde80cc04608d5f1178a330b740c91c2d"
GITHUB_LICENSE_SHA256 = "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1"
# The GitHub copy of the dataset differs from the Hugging Face revision in exactly one case
# (an older h11 fix commit and line range). The Hugging Face revision is authoritative here.
GITHUB_DATASET_DIFFERS = ("CVE-2025-43859",)
IMAGE_REPOSITORY = "ghcr.io/patcheval-cve/patcheval-cve"
IMAGES_PATH = PROJECT_ROOT / "data" / "ess" / "patcheval_images.json"
CACHE = PROJECT_ROOT / "runs" / "ess" / "source"
LANGUAGES = {"Go": "go", "JavaScript": "javascript", "Python": "python"}
EXTENSIONS = {".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
              ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript", ".go": "go"}
_REPO = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")
_COMMIT_URL = re.compile(r"/commit/([0-9a-f]{7,40})")
_CVE = re.compile(r"^CVE-\d{4}-\d{4,}$")


class SourceError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repository_key(url: str) -> str:
    match = _REPO.match(url.strip())
    if not match:
        raise SourceError(f"unsupported repository url: {url!r}")
    return f"{match.group(1)}/{match.group(2)}".lower()


def _opener() -> urllib.request.OpenerDirector:
    bundle = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    context = ssl.create_default_context(cafile=bundle) if bundle else ssl.create_default_context()
    return urllib.request.build_opener(urllib.request.HTTPSHandler(context=context))


def download(cache: Path = CACHE) -> dict[str, str]:
    """Fetch the pinned dataset files (network stage). Existing verified files are kept."""
    cache.mkdir(parents=True, exist_ok=True)
    opener = _opener()
    for name, expected in HF_FILES.items():
        target = cache / name
        if target.is_file() and sha256_file(target) == expected:
            continue
        url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REVISION}/{name}"
        partial = target.with_suffix(target.suffix + ".partial")
        with opener.open(url, timeout=300) as response, open(partial, "wb") as handle:
            while block := response.read(1 << 20):
                handle.write(block)
        if sha256_file(partial) != expected:
            partial.unlink()
            raise SourceError(f"{name}: SHA-256 does not match the pin")
        partial.replace(target)
    return {name: str(cache / name) for name in HF_FILES}


def load(cache: Path = CACHE) -> list[dict[str, Any]]:
    path = cache / "patcheval_verified.json"
    if not path.is_file():
        raise SourceError(f"{path} is missing; run `python -m sentinel.ess.pilot download` first")
    if sha256_file(path) != HF_FILES["patcheval_verified.json"]:
        raise SourceError(f"{path} does not match the pinned SHA-256")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 230:
        raise SourceError("the pinned dataset must hold 230 cases")
    return rows


def images() -> dict[str, dict[str, Any]]:
    return json.loads(IMAGES_PATH.read_text(encoding="utf-8"))["images"]


def image_ref(cve: str) -> str:
    entry = images()[cve]
    return f"{IMAGE_REPOSITORY}@{entry['digest']}"


def normalize(row: dict[str, Any]) -> dict[str, Any]:
    """Identifiers and line maps only; snippets are hashed, never copied."""
    cve = row["cve_id"]
    if not _CVE.match(cve):
        raise SourceError(f"unexpected CVE identifier {cve!r}")
    language = LANGUAGES.get(row["programming_language"])
    targets = []
    for kind in ("vul_func", "fix_func"):
        for item in row[kind]:
            path = PurePosixPath(item["file_path"])
            if path.is_absolute() or ".." in path.parts:
                raise SourceError(f"{cve}: unsafe path {item['file_path']!r}")
            targets.append({
                "side": "vulnerable" if kind == "vul_func" else "fixed",
                "id": item["id"], "commit": item["commit"], "file_path": str(path),
                "file_language": EXTENSIONS.get(path.suffix.lower()),
                "start_line": int(item["start_line"]), "end_line": int(item["end_line"]),
                "snippet_sha256": hashlib.sha256(item["snippet"].encode("utf-8")).hexdigest(),
            })
    commits = sorted({m.group(1) for url in row["patch_url"] for m in [_COMMIT_URL.search(url)] if m})
    return {
        "cve": cve, "family_id": "ess-" + cve.lower(), "language": language,
        "repository": row["repo"].rstrip("/"), "repository_key": repository_key(row["repo"]),
        # dataset order is kept: the first entry is treated as the primary CWE
        "cwes": list(row["cwe_info"]), "fix_commits": commits,
        "patch_urls": list(row["patch_url"]), "image": row["image_url"], "targets": targets,
        "source_files": sorted({t["file_path"] for t in targets}),
        "all_targets_are_source": all(t["file_language"] for t in targets),
    }


def order_key(cve: str, seed: int) -> str:
    return hashlib.sha256(f"ess-pilot-v1:{seed}:{cve}".encode()).hexdigest()
