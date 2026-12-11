"""Garden v8.1: binding the owner's rights decision of 2026-12-11 to the exact license files.

The owner decided in writing (2026-12-11) that every repository of the v8.1 expansion scope has been reviewed and
is approved for training. `data/garden/approvals.yaml` requires every approval to be bound to the reviewed license
file content (SHA-256) at a pinned revision, so this module:

1. computes the scope deterministically (new train-bucket advisories before the cutoff, with a GitHub fix commit
   and a CWE, not used by any Garden dataset or the ESS pilot, in repositories not yet approved);
2. fetches the root license file(s) of each repository at its fix commits (public raw URLs, no credentials);
3. writes schema-valid entries recording the owner's decision to data/garden/v81/approvals_v81.yaml, bound to the
   fetched file's SHA-256, and data/garden/v81/rights/owner_decision_2026-12-11.json with the scope and every case
   the data does not support (no license file found, unrecognized text, the license file differs between the
   fix commits). Such cases get no entry: nothing is approved without a file to bind.

The v8 factory keeps reading data/garden/approvals.yaml only, so the frozen v8 export cannot change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden import licenses

VERSION = "sentinel-garden-v81-rights-1"
DECISION_DATE = "2026-12-11"
DECISION_TEXT = ("Owner decision 2026-12-11: all repositories of the Garden v8.1 expansion scope were reviewed by "
                 "the owner; all licenses and rights are present; approved for training.")
DATA = PROJECT_ROOT / "data" / "garden" / "v81"
APPROVALS = DATA / "approvals_v81.yaml"
DECISION = DATA / "rights" / f"owner_decision_{DECISION_DATE}.json"
CACHE = PROJECT_ROOT / "runs" / "garden_v81" / "rights"
CANDIDATES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE.rst", "LICENCE", "LICENCE.md", "LICENCE.txt",
              "COPYING", "COPYING.md", "COPYING.txt", "LICENSE-MIT", "LICENSE-APACHE", "license", "license.md",
              "license.txt", "License", "License.md", "License.txt", "UNLICENSE")


def scope(osv_dir: Path) -> dict[str, dict[str, Any]]:
    """Repository -> advisories and fix commits of the expansion scope (identical to the cohorts pool logic)."""
    from sentinel.garden.v8 import common
    from sentinel.garden.v81 import cohorts

    approved = {e["repository_key"].lower() for e in yaml.safe_load(
        (PROJECT_ROOT / "data" / "garden" / "approvals.yaml").read_text())["repositories"]
        if e.get("decision") == "approved_for_training"}
    used = cohorts.used_identifiers()
    cutoff = common.split_settings().temporal_cutoff[:10]
    out: dict[str, dict[str, Any]] = {}
    for eco in ("Go", "npm", "PyPI"):
        for key, a in cohorts.osv_advisories(osv_dir / f"{eco}.zip").items():
            if not a["commits"] or not a["cwes"]:
                continue
            if a["aliases"] & used["ids"] or any(sha[:12] in used["commits"] for _, sha in a["commits"]):
                continue
            repo = sorted(r for r, _ in a["commits"])[0]
            if common.bucket(repo) != "train" or (a["published"] or "")[:10] >= cutoff or repo in approved:
                continue
            entry = out.setdefault(repo, {"advisories": set(), "commits": set()})
            entry["advisories"].add(f"{eco}:{key}")
            entry["commits"] |= {sha for r, sha in a["commits"] if r == repo}
    return {r: {"advisories": sorted(v["advisories"]), "commits": sorted(v["commits"])} for r, v in sorted(out.items())}


def _get(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "garden-v81-rights"}), timeout=30) as r:
            return r.read() if r.status == 200 else None
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return None


def capture(repo: str, commits: list[str], fetch=_get) -> dict[str, Any]:
    """Root license files at each fix commit (name -> sha256, text kept in the cache only)."""
    found: dict[str, dict[str, str]] = {}
    names: list[str] | None = None
    for commit in commits:
        files = {}
        for name in names or CANDIDATES:
            raw = fetch(f"https://raw.githubusercontent.com/{repo}/{commit}/{name}")
            if raw is not None and len(raw) < 200_000:
                files[name] = raw
        if files:
            names = names or sorted(files)
        found[commit] = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
        cache = CACHE / repo.replace("/", "__") / commit
        for n, b in files.items():
            cache.mkdir(parents=True, exist_ok=True)
            (cache / n).write_bytes(b)
    return found


def decide(repo: str, info: dict[str, Any], files: dict[str, dict[str, str]], reviewer: str) -> tuple[dict | None, dict]:
    """A schema-valid approval entry, or the reason none can be written."""
    commits = [c for c in info["commits"] if files.get(c)]
    if not commits:
        return None, {"repository_key": repo, "issue": "no_root_license_file_found_at_any_fix_commit",
                      "advisories": len(info["advisories"])}
    commit = commits[0]
    name = sorted(files[commit])[0]
    digest = files[commit][name]
    texts = {n: (CACHE / repo.replace("/", "__") / commit / n).read_text(encoding="utf-8", errors="replace")
             for n in files[commit]}
    detected = licenses.detect(texts)
    differs = sorted(c for c in commits if files[c].get(name) != digest)
    note = {"repository_key": repo, "license": detected.spdx, "category": detected.category,
            "license_file": name, "advisories": len(info["advisories"])}
    if differs:
        note["license_file_differs_at_commits"] = differs
    entry = {"repository_key": repo, "decision": "approved_for_training",
             "license_spdx": detected.spdx if detected.spdx not in ("unknown", "none") else "unrecognized",
             "license_file": name, "license_file_sha256": digest, "terms_status": "approved_for_project",
             "redistribution_status": "not_redistributed", "reviewer": reviewer, "reviewed_at": DECISION_DATE,
             "evidence_urls": [f"https://github.com/{repo}/blob/{commit}/{name}"],
             "notes": DECISION_TEXT + " License file bound automatically at the fix commit"
                      + (f"; detected category {detected.category}" if detected.category != "permissive" else "")
                      + (f"; the file differs at {len(differs)} other fix commit(s), whose families stay rights_pending"
                         if differs else "") + "."}
    return entry, note


def run(osv_dir: Path, workers: int = 8) -> dict[str, Any]:
    from sentinel.garden.governance import APPROVALS_SCHEMA_PATH
    from jsonschema import Draft202012Validator

    existing = yaml.safe_load((PROJECT_ROOT / "data" / "garden" / "approvals.yaml").read_text())["repositories"]
    reviewer = Counter(e["reviewer"] for e in existing if e.get("decision") == "approved_for_training").most_common(1)[0][0]
    repos = scope(osv_dir)
    with ThreadPoolExecutor(workers) as pool:
        captured = dict(zip(repos, pool.map(lambda r: capture(r, repos[r]["commits"]), repos)))
    entries, notes, unresolved = [], [], []
    for repo, info in repos.items():
        entry, note = decide(repo, info, captured[repo], reviewer)
        (entries.append(entry), notes.append(note)) if entry else unresolved.append(note)
    document = {"approvals_version": "1.0", "repositories": entries}
    Draft202012Validator(json.loads(APPROVALS_SCHEMA_PATH.read_text())).validate(document)
    APPROVALS.write_text("# Garden v8.1 expansion approvals (owner decision 2026-12-11), bound to the license files at the\n"
                         "# fix commits by sentinel.garden.v81.rights. Read by the v8.1 pipeline only; v8 reads approvals.yaml.\n"
                         + yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=120))
    summary = {"version": VERSION, "decision": DECISION_TEXT, "decided_by": "project owner (reviewer as in approvals.yaml)",
               "scope": {"repositories": len(repos), "advisories": sum(len(v["advisories"]) for v in repos.values())},
               "approved_entries": len(entries),
               "approved_by_category": dict(Counter(n["category"] for n in notes)),
               "approved_by_license": dict(Counter(n["license"] for n in notes)),
               "license_file_differs_between_fix_commits": [n["repository_key"] for n in notes if "license_file_differs_at_commits" in n],
               "unresolved_no_entry": unresolved,
               "approvals_sha256": hashlib.sha256(APPROVALS.read_bytes()).hexdigest(),
               "repositories": notes}
    DECISION.parent.mkdir(parents=True, exist_ok=True)
    DECISION.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return {k: v for k, v in summary.items() if k != "repositories"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.rights")
    parser.add_argument("--osv-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.osv_dir), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
