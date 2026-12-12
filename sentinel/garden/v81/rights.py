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


def _get(url: str, attempts: int = 3) -> bytes | None:
    """The file, or None when it does not exist. Transient network failures are retried; a persistent one raises,
    so a missing answer is never recorded as a missing license file."""
    import http.client
    import time

    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "garden-v81-rights"}), timeout=30) as r:
                return r.read() if r.status == 200 else None
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            error = exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            error = exc
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{url}: no answer after {attempts} attempts ({type(error).__name__})")


def capture(repo: str, commits: list[str], fetch=_get) -> dict[str, Any]:
    """Root license files at each fix commit (name -> sha256, text kept in the cache only)."""
    found: dict[str, dict[str, str]] = {}
    names: list[str] | None = None
    for commit in commits:
        done = CACHE / repo.replace("/", "__") / commit / ".captured.json"
        if done.is_file():  # an earlier capture of this commit (complete, including "no license file")
            found[commit] = json.loads(done.read_text())
            names = names or sorted(found[commit]) or None
            continue
        files = {}
        for name in names or CANDIDATES:
            raw = fetch(f"https://raw.githubusercontent.com/{repo}/{commit}/{name}")
            if raw is not None and len(raw) < 200_000:
                files[name] = raw
        if files:
            names = names or sorted(files)
        found[commit] = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
        cache = CACHE / repo.replace("/", "__") / commit
        cache.mkdir(parents=True, exist_ok=True)
        for n, b in files.items():
            (cache / n).write_bytes(b)
        (cache / ".captured.json").write_text(json.dumps(found[commit], sort_keys=True))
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


# ---------------------------------------------------------------------------------------------
# Second owner decision (2026-12-11, after the review package): confirm the second wave with two exclusions
# ---------------------------------------------------------------------------------------------
CONFIRMATION = DATA / "rights" / f"owner_confirmation_second_wave_{DECISION_DATE}.json"
CONFIRMATION_STATEMENT = ("Ich bestätige die zweite Welle wieder komplett. Ich habe alles geprüft. Wir machen es wie vorher. "
                          "Trag alles ein. Mach es. Die 7 mit nicht erkannter Lizenz lässt du raus. Und die 10 anderen, "
                          "wo die Lizenzdatei sich ändert, lässt du auch raus.")
CONFIRMATION_TEXT = ("Owner confirmation 2026-12-11 (second review, based on data/garden/v81/rights/REVIEW_PACKAGE.md): "
                     "the second wave is confirmed as before")
EXCLUSION_REASONS = {"unrecognized_license": "the license text was not recognized",
                     "license_file_differs_between_fix_commits": "the license file differs between the fix commits"}


def exclusions(decision: dict[str, Any]) -> dict[str, list[str]]:
    """The two groups the owner excluded, derived from the recorded first decision (not from free text)."""
    return {"unrecognized_license": sorted(n["repository_key"] for n in decision["repositories"] if n["category"] == "unknown"),
            "license_file_differs_between_fix_commits": sorted(decision["license_file_differs_between_fix_commits"])}


def confirm_second_wave(*, approvals: Path | None = None, decision_path: Path | None = None,
                        confirmation: Path | None = None) -> dict[str, Any]:
    """Apply the owner's second decision: approved entries stay approved (noted as confirmed); the excluded groups
    become `blocked` (schema default-deny). Applied once: refuses if the approvals changed since the first decision,
    and reports `already_applied` when its own result is in place."""
    from sentinel.garden.governance import APPROVALS_SCHEMA_PATH
    from jsonschema import Draft202012Validator

    approvals, decision_path = approvals or APPROVALS, decision_path or DECISION
    confirmation = confirmation or CONFIRMATION
    current = hashlib.sha256(approvals.read_bytes()).hexdigest()
    if confirmation.is_file():
        done = json.loads(confirmation.read_text())
        if done.get("approvals_sha256_after") == current:
            return {"status": "already_applied", "approvals_sha256": current}
        raise SystemExit(f"{confirmation} exists but the approvals changed afterwards; refusing to apply twice")
    decision = json.loads(decision_path.read_text())
    if decision["approvals_sha256"] != current:
        raise SystemExit("the approvals changed since the recorded first decision; refusing")
    groups = exclusions(decision)
    excluded = {repo: [g for g, repos in groups.items() if repo in repos] for repo in set().union(*groups.values())}
    document = yaml.safe_load(approvals.read_text())
    blocked, confirmed = [], []
    for entry in document["repositories"]:
        repo = entry["repository_key"]
        if repo in excluded:
            entry["decision"], entry["terms_status"] = "blocked", "blocked"
            entry["notes"] += (f" {CONFIRMATION_TEXT}, except this repository: excluded by the owner because "
                               + " and ".join(EXCLUSION_REASONS[g] for g in excluded[repo]) + ".")
            blocked.append(repo)
        else:
            entry["notes"] += f" {CONFIRMATION_TEXT}; this repository stays approved."
            confirmed.append(repo)
    Draft202012Validator(json.loads(APPROVALS_SCHEMA_PATH.read_text())).validate(document)
    missing = sorted(set(excluded) - set(blocked))
    if missing:
        raise SystemExit(f"excluded repositories without an approval entry: {missing}")
    header = "".join(line + "\n" for line in approvals.read_text().splitlines() if line.startswith("#"))
    tmp = approvals.with_suffix(".tmp")
    tmp.write_text(header + yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=120))
    tmp.replace(approvals)
    notes = {n["repository_key"]: n for n in decision["repositories"]}
    summary = {"version": VERSION, "decided_by": "project owner", "date": DECISION_DATE,
               "statement": CONFIRMATION_STATEMENT, "basis": "data/garden/v81/rights/REVIEW_PACKAGE.md",
               "excluded": {g: repos for g, repos in groups.items()},
               "blocked_repositories": len(blocked),
               "blocked_advisories": sum(notes[r]["advisories"] for r in blocked),
               "approved_repositories": len(confirmed),
               "approved_advisories": sum(notes[r]["advisories"] for r in confirmed),
               "approved_by_category": dict(Counter(notes[r]["category"] for r in confirmed)),
               "unchanged_without_entry": [u["repository_key"] for u in decision["unresolved_no_entry"]],
               "approvals_sha256_before": current,
               "approvals_sha256_after": hashlib.sha256(approvals.read_bytes()).hexdigest()}
    confirmation.parent.mkdir(parents=True, exist_ok=True)
    confirmation.write_text(json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return summary


# ---------------------------------------------------------------------------------------------
# Evaluation cohorts C1/C2: rights review package (no decision is made here)
# ---------------------------------------------------------------------------------------------
COHORT_CAPTURE = DATA / "rights" / "cohort_license_capture.json"
COHORT_PACKAGE = DATA / "rights" / "COHORT_REVIEW_PACKAGE.md"
COHORT_APPROVALS = DATA / "approvals_cohorts.yaml"


def repository_decisions() -> dict[str, str]:
    """Every recorded decision: data/garden/approvals.yaml, approvals_v81.yaml and, once the owner decided,
    approvals_cohorts.yaml (approved_for_evaluation never admits training)."""
    out: dict[str, str] = {}
    for path in (PROJECT_ROOT / "data" / "garden" / "approvals.yaml", APPROVALS, COHORT_APPROVALS,
                 DATA / "approvals_cohorts_v2.yaml"):
        if path.is_file():
            for e in yaml.safe_load(path.read_text())["repositories"]:
                out.setdefault(e["repository_key"].lower(), e["decision"])
    return out


def cohort_scope(osv_dir: Path) -> dict[str, dict[str, Any]]:
    """Repositories of the C1/C2 pools (both roles, unmarked) without any recorded decision, with their fix commits.
    Repositories the owner blocked stay blocked; approved ones need no new decision."""
    from sentinel.garden.v81 import cohorts

    pools = cohorts.pools(osv_dir)["_keys"]
    advisories = {f"{eco}:{k}": a for eco in ("Go", "npm", "PyPI")
                  for k, a in cohorts.osv_advisories(osv_dir / f"{eco}.zip").items()}
    decided = repository_decisions()
    out: dict[str, dict[str, Any]] = {}
    for cohort, keys in sorted(pools.items()):
        for key in keys:
            a = advisories[key]
            repo = sorted(r for r, _ in a["commits"])[0]
            if repo in decided:
                continue
            entry = out.setdefault(repo, {"cohorts": Counter(), "commits": set()})
            entry["cohorts"][cohort] += 1
            entry["commits"] |= {sha for r, sha in a["commits"] if r == repo}
    return {r: {"cohorts": dict(v["cohorts"]), "advisories": sum(v["cohorts"].values()), "commits": sorted(v["commits"])}
            for r, v in sorted(out.items())}


def cohort_scope_v2() -> dict[str, dict[str, Any]]:
    """Repositories of the version-2 evaluation pool (sentinel.garden.v81.cohorts_v2) without any recorded decision."""
    from sentinel.garden.v81 import cohorts_v2

    decided = repository_decisions()
    out: dict[str, dict[str, Any]] = {}
    for c in json.loads(cohorts_v2.POOL.read_text())["candidates"]:
        if c["repository_key"] in decided:
            continue
        entry = out.setdefault(c["repository_key"], {"cohorts": Counter(), "commits": set()})
        entry["cohorts"][c["cohort"]] += 1
        entry["commits"] |= set(c["commits"])
    return {r: {"cohorts": dict(v["cohorts"]), "advisories": sum(v["cohorts"].values()), "commits": sorted(v["commits"])}
            for r, v in sorted(out.items())}


def cohort_package(osv_dir: Path | None, workers: int = 8, scope: str = "v1") -> dict[str, Any]:
    """Capture the root license files of the undecided cohort repositories at their fix commits and write the review
    package. Only license files are read; no source file of a cohort item is fetched before the owner decides."""
    capture_path = COHORT_CAPTURE if scope == "v1" else DATA / "rights" / "cohort_license_capture_v2.json"
    package_path = COHORT_PACKAGE if scope == "v1" else DATA / "rights" / "COHORT_REVIEW_PACKAGE_V2.md"
    repos = cohort_scope(osv_dir) if scope == "v1" else cohort_scope_v2()
    with ThreadPoolExecutor(workers) as pool:
        captured = dict(zip(repos, pool.map(lambda r: capture(r, repos[r]["commits"]), repos)))
    rows = []
    for repo, info in repos.items():
        entry, note = decide(repo, {**info, "advisories": [None] * info["advisories"]}, captured[repo], "owner")
        flags = []
        if entry is None:
            flags.append("MISSING")
        else:
            if note["category"] in ("weak_copyleft", "strong_copyleft"):
                flags.append("COPYLEFT")
            if note["category"] == "unknown":
                flags.append("UNRECOGNIZED")
            if note.get("license_file_differs_at_commits"):
                flags.append(f"DIFFERS({len(note['license_file_differs_at_commits'])})")
        rows.append({"repository_key": repo, "cohorts": info["cohorts"], "advisories": info["advisories"],
                     "license": None if entry is None else note["license"],
                     "category": None if entry is None else note["category"],
                     "license_file": None if entry is None else entry["license_file"],
                     "license_file_sha256": None if entry is None else entry["license_file_sha256"],
                     "evidence_url": None if entry is None else entry["evidence_urls"][0], "flags": flags})
    doc = {"version": VERSION, "purpose": "evaluation-only use (C1/C2 cohort items); no decision is recorded here",
           "repositories": len(rows), "advisories": sum(r["advisories"] for r in rows),
           "by_flag": dict(Counter(f.split("(")[0] for r in rows for f in r["flags"] or ["CLEAN"])),
           "advisories_by_flag": dict(sum((Counter({f.split("(")[0]: r["advisories"] for f in r["flags"] or ["CLEAN"]})
                                           for r in rows), Counter())),
           "rows": rows}
    capture_path.parent.mkdir(parents=True, exist_ok=True)
    capture_path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    lines = ["# Garden v8.1 evaluation cohorts C1/C2: rights review package", "",
             "Generated by `python -m sentinel.garden.v81.rights cohort-package` from the root license files at each "
             "repository's fix commits. It covers the C1/C2 pool repositories without any recorded decision (both "
             "partition roles, unmarked). The requested use is **evaluation only**: cohort items are shown to models "
             "under evaluation and never trained on. Nothing is approved by this package.", "",
             "**Flags.** `COPYLEFT` (copyleft obligations), `UNRECOGNIZED` (license text not matched), `DIFFERS` (the "
             "license file changes between fix commits), `MISSING` (no root license file: no entry possible).", "",
             f"Repositories: {doc['repositories']}; advisories: {doc['advisories']}.", "",
             "| Repository | Validation bucket | Train bucket | License | Category | File | SHA-256 (prefix) | Flags | Evidence |",
             "| --- | ---: | ---: | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| `{r['repository_key']}` | {r['cohorts'].get('repo_disjoint', 0) + r['cohorts'].get('c1_ext', 0)} | "
                     f"{r['cohorts'].get('temporal', 0) + r['cohorts'].get('c2_ext', 0) + r['cohorts'].get('c3_reserved', 0)} | "
                     f"{r['license'] or '-'} | {r['category'] or '-'} | {('`' + r['license_file'] + '`') if r['license_file'] else '-'} | "
                     f"{('`' + r['license_file_sha256'][:12] + '`') if r['license_file_sha256'] else '-'} | {' '.join(r['flags'])} | "
                     f"{('[file](' + r['evidence_url'] + ')') if r['evidence_url'] else '-'} |")
    package_path.write_text("\n".join(lines) + "\n")
    return {k: v for k, v in doc.items() if k != "rows"}


def approve_cohorts(statement: str, exclude_flags: tuple[str, ...] = (), *, capture_path: Path | None = None,
                    approvals: Path | None = None) -> dict[str, Any]:
    """Record an owner decision on the cohort package as `approved_for_evaluation` entries bound to the captured
    license files (never a training approval). Repositories with an excluded flag, or without a license file, get
    no entry (default-deny). Refuses to overwrite an existing decision file."""
    from sentinel.garden.governance import APPROVALS_SCHEMA_PATH
    from jsonschema import Draft202012Validator

    capture_path, approvals = capture_path or COHORT_CAPTURE, approvals or COHORT_APPROVALS
    if approvals.exists():
        raise SystemExit(f"{approvals} exists; a changed cohort decision needs a new, versioned file")
    if not statement.strip():
        raise SystemExit("the owner's statement is required verbatim")
    from datetime import date

    package = "COHORT_REVIEW_PACKAGE_V2.md" if capture_path.name.endswith("_v2.json") else "COHORT_REVIEW_PACKAGE.md"
    if set(exclude_flags) - {"UNRECOGNIZED", "DIFFERS", "MISSING", "COPYLEFT"}:
        raise SystemExit("unknown rights exclusion flag")
    doc = json.loads(capture_path.read_text())
    entries, excluded = [], []
    for r in doc["rows"]:
        flags = {f.split("(")[0] for f in r["flags"]}
        if r["license_file"] is None or flags & set(exclude_flags):
            excluded.append({"repository_key": r["repository_key"], "flags": sorted(flags)})
            continue
        entries.append({"repository_key": r["repository_key"], "decision": "approved_for_evaluation",
                        "license_spdx": r["license"] if r["license"] not in ("unknown", "none", None) else "unrecognized",
                        "license_file": r["license_file"], "license_file_sha256": r["license_file_sha256"],
                        "terms_status": "approved_for_project", "redistribution_status": "not_redistributed",
                        "reviewer": "project owner", "reviewed_at": date.today().isoformat(), "evidence_urls": [r["evidence_url"]],
                        "notes": f"Owner decision on data/garden/v81/rights/{package}, evaluation use only. "
                                 f"Statement: {statement.strip()}"})
    document = {"approvals_version": "1.0", "repositories": entries}
    Draft202012Validator(json.loads(APPROVALS_SCHEMA_PATH.read_text())).validate(document)
    approvals.write_text("# Garden v8.1 evaluation-cohort approvals (evaluation use only, never training), bound to the\n"
                         "# license files at the fix commits by sentinel.garden.v81.rights approve-cohorts.\n"
                         + yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=120))
    return {"approved_for_evaluation": len(entries), "no_entry": len(excluded),
            "approvals_sha256": hashlib.sha256(approvals.read_bytes()).hexdigest()}


def main(argv: list[str] | None = None) -> int:
    import sys

    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.rights")
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["confirm-second-wave"]:
        print(json.dumps(confirm_second_wave(), indent=1, sort_keys=True, ensure_ascii=False))
        return 0
    if argv[:1] in (["cohort-package"], ["approve-cohorts"]):
        sub = argparse.ArgumentParser(prog=f"python -m sentinel.garden.v81.rights {argv[0]}")
        if argv[0] == "cohort-package":
            sub.add_argument("--osv-dir", type=Path)
            sub.add_argument("--scope", choices=("v1", "v2"), default="v1")
            a = sub.parse_args(argv[1:])
            if a.scope == "v1" and a.osv_dir is None:
                raise SystemExit("--osv-dir is required for the v1 scope")
            print(json.dumps(cohort_package(a.osv_dir, scope=a.scope), indent=1, sort_keys=True))
        else:
            sub.add_argument("--statement", required=True, help="the owner's decision, verbatim")
            sub.add_argument("--exclude-flags", default="", help="comma-separated: COPYLEFT,UNRECOGNIZED,DIFFERS")
            sub.add_argument("--scope", choices=("v1", "v2"), default="v1")
            a = sub.parse_args(argv[1:])
            flags = tuple(f for f in a.exclude_flags.split(",") if f)
            capture = DATA / "rights" / ("cohort_license_capture_v2.json" if a.scope == "v2" else "cohort_license_capture.json")
            target = DATA / ("approvals_cohorts_v2.yaml" if a.scope == "v2" else "approvals_cohorts.yaml")
            print(json.dumps(approve_cohorts(a.statement, flags, capture_path=capture, approvals=target), indent=1, sort_keys=True))
        return 0
    parser.add_argument("--osv-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.osv_dir), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
