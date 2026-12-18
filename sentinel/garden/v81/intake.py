"""Garden v8.1 Beta intake: new OSV advisories in already-approved repositories -> qualified Garden families.

Stages (each writes one machine-readable row per candidate, with a reason for every rejection):

1. discover   OSV snapshot -> advisories with a GitHub fix commit and a CWE, not used by any Garden dataset, Garden v8
              family or the ESS pilot, train-bucket repository, published before the temporal cutoff, repository in
              data/garden/approvals.yaml (the 516 of docs/GARDEN_V81_DATASET.md). Owner-approved repositories of
              data/garden/v81/approvals_v81.yaml join only with --second-wave (file-level review package first).
2. acquire    fetch the fix commit and its parent (no hooks, no filters, size cap), verify the revision (exists,
              actual first parent from the hashed commit object, commit date before the cutoff), extract the vulnerable and fixed trees (language
              sources, manifests, root licenses only) - the v8 acquisition code, unchanged.
3. localize   changed lines of non-test source files of the family language, mapped to the innermost function of
              the vulnerable file (sentinel.garden.code); at most 3 functions, each 4-150 lines.
4. rights     the approved license file must be unchanged at the used revision (sentinel.garden.v8.factory.rights).
5. build      the frozen v8 family builder (label-blind context, tiers B/C, grounded records, inferability gate).
              Tier A needs isolated execution of the upstream tests (Docker), which this stage never runs.
6. qualify    one family per advisory and per fix commit; near-duplicate exclusion (token 5-shingle Jaccard >= 0.85)
              against every v8 family, the frozen evaluation items and the ESS pilot; record contract checks.

Frozen reconstruction uses only the accepted family IDs and their pinned fix commits. It never writes under
data/garden/v81/intake/. A full file and record manifest comparison is required before publishing family caches.
New discovery and qualification are separate and write to a fresh runtime directory.

    ESS_TOKENIZER_JSON=... python -m sentinel.garden.v81.intake run --replay --second-wave
    ESS_TOKENIZER_JSON=... python -m sentinel.garden.v81.intake run --osv-dir DIR --output-dir runs/new-intake

Original discovery snapshots, verdicts and summaries remain immutable. Rejected candidates whose acquisition now
succeeds are considered only in a separate discovery report, never incorporated into Beta-2 by replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden import code as garden_code
from sentinel.garden.v8 import acquire, common, regress

VERSION = "sentinel-garden-v81-intake-1"
ACQUISITION_VERSION = "gv81-commit-object-parents-1"
RUNS = PROJECT_ROOT / "runs" / "garden_v81" / "intake"
DATA = PROJECT_ROOT / "data" / "garden" / "v81" / "intake"
MIN_FREE_BYTES = 6_000_000_000
MAX_FUNCTIONS, MIN_LINES, MAX_LINES = 3, 4, 150
# Diversity caps (decided 2026-12-11 after the first full run: 413 of the 516 candidates come from one repository).
# v8's largest repository contributes 12 families; the Beta keeps that ceiling so no single project dominates.
MAX_PROCESSED_PER_REPOSITORY, MAX_ACCEPTED_PER_REPOSITORY = 40, 12


def repository_rank(candidates: list[dict[str, Any]]) -> dict[str, int]:
    """Deterministic, label-blind order of the candidates within each repository (salted SHA-256)."""
    by_repo: dict[str, list[str]] = defaultdict(list)
    for c in candidates:
        by_repo[c["repository_key"]].append(c["candidate_id"])
    rank = {}
    for ids in by_repo.values():
        for i, cid in enumerate(sorted(ids, key=lambda x: hashlib.sha256(f"gv81-intake-rank:{x}".encode()).hexdigest())):
            rank[cid] = i
    return rank
ECOSYSTEM_LANGUAGES = {"Go": ("go",), "npm": ("javascript", "typescript"), "PyPI": ("python",)}
TEST_PATH = __import__("re").compile(r"(^|/)(tests?|__tests__|spec|specs|testing|testdata|fixtures?|examples?|docs?)/|"
                                     r"(_test\.go|\.test\.[cm]?[jt]sx?|\.spec\.[cm]?[jt]sx?|(^|/)test_[^/]*\.py|_test\.py)$")


def _write(path: Path, value: Any) -> None:
    """Atomic JSON write (temp file + rename): an interrupted write never leaves a partial artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, default=sorted) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------
# 1. discover
# ---------------------------------------------------------------------------------------------
def approved_repositories(second_wave: bool = False) -> set[str]:
    docs = [PROJECT_ROOT / "data" / "garden" / "approvals.yaml"]
    if second_wave:
        docs.append(PROJECT_ROOT / "data" / "garden" / "v81" / "approvals_v81.yaml")
    out = set()
    for d in docs:
        out |= {e["repository_key"].lower() for e in yaml.safe_load(d.read_text())["repositories"]
                if e.get("decision") == "approved_for_training"}
    return out


def owner_excluded_repositories(second_wave: bool = False) -> set[str]:
    """Second-wave repositories the owner excluded (approvals_v81.yaml decision `blocked`); none in the first wave."""
    if not second_wave:
        return set()
    doc = yaml.safe_load((PROJECT_ROOT / "data" / "garden" / "v81" / "approvals_v81.yaml").read_text())
    return {e["repository_key"].lower() for e in doc["repositories"] if e.get("decision") == "blocked"}


def v81_approvals() -> dict[str, dict[str, Any]]:
    doc = yaml.safe_load((PROJECT_ROOT / "data" / "garden" / "v81" / "approvals_v81.yaml").read_text())
    return {e["repository_key"].lower(): e for e in doc["repositories"] if e.get("decision") == "approved_for_training"}


def with_v81_rights(family: dict[str, Any], tree: Path, approvals: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The v8 factory reads data/garden/approvals.yaml only (so the frozen v8 export cannot change). A second-wave
    family it reports as not owner-approved is checked against its v8.1 approval instead: same rule, the reviewed
    license file must be unchanged at the used revision. Recomputed on every run, never cached, so a later owner
    decision takes effect."""
    rights = family.get("rights") or {}
    if family.get("status") != "built" or rights.get("reason") != "repository_not_owner_approved":
        return family
    entry = approvals.get(family["repository_key"].lower())
    if entry is None:
        return family
    allowed = {entry["license_file_sha256"], *entry.get("additional_license_file_sha256s", [])}
    path = tree / entry["license_file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if digest not in allowed:
        new = {"pool": "rights_pending", "reason": "approved_license_file_differs_at_used_revision",
               "license": entry["license_spdx"], "approvals": "approvals_v81.yaml"}
    else:
        new = {"pool": "approved", "license": entry["license_spdx"], "reviewer": entry["reviewer"],
               "reviewed_at": entry["reviewed_at"], "approvals": "approvals_v81.yaml"}
    return {**family, "rights": new}


def discover(osv_dir: Path, second_wave: bool = False) -> list[dict[str, Any]]:
    from sentinel.garden.v81 import cohorts

    from sentinel.garden.v81 import cohorts_v2

    used = cohorts.used_identifiers()
    approved = approved_repositories(second_wave)
    excluded = owner_excluded_repositories(second_wave)
    reserved_repos, reserved_ids = cohorts_v2.reserved()  # evaluation-reserved (owner decision): never training
    cutoff = common.split_settings().temporal_cutoff[:10]
    out = []
    for eco in ("Go", "npm", "PyPI"):
        for key, a in sorted(cohorts.osv_advisories(osv_dir / f"{eco}.zip").items()):
            if not a["commits"] or not a["cwes"]:
                continue
            if a["aliases"] & used["ids"] or any(sha[:12] in used["commits"] for _, sha in a["commits"]):
                continue
            repo = sorted(r for r, _ in a["commits"])[0]
            if repo in reserved_repos or a["aliases"] & reserved_ids:
                continue
            if common.bucket(repo) != "train" or (a["published"] or "")[:10] >= cutoff or repo not in approved | excluded:
                continue
            row = {"candidate_id": f"{eco}:{key}", "ecosystem": eco, "advisory": key,
                   "aliases": sorted(a["aliases"]), "repository_key": repo,
                   "commits": sorted(sha for r, sha in a["commits"] if r == repo),
                   "cwes": sorted(a["cwes"]), "published": a["published"]}
            if repo in excluded:
                row["owner_excluded"] = True  # recorded with a reason, never fetched
            out.append(row)
    return out


# ---------------------------------------------------------------------------------------------
# 2-3. acquire and localize
# ---------------------------------------------------------------------------------------------
def _changed_old_lines(gitdir: Path, parent: str, fix: str, path: str) -> list[tuple[int, int]]:
    from sentinel.garden.diff import parse_unified_diff

    diff = regress._git(gitdir, "diff", "-U0", "--no-renames", parent, fix, "--", path).stdout.decode(errors="replace")
    spans = []
    for h in parse_unified_diff(diff):
        start, count = h.old_start, h.old_count
        if count == 0:  # pure insertion: attach to the line before it (the guard is added inside that function)
            spans.append((max(start, 1), max(start, 1)))
        else:
            spans.append((start, start + count - 1))
    return spans


def language_of(path: str, ecosystem: str) -> str | None:
    lang = garden_code.language_of(path)
    return lang if lang in ECOSYSTEM_LANGUAGES[ecosystem] else None


def localize(gitdir: Path, parent: str, fix: str, changed: list[tuple[str, str]], ecosystem: str) -> dict[str, Any]:
    targets, notes = [], Counter()
    for status, path in changed:
        lang = language_of(path, ecosystem)
        if lang is None:
            continue
        if TEST_PATH.search(path) or garden_code.path_role(path) != "source":
            notes["non_source_change"] += 1
            continue
        if status != "M":
            notes[f"file_{status}"] += 1
            continue
        old = regress.show(gitdir, parent, path)
        if old is None:
            continue
        try:
            functions = garden_code.find_functions(lang, old)
        except Exception:  # noqa: BLE001 - unparsable source is a recorded rejection, never a guess
            notes["unparsable_vulnerable_file"] += 1
            continue
        hit: dict[tuple[int, int, str], int] = {}
        for a, b in _changed_old_lines(gitdir, parent, fix, path):
            fn = garden_code.innermost(functions, a, b)
            if fn is None:
                notes["change_outside_functions"] += 1
                continue
            hit[(fn.start, fn.end, fn.name)] = hit.get((fn.start, fn.end, fn.name), 0) + (b - a + 1)
        for (start, end, name), changed_lines in sorted(hit.items()):
            if not MIN_LINES <= end - start + 1 <= MAX_LINES:
                notes["function_length_out_of_range"] += 1
                continue
            text = "\n".join(old.split("\n")[start - 1:end])
            targets.append({"side": "vulnerable", "file_path": path, "lines": [start, end], "status": "exact",
                            "function": name, "language": lang, "changed_lines": changed_lines,
                            "garden_record_id": None, "garden_content_sha256": hashlib.sha256(text.encode()).hexdigest()})
    targets.sort(key=lambda t: (-t["changed_lines"], t["file_path"], t["lines"]))
    return {"targets": targets[:MAX_FUNCTIONS], "notes": dict(notes)}


def free_bytes() -> int:
    return shutil.disk_usage(PROJECT_ROOT).free


WINDOWS = ("before_cutoff", "after_cutoff", "any")


def acquire_candidate(c: dict[str, Any], *, cache_dir: Path | None = RUNS / "acquired", window: str = "before_cutoff",
                      prefix: str = "gv81-rt-") -> dict[str, Any]:
    """Hold the repository lease through localization and archive reads."""
    with regress.repository_lock(c["repository_key"]):
        return _acquire_candidate(c, cache_dir=cache_dir, window=window, prefix=prefix)


def _acquire_candidate(c: dict[str, Any], *, cache_dir: Path | None, window: str, prefix: str) -> dict[str, Any]:
    """Stages 2-3 for one candidate (first fix commit that localizes, in sorted order). `window` is the fix commit's
    date rule relative to the temporal cutoff (training: before it; the C2 cohort: after it); `cache_dir=None` keeps
    the result in memory only (sealed confirmation candidates)."""
    if window not in WINDOWS:
        raise ValueError(f"unknown date window {window}")
    path = cache_dir / (c["candidate_id"].replace(":", "__") + ".json") if cache_dir is not None else None
    binding = hashlib.sha256(json.dumps([ACQUISITION_VERSION, c, window, prefix], sort_keys=True).encode()).hexdigest()
    if path is not None and path.is_file():
        try:
            cached = json.loads(path.read_bytes())
            if cached.get("cache_binding") == binding and cached.get("status") == "localized":
                gitdir = regress.fetch(c["repository_key"], cached["fix"])
                parents = regress.commit_metadata(gitdir, cached["fix"])["parents"]
                family = {"family_id": cached["family_id"], "repository_key": c["repository_key"],
                          "fixed_revision": cached["fix"], "vulnerable_revision": cached["parent"], "language": cached["language"]}
                expected_id = prefix + hashlib.sha256(f"{c['repository_key']}@{cached['fix']}".encode()).hexdigest()[:16]
                if (parents[:1] == [cached["parent"]] and cached["fix"] in c["commits"]
                        and cached["family_id"] == expected_id and acquire.cached_family(family)):
                    loc = localize(gitdir, cached["parent"], cached["fix"],
                                   regress.changed(gitdir, cached["parent"], cached["fix"]), c["ecosystem"])
                    language = loc["targets"][0]["language"]
                    if (cached["language"] == language
                            and cached["targets"] == [t for t in loc["targets"] if t["language"] == language]
                            and acquire.acquire_family(family)["status"] == "acquired"):
                        return cached
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError):
            pass  # interrupted, legacy, transient or invalid cache: retry this candidate, preserving the evidence
        path.rename(path.with_name(path.name + f".invalid-{secrets.token_hex(8)}"))
    if free_bytes() < MIN_FREE_BYTES:
        return {"candidate_id": c["candidate_id"], "stage": "acquire", "status": "deferred", "reason": "disk_space_guard"}
    out: dict[str, Any] = {"candidate_id": c["candidate_id"], "repository_key": c["repository_key"], "attempts": [],
                           "cache_binding": binding}
    cutoff = common.parse_time(common.split_settings().temporal_cutoff)
    for fix in c["commits"]:
        attempt: dict[str, Any] = {"fix": fix}
        try:
            gitdir = regress.fetch(c["repository_key"], fix)
            parents = regress.commit_metadata(gitdir, fix)["parents"]
            if not parents:
                attempt["reason"] = "root_commit_without_parent"
                out["attempts"].append(attempt)
                continue
            parent = parents[0]  # first parent: for a merge commit, the merged change as a whole
            attempt["merge_commit"] = len(parents) > 1
            when = regress._git(gitdir, "show", "-s", "--format=%cI", fix).stdout.decode().strip()
            after = common.parse_time(when) >= cutoff
            if (window == "before_cutoff" and after) or (window == "after_cutoff" and not after):
                attempt["reason"] = "fix_committed_after_cutoff" if after else "fix_committed_before_cutoff"
                out["attempts"].append(attempt)
                continue
            changed = regress.changed(gitdir, parent, fix)
            loc = localize(gitdir, parent, fix, changed, c["ecosystem"])
            attempt.update({"parent": parent, "committed_at": when, "localization": loc["notes"]})
            if not loc["targets"]:
                attempt["reason"] = "no_function_level_change_in_family_language"
                out["attempts"].append(attempt)
                continue
            language = loc["targets"][0]["language"]
            family_id = prefix + hashlib.sha256(f"{c['repository_key']}@{fix}".encode()).hexdigest()[:16]
            acquired = acquire.acquire_family({"family_id": family_id, "repository_key": c["repository_key"],
                                               "fixed_revision": fix, "vulnerable_revision": parent, "language": language})
            if acquired.get("status") != "acquired":
                attempt["reason"] = "tree_extraction_failed"
                attempt["error"] = acquired.get("error")
                out["attempts"].append(attempt)
                continue
            out.update({"status": "localized", "family_id": family_id, "fix": fix, "parent": parent,
                        "committed_at": when, "language": language,
                        "targets": [t for t in loc["targets"] if t["language"] == language]})
            out["attempts"].append(attempt)
            break
        except Exception as exc:  # noqa: BLE001 - network/source failures are recorded per attempt
            attempt["reason"] = f"source_unavailable:{type(exc).__name__}"
            attempt["error"] = str(exc)
            out["attempts"].append(attempt)
    if out.get("status") != "localized":
        out.update({"status": "rejected", "stage": "acquire_or_localize",
                    "reason": out["attempts"][-1].get("reason") if out["attempts"] else "no_fix_commit"})
    if path is not None:
        _write(path, out)
    return out


# ---------------------------------------------------------------------------------------------
# 4-6. rights, build, qualify
# ---------------------------------------------------------------------------------------------
def spec_for(c: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
    cves = sorted(x for x in c["aliases"] if x.startswith("CVE-"))
    return {"family_id": a["family_id"], "source": f"garden-v81-osv-{c['ecosystem'].lower()}",
            "repository_key": c["repository_key"], "language": a["language"],
            "split": common.split_for(c["repository_key"], a["committed_at"]), "advisories": [c["advisory"]],
            "cves": cves, "fix_commits": [a["fix"]], "fix_committed_at": a["committed_at"],
            "primary_cwe": c["cwes"][0] if c["cwes"] else None, "cwes": c["cwes"],
            "case_root": str(acquire.TREES / a["fix"]), "acquired": True,
            "targets": [{k: t[k] for k in ("side", "file_path", "lines", "status", "function", "garden_record_id",
                                           "garden_content_sha256")} for t in a["targets"]],
            "verification_file": None, "verification_kind": "upstream_regression_test"}


def build_candidate(c: dict[str, Any], a: dict[str, Any], names: dict[str, str], *, family_dir: Path | None = None) -> dict[str, Any]:
    from sentinel.garden.v8 import factory

    spec = spec_for(c, a)
    key = hashlib.sha256(json.dumps([VERSION, spec], sort_keys=True).encode()).hexdigest()
    path = (family_dir or RUNS / "families") / f"{a['family_id']}.json"
    if path.is_file():
        existing = json.loads(path.read_text())
        if existing.get("spec_sha256") == key:
            return existing
    result = {**factory.build_one(spec, names), "spec_sha256": key, "candidate_id": c["candidate_id"]}
    _write(path, result)
    return result


def _code_shingles(language: str, code: str) -> set[int]:
    return garden_code.shingles(garden_code.normalized_tokens(language, code))


def reference_shingles() -> list[tuple[str, set[int]]]:
    """Every function the new families must not duplicate: v8 families (both sides), frozen evaluation items, ESS."""
    from sentinel.garden.v81 import forensics

    refs = []
    for path in sorted((common.RUNS / "families").glob("*.json")):
        f = json.loads(path.read_text())
        for r in f.get("records") or []:
            if r.get("task", "detection") == "detection" and r.get("messages"):
                code = r["messages"][1]["content"].split("\nCode:\n", 1)[-1]
                refs.append((f["family_id"], _code_shingles(f["language"], code)))
    for loader in (forensics.v8_validation_cohort, forensics.ess_cohort):
        try:
            _, inputs = loader()
        except (OSError, ValueError):
            continue
        for v in inputs.values():
            refs.append(("evaluation", _code_shingles(v["language"].lower(), v["code"])))
    return refs


def qualify(built: list[dict[str, Any]], refs: list[tuple[str, set[int]]],
            priority: dict[str, int] | None = None) -> dict[str, dict[str, Any]]:
    """Deterministic: one family per advisory, then near-duplicate exclusion in (priority, family-id) order. The
    priority keeps earlier waves first, so a later wave never displaces an already-frozen family."""
    out: dict[str, dict[str, Any]] = {}
    seen_advisory: set[str] = set()
    accepted_shingles: list[tuple[str, set[int]]] = []
    per_repository: Counter = Counter()
    for f in sorted(built, key=lambda f: ((priority or {}).get(f["family_id"], 0), f["family_id"])):
        if f.get("status") != "built":
            out[f["family_id"]] = {"status": "rejected", "stage": "build", "reason": f.get("reason")}
            continue
        if f["rights"]["pool"] != "approved":
            out[f["family_id"]] = {"status": "rejected", "stage": "rights", "reason": f["rights"].get("reason")}
            continue
        if f["split"] != "train":
            out[f["family_id"]] = {"status": "rejected", "stage": "split", "reason": f"split_{f['split']}"}
            continue
        if set(f["advisories"]) & seen_advisory:
            out[f["family_id"]] = {"status": "rejected", "stage": "dedup", "reason": "advisory_already_has_a_family"}
            continue
        vuln = [r for r in f["records"] if r.get("variant") == "vulnerable" and r.get("task") == "detection"]
        code = vuln[0]["messages"][1]["content"].split("\nCode:\n", 1)[-1] if vuln else ""
        sh = _code_shingles(f["language"], code)
        dup = next((rid for rid, other in refs + accepted_shingles if other and sh and garden_code.jaccard(sh, other) >= 0.85),
                   None)
        if dup is not None:
            out[f["family_id"]] = {"status": "rejected", "stage": "dedup",
                                   "reason": "near_duplicate_of_evaluation_item" if dup == "evaluation" else "near_duplicate_of_existing_family"}
            continue
        if per_repository[f["repository_key"]] >= MAX_ACCEPTED_PER_REPOSITORY:
            out[f["family_id"]] = {"status": "rejected", "stage": "diversity_cap", "reason": "repository_family_cap"}
            continue
        per_repository[f["repository_key"]] += 1
        seen_advisory |= set(f["advisories"])
        accepted_shingles.append((f["family_id"], sh))
        out[f["family_id"]] = {"status": "accepted", "tier": f["tier"]}
    return out


DISCOVERED = DATA / "discovered.json"
SECOND_WAVE = "second_wave"  # its own directory: a second-wave run never overwrites the frozen Beta's intake record


def output_dir(second_wave: bool) -> Path:
    return DISCOVERED.parent / SECOND_WAVE if second_wave else DISCOVERED.parent


def snapshot_digests(osv_dir: Path) -> dict[str, str]:
    return {eco: hashlib.sha256((osv_dir / f"{eco}.zip").read_bytes()).hexdigest()
            for eco in ("Go", "npm", "PyPI") if (osv_dir / f"{eco}.zip").is_file()}


def discovered_candidates(osv_dir: Path | None, second_wave: bool, replay: bool,
                          *, record_dir: Path | None = None) -> list[dict[str, Any]]:
    """The candidate list of a run: discovered from an OSV snapshot (and recorded with its digests, public metadata
    only), or with replay=True the recorded list itself, so another host rebuilds the same Beta without the snapshot
    (OSV snapshots are regenerated continuously and cannot be downloaded again in identical form)."""
    recorded = output_dir(second_wave) / DISCOVERED.name
    if replay:
        if not recorded.is_file():
            raise SystemExit(f"--replay needs the recorded candidate list {recorded}")
        doc = json.loads(recorded.read_text())
        if doc.get("version") != VERSION or doc.get("second_wave") != second_wave:
            raise SystemExit(f"the recorded candidate list is {doc.get('version')} second_wave={doc.get('second_wave')}; "
                             f"this run is {VERSION} second_wave={second_wave}")
        return doc["candidates"]
    if osv_dir is None:
        raise SystemExit("--osv-dir or --replay is required")
    recorded = (record_dir or RUNS / "discovery") / DISCOVERED.name
    if recorded.exists():
        raise SystemExit(f"discovery output already exists: {recorded}; choose a new output directory")
    discovered = discover(osv_dir, second_wave)
    _write(recorded, {"version": VERSION, "second_wave": second_wave, "osv_snapshots_sha256": snapshot_digests(osv_dir),
                        "candidates": discovered})
    return discovered


def run(osv_dir: Path | None, workers: int = 4, limit: int | None = None, second_wave: bool = False, log=print,
        replay: bool = False, output: Path | None = None) -> dict[str, Any]:
    from sentinel.garden.v8 import factory
    from sentinel.ess.patcheval import SourceError

    if replay:
        if not second_wave or limit is not None or output is not None or osv_dir is not None:
            raise SystemExit("frozen replay requires --second-wave, no limit, output override or OSV discovery")
        from sentinel.garden.v81 import replay as frozen_replay
        return frozen_replay.reconstruct(log)
    destination = output or RUNS / "discoveries" / secrets.token_hex(12)
    if destination.resolve().is_relative_to((PROJECT_ROOT / "data").resolve()):
        raise SystemExit("new discovery output must be outside frozen metadata under data/")
    if destination.exists():
        raise SystemExit("discovery output exists; choose a fresh directory")
    discovered = discovered_candidates(osv_dir, second_wave, False, record_dir=destination)[:limit]
    owner_excluded = [c for c in discovered if c.get("owner_excluded")]
    discovered = [c for c in discovered if not c.get("owner_excluded")]
    rank = repository_rank(discovered)
    capped = [c for c in discovered if rank[c["candidate_id"]] >= MAX_PROCESSED_PER_REPOSITORY]
    candidates = [c for c in discovered if rank[c["candidate_id"]] < MAX_PROCESSED_PER_REPOSITORY]
    stages: dict[str, Counter] = defaultdict(Counter)
    stages["discover"]["candidates"] = len(discovered) + len(owner_excluded)
    if owner_excluded:
        stages["rights"]["owner_excluded_repository"] = len(owner_excluded)
    stages["diversity_cap"]["repository_candidate_cap"] = len(capped)
    lock = threading.Lock()
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_repo[c["repository_key"]].append(c)
    acquired: dict[str, dict[str, Any]] = {}

    def repo_job(repo: str) -> None:
        for c in by_repo[repo]:
            a = acquire_candidate(c)
            with lock:
                acquired[c["candidate_id"]] = a
                if len(acquired) % 25 == 0:
                    log(f"[v81-intake] acquired {len(acquired)}/{len(candidates)}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(repo_job, sorted(by_repo)))
    try:
        names = factory._cwe_names()
    except SourceError:
        names = factory.mitre_cwe_names()
    built = []
    rows = [{"candidate_id": c["candidate_id"], "status": "rejected", "stage": "diversity_cap",
             "reason": "repository_candidate_cap"} for c in capped]
    rows += [{"candidate_id": c["candidate_id"], "status": "rejected", "stage": "rights",
              "reason": "owner_excluded_repository"} for c in owner_excluded]
    first_wave = approved_repositories(False)
    v81 = v81_approvals() if second_wave else {}
    priority: dict[str, int] = {}
    for c in candidates:
        a = acquired[c["candidate_id"]]
        if a.get("status") != "localized":
            stages["acquire_or_localize"][a.get("reason", "unknown").split(":")[0]] += 1
            rows.append({"candidate_id": c["candidate_id"], "status": "rejected", "stage": a.get("stage", "acquire"),
                         "reason": a.get("reason")})
            continue
        stages["acquire_or_localize"]["localized"] += 1
        f = build_candidate(c, a, names, family_dir=destination / "families")
        if second_wave:
            f = with_v81_rights(f, acquire.TREES / a["fix"] / "vulnerable", v81)
        priority[f["family_id"]] = 0 if c["repository_key"].lower() in first_wave else 1
        built.append(f)
        rows.append({"candidate_id": c["candidate_id"], "family_id": a["family_id"], "status": "built_pending_qualification"})
    verdicts = qualify(built, reference_shingles(), priority)
    from sentinel.garden.v81 import cohorts_v2
    reserved_repos, reserved_ids = cohorts_v2.reserved()
    for c in candidates:
        fid = acquired[c["candidate_id"]].get("family_id")
        if (verdicts.get(fid, {}).get("status") == "accepted"
                and (c["repository_key"].lower() in reserved_repos
                     or reserved_ids.intersection([c["advisory"], *c["aliases"]]))):
            raise SystemExit("a replayed training family conflicts with the v2 reservation")
    for row in rows:
        if row.get("family_id") in verdicts:
            row.update(verdicts[row["family_id"]])
    for f in built:
        v = verdicts[f["family_id"]]
        stages[v.get("stage", "accepted")][v.get("reason") or f"tier_{v.get('tier')}"] += 1
    summary = {"version": VERSION, "second_wave": second_wave, "stages": {k: dict(v) for k, v in stages.items()},
               "accepted": sum(v["status"] == "accepted" for v in verdicts.values()),
               "accepted_by_tier": dict(Counter(v["tier"] for v in verdicts.values() if v["status"] == "accepted"))}
    _write(destination / "candidates.json", sorted(rows, key=lambda r: r["candidate_id"]))
    _write(destination / "summary.json", summary)
    return {**summary, "output": str(destination), "mode": "new_discovery_only"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.intake")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    source = r.add_mutually_exclusive_group(required=True)
    source.add_argument("--osv-dir", type=Path)
    source.add_argument("--replay", action="store_true",
                        help="use the recorded candidate list data/garden/v81/intake/discovered.json (no OSV snapshot)")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int)
    r.add_argument("--second-wave", action="store_true", help="also the owner-approved repositories of approvals_v81.yaml")
    r.add_argument("--output-dir", type=Path, help="fresh directory under runs/ for new discovery only")
    d = sub.add_parser("discover")
    d.add_argument("--osv-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "discover":
        rows = discover(args.osv_dir)
        print(json.dumps({"candidates": len(rows), "by_ecosystem": Counter(r["ecosystem"] for r in rows)}, indent=1))
        return 0
    print(json.dumps(run(args.osv_dir, args.workers, args.limit, args.second_wave, replay=args.replay, output=args.output_dir), indent=1,
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
