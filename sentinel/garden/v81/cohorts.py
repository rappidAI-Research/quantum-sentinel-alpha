"""Garden v8.1 Phase C: independent evaluation cohorts — statistical sizing, candidate pools and sealing.

1. **Sizing** (`power`): the family count each pre-registered v8.1 criterion needs, derived from the standard
   errors that the completed Garden v8 evaluations actually produced (paired family-cluster bootstrap,
   data/garden/v81/audit/integrity.json), plus the negatives needed to report an FPR with a given precision.
2. **Pools** (`pools`): from public OSV snapshots (Go, npm, PyPI), the advisories with a GitHub fix commit and a
   CWE that no Garden dataset, Garden v8 family or ESS pilot has ever used, by repository bucket of the frozen
   split policy and by temporal cutoff. Holdout-bucket advisories are counted as excluded and never listed.
3. **Sealing** (`seal`): the evaluation-eligible advisories of two new cohorts are partitioned deterministically
   into calibration and a sealed confirmation cohort, BEFORE any item is built or any v8.1 model trained.
   Development uses the historical cohorts (v8 validation families, ESS pilot, Garden v6), which are
   diagnostic after their repeated use. Only SHA-256 commitments of the confirmation members are committed;
   tooling re-derives the members only through `unseal` (GARDEN_V81_UNSEAL_APPROVED=1, after the bound training
   plan finished). The salt is public, so this is a pre-commitment that makes later changes of the cohort
   detectable, not secrecy. The cohorts lie in validation-bucket repositories or the temporal quarantine, which
   the frozen split policy never admits to training.

   - C1 `repo_disjoint`: new advisories in validation-bucket repositories (before and after the cutoff);
   - C2 `temporal`: new post-cutoff advisories of train-bucket repositories (temporal quarantine): never trained
     on, after the foundations' release, but repository-overlapping, so always reported separately.

No code is read here; only identifiers and metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT

VERSION = "sentinel-garden-v81-cohorts-1"
DATA = PROJECT_ROOT / "data" / "garden" / "v81"
INTEGRITY = DATA / "audit" / "integrity.json"
SEAL = DATA / "cohorts" / "sealed_commitments.json"
POOLS = DATA / "cohorts" / "pools.json"
POWER = DATA / "cohorts" / "power.json"
UNSEAL = "GARDEN_V81_UNSEAL_APPROVED"
SALT = "gv81-cohort-partition-v1"
COMMIT = re.compile(r"https://github\.com/([^/]+/[^/]+?)(?:\.git)?/commit/([0-9a-f]{7,40})")
Z = 1.959963984540054
Z_POWER = {0.8: 0.8416212335729143, 0.9: 1.2815515655446004}
PARTITION = {"calibration": 0.30, "confirmation": 0.70}
COHORT_ROLES = {"evaluation_new_pre_cutoff": "repo_disjoint", "evaluation_new_post_cutoff": "repo_disjoint",
                "train_repo_post_cutoff_quarantine": "temporal"}


# ---------------------------------------------------------------------------------------------
# 1. Sizing
# ---------------------------------------------------------------------------------------------
def families_needed(se: float, n_ref: int, delta: float, power: float = 0.8) -> int:
    return math.ceil(n_ref * ((Z + Z_POWER[power]) * se / delta) ** 2)


def negatives_for_fpr(fpr: float, half_width: float, design_effect: float = 1.2) -> int:
    """Negatives for a 95 % Wald interval of +/- half_width around an expected FPR (cluster design effect)."""
    return math.ceil(design_effect * Z ** 2 * fpr * (1 - fpr) / half_width ** 2)


def power(integrity: dict[str, Any] | None = None) -> dict[str, Any]:
    integrity = integrity or json.loads(INTEGRITY.read_text())
    ref = integrity["power"]["validation"]
    out: dict[str, Any] = {"version": VERSION, "basis": "median paired SE of the six pre-registered Garden v8 contrasts on "
                           "the frozen v8 validation families (B_context), SE scaled by sqrt(families_ref / families)"}
    rows = {}
    for metric, deltas in (("cross_pair_auc:B_context", (0.03, 0.05)), ("recall_at_fpr_0.10:B_context", (0.08, 0.10)),
                           ("cross_pair_auc:A_isolated", (0.03, 0.05))):
        e = ref[metric]
        for d in deltas:
            for p in (0.8, 0.9):
                rows[f"{metric}:delta={d}:power={p}"] = families_needed(e["median_se"], e["families"], d, p)
    out["families_needed"] = rows
    out["negatives_for_fpr"] = {f"fpr={f}:+/-{h}": negatives_for_fpr(f, h) for f in (0.10, 0.12) for h in (0.02, 0.03, 0.04)}
    out["recommendation"] = {
        "confirmation_families_min": rows["cross_pair_auc:B_context:delta=0.05:power=0.8"],
        "confirmation_families_target": rows["cross_pair_auc:B_context:delta=0.03:power=0.8"],
        "calibration_negatives_min": out["negatives_for_fpr"]["fpr=0.1:+/-0.03"],
        "note": "recall at a fixed FPR is far noisier than cross-pair AUC; it stays secondary unless the cohort exceeds "
                f"{rows['recall_at_fpr_0.10:B_context:delta=0.08:power=0.8']} families"}
    return out


POWER_D1 = DATA / "cohorts" / "power_d1.json"
ICC = (0.0, 0.05, 0.10, 0.20)


def design_effect(cluster_sizes: list[int], icc: float) -> float:
    """Kish design effect 1 + (m_w - 1) * icc with the size-weighted mean cluster size m_w = sum(m^2) / sum(m)."""
    if any(type(m) is not int or m <= 0 for m in cluster_sizes) or not 0 <= icc <= 1:
        raise ValueError("expected occupied integer clusters and ICC in [0, 1]")
    n = sum(cluster_sizes)
    return 1.0 if n == 0 else 1.0 + (sum(m * m for m in cluster_sizes) / n - 1.0) * icc


def mde(effective_families: float, se_ref: float, families_ref: int, power: float = 0.8) -> float | None:
    """Minimum detectable cross-pair-AUC difference at 80 % power, from the SE the completed v8 contrasts produced."""
    if effective_families <= 0:
        return None
    return (Z + Z_POWER[power]) * se_ref * math.sqrt(families_ref / effective_families)


def cohort_power(by_cohort: dict[str, list[int]], integrity: dict[str, Any] | None = None) -> dict[str, Any]:
    """Power of the D1 primary for confirmation cohorts given as {cohort: repository cluster sizes}: effective family
    counts and MDE by intra-repository correlation (A2: repository-cluster interval), stratified by cohort."""
    integrity = integrity or json.loads(INTEGRITY.read_text())
    ref = integrity["power"]["validation"]["cross_pair_auc:B_context"]
    families = sum(sum(v) for v in by_cohort.values())
    out: dict[str, Any] = {"families": families, "repositories": sum(len(v) for v in by_cohort.values()),
                           "by_cohort": {c: {"families": sum(v), "repositories": len(v), "largest_cluster": max(v, default=0)}
                                         for c, v in sorted(by_cohort.items())}, "by_icc": {}}
    needed_independent = families_needed(ref["median_se"], ref["families"], 0.03)
    for icc in ICC:
        effective = sum(sum(v) / design_effect(v, icc) for v in by_cohort.values() if v)
        deff = families / effective if effective else None
        out["by_icc"][f"{icc:.2f}"] = {"effective_families": round(effective, 1),
                                       "mde_80": round(mde(effective, ref["median_se"], ref["families"]), 4) if effective else None,
                                       "families_needed_for_0.03": math.ceil(needed_independent * deff) if deff else None}
    out["basis"] = (f"SE {ref['median_se']} at {ref['families']} families (median of the six v8 contrasts, B_context); "
                    "MDE = (z_0.975 + z_0.8) * SE * sqrt(n_ref / n_effective); n_effective = sum over cohorts of n / deff")
    return out


def power_d1(build: dict[str, Any], pool: list[dict[str, Any]], capture: dict[str, Any] | None,
             approved_repositories: set[str], yield_rate: float, cap: int = 12) -> dict[str, Any]:
    """Measured power of the built confirmation cohort, and projections for the owner's open rights decision on the
    cohort package (counts only; the projection applies the measured yield and the A2 cap per repository)."""
    measured = {c: v["cluster_sizes"] for c, v in build["confirmation"]["by_cohort"].items()}
    out = {"version": VERSION, "measured": cohort_power(measured), "yield_rate_used_for_projection": round(yield_rate, 3)}
    flags = {r["repository_key"]: {f.split("(")[0] for f in r["flags"]} for r in (capture or {}).get("rows", [])}
    counts: dict[tuple[str, str], int] = Counter()
    for c in pool:
        if role_of(c["candidate_id"]) == "confirmation":
            counts[(c["cohort"], c["repository_key"].lower())] += 1
    scenarios = {"approved_now": lambda repo: repo in approved_repositories,
                 "plus_clean": lambda repo: repo in approved_repositories or flags.get(repo) == set(),
                 "plus_clean_and_copyleft": lambda repo: repo in approved_repositories or (
                     repo in flags and flags[repo] <= {"COPYLEFT"}),
                 "plus_every_repository_with_a_license_file": lambda repo: repo in approved_repositories or (
                     repo in flags and "MISSING" not in flags[repo])}
    out["projections"] = {}
    for name, admitted in scenarios.items():
        by_cohort: dict[str, list[int]] = defaultdict(list)
        for (cohort, repo), n in sorted(counts.items()):
            expected = min(cap, round(n * yield_rate)) if admitted(repo) else 0
            if expected:
                by_cohort[cohort].append(expected)
        out["projections"][name] = cohort_power(dict(by_cohort))
    out["note"] = ("projections apply one measured yield to every admitted repository and round per repository; they "
                   "are planning estimates, not built families")
    return out


def build_yield(build: dict[str, Any]) -> float:
    """Accepted / processed over both roles and cohorts (label-free): processed = reached acquisition."""
    processed = accepted = 0
    for by_role in build["stages"].values():
        for counts in by_role.values():
            skipped = sum(v for k, v in counts.items() if k.startswith("rights:") or k == "a2_cap:repository_candidate_cap")
            processed += counts.get("pool", 0) - skipped
            accepted += counts.get("accepted", 0)
    return accepted / processed if processed else 0.0


def power_d1_from_files() -> dict[str, Any]:
    from sentinel.garden.v81 import cohort_build, rights

    build = json.loads(cohort_build.BUILD.read_text())
    pool = json.loads(cohort_build.POOL.read_text())["candidates"]
    capture = json.loads(rights.COHORT_CAPTURE.read_text()) if rights.COHORT_CAPTURE.is_file() else None
    approved, _ = cohort_build.approvals()
    result = power_d1(build, pool, capture, set(approved), build_yield(build))
    result["build_sha256"] = hashlib.sha256(cohort_build.BUILD.read_bytes()).hexdigest()
    POWER_D1.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


HEADROOM = DATA / "cohorts" / "evaluation_headroom.json"


def evaluation_headroom(osv_dir: Path, yield_rate: float = 0.373) -> dict[str, Any]:
    """Every fix-linked OSV advisory of the sealed snapshots that neither Garden, the v8.1 intake nor the sealed
    pools use, classified by how independent of training it would be as an evaluation item (counts only)."""
    from sentinel.garden.v8 import common

    used = used_identifiers()
    cutoff = common.split_settings().temporal_cutoff[:10]
    train_repos = {json.loads(l)["repository_key"].lower()
                   for l in (PROJECT_ROOT / "data" / "garden" / "v8" / "families.jsonl").read_text().splitlines() if l.strip()}
    register = json.loads((DATA / "families.json").read_text())
    for fid in register.get("train_new", []):
        path = PROJECT_ROOT / "runs" / "garden_v81" / "intake" / "families" / f"{fid}.json"
        if path.is_file():
            train_repos.add(json.loads(path.read_text())["repository_key"].lower())
    intake = {c["candidate_id"] for c in json.loads((DATA / "intake" / "second_wave" / "discovered.json").read_text())["candidates"]}
    pool = {c["candidate_id"] for c in json.loads((DATA / "cohorts" / "pool.json").read_text())["candidates"]}
    counts: Counter = Counter()
    repos: dict[str, set[str]] = defaultdict(set)
    for eco in ("Go", "npm", "PyPI"):
        for key, a in osv_advisories(osv_dir / f"{eco}.zip").items():
            if not a["commits"]:
                continue
            if a["aliases"] & used["ids"] or any(sha[:12] in used["commits"] for _, sha in a["commits"]):
                counts["already_used_by_garden_or_ess"] += 1
                continue
            repo = sorted(r for r, _ in a["commits"])[0]
            bucket = common.bucket(repo)
            cid = f"{eco}:{key}"
            if bucket == "holdout_reserved":
                cls = "protected_holdout_bucket (never read)"
            elif cid in pool:
                cls = "sealed_c1_c2_pool"
            elif cid in intake:
                cls = "v81_training_intake"
            elif bucket == "validation":
                cls = "independent: validation bucket, no CWE (C1-like)"
            elif (a["published"] or "")[:10] >= cutoff:
                cls = "independent: train bucket after the cutoff, no CWE (C2-like)"
            elif repo not in train_repos:
                cls = "independent: train-bucket repository without any training family"
            else:
                cls = "not independent: repository with training families, before the cutoff"
            counts[cls] += 1
            repos[cls].add(repo)
    independent = sum(v for k, v in counts.items() if k.startswith("independent"))
    return {"version": VERSION, "osv_snapshots_sha256": {e: hashlib.sha256((osv_dir / f"{e}.zip").read_bytes()).hexdigest()
                                                         for e in ("Go", "npm", "PyPI")},
            "advisories": dict(sorted(counts.items())), "repositories": {k: len(v) for k, v in sorted(repos.items())},
            "independent_unused_advisories": independent,
            "projected_families_at_measured_yield": round(independent * yield_rate),
            "yield_rate": yield_rate,
            "note": "the projection assumes owner approval of every repository; a new cohort from these advisories is a "
                    "new, separately versioned seal (the sealed v1 pools are unchanged)"}


# ---------------------------------------------------------------------------------------------
# 2. Candidate pools from OSV
# ---------------------------------------------------------------------------------------------
def used_identifiers() -> dict[str, set[str]]:
    """Every advisory id, alias, fix commit and repository any Garden dataset, v8 family or the ESS pilot used."""
    ids, commits, repos = set(), set(), set()
    garden = PROJECT_ROOT / "data" / "garden"
    for path in list(garden.glob("seed_v*/candidates.jsonl")) + list(garden.glob("seed_v*/manifest.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            prov = r.get("provenance") or r
            for key in ("advisory_id", "cve_id", "ghsa_id"):
                if prov.get(key):
                    ids.add(prov[key])
            ids.update(prov.get("aliases") or [])
            for key in ("fix_commit", "fix_commit_sha"):
                if prov.get(key):
                    commits.add(prov[key][:12])
            repo = prov.get("repository") or prov.get("repository_key") or ""
            if repo:
                repos.add(repo.lower().removeprefix("https://github.com/").removesuffix(".git"))
    for line in (garden / "v8" / "families.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            ids.update(r.get("advisories") or [])
            ids.update(r.get("cves") or [])
            commits.update(c[:12] for c in r.get("fix_commits") or [])
            if r.get("repository_key"):
                repos.add(r["repository_key"].lower())
    pilot = json.loads((PROJECT_ROOT / "data" / "ess" / "pilot_v1" / "exclusions.json").read_text())
    ids.update(pilot.get("cves", []))
    commits.update(c[:12] for c in pilot.get("fix_commits", []))
    repos.update(r.lower() for r in pilot.get("repositories", []))
    return {"ids": ids, "commits": commits, "repositories": repos}


def osv_advisories(zip_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            d = json.loads(z.read(name))
            vid = d.get("id", "")
            if vid.startswith("MAL-") or d.get("withdrawn"):
                continue
            aliases = set(d.get("aliases") or []) | {vid}
            ghsa = sorted(a for a in aliases if a.startswith("GHSA-"))
            key = ghsa[0] if ghsa else vid
            commits = set()
            for ref in d.get("references") or []:
                m = COMMIT.match(ref.get("url", ""))
                if m:
                    commits.add((m.group(1).lower(), m.group(2)))
            cwes = (d.get("database_specific") or {}).get("cwe_ids") or []
            entry = out.setdefault(key, {"aliases": set(), "commits": set(), "cwes": set(), "published": d.get("published", "")})
            entry["aliases"] |= aliases
            entry["commits"] |= commits
            entry["cwes"] |= set(cwes)
            entry["published"] = min(entry["published"] or "9999", d.get("published", "") or "9999")
    return out


def pools(osv_dir: Path) -> dict[str, Any]:
    from sentinel.garden.v8 import common

    used = used_identifiers()
    cutoff = common.split_settings().temporal_cutoff
    result: dict[str, Any] = {"version": VERSION, "temporal_cutoff": cutoff, "ecosystems": {}}
    keys: dict[str, list[str]] = defaultdict(list)
    for eco in ("Go", "npm", "PyPI"):
        path = osv_dir / f"{eco}.zip"
        if not path.is_file():
            continue
        counts = Counter()
        result.setdefault("osv_snapshots_sha256", {})[eco] = hashlib.sha256(path.read_bytes()).hexdigest()
        for key, a in osv_advisories(path).items():
            counts["advisories"] += 1
            if not a["commits"] or not a["cwes"]:
                continue
            counts["with_github_fix_and_cwe"] += 1
            if a["aliases"] & used["ids"] or any(sha[:12] in used["commits"] for _, sha in a["commits"]):
                counts["already_used_by_garden_or_ess"] += 1
                continue
            repo = sorted(r for r, _ in a["commits"])[0]
            bucket = common.bucket(repo)
            if bucket == "holdout_reserved":
                counts["holdout_bucket_excluded"] += 1
                continue
            after = (a["published"] or "")[:10] >= cutoff[:10]
            role = {("train", False): "train_new", ("train", True): "train_repo_post_cutoff_quarantine",
                    ("validation", False): "evaluation_new_pre_cutoff", ("validation", True): "evaluation_new_post_cutoff"}[(bucket, after)]
            counts[role] += 1
            counts[f"{role}:repository_seen_before"] += repo in used["repositories"]
            if role in COHORT_ROLES:
                keys[COHORT_ROLES[role]].append(f"{eco}:{key}")
        result["ecosystems"][eco] = dict(counts)
    total = Counter()
    for c in result["ecosystems"].values():
        total.update(c)
    result["total"] = dict(total)
    result["_keys"] = {k: sorted(v) for k, v in keys.items()}
    result["note"] = ("published date is the cutoff proxy; the build re-checks the fix commit date. Advisory counts are "
                      "upper bounds before function localization, rights and the quality gate; the build yield of these "
                      "pools is not measured (planning assumes 30-60 %)")
    return result


# ---------------------------------------------------------------------------------------------
# 3. Partition and sealing
# ---------------------------------------------------------------------------------------------
def role_of(family_key: str) -> str:
    """Deterministic, label-blind assignment by a salted hash of the family key."""
    x = int(hashlib.sha256(f"{SALT}:{family_key}".encode()).hexdigest(), 16) % 10_000 / 10_000
    edge = 0.0
    for role, share in PARTITION.items():
        edge += share
        if x < edge:
            return role
    return "confirmation"


def commitment(family_key: str) -> str:
    return hashlib.sha256(f"gv81-sealed:{family_key}".encode()).hexdigest()


def seal(cohort_keys: dict[str, list[str]], *, snapshots: dict[str, str] | None = None, path: Path = SEAL) -> dict[str, Any]:
    """Write per cohort the calibration members and SHA-256 commitments of the confirmation members."""
    doc: dict[str, Any] = {"version": VERSION, "salt_id": SALT, "partition": PARTITION, "cohorts": {},
                           "osv_snapshots_sha256": snapshots or {},
                           "development": "historical cohorts only (frozen v8 validation families, ESS pilot, Garden v6)",
                           "rule": "confirmation members are re-derived only by `unseal` after the bound training is finished"}
    commitments = []
    for cohort, keys in sorted(cohort_keys.items()):
        roles = defaultdict(list)
        for key in sorted(set(keys)):
            roles[role_of(key)].append(key)
        doc["cohorts"][cohort] = {"advisories": {r: len(v) for r, v in roles.items()}, "calibration": sorted(roles["calibration"])}
        commitments += [commitment(k) for k in roles["confirmation"]]
    doc["confirmation_commitments"] = sorted(commitments)
    if path.is_file() and json.loads(path.read_text())["confirmation_commitments"] != doc["confirmation_commitments"]:
        raise ValueError("the sealed confirmation cohort is frozen; a different membership needs a new version")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return {"salt_id": SALT, "cohorts": {c: v["advisories"] for c, v in doc["cohorts"].items()},
            "confirmation_commitments": len(doc["confirmation_commitments"])}


# ---------------------------------------------------------------------------------------------
# Hardened seal access (review of 2026-12-11: fail closed, artifact-bound unsealing, single use)
# ---------------------------------------------------------------------------------------------
LOCK = DATA / "cohorts" / "seal_lock.json"            # committed: the SHA-256 of the frozen seal document
STUDY_PLAN = DATA / "cohorts" / "study_plan.json"     # committed before training: the arms whose completion unseals
UNSEAL_LEDGER = PROJECT_ROOT / "runs" / "garden_v81" / "cohorts" / "unseal_ledger.json"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class SealError(RuntimeError):
    """Raised whenever seal metadata is missing, malformed, tampered with or inconsistent (fail closed)."""


def load_seal(path: Path | None = None, lock: Path | None = None) -> dict[str, Any]:
    """The frozen seal, verified against its committed lock; any defect raises SealError."""
    path, lock = path or SEAL, lock or LOCK
    try:
        raw = path.read_bytes()
        expected = json.loads(lock.read_text())
    except (OSError, ValueError) as exc:
        raise SealError(f"seal metadata missing or unreadable: {type(exc).__name__}") from exc
    if expected.get("seal_sha256") != hashlib.sha256(raw).hexdigest():
        raise SealError("the seal document differs from its committed lock (tampered or replaced)")
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise SealError("the seal document is not valid JSON") from exc
    commitments = doc.get("confirmation_commitments")
    if (doc.get("version") != VERSION or doc.get("salt_id") not in (SALT, KEYED_SALT_ID)
            or not isinstance(commitments, list) or not commitments
            or any(not isinstance(c, str) or not HEX64.match(c) for c in commitments)
            or commitments != sorted(set(commitments)) or not isinstance(doc.get("cohorts"), dict)):
        raise SealError("the seal document is malformed or inconsistent")
    listed = [k for c in doc["cohorts"].values() for k in c.get("calibration", [])]
    if doc["salt_id"] == SALT and any(role_of(k) != "calibration" for k in listed):
        raise SealError("a listed calibration member is not a calibration member under the frozen partition")
    if doc["salt_id"] == SALT and any(commitment(k) in set(commitments) for k in listed):
        raise SealError("a calibration member is also committed as a confirmation member")
    return doc


def is_sealed(family_key: str, path: Path | None = None, lock: Path | None = None) -> bool:
    """For training loaders: True when the key is a sealed confirmation member. Fails closed (SealError) when the
    seal or its lock is missing, malformed or tampered with, so a loader can never train on an unchecked record."""
    doc = load_seal(path, lock)
    digest = commitment(family_key) if doc["salt_id"] == SALT else None
    if digest is None:  # keyed seal: membership cannot be computed without the owner's key, so every key is refused
        raise SealError("a keyed (v2) seal needs the owner's membership oracle; training loaders must exclude the "
                        "cohort pools by bucket and cutoff instead")
    return digest in set(doc["confirmation_commitments"])


def write_lock(path: Path | None = None, lock: Path | None = None) -> dict[str, str]:
    path, lock = path or SEAL, lock or LOCK
    value = {"seal": path.name, "seal_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    lock.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    return value


def verify_training_completed(plan_path: Path | None = None, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Every arm of the frozen study plan must have a completed training run bound to the planned configuration and
    export (run.json status, final step, config SHA-256, data manifest SHA-256). Returns the plan digest."""
    plan_path = plan_path or STUDY_PLAN
    try:
        plan_raw = plan_path.read_bytes()
        plan = json.loads(plan_raw)
    except (OSError, ValueError) as exc:
        raise SealError(f"the frozen study plan is missing or unreadable: {type(exc).__name__}") from exc
    arms = plan.get("arms")
    if not isinstance(arms, list) or not arms:
        raise SealError("the study plan lists no arms")
    for arm in arms:
        run_path = root / arm["output_dir"] / "run.json"
        try:
            run = json.loads(run_path.read_text())
        except (OSError, ValueError) as exc:
            raise SealError(f"{arm['name']}: no readable run.json ({type(exc).__name__})") from exc
        state, binding = run.get("state") or {}, ((run.get("data") or {}).get("garden_v8") or {})
        if (run.get("status") != "completed" or not state.get("step") or state.get("step") != binding.get("total_steps")
                or binding.get("total_steps") != arm["total_steps"]):
            raise SealError(f"{arm['name']}: training is not completed at its planned {arm['total_steps']} steps")
        if (run.get("config") or {}).get("sha256") != arm["config_sha256"]:
            raise SealError(f"{arm['name']}: the completed run used another configuration")
        manifest = ((run.get("data") or {}).get("garden_v8") or {}).get("export_manifest_sha256")
        if manifest != arm["export_manifest_sha256"]:
            raise SealError(f"{arm['name']}: the completed run used another export")
    return {"plan_sha256": hashlib.sha256(plan_raw).hexdigest(), "arms": len(arms)}


def unseal(candidate_keys: list[str], *, path: Path | None = None, lock: Path | None = None,
           plan_path: Path | None = None, ledger: Path | None = None, root: Path = PROJECT_ROOT) -> list[str]:
    """Confirmation members among the candidates, only (1) with the owner's approval, (2) after every arm of the
    frozen plan completed training, and (3) once per cohort version: a second unsealing for another plan is refused
    (a cohort inspected for one decision is no longer untouched for the next one)."""
    if os.environ.get(UNSEAL) != "1":
        raise SystemExit(f"the confirmation cohort is sealed; {UNSEAL}=1 (owner decision) is required")
    path, lock, plan_path, ledger = path or SEAL, lock or LOCK, plan_path or STUDY_PLAN, ledger or UNSEAL_LEDGER
    doc = load_seal(path, lock)
    receipt = verify_training_completed(plan_path, root)
    seal_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    used = json.loads(ledger.read_text()) if ledger.is_file() else {}
    previous = used.get(seal_sha)
    if previous and previous != receipt["plan_sha256"]:
        raise SystemExit("this confirmation cohort was already unsealed for another study plan; a new decision needs "
                         "a new, versioned cohort")
    if doc["salt_id"] != SALT:
        raise SealError("a keyed (v2) seal is unsealed only with the owner's key (sentinel.garden.v81.cohorts unseal --key-file)")
    members = set(doc["confirmation_commitments"])
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({**used, seal_sha: receipt["plan_sha256"]}, indent=1, sort_keys=True) + "\n")
    return sorted(k for k in set(candidate_keys) if commitment(k) in members)


D1_ARMS = ("d1_qwen_v8_control_s2", "d1_qwen_v81_control_s1234", "d1_qwen_v81_control_s2")


def freeze_study_plan(decision: str = "D1", arms: tuple[str, ...] = D1_ARMS, path: Path | None = None,
                      cohort: str = "v1") -> dict[str, Any]:
    """The arms whose completed training unseals the confirmation cohort, frozen before training: committed config
    and export-manifest digests and the matched step count. The completed v8 control is the D1 reference arm.
    Refuses to change an existing plan (a new decision needs a new, versioned cohort)."""
    from sentinel.eval.checkpoint import atomic_write_text

    path = path or STUDY_PLAN
    doc = _plan_document(decision, arms, cohort)
    if path.is_file() and json.loads(path.read_text()) != doc:
        raise ValueError("the study plan is frozen; a changed plan needs a new decision and a new cohort version")
    atomic_write_text(path, json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


def _plan_document(decision, arms, cohort):
    if decision != "D1" or arms != D1_ARMS or cohort not in ("v1", "v2"):
        raise SystemExit("the D1 plan requires all preregistered arms and a known cohort")
    from sentinel.train import garden_v8
    from sentinel.train.config import GARDEN_V81_CONFIGS, GARDEN_V81_EXPORTS, GARDEN_V8_CONFIGS, load_train_config

    binding = study_plan_prerequisites(arms, cohort)  # refuses unless every pre-registered precondition holds
    steps = garden_v8.v81_total_steps()
    entries = []
    reference = load_train_config(GARDEN_V8_CONFIGS["control"])
    entries.append({"name": "qwen_v8_control (completed reference, seed 1234)", "output_dir": str(reference.output_dir.relative_to(PROJECT_ROOT)),
                    "config_sha256": reference.sha256, "total_steps": steps,
                    "export_manifest_sha256": hashlib.sha256((PROJECT_ROOT / reference.data.garden_config).read_bytes()).hexdigest()})
    for arm in arms:
        cfg = load_train_config(GARDEN_V81_CONFIGS[arm])
        manifest = PROJECT_ROOT / GARDEN_V81_EXPORTS[cfg.data.garden_v8["export"]][0]
        entries.append({"name": arm, "output_dir": str(cfg.output_dir.relative_to(PROJECT_ROOT)), "config_sha256": cfg.sha256,
                        "export_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "total_steps": steps})
    doc = {"version": VERSION, "decision": decision, "arms": entries,
           "seal_sha256": binding["cohort_seal_sha256"], **binding,
           "analysis": "pre-registration section 5 with amendment A2: paired repository-cluster bootstrap, stratified "
                       "by cohort, primary; family-cluster interval reported beside it",
           "rule": "the confirmation cohort is unsealed once, after every arm listed here completed training"}
    return doc


def validate_plan(path: Path, cohort: str) -> None:
    if json.loads(path.read_bytes()) != _plan_document("D1", D1_ARMS, cohort):
        raise SystemExit("study plan differs from the current D1 bindings")


MIN_CONFIRMATION_FAMILIES = 300  # pre-registration section 2 (G2 precondition)


# Statistical gates of the study-plan freeze (2026-12-12). They are preconditions on the confirmation cohort's
# measured composition; the D1 success criterion (pre-registration section 5) is unchanged.
GATE_ICC = 0.10              # intra-repository correlation assumed for the gates (A2 makes repositories the unit)
GATE_MDE = 0.03              # the pre-registered material difference must be detectable at 80 % power
GATE_MAX_REPOSITORY_SHARE = 0.05
GATE_MAX_DESIGN_EFFECT = 1.5
GATE_MIN_CALIBRATION_NEGATIVES = 200   # threshold at FPR 0.10 is then the 21st+ largest negative
GATE_MIN_CONFIRMATION_NEGATIVES = MIN_CONFIRMATION_FAMILIES
GATE_MIN_REPOSITORIES = 150
GATE_MIN_LANGUAGE_SHARE = 0.10
GATE_MIN_LANGUAGES = 3


def power_gates(confirmation: dict[str, Any], calibration: dict[str, Any], condition: str = "B_context",
                integrity: dict[str, Any] | None = None) -> dict[str, Any]:
    """Explicit pass/fail gates from the label-free aggregates of a cohort build."""
    by = confirmation["by_cohort"]
    sizes = {c: v["cluster_sizes"] for c, v in by.items()}
    families = sum(sum(v) for v in sizes.values())
    # Thresholds use unrounded quantities. The keyed build also reports pooled
    # occupancy because a repository may occur in multiple source strata.
    if "repository_sizes" in confirmation:
        sizes = {"pooled": confirmation["repository_sizes"]}
        if sum(sizes["pooled"]) != families:
            raise ValueError("inconsistent repository occupancy")
    if confirmation.get("families", families) != families:
        raise ValueError("inconsistent family counts")
    ref = (integrity or json.loads(INTEGRITY.read_bytes()))["power"]["validation"]["cross_pair_auc:B_context"]
    effective = sum(sum(v) / design_effect(v, GATE_ICC) for v in sizes.values())
    pw = {"effective_families": effective, "mde_80": mde(effective, ref["median_se"], ref["families"])}
    largest = max((m for v in sizes.values() for m in v), default=0)
    deff = families / pw["effective_families"] if pw["effective_families"] else None
    languages: Counter = Counter()
    for v in by.values():
        languages.update(v.get("languages") or {})
    shares = {k: n / families for k, n in languages.items()} if families else {}
    gates = {
        "effective_sample_size": {"value": pw["effective_families"], "threshold": "MDE gate below", "passed": bool(families)},
        "minimum_detectable_effect": {"value": pw["mde_80"], "threshold": f"<= {GATE_MDE} at ICC {GATE_ICC}",
                                      "passed": pw["mde_80"] is not None and pw["mde_80"] <= GATE_MDE},
        "confirmation_families": {"value": families, "threshold": f">= {MIN_CONFIRMATION_FAMILIES}",
                                  "passed": families >= MIN_CONFIRMATION_FAMILIES},
        "largest_repository_share": {"value": round(largest / families, 4) if families else None,
                                     "threshold": f"<= {GATE_MAX_REPOSITORY_SHARE}",
                                     "passed": bool(families) and largest / families <= GATE_MAX_REPOSITORY_SHARE},
        "design_effect": {"value": round(deff, 3) if deff else None, "threshold": f"<= {GATE_MAX_DESIGN_EFFECT}",
                          "passed": deff is not None and deff <= GATE_MAX_DESIGN_EFFECT},
        "repositories": {"value": sum(len(v) for v in sizes.values()), "threshold": f">= {GATE_MIN_REPOSITORIES}",
                         "passed": sum(len(v) for v in sizes.values()) >= GATE_MIN_REPOSITORIES},
        "calibration_negatives": {"value": calibration.get("items_by_decision", {}).get(f"{condition}:no_finding", 0),
                                  "threshold": f">= {GATE_MIN_CALIBRATION_NEGATIVES} ({condition})",
                                  "passed": calibration.get("items_by_decision", {}).get(f"{condition}:no_finding", 0)
                                  >= GATE_MIN_CALIBRATION_NEGATIVES},
        "confirmation_negatives": {"value": confirmation.get("items_by_decision", {}).get(f"{condition}:no_finding", 0),
                                   "threshold": f">= {GATE_MIN_CONFIRMATION_NEGATIVES} ({condition})",
                                   "passed": confirmation.get("items_by_decision", {}).get(f"{condition}:no_finding", 0)
                                   >= GATE_MIN_CONFIRMATION_NEGATIVES},
        "language_diversity": {"value": {k: round(v, 3) for k, v in sorted(shares.items())},
                               "threshold": f">= {GATE_MIN_LANGUAGES} languages with >= {GATE_MIN_LANGUAGE_SHARE:.0%} each",
                               "passed": sum(v >= GATE_MIN_LANGUAGE_SHARE for v in shares.values()) >= GATE_MIN_LANGUAGES},
    }
    gates["effective_sample_size"]["passed"] = gates["minimum_detectable_effect"]["passed"]
    return {"gates": gates, "passed": all(g["passed"] for g in gates.values()),
            "note": "preconditions for freezing; the D1 success criterion is unchanged"}


def require_frozen_plan(arm: str, plan_path: Path | None = None) -> dict[str, Any]:
    """A D1 arm trains only under the frozen study plan, bound to exactly its configuration and export and to the
    committed cohort build (pre-registration: the plan is frozen before the first D1 training)."""
    from sentinel.garden.v81 import cohort_build
    from sentinel.train.config import GARDEN_V81_CONFIGS, GARDEN_V81_EXPORTS, load_train_config

    plan_path = plan_path or STUDY_PLAN
    if not plan_path.is_file():
        raise SystemExit(f"{arm} is a D1 arm: freeze the study plan first (`cohorts freeze-plan`; it refuses until every "
                         "pre-registered precondition holds)")
    plan = json.loads(plan_path.read_text())
    entry = next((a for a in plan.get("arms", []) if a["name"] == arm), None)
    cfg = load_train_config(GARDEN_V81_CONFIGS[arm])
    manifest = PROJECT_ROOT / GARDEN_V81_EXPORTS[cfg.data.garden_v8["export"]][0]
    problems = []
    if entry is None:
        problems.append("the arm is not in the frozen plan")
    else:
        if entry["config_sha256"] != cfg.sha256:
            problems.append("its configuration changed")
        if entry["export_manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
            problems.append("its export changed")
    from sentinel.garden.v81 import cohorts_v2

    build = cohorts_v2.BUILD if plan.get("cohort_version") == "v2" else cohort_build.BUILD
    if not build.is_file() or plan.get("cohort_build_sha256") != hashlib.sha256(build.read_bytes()).hexdigest():
        problems.append("the committed cohort build is not the bound one")
    if problems:
        raise SystemExit(f"{arm} does not match the frozen study plan: " + "; ".join(problems))
    validate_plan(plan_path, plan.get("cohort_version"))
    return {"plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(), "arm": arm}


def study_plan_prerequisites(arms: tuple[str, ...] = D1_ARMS, cohort: str = "v1") -> dict[str, Any]:
    """Every pre-registered precondition of freezing the D1 plan, checked from the committed artifacts, including the
    statistical gates; raises with the full list of unmet ones. Returns the digests the plan binds."""
    from sentinel.garden.v81 import build as export_build, cohort_build, cohorts_v2

    unmet = []
    build_path, seal_path = ((cohort_build.BUILD, SEAL) if cohort == "v1" else (cohorts_v2.BUILD, cohorts_v2.SEAL))
    doc = json.loads(build_path.read_text()) if build_path.is_file() else None
    gates = None
    if doc is None:
        unmet.append(f"no {cohort} cohort build ({build_path.relative_to(PROJECT_ROOT) if build_path.is_relative_to(PROJECT_ROOT) else build_path})"
                     .replace("no v1 cohort build", "no C1/C2 cohort build"))
    else:
        if doc["a2"]["max_families_per_repository"] != 12:
            unmet.append("the cohort build does not apply amendment A2 (12 families per repository)")
        if doc["confirmation"]["families"] < MIN_CONFIRMATION_FAMILIES:
            unmet.append(f"{doc['confirmation']['families']} confirmation families built, "
                         f"{MIN_CONFIRMATION_FAMILIES} pre-registered")
        if not seal_path.is_file() or doc["seal_sha256"] != hashlib.sha256(seal_path.read_bytes()).hexdigest():
            unmet.append("the cohort build is bound to another seal")
        if "by_cohort" not in doc.get("confirmation", {}):
            unmet.append("missing cluster data for power gates")
        else:
            gates = power_gates(doc["confirmation"], doc.get("calibration", {}))
            unmet += [f"gate {name}: {g['value']} (needs {g['threshold']})" for name, g in gates["gates"].items()
                      if not g["passed"] and name != "confirmation_families"]
        if cohort == "v2":
            approval_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in cohort_build.APPROVAL_FILES if p.is_file()}
            if (doc.get("pool_sha256") != hashlib.sha256(cohorts_v2.POOL.read_bytes()).hexdigest()
                    or doc.get("approvals_sha256") != approval_hashes
                    or json.loads(seal_path.read_bytes())["decisions"] != cohorts_v2.decision_binding()
                    or json.loads(cohorts_v2.LOCK.read_bytes())["seal_sha256"] != doc["seal_sha256"]):
                unmet.append("unbound v2 pool, rights or seal")
            for role in ("confirmation", "calibration"):
                part = doc[role]
                n = part["families"]
                if (sum(part["repository_sizes"]) != n or sum(v["families"] for v in part["by_cohort"].values()) != n
                        or any(sum(v["cluster_sizes"]) != v["families"] or max(v["cluster_sizes"]) > 12
                               or sum(v["languages"].values()) != v["families"] for v in part["by_cohort"].values())
                        or any(part["items_by_decision"].get(f"B_context:{d}") != n for d in ("finding", "no_finding"))):
                    unmet.append("inconsistent v2 family or pair counts")
    from sentinel.garden.v81.membership import BETA2
    if hashlib.sha256(export_build.MANIFEST.read_bytes()).hexdigest() != BETA2:
        unmet.append("Beta-2 digest mismatch")
    manifest = json.loads(export_build.MANIFEST.read_text())
    if manifest.get("dataset") != export_build.WAVES[export_build.CURRENT_WAVE]["dataset"]:
        unmet.append("the current export is not the frozen Beta-2")
    plans = DATA / "plans"
    missing = [a for a in arms if not (plans / f"{a}.json").is_file()]
    if missing:
        unmet.append(f"no committed CPU plan for {', '.join(missing)}")
    if unmet:
        raise SystemExit("the D1 study plan cannot be frozen yet: " + "; ".join(unmet))
    return {"cohort_seal_sha256": doc["seal_sha256"],
            "cohort_version": cohort, "cohort_build_sha256": hashlib.sha256(build_path.read_bytes()).hexdigest(),
            "confirmation_commitment_sha256": doc["confirmation"]["commitment_sha256"],
            "confirmation_families": doc["confirmation"]["families"], "power_gates": gates,
            "calibration_manifest_sha256": doc["calibration"]["manifest_sha256"],
            "export_manifest_sha256": hashlib.sha256(export_build.MANIFEST.read_bytes()).hexdigest(),
            "plans_sha256": {a: hashlib.sha256((plans / f"{a}.json").read_bytes()).hexdigest() for a in arms}}


# Keyed seal (v2, optional): role assignment and commitments with an owner-held key. Without the key the membership
# is not derivable from public data, which the public-salt v1 seal cannot offer (v1 = integrity, v2 = confidentiality
# against anyone without the key). Replacing v1 by v2 is a new, versioned cohort and must happen before training.
KEYED_SALT_ID = "gv81-cohort-partition-v2-keyed"


def keyed_role(key: bytes, family_key: str) -> str:
    import hmac
    x = int(hmac.new(key, f"role:{family_key}".encode(), "sha256").hexdigest(), 16) % 10_000 / 10_000
    return "calibration" if x < PARTITION["calibration"] else "confirmation"


def keyed_commitment(key: bytes, family_key: str) -> str:
    import hmac
    return hmac.new(key, f"sealed:{family_key}".encode(), "sha256").hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.cohorts")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("power")
    sub.add_parser("power-d1", help="power of the built confirmation cohort and rights-scenario projections")
    h = sub.add_parser("headroom", help="unused fix-linked OSV advisories by independence class (counts only)")
    h.add_argument("--osv-dir", type=Path, required=True)
    fp = sub.add_parser("freeze-plan", help="freeze the D1 study plan (after the v8.1 export is frozen, before training)")
    fp.add_argument("--cohort", choices=("v1", "v2"), default="v1")
    g = sub.add_parser("gates", help="the statistical gates of the committed cohort builds")
    for name in ("pools", "seal"):
        p = sub.add_parser(name)
        p.add_argument("--osv-dir", type=Path, required=True, help="directory with Go.zip, npm.zip, PyPI.zip (OSV exports)")
    g.add_argument("--require", choices=("v1", "v2"))
    args = parser.parse_args(argv)
    if args.command == "headroom":
        result = evaluation_headroom(args.osv_dir)
        HEADROOM.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    if args.command == "power-d1":
        result = power_d1_from_files()
        print(json.dumps({k: v for k, v in result.items()}, indent=1, sort_keys=True))
        return 0
    if args.command == "freeze-plan":
        print(json.dumps(freeze_study_plan(cohort=args.cohort), indent=1, sort_keys=True))
        return 0
    if args.command == "gates":
        from sentinel.garden.v81 import cohort_build, cohorts_v2
        out = {}
        for name, path in (("v1", cohort_build.BUILD), ("v2", cohorts_v2.BUILD)):
            if path.is_file():
                doc = json.loads(path.read_text())
                out[name] = power_gates(doc["confirmation"], doc["calibration"])
        print(json.dumps(out, indent=1, sort_keys=True))
        if args.require:
            study_plan_prerequisites(cohort=args.require)
        return 0
    if args.command == "power":
        result = power()
        POWER.parent.mkdir(parents=True, exist_ok=True)
        POWER.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    else:
        result = pools(args.osv_dir)
        keys = result.pop("_keys")
        if args.command == "seal":
            result = seal(keys, snapshots=result["osv_snapshots_sha256"])
            result["lock"] = write_lock()
        else:
            POOLS.parent.mkdir(parents=True, exist_ok=True)
            POOLS.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
