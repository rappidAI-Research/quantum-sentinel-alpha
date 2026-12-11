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


def freeze_study_plan(decision: str = "D1", arms: tuple[str, ...] = D1_ARMS, path: Path | None = None) -> dict[str, Any]:
    """The arms whose completed training unseals the confirmation cohort, frozen before training: committed config
    and export-manifest digests and the matched step count. The completed v8 control is the D1 reference arm.
    Refuses to change an existing plan (a new decision needs a new, versioned cohort)."""
    from sentinel.train import garden_v8
    from sentinel.train.config import GARDEN_V81_CONFIGS, GARDEN_V81_EXPORTS, GARDEN_V8_CONFIGS, load_train_config

    path = path or STUDY_PLAN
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
           "seal_sha256": hashlib.sha256((SEAL).read_bytes()).hexdigest(),
           "rule": "the confirmation cohort is unsealed once, after every arm listed here completed training"}
    if path.is_file() and json.loads(path.read_text()) != doc:
        raise ValueError("the study plan is frozen; a changed plan needs a new decision and a new cohort version")
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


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
    sub.add_parser("freeze-plan", help="freeze the D1 study plan (after the v8.1 export is frozen, before training)")
    for name in ("pools", "seal"):
        p = sub.add_parser(name)
        p.add_argument("--osv-dir", type=Path, required=True, help="directory with Go.zip, npm.zip, PyPI.zip (OSV exports)")
    args = parser.parse_args(argv)
    if args.command == "freeze-plan":
        print(json.dumps(freeze_study_plan(), indent=1, sort_keys=True))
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
