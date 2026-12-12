"""Garden v8.1 evaluation cohorts, version 2: a separately versioned, keyed-sealed confirmation source large enough
for the pre-registered D1 power (docs/GARDEN_V81_PREREGISTRATION.md; the v1 seal and its pools stay unchanged).

**Source.** Garden v6 discovered 10,299 fix-linked advisories (data/garden/seed_v6/candidates.jsonl, committed). The v1
pools treated every one of them as "used", but most never became a Garden record, and none of the following was ever
trained on by any arm of the D1 study (v8 export, Beta-2):

- `c3_reserved`: train-bucket repositories with **no** v8 or Beta-2 training family, before the cutoff. Repository-
  disjoint from training, like C1. Their repositories are **reserved for evaluation**: the training intakes refuse
  them from the moment the owner adopts the reservation.
- `c2_ext`: train-bucket advisories after the temporal cutoff in such repositories (temporal independence).
- `c1_ext`: validation-bucket advisories (never admitted to training by the split policy).

Plus the 193 independent fix-linked OSV advisories of the sealed snapshots that no pool used (`cohorts headroom`).

Excluded:
- every advisory of a v8 family, of the Garden v6 manifest (training records and the governed development, validation
  and external-benchmark cohorts used for model selection) or of the v1 pools and the v8.1 intake;
- the protected holdout bucket (never read);
- repositories with a training family;
- the `GIT` ecosystem (no supported language) and advisories without a fix commit.

**Confidentiality.** The pool is committed unmarked. Calibration/confirmation roles come from an HMAC with an
owner-held key (`cohorts.keyed_role`), so membership cannot be derived from the repository. Before the seal, only
role-free, label-free measurements are made (`measure`): every candidate is built with the sealed (count-only)
semantics, so no item, cache or source tree persists.

    python -m sentinel.garden.v81.cohorts_v2 pool [--osv-dir DIR]
    ESS_TOKENIZER_JSON=... python -m sentinel.garden.v81.cohorts_v2 measure [--approved-only]
    python -m sentinel.garden.v81.rights cohort-package --scope v2   (license capture for the owner's decision)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from sentinel.eval.io import PROJECT_ROOT

VERSION = "sentinel-garden-v81-cohorts-2"
DATA = PROJECT_ROOT / "data" / "garden" / "v81" / "cohorts_v2"
POOL = DATA / "pool.json"
MEASUREMENT = DATA / "measurement.json"
SEED = PROJECT_ROOT / "data" / "garden" / "seed_v6"
ECOSYSTEMS = ("Go", "npm", "PyPI")


def training_repositories() -> set[str]:
    repos = {json.loads(l)["repository_key"].lower()
             for l in (PROJECT_ROOT / "data" / "garden" / "v8" / "families.jsonl").read_text().splitlines() if l.strip()}
    register = json.loads((PROJECT_ROOT / "data" / "garden" / "v81" / "families.json").read_text())
    for fid in register.get("train_new", []):
        path = PROJECT_ROOT / "runs" / "garden_v81" / "intake" / "families" / f"{fid}.json"
        if not path.is_file():
            raise SystemExit(f"the Beta-2 family {fid} is not materialized here; run the intake replay first")
        repos.add(json.loads(path.read_text())["repository_key"].lower())
    return repos


def excluded_advisories() -> set[str]:
    """Advisories any D1 arm trained on, any model selection used, or another pool already holds."""
    out: set[str] = set()
    for l in (PROJECT_ROOT / "data" / "garden" / "v8" / "families.jsonl").read_text().splitlines():
        if l.strip():
            f = json.loads(l)
            out |= set(f.get("advisories") or []) | set(f.get("cves") or [])
    for l in (SEED / "manifest.jsonl").read_text().splitlines():
        if l.strip():
            p = json.loads(l)["provenance"]
            out.add(p["advisory_id"])
            out |= set(p.get("aliases") or [])
    for path in (PROJECT_ROOT / "data" / "garden" / "v81" / "cohorts" / "pool.json",
                 PROJECT_ROOT / "data" / "garden" / "v81" / "intake" / "second_wave" / "discovered.json"):
        for c in json.loads(path.read_text())["candidates"]:
            out.add(c["advisory"])
            out |= set(c.get("aliases") or [])
    pilot = json.loads((PROJECT_ROOT / "data" / "ess" / "pilot_v1" / "exclusions.json").read_text())
    out |= set(pilot.get("cves", []))
    return out


def classify(bucket: str, after_cutoff: bool) -> str | None:
    if bucket == "validation":
        return "c1_ext"
    if bucket == "train":
        return "c2_ext" if after_cutoff else "c3_reserved"
    return None  # holdout_reserved: never read


def pool(osv_dir: Path | None = None) -> dict[str, Any]:
    from sentinel.garden.v8 import common
    from sentinel.garden.v81 import cohorts

    cutoff = common.split_settings().temporal_cutoff[:10]
    train_repos, excluded = training_repositories(), excluded_advisories()
    rows: dict[str, dict[str, Any]] = {}
    skipped: Counter = Counter()
    for line in (SEED / "candidates.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ids = {r["advisory_id"], *(r.get("aliases") or [])}
        repo = r["repository_key"].lower()
        if r["ecosystem"] not in ECOSYSTEMS or len(r.get("fix_commit") or "") != 40:
            skipped["unsupported_ecosystem_or_no_fix_commit"] += 1
            continue
        if ids & excluded:
            skipped["trained_selected_or_pooled_elsewhere"] += 1
            continue
        cohort = classify(common.bucket(repo), (r.get("published") or "")[:10] >= cutoff)
        if cohort is None:
            skipped["protected_holdout_bucket"] += 1
            continue
        if repo in train_repos:
            skipped["repository_with_training_family"] += 1
            continue
        cid = f"{r['ecosystem']}:{r['advisory_id']}"
        entry = rows.setdefault(cid, {"candidate_id": cid, "cohort": cohort, "ecosystem": r["ecosystem"],
                                      "advisory": r["advisory_id"], "aliases": sorted(r.get("aliases") or []),
                                      "repository_key": repo, "commits": [], "cwes": sorted(r.get("cwe_ids") or []),
                                      "published": r.get("published"), "source": "garden_seed_v6_candidates"})
        entry["commits"] = sorted(set(entry["commits"]) | {r["fix_commit"]})
    if osv_dir is not None:  # the independent, unused advisories of the sealed OSV snapshots
        used = cohorts.used_identifiers()
        known = excluded | {a for row in rows.values() for a in [row["advisory"], *row["aliases"]]}
        for eco in ECOSYSTEMS:
            for key, a in cohorts.osv_advisories(osv_dir / f"{eco}.zip").items():
                if not a["commits"] or a["aliases"] & (used["ids"] | known):
                    continue
                if any(sha[:12] in used["commits"] for _, sha in a["commits"]):
                    continue
                repo = sorted(r for r, _ in a["commits"])[0]
                cohort = classify(common.bucket(repo), (a["published"] or "")[:10] >= cutoff)
                if cohort is None or repo in train_repos:
                    continue
                cid = f"{eco}:{key}"
                rows.setdefault(cid, {"candidate_id": cid, "cohort": cohort, "ecosystem": eco, "advisory": key,
                                      "aliases": sorted(a["aliases"]), "repository_key": repo,
                                      "commits": sorted(sha for r, sha in a["commits"] if r == repo and len(sha) == 40),
                                      "cwes": sorted(a["cwes"]), "published": a["published"], "source": "osv_unused"})
    candidates = sorted((r for r in rows.values() if r["commits"]), key=lambda r: r["candidate_id"])
    repos = {c["repository_key"] for c in candidates}
    doc = {"version": VERSION, "candidates": candidates, "skipped": dict(skipped),
           "by_cohort": dict(Counter(c["cohort"] for c in candidates)),
           "repositories_by_cohort": {k: len({c["repository_key"] for c in candidates if c["cohort"] == k})
                                      for k in sorted({c["cohort"] for c in candidates})},
           "reserved_repositories": sorted({c["repository_key"] for c in candidates if c["cohort"] == "c3_reserved"}),
           "repositories": len(repos),
           "note": "unmarked: roles come from the keyed (owner-held) partition; reserved repositories enter no training "
                   "intake once the owner adopts the reservation"}
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = POOL.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    tmp.replace(POOL)
    return {k: v for k, v in doc.items() if k not in ("candidates", "reserved_repositories")}


def measure(approved_only: bool = True, workers: int = 4, log=print) -> dict[str, Any]:
    """Role-free, label-free yield measurement before any seal: every candidate is built with the count-only
    (sealed) semantics of the v1 builder; only aggregate counts are written."""
    from sentinel.ess.patcheval import SourceError
    from sentinel.garden.v8 import factory, regress
    from sentinel.garden.v81 import cohort_build as cb

    doc = json.loads(POOL.read_text())
    entries, blocked = cb.approvals()
    try:
        names = factory._cwe_names()
    except SourceError:
        names = factory.mitre_cwe_names()
    stages: dict[str, Counter] = defaultdict(Counter)
    todo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in sorted(doc["candidates"], key=lambda c: cb.rank_key(c["candidate_id"])):
        repo = c["repository_key"]
        stages[c["cohort"]]["pool"] += 1
        if repo in blocked:
            stages[c["cohort"]]["rights:owner_blocked_repository"] += 1
        elif repo not in entries:
            stages[c["cohort"]]["rights:repository_not_owner_approved"] += 1
        elif len(todo[repo]) >= cb.MAX_PROCESSED_PER_REPOSITORY:
            stages[c["cohort"]]["a2_cap:repository_candidate_cap"] += 1
        else:
            todo[repo].append(c)
    if not approved_only:
        raise SystemExit("only approved repositories are ever fetched")
    built: list[dict[str, Any]] = []
    lock = threading.Lock()

    def job(repo: str) -> None:
        for c in todo[repo]:
            f = cb.build_candidate(c, "confirmation", entries, names)  # count-only: nothing persists
            with lock:
                built.append({**f, "candidate_id": c["candidate_id"], "cohort": c["cohort"], "role": "all",
                              "repository_key": c["repository_key"]})
                if len(built) % 25 == 0:
                    log(f"[v81-cohorts-v2] measured {len(built)}/{sum(len(v) for v in todo.values())}")
        shutil.rmtree(regress.GIT_CACHE / repo.replace("/", "__"), ignore_errors=True)

    with ThreadPoolExecutor(max_workers=workers) as pool_:
        list(pool_.map(job, sorted(todo)))
    verdicts = cb.qualify(built, cb.reference_shingles())
    cohort_of = {c["candidate_id"]: c["cohort"] for c in doc["candidates"]}
    accepted: dict[str, Counter] = defaultdict(Counter)
    for f in built:
        v = verdicts[f["candidate_id"]]
        key = "accepted" if v["status"] == "accepted" else f"{v.get('stage')}:{v.get('reason')}"
        stages[f["cohort"]][key] += 1
        if v["status"] == "accepted":
            accepted[f["cohort"]][f["repository_key"]] += 1
    processed = sum(len(v) for v in todo.values())
    result = {"version": VERSION, "pool_sha256": hashlib.sha256(POOL.read_bytes()).hexdigest(),
              "approvals_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in cb.APPROVAL_FILES if p.is_file()},
              "stages": {k: dict(v) for k, v in sorted(stages.items())},
              "processed": processed, "accepted": sum(sum(v.values()) for v in accepted.values()),
              "yield": round(sum(sum(v.values()) for v in accepted.values()) / processed, 4) if processed else None,
              "cluster_sizes": {k: sorted(v.values(), reverse=True) for k, v in sorted(accepted.items())},
              "note": "role-free and label-free; no item, cache or tree persisted; before any v2 seal"}
    MEASUREMENT.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def projection(yield_rate: float, cap: int = 12) -> dict[str, Any]:
    """Expected confirmation families (70 % role share) per rights scenario, at the measured yield and the A2 cap, with
    their repository-cluster power. Expected cluster sizes are fractional (yield x share x advisories per repository);
    owner-blocked repositories never count."""
    from sentinel.garden.v81 import cohort_build as cb, cohorts, rights

    doc = json.loads(POOL.read_text())
    approved, blocked = cb.approvals()
    capture = rights.DATA / "rights" / "cohort_license_capture_v2.json"
    flags = ({r["repository_key"]: {f.split("(")[0] for f in r["flags"]} for r in json.loads(capture.read_text())["rows"]}
             if capture.is_file() else {})
    per: dict[str, Counter] = defaultdict(Counter)
    for c in doc["candidates"]:
        if c["repository_key"] not in blocked:
            per[c["cohort"]][c["repository_key"]] += 1
    share = cohorts.PARTITION["confirmation"]
    scenarios = {"approved_now": lambda r: r in approved,
                 "plus_clean": lambda r: r in approved or flags.get(r) == set(),
                 "plus_clean_and_copyleft": lambda r: r in approved or (r in flags and flags[r] <= {"COPYLEFT"}),
                 "plus_every_repository_with_a_license_file": lambda r: r in approved or (r in flags and "MISSING" not in flags[r]),
                 "upper_bound_every_non_blocked_repository": lambda r: True}
    out = {"yield_rate": yield_rate, "confirmation_share": share, "license_capture": capture.is_file(), "scenarios": {}}
    for name, admitted in scenarios.items():
        sizes = {k: [min(cap, n * yield_rate * share) for r, n in v.items() if admitted(r)] for k, v in per.items()}
        sizes = {k: v for k, v in sizes.items() if v}
        power = cohorts.cohort_power(sizes)
        out["scenarios"][name] = {"expected_confirmation_families": round(power["families"]),
                                  "repositories": power["repositories"],
                                  "mde_80_icc_0.10": power["by_icc"]["0.10"]["mde_80"],
                                  "mde_80_icc_0.00": power["by_icc"]["0.00"]["mde_80"],
                                  "effective_families_icc_0.10": power["by_icc"]["0.10"]["effective_families"]}
    return out


# ---------------------------------------------------------------------------------------------
# Keyed seal: access separation (the key stays with the owner, outside the repository)
# ---------------------------------------------------------------------------------------------
KEY_ENV = "GARDEN_V81_COHORT_KEY_FILE"
SEAL = DATA / "sealed_commitments.json"
LOCK = DATA / "seal_lock.json"
BUILD = DATA / "build.json"
RESERVATION = DATA / "reservation.json"
RUNS = PROJECT_ROOT / "runs" / "garden_v81" / "cohorts_v2"
UNSEAL_LEDGER = RUNS / "unseal_ledger.json"
MIN_KEY_BYTES = 32


def load_key(path: Path | None = None) -> bytes:
    """The owner's partition key: a file outside the repository, readable by its owner only, >= 32 random bytes."""
    import os
    import stat

    path = path or (Path(os.environ[KEY_ENV]) if os.environ.get(KEY_ENV) else None)
    if path is None or not path.is_file():
        raise SystemExit(f"the v2 cohort key is required ({KEY_ENV}=path to the owner's key file)")
    resolved = path.resolve()
    if resolved.is_relative_to(PROJECT_ROOT.resolve()):
        raise SystemExit("the cohort key must live outside the repository")
    if stat.S_IMODE(resolved.stat().st_mode) & 0o077:
        raise SystemExit("the cohort key file must be readable by its owner only (chmod 600)")
    key = resolved.read_bytes()
    if len(key) < MIN_KEY_BYTES:
        raise SystemExit(f"the cohort key must hold at least {MIN_KEY_BYTES} random bytes")
    return key


def keygen(path: Path) -> dict[str, str]:
    """For the owner: create a new key file (never inside the repository)."""
    import os
    import secrets

    if path.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        raise SystemExit("the cohort key must live outside the repository")
    if path.exists():
        raise SystemExit(f"{path} exists; a key is never overwritten")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(secrets.token_bytes(64))
    return {"key_file": str(path), "fingerprint": fingerprint(load_key(path))}


def fingerprint(key: bytes) -> str:
    return hashlib.sha256(b"gv81-cohort-key-fingerprint:" + key).hexdigest()


def _hmac(key: bytes, text: str) -> str:
    import hmac

    return hmac.new(key, text.encode(), "sha256").hexdigest()


def role(key: bytes, candidate_id: str) -> str:
    from sentinel.garden.v81 import cohorts

    return cohorts.keyed_role(key, candidate_id)


def seal(key: bytes) -> dict[str, Any]:
    """Keyed commitments of both roles (HMAC, not invertible without the key), the key's fingerprint and the pool
    digest. No member of either role is listed: with the committed pool, a listed calibration role would reveal the
    confirmation role as its complement."""
    from sentinel.garden.v81 import cohorts

    pool_raw = POOL.read_bytes()
    candidates = json.loads(pool_raw)["candidates"]
    commitments: dict[str, list[str]] = {"calibration": [], "confirmation": []}
    counts: dict[str, Counter] = defaultdict(Counter)
    for c in candidates:
        r = role(key, c["candidate_id"])
        commitments[r].append(_hmac(key, f"{r}:{c['candidate_id']}"))
        counts[c["cohort"]][r] += 1
    doc = {"version": VERSION, "salt_id": cohorts.KEYED_SALT_ID, "key_fingerprint": fingerprint(key),
           "pool_sha256": hashlib.sha256(pool_raw).hexdigest(), "partition": cohorts.PARTITION,
           "commitments": {r: sorted(v) for r, v in commitments.items()},
           "advisories_by_cohort_and_role": {k: dict(v) for k, v in sorted(counts.items())},
           "rule": "roles are derived only with the owner's key; the confirmation items are materialized once, after the "
                   "frozen study plan's training (cohorts_v2 unseal)"}
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    if SEAL.is_file() and SEAL.read_text() != text:
        raise SystemExit("the v2 seal is frozen; a different pool or key needs a new version")
    SEAL.write_text(text)
    LOCK.write_text(json.dumps({"seal": SEAL.name, "seal_sha256": hashlib.sha256(text.encode()).hexdigest()}, indent=1,
                               sort_keys=True) + "\n")
    return {k: v for k, v in doc.items() if k != "commitments"}


def load_seal(key: bytes) -> dict[str, Any]:
    """The v2 seal, verified against its lock, the pool and the key (fail closed)."""
    from sentinel.garden.v81.cohorts import SealError

    try:
        raw = SEAL.read_bytes()
        lock = json.loads(LOCK.read_text())
    except (OSError, ValueError) as exc:
        raise SealError(f"the v2 seal or its lock is missing: {type(exc).__name__}") from exc
    if lock.get("seal_sha256") != hashlib.sha256(raw).hexdigest():
        raise SealError("the v2 seal differs from its lock")
    doc = json.loads(raw)
    if doc.get("key_fingerprint") != fingerprint(key):
        raise SealError("this key is not the key the v2 cohort was sealed with")
    if doc.get("pool_sha256") != hashlib.sha256(POOL.read_bytes()).hexdigest():
        raise SealError("the v2 pool differs from the sealed one")
    for c in json.loads(POOL.read_text())["candidates"]:
        r = role(key, c["candidate_id"])
        if _hmac(key, f"{r}:{c['candidate_id']}") not in set(doc["commitments"][r]):
            raise SealError("the v2 commitments do not match the pool under this key")
    return doc


def context(key: bytes):
    """The cohort builder's context for v2: keyed roles and item identifiers; nothing identifying is committed."""
    from sentinel.garden.v81 import cohort_build

    load_seal(key)
    candidates = json.loads(POOL.read_text())["candidates"]
    return cohort_build.Context(name="v2", candidates=lambda: candidates, role=lambda cid: role(key, cid),
                                pool_path=POOL, seal_path=SEAL, build_path=BUILD, runs=RUNS, calibration_manifest=None,
                                public_identifiers=False, make_id=lambda rid: "gv81k-" + _hmac(key, f"item:{rid}")[:16])


def build(key: bytes, workers: int = 4, log=print) -> dict[str, Any]:
    from sentinel.garden.v81 import cohort_build

    return cohort_build.build(workers=workers, log=log, context=context(key))


def unseal(key: bytes, plan_path: Path | None = None, workers: int = 4, log=print) -> dict[str, Any]:
    """Once, after every arm of the frozen study plan completed, with the owner's approval: rebuild and write the
    confirmation items only if the whole rebuild equals the committed build."""
    import os

    from sentinel.garden.v81 import cohort_build, cohorts

    if os.environ.get(cohorts.UNSEAL) != "1":
        raise SystemExit(f"the v2 confirmation cohort is sealed; {cohorts.UNSEAL}=1 (owner decision) is required")
    receipt = cohorts.verify_training_completed(plan_path)
    seal_sha = hashlib.sha256(SEAL.read_bytes()).hexdigest()
    used = json.loads(UNSEAL_LEDGER.read_text()) if UNSEAL_LEDGER.is_file() else {}
    if used.get(seal_sha) not in (None, receipt["plan_sha256"]):
        raise SystemExit("this v2 confirmation cohort was already unsealed for another study plan")
    result = cohort_build.build(workers=workers, log=log, context=context(key), confirmation=True)
    UNSEAL_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    UNSEAL_LEDGER.write_text(json.dumps({**used, seal_sha: receipt["plan_sha256"]}, indent=1, sort_keys=True) + "\n")
    return result


def reserve(statement: str) -> dict[str, Any]:
    """The owner adopts the reservation: from now on, no training intake admits a v2 pool advisory or a repository
    of the reserved cohort (c3_reserved)."""
    if not statement.strip():
        raise SystemExit("the owner's statement is required verbatim")
    if RESERVATION.exists():
        raise SystemExit(f"{RESERVATION} exists; the reservation is never rewritten")
    doc = json.loads(POOL.read_text())
    value = {"version": VERSION, "statement": statement.strip(), "pool_sha256": hashlib.sha256(POOL.read_bytes()).hexdigest(),
             "repositories": doc["reserved_repositories"],
             "advisories": sorted({a for c in doc["candidates"] for a in [c["advisory"], *c["aliases"]]})}
    RESERVATION.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    return {"repositories": len(value["repositories"]), "advisories": len(value["advisories"])}


def reserved() -> tuple[set[str], set[str]]:
    """(reserved repositories, reserved advisories); empty until the owner adopted the reservation."""
    if not RESERVATION.is_file():
        return set(), set()
    doc = json.loads(RESERVATION.read_text())
    return set(doc["repositories"]), set(doc["advisories"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.cohorts_v2")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--osv-dir", type=Path)
    m = sub.add_parser("measure")
    m.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("projection")
    r.add_argument("--yield-rate", type=float)
    k = sub.add_parser("keygen", help="owner only: create the partition key outside the repository")
    k.add_argument("--key-file", type=Path, required=True)
    for name in ("seal", "build", "unseal"):
        x = sub.add_parser(name, help=f"{name} the keyed v2 cohort (needs {KEY_ENV})")
        x.add_argument("--workers", type=int, default=4)
    v = sub.add_parser("reserve", help="owner decision: reserve the v2 pool against any future training")
    v.add_argument("--statement", required=True)
    args = parser.parse_args(argv)
    if args.command == "keygen":
        print(json.dumps(keygen(args.key_file), indent=1))
        return 0
    if args.command in ("seal", "build", "unseal"):
        key = load_key()
        fn = {"seal": lambda: seal(key), "build": lambda: build(key, args.workers),
              "unseal": lambda: unseal(key, workers=args.workers)}[args.command]
        print(json.dumps(fn(), indent=1, sort_keys=True))
        return 0
    if args.command == "reserve":
        print(json.dumps(reserve(args.statement), indent=1, sort_keys=True))
        return 0
    if args.command == "pool":
        print(json.dumps(pool(args.osv_dir), indent=1, sort_keys=True))
    elif args.command == "measure":
        print(json.dumps(measure(workers=args.workers), indent=1, sort_keys=True))
    else:
        rate = args.yield_rate or json.loads(MEASUREMENT.read_text())["yield"]
        print(json.dumps(projection(rate), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
