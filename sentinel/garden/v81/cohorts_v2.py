"""Garden v8.1 evaluation cohorts, version 2: a separately versioned, keyed confirmation pool.
Power is assessed on actual qualified pairs (docs/GARDEN_V81_PREREGISTRATION.md; the v1 seal and its pools stay unchanged).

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

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.v81.membership import training_index

VERSION = "sentinel-garden-v81-cohorts-2"
DATA = PROJECT_ROOT / "data" / "garden" / "v81" / "cohorts_v2"
POOL = DATA / "pool.json"
MEASUREMENT = DATA / "measurement.json"
SEED = PROJECT_ROOT / "data" / "garden" / "seed_v6"
ECOSYSTEMS = ("Go", "npm", "PyPI")


def training_repositories() -> set[str]:
    return set(training_index(PROJECT_ROOT).values())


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
    # Also retain the original exclusion of validation and unused v8 inventory repositories.
    train_repos.update(json.loads(line)["repository_key"].lower() for line in
                       (PROJECT_ROOT / "data/garden/v8/families.jsonl").read_text().splitlines())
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
    if POOL.exists() and json.loads(POOL.read_bytes()) != doc:
        raise SystemExit("the recorded pool is immutable, use a new cohort version")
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

    if SEAL.exists() or MEASUREMENT.exists():
        raise SystemExit("the role-free pilot is frozen")
    doc = {"candidates": eligible_candidates()}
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


def canonical_candidates(candidates: list[dict]) -> list[dict]:
    """One deterministic representative per transitive alias/fix component, before partition."""
    from sentinel.garden.v81.cohort_build import rank_key

    parent = {}

    def root(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    seen = {}
    ordered = sorted(candidates, key=lambda row: rank_key(row["candidate_id"]))
    for row in ordered:
        cid = row["candidate_id"]
        if cid in parent:
            raise ValueError("duplicate candidate identifier")
        parent[cid] = cid
        for token in [row["advisory"], *row["aliases"], *row["commits"]]:
            parent[root(cid)] = root(seen.setdefault(token.upper(), cid))
    unique = {}
    for row in ordered:
        unique.setdefault(root(row["candidate_id"]), row)
    return list(unique.values())


def eligible_candidates() -> list[dict]:
    """Conservative repository exclusion for the historical references and screening sets."""
    from sentinel.garden.v8 import common
    from sentinel.garden.v81 import cohort_build

    raw = POOL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "af11b56b1fea4969af33343488794927983e23f319d2f7d99d3c20d43eda9aa7":
        raise SystemExit("different v2 pool: use a new version")
    candidates = json.loads(raw)["candidates"]
    excluded = {a.upper() for a in excluded_advisories()}
    repos = training_repositories() | common.pilot()["repositories"]
    commits = set(common.pilot()["fix_commits"])
    for line in (SEED / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if (row["governance"]["approval_status"] == "training_approved"
                or row["evaluation_role"] in {"validation", "development", "retired_development", "external_benchmark"}):
            repos.add(row["provenance"]["repository_key"].lower())
            commits.add(row["provenance"].get("fixed_revision"))
    for line in (PROJECT_ROOT / "data/garden/v8/families.jsonl").read_text().splitlines():
        row = json.loads(line)
        repos.add(row["repository_key"].lower())
        commits.update(row["fix_commits"])
    calibration = json.loads(cohort_build.BUILD.read_bytes())["calibration"]["verdicts"]
    seen = {v["candidate_id"] for v in calibration if v["status"] == "accepted"}
    for row in json.loads(cohort_build.POOL.read_bytes())["candidates"]:
        if row["candidate_id"] in seen:
            repos.add(row["repository_key"].lower())
    cutoff = common.split_settings().temporal_cutoff[:10]
    result = []
    for c in canonical_candidates(candidates):
        repo = c["repository_key"].lower()
        if c["cohort"] != classify(common.bucket(repo), c["published"][:10] >= cutoff):
            raise SystemExit("ineligible or inconsistent v2 split")
        if (repo in repos or commits.intersection(c["commits"])
                or excluded.intersection(a.upper() for a in [c["advisory"], *c["aliases"]])):
            continue
        result.append(c)
    return result


def projection(yield_rate: float | None = None, cap: int = 12, *, draws: int = 2000,
               seed: int = 20261212) -> dict[str, Any]:
    """Posterior predictive planning only. No HMAC, source reads or actual roles."""
    import random
    from statistics import fmean

    from sentinel.garden.v81 import cohort_build as cb
    from sentinel.garden.v81 import cohorts, rights

    if yield_rate is not None and not 0 <= yield_rate <= 1:
        raise ValueError("yield must be a probability")
    if type(cap) is not int or not 1 <= cap <= cb.MAX_FAMILIES_PER_REPOSITORY or draws < 1:
        raise ValueError("invalid cap or draw count")
    pilot = json.loads(MEASUREMENT.read_bytes())
    raw = POOL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pilot["pool_sha256"]:
        raise ValueError("pilot belongs to a different pool")
    sample = {}
    for source, stages in sorted(pilot["stages"].items()):
        n = stages["pool"] - sum(v for k, v in stages.items() if k.startswith(("rights:owner_", "rights:repository_", "a2_cap:repository_candidate")))
        sample[source] = (stages.get("accepted", 0), n)
    if tuple(map(sum, zip(*sample.values()))) != (pilot["accepted"], pilot["processed"]):
        raise ValueError("pilot denominator mismatch")
    approved, blocked = cb.approvals()
    capture = rights.DATA / "rights" / "cohort_license_capture_v2.json"
    flags = {r["repository_key"]: {f.split("(")[0] for f in r["flags"]}
             for r in json.loads(capture.read_bytes())["rows"]}
    scenarios = ["approved_now", "plus_clean", "plus_clean_and_copyleft",
                 "plus_every_repository_with_a_license_file", "upper_bound_every_non_blocked_repository"]
    candidates = eligible_candidates()
    counts = Counter((c["repository_key"], c["cohort"]) for c in candidates if c["repository_key"] not in blocked)
    groups = [[] for _ in scenarios]
    for (repo, source), n in sorted(counts.items()):
        flags_here = flags.get(repo, {"MISSING"})
        level = (0 if repo in approved else 1 if not flags_here else 2 if flags_here <= {"COPYLEFT"}
                 else 3 if "MISSING" not in flags_here else 4)
        groups[level].append((repo, source, n))
    rng = random.Random(seed)
    share = cohorts.PARTITION["confirmation"]
    ref = json.loads(cohorts.INTEGRITY.read_bytes())["power"]["validation"]["cross_pair_auc:B_context"]
    sims = {name: defaultdict(list) for name in scenarios}
    for _ in range(draws):
        rates = {k: rng.betavariate(a + .5, n - a + .5) if yield_rate is None else yield_rate
                 for k, (a, n) in sample.items()}
        occupied = Counter()
        calibration = 0
        for name, group in zip(scenarios, groups):
            for repo, source, n in group:
                # The builder processes at most 40 per (source, role, repository).
                confirm = sum(rng.random() < share for _ in range(n))
                for role, size in enumerate((confirm, n - confirm)):
                    qualified = min(cap, sum(rng.random() < rates[source]
                                             for _ in range(min(size, cb.MAX_PROCESSED_PER_REPOSITORY))))
                    if role:
                        calibration += qualified
                    elif qualified:
                        occupied[repo] += qualified
            sizes = list(occupied.values())  # merge repositories repeated across sources
            total = sum(sizes)
            sim = sims[name]
            sim["confirmation_families"].append(total)
            sim["confirmation_negatives"].append(total)
            sim["calibration_negatives"].append(calibration)
            sim["repositories"].append(len(sizes))
            for rho in (0., .1):
                deff = cohorts.design_effect(sizes, rho)
                eff = total / deff
                sim[f"effective_families_icc_{rho:.2f}"].append(eff)
                mdes = sim[f"mde_80_icc_{rho:.2f}"]
                if eff:
                    mdes.append(cohorts.mde(eff, ref["median_se"], ref["families"]))
    result = {}
    for name, sim in sims.items():
        row = {"empty_draws": sim["confirmation_families"].count(0), "p05_p95": {}}
        for metric, values in sim.items():
            digits = 5 if metric.startswith("mde") else 2
            values.sort()
            row[metric] = round(fmean(values), digits) if values else None
            row["p05_p95"][metric] = [round(values[int(p * (len(values)-1))], digits)
                                       for p in (.05, .95)] if values else None
        row["expected_confirmation_families"] = row.pop("confirmation_families")
        result[name] = row
    return {"draws": draws, "seed": seed, "confirmation_share": share, "fixed_yield_override": yield_rate,
            "source_accepted_processed": sample, "pool_sha256": pilot["pool_sha256"],
            "eligible_candidates": len(candidates), "eligible_repositories": len({c["repository_key"] for c in candidates}), "cap": cap, "scenarios": result,
            "basis": "Independent Jeffreys beta posteriors per source. Conditional Bernoulli yields. "
                     "One B_context negative per qualified pair assumed. MDE conditional on nonempty draws. "
                     "Planning only. Approval selection, within-repository yield correlation and domain shift unmodelled."}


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
    info = resolved.stat()
    if path.is_symlink() or info.st_nlink != 1 or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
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
    return {"fingerprint": fingerprint(load_key(path))}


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
    if SEAL.exists() and json.loads(SEAL.read_bytes())["pool_sha256"] != hashlib.sha256(pool_raw).hexdigest():
        raise SystemExit("the v2 seal is frozen")
    decisions = decision_binding()
    candidates = eligible_candidates()
    commitments: dict[str, list[str]] = {"calibration": [], "confirmation": []}
    counts: dict[str, Counter] = defaultdict(Counter)
    for c in candidates:
        r = role(key, c["candidate_id"])
        commitments[r].append(_hmac(key, f"{r}:{c['candidate_id']}"))
        counts[c["cohort"]][r] += 1
    doc = {"version": VERSION, "decisions": decisions, "salt_id": cohorts.KEYED_SALT_ID, "key_fingerprint": fingerprint(key),
           "pool_sha256": hashlib.sha256(pool_raw).hexdigest(), "partition": cohorts.PARTITION,
           "commitments": {r: sorted(v) for r, v in commitments.items()},
           "advisories_by_cohort_and_role": {k: dict(v) for k, v in sorted(counts.items())},
           "rule": "roles are derived only with the owner's key; the confirmation items are materialized once, after the "
                   "frozen study plan's training (cohorts_v2 unseal)"}
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    if SEAL.is_file() and SEAL.read_text() != text:
        raise SystemExit("the v2 seal is frozen; a different pool or key needs a new version")
    from sentinel.eval.checkpoint import atomic_write_text

    lock = {"seal": SEAL.name, "seal_sha256": hashlib.sha256(text.encode()).hexdigest()}
    if LOCK.exists() and json.loads(LOCK.read_bytes()) != lock:
        raise SystemExit("the v2 seal lock is frozen")
    atomic_write_text(SEAL, text)
    atomic_write_text(LOCK, json.dumps(lock, indent=1, sort_keys=True) + "\n")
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
    from sentinel.garden.v81 import cohorts

    expected = {"calibration": [], "confirmation": []}
    counts = defaultdict(Counter)
    for c in eligible_candidates():
        r = role(key, c["candidate_id"])
        expected[r].append(_hmac(key, f"{r}:{c['candidate_id']}"))
        counts[c["cohort"]][r] += 1
    if (doc.get("commitments") != {r: sorted(v) for r, v in expected.items()}
            or doc.get("version") != VERSION or doc.get("salt_id") != cohorts.KEYED_SALT_ID
            or doc.get("partition") != cohorts.PARTITION or doc.get("decisions") != decision_binding()
            or doc.get("advisories_by_cohort_and_role") != counts):
        raise SealError("v2 seal does not match the authorized pool under this key")
    return doc


def context(key: bytes):
    """The cohort builder's context for v2: keyed roles and item identifiers; nothing identifying is committed."""
    from sentinel.garden.v81 import cohort_build

    load_seal(key)
    candidates = eligible_candidates()
    return cohort_build.Context(name="v2", candidates=lambda: candidates, role=lambda cid: role(key, cid),
                                pool_path=POOL, seal_path=SEAL, build_path=BUILD, runs=RUNS, calibration_manifest=None,
                                public_identifiers=False, make_id=lambda rid: "gv81k-" + _hmac(key, f"item:{rid}")[:16])


def build(key: bytes, workers: int = 4, log=print) -> dict[str, Any]:
    from sentinel.garden.v81 import cohort_build

    if UNSEAL_LEDGER.exists():
        raise SystemExit("v2 has already entered unsealing")
    return cohort_build.build(workers=workers, log=log, context=context(key))


def unseal(key: bytes, plan_path: Path | None = None, workers: int = 4, log=print) -> dict[str, Any]:
    """Once, after every arm of the frozen study plan completed, with the owner's approval: rebuild and write the
    confirmation items only if the whole rebuild equals the committed build."""
    import os

    from sentinel.garden.v81 import cohort_build, cohorts

    if os.environ.get(cohorts.UNSEAL) != "1":
        raise SystemExit(f"the v2 confirmation cohort is sealed; {cohorts.UNSEAL}=1 (owner decision) is required")
    receipt = cohorts.verify_training_completed(plan_path)
    cohorts.validate_plan(plan_path or cohorts.STUDY_PLAN, "v2")
    seal_sha = hashlib.sha256(SEAL.read_bytes()).hexdigest()
    used = json.loads(UNSEAL_LEDGER.read_text()) if UNSEAL_LEDGER.is_file() else {}
    if used.get(seal_sha) not in (None, receipt["plan_sha256"]):
        raise SystemExit("this v2 confirmation cohort was already unsealed for another study plan")
    ctx = context(key)
    UNSEAL_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    cohort_build._write(UNSEAL_LEDGER, {**used, seal_sha: receipt["plan_sha256"]})
    return cohort_build.build(workers=workers, log=log, context=ctx, confirmation=True)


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
    from sentinel.garden.v81 import cohort_build
    cohort_build._write(RESERVATION, value)
    return {"repositories": len(value["repositories"]), "advisories": len(value["advisories"])}


def reserved() -> tuple[set[str], set[str]]:
    """(reserved repositories, reserved advisories); empty until the owner adopted the reservation."""
    if not RESERVATION.is_file():
        if SEAL.exists() or LOCK.exists() or BUILD.exists():
            raise SystemExit("missing evaluation reservation")
        return set(), set()
    doc = json.loads(RESERVATION.read_text())
    raw = POOL.read_bytes()
    rows = json.loads(raw)["candidates"]
    if (doc.get("pool_sha256") != hashlib.sha256(raw).hexdigest() or not doc.get("statement", "").strip()
            or doc.get("version") != VERSION
            or doc.get("repositories") != sorted({c["repository_key"] for c in rows if c["cohort"] == "c3_reserved"})
            or doc.get("advisories") != sorted({a for c in rows for a in [c["advisory"], *c["aliases"]]})):
        raise SystemExit("inconsistent evaluation reservation")
    return set(doc["repositories"]), set(doc["advisories"])


def decision_binding() -> dict:
    from sentinel.garden.v81 import cohort_build

    if not reserved()[0] or not (DATA.parent / "approvals_cohorts_v2.yaml").is_file():
        raise SystemExit("v2 requires recorded rights and reservation decisions")
    import yaml

    decisions = yaml.safe_load((DATA.parent / "approvals_cohorts_v2.yaml").read_bytes())["repositories"]
    if not decisions or any(r["decision"] != "approved_for_evaluation" for r in decisions):
        raise SystemExit("v2 decisions must be evaluation only")
    paths = [RESERVATION, *[p for p in cohort_build.APPROVAL_FILES if p.is_file()]]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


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
        import fcntl
        import os
        if args.command == "seal" and os.environ.get("GARDEN_V81_A3_APPROVED") != "1":
            raise SystemExit("the owner must adopt amendment A3 before sealing")
        key = load_key()
        fn = {"seal": lambda: seal(key), "build": lambda: build(key, args.workers),
              "unseal": lambda: unseal(key, workers=args.workers)}[args.command]
        RUNS.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (RUNS / "workflow.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
        rate = args.yield_rate
        print(json.dumps(projection(rate), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
