"""Garden v8.1 C1/C2 evaluation cohort builder (pre-registration § 4; amendment A2 in force since 2026-12-11).

Stages (one machine-readable verdict per candidate; label-blind and identical for every arm):

1. pool      the C1/C2 pool advisories of the sealed OSV snapshots (both partition roles, unmarked), with public
             metadata, recorded in data/garden/v81/cohorts/pool.json; `--replay` rebuilds from it without a snapshot.
             The snapshot digests must equal the seal's.
2. rights    before anything is fetched: the repository needs a recorded approval (training approval in
             approvals.yaml / approvals_v81.yaml, or evaluation-only approval in approvals_cohorts.yaml) and must not
             be blocked; after the build, the approved license file must be unchanged at the used revision.
3. acquire   the intake's acquisition and localization (sentinel.garden.v81.intake) with the cohort's date rule:
             C2 (temporal) needs the fix commit after the cutoff; C1 (validation-bucket repositories, never trained)
             accepts either side.
4. build     the frozen v8 family builder.
5. qualify   one family per advisory and fix commit; near-duplicate exclusion (token 5-shingle Jaccard >= 0.85)
             against every training family (v8, Beta-2), the development cohorts (v8 evaluation items, ESS pilot)
             and every earlier cohort family of either role; A2: at most 12 families per repository, per cohort and
             role, taken in a deterministic salted label-blind order (at most 40 processed).
6. items     detection records (conditions A_isolated and B_context) after the v8 grounding rule and contradiction
             quarantine, as evaluation items and private labels.

The calibration role is materialized (runs/garden_v81/cohorts/calibration/, committed manifest). The confirmation
role is **never written**: only label-free aggregates (families, repositories, cluster sizes, languages, item counts)
and a SHA-256 commitment over its items are committed, and confirmation candidates keep no acquisition cache and no
source tree. After the frozen study plan's training, `materialize-confirmation` (cohorts.unseal: owner approval,
completed training, single use) rebuilds the items and refuses unless they match the commitment.

    ESS_TOKENIZER_JSON=... python -m sentinel.garden.v81.cohort_build build (--osv-dir DIR | --replay)
    ESS_TOKENIZER_JSON=... GARDEN_V81_UNSEAL_APPROVED=1 python -m sentinel.garden.v81.cohort_build materialize-confirmation --replay
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.v81 import cohorts, intake

VERSION = "garden-v81-cohort-build-1"
DATA = cohorts.DATA / "cohorts"
POOL = DATA / "pool.json"
BUILD = DATA / "build.json"
CALIBRATION_MANIFEST = DATA / "calibration_manifest.json"
RUNS = PROJECT_ROOT / "runs" / "garden_v81" / "cohorts"
MAX_FAMILIES_PER_REPOSITORY = 12  # A2 (owner approval 2026-12-11), per cohort and role
MAX_PROCESSED_PER_REPOSITORY = 40
NEAR_DUPLICATE = 0.85
ITEM_SALT = "gv81-cohort-items-v1"
RANK_SALT = "gv81-cohort-rank"
WINDOWS = {"repo_disjoint": "any", "temporal": "after_cutoff",  # v1 cohorts
           "c1_ext": "any", "c2_ext": "after_cutoff", "c3_reserved": "before_cutoff"}  # v2 (cohorts_v2)
CONDITIONS = ("A_isolated", "B_context")
APPROVAL_FILES = (PROJECT_ROOT / "data" / "garden" / "approvals.yaml", cohorts.DATA / "approvals_v81.yaml",
                  cohorts.DATA / "approvals_cohorts.yaml", cohorts.DATA / "approvals_cohorts_v2.yaml")
EVALUATION_DECISIONS = ("approved_for_training", "approved_for_evaluation")


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(path)


def rank_key(candidate_id: str) -> str:
    return hashlib.sha256(f"{RANK_SALT}:{candidate_id}".encode()).hexdigest()


# ---------------------------------------------------------------------------------------------
# 1. pool
# ---------------------------------------------------------------------------------------------
def pool(osv_dir: Path | None = None, replay: bool = False) -> list[dict[str, Any]]:
    seal = cohorts.load_seal()  # fail closed
    if replay:
        if not POOL.is_file():
            raise SystemExit(f"--replay needs the recorded pool {POOL}")
        doc = json.loads(POOL.read_text())
    else:
        if osv_dir is None:
            raise SystemExit("--osv-dir or --replay is required")
        digests = intake.snapshot_digests(osv_dir)
        if digests != seal["osv_snapshots_sha256"]:
            raise SystemExit("the OSV snapshots differ from the ones the cohorts were sealed on")
        keys = cohorts.pools(osv_dir)["_keys"]
        advisories = {f"{eco}:{k}": a for eco in ("Go", "npm", "PyPI")
                      for k, a in cohorts.osv_advisories(osv_dir / f"{eco}.zip").items()}
        rows = []
        for cohort, members in sorted(keys.items()):
            for key in sorted(members):
                a = advisories[key]
                repo = sorted(r for r, _ in a["commits"])[0]
                eco, advisory = key.split(":", 1)
                rows.append({"candidate_id": key, "cohort": cohort, "ecosystem": eco, "advisory": advisory,
                             "aliases": sorted(a["aliases"]), "repository_key": repo,
                             "commits": sorted(sha for r, sha in a["commits"] if r == repo),
                             "cwes": sorted(a["cwes"]), "published": a["published"]})
        doc = {"version": VERSION, "osv_snapshots_sha256": digests, "candidates": rows,
               "note": "both partition roles, unmarked; the roles follow cohorts.role_of (public salt)"}
        _write(POOL, doc)
    if doc["osv_snapshots_sha256"] != seal["osv_snapshots_sha256"]:
        raise SystemExit("the recorded pool was not drawn from the sealed snapshots")
    check_pool(doc["candidates"], seal)
    return doc["candidates"]


def check_pool(candidates: list[dict[str, Any]], seal: dict[str, Any]) -> None:
    """Every sealed member is in the pool and the calibration lists agree (counts only; no member is listed)."""
    keys = {c["candidate_id"] for c in candidates}
    committed = set(seal["confirmation_commitments"])
    found = sum(1 for k in keys if cohorts.role_of(k) == "confirmation" and cohorts.commitment(k) in committed)
    listed = {k for c in seal["cohorts"].values() for k in c["calibration"]}
    if found != len(committed) or not listed <= keys:
        raise SystemExit(f"the pool does not cover the seal ({found} of {len(committed)} confirmation members, "
                         f"{len(listed - keys)} calibration members missing)")


# ---------------------------------------------------------------------------------------------
# 2. rights
# ---------------------------------------------------------------------------------------------
def approvals() -> tuple[dict[str, dict[str, Any]], set[str]]:
    """(approved entries usable for evaluation, blocked repositories) over every recorded decision file."""
    approved: dict[str, dict[str, Any]] = {}
    blocked: set[str] = set()
    for path in APPROVAL_FILES:
        if not path.is_file():
            continue
        for e in yaml.safe_load(path.read_text())["repositories"]:
            repo = e["repository_key"].lower()
            if e["decision"] == "blocked":
                blocked.add(repo)
            elif e["decision"] in EVALUATION_DECISIONS:
                approved.setdefault(repo, e)
    return {r: e for r, e in approved.items() if r not in blocked}, blocked


def license_rights(repo: str, tree: Path, entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    entry = entries.get(repo.lower())
    if entry is None:
        return {"pool": "rights_pending", "reason": "repository_not_owner_approved"}
    allowed = {entry["license_file_sha256"], *entry.get("additional_license_file_sha256s", [])}
    path = tree / entry["license_file"]
    digest = (hashlib.sha256(path.read_bytes()).hexdigest()
              if path.is_file() and path.resolve().is_relative_to(tree.resolve()) and not path.is_symlink() else None)
    if not digest or digest not in allowed:
        return {"pool": "rights_pending", "reason": "approved_license_file_differs_at_used_revision"}
    return {"pool": "approved", "license": entry["license_spdx"], "decision": entry["decision"]}


# ---------------------------------------------------------------------------------------------
# 3-4. acquire and build
# ---------------------------------------------------------------------------------------------
def build_candidate(c: dict[str, Any], role: str, entries: dict[str, dict[str, Any]], names: dict[str, str],
                    runs: Path | None = None) -> dict[str, Any]:
    """One candidate; confirmation candidates keep nothing on disk (no acquisition cache, tree removed)."""
    from sentinel.garden.v8 import acquire, factory

    runs = runs or RUNS
    keyed = c["cohort"] in {"c1_ext", "c2_ext", "c3_reserved"}
    sealed = keyed or role == "confirmation"
    a = intake.acquire_candidate(c, cache_dir=None if sealed else runs / "acquired", window=WINDOWS[c["cohort"]],
                                 prefix="gv81-co-")
    if keyed and a.get("status") == "deferred":
        raise SystemExit("transient v2 acquisition failure, retry before publishing a build")
    if a.get("status") != "localized":
        return {"status": "rejected", "stage": a.get("stage", "acquire_or_localize"),
                "reason": (a.get("reason") or "unknown").split(":")[0]}
    tree = acquire.TREES / a["fix"]
    try:
        if keyed:
            for side in ("vulnerable", "fixed"):
                rights = license_rights(c["repository_key"], tree / side, entries)
                if rights["pool"] != "approved":
                    return {"status": "rejected", "stage": "rights", "reason": rights["reason"]}
        cache = runs / "families" / f"{a['family_id']}.json"
        spec = {**intake.spec_for(c, a), "source": f"garden-v81-cohort-{c['ecosystem'].lower()}"}
        key = hashlib.sha256(json.dumps([VERSION, spec], sort_keys=True).encode()).hexdigest()
        family = None
        if not sealed and cache.is_file():
            cached = json.loads(cache.read_text())
            family = cached if cached.get("spec_sha256") == key else None
        if family is None:
            family = {**factory.build_one(spec, names), "spec_sha256": key}
            if not sealed:
                intake._write(cache, family)
        if family.get("status") == "built":
            family = {**family, "rights": license_rights(c["repository_key"], tree / "vulnerable", entries)}
        return {**family, "fix": a["fix"]}
    finally:
        if sealed:
            shutil.rmtree(tree, ignore_errors=True)


# ---------------------------------------------------------------------------------------------
# 5. qualify
# ---------------------------------------------------------------------------------------------
def _vulnerable_code(f: dict[str, Any]) -> str:
    vul = [r for r in f.get("records") or [] if r.get("variant") == "vulnerable" and r.get("task") == "detection"]
    return vul[0]["messages"][1]["content"].split("\nCode:\n", 1)[-1] if vul else ""


def reference_shingles() -> list[tuple[str, set[int]]]:
    """Training (v8 families, Beta-2 new families) and development (v8 evaluation items, ESS pilot) references."""
    from sentinel.garden.v81 import forensics
    from sentinel.garden.v81.membership import training_index
    from sentinel.train.garden_v8 import load_export

    training_index(PROJECT_ROOT)
    beta = load_export(PROJECT_ROOT / "runs/garden_v81/export", cohorts.DATA / "export_manifest.json")
    refs = []
    for split in beta["splits"].values():
        for r in split:
            if r["task"] == "detection":
                code = r["messages"][1]["content"].split("\nCode:\n", 1)[-1]
                refs.append((r["family_id"], intake._code_shingles(r["language"], code)))
    for loader in (forensics.v8_validation_cohort, forensics.ess_cohort):
        _, inputs = loader()
        if not inputs:
            raise ValueError("missing evaluation references")
        refs.extend(("evaluation", intake._code_shingles(v["language"].lower(), v["code"])) for v in inputs.values())
    return refs


def qualify(built: list[dict[str, Any]], refs: list[tuple[str, set[int]]], cap: int = MAX_FAMILIES_PER_REPOSITORY) -> dict[str, dict[str, Any]]:
    """Verdict per candidate, in the salted label-blind order over both roles and both cohorts."""
    from sentinel.garden import code as garden_code

    out: dict[str, dict[str, Any]] = {}
    seen_advisories: set[str] = set()
    seen_fixes: set[str] = set()
    accepted: list[tuple[str, set[int]]] = []
    per_repository: Counter = Counter()
    for f in sorted(built, key=lambda f: rank_key(f["candidate_id"])):
        cid = f["candidate_id"]
        if f.get("status") != "built":
            out[cid] = {"status": "rejected", "stage": f.get("stage", "build"), "reason": f.get("reason")}
            continue
        if f["rights"]["pool"] != "approved":
            out[cid] = {"status": "rejected", "stage": "rights", "reason": f["rights"]["reason"]}
            continue
        if set(f["advisories"]) & seen_advisories or f["fix"] in seen_fixes:
            out[cid] = {"status": "rejected", "stage": "dedup", "reason": "advisory_or_fix_already_has_a_family"}
            continue
        sh = intake._code_shingles(f["language"], _vulnerable_code(f))
        if any(other and sh and garden_code.jaccard(sh, other) >= NEAR_DUPLICATE for _, other in refs):
            out[cid] = {"status": "rejected", "stage": "dedup", "reason": "near_duplicate_of_training_or_development_item"}
            continue
        if any(other and sh and garden_code.jaccard(sh, other) >= NEAR_DUPLICATE for _, other in accepted):
            out[cid] = {"status": "rejected", "stage": "dedup", "reason": "near_duplicate_of_cohort_family"}
            continue
        unit = (f["cohort"], f["role"], f["repository_key"].lower())
        if per_repository[unit] >= cap:
            out[cid] = {"status": "rejected", "stage": "a2_cap", "reason": "repository_family_cap"}
            continue
        per_repository[unit] += 1
        seen_advisories |= set(f["advisories"])
        seen_fixes.add(f["fix"])
        accepted.append((cid, sh))
        out[cid] = {"status": "accepted", "family_id": f["family_id"]}
    return out


# ---------------------------------------------------------------------------------------------
# 6. items
# ---------------------------------------------------------------------------------------------
def item_id(record_id: str) -> str:
    return "gv81c-" + hashlib.sha256(f"{ITEM_SALT}:{record_id}".encode()).hexdigest()[:16]


def canonical(item: dict[str, Any]) -> str:
    return json.dumps({k: item[k] for k in ("item_id", "condition", "language", "file", "context", "code")},
                      sort_keys=True, ensure_ascii=False)


def items_and_labels(families: list[dict[str, Any]], make_id: Callable[[str], str] | None = None
                     ) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, Any]]:
    from sentinel.eval.garden_v8_eval import parse_user
    from sentinel.garden.v8 import assemble, quality

    meta = {f["family_id"]: f for f in families}
    records = []
    for f in families:
        for r in f["records"]:
            if r.get("task") == "detection" and r.get("condition") in CONDITIONS:
                records.append(assemble.grounding_fix(r)[0])
    records, quarantined = quality.quarantine(records)
    items: dict[str, list[dict[str, Any]]] = {c: [] for c in CONDITIONS}
    labels = []
    for record in sorted(records, key=lambda r: r["record_id"]):
        case = parse_user(record["messages"][1]["content"])
        iid = (make_id or item_id)(record["record_id"])
        f = meta[record["family_id"]]
        items[record["condition"]].append({"item_id": iid, "condition": record["condition"], "language": case["language"],
                                           "file": case["file"], "context": case["context"], "code": case["code"]})
        target = json.loads(record["messages"][-1]["content"])
        labels.append({"item_id": iid, "family_id": record["family_id"], "condition": record["condition"],
                       "variant": record["variant"], "decision": record["decision"], "language": record["language"],
                       "tier": record["tier"], "cwe": target.get("cwe"), "alternate_cwes": [],
                       "localization": [[target["start_line"], target["end_line"]]] if record["decision"] == "finding" else [],
                       "cohort": f["cohort"], "repository_key": f["repository_key"].lower()})
    for rows in items.values():
        rows.sort(key=lambda r: r["item_id"])
    return items, labels, {"records": len(quarantined.get("records", []))}


def commitment(items: dict[str, list[dict[str, Any]]], labels: list[dict[str, Any]]) -> str:
    lines = sorted([canonical(i) for rows in items.values() for i in rows] + [json.dumps(l, sort_keys=True) for l in labels])
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def aggregates(families: list[dict[str, Any]], items: dict[str, list[dict[str, Any]]], labels: list[dict[str, Any]]) -> dict[str, Any]:
    """Label-free counts (no identifier, no per-item value)."""
    out: dict[str, Any] = {"families": len(families), "by_cohort": {}}
    for cohort in sorted({f["cohort"] for f in families}):
        fams = [f for f in families if f["cohort"] == cohort]
        sizes = sorted(Counter(f["repository_key"].lower() for f in fams).values(), reverse=True)
        out["by_cohort"][cohort] = {"families": len(fams), "repositories": len(sizes), "cluster_sizes": sizes,
                                    "languages": dict(Counter(f["language"] for f in fams))}
    out["items_by_condition"] = {c: len(v) for c, v in items.items()}
    out["items_by_decision"] = dict(Counter(f"{l['condition']}:{l['decision']}" for l in labels))
    return out


def write_items(directory: Path | None, items: dict[str, list[dict[str, Any]]], labels: list[dict[str, Any]]) -> dict[str, Any]:
    from sentinel.eval.checkpoint import atomic_write_text

    label_text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in labels)
    if directory is not None:
        for condition, rows in items.items():
            atomic_write_text(directory / "inputs" / f"{condition}.jsonl",
                              "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
        atomic_write_text(directory / "labels.jsonl", label_text)
    return {"version": VERSION, "families": len({l["family_id"] for l in labels}),
            "conditions": {c: {r["item_id"]: hashlib.sha256(canonical(r).encode()).hexdigest() for r in rows}
                           for c, rows in items.items()},
            "labels_sha256": hashlib.sha256(label_text.encode()).hexdigest()}


# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Context:
    """What distinguishes a cohort version: its pool, role assignment, item identifiers and where results go.
    v1: public salt (integrity only), calibration identifiers public. v2 (cohorts_v2): owner-held key, so roles and item
    identifiers cannot be derived from the repository; nothing identifying a member of either role is committed."""
    name: str
    candidates: Callable[[], list[dict[str, Any]]]
    role: Callable[[str], str]
    pool_path: Path
    seal_path: Path
    build_path: Path
    runs: Path
    calibration_manifest: Path | None  # committed manifest (v1) or None (v2: kept on the evaluation host)
    public_identifiers: bool
    make_id: Callable[[str], str] | None = None


def v1_context(osv_dir: Path | None = None, replay: bool = False) -> Context:
    return Context(name="v1", candidates=lambda: pool(osv_dir, replay), role=cohorts.role_of, pool_path=POOL,
                   seal_path=cohorts.SEAL, build_path=BUILD, runs=RUNS, calibration_manifest=CALIBRATION_MANIFEST,
                   public_identifiers=True)


def build(osv_dir: Path | None = None, *, replay: bool = False, workers: int = 4, confirmation: bool = False,
          log=print, context: Context | None = None) -> dict[str, Any]:
    """The whole cohort build. confirmation=True (only via `materialize_confirmation`) also writes the confirmation
    items after checking them against the committed commitment."""
    from sentinel.ess.patcheval import SourceError
    from sentinel.garden.v8 import factory, regress

    ctx = context or v1_context(osv_dir, replay)
    candidates = ctx.candidates()
    refs = reference_shingles()
    entries, blocked = approvals()
    try:
        names = factory._cwe_names()
    except SourceError:
        names = factory.mitre_cwe_names()
    stages: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    rows: dict[str, dict[str, Any]] = {}
    todo: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in sorted(candidates, key=lambda c: rank_key(c["candidate_id"])):
        role, repo = ctx.role(c["candidate_id"]), c["repository_key"].lower()
        stages[c["cohort"]][role]["pool"] += 1
        if repo in blocked:
            rows[c["candidate_id"]] = {"status": "rejected", "stage": "rights", "reason": "owner_blocked_repository"}
        elif repo not in entries:  # never fetched
            rows[c["candidate_id"]] = {"status": "rejected", "stage": "rights", "reason": "repository_not_owner_approved"}
        elif len(todo[(c["cohort"], role, repo)]) >= MAX_PROCESSED_PER_REPOSITORY:
            rows[c["candidate_id"]] = {"status": "rejected", "stage": "a2_cap", "reason": "repository_candidate_cap"}
        else:
            todo[(c["cohort"], role, repo)].append({**c, "role": role})
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit, cs in todo.items():
        by_repo[unit[2]].extend(cs)
    built: list[dict[str, Any]] = []
    lock = threading.Lock()

    def repo_job(repo: str) -> None:
        for c in by_repo[repo]:
            f = build_candidate(c, c["role"], entries, names, ctx.runs)
            with lock:
                built.append({**f, "candidate_id": c["candidate_id"], "cohort": c["cohort"], "role": c["role"],
                              "repository_key": c["repository_key"]})
                if len(built) % 25 == 0:
                    log(f"[v81-cohorts] built {len(built)}/{sum(len(v) for v in by_repo.values())}")
        shutil.rmtree(regress.GIT_CACHE / repo.replace("/", "__"), ignore_errors=True)

    with ThreadPoolExecutor(max_workers=workers) as pool_:
        list(pool_.map(repo_job, sorted(by_repo)))
    if ctx.name == "v2" and (not built or all(f.get("reason") == "source_unavailable" for f in built)):
        raise SystemExit("no usable acquisition results, refusing to publish a v2 build")
    built.sort(key=lambda f: f["candidate_id"])
    rows.update(qualify(built, refs))
    role_of = {c["candidate_id"]: (c["cohort"], ctx.role(c["candidate_id"])) for c in candidates}
    for cid, row in rows.items():
        cohort, role = role_of[cid]
        stages[cohort][role][f"{row.get('stage', 'accepted')}:{row.get('reason') or 'accepted'}" if row["status"] != "accepted" else "accepted"] += 1
    accepted = {cid for cid, r in rows.items() if r["status"] == "accepted"}
    families = {role: [f for f in built if f["candidate_id"] in accepted and f["role"] == role]
                for role in ("calibration", "confirmation")}
    result: dict[str, Any] = {"version": VERSION, "pool_sha256": hashlib.sha256(ctx.pool_path.read_bytes()).hexdigest(),
                              "seal_sha256": hashlib.sha256(ctx.seal_path.read_bytes()).hexdigest(),
                              "approvals_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                   for p in APPROVAL_FILES if p.is_file()},
                              "a2": {"max_families_per_repository": MAX_FAMILIES_PER_REPOSITORY, "per": "cohort and role",
                                     "order": f"sha256('{RANK_SALT}:' + candidate id), label-blind"},
                              "stages": {c: {r: dict(v) for r, v in by.items()} for c, by in sorted(stages.items())}}
    cal_items, cal_labels, cal_q = items_and_labels(families["calibration"], ctx.make_id)
    manifest = write_items(None, cal_items, cal_labels)
    manifest_text = json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    result["calibration"] = {**aggregates(families["calibration"], cal_items, cal_labels), "quarantined": cal_q,
                             "manifest_sha256": hashlib.sha256(manifest_text.encode()).hexdigest()}
    if ctx.public_identifiers:
        result["calibration"]["verdicts"] = sorted(({"candidate_id": cid, **r} for cid, r in rows.items()
                                                    if role_of[cid][1] == "calibration"), key=lambda r: r["candidate_id"])
    con_items, con_labels, con_q = items_and_labels(families["confirmation"], ctx.make_id)
    result["confirmation"] = {**aggregates(families["confirmation"], con_items, con_labels), "quarantined": con_q,
                              "commitment_sha256": commitment(con_items, con_labels)}
    if ctx.name == "v2":
        for role, labels in (("confirmation", con_labels), ("calibration", cal_labels)):
            pairs = Counter((r["family_id"], r["decision"]) for r in labels
                            if r["condition"] == "B_context" and r["decision"] != "abstain")
            expected = Counter((f["family_id"], decision) for f in families[role]
                               for decision in ("finding", "no_finding"))
            if pairs != expected or len(expected) != 2 * len(families[role]):
                raise SystemExit("incomplete or duplicated B_context families after quarantine")
            result[role]["repository_sizes"] = sorted(Counter(
                f["repository_key"].lower() for f in families[role]).values(), reverse=True)
        if any(not result[r]["families"] for r in ("confirmation", "calibration")):
            raise SystemExit("empty role, refusing to publish a v2 build")
    serialized = json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    if confirmation:  # the whole rebuild must equal the committed build, not only the confirmation commitment
        if serialized != ctx.build_path.read_text():
            raise SystemExit("the rebuilt confirmation items differ from the committed commitment; nothing written")
        con_manifest = write_items(ctx.runs / "confirmation", con_items, con_labels)
        _write(ctx.runs / "confirmation" / "manifest.json", con_manifest)
        return {"confirmation": "materialized; identical to the committed commitment", "families": con_manifest["families"]}
    if cohorts.STUDY_PLAN.is_file():  # a frozen plan binds the build: an identical rebuild only
        bound = json.loads(cohorts.STUDY_PLAN.read_text()).get("cohort_build_sha256")
        if bound and bound != hashlib.sha256(serialized.encode()).hexdigest():
            raise SystemExit("the study plan binds another cohort build; a changed build needs a new decision")
    if ctx.name == "v2" and ctx.build_path.exists() and ctx.build_path.read_text() != serialized:
        raise SystemExit("the recorded v2 build differs, refusing to replace calibration")
    write_items(ctx.runs / "calibration", cal_items, cal_labels)
    _write(ctx.calibration_manifest or ctx.runs / "calibration" / "manifest.json", manifest)
    _write(ctx.build_path, result)
    return {k: v for k, v in result.items() if k not in ("calibration", "confirmation")} | {
        "calibration": {k: v for k, v in result["calibration"].items() if k != "verdicts"},
        "confirmation": result["confirmation"]}


def materialize_confirmation(osv_dir: Path | None = None, *, replay: bool = True, workers: int = 4, log=print) -> dict[str, Any]:
    """After the frozen plan's training: unseal (approval, completed training, single use), then rebuild and verify."""
    candidates = pool(osv_dir, replay)
    members = set(cohorts.unseal([c["candidate_id"] for c in candidates]))
    expected = {c["candidate_id"] for c in candidates if cohorts.role_of(c["candidate_id"]) == "confirmation"
                and cohorts.commitment(c["candidate_id"]) in set(cohorts.load_seal()["confirmation_commitments"])}
    if members != expected:
        raise SystemExit("the unsealed members differ from the pool's confirmation role")
    return build(osv_dir, replay=replay, workers=workers, confirmation=True, log=log)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.cohort_build")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "materialize-confirmation"):
        p = sub.add_parser(name)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--osv-dir", type=Path)
        source.add_argument("--replay", action="store_true", help="use data/garden/v81/cohorts/pool.json")
        p.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "build":
        result = build(args.osv_dir, replay=args.replay, workers=args.workers)
    else:
        result = materialize_confirmation(args.osv_dir, replay=args.replay, workers=args.workers)
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
