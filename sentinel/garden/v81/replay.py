"""Reconstruct only the frozen Beta-2 acceptance set. Never requalify rejected discovery candidates."""
from __future__ import annotations

import fcntl
import hashlib
import json
import secrets
from collections import Counter

from sentinel.garden.v8 import acquire, common, factory
from sentinel.garden.v81 import build, cohorts_v2, intake, membership
from sentinel.train import garden_v8


def frozen_inputs():
    membership.training_index(common.PROJECT_ROOT)
    manifest = json.loads(membership.checked(build.MANIFEST, membership.BETA2))
    wave = intake.output_dir(True)
    discovery = json.loads(membership.checked(wave / "discovered.json", membership.DISCOVERY))["candidates"]
    verdicts = json.loads(membership.checked(wave / "candidates.json", manifest["intake_candidates_sha256"]))
    selected = {r["candidate_id"]: r for r in verdicts if r["status"] == "accepted"}
    ranks = intake.repository_rank([c for c in discovery if not c.get("owner_excluded")])
    pinned = []
    for candidate in discovery:
        verdict = selected.get(candidate["candidate_id"])
        if verdict is None:
            continue
        fixes = [sha for sha in candidate["commits"] if "gv81-rt-" + hashlib.sha256(
            f"{candidate['repository_key']}@{sha}".encode()).hexdigest()[:16] == verdict["family_id"]]
        if len(fixes) != 1 or candidate.get("owner_excluded") or ranks[candidate["candidate_id"]] >= intake.MAX_PROCESSED_PER_REPOSITORY:
            raise ValueError("frozen acceptance has no unique eligible pinned fix")
        pinned.append(({**candidate, "commits": fixes}, verdict))
    counts = Counter(c["repository_key"] for c, _ in pinned)
    if len(pinned) != len(selected) or max(counts.values(), default=0) > intake.MAX_ACCEPTED_PER_REPOSITORY:
        raise ValueError("frozen membership or repository cap mismatch")
    return manifest, pinned


def references(export):
    """Use the frozen baseline inventory, including its non-training families, with no incidental cache extras."""
    from sentinel.garden.v81 import forensics

    refs = [(r["family_id"], intake._code_shingles(r["language"], r["messages"][1]["content"].split("\nCode:\n", 1)[-1]))
            for rows in export["splits"].values() for r in rows if r["task"] == "detection"]
    inventory = membership.checked(common.DATA / "families.jsonl", membership.V8_ROWS)
    for line in inventory.splitlines():
        meta = json.loads(line)
        fid = meta["family_id"]
        full = json.loads((common.RUNS / "families" / f"{fid}.json").read_bytes())
        if (any(full.get(k) != meta[k] for k in ("family_id", "status", "repository_key", "fix_commits", "tier", "language"))
                or len(full.get("records", [])) != meta["records"]):
            raise ValueError(f"baseline family identity differs from frozen inventory: {fid}")
        refs.extend((fid, intake._code_shingles(full["language"], r["messages"][1]["content"].split("\nCode:\n", 1)[-1]))
                    for r in full["records"] if r["task"] == "detection")
    for loader in (forensics.v8_validation_cohort, forensics.ess_cohort):
        _, inputs = loader()  # missing evaluation references block replay, never silently omit leakage checks
        refs.extend(("evaluation", intake._code_shingles(v["language"].lower(), v["code"])) for v in inputs.values())
    return refs


def reconstruct(log=print):
    intake.RUNS.mkdir(parents=True, exist_ok=True)
    with (intake.RUNS / "frozen-replay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _reconstruct(log)


def _reconstruct(log=print):
    diagnostic = intake.RUNS / "replays" / secrets.token_hex(12)
    staged = diagnostic / "families"
    report = {"mode": "frozen_beta2_reconstruction", "status": "failed", "phase": "frozen_metadata", "families": []}
    try:
        frozen, pinned = frozen_inputs()
        # A missing baseline is an explicit blocker, before any source acquisition.
        report["phase"] = "verified_v8_baseline"
        export = garden_v8.load_export(common.RUNS / "export")
        if export["manifest_sha256"] != frozen["derived_from"]:
            raise ValueError("base export identity differs from frozen Beta-2")
        baseline_ids = {r["family_id"] for rows in export["splits"].values() for r in rows}
        for fid in sorted(baseline_ids):
            full = json.loads((common.RUNS / "families" / f"{fid}.json").read_bytes())
            if full.get("family_id") != fid or full.get("status") != "built":
                raise ValueError(f"missing or invalid baseline family {fid}")
        refs = references(export)
        from sentinel.ess.patcheval import SourceError
        try:
            names = factory._cwe_names()
        except SourceError:
            names = factory.mitre_cwe_names()
        reserved_repos, reserved_ids = cohorts_v2.reserved()
        ev = build.evaluation_identifiers()
        first = intake.approved_repositories(False)
        approved = intake.approved_repositories(True) - intake.owner_excluded_repositories(True)
        secondary = intake.v81_approvals()
        built, priority = [], {}
        report["phase"] = "pinned_families"
        for candidate, verdict in pinned:
            repo = candidate["repository_key"].lower()
            if (repo not in approved or repo in reserved_repos | ev["repositories"]
                    or reserved_ids.intersection([candidate["advisory"], *candidate["aliases"]])):
                raise ValueError(f"rights or evaluation reservation blocks {candidate['candidate_id']}")
            a = intake.acquire_candidate(candidate, cache_dir=intake.RUNS / "acquired")
            if a.get("status") != "localized" or a["family_id"] != verdict["family_id"]:
                report["acquisition_failure"] = {"candidate_id": candidate["candidate_id"],
                                                 "attempts": a.get("attempts", [])}
                raise ValueError(f"pinned acquisition failed for {candidate['candidate_id']}: {a.get('reason')}")
            spec = intake.spec_for(candidate, a)
            family = {**factory.build_one(spec, names), "candidate_id": candidate["candidate_id"]}
            family = intake.with_v81_rights(family, acquire.TREES / a["fix"] / "vulnerable", secondary)
            # Recheck both revisions against current recorded rights, without changing frozen record content.
            fixed_rights = {**family, "rights": factory.rights(repo, acquire.TREES / a["fix"] / "fixed")}
            fixed_rights = intake.with_v81_rights(fixed_rights, acquire.TREES / a["fix"] / "fixed", secondary)
            if (family.get("status") != "built" or family.get("tier") != verdict["tier"]
                    or family.get("rights", {}).get("pool") != "approved"
                    or fixed_rights.get("rights", {}).get("pool") != "approved"):
                raise ValueError(f"fresh qualification or license mismatch for {candidate['candidate_id']}")
            built.append(family)
            priority[family["family_id"]] = 0 if repo in first else 1
            intake._write(staged / f"{family['family_id']}.json", family)
            report["families"].append({"candidate_id": candidate["candidate_id"], "family_id": family["family_id"],
                                       "fix": a["fix"], "parent": a["parent"], "tier": family["tier"]})
            log(f"[v81-replay] reconstructed {len(built)}/{len(pinned)}")
        report["phase"] = "dedup_and_caps"
        verdicts = intake.qualify(built, refs, priority)
        if any(v["status"] != "accepted" for v in verdicts.values()):
            report["qualification"] = verdicts
            raise ValueError("a frozen family no longer passes qualification")
        report["phase"] = "exact_export_manifest"
        parts = build.beta_records(log, intake_families=staged)
        actual, _ = build.beta_manifest(parts)
        if difference := build.manifest_difference(frozen, actual):
            report["missing_records"] = sorted(set(frozen["records"]) - set(actual["records"]))
            report["unexpected_records"] = sorted(set(actual["records"]) - set(frozen["records"]))
            report["changed_records"] = sorted(k for k in frozen["records"].keys() & actual["records"].keys()
                                               if frozen["records"][k] != actual["records"][k])
            raise ValueError(difference)
        # Publish only after every record and file matches. A partial publication can be retried safely.
        report["phase"] = "publish_verified_family_cache"
        for family in built:
            path = intake.RUNS / "families" / f"{family['family_id']}.json"
            if path.exists():
                path.rename(diagnostic / (path.name + ".previous"))
            intake._write(path, family)
        report.update(status="verified", manifest_sha256=membership.BETA2, reconstructed=len(built),
                      accepted_by_tier=dict(Counter(f["tier"] for f in built)),
                      excluded_discovery_candidates="not requalified or added to Beta-2")
    except (Exception, SystemExit) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise SystemExit(f"frozen replay blocked: {report['error']}; diagnostics {diagnostic / 'report.json'}") from exc
    finally:
        intake._write(diagnostic / "report.json", report)
    return {k: v for k, v in report.items() if k != "families"} | {"diagnostics": str(diagnostic / "report.json")}
