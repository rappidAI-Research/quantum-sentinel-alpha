"""Sentinel Garden v8 factory: build families from every source, tier them and write per-family artifacts.

Stages (all resumable, content-addressed by fix commit or image digest):

    patcheval_source run   PatchEval-Verified PoCs (isolated)                      -> Tier A candidates
    regress run            upstream regression tests of approved fixes (isolated)  -> Tier A candidates
    acquire run            vulnerable/fixed source trees of approved fixes
    factory build          context, facts, variants, tiers, targets per family
    assemble build         dedup, leakage, splits, audits, export (sentinel.garden.v8.assemble)

Rights: families from owner-approved repositories whose approved license file is unchanged at the used
revision form the `approved` pool; everything else (PatchEval upstreams, changed licenses) is `rights_pending`
and is never mixed into the approved training export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from sentinel.ess import corpus, patcheval
from sentinel.garden.v8 import acquire, common, patcheval_source, regress, semantic

FAMILIES = common.RUNS / "families"
BUILDER_VERSION = "gv8-builder-7"  # part of every family cache key: a builder change rebuilds
APPROVALS = common.PROJECT_ROOT / "data" / "garden" / "approvals.yaml"


@lru_cache(maxsize=1)
def approvals() -> dict[str, dict[str, Any]]:
    doc = yaml.safe_load(APPROVALS.read_text())
    return {r["repository_key"].lower(): r for r in doc["repositories"] if r.get("decision") == "approved_for_training"}


def rights(repository_key: str, tree: Path) -> dict[str, Any]:
    entry = approvals().get(repository_key.lower())
    if entry is None:
        return {"pool": "rights_pending", "reason": "repository_not_owner_approved"}
    path = tree / entry["license_file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if digest != entry["license_file_sha256"]:
        return {"pool": "rights_pending", "reason": "approved_license_file_differs_at_used_revision",
                "license": entry["license_spdx"]}
    return {"pool": "approved", "license": entry["license_spdx"], "reviewer": entry["reviewer"],
            "reviewed_at": entry["reviewed_at"]}


@lru_cache(maxsize=1)
def _budget() -> corpus.Budget:
    import os
    return corpus.Budget(Path(os.environ["ESS_TOKENIZER_JSON"]))


def mitre_cwe_names() -> dict[str, str]:
    """The committed MITRE CWE names (identifiers and names only)."""
    return dict(json.loads((common.DATA / "cwe_names.json").read_text())["names"])


def _cwe_names() -> dict[str, str]:
    """CWE names for evidence sentences: PatchEval's own names, then the MITRE CWE list for every other CWE
    (data/garden/v8/cwe_names.json, identifiers and names only), so no sentence falls back to "the weakness"
    for a known CWE."""
    names = mitre_cwe_names()
    for row in patcheval.load():
        for cwe, info in row["cwe_info"].items():
            if info.get("name"):
                names[cwe] = info["name"]
    return names


# ---------------------------------------------------------------------------------------------
# Family specifications from each source
# ---------------------------------------------------------------------------------------------
def garden_specs() -> list[dict[str, Any]]:
    specs = []
    for f in regress.families(("Go", "npm", "PyPI")):
        if f["excluded"]:
            continue
        acquired = acquire.TREES / f["fixed_revision"] / "acquired.json"
        vul = [r for r in f["records"] if r["kind"] == "vulnerable"]
        cves = sorted(a for a in f["aliases"] if a.startswith("CVE-"))
        cwe = next((r["cwe"] for r in vul if r["cwe"]), None)
        alternates = sorted({c for r in vul for c in r["alternate_cwes"]} - {cwe})
        outcome_file = regress.outcome_path(f)
        specs.append({
            "family_id": f["family_id"], "source": f"garden-approved-{f['ecosystem'].lower()}",
            "repository_key": f["repository_key"], "language": f["language"], "split": f["split"],
            "advisories": f["advisories"], "cves": cves, "fix_commits": [f["fixed_revision"]],
            "fix_committed_at": f["fix_committed_at"], "primary_cwe": cwe, "cwes": ([cwe] if cwe else []) + alternates,
            "case_root": str(acquire.TREES / f["fixed_revision"]),
            "acquired": acquired.is_file() and json.loads(acquired.read_text()).get("status") == "acquired",
            "targets": [{"side": "vulnerable", "file_path": r["file_path"], "lines": r["lines"][0], "status": "exact",
                         "function": r["function"], "garden_record_id": r["record_id"],
                         "garden_content_sha256": r["content_sha256"]} for r in vul if r["lines"]],
            "verification_file": str(outcome_file) if outcome_file.is_file() else None,
            "verification_kind": "upstream_regression_test"})
    return specs


def patcheval_specs() -> list[dict[str, Any]]:
    specs = []
    for r in patcheval_source.candidates():
        if not r["status"].startswith("eligible:"):
            continue
        outcome = patcheval_source.outcome_path(r["cve"])
        public = json.loads(outcome.read_text()) if outcome.is_file() else None
        specs.append({
            "family_id": r["family_id"], "source": "patcheval-verified", "repository_key": r["repository_key"],
            "language": r["language"], "split": r["bucket"], "advisories": [r["cve"]], "cves": [r["cve"]],
            "fix_commits": r["fix_commits"], "fix_committed_at": None, "primary_cwe": r["primary_cwe"],
            "cwes": r["cwes"], "image": r["image"],
            "case_root": public.get("case_root") if public else None, "private_root": public.get("private_root") if public else None,
            "acquired": bool(public and public.get("case_root") and Path(public["case_root"], "vulnerable").is_dir()),
            "targets": r["targets"], "verification_file": str(outcome) if public else None,
            "verification_kind": "patcheval_poc"})
    return specs


# ---------------------------------------------------------------------------------------------
# Build one family
# ---------------------------------------------------------------------------------------------
# Label-blind context options of v8 (sentinel.garden.v8.context_audit measures them against ESS-1's): longer
# referenced module constants, and the import block dropped first when the prompt budget is tight.
V8_CONTEXT = {"constant_limit": 40, "drop_imports_first": True}


def outcome_for(spec: dict[str, Any]) -> dict[str, Any]:
    """The changed paths and target regions of one family (PatchEval: its verified outcome)."""
    if spec["source"] == "patcheval-verified":
        if spec.get("rebuild"):
            return spec["rebuild"]
        private = json.loads((Path(spec["private_root"]) / "outcome.json").read_text())
        return {"patch": {"paths": private["patch"]["paths"]}, "line_map": private["line_map"]}
    acquired = json.loads((Path(spec["case_root"]) / "acquired.json").read_text())
    paths = [p for _, p in acquired["changed_files"] if acquire.keep(p, spec["language"])
             and not acquire.verify.is_license_file(p)]
    return {"patch": {"paths": paths}, "line_map": {"targets": spec["targets"]}}


def candidate_for(spec: dict[str, Any]) -> dict[str, Any]:
    return {"cve": (spec["cves"] or spec["advisories"])[0], "family_id": spec["family_id"],
            "language": spec["language"], "primary_cwe": spec["primary_cwe"], "cwes": spec["cwes"],
            "image": spec.get("image")}


def build_one(spec: dict[str, Any], cwe_names: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {k: spec[k] for k in ("family_id", "source", "repository_key", "language", "split",
                                                  "advisories", "cves", "fix_commits", "primary_cwe", "cwes",
                                                  "verification_kind")}
    if not spec["acquired"]:
        return {**out, "status": "rejected", "reason": "not_acquired"}
    root = Path(spec["case_root"])
    verification = json.loads(Path(spec["verification_file"]).read_text()) if spec.get("verification_file") else None
    if spec.get("frozen_verification") is not None:  # rebuild elsewhere: recorded outcome, no re-execution
        verification = {"verification": spec["frozen_verification"]}
    executable = bool(verification and verification["verification"]["status"] == "verified_property_difference")
    out["verification"] = (verification or {}).get("verification") or {"status": "not_executed"}
    if spec["source"] == "patcheval-verified" and out["verification"]["status"] == "unsupported_or_disputed":
        # a PoC written for this vulnerability contradicts the label: never downgraded into B or C
        return {**out, "status": "rejected", "reason": "contradictory_executable_evidence"}
    outcome = outcome_for(spec)
    if spec["source"] == "patcheval-verified":
        out["rebuild"] = outcome
    if not spec["primary_cwe"]:
        return {**out, "status": "rejected", "reason": "no_cwe_label"}
    candidate = candidate_for(spec)
    try:
        built = corpus.build_family(candidate, outcome, root, _budget(), V8_CONTEXT)
    except Exception as exc:  # noqa: BLE001 - recorded, never promoted
        return {**out, "status": "rejected", "reason": f"build_error:{type(exc).__name__}"[:120]}
    record = built["record"]
    if record["status"] != "built":
        return {**out, "status": "rejected", "reason": record.get("reason")}
    mech = semantic.mechanism(built, spec["cwes"])
    tier = "A" if executable else "B" if mech["tier_b"] else "C"
    basis = {"A": spec["verification_kind"], "B": "deterministic_mechanism", "C": "advisory_localized_fix"}[tier]
    family = {**spec, "source": spec["source"]}
    recs = semantic.records(family, built, tier, basis, cwe_names.get(spec["primary_cwe"]))
    inferable = semantic.inferability(built)
    if not any(r["pair_id"] for r in recs):
        # the fix's decisive change is outside every condition's visible input: no supported vulnerable/corrected label
        return {**out, "status": "rejected", "reason": "decisive_change_outside_visible_input", "inferability": inferable}
    target = record["target"]
    match = None
    if spec["source"] != "patcheval-verified":
        t = next((t for t in spec["targets"] if t["file_path"] == target["file"]), None)
        if t is not None:
            p = root / "vulnerable" / t["file_path"]
            a, b = t["lines"]
            text = "\n".join(p.read_text(errors="replace").split("\n")[a - 1:b]) if p.is_file() else ""
            match = hashlib.sha256(text.encode()).hexdigest() == t["garden_content_sha256"]
    return {**out, "status": "built", "tier": tier, "basis": basis, "mechanism": mech,
            "rights": rights(spec["repository_key"], root / "vulnerable"),
            "variants": record["variants"], "issues": record["issues"], "redactions": record.get("redactions", 0),
            "target": {"file": target["file"], "vulnerable_unit": target["vulnerable_unit"],
                       "corrected_unit": target["corrected_unit"],
                       "changed_lines_in_target": target["changed_lines_in_target"],
                       "changed_lines_outside_target": target["changed_lines_outside_target"]},
            "garden_excerpt_match": match, "inferability": inferable, "records": recs}


def _job(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    import os
    names = _job.names  # type: ignore[attr-defined]
    path = FAMILIES / f"{spec['family_id']}.json"
    key = hashlib.sha256(json.dumps([BUILDER_VERSION, spec], sort_keys=True).encode()).hexdigest()
    if path.is_file():
        existing = json.loads(path.read_text())
        if existing.get("spec_sha256") == key:
            return spec["family_id"], existing
    started = time.monotonic()
    result = {**build_one(spec, names), "spec_sha256": key, "seconds": round(time.monotonic() - started, 1),
              "builder_pid": os.getpid()}
    common.write_json(path, result)
    return spec["family_id"], result


def _init(names: dict[str, str]) -> None:
    _job.names = names  # type: ignore[attr-defined]


def build(workers: int = 3, log=print) -> dict[str, Any]:
    specs = garden_specs() + patcheval_specs()
    names = _cwe_names()
    stats = Counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(names,)) as pool:
        for i, (fid, result) in enumerate(pool.map(_job, specs, chunksize=4)):
            stats[(result.get("status"), result.get("tier"))] += 1
            if (i + 1) % 100 == 0:
                log(f"[v8-build] {i + 1}/{len(specs)} {dict(stats)}")
    log(f"[v8-build] done {dict(stats)}")
    return {"specs": len(specs), "result": {f"{k[0]}:{k[1]}": v for k, v in sorted(stats.items(), key=str)}}


def frozen_specs() -> list[dict[str, Any]]:
    """Specs for a rebuild on another host: sources as here, verification outcomes from the committed families."""
    committed = {}
    path = common.DATA / "families.jsonl"
    for line in path.read_text().splitlines():
        f = json.loads(line)
        committed[f["family_id"]] = f
    specs = []
    for spec in garden_specs() + patcheval_specs():
        f = committed.get(spec["family_id"])
        if f is None:
            continue
        spec = {**spec, "frozen_verification": f.get("verification") or {"status": "not_executed"}}
        if spec["source"] == "patcheval-verified":
            root = patcheval_source.ROOT / "cases" / spec["cves"][0]
            spec.update(rebuild=f["rebuild"], case_root=str(root), acquired=(root / "vulnerable").is_dir(),
                        verification_file=None)
        specs.append(spec)
    return specs


def materialize(log=print) -> dict[str, Any]:
    """Another host: re-fetch every committed family by commit SHA or image digest (nothing is executed)."""
    import shutil
    from sentinel.ess import diffapply, verify
    committed = [json.loads(l) for l in (common.DATA / "families.jsonl").read_text().splitlines()]
    garden = {f["family_id"] for f in committed if f["source"] != "patcheval-verified"}
    for spec in garden_specs():
        if spec["family_id"] in garden:
            fam = next(f for f in regress.families(("Go", "npm", "PyPI")) if f["family_id"] == spec["family_id"])
            acquire.acquire_family(fam)
    runner = verify.Runner(log=log)
    for f in committed:
        if f["source"] != "patcheval-verified":
            continue
        cve = f["cves"][0]
        root = patcheval_source.ROOT / "cases" / cve
        private = patcheval_source.ROOT / "private" / cve
        if (root / "fixed").is_dir():
            continue
        image = next(s["image"] for s in patcheval_specs() if s["family_id"] == f["family_id"])
        if not runner.pull(image)["ok"]:
            raise SystemExit(f"cannot pull {image}")
        try:
            created = runner.cli("create", "--network", "none", "--entrypoint", "", image, "true")
            container = created.stdout.decode().strip()
            import subprocess
            export = subprocess.Popen([verify.RUNTIME, "export", container], stdout=subprocess.PIPE)
            staged = root.parent / f"_{cve}"
            verify.extract_tree(export.stdout, None, staged, private)
            export.wait(timeout=1800)
            runner.remove_container(container)
        finally:
            runner.remove_image(image)
        repo = verify.repository_directory((private / "vul-run.sh").read_text(errors="replace"))
        root.mkdir(parents=True, exist_ok=True)
        (staged / repo).rename(root / "vulnerable")
        shutil.rmtree(staged)
        shutil.copytree(root / "vulnerable", root / "fixed")
        diffapply.apply((private / "fix.patch").read_text(errors="surrogateescape"), root / "fixed",
                        include=verify.extractable)
        log(f"[v8-materialize] {cve}")
    return {"families": len(committed)}


def rebuild(workers: int = 3, log=print) -> dict[str, Any]:
    specs = frozen_specs()
    names = _cwe_names()
    stats = Counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(names,)) as pool:
        for _, result in pool.map(_job, specs, chunksize=4):
            stats[(result.get("status"), result.get("tier"))] += 1
    return {"specs": len(specs), "result": {f"{k[0]}:{k[1]}": v for k, v in sorted(stats.items(), key=str)}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v8.factory")
    parser.add_argument("command", choices=["build", "materialize", "rebuild"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(json.dumps(build(args.workers), indent=1))
    elif args.command == "materialize":
        print(json.dumps(materialize(), indent=1))
    else:
        print(json.dumps(rebuild(args.workers), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
