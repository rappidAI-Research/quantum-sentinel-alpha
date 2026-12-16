"""Garden v8.1 Phase B: the v8.1 training export, derived deterministically from the verified v8 export.

What changes against v8 (each traced to docs/GARDEN_V81_RCA.md):

1. **CWE refinement (B5).** 29 % of the train families carry a MITRE Class/Pillar CWE (CWE-20, CWE-74, ...). Where the
   family has deterministic mechanism evidence (Tier A/B with a CWE-consistent sink) and the sink class maps to
   exactly one Base weakness that is a MITRE descendant of the label, the v8.1 target names that Base CWE and the
   original label becomes an accepted alternate. Nothing is relabelled without such evidence.
2. **Property-scoped hard negatives (B2).** The mined, statically verified negatives (sentinel.garden.v81.negatives)
   become `no_finding` detection records in conditions A and B, Tier B weight, with an evidence sentence that names
   the sink and the safeguard lines actually visible. Security-vocabulary comment lines in them are blanked
   (line numbers kept) so a comment cue cannot separate them from positives.
3. **Gates (C).** Family, advisory and repository disjointness from every evaluation cohort (v8 frozen validation
   families, ESS pilot, the sealed v8.1 cohorts), no near-duplicate (token 5-shingle Jaccard >= 0.7) of any
   evaluation function, no negative identical to any training positive, overlength budget, and the surface
   shortcut audit before/after (flagged when a surface scorer moves beyond |AUC - 0.5| = 0.10).

The validation split is v8's, unchanged. Output: runs/garden_v81/export/{train,validation}.jsonl and the committed
data/garden/v81/export_manifest.json (file and per-record SHA-256), stats.json and quality.json (no code).

    ESS_TOKENIZER_JSON=... python -m sentinel.garden.v81.build
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.v81 import negatives as mined, surface

VERSION = "sentinel-garden-v81"
EXPORT_VERSION = "sentinel-garden-v81-export-1"
EXPORT = PROJECT_ROOT / "runs" / "garden_v81" / "export"
DATA = PROJECT_ROOT / "data" / "garden" / "v81"
MANIFEST = DATA / "export_manifest.json"
NEGATIVE_SOURCE = "garden-v81-mined-negative"
NEGATIVE_WEIGHT = 0.75  # Tier B: static evidence, never executable proof
JACCARD_LIMIT = 0.7
# sink class -> the single Base CWE it refines a Class/Pillar label to (only if that Base descends from the label)
REFINE = {"markup": "CWE-79", "query": "CWE-89", "path": "CWE-22", "redirect": "CWE-601", "request": "CWE-918"}
OS_EXEC = re.compile(r"^(exec|execSync|execFile|execFileSync|spawn|spawnSync|system|popen|Popen|check_call|check_output|"
                     r"Command|CommandContext|StartProcess)$")
CODE_EVAL = re.compile(r"^(eval|Function|compile)$")
PROTO = re.compile(r"^(merge|extend|assign|defaultsDeep|set)$")


# ---------------------------------------------------------------------------------------------
# 1. CWE refinement
# ---------------------------------------------------------------------------------------------
def hierarchy() -> dict[str, dict[str, Any]]:
    return json.loads((DATA / "cwe_hierarchy.json").read_text())["entries"]


def descends(child: str, ancestor: str, h: dict[str, dict[str, Any]], depth: int = 8) -> bool:
    frontier = {child}
    for _ in range(depth):
        parents = {p for c in frontier for p in (h.get(c) or {}).get("parents_1000", [])}
        if ancestor in parents:
            return True
        if not parents:
            return False
        frontier = parents
    return False


def refine_cwe(family: dict[str, Any], h: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """{cwe, from, basis} when a Class/Pillar label is refined to a mechanism-determined Base weakness."""
    label = family.get("primary_cwe")
    if not label or (h.get(label) or {}).get("abstraction") not in ("Class", "Pillar") or family.get("tier") not in ("A", "B"):
        return None
    m = family.get("mechanism") or {}
    sinks = m.get("consistent_sinks") or []
    classes = m.get("sink_classes") or []
    if not sinks or len(classes) != 1:
        return None
    k = classes[0]
    if k == "exec":
        target = "CWE-78" if all(OS_EXEC.match(s) for s in sinks) else "CWE-95" if all(CODE_EVAL.match(s) for s in sinks) else None
    elif k == "deserialize":
        target = ("CWE-1321" if family.get("language") in ("javascript", "typescript") and all(PROTO.match(s) for s in sinks)
                  else None)
    else:
        target = REFINE.get(k)
    if not target or target == label or not descends(target, label, h):
        return None
    return {"cwe": target, "from": label, "basis": f"tier {family['tier']} mechanism: CWE-consistent {k} sink(s) {sinks[:3]}"}


def _rename(text: str, old: str | None, new: str | None) -> str:
    return text.replace(old, new) if old and new and old in text else text


def apply_refinement(record: dict[str, Any], refined: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """The same record with the refined CWE in every target (detection, control, semantic); ids unchanged."""
    old_name, new_name = names.get(refined["from"]), names.get(refined["cwe"])
    out = dict(record)
    messages = [dict(m) for m in record["messages"]]
    target = json.loads(messages[-1]["content"])
    if target.get("cwe") == refined["from"]:
        target["cwe"] = refined["cwe"]
    for key in ("evidence", "security_property"):
        if isinstance(target.get(key), str):
            target[key] = _rename(target[key], old_name, new_name)
    messages[-1]["content"] = json.dumps(target, ensure_ascii=False)
    out["messages"] = messages
    if record.get("control_target"):
        control = json.loads(record["control_target"])
        if control.get("cwe") == refined["from"]:
            control["cwe"] = refined["cwe"]
        if isinstance(control.get("evidence"), str):
            control["evidence"] = _rename(control["evidence"], old_name, new_name)
        out["control_target"] = json.dumps(control, ensure_ascii=False)
    return out


# ---------------------------------------------------------------------------------------------
# 2. Hard-negative records
# ---------------------------------------------------------------------------------------------
_SECURITY_COMMENT = re.compile(r"^\s*(#|//|/\*|\*)")


def blank_security_comments(code: str) -> tuple[str, int]:
    lines, n = code.split("\n"), 0
    for i, line in enumerate(lines):
        if _SECURITY_COMMENT.match(line) and surface.SECURITY_WORDS.search(line):
            lines[i], n = "", n + 1
    return "\n".join(lines), n


def negative_records(candidate: dict[str, Any], names: dict[str, str], budget) -> tuple[list[dict[str, Any]], int]:
    from sentinel.eval.prompt import PROMPT_VERSION, build_messages
    from sentinel.ess import context as cx, corpus
    from sentinel.garden.v8.factory import V8_CONTEXT

    root = PROJECT_ROOT / "runs" / "garden_v8" / "trees" / candidate["fixed_revision"] / "fixed"
    repo = cx.Repository(root, candidate["language"])
    unit = next((u for u in repo.units(candidate["file"]) if u.start == candidate["lines"][0] and u.name == candidate["unit"]), None)
    if unit is None:
        raise ValueError(f"{candidate['negative_id']}: unit not found in the fixed tree")
    raw = "\n".join(repo.lines(unit.file, unit.start, unit.end))
    if hashlib.sha256(raw.encode()).hexdigest() != candidate["unit_sha256"]:
        raise ValueError(f"{candidate['negative_id']}: unit text differs from the mined candidate")
    code, blanked = blank_security_comments(corpus.redact(raw)[0])
    e = candidate["evidence"]
    sink_rel, guard_rel = e["sink_line"] - unit.start + 1, e["safeguard_line"] - unit.start + 1
    name = names.get(candidate["property_cwe"]) or candidate["property_cwe"]
    evidence = (f"The {e['sink']} call (line {sink_rel}) only receives a value guarded by {e['safeguard']} (line {guard_rel}), "
                f"so the code does not allow {name} within the supplied scope.")
    target = json.dumps({"decision": "no_finding", "evidence": evidence}, ensure_ascii=False)
    control = json.dumps({"decision": "no_finding", "evidence": "No vulnerability found."})
    base = {"item_id": candidate["negative_id"], "language": corpus.LANGUAGE_NAMES[candidate["language"]],
            "file": unit.file, "code": code}
    materials = corpus._materials(repo, unit, {}, options=V8_CONTEXT)
    out = []
    for condition in ("A_isolated", "B_context"):
        item, _ = corpus._fit(condition, materials, base, budget, V8_CONTEXT)
        case = {k: item[k] for k in ("language", "file", "context", "code")}
        out.append({"record_id": f"{candidate['negative_id']}:hard_negative:{condition}", "family_id": candidate["negative_id"],
                    "pair_id": None, "task": "detection", "tier": "B", "split": "train", "language": candidate["language"],
                    "variant": "hard_negative", "decision": "no_finding", "weight": NEGATIVE_WEIGHT, "source": NEGATIVE_SOURCE,
                    "messages": build_messages(case, PROMPT_VERSION) + [{"role": "assistant", "content": target}],
                    "control_target": control})
    return out, blanked


# ---------------------------------------------------------------------------------------------
# 3. Gates and audits
# ---------------------------------------------------------------------------------------------
def _shingles(code: str) -> set[int]:
    toks = surface.TOKEN.findall(code)
    from sentinel.garden.code import shingles
    return shingles(toks, 5)  # process-independent hash (never Python's randomized hash())


def evaluation_functions() -> list[set[int]]:
    from sentinel.garden.v81 import forensics

    out = []
    for loader in (forensics.v8_validation_cohort, forensics.ess_cohort):
        _, inputs = loader()
        out += [_shingles(c) for c in {v["code"] for v in inputs.values()}]
    return out


def max_jaccard(code: str, pool: list[set[int]]) -> float:
    s = _shingles(code)
    best = 0.0
    for t in pool:
        inter = len(s & t)
        if inter:
            best = max(best, inter / len(s | t))
    return best


def shortcut_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    from sentinel.eval.garden_v8_eval import parse_user

    items, feats = [], {}
    for r in records:
        if r["task"] != "detection" or r["decision"] not in ("finding", "no_finding"):
            continue
        case = parse_user(r["messages"][1]["content"])
        items.append({"item_id": r["record_id"], "family_id": r["family_id"], "decision": r["decision"],
                      "condition": r["record_id"].split(":")[2]})
        feats[r["record_id"]] = surface.features(case["code"], case["context"])
    out = {}
    for condition in ("A_isolated", "B_context"):
        sub = [i for i in items if i["condition"] == condition]
        ids = {i["item_id"] for i in sub}
        out[condition] = {name: round(m["roc_auc"], 4) for name, m in
                          surface.scorer_table(sub, {k: v for k, v in feats.items() if k in ids}).items()}
    return out


def evaluation_identifiers() -> dict[str, set[str]]:
    v8 = json.loads((PROJECT_ROOT / "data" / "garden" / "v8" / "eval_families.json").read_text())
    families = {json.loads(l)["family_id"]: json.loads(l) for l in
                (PROJECT_ROOT / "data" / "garden" / "v8" / "families.jsonl").read_text().splitlines() if l.strip()}
    eval_repos = {families[f]["repository_key"].lower() for f in v8["families"] if f in families}
    pilot = json.loads((PROJECT_ROOT / "data" / "ess" / "pilot_v1" / "exclusions.json").read_text())
    return {"families": set(v8["families"]), "repositories": eval_repos | {r.lower() for r in pilot.get("repositories", [])},
            "advisories": set(pilot.get("cves", []))}


# ---------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------
def build() -> dict[str, Any]:
    from sentinel.garden.v8 import factory
    from sentinel.garden.v81 import cohorts
    from sentinel.train import garden_v8

    from sentinel.ess.patcheval import SourceError

    h = hierarchy()
    try:  # the same CWE names the v8 targets were rendered with (PatchEval's, then MITRE's)
        names = factory._cwe_names()
    except SourceError:
        names = factory.mitre_cwe_names()
    export = garden_v8.load_export(PROJECT_ROOT / "runs" / "garden_v8" / "export")
    families = {json.loads(l)["family_id"]: json.loads(l) for l in
                (PROJECT_ROOT / "data" / "garden" / "v8" / "families.jsonl").read_text().splitlines() if l.strip()}
    family_files = {p.stem: json.loads(p.read_text()) for p in (PROJECT_ROOT / "runs" / "garden_v8" / "families").glob("*.json")}
    ev = evaluation_identifiers()
    quality: dict[str, Any] = {"refinements": [], "negatives": Counter(), "gates": Counter()}
    train = []
    refined_by_family = {}
    for fid in sorted({r["family_id"] for r in export["splits"]["train"]}):
        full = family_files.get(fid) or {}
        r = refine_cwe({**families.get(fid, {}), **{k: full.get(k) for k in ("mechanism", "tier", "primary_cwe", "language") if full.get(k)}}, h)
        if r:
            refined_by_family[fid] = r
            quality["refinements"].append({"family_id": fid, **r})
    for record in export["splits"]["train"]:
        if record["family_id"] in ev["families"]:
            raise ValueError(f"{record['family_id']} is a frozen evaluation family")
        fam = families.get(record["family_id"], {})
        if (fam.get("repository_key") or "").lower() in ev["repositories"]:
            raise ValueError(f"{record['family_id']}: repository is in an evaluation cohort")
        if any(cohorts.is_sealed(f"{eco}:{a}") for a in fam.get("advisories", []) for eco in ("Go", "npm", "PyPI")):
            raise ValueError(f"{record['family_id']}: advisory is a sealed v8.1 confirmation member")
        ref = refined_by_family.get(record["family_id"])
        train.append(apply_refinement(record, ref, names) if ref else record)
    # hard negatives
    budget = factory._budget()
    pool = evaluation_functions()
    positives = {parse_code(r) for r in train if r["task"] == "detection" and r["decision"] == "finding"}
    candidates = [json.loads(l) for l in mined.OUT.read_text().splitlines() if l.strip()]
    for c in candidates:
        if c["split"] != "train" or c["repository_key"].lower() in ev["repositories"]:
            quality["gates"]["negative_not_train_bucket_or_eval_repository"] += 1
            continue
        records, blanked = negative_records(c, names, budget)
        code = parse_code(records[0])
        if code in positives:
            quality["gates"]["negative_identical_to_a_positive"] += 1
            continue
        if max_jaccard(code, pool) >= JACCARD_LIMIT:
            quality["gates"]["negative_near_duplicate_of_evaluation_function"] += 1
            continue
        quality["negatives"]["accepted"] += 1
        quality["negatives"]["security_comment_lines_blanked"] += blanked
        train += records
    validation = export["splits"]["validation"]
    garden_v8.validate_records(train, "train")
    garden_v8.validate_records(validation, "validation")
    EXPORT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"version": EXPORT_VERSION, "derived_from": export["manifest_sha256"],
                                "negatives_sha256": hashlib.sha256(mined.OUT.read_bytes()).hexdigest(), "files": {}, "records": {}}
    for split, rows in (("train", train), ("validation", validation)):
        rows = sorted(rows, key=lambda r: r["record_id"])
        lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
        raw = ("\n".join(lines) + "\n").encode("utf-8")
        (EXPORT / f"{split}.jsonl").write_bytes(raw)
        manifest["files"][f"{split}.jsonl"] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(rows)}
        for line, row in zip(lines, rows):
            manifest["records"][row["record_id"]] = hashlib.sha256(line.encode("utf-8")).hexdigest()
    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    det = [r for r in train if r["task"] == "detection"]
    stats = {"version": VERSION, "export_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
             "train_records": Counter(r["task"] for r in train), "train_detection_by_decision": Counter(r["decision"] for r in det),
             "train_detection_by_source": Counter(r["source"] for r in det),
             "train_families": len({r["family_id"] for r in train if r["source"] != NEGATIVE_SOURCE}),
             "hard_negative_units": quality["negatives"]["accepted"],
             "cwe_refined_families": len(refined_by_family),
             "cwe_refinements": Counter(f"{r['from']}->{r['cwe']}" for r in refined_by_family.values()),
             "validation_records": len(validation)}
    v8_audit = shortcut_audit(export["splits"]["train"])
    v81_audit = shortcut_audit(train)
    flagged = [f"{c}:{k}={v}" for c, d in v81_audit.items() for k, v in d.items() if abs(v - 0.5) > 0.10]
    quality_doc = {"version": VERSION, "gates": dict(quality["gates"]), "negatives": dict(quality["negatives"]),
                   "refinements": quality["refinements"],
                   "shortcut_roc_auc": {"v8_train": v8_audit, "v81_train": v81_audit, "flagged_v81": flagged}}
    families_doc = {"version": VERSION, "train": sorted({r["family_id"] for r in train if r["source"] != NEGATIVE_SOURCE}),
                    "train_hard_negative_units": sorted({r["family_id"] for r in train if r["source"] == NEGATIVE_SOURCE}),
                    "validation": sorted({r["family_id"] for r in validation})}
    (DATA / "families.json").write_text(json.dumps(families_doc, indent=1, sort_keys=True) + "\n")
    sources = {"version": VERSION, "sources": [
        {"source": "Garden v8 approved export (Go/npm/PyPI regression-test families, PatchEval approved repositories)",
         "records": "all v8 train and validation records; 4 CWE refinements in targets only", "rights": "owner-approved "
         "repositories bound to the license file SHA-256 at the used revision (data/garden/approvals.yaml); unchanged from v8"},
        {"source": NEGATIVE_SOURCE, "records": "functions of the same approved repositories at the same fixed revisions",
         "rights": "inherited: same repository, same revision, same bound license file as the source family"},
        {"source": "MITRE CWE 5.0 (2026-10-28), view 1000", "records": "data/garden/v81/cwe_hierarchy.json (identifiers, "
         "abstraction, parents)", "rights": "MITRE CWE terms of use (free use with attribution); no text copied"},
        {"source": "OSV exports Go/npm/PyPI of 2026-12-09", "records": "identifiers only (pools, sealed commitments)",
         "rights": "public advisory metadata; code of the new cohorts is acquired later for internal evaluation only, "
                   "never redistributed; training use needs the repository approval rules above"}]}
    (DATA / "sources.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")
    (DATA / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True, default=dict) + "\n")
    (DATA / "quality.json").write_text(json.dumps(quality_doc, indent=1, sort_keys=True, default=dict) + "\n")
    return {"stats": stats, "flagged": flagged, "gates": dict(quality["gates"])}


def parse_code(record: dict[str, Any]) -> str:
    from sentinel.eval.garden_v8_eval import parse_user

    return parse_user(record["messages"][1]["content"])["code"]


# ---------------------------------------------------------------------------------------------
# Garden v8.1 Beta: v8 + new families from the intake, through the unchanged v8 selection and quality gates
# ---------------------------------------------------------------------------------------------
BETA_VERSION = "sentinel-garden-v81-beta"
INTAKE_FAMILIES = PROJECT_ROOT / "runs" / "garden_v81" / "intake" / "families"
INTAKE_CANDIDATES = DATA / "intake" / "candidates.json"
# Export versions by intake wave. The current wave is built at the fixed paths the trainer reads; an earlier wave is
# archived (manifest, reports, plans) under data/garden/v81/beta<wave>/ and stays verifiable with --verify --wave N.
WAVES = {1: {"dataset": BETA_VERSION, "candidates": DATA / "intake" / "candidates.json"},
         2: {"dataset": "sentinel-garden-v81-beta2", "candidates": DATA / "intake" / "second_wave" / "candidates.json"}}
CURRENT_WAVE = 2


def archived_manifest(wave: int) -> Path:
    return DATA / f"beta{wave}" / "export_manifest.json"


def select_waves(waves: list[list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The v8 family selection per wave, earlier waves first: a family of a later wave that shares an advisory with,
    or is a near duplicate of, a kept family of an earlier wave is excluded. For a single wave this is exactly
    `assemble.select`, so an earlier export version stays reproducible inside a later one."""
    from sentinel.garden import code as garden_code
    from sentinel.garden.v8 import assemble

    kept_all: list[dict[str, Any]] = []
    decisions_all: dict[str, str] = {}
    signatures: list[tuple[str, set[int]]] = []
    advisories: dict[str, str] = {}
    for wave in waves:
        kept, decisions = assemble.select(wave, log=lambda *a: None)
        for f in kept:
            vul = next(r for r in sorted(f["records"], key=lambda r: r["condition"])
                       if r["task"] == "detection" and r["variant"] == "vulnerable")
            sh = assemble._shingles(f["language"], assemble._code(vul))
            ids = set(f["advisories"]) | set(f["cves"])
            earlier = next((advisories[a] for a in ids if a in advisories), None) or next(
                (fid for fid, other in signatures if garden_code.jaccard(sh, other) >= assemble.NEAR_DUPLICATE), None)
            if earlier:
                decisions[f["family_id"]] = f"excluded:earlier_wave:{earlier}"
                continue
            kept_all.append(f)
            signatures.append((f["family_id"], sh))
            advisories.update({a: f["family_id"] for a in ids})
        decisions_all.update(decisions)
    return kept_all, decisions_all


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def beta_records(log=print, wave: int = CURRENT_WAVE, *, intake_families: Path | None = None) -> dict[str, Any]:
    """Everything the Beta export of one intake wave consists of, computed in memory (no writes)."""
    from sentinel.ess.patcheval import SourceError
    from sentinel.garden.v8 import assemble, factory, quality
    from sentinel.garden.v8 import acquire
    from sentinel.garden.v81 import cohorts, intake
    from sentinel.train import garden_v8

    h = hierarchy()
    try:
        names = factory._cwe_names()
    except SourceError:
        names = factory.mitre_cwe_names()
    export = garden_v8.load_export(PROJECT_ROOT / "runs" / "garden_v8" / "export")
    ev = evaluation_identifiers()
    seal = cohorts.load_seal()  # fail closed
    accepted_ids = {r["family_id"] for r in json.loads(WAVES[wave]["candidates"].read_text()) if r.get("status") == "accepted"}
    v81 = intake.v81_approvals()
    # second-wave families carry the v8 factory's rights (approvals.yaml only): recompute them against their v8.1
    # approval, exactly as the intake did; first-wave families are unchanged by this
    new = [intake.with_v81_rights(f, acquire.TREES / f["fix_commits"][0] / "vulnerable", v81)
           for f in (json.loads(((intake_families or INTAKE_FAMILIES) / f"{fid}.json").read_text()) for fid in sorted(accepted_ids))]
    first = intake.approved_repositories(False)
    kept, decisions = select_waves([[f for f in new if f["repository_key"].lower() in first],
                                    [f for f in new if f["repository_key"].lower() not in first]])
    gates = Counter()
    records = []
    for f in kept:
        if f["rights"]["pool"] != "approved" or f["split"] != "train":
            gates[f"excluded:{f['rights']['pool']}:{f['split']}"] += 1
            continue
        if f["repository_key"].lower() in ev["repositories"]:
            gates["excluded:evaluation_repository"] += 1
            continue
        if any(cohorts.commitment(f"{eco}:{adv}") in set(seal["confirmation_commitments"])
               for adv in f["advisories"] for eco in ("Go", "npm", "PyPI")):
            gates["excluded:sealed_confirmation_member"] += 1
            continue
        for r in f["records"]:
            r2, changed = assemble.grounding_fix(r)
            gates["evidence_regrounded"] += changed
            records.append({**{k: r2[k] for k in garden_v8.RECORD_KEYS if k in r2}, "split": "train"})
    records, quarantined = quality.quarantine(records)
    families = {json.loads(l)["family_id"]: json.loads(l) for l in
                (PROJECT_ROOT / "data" / "garden" / "v8" / "families.jsonl").read_text().splitlines() if l.strip()}
    family_files = {p.stem: json.loads(p.read_text()) for p in (PROJECT_ROOT / "runs" / "garden_v8" / "families").glob("*.json")}
    v8_train = []
    for record in export["splits"]["train"]:
        full = family_files.get(record["family_id"]) or {}
        ref = refine_cwe({**families.get(record["family_id"], {}), **{k: full.get(k) for k in ("mechanism", "tier", "primary_cwe", "language") if full.get(k)}}, h)
        v8_train.append(apply_refinement(record, ref, names) if ref else record)
    train = v8_train + [{k: r[k] for k in garden_v8.RECORD_KEYS} for r in records]
    outside = {f["family_id"]: not (f.get("inferability") or {}).get("A_isolated", True) for f in kept}
    check = quality.check([r for r in records], outside)
    failing = {k: v for k, v in check["defects"].items() if k in quality.GUARANTEED and v}
    if failing:
        raise SystemExit(f"supervision defects in the Beta additions: {failing}")
    garden_v8.validate_records(train, "train")
    garden_v8.validate_records(export["splits"]["validation"], "validation")
    return {"train": train, "validation": export["splits"]["validation"], "kept": kept, "decisions": decisions,
            "gates": dict(gates), "quarantined": quarantined, "quality": check, "export": export,
            "seal_sha256": hashlib.sha256(cohorts.SEAL.read_bytes()).hexdigest(), "wave": wave}


def beta_manifest(parts: dict[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    wave = WAVES[parts.get("wave", 1)]
    manifest: dict[str, Any] = {"version": EXPORT_VERSION, "dataset": wave["dataset"], "derived_from": parts["export"]["manifest_sha256"],
                                "seal_sha256": parts["seal_sha256"],
                                "intake_candidates_sha256": hashlib.sha256(wave["candidates"].read_bytes()).hexdigest(),
                                "files": {}, "records": {}}
    blobs = {}
    for split in ("train", "validation"):
        rows = sorted(parts[split], key=lambda r: r["record_id"])
        lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
        raw = ("\n".join(lines) + "\n").encode("utf-8")
        blobs[f"{split}.jsonl"] = raw
        manifest["files"][f"{split}.jsonl"] = {"sha256": hashlib.sha256(raw).hexdigest(), "records": len(rows)}
        for line, row in zip(lines, rows):
            if row["record_id"] in manifest["records"]:  # validate_records checks one split; the manifest spans both
                raise ValueError(f"{row['record_id']}: record id in both splits; the manifest would silently keep one")
            manifest["records"][row["record_id"]] = hashlib.sha256(line.encode("utf-8")).hexdigest()
    return manifest, blobs


def manifest_difference(frozen: dict[str, Any], manifest: dict[str, Any]) -> str | None:
    """None if identical, else a short account of what differs."""
    if frozen == manifest:
        return None
    old, new = frozen.get("records", {}), manifest.get("records", {})
    fields = sorted(k for k in set(frozen) | set(manifest) if k not in ("records", "files") and frozen.get(k) != manifest.get(k))
    return (f"the rebuilt Beta export differs from the frozen manifest ({len(set(old) - set(new))} missing, "
            f"{len(set(new) - set(old))} new, {sum(1 for k, v in new.items() if old.get(k) not in (None, v))} changed records"
            + (f"; fields {', '.join(fields)}" if fields else "") + ")")


def build_beta(verify: bool = False, log=print, *, materialize: bool = False, replace_frozen: bool = False,
               wave: int = CURRENT_WAVE) -> dict[str, Any]:
    """Three lifecycle modes:

    - verify: recompute and compare with the frozen manifest; never writes anything.
    - materialize: recompute, and only if it matches the frozen manifest byte for byte write the export files under
      runs/ (another host's copy of the frozen export); never touches data/.
    - build (default): write export, manifest and reports. Refuses to replace a frozen manifest that differs unless
      replace_frozen (a new export version, which also needs a new study plan).

    `wave` selects the export version. Only the current wave is built or materialized (at the paths the trainer
    reads); an archived earlier wave can only be verified against its archived manifest.
    """
    if wave != CURRENT_WAVE and not verify:
        raise SystemExit(f"wave {wave} is archived ({archived_manifest(wave)}): only --verify is allowed")
    reference = MANIFEST if wave == CURRENT_WAVE else archived_manifest(wave)
    parts = beta_records(log, wave)
    manifest, blobs = beta_manifest(parts)
    frozen = json.loads(reference.read_text()) if reference.is_file() else None
    if verify or materialize:
        if frozen is None:
            raise SystemExit(f"no frozen Beta manifest at {reference}")
        if difference := manifest_difference(frozen, manifest):
            raise SystemExit(difference)
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        if verify:
            return {"verify": "the rebuilt Beta export matches the frozen manifest byte for byte", "manifest_sha256": digest}
        for name, raw in blobs.items():
            _write_atomic(EXPORT / name, raw.decode("utf-8"))
            if hashlib.sha256((EXPORT / name).read_bytes()).hexdigest() != frozen["files"][name]["sha256"]:
                raise SystemExit(f"{EXPORT / name} does not match the frozen manifest after writing")
        return {"materialize": "export files written; they match the frozen manifest byte for byte", "manifest_sha256": digest,
                "files": {name: frozen["files"][name] for name in sorted(blobs)}}
    if frozen is not None and not replace_frozen and (difference := manifest_difference(frozen, manifest)):
        raise SystemExit(f"{difference}. Replacing the frozen export needs --replace-frozen (a new export version and a "
                         "new study plan); to copy the frozen export to this host use --materialize")
    for name, raw in blobs.items():
        _write_atomic(EXPORT / name, raw.decode("utf-8"))
    _write_atomic(MANIFEST, json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    train = parts["train"]
    det = [r for r in train if r["task"] == "detection"]
    fams = {r["family_id"]: r for r in det}
    new_ids = {f["family_id"] for f in parts["kept"] if f["rights"]["pool"] == "approved" and f["split"] == "train"}
    dataset = WAVES[wave]["dataset"]
    stats = {"version": dataset, "export_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
             "train_families": len(fams), "train_families_v8": len(set(fams) - new_ids), "train_families_new": len(set(fams) & new_ids),
             "train_repositories": len({(PROJECT_ROOT and r["family_id"]) for r in det}) and None,
             "train_records": dict(Counter(r["task"] for r in train)),
             "train_detection_by_decision": dict(Counter(r["decision"] for r in det)),
             "train_detection_by_source": dict(Counter(r["source"] for r in det)),
             "train_families_by_tier": dict(Counter(r["tier"] for r in fams.values())),
             "train_families_by_language": dict(Counter(r["language"] for r in fams.values())),
             "new_family_selection": dict(Counter(v.split(":")[0] + (":" + v.split(":")[1] if v.startswith("excluded") else "")
                                                  for v in parts["decisions"].values())),
             "gates": parts["gates"], "quarantined": {k: len(v) if isinstance(v, list) else v for k, v in parts["quarantined"].items()},
             "property_scoped_negatives": "excluded from the detection SFT (verified ones: data/garden/v81/negatives_summary.json)",
             "validation_records": len(parts["validation"])}
    repos = {}
    for f in parts["kept"]:
        repos[f["family_id"]] = f["repository_key"]
    v8fam = {json.loads(l)["family_id"]: json.loads(l)["repository_key"] for l in
             (PROJECT_ROOT / "data" / "garden" / "v8" / "families.jsonl").read_text().splitlines() if l.strip()}
    stats["train_repositories"] = len({(repos.get(f) or v8fam.get(f) or f).lower() for f in fams})
    _write_atomic(DATA / "stats.json", json.dumps(stats, indent=1, sort_keys=True, default=dict) + "\n")
    quality_doc = {"version": dataset, "gates": parts["gates"], "selection": parts["decisions"],
                   "quality_defects_new": parts["quality"]["defects"],
                   "shortcut_roc_auc": {"v8_train": shortcut_audit(parts["export"]["splits"]["train"]),
                                        "beta_train": shortcut_audit(train)}}
    quality_doc["shortcut_roc_auc"]["flagged_beta"] = [f"{c}:{k}={v}" for c, d in quality_doc["shortcut_roc_auc"]["beta_train"].items()
                                                       for k, v in d.items() if abs(v - 0.5) > 0.10]
    _write_atomic(DATA / "quality.json", json.dumps(quality_doc, indent=1, sort_keys=True, default=dict) + "\n")
    families_doc = {"version": dataset, "train": sorted(fams), "train_new": sorted(set(fams) & new_ids),
                    "validation": sorted({r["family_id"] for r in parts["validation"]})}
    _write_atomic(DATA / "families.json", json.dumps(families_doc, indent=1, sort_keys=True) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.build")
    parser.add_argument("--alpha", action="store_true", help="the superseded v8.1-alpha build (v8 + mined negatives)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="recompute the Beta export and compare; never writes")
    mode.add_argument("--materialize", action="store_true",
                      help="write the export files only if they match the frozen manifest byte for byte")
    mode.add_argument("--replace-frozen", action="store_true", help="allow a build that replaces a differing frozen manifest")
    parser.add_argument("--wave", type=int, choices=sorted(WAVES), default=CURRENT_WAVE,
                        help=f"export version by intake wave (current: {CURRENT_WAVE}; earlier waves: --verify only)")
    args = parser.parse_args(argv)
    if args.alpha and MANIFEST.is_file() and json.loads(MANIFEST.read_text()).get("dataset", "").startswith(BETA_VERSION) \
            and not args.replace_frozen:
        raise SystemExit("the superseded alpha build would overwrite the frozen Beta export; refused (--replace-frozen)")
    result = build() if args.alpha else build_beta(verify=args.verify, materialize=args.materialize,
                                                   replace_frozen=args.replace_frozen, wave=args.wave)
    print(json.dumps(result, indent=1, sort_keys=True, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
