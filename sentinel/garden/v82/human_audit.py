"""Blind, stratified human audit of the Tier B training families (static mechanism evidence only).

`sample` draws, with a fixed seed, a stratified random sample from the training families of the detection + repair
candidate (curation r5) whose effective evidence is the static mechanism alone: Tier B families without any
execution verification, including those with `no_regression_test` and with unfinished runs. Strata are origin
(`v8_register`, `v81_intake`) x language (`go`, `python`, `javascript`, `typescript`); allocation is proportional with
at least one family per non-empty stratum. Validation, holdout and every other evaluation or cohort bucket are
excluded by construction (training rows only) and checked again against the master identity index
(sentinel.garden.v82.identity_index): any match fails closed.

Two files are written to a private directory (runs/, never committed: they hold code excerpts and the key):
- `audit_blind_packet.jsonl`: per item the advisory ids and CWEs, repository, fix commit URLs, target file and
  functions before and after the fix, the context and code before and after the fix (B_context) and the repair
  patch. Never the tier, the mechanism, the guards, the Garden decision, evidence sentence or any label.
- `audit_key_private.json`: item -> family, stratum, inclusion probability p_h = n_h / N_h, register tier, run
  status, detection rows in r5 and the Go vulndb evidence class (the seven `reviewed_symbols_name_other_functions`
  families are flagged).
The committed manifest (data/garden/v82/human_audit/sample_manifest.json) holds only counts and hashes.

`score` reads two independent reviewers' JSONL files (one reviewer id each, disjoint), an optional adjudication for
their disagreements, and the key. It reports raw agreement, Cohen's kappa, the final error categories and the
label correctness per stratum (Wilson and Clopper-Pearson 95 %) and weighted to the population (Horvitz-Thompson,
per family and per r5 detection row). It never changes any selection or export.

    python -m sentinel.garden.v82.human_audit sample [--n 120] [--seed S] [--verify]
    python -m sentinel.garden.v82.human_audit score --reviewer-a A.jsonl --reviewer-b B.jsonl \\
        [--adjudication ADJ.jsonl] --key runs/garden_v82/human_audit/audit_key_private.json --out SCORE.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

VERSION = "garden-v82-human-audit-1"
SEED = 20261218
N_DEFAULT, N_RANGE = 120, (100, 120)
OUT_DIR = "runs/garden_v82/human_audit"
KEY_FILE, PACKET_FILE, README_FILE = "audit_key_private.json", "audit_blind_packet.jsonl", "README_reviewers.md"
MANIFEST = "data/garden/v82/human_audit/sample_manifest.json"
SELECTION = "data/garden/v82/r5/selection.json"
EXPORT = "runs/garden_v82/export_dr"
VULNDB = "data/garden/x1/vulndb_evidence.json"
ORIGINS = ("v8_register", "v81_intake")
LANGUAGES = ("go", "python", "javascript", "typescript")
CATEGORIES = ("correct", "wrong_commit", "collateral_change", "wrong_target_function", "insufficient_context",
              "unsafe_negative_assumption", "partial_repair_patch")
# the detection label holds when the verdict is `correct` or only the repair patch is partial
LABEL_CORRECT = frozenset({"correct", "partial_repair_patch"})
FORBIDDEN_KEYS = frozenset({"tier", "static_mechanism", "mechanism", "new_guards", "new_safeguards", "decision",
                            "control_target", "evidence", "label", "variant", "selection", "status", "basis",
                            "family_id", "split", "source", "verification", "weight"})
Z95 = 1.959964


class AuditError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------
# Population and sample
# ------------------------------------------------------------------------------------------------


def static_only(evidence: dict[str, Any]) -> bool:
    """Effective evidence is the static mechanism alone (curation r5's `family_static_mechanism_only`)."""
    return (evidence.get("tier") == "B" and "property_review" not in evidence and "promotion" not in evidence
            and evidence.get("status") != "verified_property_difference" and "symbol_review" not in evidence)


def population(root: Path) -> list[dict[str, Any]]:
    """The audit population on the build host: r5 training families with static-only evidence, with their rows."""
    from sentinel.garden.v82 import identity_index
    from sentinel.garden.x1 import common

    evidence = json.loads((root / SELECTION).read_text(encoding="utf-8"))["family_evidence"]
    vulndb = json.loads((root / VULNDB).read_text(encoding="utf-8"))["families"]
    v8 = common.v8_families(root)
    rows = defaultdict(list)
    validation = set()
    for r in common.export_rows(root, EXPORT):
        if r["split"] == "train":
            rows[r["family_id"]].append(r)
        else:
            validation.add(r["family_id"])
    index = identity_index.build(root)
    out = []
    for fid in sorted(rows):
        if fid in validation or not static_only(evidence.get(fid) or {}):
            continue
        if not any(r["task"] == "detection" for r in rows[fid]):
            continue
        meta = common.family_meta(root, fid, v8)
        if meta is None:
            raise AuditError(f"{fid}: family metadata not found on this host")
        out.append(family_entry(fid, meta, rows[fid], evidence[fid], vulndb.get(fid), fid in v8, index))
    return out


def family_entry(fid: str, meta: dict[str, Any], rows: list[dict[str, Any]], evidence: dict[str, Any],
                 vulndb: dict[str, Any] | None, from_v8: bool, index: dict[str, Any]) -> dict[str, Any]:
    """One population member; fails closed if any identity reaches an evaluation or cohort bucket."""
    from sentinel.garden.v82 import identity_index

    if meta.get("split") not in (None, "train"):
        raise AuditError(f"{fid}: not a training family ({meta.get('split')})")
    advisories = sorted({*(meta.get("advisories") or []), *(meta.get("cves") or [])})
    hits = identity_index.hits(index, repository=meta.get("repository_key"), advisories=advisories,
                               commits=meta.get("fix_commits") or [], family=fid)
    if hits:
        raise AuditError(f"{fid}: matches evaluation or cohort buckets {sorted(hits)}")
    return {"family_id": fid, "origin": "v8_register" if from_v8 else "v81_intake",
            "language": meta.get("language"), "repository": meta.get("repository_key"), "advisories": advisories,
            "cwes": sorted({c for c in (meta.get("cwes") or [meta.get("primary_cwe")]) if c}),
            "fix_commits": list(meta.get("fix_commits") or []), "target": meta.get("target") or {},
            "register_tier": meta.get("tier"), "run_status": evidence.get("status"),
            "detection_rows": sum(r["task"] == "detection" for r in rows),
            "vulndb_class": (vulndb or {}).get("class"), "rows": rows}


def allocate(sizes: dict[tuple[str, str], int], n: int) -> dict[tuple[str, str], int]:
    """Proportional allocation with at least one family per non-empty stratum (largest remainder, capped)."""
    total = sum(sizes.values())
    if not 0 < n <= total:
        raise AuditError(f"cannot draw {n} families from a population of {total}")
    alloc = {h: min(sizes[h], max(1, math.floor(n * sizes[h] / total))) for h in sizes if sizes[h]}
    remainders = sorted(((n * sizes[h] / total) - math.floor(n * sizes[h] / total), h) for h in alloc)
    while sum(alloc.values()) < n:
        grown = False
        for _, h in sorted(remainders, reverse=True):
            if sum(alloc.values()) < n and alloc[h] < sizes[h]:
                alloc[h] += 1
                grown = True
        if not grown:
            break
    while sum(alloc.values()) > n:  # the minimum of one per stratum can overshoot
        h = max((h for h in alloc if alloc[h] > 1), key=lambda h: (alloc[h] - n * sizes[h] / total, h))
        alloc[h] -= 1
    return alloc


def draw(members: list[dict[str, Any]], n: int, seed: int = SEED) -> list[dict[str, Any]]:
    """The stratified sample: deterministic per stratum, then shuffled item ids (item-001 ...)."""
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for m in members:
        strata[(m["origin"], m["language"])].append(m)
    sizes = {h: len(v) for h, v in strata.items()}
    alloc = allocate(sizes, n)
    chosen = []
    for h in sorted(alloc):
        rng = random.Random(f"{seed}:{h[0]}:{h[1]}")
        for m in rng.sample(sorted(strata[h], key=lambda m: m["family_id"]), alloc[h]):
            chosen.append({**m, "stratum": f"{h[0]}/{h[1]}", "N_h": sizes[h], "n_h": alloc[h],
                           "inclusion_probability": round(alloc[h] / sizes[h], 6)})
    random.Random(f"{seed}:items").shuffle(chosen)
    for i, m in enumerate(chosen, 1):
        m["audit_item_id"] = f"item-{i:03d}"
    return sorted(chosen, key=lambda m: m["audit_item_id"])


def _record(rows: list[dict[str, Any]], fid: str, variant: str, task: str = "detection") -> dict[str, Any] | None:
    for condition in ("B_context", "A_isolated"):
        rid = f"{fid}:{variant}:{condition}" + (":patch" if task == "patch" else "")
        found = next((r for r in rows if r["record_id"] == rid), None)
        if found is not None:
            return found
    return None


def blind_item(member: dict[str, Any]) -> dict[str, Any]:
    """What a reviewer sees: identities, the fix, the code before and after it and the repair patch. No label."""
    from sentinel.garden.v82.detection_repair import split_prompt

    fid, rows = member["family_id"], member["rows"]
    before, after = _record(rows, fid, "vulnerable"), _record(rows, fid, "corrected")
    patch = _record(rows, fid, "vulnerable", task="patch")
    item: dict[str, Any] = {
        "audit_item_id": member["audit_item_id"], "repository": member["repository"],
        "advisories": member["advisories"], "advisory_cwes": member["cwes"],
        "fix_commits": [{"sha": c, "url": f"https://github.com/{member['repository']}/commit/{c}", "parent": f"{c}^1"}
                        for c in member["fix_commits"]],
        "target": {"file": member["target"].get("file"),
                   "function_before_fix": member["target"].get("vulnerable_unit"),
                   "function_after_fix": member["target"].get("corrected_unit")},
    }
    for name, record in (("before_fix", before), ("after_fix", after)):
        if record is None:
            item[name] = None
            continue
        language, file, context, code = split_prompt(record["messages"][1]["content"])
        item[name] = {"language": language, "file": file, "context": context, "code": code}
    item["repair_patch"] = None if patch is None else patch["messages"][-1]["content"]
    leaked = leaks(item)
    if leaked:
        raise AuditError(f"{member['audit_item_id']}: the blind item leaks {leaked}")
    return item


def leaks(value: Any, path: str = "") -> list[str]:
    """Keys that would reveal a Garden label or the evidence tier, anywhere in a blind item."""
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k in FORBIDDEN_KEYS:
                found.append(f"{path}{k}")
            found += leaks(v, f"{path}{k}.")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            found += leaks(v, f"{path}{i}.")
    elif isinstance(value, str) and value.lstrip().startswith('{"decision"'):
        found.append(f"{path}(a Garden reply)")
    return found


def key_entry(member: dict[str, Any]) -> dict[str, Any]:
    out = {k: member[k] for k in ("audit_item_id", "family_id", "origin", "language", "stratum", "N_h", "n_h",
                                  "inclusion_probability", "register_tier", "run_status", "detection_rows")}
    if member["language"] == "go":
        out["vulndb_class"] = member["vulndb_class"] or "not_in_vulndb_evidence"
        out["vulndb_reviewed_symbols_name_other_functions"] = member["vulndb_class"] == "reviewed_symbols_name_other_functions"
    return out


def dump(value: Any) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def render_sample(members: list[dict[str, Any]], n: int, seed: int, inputs: dict[str, str],
                  purity: dict[str, Any]) -> dict[str, bytes]:
    chosen = draw(members, n, seed)
    packet = "".join(json.dumps(blind_item(m), sort_keys=True, ensure_ascii=False) + "\n" for m in chosen).encode("utf-8")
    key = dump({"version": VERSION, "seed": seed, "n": n, "items": [key_entry(m) for m in chosen]})
    strata = defaultdict(lambda: {"N_h": 0, "n_h": 0})
    for m in members:
        strata[f"{m['origin']}/{m['language']}"]["N_h"] += 1
    for m in chosen:
        strata[m["stratum"]]["n_h"] += 1
    manifest = dump({
        "version": VERSION, "seed": seed, "n": n, "population_size": len(members),
        "population_rows": sum(m["detection_rows"] for m in members),
        "population_sha256": hashlib.sha256("\n".join(sorted(m["family_id"] for m in members)).encode()).hexdigest(),
        "strata": dict(sorted(strata.items())), "inputs_sha256": inputs, "purity": purity,
        "files_sha256": {PACKET_FILE: hashlib.sha256(packet).hexdigest(), KEY_FILE: hashlib.sha256(key).hexdigest()},
        "categories": list(CATEGORIES),
        "private_directory": OUT_DIR,
        "note": "the packet and key hold code and the de-blinding key: private, never committed",
    })
    return {PACKET_FILE: packet, KEY_FILE: key, "manifest": manifest}


README = """# Blind audit of training families: instructions for reviewers

Each line of `audit_blind_packet.jsonl` is one family: a vulnerability advisory, the commit that fixed it, the
target function before and after the fix (with its surrounding context) and a repair patch for that function.
Work alone; do not discuss items with the other reviewer. For every item write one JSON line:

    {"audit_item_id": "item-001", "reviewer_id": "<your id>", "verdict": "<category>", "notes": "<optional>"}

Categories (choose the first that applies):
- `wrong_commit`: the commit does not fix the advisory's vulnerability.
- `wrong_target_function`: the commit fixes it, but not in the target function shown.
- `collateral_change`: the change in the function mixes the fix with unrelated changes that change the meaning.
- `insufficient_context`: the code shown does not allow deciding that the function before the fix is vulnerable.
- `unsafe_negative_assumption`: the function after the fix is still vulnerable to the advisory's issue.
- `partial_repair_patch`: everything above holds, but the repair patch is only part of the fix.
- `correct`: the function before the fix is vulnerable as advised, the one after it is fixed, the patch is the fix.
"""


def sample(root: Path, n: int = N_DEFAULT, seed: int = SEED, verify: bool = False) -> dict[str, Any]:
    from sentinel.garden.v82 import identity_index

    if not N_RANGE[0] <= n <= N_RANGE[1]:
        raise AuditError(f"the audit draws {N_RANGE[0]}..{N_RANGE[1]} families, not {n}")
    members = population(root)
    inputs = {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
              for p in (SELECTION, VULNDB, "data/garden/v82/dr/export_manifest.json")}
    purity = {"identity_index": identity_index.VERSION, "matches": 0,
              "buckets": {k: v["available"] for k, v in identity_index.describe(identity_index.build(root)).items()}}
    blobs = render_sample(members, n, seed, inputs, purity)
    manifest_path, out = root / MANIFEST, root / OUT_DIR
    if verify:
        same = manifest_path.is_file() and manifest_path.read_bytes() == blobs["manifest"]
        for name in (PACKET_FILE, KEY_FILE):
            same = same and (out / name).is_file() and (out / name).read_bytes() == blobs[name]
        return {"reproduced": same}
    out.mkdir(parents=True, exist_ok=True)
    (out / README_FILE).write_text(README, encoding="utf-8")
    for name in (PACKET_FILE, KEY_FILE):
        (out / name).write_bytes(blobs[name])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(blobs["manifest"])
    return json.loads(blobs["manifest"])


# ------------------------------------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = Z95) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    """Two-sided exact interval: each bound solves a binomial tail equal to alpha / 2."""
    from sentinel.eval.q_diagnostics import clopper_pearson_upper

    if n == 0:
        return None
    upper = 1.0 if k == n else clopper_pearson_upper(k, n, alpha / 2)
    lower = 0.0 if k == 0 else 1 - clopper_pearson_upper(n - k, n, alpha / 2)
    return [round(lower, 4), round(upper, 4)]


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa of two raters over the same items (categories as given)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return None if expected == 1 else round((observed - expected) / (1 - expected), 4)


def _reviews(path: Path, items: set[str], role: str) -> tuple[str, dict[str, str]]:
    verdicts, reviewers = {}, set()
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row) - {"audit_item_id", "reviewer_id", "verdict", "notes"} or not {"audit_item_id", "reviewer_id",
                                                                                     "verdict"} <= set(row):
                raise AuditError(f"{path}:{number}: fields must be audit_item_id, reviewer_id, verdict[, notes]")
            if row["verdict"] not in CATEGORIES:
                raise AuditError(f"{path}:{number}: unknown verdict {row['verdict']!r}")
            if row["audit_item_id"] not in items:
                raise AuditError(f"{path}:{number}: unknown item {row['audit_item_id']!r}")
            if row["audit_item_id"] in verdicts:
                raise AuditError(f"{path}:{number}: item {row['audit_item_id']} reviewed twice")
            verdicts[row["audit_item_id"]] = row["verdict"]
            reviewers.add(row["reviewer_id"])
    if len(reviewers) != 1:
        raise AuditError(f"{role}: one reviewer id per file, found {sorted(reviewers)}")
    missing = items - set(verdicts)
    if missing:
        raise AuditError(f"{role}: {len(missing)} items not reviewed")
    return reviewers.pop(), verdicts


def _ht(entries: list[dict[str, Any]], correct: set[str], weight_rows: bool) -> float | None:
    """Horvitz-Thompson ratio estimate of the share correct (per family, or per r5 detection row)."""
    num = den = 0.0
    for e in entries:
        w = (e["detection_rows"] if weight_rows else 1) / e["inclusion_probability"]
        den += w
        num += w * (e["audit_item_id"] in correct)
    return round(num / den, 4) if den else None


def _stratified_ci(entries: list[dict[str, Any]], correct: set[str]) -> dict[str, Any]:
    """The stratified family-level estimate with its normal 95 % interval (finite population correction)."""
    strata = defaultdict(list)
    for e in entries:
        strata[e["stratum"]].append(e)
    total = sum(group[0]["N_h"] for group in strata.values())
    estimate = variance = 0.0
    for group in strata.values():
        big, small = group[0]["N_h"], len(group)
        p = sum(e["audit_item_id"] in correct for e in group) / small
        estimate += big / total * p
        if small > 1:
            variance += (big / total) ** 2 * (1 - small / big) * p * (1 - p) / (small - 1)
    half = Z95 * math.sqrt(variance)
    return {"estimate": round(estimate, 4), "ci95_normal": [round(max(0.0, estimate - half), 4),
                                                            round(min(1.0, estimate + half), 4)]}


def score(key: dict[str, Any], reviewer_a: Path, reviewer_b: Path, adjudication: Path | None = None) -> dict[str, Any]:
    entries = key["items"]
    items = {e["audit_item_id"] for e in entries}
    id_a, a = _reviews(reviewer_a, items, "reviewer A")
    id_b, b = _reviews(reviewer_b, items, "reviewer B")
    if id_a == id_b:
        raise AuditError("the two reviews must come from different reviewers")
    final = {i: a[i] for i in items if a[i] == b[i]}
    adjudicated = 0
    if adjudication is not None:
        with open(adjudication, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                item = row.get("audit_item_id")
                if item not in items or row.get("verdict") not in CATEGORIES:
                    raise AuditError(f"{adjudication}:{number}: unknown item or verdict")
                if row.get("adjudicator_id") in (id_a, id_b) or not row.get("adjudicator_id"):
                    raise AuditError(f"{adjudication}:{number}: the adjudicator must be a third person")
                if item in final:
                    raise AuditError(f"{adjudication}:{number}: {item} has no disagreement to adjudicate")
                final[item] = row["verdict"]
                adjudicated += 1
    order = sorted(items)
    resolved = [e for e in entries if e["audit_item_id"] in final]
    label_ok = {i for i, v in final.items() if v in LABEL_CORRECT}
    fully_ok = {i for i, v in final.items() if v == "correct"}
    by_stratum = {}
    for stratum in sorted({e["stratum"] for e in entries}):
        group = [e for e in resolved if e["stratum"] == stratum]
        k, n = sum(e["audit_item_id"] in label_ok for e in group), len(group)
        by_stratum[stratum] = {"N_h": next(e["N_h"] for e in entries if e["stratum"] == stratum), "resolved": n,
                               "label_correct": k, "rate": round(k / n, 4) if n else None,
                               "wilson95": wilson(k, n), "clopper_pearson95": clopper_pearson(k, n)}
    binary_a = [a[i] in LABEL_CORRECT for i in order]
    binary_b = [b[i] in LABEL_CORRECT for i in order]
    k_all = len(label_ok)
    return {
        "version": VERSION, "reviewers": 2, "items": len(items), "adjudicated": adjudicated,
        "unresolved": len(items) - len(final),
        "raw_agreement": round(sum(a[i] == b[i] for i in order) / len(order), 4),
        "cohen_kappa": {"categories": cohen_kappa([a[i] for i in order], [b[i] for i in order]),
                        "label_correct_binary": cohen_kappa([str(x) for x in binary_a], [str(x) for x in binary_b])},
        "final_categories": dict(sorted(Counter(final.values()).items())),
        "weighted_correctness": {
            "definition": "label correct = final verdict `correct` or `partial_repair_patch`; weights 1 / p_h "
                          "(Horvitz-Thompson); unresolved items are left out",
            "family_level": {**_stratified_ci(resolved, label_ok), "ht_ratio": _ht(resolved, label_ok, False)},
            "row_level_r5": _ht(resolved, label_ok, True),
            "fully_correct_family_level": _ht(resolved, fully_ok, False),
            "unweighted": {"label_correct": k_all, "resolved": len(resolved), "wilson95": wilson(k_all, len(resolved)),
                           "clopper_pearson95": clopper_pearson(k_all, len(resolved))},
        },
        "by_stratum": by_stratum,
        "note": "a measurement; it never changes data/garden/v82/r5/selection.json or any export",
    }


def main(argv: list[str] | None = None) -> int:
    from sentinel.train.config import PROJECT_ROOT

    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v82.human_audit")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=N_DEFAULT)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--verify", action="store_true")
    c = sub.add_parser("score")
    c.add_argument("--reviewer-a", type=Path, required=True)
    c.add_argument("--reviewer-b", type=Path, required=True)
    c.add_argument("--adjudication", type=Path)
    c.add_argument("--key", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "sample":
            result = sample(PROJECT_ROOT, args.n, args.seed, verify=args.verify)
            print(json.dumps(result, indent=1, sort_keys=True))
            return 0 if result.get("reproduced", True) else 1
        result = score(json.loads(args.key.read_text(encoding="utf-8")), args.reviewer_a, args.reviewer_b,
                       args.adjudication)
    except (AuditError, OSError, ValueError, KeyError) as exc:
        print(f"human audit refused: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(dump(result))
    print(json.dumps({k: result[k] for k in ("items", "raw_agreement", "cohen_kappa", "unresolved")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
