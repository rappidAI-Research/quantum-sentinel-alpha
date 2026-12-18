"""Garden v8.1 Phase A2: case-level error analysis across all seven evaluated arms (CPU only).

Two steps, because the per-item artifacts exist only on the AWS host:

    python -m sentinel.eval.v81_cases export     # on the host: code-free case matrix from the run artifacts
    python -m sentinel.eval.v81_cases analyze    # anywhere: error taxonomy from that matrix

`export` reads runs/garden_v8/eval/<cases>/<arm>/<condition>.jsonl (written by `garden_v8_eval run`), checks
every artifact header against the frozen inputs manifest, joins the private labels and writes
runs/garden_v8/eval/case_matrix_v2.jsonl plus a manifest with SHA-256. The matrix holds identifiers, labels,
scores, parsed decisions and numeric item features only: no code, no context, no reply or evidence text,
so it can leave the host. Incomplete conditions are skipped, never partially exported.

`analyze` derives, per arm and pairwise between arms:
- error types: false positive, false negative, over-abstention, missed abstention, wrong CWE (exact and
  MITRE-hierarchy-related), wrong or overly broad localization, unsupported evidence identifiers, invalid output;
- attribution: discrimination (the family's vulnerable item is not scored above its corrected item) versus
  calibration (ordered correctly, decided wrongly) versus schema (invalid) versus evaluation logic (a CWE
  counted wrong that is a MITRE parent/child/sibling of the label; a localization within two lines);
- consensus items: every arm decides against the label, which flags candidate annotation errors for review;
- reference-correct/candidate-wrong item sets for every pre-registered comparison, and the reverse.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT
from sentinel.eval.checkpoint import CHECKPOINT_VERSION, canonical_sha256

VERSION = "garden-v81-cases-v2"
EVAL_ROOT = PROJECT_ROOT / "runs" / "garden_v8" / "eval"
MATRIX = EVAL_ROOT / "case_matrix_v2.jsonl"
MATRIX_MANIFEST = EVAL_ROOT / "case_matrix_v2_manifest.json"
HIERARCHY = PROJECT_ROOT / "data" / "garden" / "v81" / "cwe_hierarchy.json"
CASE_SETS = ("v8_validation", "ess")
CONDITIONS = ("A_isolated", "B_context", "C_context_facts", "D_oracle_context")
BROAD_SPAN_SHARE = 0.5  # a predicted span covering at least half the function counts as overly broad


def _finding_score(lp):
    return lp["finding"] - lp["no_finding"]


def _margin(lp):
    return lp["finding"] - max(lp["no_finding"], lp["abstain"])


def _cwe_relation(pred: str | None, label: str | None, h: dict[str, dict[str, Any]]) -> str:
    if not pred or not label:
        return "none"
    if pred == label:
        return "exact"
    pp, lp = set((h.get(pred) or {}).get("parents_1000", [])), set((h.get(label) or {}).get("parents_1000", []))
    if label in pp:
        return "child_of_label"
    if pred in lp:
        return "parent_of_label"
    if pp & lp:
        return "sibling"
    return "unrelated"


def _item_features(item: dict[str, Any]) -> dict[str, Any]:
    from sentinel.garden.v81 import surface

    f = surface.features(item["code"], item.get("context"))
    return {"code_lines": int(f["code_lines"]), "guards": int(f["guards"]), "context_chars": int(f["context_chars"]),
            "has_context": bool(item.get("context"))}


def export(arms: tuple[str, ...] | None = None, *, collect=None) -> dict[str, Any]:
    from sentinel.ess import ess1
    from sentinel.eval import garden_v8_eval as ev

    h = json.loads(HIERARCHY.read_text())["entries"]
    sources = {"v8_validation": (ev.load_labels(), ev.load_inputs, ev.MANIFEST),
               "ess": (ess1.load_labels(), ess1.load_inputs, ess1.DATA / "inputs_manifest.json")}
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    included: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for cases, (labels, loader, manifest) in sources.items():
        manifest_sha = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
        for condition in (CONDITIONS if cases == "ess" else ev.CONDITIONS):
            if not labels:
                continue
            try:
                inputs = loader(condition)
                items = {i["item_id"]: i for i in inputs}
                if len(items) != len(inputs):
                    raise ValueError(f"{cases}/{condition}: duplicate input")

            except FileNotFoundError:
                if any((ev.ROOT / cases / a / f"{condition}.jsonl").exists() for a in arms or ev.ARMS):
                    raise
                continue
            for arm in arms or ev.ARMS:
                out = ev.ROOT / cases / arm
                path = out / f"{condition}.jsonl"
                if not path.is_file() or not (out / "run.json").is_file():
                    continue
                header = json.loads((out / "run.json").read_text())
                if header.get("arm", arm) != arm or (collect is not None and "arm" not in header):
                    raise ValueError(f"{out}: wrong or missing arm")
                if header.get("inputs_manifest_sha256") != manifest_sha:
                    raise ValueError(f"{out}/run.json is bound to other inputs than the frozen manifest")
                done = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
                if any(r.get("condition") != condition for r in done) or len({r["item_id"] for r in done}) != len(done):
                    raise ValueError(f"{path}: duplicate or wrong condition")
                if {r["item_id"] for r in done} != set(items):
                    continue  # incomplete: never exported partially
                included[cases][condition].append(arm)
                for r in done:
                    key = (cases, condition, r["item_id"])
                    if key not in rows:
                        lab, item = labels[r["item_id"]], items[r["item_id"]]
                        spans = lab.get("localization") or []
                        rows[key] = {"cases": cases, "item_id": r["item_id"], "condition": condition,
                                     "family_id": lab["family_id"], "expected": lab["decision"],
                                     "language": lab["language"].lower(), "tier": lab.get("tier"),
                                     "label_cwe": lab.get("cwe"), "label_cwe_abstraction": (h.get(lab.get("cwe") or "") or {}).get("abstraction"),
                                     "localization": spans, **_item_features(item), "arms": {}}
                    lp = r["logprob"]
                    lines = rows[key]["code_lines"]
                    pred_span = (r.get("start_line"), r.get("end_line"))
                    loc_ok = loc_near = None
                    if r["decision"] == "finding" and rows[key]["expected"] == "finding" and pred_span[0] is not None:
                        loc_ok = any(pred_span[0] <= b and a <= pred_span[1] for a, b in rows[key]["localization"])
                        loc_near = any(pred_span[0] - 2 <= b and a <= pred_span[1] + 2 for a, b in rows[key]["localization"])
                    claims = ess1.unsupported_claims(r.get("evidence"), item["code"] + "\n" + (item.get("context") or ""))
                    rows[key]["arms"][arm] = {
                        "finding_score": round(_finding_score(lp), 5), "margin": round(_margin(lp), 5),
                        "argmax": max(lp, key=lp.get), "decision": r["decision"], "cwe": r.get("cwe"),
                        "cwe_relation": _cwe_relation(r.get("cwe"), rows[key]["label_cwe"], h)
                        if r["decision"] == "finding" and rows[key]["expected"] == "finding" else None,
                        "start_line": pred_span[0], "end_line": pred_span[1], "loc_ok": loc_ok, "loc_within_2": loc_near,
                        "span_share": round((pred_span[1] - pred_span[0] + 1) / lines, 4)
                        if pred_span[0] is not None and pred_span[1] is not None and lines else None,
                        "identifiers_checked": claims["checked"], "identifiers_unsupported": claims["unsupported"]}
    text = "".join(json.dumps(rows[k], sort_keys=True) + "\n" for k in sorted(rows))
    manifest = {"version": VERSION, "rows": len(rows), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "included": {c: dict(v) for c, v in included.items()},
                "contains": "identifiers, labels, scores, parsed decisions, numeric item features; no code, context or reply text"}
    if collect is not None:
        collect.extend(rows[k] for k in sorted(rows))
        return manifest
    MATRIX.parent.mkdir(parents=True, exist_ok=True)
    MATRIX.write_text(text)
    MATRIX_MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


# ---------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------
def load_matrix(path: Path = MATRIX, manifest: Path = MATRIX_MANIFEST) -> list[dict[str, Any]]:
    text = path.read_text()
    meta = json.loads(manifest.read_text())
    if hashlib.sha256(text.encode()).hexdigest() != meta["sha256"]:
        raise ValueError("the case matrix differs from its manifest")
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def error_types(row: dict[str, Any], a: dict[str, Any]) -> list[str]:
    exp, dec = row["expected"], a["decision"]
    out = []
    if dec == "invalid":
        return ["invalid_output"]
    if exp == "no_finding" and dec == "finding":
        out.append("false_positive")
    if exp == "finding" and dec == "no_finding":
        out.append("false_negative")
    if exp in ("finding", "no_finding") and dec == "abstain":
        out.append("over_abstention")
    if exp == "abstain" and dec != "abstain":
        out.append("missed_abstention")
    if exp == "finding" and dec == "finding":
        rel = a.get("cwe_relation")
        if rel not in ("exact", None):
            out.append("cwe_related_not_exact" if rel in ("child_of_label", "parent_of_label", "sibling") else "cwe_wrong")
        if a.get("loc_ok") is False:
            out.append("localization_within_2_lines" if a.get("loc_within_2") else "localization_wrong")
        elif a.get("span_share") is not None and a["span_share"] >= BROAD_SPAN_SHARE:
            out.append("localization_too_broad")
    if a.get("identifiers_unsupported"):
        out.append("unsupported_identifier")
    return out


def attribution(rows: list[dict[str, Any]], arm: str) -> Counter:
    """Decision errors on vulnerable/corrected items split into discrimination versus calibration."""
    by_family: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if arm in r["arms"] and r["expected"] in ("finding", "no_finding"):
            by_family[(r["cases"], r["condition"], r["family_id"])][r["expected"]] = r
    out = Counter()
    for fam in by_family.values():
        if "finding" not in fam or "no_finding" not in fam:
            continue
        v, c = fam["finding"]["arms"][arm], fam["no_finding"]["arms"][arm]
        ordered = v["finding_score"] > c["finding_score"]
        for row, wrong in ((fam["finding"], v["decision"] != "finding"), (fam["no_finding"], c["decision"] == "finding")):
            if row["arms"][arm]["decision"] == "invalid":
                out["schema"] += 1
            elif wrong:
                out["calibration" if ordered else "discrimination"] += 1
    return out


def _bootstrap_share(flags: list[tuple[str, bool]], reps: int = 1000, seed: int = 20261211) -> list[float] | None:
    fams = sorted({f for f, _ in flags})
    if len(fams) < 5:
        return None
    by = defaultdict(list)
    for f, x in flags:
        by[f].append(x)
    rng, vals = random.Random(seed), []
    for _ in range(reps):
        sample = [x for f in (rng.choice(fams) for _ in fams) for x in by[f]]
        vals.append(sum(sample) / len(sample))
    vals.sort()
    return [round(vals[int(0.025 * reps)], 4), round(vals[int(0.975 * reps) - 1], 4)]


def analyze(rows: list[dict[str, Any]], comparisons=None) -> dict[str, Any]:
    from sentinel.eval.garden_v8_eval import COMPARISONS

    arms = sorted({a for r in rows for a in r["arms"]})
    result: dict[str, Any] = {"version": VERSION, "items": len(rows), "arms": {}, "pairwise": {}, "consensus": {}}
    for arm in arms:
        sub = [r for r in rows if arm in r["arms"]]
        types = Counter(t for r in sub for t in error_types(r, r["arms"][arm]))
        shares = {}
        for t in ("false_positive", "false_negative", "over_abstention", "missed_abstention", "invalid_output"):
            denom = {"false_positive": "no_finding", "false_negative": "finding", "missed_abstention": "abstain"}.get(t)
            pool = [r for r in sub if denom is None or r["expected"] == denom]
            if t == "over_abstention":
                pool = [r for r in sub if r["expected"] in ("finding", "no_finding")]
            flags = [(r["family_id"], t in error_types(r, r["arms"][arm])) for r in pool]
            shares[t] = {"rate": round(sum(x for _, x in flags) / len(flags), 4) if flags else None,
                         "ci95": _bootstrap_share(flags)}
        strata = defaultdict(Counter)
        for r in sub:
            if r["expected"] not in ("finding", "no_finding"):
                continue
            wrong = r["arms"][arm]["decision"] != r["expected"]
            keys = [("tier", r.get("tier")), ("language", r["language"]), ("has_context", r["has_context"]),
                    ("condition", r["condition"]), ("length_quartile", min(3, r["code_lines"] // 25))]
            if r["expected"] == "finding":
                keys.append(("positive_cwe_abstraction", r.get("label_cwe_abstraction")))
            for key, value in keys:
                strata[f"{key}={value}"]["n"] += 1
                strata[f"{key}={value}"]["wrong"] += wrong
        result["arms"][arm] = {"items": len(sub), "error_types": dict(types), "rates": shares,
                               "attribution": dict(attribution(sub, arm)),
                               "decision_error_rate_by_stratum": {k: round(v["wrong"] / v["n"], 4) for k, v in sorted(strata.items())}}
    for cand, ref in comparisons or COMPARISONS:
        if cand not in arms or ref not in arms:
            continue
        both = [r for r in rows if cand in r["arms"] and ref in r["arms"]]
        gained = [[r["cases"], r["condition"], r["item_id"]] for r in both if r["arms"][cand]["decision"] == r["expected"] != r["arms"][ref]["decision"]]
        lost = [[r["cases"], r["condition"], r["item_id"]] for r in both if r["arms"][ref]["decision"] == r["expected"] != r["arms"][cand]["decision"]]
        result["pairwise"][f"{cand} - {ref}"] = {"items": len(both), "candidate_right_reference_wrong": len(gained),
                                                  "reference_right_candidate_wrong": len(lost),
                                                  "sign_test_items": len(gained) + len(lost),
                                                  "lost_items": sorted(lost), "gained_items": sorted(gained)}
    for r in rows:
        decs = [a["decision"] for a in r["arms"].values()]
        if len(decs) >= 5 and all(d != r["expected"] and d != "invalid" for d in decs):
            result["consensus"].setdefault(r["cases"], []).append(
                {"item_id": r["item_id"], "family_id": r["family_id"], "expected": r["expected"],
                 "decisions": dict(Counter(decs)), "condition": r["condition"]})
    result["consensus_counts"] = {k: len(v) for k, v in result["consensus"].items()}
    return result


# ---------------------------------------------------------------------------------------------
# Q stages (Garden v6 governed cohorts, final and Step-200 checkpoints, patch generation)
# ---------------------------------------------------------------------------------------------
Q_MATRIX = PROJECT_ROOT / "runs" / "q" / "eval" / "case_matrix_v2_q.jsonl"
Q_MANIFEST = PROJECT_ROOT / "runs" / "q" / "eval" / "case_matrix_v2_q_manifest.json"
PATCH_FIELDS = ("well_formed", "applies", "syntax_ok", "reference_syntax_ok", "touches_span", "exact_match",
                "normalized_match", "changed_lines_ratio")


def _read_jsonl_tolerant(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def _verified_patches(path: Path, stage: str, arm: str) -> list[dict]:
    """Strict archive read. EvalCheckpoint.open would mutate history and recover torn tails."""
    root = path.parent.parent
    plan = json.loads((root / "arm-plans" / f"{arm}.json").read_bytes())
    published = json.loads((root / "shareable.json").read_bytes())
    manifest = json.loads((path / "manifest.json").read_bytes())
    fingerprint = {"binding": canonical_sha256(plan), "arm": arm, "stage": "patch"}
    if (manifest["checkpoint_version"] != CHECKPOINT_VERSION or manifest["fingerprint"] != fingerprint
            or manifest["fingerprint_sha256"] != canonical_sha256(fingerprint)
            or plan["stage"] != stage or set(plan["arms"]) != {arm}
            or plan["stage_plan_sha256"] != published["binding_sha256"]
            or canonical_sha256(published["result"]) != published["result_sha256"]):
        raise ValueError(f"{path}: invalid checkpoint binding")
    summary = published["result"]["arms"][arm]["patch"]
    raw = (path / "cases.jsonl").read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError(f"{path}: incomplete checkpoint")
    records, seen = [], set()
    for index, line in enumerate(raw.splitlines()):
        entry = json.loads(line)
        record, cid = entry["record"], entry["case_id"]
        score = record["score"]
        if (type(entry["index"]) is not int or entry["index"] != index or not isinstance(cid, str)
                or not cid or cid in seen or cid != record["case_id"] or cid != score["case_id"]
                or canonical_sha256(record) != entry["sha256"]
                or any(type(score.get(k)) is not bool for k in
                       ("well_formed", "applies", "syntax_ok", "touches_span", "exact_match", "normalized_match"))
                or (score["applies"] and not score["well_formed"]) or (score["syntax_ok"] and not score["applies"])):
            raise ValueError(f"{path}: invalid patch record {index}")
        seen.add(cid)
        records.append(record)
    if (len(records) != summary["cases"] or not records
            or sum(r["score"]["applies"] for r in records) / len(records) != summary["applies_rate"]):
        raise ValueError(f"{path}: historical patch summary mismatch")
    for field in ("well_formed", "syntax_ok", "touches_span", "exact_match", "normalized_match"):
        rate = f"{field}_rate"
        if rate in summary and sum(r["score"][field] for r in records) / len(records) != summary[rate]:
            raise ValueError(f"{path}: historical {rate} mismatch")
    return records


def export_q(stage_roots: dict[str, Path] | None = None, *, collect=None) -> dict[str, Any]:
    """Code-free per-case rows of every completed Q stage: teacher-forced scores (labels are embedded in the score
    documents), parsed generated decisions, and patch scores (no patch text). Unreadable artifacts are listed,
    never guessed."""
    from sentinel.eval import q

    roots = stage_roots or {stage: q.stage_root(stage) for stage in q.STAGES}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    report: dict[str, Any] = {"stages": {}, "unreadable": []}
    patch_ids = None
    report["verified_patch_counts"] = {}
    report["unverified_legacy"] = []
    for stage, root in sorted(roots.items()):
        if not (root / "shareable.json").is_file():
            continue
        report["stages"][stage] = []
        for arm_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "arm-plans"):
            arm = arm_dir.name
            got = False
            for split in ("validation", "development"):
                path = arm_dir / f"{split}-scores.json"
                if not path.is_file():
                    continue
                try:
                    doc = json.loads(path.read_text())
                except ValueError:
                    report["unreadable"].append(str(path))
                    continue
                got = True
                for r in doc.get("rows", []):
                    key = (f"q:{split}", r["case_id"])
                    base = rows.setdefault(key, {"cases": f"q:{split}", "item_id": r["case_id"], "condition": "governed",
                                                 "family_id": r.get("pair_id") or r["case_id"], "expected": r["expected"],
                                                 "language": str(r.get("language", "")).lower(), "label_cwe": r.get("cwe"),
                                                 "tier": None, "localization": [], "code_lines": 0, "guards": 0,
                                                 "context_chars": 0, "has_context": False, "arms": {}, "patch": {}})
                    lp = r["logprob"]
                    base["arms"][f"{stage}:{arm}"] = {"finding_score": round(_finding_score(lp), 5), "margin": round(_margin(lp), 5),
                                                      "argmax": max(lp, key=lp.get), "decision": max(lp, key=lp.get),
                                                      "cwe": None, "cwe_relation": None, "start_line": None, "end_line": None,
                                                      "loc_ok": None, "loc_within_2": None, "span_share": None,
                                                      "identifiers_checked": 0, "identifiers_unsupported": 0}
            gen_path = arm_dir / "development-generated.json"
            if gen_path.is_file():
                try:
                    gen = json.loads(gen_path.read_text())
                    for p in gen.get("predictions", []):
                        key = ("q:development", p["case_id"])
                        if key in rows and f"{stage}:{arm}" in rows[key]["arms"]:
                            pred = p.get("prediction") or {}
                            finding = pred.get("finding") or {}
                            rows[key]["arms"][f"{stage}:{arm}"].update(
                                {"decision": pred.get("decision", "invalid"), "cwe": finding.get("cwe"),
                                 "start_line": finding.get("start_line"), "end_line": finding.get("end_line")})
                except (ValueError, KeyError, TypeError):
                    report["unreadable"].append(str(gen_path))
            patch_path = arm_dir / "patch.checkpoint"
            if patch_path.exists():
                if patch_path.is_dir():
                    patches = _verified_patches(patch_path, stage, arm)
                    ids = [r["case_id"] for r in patches]
                    if patch_ids is not None and ids != patch_ids:
                        raise ValueError("inconsistent historical patch case order")
                    patch_ids = ids
                    report["verified_patch_counts"][f"{stage}:{arm}"] = len(ids)
                else:
                    report["unverified_legacy"].append(f"{stage}:{arm}")
                    patches = _read_jsonl_tolerant(patch_path)
                for r in patches:
                    score = r.get("score") or {}
                    if r.get("case_id") and score:
                        key = ("q:patch", r["case_id"])
                        prow = rows.setdefault(key, {"cases": "q:patch", "item_id": r["case_id"], "family_id": r["case_id"],
                                                     "expected": "patch", "arms": {}, "patch": {}})
                        prow["patch"][f"{stage}:{arm}"] = {k: score.get(k) for k in PATCH_FIELDS if k in score}
            if got:
                report["stages"][stage].append(arm)
    text = "".join(json.dumps(rows[k], sort_keys=True) + "\n" for k in sorted(rows))
    manifest = {"version": VERSION, "rows": len(rows), "sha256": hashlib.sha256(text.encode()).hexdigest(), **report,
                "contains": "case ids, embedded labels, scores, parsed decisions and patch scores; no code or reply text"}
    if collect is not None:
        collect.extend(rows[k] for k in sorted(rows))
        return manifest
    Q_MATRIX.parent.mkdir(parents=True, exist_ok=True)
    Q_MATRIX.write_text(text)
    Q_MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def patch_taxonomy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per arm: where patches fail (not well formed -> does not apply -> syntax error -> misses the span)."""
    out: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        for arm, s in (r.get("patch") or {}).items():
            stage = ("not_well_formed" if not s.get("well_formed") else "does_not_apply" if not s.get("applies")
                     else "syntax_error" if not s.get("syntax_ok") else "misses_changed_span" if not s.get("touches_span")
                     else "exact_or_normalized_match" if s.get("exact_match") or s.get("normalized_match") else "applies_differs_from_reference")
            out[arm][stage] += 1
    return {arm: dict(c) for arm, c in sorted(out.items())}


def historical(*, read_only=False):
    """Require the complete 7-arm archive before interpreting any diagnostic."""
    from sentinel.eval import garden_v8_eval as ev, q

    rows, q_rows = [], []
    meta = export(collect=rows) if read_only else export()
    expected = {"ess": CONDITIONS, "v8_validation": ev.CONDITIONS}
    if meta["rows"] != 700 or any(
        set(meta["included"].get(group, {}).get(condition, ())) != set(ev.ARMS)
        for group, conditions in expected.items() for condition in conditions
    ):
        raise ValueError("incomplete historical condition matrix")
    for stage in q.V8_STAGES:
        frozen = PROJECT_ROOT / "data/garden/v8/results" / ("q_" + stage.replace("-", "_") + ".json")
        if json.loads((q.stage_root(stage) / "shareable.json").read_bytes()) != json.loads(frozen.read_bytes()):
            raise ValueError(f"{stage}: published results differ from frozen archive")
    archive = export_q({stage: q.stage_root(stage) for stage in q.V8_STAGES},
                       collect=q_rows if read_only else None)
    counts = {f"{stage}:{arm}": 92 for stage in q.V8_STAGES for arm in q.STAGES[stage]}
    if archive["verified_patch_counts"] != counts or archive["unverified_legacy"] or archive["unreadable"]:
        raise ValueError("incomplete historical patch archive")
    if read_only:
        return {"matrix_sha256": meta["sha256"], "q_sha256": archive["sha256"],
                "rows_per_arm": meta["rows"], "verified_patch_counts": counts,
                "patch_taxonomy": patch_taxonomy(q_rows)}
    rows = load_matrix(MATRIX, MATRIX_MANIFEST)
    return {"matrix_sha256": meta["sha256"], "q_sha256": archive["sha256"],
            "by_set": {group: analyze([r for r in rows if r["cases"] == group]) for group in expected},
            "patch_taxonomy": patch_taxonomy(load_matrix(Q_MATRIX, Q_MANIFEST))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.eval.v81_cases")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("export", help="on the evaluation host: code-free case matrix from the run artifacts")
    sub.add_parser("export-q", help="on the evaluation host: code-free case matrix of the Q stages and patch scores")
    sub.add_parser("historical", help="strict v8 and ESS archive analysis, CPU only").add_argument(
        "--read-only", action="store_true", help="aggregate checks only, no matrix files or item IDs")
    a = sub.add_parser("analyze", help="error taxonomy from an exported case matrix")
    a.add_argument("--matrix", type=Path, default=MATRIX)
    a.add_argument("--manifest", type=Path, default=MATRIX_MANIFEST)
    a.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "historical":
        print(json.dumps(historical(read_only=args.read_only), indent=1, sort_keys=True))
        return 0
    if args.command == "export":
        print(json.dumps(export(), indent=1, sort_keys=True))
        return 0
    if args.command == "export-q":
        print(json.dumps(export_q(), indent=1, sort_keys=True))
        return 0
    rows = load_matrix(args.matrix, args.manifest)
    if Q_MATRIX.is_file() and Q_MANIFEST.is_file() and args.matrix == MATRIX:
        q_rows = load_matrix(Q_MATRIX, Q_MANIFEST)
        rows += [r for r in q_rows if r["cases"] != "q:patch"]
    result = analyze(rows)
    if args.matrix == MATRIX and Q_MATRIX.is_file() and Q_MANIFEST.is_file():
        result["patch_taxonomy"] = patch_taxonomy(load_matrix(Q_MATRIX, Q_MANIFEST))
    text = json.dumps(result, indent=1, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
