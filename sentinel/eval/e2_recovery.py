"""Read-only E2 / TO1 audit. No inference, artifact creation, network or tensor deserialization."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sentinel import strict_json
from sentinel.eval import dso2_archive as archive
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.garden.g1_regions import BASE_DATA_SHA256, BASE_MANIFEST_SHA256
from sentinel.train.config import E2_CONFIG, PROJECT_ROOT, load_train_config

STAGE = "sft-ornith-v82-detection-repair-vs-e2"
PLAN = "54ee29fab702960c0762199046ef91e78fb27f8e810aa083aba1d7f22700bb6a"
RESULT = "5eef93c4dcb818f42b8c8228a6d89d0e0c1653afc0867207864542e7eae870e9"
TO1 = {
    "configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml":
        "6949e470d5abc251b0153ab292119a19f5bbcb6b6092e5b8020394a85b140608",
    "configs/model/foundation.yaml": "be05b412926f11c81447e4196da1bb5e883d1719b9c1079809c5a1f3bf7e341d",
    "configs/garden/seed_v6.yaml": "fd7ff32235d87a91fc0d50c19241d4df80aa18a1bf1395846d1e01c372e5928f",
    "data/garden/seed_v6/manifest.jsonl": BASE_MANIFEST_SHA256,
    "data/garden/seed_v6/cohort/approval_scenarios.json":
        "b43686dd8eed093bae1136c63fdd387061fc29cc9e8841c2f61326559fb85675",
    "data/garden/seed_v6/analysis/sentinel-garden-v6.json":
        "28082a25e445cf23ad6cf70d48fbc1c6201d563172a5b4b6b34394235f2211d9",
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def cohort_summary(rows):
    """Audit the original split membership from metadata, without opening protected cases."""
    groups = {"train": [], "validation": [], "development": []}
    for row in rows:
        split = row["split"]
        if split in ("train", "validation") and row["governance"]["approval_status"] == "training_approved":
            groups[split].append(row)
        elif row["evaluation_role"] == "development" and row["quality"]["status"] == "accepted":
            groups["development"].append(row)

    summary, previous = {}, defaultdict(set)
    for split, records in groups.items():
        keys, pairs, labels = defaultdict(set), defaultdict(list), defaultdict(set)
        eligible = []
        for row in records:
            p, binding = row["provenance"], row["supervision"]
            keys["repository"].add(p["repository_key"].lower())
            keys["record"].add(row["record_id"])
            keys["code"].add(p["content_sha256"])
            keys["normalized"].add(p["normalized_sha256"])
            keys["advisory"].update([p["advisory_id"], *p["aliases"]])
            if p.get("fixed_revision"):
                keys["fix"].add(p["fixed_revision"])
            labels[p["content_sha256"]].add(row["label"]["decision"])
            if row["pair_id"]:
                keys["pair"].add(row["pair_id"])
                pairs[row["pair_id"]].append(row)
            expected = binding["patch_eligibility"] == "eligible"
            require(expected == bool(binding["patch_example_sha256"]), "patch binding")
            if expected:
                eligible.append(row)
        require(len(keys["record"]) == len(records), "duplicate record identity")
        require(all(len(lab) == 1 for lab in labels.values()), "conflicting exact code labels")
        for row in eligible:
            require(row["kind"] == "vulnerable" and row["pair_id"] and
                    sorted(r["kind"] for r in pairs[row["pair_id"]]) == ["post_fix", "vulnerable"], "incomplete repair pair")
            before = row["provenance"]
            after = next(r["provenance"] for r in pairs[row["pair_id"]] if r["kind"] == "post_fix")
            require(all(before.get(k) and before[k] == after.get(k) for k in (
                "repository_key", "fixed_revision", "vulnerable_revision", "file_path", "advisory_id"))
                and before["content_sha256"] != after["content_sha256"], "mismatched repair provenance")
        require(len(keys["code"]) == len(keys["normalized"]) == len(records), "duplicate code")
        expected_labels = {"vulnerable": "finding", "query_test_finding": "finding", "caller_abstention": "abstain",
                           "post_fix": "no_finding", "defended_sibling": "no_finding"}
        require(all(expected_labels[r["kind"]] == r["label"]["decision"] for r in records), "inconsistent kind and label")
        for name, values in keys.items():
            require(not previous[name].intersection(values), "cross-split " + name)
            previous[name].update(values)
        summary[split] = {"repositories": len(keys["repository"]), "detection": len(records),
                          "repairs": len(eligible), "unique_code": len(keys["code"]),
                          "unique_normalized": len(keys["normalized"]),
                          "labels": dict(Counter(r["label"]["decision"] for r in records))}
    return summary


def review_sources(rows):
    from sentinel.data.registry import load_registry, validate_registry
    from sentinel.garden.governance import gate, load_approvals

    registry = load_registry()
    validate_registry(registry)
    sources = {s["source_id"]: s for s in registry["sources"]}
    approvals = load_approvals()
    languages, licenses = Counter(), Counter()
    checked = Counter()
    for row in rows:
        split = row["split"]
        if split not in ("train", "validation") or row["governance"]["approval_status"] != "training_approved":
            continue
        require(gate(row, sources, approvals) == ("training_approved", []), "source or license approval mismatch")
        checked[split] += 1
        if split == "train":
            languages[row["label"]["language"]] += 1
            licenses[approvals[row["provenance"]["repository_key"]]["license_spdx"]] += 1
    return {"checked": dict(checked), "train_languages": dict(languages), "train_license_bindings": dict(licenses)}


def public_files():
    for path, digest in TO1.items():
        require(archive.digest(archive.safe_path(PROJECT_ROOT / path)) == digest, "TO1 file differs: " + path)
    with archive.safe_path(PROJECT_ROOT / "data/garden/seed_v6/manifest.jsonl").open(encoding="utf-8") as stream:
        rows = [strict_json.loads(line) for line in stream]
        cohorts = cohort_summary(rows)
    return {"matched_files": len(TO1), "manifest_sha256": BASE_MANIFEST_SHA256, "cohorts": cohorts, "source_review": review_sources(rows)}


def repair_metadata():
    """Compare the included rows, not excluded candidates or private source text."""
    root = PROJECT_ROOT / "data/garden/v82"
    dr = root / "dr"
    for name, digest in {
        "export_manifest.json": "ec035476e2b16a31e7acce5caf54fbbeb2cf62193b7dcadb0010e01f847c4b66",
        "selection.json": "d818028021c0e105c33be40453745bc6fde608ad0857768aaac5eb456bd94f2f",
        "rights.json": "5992b9f1d45c41b3a0f6af0655fde02114365b90bd162cbf0d6561d4b2305f80",
    }.items():
        require(archive.digest(dr / name) == digest, "frozen DR metadata")
    manifest = archive.read(dr / "export_manifest.json")
    base = root / "r5/export_manifest.json"
    require(manifest["version"] == "garden-v82-detection-repair-4"
            and manifest["derived_from"] == {"profile": "r5", "export_manifest_sha256": archive.digest(archive.safe_path(base))},
            "DR lineage")
    records = manifest["records"]
    detection = {k: v for k, v in archive.read(base)["records"].items() if not k.endswith(":semantic")}
    require(detection == {k: v for k, v in records.items() if not k.endswith(":patch")}, "r5 row identity")
    rights = archive.read(dr / "rights.json")
    sources = ("data/garden/approvals.yaml", "data/garden/v81/approvals_v81.yaml")
    hashes = {p: archive.digest(archive.safe_path(PROJECT_ROOT / p)) for p in sources}
    require(canonical_sha256(hashes) == rights["approvals_sha256"], "approval files changed")
    seen = set()
    groups = {s: defaultdict(set) for s in ("train", "validation")}
    counts = Counter()
    evidence = defaultdict(set)
    for row in archive.read(dr / "selection.json")["repair"].values():
        if "excluded" in row:
            require("record_id" not in row, "excluded repair in export")
            continue
        rid, fid, split = row["record_id"], row["family_id"], row["split"]
        require(rid not in seen and rid.startswith(fid + ":") and rid.endswith(":patch"), "repair identity")
        seen.add(rid)
        proof = rights["families"][fid]
        require(proof == row["rights"] and proof["status"] == "bound" and proof["approval_file"] in sources
                and row["fix_commits"] and row["fix_commits"] == proof["fix_commits"]
                and set(row["fix_commits"]) <= set(proof["matches_at"]), "repair rights mismatch")
        groups[split]["family"].add(fid)
        groups[split]["repository"].add(row["repository"].lower())
        groups[split]["fix"].update(row["fix_commits"])
        counts[split] += 1
        if split == "train":
            evidence[row["evidence"]].add(fid)
    require(set(records) == seen | set(detection) and counts == {"train": 741, "validation": 4}, "repair coverage")
    for kind in ("family", "repository", "fix"):
        require(not groups["train"][kind] & groups["validation"][kind], "shared repair " + kind)
    return {"repair_rows": dict(counts), "detection_hashes": len(detection),
            "distinct": {s: {k: len(v) for k, v in g.items()} for s, g in groups.items()},
            "train_families_by_evidence": {k: len(v) for k, v in evidence.items()}}


def private_dr():
    manifest = archive.read(PROJECT_ROOT / "data/garden/v82/dr/export_manifest.json")
    seen = set()
    prompts = defaultdict(set)
    by_split = {}
    for split in ("train", "validation"):
        name = split + ".jsonl"
        path = archive.safe_path(PROJECT_ROOT / "runs/garden_v82/export_dr" / name)
        expected = manifest["files"][name]
        families, inputs = set(), set()
        digest = hashlib.sha256()
        count = 0
        with path.open("rb") as stream:
            for raw in stream:
                count += 1
                digest.update(raw)
                row = strict_json.loads(raw)
                rid = row["record_id"]
                require(row["split"] == split and rid not in seen and
                        hashlib.sha256(raw.removesuffix(b"\n")).hexdigest() == manifest["records"][rid],
                        "private row mismatch")
                seen.add(rid)
                families.add(row["family_id"])
                messages = row["messages"]
                key = canonical_sha256(messages[:-1])
                inputs.add(key)
                if row["task"] == "detection":
                    label = strict_json.loads(messages[-1]["content"])["decision"]
                    require(label == row["decision"], "detection label mismatch")
                    prompts[key].add(label)
        require(count == expected["records"] and digest.hexdigest() == expected["sha256"], "private file mismatch")
        by_split[split] = families, inputs
    require(seen == set(manifest["records"]), "private coverage")
    require(not any(a & b for a, b in zip(*by_split.values(), strict=True)), "shared family or prompt")
    require(not any(len(labels) > 1 for labels in prompts.values()), "conflicting prompt labels")
    return {"verified_rows": len(seen), "detection_prompts": len(prompts),
            "shared_families": 0, "shared_prompts": 0, "prompt_label_conflicts": 0}


def private_data():
    from sentinel.eval import dso2_p2, g1_compare

    files = ("train.jsonl", "train.chat.jsonl", "train.patch.chat.jsonl", "validation.jsonl", "SHA256SUMS")
    for name in files:
        archive.safe_path(g1_compare.WORK / name).stat()
    data, _ = dso2_p2.governed_inputs()
    require(data.sha256 == BASE_DATA_SHA256 and data.verified_records.manifest_sha256 == BASE_MANIFEST_SHA256,
            "original cohort")
    require(data.examples_by_task == {"train": {"detection": 2024, "patch": 734},
                                      "validation": {"detection": 146, "patch": 58}}, "original sample counts")
    labels = defaultdict(set)
    code_sets = []
    for rows in (data.verified_records.train, data.verified_records.validation):
        codes = set()
        for row in rows:
            digest = row["provenance"]["content_sha256"]
            codes.add(digest)
            labels[digest].add(row["target"]["decision"])
        code_sets.append(codes)
    require(not set.intersection(*code_sets), "shared train/validation code")
    require(all(len(values) == 1 for values in labels.values()), "conflicting code labels")
    return {"canonical_sha256": data.sha256, "counts": data.examples_by_task,
            "observed_file_sha256": {name: archive.digest(g1_compare.WORK / name) for name in files},
            "shared_train_validation_code_hashes": len(set.intersection(*code_sets)),
            "code_hashes_with_multiple_decisions": sum(len(values) > 1 for values in labels.values())}


def checkpoint(cfg):
    from sentinel.eval.dso2 import guard_tree
    from sentinel.train.trainer import verify_checkpoint_files

    directory = cfg.output_dir / "checkpoints/step-000200"
    guard_tree(directory)
    sums = archive.read(directory / "checksums.json")
    mandatory = {"state.json", "provenance.json", "adapter/adapter_config.json",
                 "adapter/adapter_model.safetensors", "trainer_state.pt"}
    require(mandatory <= sums.keys(), "incomplete checkpoint inventory")
    verify_checkpoint_files(directory)
    provenance = archive.read(directory / "provenance.json")
    require(provenance["config_sha256"] == cfg.sha256 and provenance["data_sha256"] == BASE_DATA_SHA256
            and provenance["base_model"] == cfg.model_id and provenance["base_revision"] == cfg.revision,
            "wrong checkpoint provenance")
    adapter = archive.read(directory / "adapter/adapter_config.json")
    require(adapter["base_model_name_or_path"] == cfg.model_id and adapter["revision"] == cfg.revision,
            "wrong adapter foundation")
    run = archive.read(cfg.output_dir / "run.json")
    require(run["status"] == "completed" and run["seed"] == 1234 and run["schedule"]["total_steps"] == 346
            and run["state"]["step"] == 346 and archive.read(directory / "state.json")["step"] == 200
            and run["config"]["sha256"] == cfg.sha256 and run["data"]["sha256"] == BASE_DATA_SHA256,
            "run identity")
    return {"files": len(sums), "training_git": archive.commit(run), "run_sha256": archive.digest(cfg.output_dir / "run.json"),
            "checksums_sha256": archive.digest(directory / "checksums.json"),
            "adapter_sha256": sums["adapter/adapter_model.safetensors"]}


def history():
    from sentinel.eval import dso2, g0

    dso2.guard_data()
    work = g0.inputs()
    metrics = work["e2_generation"]["metrics"]
    # Recomputed by dso2_history.generated from archived predictions and governed development cases.
    checks = {"decision_accuracy": 144/239, "precision": 47/62, "recall": 47/113,
              "false_positive_rate": 15/99, "strict_recall": 16/113}
    require(all(abs(metrics[key] - value) < 1e-10 for key, value in checks.items()), "historical metrics")
    return {"binding": work["binding"]["historical_e2"], "cohorts": work["binding"]["cohorts"],
            "metrics": checks, "decision_ids": {s: r["decision_token_ids"] for s, r in work["reference"].items()}}


def compare_plan(plan, saved, historical):
    require(canonical_sha256(plan) == saved["binding_sha256"] == saved["result"]["plan_sha256"] == PLAN,
            "Q plan is not the supplied comparison")
    require(canonical_sha256(saved["result"]) == saved["result_sha256"] == RESULT, "Q result changed")
    require(plan["historical_e2"] == historical["binding"] and plan["cohorts"] == historical["cohorts"],
            "Q plan does not bind this archive")
    return {"plan_sha256": PLAN, "result_sha256": RESULT}


def case_coverage(root):
    from sentinel.eval import q_diagnostics as diag
    doc = archive.read(root / "q_results.json")
    require(doc["version"] == diag.RESULTS_VERSION and doc["stage"] == STAGE
            and doc["plan_sha256"] == PLAN and doc["reference"] == "ornith_e2_step200"
            and doc["candidate"] == "ornith_sft_v82_detection_repair", "Q case binding")
    counts = {split: len(diag.paired_rows(doc, split)[0]) for split in diag.SPLITS}
    require(counts == {"validation": 146, "development": 239} and len(doc["cases"]) == 385, "Q case counts")
    diag.abstention_invalid(doc)
    summary = {}
    for key in (doc["reference"], doc["candidate"]):
        decisions = doc["arms"][key]["generated_development"]["decisions"]
        abstained = Counter(doc["cases"][d["case_id"]]["expected"] for d in decisions if d["decision"] == "abstain")
        summary[key] = dict(abstained)
    return {"paired_rows": counts, "abstentions_by_expected": summary,
            "scope": "coverage and plan reference only, case file has no independent digest"}


def archive_fingerprint(report, expected=None):
    """A portable comparison of observed E2 evidence, not an original signature."""
    names = ("TO1", "data", "checkpoint", "history", "tokenizer", "token_contract")
    evidence = {k: report[k]["evidence"] for k in names}
    # Preserve the v1 receipt: the current license recheck is not a historical archive byte.
    evidence["TO1"] = {k: v for k, v in evidence["TO1"].items() if k != "source_review"}
    require(evidence["history"]["binding"]["adapter_sha256"] == evidence["checkpoint"]["adapter_sha256"],
            "checkpoint and history disagree")
    digest = canonical_sha256({"version": 1, "evidence": evidence})
    require(expected is None or digest == expected, "source receipt mismatch")
    return {"sha256": digest, "source_compared": expected is not None}


def audit(tokenizer_dir=None, *, public_only=False, e2_only=False, expected=None):
    report = {}

    def check(name, operation):
        try:
            report[name] = {"status": "verified", "evidence": operation()}
        except FileNotFoundError as exc:
            report[name] = {"status": "missing", "file": Path(exc.filename or "unknown").name}
        except (ImportError, PermissionError) as exc:
            report[name] = {"status": "unavailable", "reason": type(exc).__name__}
        except Exception as exc:
            # Do not echo private row content, paths or model replies.
            report[name] = {"status": "unverified", "reason": type(exc).__name__}

    check("TO1", public_files)
    if not e2_only:
        check("DR_metadata", repair_metadata)
    if public_only:
        return report
    check("data", private_data)
    if not e2_only:
        check("DR_files", private_dr)
    check("checkpoint", lambda: checkpoint(load_train_config(E2_CONFIG)))

    def tokenizer():
        from sentinel.eval.g1_compatibility import load_tokenizer
        return load_tokenizer(tokenizer_dir, offline=True, config=load_train_config(E2_CONFIG))[1]

    check("tokenizer", tokenizer)
    if report["data"]["status"] == "verified":
        check("history", history)
    else:
        report["history"] = {"status": "blocked_by_data"}
    root = PROJECT_ROOT / "runs/q/eval" / STAGE
    if not e2_only:
        check("case_coverage", lambda: case_coverage(root))
    if report["history"]["status"] == "verified":
        historical = report["history"]["evidence"]
        if not e2_only:
            check("comparison", lambda: compare_plan(archive.read(root / "plan.json"),
                                                    archive.read(root / "shareable.json"), historical))
        if report["tokenizer"]["status"] == "verified":
            proof = report["tokenizer"]["evidence"]
            check("token_contract", lambda: check_tokens(historical, proof))
    elif not e2_only:
        report["comparison"] = {"status": "blocked_by_history"}
    if all(report.get(k, {}).get("status") == "verified"
           for k in ("TO1", "data", "checkpoint", "history", "tokenizer", "token_contract")):
        check("archive", lambda: archive_fingerprint(report, expected))
    else:
        report["archive"] = {"status": "incomplete"}
    return report


def check_tokens(historical, proof):
    stops = proof["stop_ids"]
    require(stops and historical["decision_ids"] and historical["binding"]["effective_stop_ids"] in (stops[:1], stops)
            and all(ids == proof["e2_decision_token_ids"] for ids in historical["decision_ids"].values()),
            "historical token contract")
    return {"matched": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--public-only", action="store_true")
    mode.add_argument("--e2-only", action="store_true", help="Verify TO1 and private E2 without later experiments")
    parser.add_argument("--expect-e2-sha256", help="Compare with the E2 archive digest from an independent host")
    parser.add_argument("--tokenizer-dir", type=Path)
    args = parser.parse_args()
    if args.public_only and args.expect_e2_sha256 is not None:
        parser.error("--expect-e2-sha256 requires private E2 files")
    with contextlib.redirect_stdout(sys.stderr):
        report = audit(args.tokenizer_dir, public_only=args.public_only,
                       e2_only=args.e2_only, expected=args.expect_e2_sha256)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return int(any(v["status"] != "verified" for v in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
