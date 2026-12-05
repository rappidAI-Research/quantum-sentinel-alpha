"""Read-only lineage inventory for the eight archived seed-1234 evaluations."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from sentinel.eval import g1_compare as protocol
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.g1_contract import unique_fields
from sentinel.eval.preflight import refuse_protected
from sentinel.garden.g1_regions import BASE_DATA_SHA256, BASE_MANIFEST_SHA256
from sentinel.train import reduced

SEED = 1234


class Mismatch(ValueError):
    """Only fixed, public check names may be included in the report."""


def require(condition: bool, name: str) -> None:
    if not condition:
        raise Mismatch(name)


def safe_path(path: Path) -> Path:
    # All callers construct paths from repository constants. Never follow a path
    # supplied by an artifact, including entries in a checkpoint checksum map.
    require(not any(p.is_symlink() for p in (*reversed(path.parents), path)), "linked path")
    refuse_protected(path, [])
    return path


def invalid_number(_: str) -> None:
    raise ValueError("nonfinite JSON number")


def read(path: Path) -> dict[str, Any]:
    raw = safe_path(path).read_bytes()
    value = json.loads(raw, object_pairs_hook=unique_fields, parse_constant=invalid_number)
    require(isinstance(value, dict), "document shape")
    return value


def digest(path: Path) -> str:
    with safe_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def commit(document: dict[str, Any]) -> str:
    git = document["git"]
    require(git["dirty"] is False and bool(re.fullmatch("[0-9a-f]{40}", git["commit"])), "git identity")
    return git["commit"]


def receipt() -> dict[str, Any]:
    frozen = read(reduced.READINESS)
    manifest = read(reduced.MANIFEST)
    cohort = {k: v for k, v in manifest.items() if k != "exclusions"}
    cohort["exclusion_manifest_sha256"] = canonical_sha256(manifest)
    require(frozen["training_cohort"] == cohort and cohort["base_data_sha256"] == BASE_DATA_SHA256
            and cohort["manifest_sha256"] == BASE_MANIFEST_SHA256 and cohort["sample_counts"] == reduced.COUNTS
            and frozen["arm_data_sha256"]["e2"] == canonical_sha256(cohort), "cohort identity")
    require(frozen["protocol"] == protocol.REDUCED_PROTOCOL and frozen["checkpoint_step"] == protocol.STEP
            and frozen["optimizer_schedule"] == reduced.SCHEDULE, "primary protocol")
    require(frozen["cohorts"]["validation"]["source_sha256"] == cohort["validation_export_sha256"],
            "validation export binding")
    for split in protocol.SPLIT_COUNTS:
        for key in ("cases_sha256", "source_sha256"):
            require(bool(re.fullmatch("[0-9a-f]{64}", frozen["cohorts"][split][key])), "split digest")
    return frozen


def checkpoint(arm: str, step: int, frozen: dict[str, Any]) -> dict[str, Any]:
    config = reduced.config_for(arm, SEED)
    root = config.output_dir
    run = read(root / "run.json")
    folder = root / "checkpoints" / f"step-{step:06d}"
    sums = read(folder / "checksums.json")
    for name in ("state.json", "provenance.json", "adapter/training_run.json",
                 "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
        require(digest(folder / name) == sums[name], f"checksum {name}")
    provenance = read(folder / "provenance.json")
    adapter = read(folder / "adapter/training_run.json")
    adapter_config = read(folder / "adapter/adapter_config.json")
    require(read(folder / "state.json")["step"] == step and run["status"] == "completed"
            and run["seed"] == SEED and run["schedule"] == reduced.SCHEDULE
            and run["state"]["step"] == reduced.SCHEDULE["total_steps"], "run or checkpoint state")
    require(run["config"]["sha256"] == provenance["config_sha256"] == config.sha256
            == frozen["config_sha256"][f"{arm}-seed{SEED}"], "configuration")
    data_hash = frozen["arm_data_sha256"][arm]
    require(bool(re.fullmatch("[0-9a-f]{64}", data_hash))
            and run["data"]["sha256"] == provenance["data_sha256"] == adapter["data_sha256"] == data_hash
            and run["data"]["cohort"] == provenance["cohort"] == adapter["cohort"] == frozen["training_cohort"]
            and run["data"]["readiness_sha256"] == provenance["readiness_sha256"]
            == adapter["readiness_sha256"] == canonical_sha256(frozen), "training lineage")
    require(run["foundation"]["loaded_revision"] == provenance["base_revision"] == adapter["base_revision"]
            == adapter_config["revision"] == config.revision and provenance["base_model"] == adapter["base_model"]
            == adapter_config["base_model_name_or_path"] == config.model_id,
            "foundation identity")
    return {"training_commit": commit(run), "weights_sha256": sums["adapter/adapter_model.safetensors"],
            "config_sha256": sums["adapter/adapter_config.json"], "data_sha256": data_hash}


def evaluation(arm: str, step: int, split: str, frozen: dict[str, Any], checkpoint_info: dict[str, Any]) -> dict[str, Any]:
    config = reduced.config_for(arm, SEED)
    output = protocol.evaluation_output(True, step)
    expected = frozen["cohorts"][split]
    count = protocol.SPLIT_COUNTS[split][0]
    path = (protocol.reduced_reference_path(SEED, split, step) if arm == "e2"
            else output / f"seed{SEED}-{split}.json")
    doc = read(path)
    model = doc["model"]
    adapter = model["adapter"]
    expected_path = config.output_dir / "checkpoints" / f"step-{step:06d}" / "adapter"
    require(model["id"] == config.model_id and model["revision"] == config.revision
            and Path(adapter["path"]).parts[-4:] == expected_path.parts[-4:], "model or checkpoint identity")
    require(doc["cases"]["count"] == count, "case count")
    if arm == "e2":
        binding = doc["matched"]
        require(binding["checkpoint_step"] == step and binding["cases_sha256"] == expected["cases_sha256"]
                and binding["cohort_manifest_sha256"] == frozen["training_cohort"]["exclusion_manifest_sha256"]
                and doc["cases"]["sha256"] == expected["source_sha256"]
                and doc["cases"]["kind"] == ("calibration" if split == "validation" else "development")
                and len(doc["rows"]) == count, "E2 split binding")
        require(adapter["verification"]["ok"] is True and doc["backend"]["resolved_revision"] == adapter["base_revision"] == config.revision
                and adapter["adapter_model_sha256"] == checkpoint_info["weights_sha256"], "E2 adapter binding")
        rows = doc["rows"]
    else:
        execution = doc["execution"]
        fingerprint = execution["fingerprint"]
        binding = fingerprint["g1"]
        require(execution["fingerprint_sha256"] == canonical_sha256(fingerprint)
                and binding.get("checkpoint_step", protocol.STEP) == step and binding["mode"] == "greedy"
                and doc.get("calibration") is None and doc["reportable"] is True, "G1 execution binding")
        require(doc["cases"]["sha256"] == expected["cases_sha256"]
                and fingerprint["cases"] == {"sha256": expected["cases_sha256"], "count": count}
                and len(doc["predictions"]) == count, "G1 split binding")
        require(doc["runtime"]["adapter_verification"]["ok"] is True
                and doc["runtime"]["resolved_revision"] == config.revision
                and fingerprint["model"]["id"] == config.model_id and fingerprint["model"]["revision"] == config.revision
                and adapter["weights_sha256"] == fingerprint["model"]["adapter_weights_sha256"] == checkpoint_info["weights_sha256"]
                and adapter["config_sha256"] == fingerprint["model"]["adapter_config_sha256"] == checkpoint_info["config_sha256"],
                "G1 adapter binding")
        rows = doc["predictions"]
    require(binding["protocol"] == protocol.evaluation_protocol(True, step) and binding["seed"] == SEED
            and binding["split"] == split and binding["data_sha256"] == checkpoint_info["data_sha256"]
            and binding["readiness_sha256"] == canonical_sha256(frozen), "evaluation lineage")
    ids = [row["case_id"] for row in rows]
    require(all(isinstance(key, str) and key for key in ids) and len(set(ids)) == count, "case identities")
    return {"evaluation_commit": commit(doc), "document_canonical_sha256": canonical_sha256(doc),
            "ordered_ids_sha256": canonical_sha256(ids), "records": count}


def inventory() -> dict[str, Any]:
    checks = {}

    def check(key, operation, *args):
        try:
            result = operation(*args)
            public = {"canonical_sha256": canonical_sha256(result)} if key == "receipt" else result
        except FileNotFoundError:
            checks[key] = {"status": "missing"}
        except Mismatch as exc:
            checks[key] = {"status": "mismatch", "check": str(exc)}
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            # Input values, exception messages and paths may contain private text.
            checks[key] = {"status": "unreadable_or_malformed"}
        else:
            checks[key] = {"status": "consistent", **public}
            return result
        return None

    frozen = check("receipt", receipt)
    orders = {split: set() for split in protocol.SPLIT_COUNTS}
    for arm in ("e2", "g1"):
        for step in protocol.REDUCED_STEPS:
            key = f"{arm}/{step}"
            info = check(key, checkpoint, arm, step, frozen) if frozen is not None else None
            checks.setdefault(key, {"status": "blocked"})
            for split in orders:
                label = f"{key}/{split}"
                if info is None:
                    checks[label] = {"status": "blocked"}
                    continue
                result = check(label, evaluation, arm, step, split, frozen, info)
                if result is not None:
                    orders[split].add(result["ordered_ids_sha256"])
    for split, digests in orders.items():
        if len(digests) > 1:
            checks[f"order/{split}"] = {"status": "mismatch"}
    return {"format": "dso2-archive-lineage-v1", "seed": SEED, "checks": checks,
            "consistent": all(entry["status"] == "consistent" for entry in checks.values())}


def main() -> int:
    report = inventory()
    directory = safe_path(protocol.PROJECT_ROOT / "runs/eval/dso2")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix="archive-", suffix=".tmp") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        destination = Path(stream.name).with_suffix(".json")
        os.link(stream.name, destination)  # Publish atomically without replacing an earlier report.
    print(f"Archive lineage consistent = {report['consistent']}  Report {destination}")
    return 0 if report["consistent"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
