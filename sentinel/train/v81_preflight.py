"""Garden v8.1 AWS preflight: every precondition of a v8.1 training checked and reported separately.

    python -m sentinel.train.v81_preflight [--arm ARM ...] [--gpu] [--freeze-reference] [--json PATH]

Each check returns {status: ok | warn | fail | skipped, critical: bool, detail}. A critical failure makes the exit
code 1, so `scripts/garden_v8_aws.sh v81-preflight && ... v81-train` never starts a run on a broken host. CPU
checks never import torch; `--gpu` adds the CUDA, VRAM, kernel and package checks on the GPU host.

`--freeze-reference` records the host's package versions, GPU, CUDA and kernels as the reference
(runs/garden_v81/runtime_reference.json, owner host only); later preflights report any drift from it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from sentinel.eval import dso2_archive as archive
from sentinel.eval.io import PROJECT_ROOT

VERSION = "garden-v81-preflight-1"
REFERENCE = PROJECT_ROOT / "runs" / "garden_v81" / "runtime_reference.json"
PLANS = PROJECT_ROOT / "data" / "garden" / "v81" / "plans"  # reviewed CPU plans: readiness and encoding digests
KNOWN_RUNTIME = {  # facts recorded by the completed AWS runs (data/garden/v8/results/q_v8_step200.json)
    "gpu_name": "NVIDIA L40S", "cuda_version": "13.2", "loaded_dtype": "bfloat16",
    "kernels": ["causal_conv1d.causal_conv1d_interface.causal_conv1d_fn",
                "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule"]}
MIN_FREE_GB = {"cpu": 5.0, "train": 25.0}  # 20 adapter checkpoints of about 0.5 GB, optimizer states, logs, margin
MIN_RAM_GB = 32.0
MIN_VRAM_GB = 40.0
PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "tokenizers", "safetensors", "triton",
            "flash-linear-attention", "causal-conv1d", "jsonschema", "pyyaml")


def _result(status: str, detail: Any, critical: bool = True) -> dict[str, Any]:
    return {"status": status, "critical": critical, "detail": detail}


def check_git(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return _result("fail", f"git unavailable: {exc}")
    if head.returncode != 0:
        return _result("fail", "not a git checkout")
    if dirty.returncode != 0:
        return _result("fail", "cannot verify tracked files")
    changed = [l for l in dirty.stdout.splitlines() if l.strip()]
    if changed:
        return _result("fail", {"head": head.stdout.strip(), "modified_tracked_files": changed[:20]})
    return _result("ok", {"head": head.stdout.strip()})


def check_seal() -> dict[str, Any]:
    from sentinel.garden.v81 import cohorts

    try:
        doc = cohorts.load_seal()
    except cohorts.SealError as exc:
        return _result("fail", str(exc))
    return _result("ok", {"confirmation_commitments": len(doc["confirmation_commitments"]),
                          "seal_sha256": hashlib.sha256(cohorts.SEAL.read_bytes()).hexdigest()})


def check_config(arm: str) -> dict[str, Any]:
    from sentinel.train import garden_v8
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    try:
        identity = garden_v8.check_v81_config(load_train_config(GARDEN_V81_CONFIGS[arm]))
    except Exception as exc:  # noqa: BLE001 - reported per check
        return _result("fail", f"{type(exc).__name__}: {exc}"[:300])
    return _result("ok", identity)


def check_export(arm: str) -> dict[str, Any]:
    from sentinel.train import garden_v8
    from sentinel.train.config import GARDEN_V81_CONFIGS, GARDEN_V81_EXPORTS, load_train_config

    v8 = load_train_config(GARDEN_V81_CONFIGS[arm]).data.garden_v8
    manifest, directory = GARDEN_V81_EXPORTS[v8["export"]]
    try:
        if v8["export"] == "v81":
            from sentinel.garden.v81 import quarantine
            return _result("fail", {"reason": quarantine.HOLD, "audit": quarantine.audit()})
        export = garden_v8.load_export(PROJECT_ROOT / directory, PROJECT_ROOT / manifest)
    except FileNotFoundError as exc:
        return _result("fail", f"export not materialized: {exc.filename}")
    except Exception as exc:  # noqa: BLE001
        return _result("fail", f"{type(exc).__name__}: {exc}"[:300])
    return _result("ok", {"manifest_sha256": export["manifest_sha256"], "version": export["version"],
                          "records": {s: len(r) for s, r in export["splits"].items()}})


def check_foundation(arm: str) -> dict[str, Any]:
    """Pinned revision and tokenizer offline (files only, no weights loaded): decision and stop token ids."""
    from sentinel.eval import g1_compatibility
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    cfg = load_train_config(GARDEN_V81_CONFIGS[arm])
    try:
        _, proof = g1_compatibility.load_tokenizer(None, offline=True, config=cfg)
    except Exception as exc:  # noqa: BLE001
        return _result("fail", {"model_id": cfg.model_id, "revision": cfg.revision,
                                "error": f"{type(exc).__name__}: {exc}"[:240]})
    return _result("ok", {"model_id": cfg.model_id, "revision": cfg.revision,
                          **{k: proof.get(k) for k in ("decision_token_ids", "stop_ids", "tokenizer_sha256") if k in proof}})


def check_plan(arm: str) -> dict[str, Any]:
    """The bound arm on CPU: matched steps, examples, overlength, seal binding (needs export and tokenizer)."""
    from sentinel.train import garden_v8
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    cfg = load_train_config(GARDEN_V81_CONFIGS[arm])
    try:
        data = garden_v8.load_arm(cfg, garden_v8._tokenizer(cfg, None))
    except Exception as exc:  # noqa: BLE001
        return _result("fail", f"{type(exc).__name__}: {exc}"[:300])
    b = data.garden_v8
    detail = {k: b[k] for k in ("total_steps", "train_examples", "validation_examples", "seal_sha256", "export_manifest_sha256")}
    detail |= {"dropped_overlength": {k: len(v) for k, v in b["dropped_overlength"].items()},
               "readiness_sha256": data.readiness_sha256}
    reference = PLANS / f"{arm}.json"
    if not reference.is_file():
        return _result("fail", {**detail, "reason": f"no committed CPU plan {reference}"})
    committed = json.loads(reference.read_text())
    differs = [k for k, mine in (("readiness_sha256", data.readiness_sha256), ("encoding_digests", data.encoding_digests))
               if committed.get(k) != mine]
    if differs:  # this host would train on other data or another tokenization than the reviewed plan
        return _result("fail", {**detail, "reason": f"differs from the committed CPU plan in {', '.join(differs)}"})
    return _result("ok", {**detail, "committed_plan": "identical readiness and encoding digests"})


def check_resume(arm: str) -> dict[str, Any]:
    """Fresh directory, or checkpoints whose provenance matches the bound arm (never a silent incompatible resume)."""
    from sentinel.train.config import GARDEN_V81_CONFIGS, load_train_config

    cfg = load_train_config(GARDEN_V81_CONFIGS[arm])
    out = cfg.output_dir
    try:
        archive.safe_path(out / "run.json")
        archive.safe_path(out / "checkpoints")
    except (OSError, ValueError, RuntimeError):
        return _result("fail", {"state": "unsafe run or checkpoint path"})
    if not out.exists():
        return _result("ok", {"state": "fresh"})
    run = out / "run.json"
    if not run.is_file():
        others = [p.name for p in out.iterdir() if p.name != "training.lock"]
        return _result("fail" if others else "ok", {"state": "unexpected files" if others else "fresh", "files": others[:10]})
    from sentinel.train import trainer

    try:
        doc = archive.read(run)
        if doc["config"]["sha256"] != cfg.sha256:
            return _result("fail", {"state": "run directory belongs to another configuration"})
        if doc["status"] == "completed":
            return _result("warn", {"state": "completed: training would be refused, evaluate instead"}, critical=False)
        # Report only what can be established without deserializing any optimizer or loading a model.
        checkpoints = trainer._checkpoints(out)
        if not checkpoints:
            return _result("fail", {"state": "no complete checkpoint"})
        latest = checkpoints[-1]
        required = ("trainer_state.pt", "adapter/adapter_model.safetensors", "adapter/adapter_config.json",
                    "adapter/training_run.json", "state.json", "provenance.json")
        if (latest.is_symlink() or latest.parent.is_symlink() or any(p.is_symlink() for p in latest.rglob("*"))
                or any(not (latest / key).is_file() or not (latest / key).stat().st_size for key in required)):
            return _result("fail", {"state": "missing, empty or linked checkpoint files"})
        # Reject ambiguous metadata even when the last JSON field matches the receipt.
        archive.read(latest / trainer.CHECKSUMS)
        archive.read(latest / "provenance.json")
        trainer.verify_checkpoint_files(latest)
        step = archive.read(latest / "state.json")["step"]
        plan = archive.read(PLANS / f"{arm}.json")
        if (type(step) is not int or not 0 < step <= plan["binding"]["total_steps"]
                or latest.name != f"step-{step:06d}" or plan["binding"]["config_sha256"] != cfg.sha256):
            return _result("fail", {"state": "checkpoint step or plan mismatch"})
        trainer.check_resume_provenance(latest, {
            "config_sha256": cfg.sha256, "base_model": cfg.model_id, "base_revision": cfg.revision,
            "data_sha256": doc["data"]["sha256"], "record_ids_sha256": doc["data"]["record_ids_sha256"],
            "garden_v8": plan["binding"], "readiness_sha256": plan["readiness_sha256"],
            "encoding_digests": plan["encoding_digests"],
        })
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return _result("fail", {"state": "invalid checkpoint or run metadata", "error": type(exc).__name__})
    return _result("ok", {"state": "checkpoint files verified", "step": step})


def check_budget(arm: str) -> dict[str, Any]:
    """Inspect the actual attempts schema without acquiring a lock or recovering a reservation."""
    from sentinel.train import garden_v8

    path = garden_v8.LEDGERS / arm / "budget.json"
    try:
        archive.safe_path(path)
    except (OSError, ValueError, RuntimeError):
        return _result("fail", {"ledger": "unsafe path"})
    if not path.exists():
        return _result("ok", {"ledger": "new", "ceiling_hours": garden_v8.CEILING_HOURS}, critical=False)
    ceiling = garden_v8.CEILING_HOURS * 3600

    def positive(value):
        return type(value) in (float, int) and math.isfinite(value) and value > 0

    try:
        doc = archive.read(path)
        if doc["active"] is not None:
            return _result("fail", {"ledger": "unsettled reservation"})
        if (type(doc["version"]) is not int or doc["version"] != 1 or not positive(doc["hourly_usd"])
                or not isinstance(doc["attempts"], list)):
            return _result("fail", {"ledger": "invalid header"})
        spent = 0.0
        for row in doc["attempts"]:
            seconds, limit = row["seconds"], row["limit_seconds"]
            if (not positive(seconds) or not positive(limit) or seconds > limit or spent + limit > ceiling + 1e-6
                    or row["stage"] != "training" or row["name"] != f"{garden_v8.VERSION}:{arm}" or not row["outcome"]):
                return _result("fail", {"ledger": "invalid attempt"})
            spent += seconds
        usd = spent * doc["hourly_usd"] / 3600
        if not math.isfinite(usd):
            return _result("fail", {"ledger": "non-finite estimated cost"})
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        return _result("fail", {"ledger": "unreadable", "error": type(exc).__name__})
    exhausted = ceiling - spent < 1
    return _result("fail" if exhausted else "ok",
                   {"spent_seconds": spent, "spent_usd": usd, "ceiling_hours": garden_v8.CEILING_HOURS,
                    "ledger": "ceiling exhausted" if exhausted else "settled"}, critical=exhausted)


def check_disk(mode: str, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    free = shutil.disk_usage(root).free / 1e9
    need = MIN_FREE_GB[mode]
    return _result("ok" if free >= need else "fail", {"free_gb": round(free, 1), "required_gb": need})


def check_ram() -> dict[str, Any]:
    try:
        total = next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal"))
    except (OSError, StopIteration, ValueError):
        return _result("warn", "unknown", critical=False)
    gb = total / 1e6
    return _result("ok" if gb >= MIN_RAM_GB else "warn", {"total_gb": round(gb, 1), "recommended_gb": MIN_RAM_GB}, critical=False)


def check_packages() -> dict[str, Any]:
    import importlib.metadata as metadata

    found = {}
    for p in PACKAGES:
        try:
            found[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            found[p] = None
    detail: dict[str, Any] = {"versions": found}
    if REFERENCE.is_file():
        ref = json.loads(REFERENCE.read_text()).get("packages", {})
        drift = {p: {"reference": ref.get(p), "host": v} for p, v in found.items() if ref.get(p) != v}
        detail["drift_from_reference"] = drift
        return _result("fail" if drift else "ok", detail)
    detail["reference"] = "none frozen yet (run --freeze-reference once on the qualified GPU host)"
    return _result("warn", detail, critical=False)


def check_gpu() -> dict[str, Any]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return _result("fail", "nvidia-smi unavailable")
    if out.returncode != 0 or not out.stdout.strip():
        return _result("fail", "no GPU visible")
    name, memory, driver = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
    ok = float(memory) / 1024 >= MIN_VRAM_GB
    detail = {"name": name, "vram_gb": round(float(memory) / 1024, 1), "driver": driver,
              "matches_recorded_host": name == KNOWN_RUNTIME["gpu_name"]}
    return _result("ok" if ok else "fail", detail)


def check_cuda_kernels() -> dict[str, Any]:
    """Imports torch and the recurrent kernels the recorded runs used (GPU host only)."""
    try:
        import torch
    except ImportError:
        return _result("fail", "torch not installed")
    detail = {"cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda,
              "bf16": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())}
    missing = []
    for module in ("causal_conv1d", "fla.ops.gated_delta_rule"):
        try:
            __import__(module)
        except Exception:  # noqa: BLE001
            missing.append(module)
    detail["missing_kernels"] = missing
    ok = detail["cuda_available"] and detail["bf16"] and not missing
    return _result("ok" if ok else "fail", detail)


def check_cohorts() -> dict[str, Any]:
    """The C1/C2 build (label-free counts) against the pre-registered minimum; informative for non-D1 work."""
    from sentinel.garden.v81 import cohort_build, cohorts

    if not cohort_build.BUILD.is_file():
        return _result("warn", "C1/C2 cohorts are sealed but not built: G2 cannot start", critical=False)
    doc = json.loads(cohort_build.BUILD.read_text())
    families = doc["confirmation"]["families"]
    detail = {"confirmation_families": families, "calibration_families": doc["calibration"]["families"],
              "minimum": cohorts.MIN_CONFIRMATION_FAMILIES}
    return _result("ok" if families >= cohorts.MIN_CONFIRMATION_FAMILIES else "warn", detail, critical=False)


def check_study_plan(arm: str) -> dict[str, Any]:
    """D1 arms train only under the frozen study plan bound to their configuration, export and cohort build."""
    from sentinel.garden.v81 import cohorts

    if arm not in cohorts.D1_ARMS:
        return _result("ok", "not a D1 arm: exploratory, outside the confirmation study plan", critical=False)
    try:
        return _result("ok", cohorts.require_frozen_plan(arm))
    except SystemExit as exc:
        return _result("fail", str(exc))


def freeze_reference(result: dict[str, Any]) -> None:
    if result["mode"] != "gpu" or not result["ready"]:
        raise SystemExit("a successful GPU preflight is required")
    checks = result["checks"]
    value = {"version": VERSION, "packages": checks["packages"]["detail"]["versions"],
             "gpu": checks["gpu"]["detail"], "kernels": checks["cuda_kernels"]["detail"]}
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    with REFERENCE.open("x") as stream:
        stream.write(json.dumps(value, indent=1, sort_keys=True) + "\n")


def run(arms: list[str], gpu: bool = False, *, smoke: bool = False) -> dict[str, Any]:
    if smoke:
        from sentinel.train.v81_smoke import ARMS
        if not arms or not set(arms) <= set(ARMS.values()):
            raise ValueError("unknown smoke arm")
    checks: dict[str, Callable[[], dict[str, Any]]] = {"git": check_git, "seal": check_seal,
                                                       "disk": lambda: check_disk("train" if gpu else "cpu"),
                                                       "ram": check_ram, "packages": check_packages, "cohorts": check_cohorts}
    for arm in arms:
        for name, fn in (("config", check_config), ("export", check_export), ("foundation", check_foundation),
                         ("plan", check_plan), ("study_plan", check_study_plan), ("resume", check_resume),
                         ("budget", check_budget)):
            if smoke and name == "study_plan":
                continue  # scratch only, no training or study authorization is issued
            checks[f"{arm}:{name}"] = (lambda fn=fn, arm=arm: fn(arm))
    if gpu:
        checks["gpu"] = check_gpu
        checks["cuda_kernels"] = check_cuda_kernels
    results = {}
    for name, fn in checks.items():
        try:
            results[name] = fn()
        except Exception as exc:  # noqa: BLE001 - a crashing check is a failed check, never a pass
            results[name] = _result("fail", f"check crashed: {type(exc).__name__}: {exc}"[:300])
    if gpu:
        if results["packages"]["status"] != "fail" and not all(results["packages"]["detail"]["versions"].values()):
            results["packages"]["status"] = "fail"
            results["packages"]["critical"] = True
        if REFERENCE.is_file():
            frozen = json.loads(REFERENCE.read_bytes())
            for check, field in (("gpu", "gpu"), ("cuda_kernels", "kernels")):
                if frozen.get(field) != results[check]["detail"]:
                    results[check]["status"] = "fail"
    critical = sorted(k for k, v in results.items() if v["status"] == "fail" and v["critical"])
    return {"version": VERSION, "mode": "gpu" if gpu else "cpu", "checks": results, "critical_failures": critical,
            "purpose": "scratch_smoke" if smoke else "training", "ready": not critical}


def main(argv: list[str] | None = None) -> int:
    from sentinel.train.config import GARDEN_V81_CONFIGS

    parser = argparse.ArgumentParser(prog="python -m sentinel.train.v81_preflight")
    parser.add_argument("--arm", action="append", choices=sorted(GARDEN_V81_CONFIGS))
    parser.add_argument("--smoke", action="store_true", help="qualify both scratch arms only")
    parser.add_argument("--gpu", action="store_true", help="also CUDA, VRAM and kernel checks (GPU host)")
    parser.add_argument("--freeze-reference", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    from sentinel.train.v81_smoke import ARMS
    if args.freeze_reference and (not args.gpu or REFERENCE.exists()):
        parser.error("--freeze-reference needs --gpu and a new reference")
    arms = args.arm or sorted(ARMS.values() if args.smoke else GARDEN_V81_CONFIGS)
    result = run(arms, args.gpu, smoke=args.smoke)
    if args.freeze_reference and result["ready"]:
        freeze_reference(result)
    text = json.dumps(result, indent=1, sort_keys=True, default=str)
    if args.json:
        args.json.write_text(text + "\n")
    for name, r in result["checks"].items():
        print(f"{r['status']:>7} {'CRITICAL ' if r['critical'] and r['status'] == 'fail' else ''}{name}")
    print(f"ready: {result['ready']}")
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
