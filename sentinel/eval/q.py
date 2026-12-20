"""Q0/Q1: Quantum Sentinel foundation transfer from Ornith-1.5-9B to the official Qwen/Qwen3.5-9B.

One budgeted workflow:

1. `download` fetches only the pinned files and verifies them.
2. `preflight` (CPU) proves foundation identity, freezes the Q1 readiness and the Q0 plan.
3. `q0` evaluates both untrained foundations.
4. `train --until 200` / `--until 346` runs the frozen E2 configuration on Qwen with a fresh LoRA.
5. `eval --stage q1-step200` / `q1-step346` evaluates Q1 and, at Step 200, re-evaluates E2 in the same pipeline.
6. `export` aggregates.

Every GPU stage needs its own approval and a persistent wall-time and cost ledger that spans resumed attempts.
Calibration uses Validation only. The pre-registered primary comparison is threshold-free and on Validation;
Development is exploratory. Historical Ornith configurations, checkpoints and artifacts are only read.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import struct
import sys
import time

import yaml

from sentinel.eval import decision_scores as scores, dso2, dso2_archive as archive, e2plus, e3_heads as heads, g0
from sentinel.eval import g1_compatibility, runner
from sentinel.eval.backends import GenerationSettings, HFBackend, describe_adapter, package_versions
from sentinel.eval.checkpoint import atomic_write_text, canonical_sha256
from sentinel.eval.coding_regression import coding_contract_sha256, tasks_sha256
from sentinel.eval.execution import EvaluationIncomplete, INCOMPLETE_EXIT_CODE, StopController
from sentinel.eval.io import case_set_sha256
from sentinel.eval.prompt import PROMPT_VERSION
from sentinel.eval.research_budget import locked_budget
from sentinel.garden.v7_semantics import safe_local_path
from sentinel.hf_revision import QWEN_FOUNDATION_CONFIG, verify_loaded_revision
from sentinel.train import q1 as readiness_q1
from sentinel.train.config import E2_CONFIG, PROJECT_ROOT, Q1_CONFIG, load_train_config

VERSION = "q0-q1-foundation-transfer-v1"
ROOT = PROJECT_ROOT / "runs/q"
FOUNDATIONS = {"qwen": Q1_CONFIG, "ornith": E2_CONFIG}
ARMS = {"qwen_foundation": ("qwen", None), "ornith_foundation": ("ornith", None),
        "qwen_q1_step200": ("qwen", ("q1", 200)), "qwen_q1_step346": ("qwen", ("q1", 346)),
        "ornith_e2_step200": ("ornith", ("e2", 200)),
        # Garden v8 (sentinel.eval.garden_v8_eval.PREREGISTRATION): final step = primary endpoint, Step 200 secondary
        "qwen_v8_primary": ("qwen", ("v8", "primary", "final")), "qwen_v8_control": ("qwen", ("v8", "control", "final")),
        "qwen_v8_primary_step200": ("qwen", ("v8", "primary", 200)),
        "qwen_v8_control_step200": ("qwen", ("v8", "control", 200)),
        # sentinel.sft candidate: the final adapter of the completed run of this configuration
        "ornith_sft_beta2": ("ornith", ("sft", "configs/sft/ornith15_9b_beta2_detection_s1234.yaml")),
        "ornith_sft_beta2_multitask": ("ornith", ("sft", "configs/sft/ornith15_9b_beta2_multitask_s1234.yaml")),
        # the same recipes on the curated Garden v8.2 export (docs/GARDEN_V82.md)
        "ornith_sft_v82": ("ornith", ("sft", "configs/sft/ornith15_9b_v82_detection_s1234.yaml")),
        "ornith_sft_v82_multitask": ("ornith", ("sft", "configs/sft/ornith15_9b_v82_multitask_s1234.yaml")),
        # E2's two tasks (detection + repair) on the curated v8.2 data (docs/GARDEN_V82_DETECTION_REPAIR.md)
        "ornith_sft_v82_detection_repair": ("ornith", ("sft", "configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml"))}
STAGES = {"q0": ("qwen_foundation", "ornith_foundation"), "q1-step200": ("qwen_q1_step200", "ornith_e2_step200"),
          "q1-step346": ("qwen_q1_step346",),
          # every arm of a v8 stage is (re-)evaluated with one runtime on the same governed cohorts
          "v8": ("ornith_e2_step200", "qwen_q1_step200", "qwen_q1_step346", "qwen_v8_primary", "qwen_v8_control"),
          "v8-step200": ("qwen_v8_primary_step200", "qwen_v8_control_step200"),
          # E2 Step 200 is re-evaluated in the same runtime as the candidate (and checked against its archive)
          "sft-ornith": ("ornith_e2_step200", "ornith_sft_beta2"),
          # the multi-task candidate next to E2 and the detection-only candidate, one runtime: the paired contrast
          # measures adding the semantic records as a whole (they also double the optimizer steps)
          "sft-ornith-multitask": ("ornith_e2_step200", "ornith_sft_beta2", "ornith_sft_beta2_multitask"),
          # each curated v8.2 candidate next to E2 and the same recipe on Beta-2: the paired contrast measures the
          # curation as a whole (fewer, better-evidenced records and fewer optimizer steps)
          "sft-ornith-v82": ("ornith_e2_step200", "ornith_sft_beta2", "ornith_sft_v82"),
          "sft-ornith-v82-multitask": ("ornith_e2_step200", "ornith_sft_beta2_multitask", "ornith_sft_v82_multitask"),
          # the detection + repair candidate next to E2 Step 200 and both semantic multi-task candidates, one runtime
          "sft-ornith-v82-detection-repair": ("ornith_e2_step200", "ornith_sft_beta2_multitask", "ornith_sft_v82_multitask",
                                              "ornith_sft_v82_detection_repair"),
          # the same candidate against E2 Step 200 alone: evaluable without the semantic multi-task arms (additive;
          # the four-arm stage above is unchanged)
          "sft-ornith-v82-detection-repair-vs-e2": ("ornith_e2_step200", "ornith_sft_v82_detection_repair")}
V82_STAGES = ("sft-ornith-v82", "sft-ornith-v82-multitask")
REPAIR_STAGE = "sft-ornith-v82-detection-repair"
REPAIR_VS_E2_STAGE = "sft-ornith-v82-detection-repair-vs-e2"
# the per-case results the CPU diagnostics read (sentinel.eval.q_diagnostics); written by the two-arm stage only
Q_RESULTS = "q_results.json"
Q_RESULTS_VERSION = "q-case-results-1"
APPROVALS = {"q0": "Q0_GPU_APPROVED", "q1-step200": "Q1_EVAL_APPROVED", "q1-step346": "Q1_EVAL_APPROVED",
             "train-200": "Q1_TRAIN_APPROVED", "train-346": "Q1_TRAIN_APPROVED",
             "v8": "GARDEN_V8_EVAL_APPROVED", "v8-step200": "GARDEN_V8_EVAL_APPROVED",
             "sft-ornith": "SENTINEL_SFT_EVAL_APPROVED", "sft-ornith-multitask": "SENTINEL_SFT_EVAL_APPROVED",
             "sft-ornith-v82": "SENTINEL_SFT_EVAL_APPROVED", "sft-ornith-v82-multitask": "SENTINEL_SFT_EVAL_APPROVED",
             REPAIR_STAGE: "SENTINEL_SFT_EVAL_APPROVED", REPAIR_VS_E2_STAGE: "SENTINEL_SFT_EVAL_APPROVED"}
DEFAULT_HOURS = {"q0": 3.0, "q1-step200": 3.0, "q1-step346": 2.0, "train-200": 6.0, "train-346": 4.0,
                 "v8": 8.0, "v8-step200": 3.0, "sft-ornith": 4.0, "sft-ornith-multitask": 6.0, "sft-ornith-v82": 6.0,
                 "sft-ornith-v82-multitask": 6.0, REPAIR_STAGE: 8.0, REPAIR_VS_E2_STAGE: 4.5}
CEILING_HOURS = {"q0": 4.0, "q1-step200": 4.0, "q1-step346": 3.0, "train-200": 8.0, "train-346": 6.0,
                 "v8": 11.0, "v8-step200": 4.0, "sft-ornith": 5.0, "sft-ornith-multitask": 7.0, "sft-ornith-v82": 7.0,
                 "sft-ornith-v82-multitask": 7.0, REPAIR_STAGE: 9.5, REPAIR_VS_E2_STAGE: 6.0}
V8_STAGES = ("v8", "v8-step200")
TARGETS = {"decision_accuracy": (">=", .70), "precision": (">=", .85), "recall": (">=", .55),
           "false_positive_rate": ("<=", .12), "strict_recall": (">=", .25), "cross_pair_auc": (">=", .78)}
PREREGISTRATION = {
    "primary_endpoint": "Q1 Step 200 (fixed in advance; no checkpoint selection)",
    "secondary_endpoint": "Q1 Step 346, reported separately; it never replaces the primary endpoint",
    "primary_comparison": "qwen_q1_step200 minus ornith_e2_step200, both evaluated by this pipeline",
    "primary_split": "validation; development is exploratory because it has been used repeatedly",
    "primary_metrics": ["cross_pair_auc", "recall_at_fpr_0.15"],
    "primary_metric_source": "teacher-forced decision scores (threshold-free, independent of calibration)",
    "material_improvement": {"cross_pair_auc": .03, "recall_at_fpr_0.15": .08,
                             "rule": "both point gains on validation; paired 95% cluster intervals reported"},
    "thresholds": "each arm's own validation-only calibration (maximum recall at FPR <= 0.15, |bias| <= 20)",
    "generated_decisions": "secondary; a calibrated-threshold difference alone never establishes superiority",
    "hyperparameters": "the frozen E2 configuration; never changed after seeing Development",
    "q1_research_targets": {k: f"{op} {v}" for k, (op, v) in TARGETS.items()},
}
# The Q1 preregistration governs the Q protocol's own stages only. Every stage plan still carries it (the frozen
# plans of completed and in-flight evaluations are immutable and bound by their SHA-256), but a stage report states
# what actually governs it (`stage_preregistration`). Until Garden v8.2, every report embedded the Q1 text, which
# made the v8 and SFT reports name "Q1 Step 200" as their primary endpoint.
Q_PROTOCOL_STAGES = ("q0", "q1-step200", "q1-step346")
SFT_ANALYSIS_PLAN = {
    "status": "not a preregistered study: no material-improvement rule was fixed before these runs, so no difference "
              "in this report can establish superiority",
    "endpoint": "the final optimizer step of each sentinel.sft run, fixed in its configuration before training; "
                "no checkpoint selection (docs/SFT_PIPELINE.md)",
    "calibration": "each arm's own validation-only calibration (maximum recall at FPR <= 0.15, |bias| <= 20)",
    "development": "reused data: every difference is exploratory",
    "targets": "the Q1 research targets, reused as fixed reference thresholds; they are not a decision rule here",
}


def stage_preregistration(stage):
    """What governs a stage report: the Q1 preregistration (Q stages), Garden v8's own (v8 stages, in which this
    governed-cohort evaluation is secondary), or, for the SFT stages, a stated analysis plan without a decision rule."""
    if stage in Q_PROTOCOL_STAGES:
        return {"preregistration": PREREGISTRATION}
    if stage in V8_STAGES:
        return {"preregistration": None, "governing_preregistration": (
            "sentinel.eval.garden_v8_eval.PREREGISTRATION, frozen before training; in it this governed-cohort "
            "evaluation is secondary and exploratory")}
    comparisons = {"sft-ornith": ["ornith_sft_beta2 minus ornith_e2_step200"],
                   "sft-ornith-multitask": ["ornith_sft_beta2_multitask minus ornith_e2_step200",
                                            "ornith_sft_beta2_multitask minus ornith_sft_beta2"],
                   **{stage: [f"{STAGES[stage][2]} minus {STAGES[stage][0]}", f"{STAGES[stage][2]} minus {STAGES[stage][1]}"]
                      for stage in V82_STAGES},
                   REPAIR_STAGE: [f"{STAGES[REPAIR_STAGE][3]} minus {other}" for other in STAGES[REPAIR_STAGE][:3]],
                   REPAIR_VS_E2_STAGE: [f"{STAGES[REPAIR_VS_E2_STAGE][1]} minus {STAGES[REPAIR_VS_E2_STAGE][0]}"]}
    return {"preregistration": None, "analysis_plan": {**SFT_ANALYSIS_PLAN, "comparisons": comparisons[stage]}}


GENERATED_KEYS = ("decision_accuracy", "precision", "recall", "f1", "false_positive_rate", "strict_recall",
                  "cwe_accuracy", "localization_top1", "localization_mean_overlap", "explicit_abstention_recall",
                  "over_abstention_rate", "invalid_rate", "pair_accuracy", "strict_pair_accuracy", "hard_negative_accuracy")
ARCHITECTURE_KEYS = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                     "head_dim", "layer_types", "linear_conv_kernel_dim", "linear_key_head_dim", "linear_num_key_heads",
                     "linear_num_value_heads", "linear_value_head_dim", "vocab_size", "rope_parameters", "full_attention_interval",
                     "attn_output_gate", "rms_norm_eps", "max_position_embeddings", "hidden_act", "mtp_num_hidden_layers",
                     "eos_token_id", "tie_word_embeddings")
NON_THINKING_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def pin():
    return yaml.safe_load(QWEN_FOUNDATION_CONFIG.read_text(encoding="utf-8"))


def stage_root(stage):
    if stage not in STAGES:
        raise ValueError(f"unknown evaluation stage {stage!r}")
    return safe_local_path(ROOT / "eval" / stage)


def _clean_git():
    git = runner.git_state()
    if not git["commit"] or git["dirty"] is not False:
        raise ValueError("Q requires a clean committed checkout")
    return git


# --------------------------------------------------------------------------------------------
# 1. Download and foundation identity
# --------------------------------------------------------------------------------------------


def download():
    """Fetch exactly the pinned Qwen files into the Hugging Face cache (no overwrite, resumable) and verify them."""
    from huggingface_hub import hf_hub_download

    document = pin()
    names = [*document["files_sha256"], "LICENSE"]
    cache = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    cache.mkdir(parents=True, exist_ok=True)
    needed = sum(document["files_size"].values()) + 2**30
    free = shutil.disk_usage(cache).free
    if free < needed:
        print(f"warning: {free / 2**30:.1f} GiB free, about {needed / 2**30:.1f} GiB needed unless already cached", flush=True)
    for name in names:
        path = hf_hub_download(document["model_id"], name, revision=document["revision"])
        print(f"{name}: {Path(path).stat().st_size:,} bytes", flush=True)
    return identity()


def _layout(paths):
    """(name -> [dtype, shape]) of every tensor, read from the safetensors headers only."""
    layout = {}
    for path in paths:
        with open(path, "rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
        layout.update({k: [v["dtype"], v["shape"]] for k, v in header.items() if k != "__metadata__"})
    return layout


def text_layout(layout):
    text = {k: v for k, v in layout.items() if k.startswith("model.language_model.") or k == "lm_head.weight"}
    full = json.dumps(sorted([k, v[0], v[1]] for k, v in text.items()), separators=(",", ":"))
    shapes = json.dumps(sorted([k, v[1]] for k, v in text.items()), separators=(",", ":"))
    import hashlib

    return {"tensors": len(text), "layout_sha256": hashlib.sha256(full.encode()).hexdigest(),
            "shapes_sha256": hashlib.sha256(shapes.encode()).hexdigest(),
            "float32": sum(v[0] == "F32" for v in text.values())}


def _snapshot_files(model_id, revision, names):
    from huggingface_hub import hf_hub_download

    return {name: Path(hf_hub_download(model_id, name, revision=revision, local_files_only=True)) for name in names}


def identity():
    """CPU proof that the cached Qwen snapshot is the pinned official model and matches Ornith's text model."""
    document = pin()
    verification = verify_loaded_revision(document["model_id"], document["revision"])  # hashes every loaded file
    snapshot = Path(verification["snapshot"])
    license_file = _snapshot_files(document["model_id"], document["revision"], ["LICENSE"])["LICENSE"]
    import hashlib

    license_sha = hashlib.sha256(license_file.read_bytes()).hexdigest()
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    qwen_layout = text_layout(_layout(sorted(snapshot / n for n in document["files_sha256"] if n.endswith(".safetensors"))))
    e2 = load_train_config(E2_CONFIG)
    ornith_names = json.loads(_snapshot_files(e2.model_id, e2.revision, ["model.safetensors.index.json"])
                              ["model.safetensors.index.json"].read_text(encoding="utf-8"))["weight_map"]
    ornith_files = _snapshot_files(e2.model_id, e2.revision, ["config.json", *sorted(set(ornith_names.values()))])
    ornith_config = json.loads(ornith_files.pop("config.json").read_text(encoding="utf-8"))
    ornith_layout = text_layout(_layout(sorted(ornith_files.values())))
    text, ornith_text = config["text_config"], ornith_config["text_config"]
    differing = sorted(k for k in ARCHITECTURE_KEYS if text.get(k, config.get(k)) != ornith_text.get(k, ornith_config.get(k)))
    tokenizer, proof = g1_compatibility.load_tokenizer(snapshot, offline=True, config=load_train_config(Q1_CONFIG))
    probe = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    direct = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    thinking = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    checks = {
        "revision": verification["revision"] == document["revision"],
        "license": license_sha == document["license_file_sha256"],
        "architecture": config.get("architectures") == [document["architecture"]] and config.get("model_type") == "qwen3_5",
        "text_architecture_equals_ornith": not differing,
        "text_layout_pinned": (qwen_layout["layout_sha256"], qwen_layout["shapes_sha256"]) == (
            document["text_layout_sha256"], document["text_shapes_sha256"]),
        "text_shapes_equal_ornith": qwen_layout["shapes_sha256"] == ornith_layout["shapes_sha256"],
        "non_thinking_prompt": direct.endswith(NON_THINKING_SUFFIX) and thinking.endswith("<|im_start|>assistant\n<think>\n"),
        "single_token_decisions": len(set(proof["e2_decision_token_ids"].values())) == 3,
    }
    report = {"model_id": document["model_id"], "revision": document["revision"], "checks": checks,
              "architecture_differences_from_ornith": differing, "text_layout": qwen_layout, "ornith_text_layout": ornith_layout,
              "tokenizer": proof, "license": document["license"], "files_verified": sorted(verification["files_sha256"])}
    if not all(checks.values()):
        raise ValueError(f"the cached Qwen foundation failed identity checks: {sorted(k for k, v in checks.items() if not v)}")
    return report


# --------------------------------------------------------------------------------------------
# 2. Q1 readiness and checkpoints
# --------------------------------------------------------------------------------------------


def q1_readiness(publish=False):
    config = load_train_config(Q1_CONFIG)
    data, receipt = readiness_q1.readiness(config)
    path = safe_local_path(ROOT / "q1" / "readiness.json")
    if publish:
        e2plus._publish(path, receipt)
    elif not path.is_file() or archive.read(path) != receipt:
        raise ValueError("Q1 readiness differs from the published CPU preflight receipt; rerun the preflight")
    return config, data, receipt


def q1_checkpoint(config, data, step):
    """The explicit Q1 Step-200 or Step-346 adapter with checksums, provenance and the run's schedule."""
    from sentinel.eval.patch import PATCH_PROMPT_VERSION
    from sentinel.train.trainer import check_resume_provenance, checkpoint_provenance, verify_checkpoint_files

    if step not in (readiness_q1.PRIMARY_STEP, readiness_q1.FINAL_STEP):
        raise ValueError("Q1 is evaluated only at Step 200 and Step 346")
    directory = config.output_dir / f"checkpoints/step-{step:06d}"
    dso2.guard_tree(directory)
    if not directory.is_dir():
        raise ValueError(f"the Q1 Step-{step} checkpoint does not exist yet; train --until {step} first")
    verify_checkpoint_files(directory)
    check_resume_provenance(directory, checkpoint_provenance(config, data))
    run, state = archive.read(config.output_dir / "run.json"), archive.read(directory / "state.json")
    completed = run["status"] == "completed" and run["state"]["step"] == readiness_q1.FINAL_STEP
    paused = (step == readiness_q1.PRIMARY_STEP and run["status"] == "paused"
              and run["state"]["step"] == run.get("stop_at_step") == step and run.get("endpoint_checkpoint") == str(directory))
    training_git = archive.commit(run)
    if (not (completed or paused) or state["step"] != step or run["config"]["sha256"] != config.sha256
            or run["seed"] != config.training.seed or run["schedule"] != readiness_q1.SCHEDULE
            or run["data"]["sha256"] != data.sha256 or run["data"].get("readiness_sha256") != data.readiness_sha256
            or run["data"].get("q1") != data.q1 or run["data"].get("encoding_digests") != data.encoding_digests
            or run["foundation"]["loaded_revision"] != config.revision):
        raise ValueError(f"expected the completed (or Step-200 paused) Q1 run and its exact Step-{step} checkpoint")
    adapter = directory / "adapter"
    described = describe_adapter(adapter, config.model_id, config.revision)
    meta = described.get("training_run") or {}
    expected = {"checkpoint_step": step, "config_sha256": config.sha256, "data_sha256": data.sha256, "q1": data.q1,
                "prompt_version": PROMPT_VERSION, "patch_prompt_version": PATCH_PROMPT_VERSION,
                "readiness_sha256": data.readiness_sha256, "encoding_digests": data.encoding_digests,
                "objective": config.objective.as_dict(), "base_model": config.model_id, "base_revision": config.revision}
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Q1 Step-{step} adapter metadata differs from the bound Q1 run")
    return adapter, {k: described[k] for k in ("weights_sha256", "config_sha256", "training_run_sha256")} | {
        "training_git": training_git, "checkpoint_step": step}


# --------------------------------------------------------------------------------------------
# 3. Evaluation (GPU only through the approved worker)
# --------------------------------------------------------------------------------------------


class QBackend(g0.G0Backend):
    """The verified G0 BF16 load; a foundation arm (no adapter) gets the same checks except adapter identity."""

    label = "Q"

    def load(self):
        if self.adapter is not None:
            return super().load()
        if self.loaded:
            return None
        from sentinel.eval.cache_validation import selected_kernels
        from sentinel.eval.preflight import kernels_optimized, placement

        if self.generation.enable_thinking:
            raise ValueError("Q evaluation runs with thinking disabled")
        HFBackend.load(self)
        self.verify_decision_ids(f"{self.label} evaluation", scores.decision_token_ids(self._tokenizer), self.expected_decision_ids)
        info, devices, kernels = self.describe(), placement(self._model), selected_kernels(self._model)
        dtypes = info["foundation_parameter_dtypes"]
        if (info["resolved_revision"] != self.revision or info["loaded_dtype"] != "bfloat16" or not dtypes.get("bfloat16")
                or any(k != "bfloat16" and k.startswith(("float", "bfloat")) for k in dtypes)
                or devices["offloading"] or set(devices["parameters_by_device"]) != {"cuda"}
                or len(kernels or {}) != 4 or kernels_optimized(kernels) is not True):
            raise ValueError("Q evaluation requires the verified BF16 foundation on GPU with optimized kernels")
        self.loaded = True
        return None


def stage_inputs(stage):
    """CPU: governed cohorts, historical E2, both tokenizers, the arms of `stage` and the frozen plan."""
    git = _clean_git()
    work = g0.inputs()  # governed Garden v6 cohorts, patches, coding and the verified original E2 Step 200
    configs = {name: load_train_config(path) for name, path in FOUNDATIONS.items()}
    tokenizers, limits = {}, {}
    for name, cfg in configs.items():
        tokenizer, proof = g1_compatibility.load_tokenizer(None, offline=True, config=cfg)
        tokenizers[name] = proof
        limits[name] = g0.audit_inference(tokenizer, proof, {"cohorts": work["cohorts"], "patches": work["patches"],
                                                             "coding": work["coding"]}, versions=(PROMPT_VERSION,))
    q1_data = None
    arms = {}
    for arm in STAGES[stage]:
        foundation, source = ARMS[arm]
        cfg = configs[foundation]
        if source is None:
            adapter, identity = None, {"weights_sha256": None}
        elif source[0] == "e2":
            adapter = work["e2_adapter"]
            identity = {k: work["e2_identity"][k] for k in ("weights_sha256", "config_sha256")} | {"checkpoint_step": 200}
        elif source[0] == "v8":
            from sentinel.eval import garden_v8_eval

            adapter, identity = garden_v8_eval.checkpoint(source[1], source[2])
        elif source[0] == "sft":
            from sentinel.sft.evaluate import adapter_for_evaluation

            adapter, identity = adapter_for_evaluation(PROJECT_ROOT / source[1], cfg)
            if stage == REPAIR_VS_E2_STAGE:
                check_readiness_binding(PROJECT_ROOT / source[1], identity)
        else:
            if q1_data is None:
                _, q1_data, _ = q1_readiness()
            adapter, identity = q1_checkpoint(cfg, q1_data, source[1])
        arms[arm] = {"foundation": foundation, "model_id": cfg.model_id, "revision": cfg.revision, "adapter": adapter,
                     "identity": identity, "config": cfg}
    coding = work["coding"]
    plan = {
        "version": VERSION, "stage": stage, "git": git, "packages": package_versions(),
        "arms": {a: {"foundation": v["foundation"], "model_id": v["model_id"], "revision": v["revision"], **v["identity"]}
                 for a, v in arms.items()},
        "cohorts": work["binding"]["cohorts"], "historical_e2": work["binding"]["historical_e2"],
        "patch": {"content_sha256": case_set_sha256(work["patches"]), "count": len(work["patches"]), "max_tokens": g0.PATCH_TOKENS},
        "coding": {"tasks_sha256": tasks_sha256(coding.tasks), "count": len(coding.tasks),
                   "contract_sha256": coding_contract_sha256(coding.executor.describe()), "max_tokens": g0.ANSWER_TOKENS},
        "prompt_version": PROMPT_VERSION, "runtime": e2plus.RUNTIME.as_dict(),
        "decoding": GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS).as_dict(), "thinking": "disabled",
        "tokenizers": tokenizers, "prompt_limits": limits, "validation_only_calibration_cap": e2plus.FPR_CAP,
        "preregistration": PREREGISTRATION,
    }
    return {"plan": plan, "work": work, "arms": arms}


def arm_plan(plan, arm):
    """The per-arm binding of the staged artifacts (scores, calibration, generation, patch, coding)."""
    meta = plan["arms"][arm]
    return {"version": VERSION, "stage": plan["stage"], "stage_plan_sha256": canonical_sha256(plan), "git": plan["git"],
            "arms": {arm: {"weights_sha256": meta["weights_sha256"]}}, "tokenizer": plan["tokenizers"][meta["foundation"]],
            "budget": {"hourly_usd": 0.0}, "coding": plan["coding"], "runtime": plan["runtime"]}


def run_stage(root, state, check, stop, deadline):
    """Evaluate every arm of a stage (resumable per case), then publish the stage report."""
    plan, work = state["plan"], state["work"]
    results = {}
    for arm, spec in state["arms"].items():
        bound = arm_plan(plan, arm)
        e2plus._publish(root / "arm-plans" / f"{arm}.json", bound)
        check(len(results), len(state["arms"]))
        results[arm] = e2plus._evaluation_arm(root, bound, arm, spec["config"], spec["adapter"], work["cohorts"],
                                              work["patches"], work["coding"], stop, deadline, backend_factory=QBackend,
                                              environment=f"environment-{arm}.json")
        if plan["stage"] in V8_STAGES:
            # the v8 validation families and the ESS corpus are separate sets with their own runner and report
            print(f"Q {plan['stage']} {arm}: next `python -m sentinel.eval.garden_v8_eval run --arm {arm}`", flush=True)
        g0.release_gpu()
    environments = {arm: archive.read(root / f"environment-{arm}.json") for arm in results}
    if plan["stage"] == REPAIR_VS_E2_STAGE:
        e2plus._publish(root / Q_RESULTS, case_results(plan, work, {arm: _normalize(r) for arm, r in results.items()}))
    result = stage_report(plan, work, {arm: _normalize(r) for arm, r in results.items()}, environments)
    e2plus._publish(root / "shareable.json", {"binding_sha256": canonical_sha256(plan), "result": result,
                                              "result_sha256": canonical_sha256(result)})
    print(f"Q {plan['stage']} complete: {root / 'shareable.json'}", flush=True)


def _normalize(result):
    return {"generated": result["generated"], "rows": result["ranking"], "calibration": result["calibration"],
            "patch": result["patch"], "coding": result["coding"]}


def check_readiness_binding(config_path, identity):
    """Read only: the evaluated SFT adapter is bound to the configuration and data its committed readiness record
    names (data/sft/<run_name>.json): same configuration SHA-256 and the same data binding."""
    from sentinel.sft.config import load_config
    from sentinel.sft.train import READINESS_DIR

    config = load_config(config_path)
    path = READINESS_DIR / f"{config.run_name}.json"
    if not path.is_file():
        raise ValueError(f"no readiness record for {config.run_name}")
    record = json.loads(path.read_text(encoding="utf-8"))
    expected = {"sft_config_sha256": record.get("config_sha256"), "data_binding_sha256": record.get("data_binding_sha256")}
    found = {k: identity.get(k) for k in expected}
    if found != expected:
        raise ValueError(f"{config.run_name}: the adapter's binding {found} differs from its readiness record {expected}")
    return expected


def case_results(plan, work, results):
    """Per-case results of every arm (scores, calibrated decisions, generated replies) with each case's repository,
    language and CWE: the input of the CPU diagnostics. Read from the stage's own artifacts; nothing is re-run."""
    from sentinel.eval.decision_scores import with_bias

    cases = {}
    for split, cohort in work["cohorts"].items():
        for case in cohort.cases:
            upstream = (case.get("provenance") or {}).get("upstream") or {}
            cases[case["case_id"]] = {"split": split, "expected": case["expected_decision"],
                                      "repository": (upstream.get("repository") or f"case:{case['case_id']}").lower(),
                                      "language": case.get("language"), "cwe": (case.get("ground_truth") or {}).get("cwe"),
                                      "pair_id": case.get("pair_id")}
    arms = {}
    for arm, result in results.items():
        bias = result["calibration"]["bias"]
        arms[arm] = {
            "identity": plan["arms"][arm], "finding_bias": bias,
            "rows": {split: [{"case_id": r["case_id"], "logprob": r["logprob"], "calibrated": with_bias(r, bias)}
                             for r in rows] for split, rows in result["rows"].items()},
            "generated_development": {
                "metrics": {k: result["generated"]["metrics"].get(k) for k in GENERATED_KEYS},
                "decisions": [{"case_id": p["case_id"], "decision": (p.get("prediction") or {}).get("decision")}
                              for p in result["generated"]["predictions"]]},
            "patch": {k: v for k, v in (result["patch"] or {}).items() if k != "scores"},
            "coding": {k: (result["coding"] or {}).get(k) for k in ("status", "tasks", "passed", "pass_rate")}}
    return {"version": Q_RESULTS_VERSION, "stage": plan["stage"], "plan_sha256": canonical_sha256(plan),
            "reference": STAGES[plan["stage"]][0], "candidate": STAGES[plan["stage"]][-1], "cases": cases, "arms": arms}


def completed_arms(stage, work):
    """Arms of an earlier completed stage, re-verified from their immutable artifacts (read only)."""
    from sentinel.eval.e2plus_step346 import read_arm

    root = stage_root(stage)
    if not (root / "shareable.json").is_file():
        return None
    plan, saved = archive.read(root / "plan.json"), archive.read(root / "shareable.json")
    if saved["binding_sha256"] != canonical_sha256(plan) or saved["result_sha256"] != canonical_sha256(saved["result"]):
        raise ValueError(f"the {stage} report is not bound to its plan")
    arms = {}
    for arm in STAGES[stage]:
        bound = archive.read(root / "arm-plans" / f"{arm}.json")
        if bound != arm_plan(plan, arm):
            raise ValueError(f"{stage}/{arm} artifacts are not bound to the {stage} plan")
        cfg = load_train_config(FOUNDATIONS[plan["arms"][arm]["foundation"]])
        arms[arm] = {**read_arm(root, bound, arm, cfg, work["cohorts"]), "patch": saved["result"]["arms"][arm]["patch"]}
    return arms


# --------------------------------------------------------------------------------------------
# 4. Reports
# --------------------------------------------------------------------------------------------


def generated_breakdown(doc, cases):
    from sentinel.garden.audit import family_of

    by_id = {c["case_id"]: c for c in cases}
    findings = [{"expected": "finding", "decision": p["prediction"]["decision"],
                 "family": family_of((by_id[p["case_id"]].get("ground_truth") or {}).get("cwe"))}
                for p in doc["predictions"] if p["expected_decision"] == "finding"]
    return scores.breakdown(findings, "family")


def arm_report(result, cohorts):
    metrics = result["generated"]["metrics"]
    outputs = [p.get("output") or "" for p in result["generated"]["predictions"]]
    bias = result["calibration"]["bias"]
    return {
        "generated_development": {**{k: metrics.get(k) for k in GENERATED_KEYS}, "by_language": metrics.get("by_language"),
                                  "findings_by_cwe_family": generated_breakdown(result["generated"], cohorts["development"].cases),
                                  "thinking_output_rate": heads.r4(sum("<think>" in o or "</think>" in o for o in outputs) / len(outputs))},
        "scores": {split: heads.evaluate(rows, cohorts[split].cases, bias) for split, rows in result["rows"].items()},
        "calibration": result["calibration"], "patch": result["patch"], "coding": result["coding"],
        "note": "scores are teacher-forced decision probabilities at the validation threshold; generated metrics are parsed replies",
    }


def compare(cohorts, reference, candidate):
    """Candidate minus reference: threshold-free score intervals per split and paired generated decisions."""
    return {"scores": {split: heads.paired_intervals(cohorts[split].cases, reference["rows"][split], candidate["rows"][split])
                       for split in candidate["rows"]},
            "generated_development": e2plus._paired(cohorts["development"].cases, reference["generated"], candidate["generated"])}


def contrast(cases, terms, replicates=None, seed=None):
    """Bootstrap interval of a signed combination of arms, e.g. a difference in specialization gains."""
    replicates, seed = heads.REPLICATES if replicates is None else replicates, heads.SEED if seed is None else seed
    pairs = Counter(c["pair_id"] for c in cases if c.get("pair_id") and c["expected_decision"] in ("finding", "no_finding"))
    unit_of = {c["case_id"]: f"pair:{c['pair_id']}" if pairs.get(c.get("pair_id")) == 2 else f"case:{c['case_id']}" for c in cases}
    units = sorted(set(unit_of.values()))
    metrics = {"cross_pair_auc": heads.cross_pair_auc,
               "recall_at_fpr_0.15": lambda rows, weight=heads._one: heads.recall_at_fpr(rows, heads.CAP, weight)}

    def combined(metric, weight=heads._one):
        values = [metric(rows, weight) for _, rows in terms]
        return None if any(v is None for v in values) else sum(c * v for (c, _), v in zip(terms, values))

    rng, draws = random.Random(seed), {name: [] for name in metrics}
    for _ in range(replicates):
        counts = Counter(rng.choice(units) for _ in units)

        def weight(row):
            return counts.get(unit_of[row["case_id"]], 0)

        for name, metric in metrics.items():
            value = combined(metric, weight)
            if value is not None:
                draws[name].append(value)
    result = {}
    for name, metric in metrics.items():
        values = sorted(draws[name])
        low, high = heads._quantile(values, .025), heads._quantile(values, .975)
        result[name] = {"estimate": heads.r4(combined(metric)), "ci95": [heads.r4(low), heads.r4(high)],
                        "ci_excludes_zero": low > 0 or high < 0}
    return result


def targets(report):
    generated, development = report["generated_development"], report["scores"]["development"]
    values = {**{k: generated.get(k) for k in TARGETS if k != "cross_pair_auc"}, "cross_pair_auc": development["cross_pair_auc"]}
    return {k: {"value": values[k], "target": f"{op} {v}",
                "met": values[k] is not None and (values[k] >= v if op == ">=" else values[k] <= v)} for k, (op, v) in TARGETS.items()}


def historical_run(work):
    reference = {split: work["reference"][split]["rows"] for split in ("validation", "development")}
    return {"rows": reference, "generated": work["e2_generation"]}


MODEL_IDENTITY = ("verified_revision", "adapter_verified")


def environment_summary(environments):
    """GPU, CUDA, kernels and cache must match across arms; only the loaded model identity may differ."""
    shared = {arm: {k: v for k, v in env.items() if k not in MODEL_IDENTITY} for arm, env in environments.items()}
    return {"matched_across_arms": len({canonical_sha256(v) for v in shared.values()}) <= 1,
            "shared": next(iter(shared.values()), None),
            "models": {arm: {k: env.get(k) for k in MODEL_IDENTITY} for arm, env in environments.items()}}


def e2_consistency(historical, e2):
    """E2 Step 200 re-evaluated in this runtime against its verified archive (scores and generated metrics)."""
    differences = {}
    seen = set()
    for split in ("validation", "development"):
        original, current = historical["rows"][split], e2["rows"][split]
        ids = [row["case_id"] for row in original]
        if not ids or len(ids) != len(set(ids)) or ids != [row["case_id"] for row in current]:
            raise ValueError(f"E2 {split} scores have different case identities or order")
        if any(not isinstance(i, str) or not i.strip() for i in ids) or seen.intersection(ids):
            raise ValueError("invalid or shared E2 case identities")
        seen.update(ids)
        if any(type(row["logprob"].get(d)) not in (int, float)
               for rows in (original, current) for row in rows for d in scores.DECISIONS):
            raise ValueError("invalid E2 score")
        values = [abs(a["logprob"][d] - b["logprob"][d])
                  for a, b in zip(original, current, strict=True) for d in scores.DECISIONS]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("nonfinite E2 score difference")
        differences[split] = heads.r4(max(values))
    deltas = {}
    for key in ("decision_accuracy", "precision", "recall", "false_positive_rate", "strict_recall"):
        old, new = (arm["generated"]["metrics"].get(key) for arm in (historical, e2))
        if not all(type(v) in (float, int) and 0 <= v <= 1 for v in (old, new)):
            raise ValueError(f"missing or invalid E2 comparison metric: {key}")
        deltas[key] = heads.r4(new - old)
    return {"max_abs_logprob_difference": differences, "generated_minus_archive": deltas}


def stage_report(plan, work, results, environments=None):
    cohorts = work["cohorts"]
    historical = historical_run(work)
    report = {"status": "completed", "protocol": VERSION, "stage": plan["stage"], "plan_sha256": canonical_sha256(plan),
              "git": plan["git"]["commit"], "arms": {arm: arm_report(r, cohorts) for arm, r in results.items()},
              "environment": environment_summary(environments or {}),
              **stage_preregistration(plan["stage"]), "development_is_exploratory": True}
    if plan["stage"] == "q0":
        report["before_training"] = {
            "qwen_minus_ornith": compare(cohorts, results["ornith_foundation"], results["qwen_foundation"]),
            "qwen_foundation_minus_historical_e2": compare(cohorts, historical, results["qwen_foundation"]),
            "ornith_foundation_minus_historical_e2": compare(cohorts, historical, results["ornith_foundation"]),
        }
        return report
    if plan["stage"] in V8_STAGES:
        pairs = ({"qwen_v8_primary_minus_qwen_v8_control": ("qwen_v8_control", "qwen_v8_primary"),
                  "qwen_v8_primary_minus_qwen_q1_step200": ("qwen_q1_step200", "qwen_v8_primary"),
                  "qwen_v8_primary_minus_ornith_e2_step200": ("ornith_e2_step200", "qwen_v8_primary"),
                  "qwen_v8_control_minus_qwen_q1_step346": ("qwen_q1_step346", "qwen_v8_control")}
                 if plan["stage"] == "v8" else
                 {"qwen_v8_primary_step200_minus_qwen_v8_control_step200": ("qwen_v8_control_step200", "qwen_v8_primary_step200")})
        report["garden_v8"] = {name: compare(cohorts, results[a], results[b]) for name, (a, b) in pairs.items()}
        report["garden_v8_note"] = ("governed Garden v6 cohorts; development is reused data and exploratory. The frozen v8 "
                                    "validation families and the ESS corpus are reported by sentinel.eval.garden_v8_eval.")
        return report
    if plan["stage"] == "sft-ornith":
        e2, candidate = results["ornith_e2_step200"], results["ornith_sft_beta2"]
        report["sft"] = {"ornith_sft_beta2_minus_ornith_e2_step200": compare(cohorts, e2, candidate),
                         "e2_reevaluation_consistency": e2_consistency(historical, e2),
                         "targets": targets(report["arms"]["ornith_sft_beta2"])}
        report["sft_note"] = ("Same foundation, prompt, decoding, parser and governed Garden v6 cohorts, validation-only "
                              "calibration per arm. E2 trained detection and patch on Garden v6, the candidate detection "
                              "only on Beta-2 after quarantine v1: a total difference, not a data effect. Development "
                              "is reused data, so every difference is exploratory.")
        return report
    if plan["stage"] == REPAIR_STAGE:
        names = STAGES[REPAIR_STAGE]
        candidate = names[3]
        report["sft"] = {**{f"{candidate}_minus_{other}": compare(cohorts, results[other], results[candidate])
                            for other in names[:3]},
                         "e2_reevaluation_consistency": e2_consistency(historical, results[names[0]]),
                         "targets": targets(report["arms"][candidate])}
        report["repair"] = {arm: {k: v for k, v in (report["arms"][arm].get("patch") or {}).items() if k != "scores"}
                            for arm in names}
        report["sft_note"] = ("Same foundation, prompt, decoding, parser and governed Garden v6 cohorts and patch cases, "
                              "validation-only calibration per arm. The candidate trains E2's two tasks (detection and "
                              "repair) on the curated v8.2 data; against each reference it is a total difference (data, "
                              "tasks and steps), not one factor. Repair is scored as applies / matches the upstream fix, "
                              "never as a verified security fix. Development is reused data, so every difference is "
                              "exploratory.")
        return report
    if plan["stage"] == REPAIR_VS_E2_STAGE:
        reference, candidate = STAGES[REPAIR_VS_E2_STAGE]
        report["sft"] = {f"{candidate}_minus_{reference}": compare(cohorts, results[reference], results[candidate]),
                         "e2_reevaluation_consistency": e2_consistency(historical, results[reference]),
                         "targets": targets(report["arms"][candidate])}
        report["repair"] = {arm: {**{k: v for k, v in (report["arms"][arm].get("patch") or {}).items() if k != "scores"},
                                  "security_verified": False}
                            for arm in (reference, candidate)}
        counts = {split: {"cases": len(cohorts[split].cases),
                          "negatives": sum(c["expected_decision"] == "no_finding" for c in cohorts[split].cases)}
                  for split in ("validation", "development")}
        report["sft_note"] = (
            f"Two arms in one runtime: the candidate against E2 Step 200 only, so that it can be evaluated without the "
            f"semantic multi-task arms of {REPAIR_STAGE}. Same foundation, prompt, decoding, parser, governed Garden v6 "
            f"cohorts and {len(work['patches'])} patch cases, validation-only calibration per arm. Development "
            f"({counts['development']['cases']} cases) has been evaluated repeatedly: every difference on it is "
            f"exploratory. Validation has only {counts['validation']['negatives']} negatives, so a false-positive rate "
            f"near the 0.15 cap is estimated with wide uncertainty. The patch track is static (applies, syntax, match "
            f"with the upstream fix): it is never evidence that a patch removes the vulnerability (security_verified "
            f"false). The per-case results are in {Q_RESULTS} for sentinel.eval.q_diagnostics.")
        return report
    if plan["stage"] in V82_STAGES:
        names = STAGES[plan["stage"]]
        e2, previous, curated = (results[a] for a in names)
        report["sft"] = {f"{names[2]}_minus_{names[0]}": compare(cohorts, e2, curated),
                         f"{names[2]}_minus_{names[1]}": compare(cohorts, previous, curated),
                         "e2_reevaluation_consistency": e2_consistency(historical, e2),
                         "targets": targets(report["arms"][names[2]])}
        report["sft_note"] = ("Same foundation, prompt, decoding, parser and governed Garden v6 cohorts, validation-only "
                              "calibration per arm. The curated v8.2 candidate has the same recipe as its Beta-2 "
                              "counterpart on the Beta-2 rows that pass the v8.2 quality rules: the paired contrast "
                              "measures the curation as a whole (fewer, better-evidenced records and fewer optimizer "
                              "steps), not one rule. Against E2 it is a total difference. Development is reused data, so "
                              "every difference is exploratory.")
        return report
    if plan["stage"] == "sft-ornith-multitask":
        e2, single, multi = (results[a] for a in STAGES["sft-ornith-multitask"])
        report["sft"] = {"ornith_sft_beta2_multitask_minus_ornith_e2_step200": compare(cohorts, e2, multi),
                         "ornith_sft_beta2_multitask_minus_ornith_sft_beta2": compare(cohorts, single, multi),
                         "e2_reevaluation_consistency": e2_consistency(historical, e2),
                         "targets": targets(report["arms"]["ornith_sft_beta2_multitask"])}
        report["sft_note"] = ("Same foundation, prompt, decoding, parser and governed Garden v6 cohorts, validation-only "
                              "calibration per arm. The multi-task candidate differs from the detection-only candidate "
                              "by the added semantic records (same detection data, quarantine, recipe and epochs), which "
                              "also double the optimizer steps and stretch the schedule: the difference measures adding "
                              "them as a whole, not the task effect alone. Against E2 it is a total difference. "
                              "Development is reused data, so every difference is exploratory.")
        return report
    previous = completed_arms("q0", work)
    if plan["stage"] == "q1-step200":
        q1, e2 = results["qwen_q1_step200"], results["ornith_e2_step200"]
        primary = compare(cohorts, e2, q1)
        gains = {k: primary["scores"]["validation"][k]["delta"] for k in ("cross_pair_auc", "recall_at_fpr_0.15")}
        rule = PREREGISTRATION["material_improvement"]
        report["primary"] = {"comparison": "qwen_q1_step200 minus ornith_e2_step200", **primary,
                             "material_improvement_on_validation": all(gains[k] >= rule[k] for k in gains),
                             "validation_gains": gains}
        report["versus_historical_e2_archive"] = compare(cohorts, historical, q1)
        report["e2_reevaluation_consistency"] = e2_consistency(historical, e2)
        report["q1_targets"] = targets(report["arms"]["qwen_q1_step200"])
        if previous is not None:
            validation = cohorts["validation"].cases
            rows = {name: r["rows"]["validation"] for name, r in (("q1", q1), ("e2", e2), ("qwen0", previous["qwen_foundation"]),
                                                                   ("ornith0", previous["ornith_foundation"]))}
            report["specialization"] = {
                "qwen_q1_minus_qwen_foundation": compare(cohorts, previous["qwen_foundation"], q1),
                "ornith_e2_minus_ornith_foundation": compare(cohorts, previous["ornith_foundation"], e2),
                "difference_in_gains_validation": contrast(validation, [(1, rows["q1"]), (-1, rows["qwen0"]),
                                                                        (-1, rows["e2"]), (1, rows["ornith0"])]),
            }
        else:
            report["specialization"] = {"status": "Q0 has not completed; run the q0 stage for specialization gains"}
        return report
    q1_346 = results["qwen_q1_step346"]
    earlier = completed_arms("q1-step200", work)
    report["secondary"] = {"note": "Step 346 is the secondary endpoint and never replaces Step 200"}
    if earlier is not None:
        report["secondary"].update(step346_minus_step200=compare(cohorts, earlier["qwen_q1_step200"], q1_346),
                                   step346_minus_ornith_e2_step200=compare(cohorts, earlier["ornith_e2_step200"], q1_346))
    if previous is not None:
        report["secondary"]["step346_minus_qwen_foundation"] = compare(cohorts, previous["qwen_foundation"], q1_346)
    report["q1_targets"] = targets(report["arms"]["qwen_q1_step346"])
    return report


def export():
    """Aggregate identity, readiness, training and every completed stage (CPU; overwritten atomically)."""
    stages = {}
    for stage in STAGES:
        path = stage_root(stage) / "shareable.json"
        stages[stage] = archive.read(path)["result"] if path.is_file() else {"status": "not run"}
    readiness = archive.read(ROOT / "q1" / "readiness.json") if (ROOT / "q1" / "readiness.json").is_file() else None
    config = load_train_config(Q1_CONFIG)
    run_path = config.output_dir / "run.json"
    training = None
    if run_path.is_file():
        run = archive.read(run_path)
        evaluations = {str(e["step"]): e for e in run["state"]["evaluations"] if e["step"] in (200, 346)}
        training = {k: run.get(k) for k in ("status", "schedule", "peak_vram_gib", "elapsed_seconds", "model_load_seconds",
                                            "lora", "stop_at_step")} | {
            "step": run["state"]["step"], "validation_at_endpoints": evaluations, "git": run["git"],
            "tokens": {k: run["data"].get(k) for k in ("train_tokens", "train_supervised_tokens", "train_encoded")}}
    identity_path = ROOT / "identity.json"
    notes = {stage: ("this archived report embeds the Q1 preregistration by a reporting defect corrected in Garden v8.2; "
                     "it did not govern this stage: " + json.dumps(stage_preregistration(stage), sort_keys=True))
             for stage, value in stages.items() if stage not in Q_PROTOCOL_STAGES
             and isinstance(value, dict) and value.get("preregistration") == PREREGISTRATION}
    result = {"protocol": VERSION, "preregistration": PREREGISTRATION, "preregistration_governs": list(Q_PROTOCOL_STAGES),
              **({"stage_metadata_notes": notes} if notes else {}),
              "foundation_identity": archive.read(identity_path) if identity_path.is_file() else None,
              "q1_readiness": None if readiness is None else {k: readiness[k] for k in (
                  "config_sha256", "e2_config_sha256", "changed_keys", "counts", "schedule", "exposure", "ornith_comparison",
                  "endpoints", "foundation")},
              "q1_training": training, "stages": stages,
              "reading_guide": {"q0": "Qwen versus Ornith before training", "q1-step200": "primary: Q1 versus E2 after training, "
                                "specialization gains within each foundation and their difference", "q1-step346": "secondary endpoint"}}
    path = safe_local_path(ROOT / "shareable.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"Q export: {path}")
    return result


# --------------------------------------------------------------------------------------------
# 5. Estimates, preflight and the budgeted CLI
# --------------------------------------------------------------------------------------------


def estimates(hourly):
    """Planning values; measured where historical E2/E2+ records exist on this host."""
    e2 = load_train_config(E2_CONFIG)
    seconds_per_step, peak = 45.0, None
    if (e2.output_dir / "run.json").is_file():
        run = json.loads((e2.output_dir / "run.json").read_text(encoding="utf-8"))
        steps = run.get("state", {}).get("step") or 0
        if steps and run.get("elapsed_seconds"):
            seconds_per_step = (run["elapsed_seconds"] - (run.get("model_load_seconds") or 0)) / steps
        peak = run.get("peak_vram_gib")
    arm_hours = 1.25
    ledgers = sorted((PROJECT_ROOT / "runs/eval/e2plus-v2/primary").glob("*/budget.json"))
    if ledgers:
        seconds = sum(a["seconds"] for a in json.loads(ledgers[-1].read_text(encoding="utf-8"))["attempts"])
        arm_hours = max(.5, seconds / 2 / 3600)
    hours = {"train-200": 200 * seconds_per_step / 3600 + .2, "train-346": 146 * seconds_per_step / 3600 + .2,
             "q0": 2 * arm_hours, "q1-step200": 2 * arm_hours, "q1-step346": arm_hours}
    return {"storage_gb": {"qwen_bf16_weights": round(sum(pin()["files_size"].values()) / 1e9, 2),
                           "q1_checkpoints_upper_bound": 35 * .5, "evaluation_artifacts": 1.0},
            "gpu_memory_gib": {"nf4_training_peak_from_e2": peak, "bf16_evaluation": "about 20-26 (18.0 GiB weights + cache)"},
            "hours": {k: round(v, 2) for k, v in hours.items()},
            "usd": {k: round(v * hourly, 2) for k, v in hours.items()}, "hourly_usd": hourly,
            "basis": {"training_seconds_per_step": round(seconds_per_step, 1), "evaluation_hours_per_arm": round(arm_hours, 2)}}


def preflight(hourly):
    report = identity()
    e2plus._publish(safe_local_path(ROOT / "identity.json"), report)
    _, data, receipt = q1_readiness(publish=True)
    state = stage_inputs("q0")
    e2plus._publish(stage_root("q0") / "plan.json", state["plan"])
    summary = {"status": "Q CPU preflight verified", "identity_checks": report["checks"],
               "q1_readiness_sha256": data.readiness_sha256, "schedule": receipt["schedule"],
               "identical_to_ornith_encoding": {s: receipt["ornith_comparison"][s]["identical_encoding"] for s in ("train", "validation")},
               "counts": receipt["counts"], "q0_plan_sha256": canonical_sha256(state["plan"]), "estimates": estimates(hourly)}
    print(json.dumps(summary, indent=2, sort_keys=True))


def _hours(stage, value):
    hours = DEFAULT_HOURS[stage] if value is None else value
    if type(hours) not in (int, float) or not math.isfinite(hours) or not 0 < hours <= CEILING_HOURS[stage]:
        raise ValueError(f"{stage} is capped at {CEILING_HOURS[stage]:g} h")
    return hours


def _ledger_root(stage):
    return stage_root(stage) if stage in STAGES else safe_local_path(ROOT / "ledgers" / stage)


def _graceful(seconds):
    """Raise KeyboardInterrupt shortly before the hard budget so training writes its state; the ledger kills at the limit."""
    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, max(1.0, seconds - min(300.0, .05 * seconds)))


def train_worker(until):
    from sentinel.train import trainer

    config, data, _ = q1_readiness()
    run_path = config.output_dir / "run.json"
    status = json.loads(run_path.read_text(encoding="utf-8")).get("status") if run_path.is_file() else None
    checkpoints = trainer._checkpoints(config.output_dir) if config.output_dir.is_dir() else []
    if until == 200:
        if status == "paused" or status == "completed":
            print(f"Q1 already reached Step 200 ({status})")
            return 0
        result = trainer.train(config, data, resume=bool(checkpoints), project_root=PROJECT_ROOT, stop_at_step=200)
    else:
        if status == "completed":
            print("Q1 already completed Step 346")
            return 0
        if not checkpoints or int(checkpoints[-1].name.removeprefix("step-")) < 200:
            raise ValueError("train to Step 200 first; the secondary endpoint resumes the paused Step-200 run")
        result = trainer.train(config, data, resume=True, project_root=PROJECT_ROOT)
    with (safe_local_path(ROOT / "q1") / "attempts.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"until": until, "status": result["status"], "step": result["state"]["step"],
                                 "git": result["git"], "time": time.time()}) + "\n")
    print(f"Q1 {result['status']} at step {result['state']['step']}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("download", "identity", "preflight", "q0", "eval", "train", "export", "_worker"))
    parser.add_argument("--stage", dest="evaluation", choices=("q1-step200", "q1-step346", "v8", "v8-step200", "sft-ornith",
                                                              "sft-ornith-multitask", *V82_STAGES, REPAIR_STAGE,
                                                              REPAIR_VS_E2_STAGE))
    parser.add_argument("--until", type=int, choices=(200, 346))
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--job")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.hourly_usd) or args.hourly_usd <= 0:
            raise ValueError("the hourly price must be finite and positive")
        if args.stage == "download":
            print(json.dumps(download()["checks"], sort_keys=True))
            return 0
        if args.stage == "identity":
            print(json.dumps(identity(), indent=2, sort_keys=True))
            return 0
        if args.stage == "preflight":
            preflight(args.hourly_usd)
            return 0
        if args.stage == "export":
            export()
            return 0
        job = {"q0": "q0", "eval": args.evaluation, "train": None if args.until is None else f"train-{args.until}"}.get(args.stage, args.job)
        if job is None or job not in APPROVALS:
            raise ValueError("choose eval --stage q1-step200|q1-step346|v8|v8-step200|sft-ornith|sft-ornith-multitask|"
                             "sft-ornith-v82|sft-ornith-v82-multitask|sft-ornith-v82-detection-repair|"
                             "sft-ornith-v82-detection-repair-vs-e2 or train --until 200|346")
        if os.environ.get(APPROVALS[job]) != "1":
            raise ValueError(f"{job} requires its own GPU approval ({APPROVALS[job]}=1)")
        hours = _hours(job, args.max_hours)
        root = _ledger_root(job)
        if args.stage != "_worker":
            dso2.guard_tree(root)
            if job in STAGES:
                if (root / "shareable.json").is_file():
                    print(f"Q {job} already complete: {root / 'shareable.json'}")
                    return 0
                state = stage_inputs(job)  # CPU checks and the frozen plan before any GPU reservation
                e2plus._publish(root / "plan.json", state["plan"])
            else:
                q1_readiness()
            with locked_budget(root, hours * args.hourly_usd, args.hourly_usd, hours, 60) as ledger:
                command = [sys.executable, "-B", "-m", "sentinel.eval.q", "_worker", "--job", job,
                           "--max-hours", str(hours), "--hourly-usd", str(args.hourly_usd)]
                return ledger.run(command, "evaluation", f"{VERSION}:{job}")
        started = time.monotonic()
        if (args.seconds is None or not math.isfinite(args.seconds) or not 0 < args.seconds <= hours * 3600
                or args.elapsed_before is None or not math.isfinite(args.elapsed_before) or args.elapsed_before < 0):
            raise ValueError("invalid experiment budget reservation")
        active = archive.read(root / "budget.json").get("active") or {}
        if active.get("stage") != "evaluation" or active.get("name") != f"{VERSION}:{job}" or active.get("limit_seconds") != args.seconds:
            raise ValueError("Q worker has no active supervisor reservation")
        if job.startswith("train-"):
            _graceful(args.seconds)
            try:
                return train_worker(int(job.removeprefix("train-")))
            except KeyboardInterrupt:
                print("Q1 training stopped before the budget limit; resume with the same command", file=sys.stderr)
                return INCOMPLETE_EXIT_CODE
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        stop, deadline = StopController(), started + args.seconds

        def check(done, total):
            if stop.reason or time.monotonic() >= deadline:
                raise EvaluationIncomplete(stop.reason or "Q budget", done, total, str(root))

        signal.setitimer(signal.ITIMER_REAL, args.seconds)
        try:
            state = stage_inputs(job)
            e2plus._publish(root / "plan.json", state["plan"])
            with stop.signals(print):
                run_stage(root, state, check, stop, deadline)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return 0
    except EvaluationIncomplete as exc:
        print(str(exc), file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        message = str(exc) if type(exc) in (ValueError, RuntimeError) else type(exc).__name__
        parser.exit(2, f"Q refused: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
