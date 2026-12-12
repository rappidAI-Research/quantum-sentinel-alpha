"""Garden v8 evaluation workflow (docs/GARDEN_V8_QA.md, "Evaluation").

Three evaluation sets, always reported separately:

1. **Governed cohorts** (Garden v6 validation + development, patch and coding regression): the Q pipeline's
   `v8` stage (`python -m sentinel.eval.q eval --stage v8`) re-evaluates E2 Step 200, Q1 Step 200/346 and the
   v8 primary and control arms with one runtime. Reused development data: exploratory, never independent.
2. **Frozen v8 validation families** (this module): validation-bucket families of the v8 split policy, frozen
   before training (data/garden/v8/eval_families.json) and never trained on, in conditions A_isolated and
   B_context. Closest to independent, but from the same construction pipeline and seen as validation loss.
3. **ESS corpus** (sentinel.ess.ess1 with this module's v8 backends): the PatchEval pilot families excluded from
   v8 training (exact advisory and near-duplicate exclusion).

Checkpoints are fixed in advance (`PREREGISTRATION`): no selection by validation loss or by any result.
The protected holdout is never read: inputs come only from the approved v8 export's validation split and the
ESS pilot inputs. Every GPU run needs GARDEN_V8_EVAL_APPROVED=1 (and ESS1_GPU_APPROVED=1 for the ESS corpus).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT

VERSION = "garden-v8-eval-v1"
ROOT = PROJECT_ROOT / "runs" / "garden_v8" / "eval"
INPUTS = ROOT / "inputs"
LABELS = ROOT / "labels.jsonl"
MANIFEST = PROJECT_ROOT / "data" / "garden" / "v8" / "eval_inputs_manifest.json"
CONDITIONS = ("A_isolated", "B_context")
CD_CONDITIONS = ("C_context_facts", "D_oracle_context")  # ESS only (Garden v8.1 A5 diagnostic)
SALT = "gv8-eval-items-v1"
APPROVAL = "GARDEN_V8_EVAL_APPROVED"
V8_ARMS = {"qwen_v8_primary": ("primary", "final"), "qwen_v8_control": ("control", "final"),
           "qwen_v8_primary_step200": ("primary", 200), "qwen_v8_control_step200": ("control", 200)}
HISTORICAL_ARMS = ("ornith_e2_step200", "qwen_q1_step200", "qwen_q1_step346")
ARMS = HISTORICAL_ARMS + tuple(V8_ARMS)
# Garden v8.1 arms (sentinel.train.config.GARDEN_V81_CONFIGS): the final step (primary endpoint) and Step 200.
# Kept out of ARMS so the checks and reports of the completed v8 study stay exactly as they were.
V81_ARMS = {**{f"v81_{arm}": (arm, "final") for arm in (
    "d1_qwen_v8_control_s2", "d1_qwen_v81_control_s1234", "d1_qwen_v81_control_s2", "d2_ornith_v81_control_s1234",
    "d3_qwen_v81_grounded_s1234")}, **{f"v81_{arm}_step200": (arm, 200) for arm in (
    "d1_qwen_v8_control_s2", "d1_qwen_v81_control_s1234", "d1_qwen_v81_control_s2", "d2_ornith_v81_control_s1234",
    "d3_qwen_v81_grounded_s1234")}}
ALL_ARMS = ARMS + tuple(V81_ARMS)
COMPARISONS = (("qwen_v8_primary", "qwen_v8_control"), ("qwen_v8_primary", "qwen_q1_step200"),
               ("qwen_v8_primary", "ornith_e2_step200"), ("qwen_v8_control", "qwen_q1_step346"),
               ("qwen_v8_primary_step200", "qwen_v8_control_step200"), ("qwen_v8_primary_step200", "qwen_q1_step200"))
METRICS = ("cross_pair_auc", "recall_at_fpr_0.10", "matched_pair_auc", "strict_pair_ordering")
PREREGISTRATION = {
    "version": VERSION,
    "frozen_before_training": True,
    "checkpoints": {"primary_endpoint": "the final optimizer step of each v8 arm (both arms run the same steps)",
                    "secondary_endpoint": "Step 200 of each v8 arm (same optimizer steps as E2 and Q1 Step 200)",
                    "selection": "none: no checkpoint is chosen by validation loss, validation metrics or any test result"},
    "primary_comparison": "qwen_v8_primary minus qwen_v8_control at the primary endpoint",
    "primary_set": "frozen v8 validation families, condition B_context",
    "primary_metrics": ["cross_pair_auc", "recall_at_fpr_0.10"],
    "primary_source": "teacher-forced decision scores logprob(finding) - logprob(no_finding) (threshold-free)",
    "secondary": ["the same on condition A_isolated", "ESS corpus (reported separately)",
                  "governed cohorts via the Q pipeline v8 stage (development is reused and exploratory)",
                  "generated: precision, false-positive rate, strict recall, CWE accuracy, localization, abstention, "
                  "unsupported evidence identifiers", "patch-generation and coding regression (Q pipeline)"],
    "material_improvement": {"cross_pair_auc": 0.03, "recall_at_fpr_0.10": 0.08,
                             "rule": "both point gains, with the paired family-cluster 95% interval reported; "
                                     "a gain whose interval includes zero is reported as inconclusive"},
    "uncertainty": "paired family-cluster percentile bootstrap (sentinel.ess.ess1, 2000 resamples)",
    "not_used": "validation loss alone; the protected holdout; any result to change hyperparameters of the compared runs",
}

_HEADER = re.compile(r"\ALanguage: (?P<language>[^\n]+)\nFile: (?P<file>[^\n]+)\nContext: (?P<context>.*?)\n\nCode:\n(?P<code>.*)\Z", re.S)
_NUMBER = re.compile(r"^\s*\d+ \| ?")


# --------------------------------------------------------------------------------------------
# Frozen v8 validation families as evaluation items
# --------------------------------------------------------------------------------------------
def parse_user(content: str) -> dict[str, Any]:
    """The detection prompt's case fields, recovered from the rendered user message (checked by re-rendering)."""
    from sentinel.eval.prompt import PROMPT_VERSION, build_messages

    m = _HEADER.match(content)
    if m is None:
        raise ValueError("unexpected detection prompt layout")
    context = None if m.group("context") == "None provided." else m.group("context")
    code = "\n".join(_NUMBER.sub("", line, count=1) for line in m.group("code").split("\n"))
    case = {"language": m.group("language"), "file": m.group("file"), "context": context, "code": code}
    if build_messages(case, PROMPT_VERSION)[1]["content"] != content:
        raise ValueError("the recovered case does not re-render to the exported prompt")
    return case


def item_id(record_id: str) -> str:
    return "gv8e-" + hashlib.sha256(f"{SALT}:{record_id}".encode()).hexdigest()[:16]


def _canonical(item: dict[str, Any]) -> str:
    return json.dumps({k: item[k] for k in ("item_id", "condition", "language", "file", "context", "code")},
                      sort_keys=True, ensure_ascii=False)


def materialize(export_dir: Path | None = None, *, write_manifest: bool = False) -> dict[str, Any]:
    """Evaluation items and private labels from the approved export's validation split (detection records)."""
    from sentinel.train import garden_v8

    export = garden_v8.load_export(export_dir or PROJECT_ROOT / "runs" / "garden_v8" / "export")
    frozen = set(json.loads((PROJECT_ROOT / "data" / "garden" / "v8" / "eval_families.json").read_text())["families"])
    items: dict[str, list[dict[str, Any]]] = {c: [] for c in CONDITIONS}
    labels = []
    for record in export["splits"]["validation"]:
        if record["task"] != "detection":
            continue
        if record["family_id"] not in frozen:
            raise ValueError(f"{record['family_id']} is not a frozen v8 evaluation family")
        condition = record["record_id"].split(":")[2]
        case = parse_user(record["messages"][1]["content"])
        iid = item_id(record["record_id"])
        items[condition].append({"item_id": iid, "condition": condition,
                                 "language": case["language"],  # the rendered name, as in the ESS items
                                 "file": case["file"], "context": case["context"], "code": case["code"]})
        target = json.loads(record["messages"][-1]["content"])
        labels.append({"item_id": iid, "family_id": record["family_id"], "condition": condition,
                       "variant": record["variant"], "decision": record["decision"], "language": record["language"],
                       "tier": record["tier"], "cwe": target.get("cwe"), "alternate_cwes": [],
                       "localization": [[target["start_line"], target["end_line"]]] if record["decision"] == "finding" else []})
    INPUTS.mkdir(parents=True, exist_ok=True)
    for condition, rows in items.items():
        rows.sort(key=lambda r: r["item_id"])
        (INPUTS / f"{condition}.jsonl").write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
    labels.sort(key=lambda r: r["item_id"])
    LABELS.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in labels))
    manifest = {"version": VERSION, "export_manifest_sha256": export["manifest_sha256"],
                "families": len({r["family_id"] for r in labels}),
                "conditions": {c: {r["item_id"]: hashlib.sha256(_canonical(r).encode()).hexdigest() for r in rows}
                               for c, rows in items.items()},
                "labels_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest()}
    if write_manifest:
        MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    elif MANIFEST.is_file() and json.loads(MANIFEST.read_text()) != manifest:
        raise ValueError("the v8 evaluation items differ from the committed manifest")
    return {"families": manifest["families"], "items": {c: len(v) for c, v in items.items()}}


def load_inputs(condition: str) -> list[dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text())
    rows = [json.loads(l) for l in (INPUTS / f"{condition}.jsonl").read_text().splitlines() if l.strip()]
    got = {r["item_id"]: hashlib.sha256(_canonical(r).encode()).hexdigest() for r in rows}
    if len(got) != len(rows) or got != manifest["conditions"][condition]:
        raise ValueError(f"v8 evaluation inputs ({condition}) differ from the committed manifest; run `materialize`")
    return rows


def load_labels() -> dict[str, dict[str, Any]]:
    if hashlib.sha256(LABELS.read_bytes()).hexdigest() != json.loads(MANIFEST.read_text())["labels_sha256"]:
        raise ValueError("v8 evaluation labels differ from the committed manifest")
    return {r["item_id"]: r for r in (json.loads(l) for l in LABELS.read_text().splitlines() if l.strip())}


# --------------------------------------------------------------------------------------------
# Garden v8.1 cohorts C1/C2 (sentinel.garden.v81.cohort_build): calibration and, after unsealing, confirmation
# --------------------------------------------------------------------------------------------
COHORT_CASES = {"c_calibration": ("v1", "calibration"), "c_confirmation": ("v1", "confirmation"),
                "v2_calibration": ("v2", "calibration"), "v2_confirmation": ("v2", "confirmation")}
CASES = ("v8_validation", "ess", "ess_cd") + tuple(COHORT_CASES)
D1_REFERENCE = ("qwen_v8_control", "v81_d1_qwen_v8_control_s2")      # v8 data, seeds 1234 and 2
D1_TREATMENT = ("v81_d1_qwen_v81_control_s1234", "v81_d1_qwen_v81_control_s2")  # v8.1 data, seeds 1234 and 2


def _cohort_paths(version: str) -> tuple[Path, Path]:
    """(runs directory, committed build) of a cohort version."""
    from sentinel.garden.v81 import cohort_build as cb, cohorts_v2

    return (cb.RUNS, cb.BUILD) if version == "v1" else (cohorts_v2.RUNS, cohorts_v2.BUILD)


def cohort_manifest(role: str, version: str = "v1") -> Path:
    from sentinel.garden.v81 import cohort_build as cb

    runs, _ = _cohort_paths(version)
    if role == "calibration" and version == "v1":
        return cb.CALIBRATION_MANIFEST
    return runs / role / "manifest.json"  # v2: kept on the evaluation host, bound by the committed build's digest


def load_cohort_inputs(role: str, condition: str, version: str = "v1") -> list[dict[str, Any]]:
    """Cohort items, verified against their manifest; confirmation items also against the committed commitment."""
    from sentinel.garden.v81 import cohort_build as cb

    runs, build = _cohort_paths(version)
    path = cohort_manifest(role, version)
    if not path.is_file():
        raise SystemExit(f"the {version} {role} cohort is not materialized ({path})"
                         + ("; it exists only after unsealing" if role == "confirmation" else ""))
    if version == "v2" and role == "calibration" and \
            hashlib.sha256(path.read_bytes()).hexdigest() != json.loads(build.read_text())["calibration"]["manifest_sha256"]:
        raise ValueError("the v2 calibration manifest is not the one the committed build binds")
    manifest = json.loads(path.read_text())
    rows = [json.loads(l) for l in (runs / role / "inputs" / f"{condition}.jsonl").read_text().splitlines() if l.strip()]
    got = {r["item_id"]: hashlib.sha256(cb.canonical(r).encode()).hexdigest() for r in rows}
    if len(got) != len(rows) or got != manifest["conditions"][condition]:
        raise ValueError(f"{role} cohort inputs ({condition}) differ from their manifest")
    if role == "confirmation":
        from sentinel.garden.v81 import cohorts

        plan = json.loads(cohorts.STUDY_PLAN.read_text()) if cohorts.STUDY_PLAN.is_file() else {}
        if plan.get("cohort_build_sha256") != hashlib.sha256(build.read_bytes()).hexdigest():
            raise ValueError("the committed cohort build is not the one the frozen study plan binds")
        if version == "v2":
            cohorts.validate_plan(cohorts.STUDY_PLAN, "v2")
        labels = list(load_cohort_labels(role, version).values())
        items = {c: [json.loads(l) for l in (runs / role / "inputs" / f"{c}.jsonl").read_text().splitlines() if l.strip()]
                 for c in cb.CONDITIONS}
        if cb.commitment(items, labels) != json.loads(build.read_text())["confirmation"]["commitment_sha256"]:
            raise ValueError("the confirmation items differ from the committed commitment")
    return rows


def load_cohort_labels(role: str, version: str = "v1") -> dict[str, dict[str, Any]]:
    runs, _ = _cohort_paths(version)
    path = runs / role / "labels.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != json.loads(cohort_manifest(role, version).read_text())["labels_sha256"]:
        raise ValueError(f"{role} cohort labels differ from their manifest")
    return {r["item_id"]: r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def confirmation_arms() -> set[str]:
    """Only the arms of the frozen study plan (final and Step 200) and the completed v8 reference are ever scored on
    the confirmation cohort: it answers the pre-registered decision once, never another question."""
    from sentinel.garden.v81 import cohorts

    if not cohorts.STUDY_PLAN.is_file():
        raise SystemExit("no frozen study plan: the confirmation cohort is not evaluable")
    plan = json.loads(cohorts.STUDY_PLAN.read_text())
    names = {a["name"] for a in plan["arms"]}
    return {"qwen_v8_control", "qwen_v8_control_step200"} | {f"v81_{n}" for n in names} | {f"v81_{n}_step200" for n in names}


# --------------------------------------------------------------------------------------------
# Checkpoints and backends
# --------------------------------------------------------------------------------------------
def checkpoint(arm: str, step: int | str) -> tuple[Path, dict[str, Any]]:
    """The pre-registered checkpoint of a v8 arm, verified against its bound export, configuration and run."""
    from sentinel.eval import dso2, dso2_archive as archive
    from sentinel.eval.backends import describe_adapter
    from sentinel.train import garden_v8
    from sentinel.train.config import GARDEN_V8_CONFIGS, load_train_config
    from sentinel.train.trainer import check_resume_provenance, checkpoint_provenance, verify_checkpoint_files

    from sentinel.train.config import GARDEN_V81_CONFIGS

    config = load_train_config(GARDEN_V81_CONFIGS[arm] if arm in GARDEN_V81_CONFIGS else GARDEN_V8_CONFIGS[arm])
    data = garden_v8.load_arm(config, garden_v8._tokenizer(config, None))
    total = data.garden_v8["total_steps"]
    step = total if step == "final" else int(step)
    run = archive.read(config.output_dir / "run.json")
    if run["status"] != "completed" or run["state"]["step"] != total:
        raise ValueError(f"the Garden v8 {arm} run has not completed its {total} steps")
    directory = config.output_dir / f"checkpoints/step-{step:06d}"
    dso2.guard_tree(directory)
    if not directory.is_dir():
        raise ValueError(f"the pre-registered Garden v8 {arm} checkpoint step {step} is missing")
    verify_checkpoint_files(directory)
    check_resume_provenance(directory, checkpoint_provenance(config, data))
    if (run["config"]["sha256"] != config.sha256 or run["data"]["sha256"] != data.sha256
            or run["data"].get("readiness_sha256") != data.readiness_sha256 or run["data"].get("garden_v8") != data.garden_v8
            or run["foundation"]["loaded_revision"] != config.revision):
        raise ValueError(f"the Garden v8 {arm} run is not bound to the current export and configuration")
    adapter = directory / "adapter"
    described = describe_adapter(adapter, config.model_id, config.revision)
    return adapter, {k: described[k] for k in ("weights_sha256", "config_sha256", "training_run_sha256")} | {
        "checkpoint_step": step, "training_git": archive.commit(run), "arm": arm}


def backend(arm: str):
    """(backend, config, identity) of any arm; historical arms come from the ESS-1 loader."""
    from sentinel.ess import ess1

    if arm in HISTORICAL_ARMS:
        return ess1._backend(arm)
    from sentinel.eval import e2plus, g0, g1_compatibility, q
    from sentinel.eval.runner import GenerationSettings
    from sentinel.train.config import GARDEN_V8_CONFIGS, load_train_config

    from sentinel.train.config import GARDEN_V81_CONFIGS

    name, step = V8_ARMS[arm] if arm in V8_ARMS else V81_ARMS[arm]
    cfg = load_train_config(GARDEN_V81_CONFIGS[name] if name in GARDEN_V81_CONFIGS else GARDEN_V8_CONFIGS[name])
    adapter, identity = checkpoint(name, step)
    _, proof = g1_compatibility.load_tokenizer(None, offline=True, config=cfg)
    instance = q.QBackend(cfg, adapter, e2plus.RUNTIME, GenerationSettings(max_new_tokens=g0.ANSWER_TOKENS), proof,
                          proof["stop_ids"])
    instance.label = f"Garden v8 eval {arm}"
    return instance, cfg, identity


def run(arm: str, cases: str = "v8_validation", log=print) -> Path:
    if os.environ.get(APPROVAL) != "1":
        raise SystemExit(f"Garden v8 GPU evaluation needs {APPROVAL}=1 (separate approval)")
    from sentinel.ess import ess1

    if cases in ("ess", "ess_cd"):
        if os.environ.get(ess1.APPROVAL) != "1":
            raise SystemExit(f"the ESS corpus also needs {ess1.APPROVAL}=1")
        if cases == "ess_cd":
            from sentinel.train.v81_smoke import require_eval_repro

            require_eval_repro()
            # Garden v8.1 A5 diagnostic: the facts (C) and oracle (D) conditions in the SAME artifact directory and
            # header as the completed A/B run, so A/B rows are reused and never recomputed; an ESS-1 run of a
            # historical arm with an identical header supplies complete C/D files without any GPU work.
            reuse_ess1_cd(arm, log=log)
            return ess1.run_arm(arm, CD_CONDITIONS, log=log, out_root=ROOT / "ess", backend_factory=backend, arms=ALL_ARMS)
        # conditions A and B only: v8 trains neither the facts condition (C) nor the oracle diagnostic (D)
        return ess1.run_arm(arm, CONDITIONS, log=log, out_root=ROOT / "ess", backend_factory=backend, arms=ALL_ARMS)
    if cases in COHORT_CASES:
        version, role = COHORT_CASES[cases]
        if role == "confirmation" and arm not in confirmation_arms():
            raise SystemExit(f"{arm} is not an arm of the frozen study plan; the confirmation cohort is not for it")
        load_cohort_inputs(role, CONDITIONS[0], version)  # fail before loading any model
        return ess1.run_arm(arm, CONDITIONS, log=log, out_root=ROOT / cases,
                            loader=lambda c: load_cohort_inputs(role, c, version),
                            manifest=cohort_manifest(role, version), backend_factory=backend, arms=ALL_ARMS)
    return ess1.run_arm(arm, CONDITIONS, log=log, out_root=ROOT / "v8_validation", loader=load_inputs,
                        manifest=MANIFEST, backend_factory=backend, arms=ALL_ARMS)


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def _rows(out: Path, condition: str, labels: dict[str, dict[str, Any]], expected: set[str]) -> list[dict[str, Any]] | None:
    path = out / f"{condition}.jsonl"
    if not path.is_file():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if len(rows) != len(expected) or {r["item_id"] for r in rows} != expected:
        return None  # incomplete: reported as missing, never partially
    return rows


def report(cases: str = "v8_validation") -> dict[str, Any]:
    from sentinel.ess import ess1

    if cases in ("ess", "ess_cd"):
        labels, conditions = ess1.load_labels(), CONDITIONS + (CD_CONDITIONS if cases == "ess_cd" else ())
        loader = lambda c: ess1.load_inputs(c)  # noqa: E731
    elif cases in COHORT_CASES:
        version, role = COHORT_CASES[cases]
        labels, conditions = load_cohort_labels(role, version), CONDITIONS
        loader = lambda c: load_cohort_inputs(role, c, version)  # noqa: E731
    else:
        labels, conditions, loader = load_labels(), CONDITIONS, load_inputs
    visible = {c: {i["item_id"]: i["code"] + "\n" + (i["context"] or "") for i in loader(c)} for c in conditions}
    result: dict[str, Any] = {"version": VERSION, "cases": cases, "preregistration": PREREGISTRATION, "arms": {},
                              "comparisons": {}}
    scored: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for arm in ALL_ARMS:
        out = ROOT / ("ess" if cases == "ess_cd" else cases) / arm
        if not (out / "run.json").is_file():
            continue
        entry: dict[str, Any] = {"scores": {}, "generated": {}}
        for condition in conditions:
            rows = _rows(out, condition, labels, set(visible[condition]))
            if rows is None:
                continue
            scored[arm][condition] = [{"family": labels[r["item_id"]]["family_id"], "expected": labels[r["item_id"]]["decision"],
                                       "logprob": r["logprob"], "language": labels[r["item_id"]]["language"]} for r in rows]
            entry["scores"][condition] = ess1.score_metrics(scored[arm][condition])
            entry["generated"][condition] = ess1.generation_metrics(
                [{**r, "family": labels[r["item_id"]]["family_id"], "expected": labels[r["item_id"]]["decision"],
                  "visible": visible[condition][r["item_id"]]} for r in rows], labels)
        result["arms"][arm] = entry
    if cases == "ess_cd":
        result["context_utility"] = {arm: context_utility(by) for arm, by in scored.items()}
    for candidate, reference in COMPARISONS:
        for condition in conditions:
            if condition in scored.get(candidate, {}) and condition in scored.get(reference, {}):
                both = {reference: scored[reference][condition], candidate: scored[candidate][condition]}
                result["comparisons"].setdefault(f"{candidate} - {reference}", {})[condition] = [
                    ess1.contrast(both, reference, candidate, metric) for metric in METRICS]
    return result


def cohort_rows(cases: str, arm: str, condition: str) -> list[dict[str, Any]] | None:
    """Scored rows of one arm on a cohort condition (complete or None), in the v8.1 scoring contract's format."""
    version, role = COHORT_CASES[cases]
    labels = load_cohort_labels(role, version)
    visible = {i["item_id"] for i in load_cohort_inputs(role, condition, version)}
    rows = _rows(ROOT / cases / arm, condition, labels, visible)
    if rows is None:
        return None
    return [{"family": labels[r["item_id"]]["family_id"], "expected": labels[r["item_id"]]["decision"],
             "logprob": r["logprob"], "cohort": labels[r["item_id"]]["cohort"],
             "repository": labels[r["item_id"]]["repository_key"]} for r in rows]


def d1_report(condition: str = "B_context", *, reps: int = 2000, rows_of=cohort_rows, version: str = "v1") -> dict[str, Any]:
    """The pre-registered D1 analysis (pre-registration § 5 with amendment A2):

    - primary: cross-pair AUC on the pooled confirmation cohort, stratified by cohort; estimate = mean of the two
      v8.1-data seeds minus mean of the two v8-data seeds; 95 % interval from the paired **repository**-cluster
      bootstrap (A2), the family-cluster interval reported beside it;
    - success: estimate >= 0.03, the repository-cluster interval excludes 0, and both per-seed contrasts positive;
    - secondary: recall and observed FPR at each arm's frozen calibration threshold (FPR 0.10), same estimator.
    """
    from sentinel.eval import v81_metrics as m

    arms = D1_REFERENCE + D1_TREATMENT
    prefix = "c" if version == "v1" else "v2"
    confirmation = {a: rows_of(f"{prefix}_confirmation", a, condition) for a in arms}
    calibration = {a: rows_of(f"{prefix}_calibration", a, condition) for a in arms}
    missing = sorted(a for a in arms if confirmation[a] is None or calibration[a] is None)
    if missing:
        return {"status": "incomplete", "missing": missing}
    every = [r for rows in confirmation.values() for r in rows]
    strata = {m.origin(r["family"]): r["cohort"] for r in every}
    clusters = {m.origin(r["family"]): f"{r['cohort']}:{r['repository']}" for r in every}

    def combine(v: dict[str, float]) -> float:
        return (v[D1_TREATMENT[0]] + v[D1_TREATMENT[1]]) / 2 - (v[D1_REFERENCE[0]] + v[D1_REFERENCE[1]]) / 2
    common = dict(reps=reps, strata=strata)
    # Keep a shared v2 repository intact even if it supplies multiple source
    # strata. Group by its source profile so a draw never splits the repository.
    repo_common = common
    if version == "v2":
        profiles = {}
        for r in every:
            profiles.setdefault(r["repository"], set()).add(r["cohort"])
        clusters = {m.origin(r["family"]): r["repository"] for r in every}
        repo_common = {"reps": reps, "strata": {f: "+".join(sorted(profiles[repo])) for f, repo in clusters.items()}}
    primary = m.paired_bootstrap(confirmation, combine, m.cross_pair_auc, clusters=clusters, **repo_common)
    family = m.paired_bootstrap(confirmation, combine, m.cross_pair_auc, **common)
    per_seed = {f"seed {s}": m.cross_pair_auc(confirmation[t]) - m.cross_pair_auc(confirmation[r])
                for s, r, t in (("1234", D1_REFERENCE[0], D1_TREATMENT[0]), ("2", D1_REFERENCE[1], D1_TREATMENT[1]))}
    thresholds = {a: m.calibrate(calibration[a], 0.10)["threshold"] for a in arms}
    with_threshold = {a: [{**r, "threshold": thresholds[a]} for r in confirmation[a]] for a in arms}

    def recall(rows: list[dict[str, Any]]) -> float | None:
        return m.operating_point(rows, rows[0]["threshold"])["recall"] if rows else None
    secondary = {"recall_at_calibration_threshold_fpr_0.10": m.paired_bootstrap(with_threshold, combine, recall,
                                                                                 clusters=clusters, **repo_common),
                 "operating_points": {a: m.operating_point(confirmation[a], thresholds[a]) for a in arms},
                 "calibration_thresholds": thresholds}
    ci = primary["ci95"]
    success = bool(ci and primary["estimate"] >= 0.03 and ci[0] > 0 and all(v > 0 for v in per_seed.values()))
    return {"version": VERSION, "decision": "D1", "condition": condition, "primary_metric": "cross_pair_auc",
            "primary": primary, "family_cluster_interval": family, "per_seed_contrasts": per_seed,
            "secondary": secondary,
            "criterion": "estimate >= 0.03, repository-cluster 95 % interval excluding 0, both per-seed contrasts > 0",
            "result": "success" if success else ("inconclusive" if ci and primary["estimate"] >= 0.03 else "not met")}


# --------------------------------------------------------------------------------------------
# Exploratory screening (no confirmation cohort is consumed)
# --------------------------------------------------------------------------------------------
SCREENING_SETS = ("v8_validation", "ess", "c_calibration")
SCREENING_RULE = {"advance_if": "pooled cross-pair AUC difference >= +0.03, the lower bound of its 90 % family-cluster "
                                "interval > -0.01, and no set below -0.03",
                  "meaning": "a go/no-go for investing GPU time in a confirmatory study; never a claim of improvement"}


def screening_rows(cases: str, arm: str, condition: str) -> list[dict[str, Any]] | None:
    """Scored rows of a non-confirmation set (complete or None)."""
    from sentinel.ess import ess1

    if cases in COHORT_CASES:
        if COHORT_CASES[cases][1] == "confirmation":
            raise ValueError("screening never reads a confirmation cohort")
        return cohort_rows(cases, arm, condition)
    labels = ess1.load_labels() if cases == "ess" else load_labels()
    loader = (lambda c: ess1.load_inputs(c)) if cases == "ess" else load_inputs
    out = ROOT / cases / arm
    rows = _rows(out, condition, labels, {i["item_id"] for i in loader(condition)})
    if rows is None:
        return None
    return [{"family": labels[r["item_id"]]["family_id"], "expected": labels[r["item_id"]]["decision"],
             "logprob": r["logprob"]} for r in rows]


def screening_report(candidate: str, reference: str, condition: str = "B_context", *, reps: int = 2000,
                     sets: tuple[str, ...] = SCREENING_SETS, rows_of=screening_rows) -> dict[str, Any]:
    """Exploratory candidate-minus-reference comparison pooled over the non-confirmation sets (stratified by set,
    family-cluster bootstrap), with the pre-specified go/no-go rule. Sets missing for either arm are skipped and
    reported; development and historical sets were used before, so nothing here is confirmatory."""
    from sentinel.eval import v81_metrics as m

    pooled: dict[str, list[dict[str, Any]]] = {candidate: [], reference: []}
    strata: dict[str, str] = {}
    per_set, missing = {}, []
    for name in sets:
        if name not in SCREENING_SETS:
            raise ValueError("not a preregistered screening set")
        rows = {arm: rows_of(name, arm, condition) for arm in (candidate, reference)}
        if any(v is None for v in rows.values()):
            missing.append(name)
            continue
        renamed = {arm: [{**r, "family": f"{name}/{r['family']}"} for r in v] for arm, v in rows.items()}
        for arm, v in renamed.items():
            pooled[arm] += v
        strata.update({m.origin(r["family"]): name for r in renamed[reference]})
        per_set[name] = m.cross_pair_auc(renamed[candidate]) - m.cross_pair_auc(renamed[reference])
    if not per_set:
        return {"status": "incomplete", "missing": missing}
    result = m.paired_bootstrap(pooled, lambda v: v[candidate] - v[reference], m.cross_pair_auc, reps=reps, strata=strata)
    lower_90 = _lower_bound(pooled, candidate, reference, strata, reps)
    advance = (not missing and sets == SCREENING_SETS and result["estimate"] >= 0.03 and lower_90 is not None and lower_90 > -0.01
               and all(v >= -0.03 for v in per_set.values()))
    return {"version": VERSION, "kind": "exploratory screening (no confirmation cohort)", "candidate": candidate,
            "reference": reference, "condition": condition, "pooled": result, "lower_90": lower_90,
            "per_set": per_set, "missing_sets": missing, "rule": SCREENING_RULE,
            "decision": "advance to a confirmatory study" if advance else "do not advance"}


def _lower_bound(pooled: dict[str, list[dict[str, Any]]], candidate: str, reference: str, strata: dict[str, str],
                 reps: int) -> float | None:
    """The 5th percentile of the paired family-cluster bootstrap (the lower bound of a two-sided 90 % interval)."""
    import math
    import random

    from sentinel.eval import v81_metrics as m

    families = sorted({m.origin(r["family"]) for r in pooled[reference]} & {m.origin(r["family"]) for r in pooled[candidate]})
    index = {arm: {} for arm in pooled}
    for arm, rows in pooled.items():
        for r in rows:
            index[arm].setdefault(m.origin(r["family"]), []).append(r)
    groups: dict[str, list[str]] = {}
    for f in families:
        groups.setdefault(strata.get(f, "all"), []).append(f)
    rng, values = random.Random(20261212), []
    for _ in range(reps):
        sample = [rng.choice(g) for key in sorted(groups) for g in [groups[key]] for _ in g]
        stat = {}
        for arm in pooled:
            rows = [{**r, "family": f"{f}#{k}"} for k, f in enumerate(sample) for r in index[arm][f]]
            stat[arm] = m.cross_pair_auc(rows)
        if None not in stat.values():
            values.append(stat[candidate] - stat[reference])
    if len(values) < 0.9 * reps:
        return None
    values.sort()
    return values[int(math.floor(0.05 * len(values)))]


def reuse_ess1_cd(arm: str, log=print) -> list[str]:
    """Copy complete ESS-1 C/D files of a historical arm when its ESS-1 header equals this arm's ESS header
    (same model, revision, adapter checksum, prompt, decision tokens, inputs manifest and decoding). Never
    overwrites an existing file and never copies an incomplete one."""
    from sentinel.ess import ess1

    src, dst = ess1.OUT / arm, ROOT / "ess" / arm
    if not (src / "run.json").is_file() or not (dst / "run.json").is_file():
        return []
    if json.loads((src / "run.json").read_text()) != json.loads((dst / "run.json").read_text()):
        log(f"[ess_cd] {arm}: the ESS-1 artifacts belong to another configuration; not reused")
        return []
    copied = []
    for condition in CD_CONDITIONS:
        source, target = src / f"{condition}.jsonl", dst / f"{condition}.jsonl"
        if target.exists() or not source.is_file():
            continue
        expected = {i["item_id"] for i in ess1.load_inputs(condition)}
        rows = [json.loads(l) for l in source.read_text().splitlines() if l.strip()]
        if {r["item_id"] for r in rows} == expected and len(rows) == len(expected):
            target.write_text(source.read_text())
            copied.append(condition)
            log(f"[ess_cd] {arm} {condition}: reused the identical ESS-1 artifact")
    return copied


def context_utility(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Per arm: paired family-cluster contrasts between conditions (B - A, C - B, D - B) on the ESS corpus.
    D (oracle) is a diagnostic upper reference for context, never a realistic production condition."""
    from sentinel.ess import ess1

    out = {}
    for a, b in (("A_isolated", "B_context"), ("B_context", "C_context_facts"), ("B_context", "D_oracle_context")):
        if a in rows and b in rows:
            out[f"{b} - {a}"] = [ess1.contrast(rows, a, b, m) for m in ("cross_pair_auc", "recall_at_fpr_0.10", "matched_pair_auc")]
    return out


DEFAULT_HOURS, CEILING_HOURS, HOURLY_USD = 1.5, 3.0, 1.861


def completion(arm: str) -> dict[str, dict[str, str]]:
    """Per case set and condition: "complete" when every frozen item of the condition has a row, else done/total
    (read only), so a continuation never repeats a completed evaluation."""
    from sentinel.ess import ess1

    out: dict[str, dict[str, str]] = {}
    for cases, loader in (("v8_validation", load_inputs), ("ess", ess1.load_inputs)):
        status = {}
        for condition in CONDITIONS + (CD_CONDITIONS if cases == "ess" else ()):
            try:
                expected = {i["item_id"] for i in loader(condition)}
            except (OSError, ValueError, KeyError) as exc:
                status[condition] = f"inputs_unavailable:{type(exc).__name__}"
                continue
            path = ROOT / cases / arm / f"{condition}.jsonl"
            done = ({json.loads(l)["item_id"] for l in path.read_text().splitlines() if l.strip()}
                    if path.is_file() else set())
            status[condition] = "complete" if expected and done >= expected else f"{len(done & expected)}/{len(expected)}"
        out[cases] = status
    return out


def check(arms: tuple[str, ...] = ARMS, factory=None) -> dict[str, Any]:
    """CPU only, read only: resolve every arm's checkpoint exactly as `run` does (provenance, checksums,
    tokenizer proof; the backend is constructed but never loaded) and compare its adapter identity with the
    header of every evaluation artifact already written for that arm."""
    result: dict[str, Any] = {}
    for arm in arms:
        entry: dict[str, Any] = {}
        try:
            instance, cfg, identity = (factory or backend)(arm)
            if getattr(instance, "loaded", False):
                raise RuntimeError("check must not load model weights")
            entry = {"status": "resolved", "model_id": cfg.model_id, "revision": cfg.revision,
                     "adapter": str(getattr(instance, "adapter", None)), "weights_sha256": identity.get("weights_sha256"),
                     "checkpoint_step": identity.get("checkpoint_step"), "artifacts": {}}
            for cases in ("v8_validation", "ess"):
                header = ROOT / cases / arm / "run.json"
                if header.is_file():
                    doc = json.loads(header.read_text())
                    same = (doc.get("adapter_weights_sha256") == entry["weights_sha256"]
                            and (doc.get("model_id"), doc.get("revision")) == (cfg.model_id, cfg.revision))
                    entry["artifacts"][cases] = "matches" if same else "DIFFERS"
                    if not same:
                        entry["status"] = "artifact_identity_mismatch"
        except Exception as exc:  # noqa: BLE001 - reported per arm, nothing is changed
            entry = {"status": "unresolved", "error": f"{type(exc).__name__}: {exc}"[:400]}
        entry["completion"] = completion(arm)
        result[arm] = entry
    return result


def main(argv: list[str] | None = None) -> int:
    import math
    import sys

    parser = argparse.ArgumentParser(prog="python -m sentinel.eval.garden_v8_eval")
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("materialize")
    m.add_argument("--write-manifest", action="store_true", help="freeze the manifest (before any training)")
    for name in ("run", "_worker"):
        r = sub.add_parser(name)
        r.add_argument("--arm", required=True, choices=ALL_ARMS)
        r.add_argument("--cases", choices=CASES, default="v8_validation")
        r.add_argument("--max-hours", type=float, default=DEFAULT_HOURS)
        r.add_argument("--hourly-usd", type=float, default=HOURLY_USD)
        r.add_argument("--seconds", type=float)
        r.add_argument("--elapsed-before", type=float)
    c = sub.add_parser("check", help="CPU, read only: resolve every arm's checkpoint and model identity")
    c.add_argument("--arm", action="append", choices=ALL_ARMS)
    p = sub.add_parser("report")
    p.add_argument("--cases", choices=CASES + ("d1", "d1_v2"), default="v8_validation")
    sc = sub.add_parser("screening", help="exploratory candidate-minus-reference screen (no confirmation cohort)")
    sc.add_argument("--candidate", required=True, choices=ALL_ARMS)
    sc.add_argument("--reference", required=True, choices=ALL_ARMS)
    args = parser.parse_args(argv)
    if args.command == "materialize":
        print(json.dumps(materialize(write_manifest=args.write_manifest), indent=1))
    elif args.command == "check":
        result = check(tuple(args.arm or ARMS))
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0 if all(v["status"] == "resolved" for v in result.values()) else 1
    elif args.command in ("run", "_worker"):
        if os.environ.get(APPROVAL) != "1":
            raise SystemExit(f"Garden v8 GPU evaluation needs {APPROVAL}=1 (separate approval)")
        hours = args.max_hours
        if not math.isfinite(hours) or not 0 < hours <= CEILING_HOURS:
            raise SystemExit(f"one evaluation run is capped at {CEILING_HOURS:g} h")
        root = ROOT / "ledgers" / f"{args.cases}-{args.arm}"
        name = f"{VERSION}:{args.cases}:{args.arm}"
        if args.command == "run":  # supervisor: persistent wall-time and cost ledger across resumed attempts
            from sentinel.eval.research_budget import locked_budget

            with locked_budget(root, hours * args.hourly_usd, args.hourly_usd, hours, 60) as ledger:
                command = [sys.executable, "-B", "-m", "sentinel.eval.garden_v8_eval", "_worker", "--arm", args.arm,
                           "--cases", args.cases, "--max-hours", str(hours), "--hourly-usd", str(args.hourly_usd)]
                return ledger.run(command, "evaluation", name)
        budget = json.loads((root / "budget.json").read_text()) if (root / "budget.json").is_file() else {}
        active = budget.get("active") or {}
        if args.seconds is None or active.get("name") != name or active.get("limit_seconds") != args.seconds:
            raise SystemExit("the Garden v8 evaluation worker runs only under its supervisor's budget reservation")
        if args.cases == "ess_cd":
            import signal

            signal.setitimer(signal.ITIMER_REAL, args.seconds)
        print(run(args.arm, args.cases))
    elif args.command == "screening":
        text = json.dumps(screening_report(args.candidate, args.reference), indent=1, sort_keys=True)
        (ROOT / f"screening-{args.candidate}-vs-{args.reference}.json").write_text(text + "\n")
        print(text)
    else:
        text = json.dumps(d1_report() if args.cases == "d1" else d1_report(version="v2") if args.cases == "d1_v2"
                          else report(args.cases), indent=1, sort_keys=True)
        (ROOT / f"report-{args.cases}.json").parent.mkdir(parents=True, exist_ok=True)
        (ROOT / f"report-{args.cases}.json").write_text(text + "\n")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
