"""E3-A/B: frozen-representation classifiers and paired discriminative heads in one bounded, resumable run.

One GPU pass per model, first historical E2 Step 200 and then the unchanged foundation, stores prompt-only
pooled representations and the decision-token log-probabilities. CPU heads are chosen by group-disjoint
training cross-validation. Thresholds come from Validation only, and the selection is frozen before
Development is scored. No foundation or adapter weight changes, so every gain is a head-only gain. The
qualified E2+ authored examples are not used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

from sentinel.eval import decision_scores as scores, dso2, dso2_archive as archive, e2plus, e3_features as features
from sentinel.eval import e3_heads as heads, g0, g1_compatibility, runner
from sentinel.eval.backends import GenerationSettings, package_versions
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.execution import EvaluationIncomplete, INCOMPLETE_EXIT_CODE, StopController
from sentinel.eval.g1_backend import MatchedHFBackend
from sentinel.eval.research_budget import locked_budget
from sentinel.garden.v7_semantics import safe_local_path
from sentinel.train.config import PROJECT_ROOT

VERSION = "e3-ab-discriminative-v1"
ROOT = PROJECT_ROOT / "runs/eval/e3/ab-v1"
APPROVAL = "E3_GPU_APPROVED"
CEILING_HOURS = 4.0
DEFAULT_HOURS = 3.0
REFERENCE = "decision_logit/e2_step200"
TARGETS = {"cross_pair_auc": .03, "recall_at_fpr_0.15": .08}
LONG_TERM = {"recall": .55, "precision": .80, "false_positive_rate": .15, "cross_pair_auc": .78}
CONSISTENCY_TOLERANCE = .5
PLANNING = {"prefill_tokens_per_second": 2500, "model_load_minutes": 4, "cpu_head_minutes": 30}
NOTES = [
    "E3-A/B never changes foundation or adapter weights: every result is a head on frozen representations.",
    "E2 was trained on the training examples, so its training-CV features are in-sample and optimistic; "
    "primaries are therefore registered per model and judged on held-out Validation only.",
    "Thresholds are chosen on Validation only; the selection is frozen before Development is scored.",
    "Development has been used repeatedly and is exploratory.",
    "Strict recall is not reported: heads output no CWE or location.",
    "Advancement is a Validation research gate, not model adoption.",
]


def _limits(hourly, hours, usd):
    if any(type(x) not in {int, float} or not math.isfinite(x) or x <= 0 for x in (hourly, hours, usd)):
        raise ValueError("budget and hourly price must be finite and positive")
    if hours > CEILING_HOURS:
        raise ValueError(f"E3-A/B is capped at {CEILING_HOURS:g} h across all attempts")
    return {"hourly_usd": hourly, "max_hours": hours, "max_usd": usd}


class E3Backend(MatchedHFBackend):
    """Verified BF16 loading on GPU with optimized kernels, as for the historical E2 evaluation."""

    def __init__(self, config, adapter, tokens):
        super().__init__(config.model_id, config.revision, e2plus.RUNTIME, GenerationSettings(max_new_tokens=1), adapter=adapter)
        self.expected_stop_ids = tokens["stop_ids"]
        self.expected_decision_ids = tokens["e2_decision_token_ids"]

    def load(self):
        from sentinel.eval.cache_validation import selected_kernels
        from sentinel.eval.preflight import kernels_optimized, placement

        super().load()
        self.verify_decision_ids("E3", scores.decision_token_ids(self._tokenizer), self.expected_decision_ids)
        info, devices, kernels = self.describe(), placement(self._model), selected_kernels(self._model)
        dtypes = info["foundation_parameter_dtypes"]
        if (info["resolved_revision"] != self.revision or info["loaded_dtype"] != "bfloat16"
                or (self.adapter is not None and not info["adapter_verification"]["ok"]) or not dtypes.get("bfloat16")
                or any(k != "bfloat16" and k.startswith(("float", "bfloat")) for k in dtypes)
                or devices["offloading"] or set(devices["parameters_by_device"]) != {"cuda"}
                or len(kernels or {}) != 4 or kernels_optimized(kernels) is not True):
            raise ValueError("E3 extraction requires the verified BF16 model on GPU with optimized kernels")


# --------------------------------------------------------------------------------------------
# Plan (CPU)
# --------------------------------------------------------------------------------------------


def inputs(tokenizer_dir, budget):
    git = runner.git_state()
    if not git["commit"] or git["dirty"] is not False:
        raise ValueError("E3 requires a clean committed checkout")
    work = g0.inputs()  # governed Garden v6, both cohorts and the verified original E2 Step 200
    base, cohorts = work["base"], work["cohorts"]
    e2 = g0.load_train_config(g0.E2_CONFIG)
    examples = {"train": features.training_examples(base)}
    for split in ("validation", "development"):
        examples[split] = [features.case_example(c, split) for c in cohorts[split].cases]
    historical = {split: work["reference"][split]["rows"] for split in ("validation", "development")}
    for split, rows in historical.items():
        if [r["case_id"] for r in rows] != [e["id"] for e in examples[split]]:
            raise ValueError("historical E2 scores differ from the evaluation cohort order")
    tokenizer, tokens = g1_compatibility.load_tokenizer(safe_local_path(Path(tokenizer_dir)), offline=True)
    if any(work["reference"][s]["decision_token_ids"] != tokens["e2_decision_token_ids"] for s in historical):
        raise ValueError("pinned tokenizer decision tokens differ from the historical E2 scores")
    layouts = {r["id"]: features.prompt_layout(tokenizer, r) for split in features.SPLITS for r in examples[split]}
    prefix = features.decision_prefix(tokenizer)
    if len(layouts) != sum(len(v) for v in examples.values()):
        raise ValueError("a case appears in more than one split")
    longest = max(layout["prompt_tokens"] for layout in layouts.values()) + len(prefix)
    if longest > tokens["context_tokens"]:
        raise ValueError("a prompt does not fit the pinned context")
    if not features.complete_pairs(examples["train"]):
        raise ValueError("no verified vulnerable/fixed training pairs; the pair objective would be empty")
    groups = features.components(base, examples["train"])
    folds = features.assign_folds(groups)
    total = sum(layout["prompt_tokens"] + len(prefix) for layout in layouts.values())
    minutes = (len(features.MODELS) * (total / PLANNING["prefill_tokens_per_second"] / 60 + PLANNING["model_load_minutes"])
               + PLANNING["cpu_head_minutes"])
    train = examples["train"]
    plan = {
        "version": VERSION, "git": git, "packages": package_versions(), "budget": budget,
        "data": {"base_data_sha256": base.sha256, "manifest_sha256": base.verified_records.manifest_sha256,
                 "train_detection_examples": len(train),
                 "train_labels": dict(sorted(Counter(r["expected"] for r in train).items())),
                 "train_complete_pairs": len(features.complete_pairs(train)), "cohorts": work["binding"]["cohorts"],
                 "authored_e2plus_examples": "excluded; a separately identifiable optional intervention"},
        "models": {"foundation": {"model_id": e2.model_id, "revision": e2.revision},
                   "e2_step200": {"config_sha256": e2.sha256, "adapter_weights_sha256": work["e2_identity"]["weights_sha256"],
                                  "adapter_config_sha256": work["e2_identity"]["config_sha256"]}},
        "historical_e2": work["binding"]["historical_e2"],
        "tokenizer": tokens, "decision_prefix": prefix,
        "layouts": {split: {"count": len(examples[split]),
                            "prompt_tokens": sum(layouts[r["id"]]["prompt_tokens"] for r in examples[split]),
                            "max_prompt_tokens": max(layouts[r["id"]]["prompt_tokens"] for r in examples[split]),
                            "sha256": features.layout_digest(examples[split], layouts)} for split in features.SPLITS},
        "folds": features.fold_summary(train, folds, groups),
        "representations": {"layers": [list(x) for x in features.LAYERS], "poolings": list(features.POOLINGS),
                            "names": features.representation_names(), "models": list(features.MODELS)},
        "heads": {"linear_l2": heads.LINEAR_L2, "decay": heads.DECAY, "objectives": heads.OBJECTIVES,
                  "hidden": heads.HIDDEN, "steps": heads.STEPS, "learning_rate": heads.LEARNING_RATE,
                  "dropout": heads.DROPOUT, "mlp_representations_per_model": 2, "lexical_hash_dims": features.HASH_DIMS},
        "selection": {"cv": "mean held-out fold cross-pair AUC, then recall at 15% FPR, then ROC-AUC, then simpler",
                      "folds": features.FOLDS, "groups": "family group, pair, advisory and repository",
                      "primaries": "per model: best E3-A head (linear or MLP) and best E3-B projected head",
                      "e3b_representation": "the model's best linear-CV representation",
                      "thresholds": {"selected_on": "validation", "fpr_cap": heads.CAP},
                      "frozen_before_development": True},
        "advancement": {"reference": REFERENCE, "minimum_validation_gain": TARGETS, "long_term_targets": LONG_TERM},
        "bootstrap": {"replicates": heads.REPLICATES, "seed": heads.SEED, "unit": "complete pair or single case"},
        "estimate": {"forward_tokens_per_model": total, "planned_hours": round(minutes / 60, 2),
                     "planned_usd": round(minutes / 60 * budget["hourly_usd"], 2), "assumptions": PLANNING},
    }
    return {"plan": plan, "examples": examples, "layouts": layouts, "prefix": prefix, "folds": folds,
            "historical": historical, "work": work, "e2": e2, "tokens": tokens}


# --------------------------------------------------------------------------------------------
# GPU extraction
# --------------------------------------------------------------------------------------------


def consistency(store, rows, historical_rows):
    """Extracted E2 decision log-probabilities against the archived original E2 scores of the same cases."""
    extracted = store.load("e2_step200", rows[0]["split"], rows)["decision_logprobs"].tolist()
    differences, agree = [], 0
    for values, old in zip(extracted, historical_rows, strict=True):
        new = dict(zip(scores.DECISIONS, values))
        differences.append(max(abs(new[d] - old["logprob"][d]) for d in scores.DECISIONS))
        agree += max(scores.DECISIONS, key=new.get) == max(scores.DECISIONS, key=old["logprob"].get)
    return {"cases": len(rows), "max_abs_logprob_difference": round(max(differences), 6),
            "mean_abs_logprob_difference": round(sum(differences) / len(differences), 6),
            "argmax_agreement": round(agree / len(rows), 4)}


def extract(root, state, store, check):
    plan, examples, layouts, prefix = state["plan"], state["examples"], state["layouts"], state["prefix"]
    for name in features.MODELS:
        if all(store.complete(name, s, examples[s]) for s in features.SPLITS):
            continue
        adapter = state["work"]["e2_adapter"] if name == "e2_step200" else None
        backend = E3Backend(state["e2"], adapter, state["tokens"])
        backend.load()
        if adapter is not None and backend.adapter_info["weights_sha256"] != plan["models"]["e2_step200"]["adapter_weights_sha256"]:
            raise ValueError("E2 adapter bytes changed since the CPU plan")
        e2plus._publish(root / f"environment-{name}.json", runner.execution_environment(backend))
        # Training/inference consistency: the loaded tokenizer must reproduce every planned prompt layout.
        if features.decision_prefix(backend._tokenizer) != prefix or any(
                features.layout_digest(examples[s], {r["id"]: features.prompt_layout(backend._tokenizer, r) for r in examples[s]})
                != plan["layouts"][s]["sha256"] for s in features.SPLITS):
            raise ValueError("the loaded tokenizer does not reproduce the planned prompt layouts")
        for split in features.SPLITS:
            features.extract_split(store, name, backend, examples[split], layouts, prefix,
                                   state["tokens"]["e2_decision_token_ids"], check)
            if name == "e2_step200" and split in state["historical"]:
                result = consistency(store, examples[split], state["historical"][split])
                if result["max_abs_logprob_difference"] > CONSISTENCY_TOLERANCE:
                    raise ValueError(f"extracted E2 {split} decision scores differ from the archived E2 scores: {result}")
        backend = None
        g0.release_gpu()


# --------------------------------------------------------------------------------------------
# CPU heads, frozen selection and reports
# --------------------------------------------------------------------------------------------


class CvCache:
    """Append-only cross-validation results bound to the plan, so an interrupted CPU stage resumes."""

    def __init__(self, path, binding):
        self.path, self.binding, self.known = path, binding, {}
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            for number, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if number == len(lines) - 1:
                        continue  # an interrupted final append
                    raise
                if row["binding"] != binding:
                    raise ValueError("the CV cache belongs to another plan")
                self.known[row["key"]] = row["result"]

    def run(self, input_key, specs, x, rows, folds, check):
        keys = {heads.spec_id(s): f"{input_key}|{heads.spec_id(s)}" for s in specs}
        missing = [s for s in specs if keys[heads.spec_id(s)] not in self.known]
        if missing:
            fresh = heads.cross_validate(missing, x, rows, folds, check=lambda: check(0, 0))
            with self.path.open("a", encoding="utf-8") as stream:
                for spec in missing:
                    key = keys[heads.spec_id(spec)]
                    self.known[key] = fresh[heads.spec_id(spec)]
                    stream.write(json.dumps({"binding": self.binding, "key": key, "result": self.known[key]}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        return {heads.spec_id(s): self.known[keys[heads.spec_id(s)]] for s in specs}


def shortcut_matrix(kind, rows, layouts):
    import torch

    if kind == "length":
        return torch.tensor([features.length_values(r, layouts[r["id"]]) for r in rows], dtype=torch.float32)
    x = torch.zeros(len(rows), features.HASH_DIMS)
    for i, row in enumerate(rows):
        for j, count in features.lexical_counts(row).items():
            x[i, j] = math.log1p(count)
    return x


def case_list(rows):
    return [{"case_id": r["id"], "pair_id": r["pair_id"], "expected_decision": r["expected"]} for r in rows]


def _best(results, specs):
    ranked = sorted(((heads.cv_key(results[heads.spec_id(s)], i), i) for i, s in enumerate(specs)), reverse=True)
    spec = specs[ranked[0][1]]
    return spec, results[heads.spec_id(spec)]


def candidates(state, matrices, cache, check):
    """Every candidate and the per-model primaries, chosen on training cross-validation only."""
    train, folds = state["examples"]["train"], state["folds"]
    linear = [{"head": "linear", "l2": v} for v in heads.LINEAR_L2]
    mlp = [{"head": "mlp", "decay": v} for v in heads.DECAY]
    screen, chosen, primaries = {}, {}, {}
    for kind in ("lexical", "length"):
        spec, result = _best(cache.run(kind, linear, matrices[kind]["train"], train, folds, check), linear)
        chosen[f"shortcut/{kind}"] = {"input": {"kind": kind}, "spec": spec, "cv": result, "role": "shortcut_baseline"}
    for model in features.MODELS:
        logprobs = matrices[f"decision/{model}"]["train"].tolist()
        chosen[f"decision_logit/{model}"] = {"input": {"kind": "decision_logit", "model": model}, "spec": None,
                                             "cv": heads.fixed_scores_cv(logprobs, train, folds), "role": "baseline"}
        best_linear = {}
        for rep in features.representation_names():
            key = f"{model}/{rep}"
            results = cache.run(key, linear, matrices[key]["train"], train, folds, check)
            best_linear[rep] = _best(results, linear)
            screen[key] = best_linear[rep][1]["mean"]
        order = features.representation_names()
        reps = sorted(order, key=lambda rep: heads.cv_key(best_linear[rep][1], order.index(rep)), reverse=True)
        top = reps[0]
        chosen[f"e3a_linear/{model}"] = {"input": {"kind": "representation", "model": model, "representation": top},
                                         "spec": best_linear[top][0], "cv": best_linear[top][1], "role": "e3a"}
        options = []
        for rank, rep in enumerate(reps[:2]):
            results = cache.run(f"{model}/{rep}", mlp, matrices[f"{model}/{rep}"]["train"], train, folds, check)
            for i, spec in enumerate(mlp):
                options.append((heads.cv_key(results[heads.spec_id(spec)], rank * len(mlp) + i), rep, spec,
                                results[heads.spec_id(spec)]))
        _, rep, spec, result = max(options, key=lambda o: o[0])
        chosen[f"e3a_mlp/{model}"] = {"input": {"kind": "representation", "model": model, "representation": rep},
                                      "spec": spec, "cv": result, "role": "e3a"}
        for objective in heads.OBJECTIVES:
            specs = [{"head": "projected", "objective": objective, "decay": v} for v in heads.DECAY]
            spec, result = _best(cache.run(f"{model}/{top}", specs, matrices[f"{model}/{top}"]["train"], train, folds, check), specs)
            chosen[f"e3b_{objective}/{model}"] = {"input": {"kind": "representation", "model": model, "representation": top},
                                                  "spec": spec, "cv": result, "role": "e3b"}
        for family, names in (("e3a", [f"e3a_linear/{model}", f"e3a_mlp/{model}"]),
                              ("e3b", [f"e3b_{o}/{model}" for o in heads.OBJECTIVES])):
            primaries[f"{family}/{model}"] = max(names, key=lambda n: heads.cv_key(chosen[n]["cv"], names.index(n)))
    return chosen, primaries, screen


def _matrix(matrices, candidate):
    source = candidate["input"]
    if source["kind"] == "representation":
        return matrices[f"{source['model']}/{source['representation']}"]
    if source["kind"] == "decision_logit":
        return matrices[f"decision/{source['model']}"]
    return matrices[source["kind"]]


def _gain(reference, candidate):
    return {"cross_pair_auc": heads.cross_pair_auc(candidate) - heads.cross_pair_auc(reference),
            "recall_at_fpr_0.15": heads.recall_at_fpr(candidate, heads.CAP) - heads.recall_at_fpr(reference, heads.CAP)}


def analysis(root, state, store, check):
    import torch
    from safetensors.torch import save_file

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    torch.use_deterministic_algorithms(True)
    plan, examples, layouts, folds, historical = (state[k] for k in ("plan", "examples", "layouts", "folds", "historical"))
    binding = canonical_sha256(plan)
    matrices = {}
    for model in features.MODELS:
        for split in features.SPLITS:
            loaded = store.load(model, split, examples[split])
            matrices.setdefault(f"decision/{model}", {})[split] = loaded["decision_logprobs"]
            for rep in features.representation_names():
                matrices.setdefault(f"{model}/{rep}", {})[split] = loaded[rep]
    for kind in ("lexical", "length"):
        matrices[kind] = {split: shortcut_matrix(kind, examples[split], layouts) for split in features.SPLITS}
    agreement = {split: consistency(store, examples[split], historical[split]) for split in historical}
    cache = CvCache(root / "cv.checkpoint.jsonl", binding)
    chosen, primaries, screen = candidates(state, matrices, cache, check)

    rows, fitted = {"validation": {}, "development": {}}, {}
    train = examples["train"]
    for name, candidate in chosen.items():
        check(0, 0)
        if candidate["spec"] is not None:
            fitted[name] = heads.refit(candidate["spec"], _matrix(matrices, candidate)["train"], train)
            path = root / "heads" / f"{name.replace('/', '--')}.safetensors"
            if not path.exists():
                path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                save_file(heads.head_state(*fitted[name]), str(path),
                          metadata={"binding": binding, "candidate": name, "spec": heads.spec_id(candidate["spec"]),
                                    "input": json.dumps(candidate["input"], sort_keys=True)})

    def score(name, split):
        candidate = chosen[name]
        if name == REFERENCE:
            values = [[r["logprob"][d] for d in scores.DECISIONS] for r in historical[split]]
        elif candidate["spec"] is None:
            values = _matrix(matrices, candidate)[split].tolist()
        else:
            model, mean, scale = fitted[name]
            values = heads.predict(model, (_matrix(matrices, candidate)[split] - mean) / scale).tolist()
        return heads.rows_for(examples[split], values)

    cases = {split: case_list(examples[split]) for split in ("validation", "development")}
    selection_path = root / "selection.json"
    if selection_path.exists():
        selection = archive.read(selection_path)
        if (selection.get("plan_sha256") != binding or selection["primaries"] != primaries
                or {n: c["spec"] for n, c in selection["candidates"].items()} != {n: c["spec"] for n, c in chosen.items()}):
            raise ValueError("the frozen selection differs from the plan's training cross-validation")
        rows["validation"] = {name: score(name, "validation") for name in chosen}
    else:
        rows["validation"] = {name: score(name, "validation") for name in chosen}
        frozen = {}
        for name, candidate in chosen.items():
            bias = heads.validation_bias(rows["validation"][name])
            frozen[name] = {**candidate, "finding_bias": bias,
                            "validation": heads.evaluate(rows["validation"][name], cases["validation"], bias)}
        advancement = {}
        for primary, name in primaries.items():
            gain = _gain(rows["validation"][REFERENCE], rows["validation"][name])
            advancement[primary] = {
                "candidate": name, "gain": {k: heads.r4(v) for k, v in gain.items()},
                "meets": {k: round(gain[k], 4) >= TARGETS[k] for k in TARGETS},
                "advance": all(round(gain[k], 4) >= TARGETS[k] for k in TARGETS),
                "paired_95": heads.paired_intervals(cases["validation"], rows["validation"][REFERENCE], rows["validation"][name]),
            }
        selection = {"protocol": VERSION, "plan_sha256": binding, "frozen_before_development": True,
                     "reference": REFERENCE, "linear_screen_cv": screen, "candidates": frozen,
                     "primaries": primaries, "advancement": advancement}
        e2plus._publish(selection_path, selection)
    print(f"E3 selection frozen before Development: {selection_path}", flush=True)

    rows["development"] = {name: score(name, "development") for name in chosen}
    development = {name: heads.evaluate(rows["development"][name], cases["development"], selection["candidates"][name]["finding_bias"])
                   for name in chosen}

    def paired(reference, candidate):
        return {split: heads.paired_intervals(cases[split], rows[split][reference], rows[split][candidate])
                for split in ("validation", "development")}

    transfer = {primary: {"candidate": name, "development_paired_95": paired(REFERENCE, name)["development"]}
                for primary, name in primaries.items()}
    pair_objective = {model: {"cv": {o: chosen[f"e3b_{o}/{model}"]["cv"]["mean"] for o in heads.OBJECTIVES},
                              "classification_pair_minus_classification": paired(f"e3b_classification/{model}",
                                                                                 f"e3b_classification_pair/{model}")}
                      for model in features.MODELS}
    e2_head, foundation_head = primaries["e3a/e2_step200"], primaries["e3a/foundation"]
    attribution = {
        "head_only_on_e2_weights": {"comparison": f"{e2_head} minus {REFERENCE}", **paired(REFERENCE, e2_head)},
        "adapter_representation": {"comparison": f"{e2_head} minus {foundation_head}", **paired(foundation_head, e2_head)},
        "foundation_head_versus_e2": {"comparison": f"{foundation_head} minus {REFERENCE}", **paired(REFERENCE, foundation_head)},
        "statement": "frozen weights; a gain over the E2 decision logits is a head-only gain, and the E2-versus-foundation "
                     "head difference is what the E2 adapter changed in the representation",
    }
    long_term = {primary: {split: {"recall": m["recall"] >= LONG_TERM["recall"], "precision": (m["precision"] or 0) >= LONG_TERM["precision"],
                                   "false_positive_rate": m["false_positive_rate"] <= LONG_TERM["false_positive_rate"],
                                   "cross_pair_auc": (m["cross_pair_auc"] or 0) >= LONG_TERM["cross_pair_auc"]}
                         for split, m in (("validation", selection["candidates"][name]["validation"]), ("development", development[name]))}
                 for primary, name in primaries.items()}
    result = {
        "status": "completed", "protocol": VERSION, "plan_sha256": binding,
        "selection_sha256": archive.digest(selection_path), "git": plan["git"]["commit"],
        "scope": {"weights_changed": False, "authored_e2plus_examples": "excluded"},
        "historical_e2_reference": {
            "validation": {k: heads.r4(v) for k, v in heads.discrimination(rows["validation"][REFERENCE]).items()},
            "development": {k: heads.r4(v) for k, v in heads.discrimination(rows["development"][REFERENCE]).items()},
            "extracted_decision_logit_consistency": agreement},
        "cv": {"linear_screen": selection["linear_screen_cv"],
               "candidates": {n: c["cv"]["mean"] for n, c in selection["candidates"].items()}},
        "primaries": selection["primaries"], "validation": {n: c["validation"] for n, c in selection["candidates"].items()},
        "advancement_validation": selection["advancement"], "development_exploratory": development,
        "development_transfer": transfer, "e3b_pair_objective": pair_objective, "attribution": attribution,
        "long_term_targets": {"targets": LONG_TERM, "met": long_term}, "notes": NOTES,
    }
    e2plus._publish(root / "shareable.json", {"binding_sha256": binding, "result": result,
                                              "result_sha256": canonical_sha256(result)})
    print(f"E3-A/B complete: {root / 'shareable.json'}", flush=True)


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


@contextmanager
def _exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"{root} is in use by another E3 process") from exc
        yield


def _work(args, root, budget, check=None):
    state = inputs(args.tokenizer_dir, budget)
    plan = state["plan"]
    e2plus._publish(root / "plan.json", plan)
    store = features.FeatureStore(root / "features", canonical_sha256(plan))
    if args.stage == "preflight":
        print(json.dumps({"status": "E3-A/B CPU plan verified", "plan_sha256": canonical_sha256(plan),
                          "examples": {s: plan["layouts"][s]["count"] for s in features.SPLITS},
                          "folds": plan["folds"]["folds"], "largest_component": plan["folds"]["largest_component"],
                          "estimate": plan["estimate"], "software_budget": budget}, sort_keys=True))
        return
    if args.stage == "report":
        if not all(store.complete(m, s, state["examples"][s]) for m in features.MODELS for s in features.SPLITS):
            raise ValueError("the CPU report needs complete features; run the approved GPU stage first")
        analysis(root, state, store, check or (lambda *_: None))
        return
    extract(root, state, store, check)
    analysis(root, state, store, check)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "report", "_worker"))
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--max-hours", type=float, default=DEFAULT_HOURS)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--elapsed-before", type=float)
    args = parser.parse_args(argv)
    try:
        cap = args.hourly_usd * args.max_hours if args.max_usd is None else args.max_usd
        budget = _limits(args.hourly_usd, args.max_hours, cap)
        root = safe_local_path(ROOT)
        if args.stage == "preflight":
            _work(args, root, budget)
            return 0
        if args.stage == "report":
            with _exclusive(root):
                _work(args, root, budget)
            return 0
        if os.environ.get(APPROVAL) != "1":
            raise ValueError(f"E3-A/B GPU execution requires its own approval ({APPROVAL}=1)")
        if args.stage == "run":
            dso2.guard_tree(root)
            if not (root / "plan.json").is_file():
                raise ValueError("run the E3 CPU preflight before GPU execution")
            if archive.read(root / "plan.json").get("budget") != budget:
                raise ValueError("budget differs from the verified CPU plan")
            if (root / "shareable.json").is_file():
                print(f"E3-A/B already complete: {root / 'shareable.json'}")
                return 0
            with locked_budget(root, cap, args.hourly_usd, args.max_hours, 60) as ledger:
                command = [sys.executable, "-B", "-m", "sentinel.eval.e3", "_worker", "--tokenizer-dir", str(args.tokenizer_dir),
                           "--hourly-usd", str(args.hourly_usd), "--max-hours", str(args.max_hours), "--max-usd", str(cap)]
                return ledger.run(command, "evaluation", VERSION)
        started = time.monotonic()
        if (args.seconds is None or not math.isfinite(args.seconds) or not 0 < args.seconds <= min(
                args.max_hours, cap / args.hourly_usd) * 3600 or args.elapsed_before is None
                or not math.isfinite(args.elapsed_before) or args.elapsed_before < 0):
            raise ValueError("invalid experiment budget reservation")
        active = (archive.read(root / "budget.json").get("active") or {})
        if active.get("stage") != "evaluation" or active.get("name") != VERSION or active.get("limit_seconds") != args.seconds:
            raise ValueError("E3 worker has no active supervisor reservation")
        stop = StopController()
        deadline = started + args.seconds

        def check(done, total):
            if stop.reason or time.monotonic() >= deadline:
                raise EvaluationIncomplete(stop.reason or "E3 shared time budget", done, total, str(root))

        signal.setitimer(signal.ITIMER_REAL, args.seconds)
        try:
            with stop.signals(print):
                _work(args, root, budget, check)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return 0
    except EvaluationIncomplete as exc:
        print(str(exc), file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        parser.exit(2, f"E3-A/B refused: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
