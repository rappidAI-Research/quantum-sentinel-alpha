"""E3-C: discriminative continuation of the historical E2 Step-200 adapter (prepared; separately approved).

The E2 Step-200 LoRA is loaded trainable and verified tensor-exact; a new random adapter is never used. A
linear classification head reads the representation that E3-A/B selected, using the same layer, pooling
and function as at inference, and starts from the E3-A/B linear head. The original E2 generative loss
(decision-token weight 10) stays in the objective so generation remains available. There are two arms:
classification, and classification plus verified matched-pair ranking. The schedule is short, the learning
rate conservative, the checkpoints checksummed and resumable, and the checkpoint is selected on Validation
only. Training uses a BF16 foundation (not NF4) so the trained representation is the one evaluated, which
is a deliberate difference from E2's QLoRA training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil

from sentinel.eval import e3_features as features, e3_heads as heads
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.prompt import PROMPT_VERSION
from sentinel.train.config import PROJECT_ROOT

VERSION = "e3c-discriminative-continuation-v1"
ROOT = PROJECT_ROOT / "runs/train/e3c"
APPROVAL = "E3C_GPU_APPROVED"
ARMS = {"classification": 0.0, "classification_pair": 1.0}
HEAD_SOURCE = "e3a_linear/e2_step200"
SCHEDULE = {"max_steps": 60, "warmup_steps": 6, "examples_per_step": 16, "lora_learning_rate": 2e-5,
            "head_learning_rate": 1e-3, "max_grad_norm": 1.0, "save_every": 10, "generative_weight": 1.0,
            "decision_token_weight": 10.0, "seed": 1234}


# --------------------------------------------------------------------------------------------
# Head, units and losses
# --------------------------------------------------------------------------------------------


def make_head(state):
    """A linear head on standardized representations, initialized from an E3-A/B head file."""
    import torch

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", state["standardize.mean"].float().clone())
            self.register_buffer("scale", state["standardize.scale"].float().clone())
            weight = state["head.weight"].float()
            self.linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
            with torch.no_grad():
                self.linear.weight.copy_(weight)
                self.linear.bias.copy_(state["head.bias"].float())

        def forward(self, representation):
            return self.linear((representation.float() - self.mean) / self.scale)

    return Head()


def training_units(encoded, pairs):
    """Verified pairs as (vulnerable, fixed) units; every other detection example alone."""
    by_id = {e.record_id: e for e in encoded}
    taken, units = set(), []
    for vulnerable, fixed in pairs:
        if by_id[vulnerable].decision != "finding" or by_id[fixed].decision != "no_finding":
            raise ValueError("a training pair is not a verified vulnerable/fixed pair")
        units.append((f"pair:{vulnerable}", [by_id[vulnerable], by_id[fixed]]))
        taken |= {vulnerable, fixed}
    units += [(f"case:{e.record_id}", [e]) for e in encoded if e.record_id not in taken]
    return units


def epoch_order(units, epoch, seed):
    return sorted(units, key=lambda u: hashlib.sha256(f"{seed}\x00{epoch}\x00{u[0]}".encode()).hexdigest())


def representations(hidden_states, setting, layouts):
    import torch

    layer = hidden_states[setting["layer_index"]]
    return torch.stack([features.pooled(layer[row], layout)[setting["pooling"]] for row, layout in enumerate(layouts)])


def unit_loss(model, head, batch, layouts, setting, pad_id):
    """Classification (+ matched-pair ranking for a pair unit) + the original E2 generative loss."""
    import torch
    import torch.nn.functional as F
    from sentinel.train.trainer import _to_tensors, example_losses

    device = head.linear.weight.device
    inputs = _to_tensors(batch, pad_id, device)
    out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], output_hidden_states=True,
                use_cache=False)
    logits = head(representations(out.hidden_states, setting, layouts))
    labels = torch.tensor([heads.DECISIONS.index(e.decision) for e in batch], device=device)
    parts = {"classification": F.cross_entropy(logits, labels)}
    total = parts["classification"]
    if setting["pair_weight"] and len(batch) == 2:
        parts["pair"] = heads.pair_loss(logits, torch.tensor([[0, 1]], device=device))
        total = total + setting["pair_weight"] * parts["pair"]
    if setting["generative_weight"]:
        losses = example_losses(out.logits, inputs["labels"], batch, setting["decision_token_weight"])
        parts["generative"] = torch.stack([loss for loss, _ in losses]).mean()
        total = total + setting["generative_weight"] * parts["generative"]
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("nonfinite E3-C loss")
    return total, {k: float(v.detach()) for k, v in parts.items()}


def trainable_lora(model):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not named or any("lora_" not in n for n, _ in named):
        raise ValueError("only LoRA parameters may be trainable in the language model")
    return [p for _, p in named]


def optimizer_for(model, head, schedule):
    import torch

    optimizer = torch.optim.AdamW([
        {"params": trainable_lora(model), "lr": schedule["lora_learning_rate"], "name": "lora"},
        {"params": list(head.parameters()), "lr": schedule["head_learning_rate"], "name": "head"},
    ], weight_decay=0.0)
    check_registration(model, head, optimizer)
    return optimizer


def check_registration(model, head, optimizer):
    registered = [id(p) for group in optimizer.param_groups for p in group["params"]]
    expected = {id(p) for p in trainable_lora(model)} | {id(p) for p in head.parameters()}
    if len(registered) != len(set(registered)) or set(registered) != expected:
        raise ValueError("optimizer parameters differ from exactly the trainable LoRA and head parameters")


def schedule_factor(schedule):
    def factor(step):
        if step < schedule["warmup_steps"]:
            return (step + 1) / schedule["warmup_steps"]
        progress = (step - schedule["warmup_steps"]) / max(1, schedule["max_steps"] - schedule["warmup_steps"])
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return factor


def gradient_norms(model, head):
    import torch

    def norm(params):
        grads = [p.grad.float() for p in params if p.grad is not None]
        return float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else 0.0

    lora = trainable_lora(model)
    return {"lora": norm(lora), "head": norm(list(head.parameters())), "lora_tensors": len(lora),
            "lora_tensors_with_gradient": sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in lora)}


def score_rows(model, head, rows, layouts, setting):
    """Prompt-only forward, exactly as at inference; returns E3 score rows."""
    import torch

    device = head.linear.weight.device
    was_training = model.training
    model.eval()
    head.eval()
    values = []
    with torch.no_grad():
        for row in rows:
            layout = layouts[row["id"]]
            out = model(input_ids=torch.tensor([layout["input_ids"]], device=device), use_cache=False,
                        output_hidden_states=True, **features._keep_last(model))
            rep = representations(out.hidden_states, setting, [layout])
            values.append(torch.log_softmax(head(rep), dim=-1)[0].tolist())
    if was_training:
        model.train()
        head.train()
    return heads.rows_for(rows, values)


# --------------------------------------------------------------------------------------------
# Checksummed resumable checkpoints
# --------------------------------------------------------------------------------------------


def _checkpoints(output):
    folder = output / "checkpoints"
    return sorted(p for p in folder.glob("step-*") if p.is_dir() and not p.name.endswith(".tmp")) if folder.is_dir() else []


def save_checkpoint(output, model, head, optimizer, scheduler, state, provenance):
    import torch
    from safetensors.torch import save_file
    from sentinel.eval.patch import PATCH_PROMPT_VERSION
    from sentinel.train.trainer import CHECKSUMS, _file_digests, save_adapter, verify_checkpoint_files

    path = output / "checkpoints" / f"step-{state['step']:06d}"
    if path.exists():
        verify_checkpoint_files(path)
        return path
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    save_adapter(model, tmp / "adapter")
    (tmp / "adapter" / "training_run.json").write_text(json.dumps({
        "base_model": provenance["base_model"], "base_revision": provenance["base_revision"],
        "prompt_version": PROMPT_VERSION, "patch_prompt_version": PATCH_PROMPT_VERSION, "checkpoint_step": state["step"],
        "e3c": {k: provenance[k] for k in ("version", "arm", "init_adapter_weights_sha256", "e3ab_shareable_sha256",
                                            "head_source", "representation")},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(tmp / "head.safetensors"))
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp / "trainer_state.pt")
    (tmp / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
    (tmp / "state.json").write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    (tmp / CHECKSUMS).write_text(json.dumps(_file_digests(tmp), indent=2, sort_keys=True), encoding="utf-8")
    tmp.rename(path)
    return path


def load_checkpoint(path, model, head, optimizer, scheduler, provenance):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from sentinel.train.trainer import verify_checkpoint_files

    verify_checkpoint_files(path)
    if json.loads((path / "provenance.json").read_text(encoding="utf-8")) != provenance:
        raise ValueError(f"{path} was written by a different E3-C configuration")
    set_peft_model_state_dict(model, load_file(str(path / "adapter" / "adapter_model.safetensors")))
    head.load_state_dict({k: v.to(head.linear.weight.device) for k, v in load_file(str(path / "head.safetensors")).items()})
    blob = torch.load(path / "trainer_state.pt", weights_only=True)
    optimizer.load_state_dict(blob["optimizer"])
    scheduler.load_state_dict(blob["scheduler"])
    random.setstate(blob["python_rng"])
    torch.set_rng_state(blob["torch_rng"])
    if blob["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(blob["cuda_rng"])
    return json.loads((path / "state.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------
# Training loop (model-agnostic; the GPU entry point only loads the pinned model)
# --------------------------------------------------------------------------------------------


def run_training(model, head, units, layouts, validation, setting, schedule, output, provenance, pad_id, check=lambda: None):
    import torch

    optimizer = optimizer_for(model, head, schedule)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule_factor(schedule))
    state = {"step": 0, "epoch": 0, "position": 0, "history": [], "evaluations": []}
    existing = _checkpoints(output)
    if existing:
        state = load_checkpoint(existing[-1], model, head, optimizer, scheduler, provenance)
    model.train()
    head.train()
    params = trainable_lora(model) + list(head.parameters())
    while state["step"] < schedule["max_steps"]:
        order = epoch_order(units, state["epoch"], schedule["seed"])
        while state["position"] < len(order) and state["step"] < schedule["max_steps"]:
            optimizer.zero_grad(set_to_none=True)
            seen, totals = 0, Counter()
            while seen < schedule["examples_per_step"] and state["position"] < len(order):
                check()
                _, batch = order[state["position"]]
                loss, parts = unit_loss(model, head, batch, [layouts[e.record_id] for e in batch], setting, pad_id)
                (loss * len(batch) / schedule["examples_per_step"]).backward()
                state["position"] += 1
                seen += len(batch)
                totals.update({k: v * len(batch) for k, v in parts.items()})
            norms = gradient_norms(model, head)
            if not all(math.isfinite(norms[k]) for k in ("lora", "head")) or not norms["lora_tensors_with_gradient"] or not norms["head"]:
                raise FloatingPointError(f"invalid gradient flow at step {state['step'] + 1}: {norms}")
            torch.nn.utils.clip_grad_norm_(params, schedule["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            state["step"] += 1
            state["history"].append({"step": state["step"], "examples": seen, "learning_rates": [g["lr"] for g in optimizer.param_groups],
                                     "losses": {k: round(v / seen, 6) for k, v in totals.items()}, "gradient_norms": norms})
            if state["step"] % schedule["save_every"] == 0 or state["step"] == schedule["max_steps"]:
                rows = score_rows(model, head, validation, layouts, setting)
                state["evaluations"].append({"step": state["step"], **{k: heads.r4(v) for k, v in heads.discrimination(rows).items()}})
                save_checkpoint(output, model, head, optimizer, scheduler, state, provenance)
        if state["position"] >= len(order):
            state["epoch"] += 1
            state["position"] = 0
    best = max(state["evaluations"], key=lambda e: (e["cross_pair_auc"] or 0.0, e["recall_at_fpr_0.15"] or 0.0, -e["step"]))
    selection = {"protocol": VERSION, "arm": provenance["arm"], "selected_step": best["step"],
                 "criterion": "validation cross-pair AUC, then recall at 15% FPR, then the earlier step",
                 "evaluations": state["evaluations"], "provenance_sha256": canonical_sha256(provenance)}
    path = output / "selection.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != selection:
            raise ValueError("the E3-C checkpoint selection differs from the immutable earlier selection")
    else:
        path.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return selection


# --------------------------------------------------------------------------------------------
# GPU entry points (separately approved; never started automatically)
# --------------------------------------------------------------------------------------------


def prepare(e3ab_sha256, tokenizer_dir, arm):
    """CPU: bind the inspected E3-A/B result, the E2 adapter, the encoded training units and Validation."""
    from safetensors.torch import load_file
    from sentinel.eval import dso2_archive as archive, e3, g0, g1_compatibility
    from sentinel.garden.v7_semantics import safe_local_path
    from sentinel.train.data import encode_all

    if arm not in ARMS:
        raise ValueError(f"unknown E3-C arm {arm!r}")
    root = safe_local_path(e3.ROOT)
    if not (root / "shareable.json").is_file() or archive.digest(root / "shareable.json") != e3ab_sha256:
        raise ValueError("E3-C requires the exact inspected E3-A/B shareable result")
    selection = archive.read(root / "selection.json")
    candidate = selection["candidates"][HEAD_SOURCE]
    head_path = root / "heads" / f"{HEAD_SOURCE.replace('/', '--')}.safetensors"
    head_state = load_file(str(head_path))
    work = g0.inputs()
    base, e2 = work["base"], g0.load_train_config(g0.E2_CONFIG)
    tokenizer, tokens = g1_compatibility.load_tokenizer(safe_local_path(Path(tokenizer_dir)), offline=True)
    rows = features.training_examples(base)
    chats = {c["record_id"]: c for c in base.train if c["task"] == "detection"}
    encoded, dropped = encode_all(tokenizer, [chats[r["id"]] for r in rows], e2.data.max_seq_len, e2.data.end_of_turn)
    if dropped:
        raise ValueError("an E2 detection example exceeds the sequence budget")
    layouts = {r["id"]: features.prompt_layout(tokenizer, r) for r in rows}
    validation = [features.case_example(c, "validation") for c in work["cohorts"]["validation"].cases]
    layouts.update({r["id"]: features.prompt_layout(tokenizer, r) for r in validation})
    for e in encoded:  # training/inference consistency: the trained prompt is the scored prompt
        if e.input_ids[:e.prompt_tokens] != layouts[e.record_id]["input_ids"]:
            raise ValueError(f"{e.record_id}: training and inference prompts tokenize differently")
    pairs = [(rows[v]["id"], rows[f]["id"]) for v, f in features.complete_pairs(rows)]
    representation = candidate["input"]["representation"]
    provenance = {"version": VERSION, "arm": arm, "e3ab_shareable_sha256": e3ab_sha256, "e3ab_plan_sha256": selection["plan_sha256"],
                  "head_source": HEAD_SOURCE, "head_sha256": archive.digest(head_path), "representation": representation,
                  "init_adapter_weights_sha256": work["e2_identity"]["weights_sha256"], "base_model": e2.model_id,
                  "base_revision": e2.revision, "data_sha256": base.sha256, "schedule": SCHEDULE,
                  "objective": {"pair_weight": ARMS[arm], "generative_weight": SCHEDULE["generative_weight"],
                                "decision_token_weight": SCHEDULE["decision_token_weight"]},
                  "precision": "bfloat16 LoRA on the unquantized foundation"}
    return {"provenance": provenance, "head_state": head_state, "units": training_units(encoded, pairs), "layouts": layouts,
            "validation": validation, "work": work, "e2": e2, "tokens": tokens, "tokenizer": tokenizer,
            "representation": representation,
            "pad_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokens["stop_ids"][0]}


def load_model(e2, adapter):
    """The pinned BF16 foundation on GPU with the E2 Step-200 adapter loaded trainable, tensor-exact."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    from sentinel.train.trainer import verify_foundation

    verify_foundation(e2)
    model = AutoModelForCausalLM.from_pretrained(e2.model_id, revision=e2.revision, dtype=torch.bfloat16,
                                                 device_map={"": torch.cuda.current_device()}, local_files_only=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    weights = load_file(str(Path(adapter) / "adapter_model.safetensors"))
    loaded = get_peft_model_state_dict(model)
    if set(loaded) != set(weights) or any(not torch.equal(loaded[k].detach().cpu().to(weights[k].dtype), weights[k]) for k in weights):
        raise ValueError("the E2 Step-200 adapter was not loaded tensor-exact")
    return model


def train(args):
    import torch

    state = prepare(args.e3ab_shareable_sha256, args.tokenizer_dir, args.arm)
    output = ROOT / args.arm
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SCHEDULE["seed"])
    model = load_model(state["e2"], state["work"]["e2_adapter"])
    head = make_head(state["head_state"]).to(torch.cuda.current_device())
    num_layers = model.config.get_text_config().num_hidden_layers
    layer, pooling = state["representation"].split(".")
    setting = {"layer_index": features.layer_indices(num_layers)[layer], "pooling": pooling,
               "pair_weight": ARMS[args.arm], "generative_weight": SCHEDULE["generative_weight"],
               "decision_token_weight": SCHEDULE["decision_token_weight"]}
    selection = run_training(model, head, state["units"], state["layouts"], state["validation"], setting, SCHEDULE,
                             output, state["provenance"], state["pad_id"])
    print(json.dumps({"status": "E3-C training complete", "arm": args.arm, "selected_step": selection["selected_step"]}))


def head_from_checkpoint(path):
    from safetensors.torch import load_file

    state = load_file(str(path / "head.safetensors"))
    return make_head({"standardize.mean": state["mean"], "standardize.scale": state["scale"],
                      "head.weight": state["linear.weight"], "head.bias": state["linear.bias"]})


def evaluate(args):
    """Selected checkpoint only: BF16 head metrics (Validation threshold, Development exploratory) and the
    generation, patch and coding regression of the continued adapter."""
    import time
    from sentinel.eval import e2plus, e3, g0 as g0eval, runner
    from sentinel.eval.coding_regression import coding_contract_sha256, tasks_sha256
    from sentinel.eval.execution import StopController
    from sentinel.train.trainer import verify_checkpoint_files

    state = prepare(args.e3ab_shareable_sha256, args.tokenizer_dir, args.arm)
    output = ROOT / args.arm
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    checkpoint = output / "checkpoints" / f"step-{selection['selected_step']:06d}"
    verify_checkpoint_files(checkpoint)
    if (json.loads((checkpoint / "provenance.json").read_text(encoding="utf-8")) != state["provenance"]
            or selection["provenance_sha256"] != canonical_sha256(state["provenance"])):
        raise ValueError("the selected E3-C checkpoint was written by a different configuration")
    work, e2, tokens = state["work"], state["e2"], state["tokens"]
    examples = {s: [features.case_example(c, s) for c in work["cohorts"][s].cases] for s in ("validation", "development")}
    layouts = {r["id"]: features.prompt_layout(state["tokenizer"], r) for items in examples.values() for r in items}
    backend = e3.E3Backend(e2, checkpoint / "adapter", tokens)
    backend.load()
    head = head_from_checkpoint(checkpoint).eval()  # CPU: the extracted representations are on CPU
    num_layers = backend._model.config.get_text_config().num_hidden_layers
    prefix = features.decision_prefix(backend._tokenizer)
    rows = {}
    for split, items in examples.items():
        values = []
        for row in items:
            reps, _ = features.forward_features(backend._model, layouts[row["id"]], prefix, tokens["e2_decision_token_ids"], num_layers)
            values.append(heads.predict(head, reps[state["representation"]][None])[0].tolist())
        rows[split] = heads.rows_for(items, values)
    backend = None
    g0eval.release_gpu()
    bias = heads.validation_bias(rows["validation"])
    reference = {s: heads.rows_for(examples[s], [[r["logprob"][d] for d in heads.DECISIONS] for r in work["reference"][s]["rows"]])
                 for s in examples}
    cases = {s: [{"case_id": r["id"], "pair_id": r["pair_id"], "expected_decision": r["expected"]} for r in items]
             for s, items in examples.items()}
    head_result = {s: {"metrics": heads.evaluate(rows[s], cases[s], bias),
                       "minus_historical_e2_decision_logits": heads.paired_intervals(cases[s], reference[s], rows[s])}
                   for s in examples}
    coding = work["coding"]
    plan = {"git": runner.git_state(), "arms": {args.arm: {"weights_sha256": backend_weights(checkpoint)}}, "tokenizer": tokens,
            "budget": {"hourly_usd": args.hourly_usd},
            "coding": {"count": len(coding.tasks), "tasks_sha256": tasks_sha256(coding.tasks),
                       "contract_sha256": coding_contract_sha256(coding.executor.describe())}}
    coding.preflight()
    regression = e2plus._evaluation_arm(output / "evaluation", plan, args.arm, e2, checkpoint / "adapter", work["cohorts"],
                                        work["patches"], coding, StopController(), time.monotonic() + args.max_hours * 3600)
    result = {"protocol": VERSION, "arm": args.arm, "selected_step": selection["selected_step"],
              "validation_selection": selection["evaluations"], "head": head_result,
              "generation_regression": {"development_generation": regression["generated"]["metrics"],
                                        "historical_e2_development_generation": work["e2_generation"]["metrics"],
                                        "calibration": regression["calibration"], "patch": regression["patch"],
                                        "coding": regression["coding"]},
              "note": "Validation selects the checkpoint and thresholds; Development is exploratory."}
    (output / "evaluation" / "shareable.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"E3-C evaluation complete: {output / 'evaluation' / 'shareable.json'}")


def backend_weights(checkpoint):
    return hashlib.sha256((checkpoint / "adapter" / "adapter_model.safetensors").read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "train", "evaluate"))
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--e3ab-shareable-sha256", required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--max-hours", type=float, default=3.0)
    args = parser.parse_args(argv)
    try:
        if args.stage == "preflight":
            state = prepare(args.e3ab_shareable_sha256, args.tokenizer_dir, args.arm)
            print(json.dumps({"status": "E3-C CPU preflight verified", "provenance_sha256": canonical_sha256(state["provenance"]),
                              "units": len(state["units"]), "pairs": sum(len(b) == 2 for _, b in state["units"]),
                              "representation": state["representation"], "schedule": SCHEDULE}, sort_keys=True))
            return 0
        if os.environ.get(APPROVAL) != "1":
            raise ValueError(f"E3-C GPU work requires its own approval ({APPROVAL}=1) after E3-A/B review")
        train(args) if args.stage == "train" else evaluate(args)
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as exc:
        message = str(exc) if type(exc) in (ValueError, FloatingPointError) else type(exc).__name__
        parser.exit(2, f"E3-C refused: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
