"""E2+ CPU audit, immutable matched training views, and separately authorized training."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from sentinel.garden import e2plus, e2plus_authored, e2plus_qualification, g1_regions, render
from sentinel.garden.code import normalized_tokens, shingles
from sentinel.garden.pipeline import file_sha256, load_config
from sentinel.garden.supervision import canonical_sha256
from sentinel.garden.v7_review import _read_private_json, publish_private_json
from sentinel.garden.v7_semantics import safe_local_path
from sentinel.train.config import E2_CONFIG, E2PLUS_ARMS, PROJECT_ROOT, load_train_config
from sentinel.train.data import IGNORE_INDEX, TASKS, batches, complete_pairs, encode_all, encoding_sha256, load_training_data

VERSION = "e2plus-matched-v1"
AUTHORED_VERSION = "e2plus-matched-authored-v2"
AUTHORED_ARMS = ("control", "data")
PRIMARY_STEP = 200
FINAL_STEP = 346
NEAR_DUPLICATE = 0.90


def config_for(arm, *, authored=False):
    if arm not in E2PLUS_ARMS:
        raise ValueError("unknown E2+ arm")
    config = load_train_config(PROJECT_ROOT / f"configs/train/qlora_ornith15_9b_e2plus_{arm}.yaml")
    if not authored:
        return config
    if arm not in AUTHORED_ARMS:
        raise ValueError("the authored qualification authorizes only the matched control and data arms")
    name = f"qsa-qlora-ornith15-9b-e2plus-authored-v2-{arm}"
    output = config.output_dir.with_name(name)
    digest = canonical_sha256({"source_config_sha256": config.sha256, "run_name": name, "output_dir": str(output)})
    return replace(config, sha256=digest, run_name=name, output_dir=output)


def load_base():
    config = load_config(e2plus.GARDEN)
    for path in (config.workdir, config.committed_dir, *(config.workdir / name for name in (
            "SHA256SUMS", "train.jsonl", "train.chat.jsonl", "train.patch.chat.jsonl", "validation.jsonl"))):
        safe_local_path(path)
    base = load_training_data(e2plus.GARDEN, tasks=TASKS, retain_records=True)
    if (base.sha256 != g1_regions.BASE_DATA_SHA256 or base.verified_records.manifest_sha256 != g1_regions.BASE_MANIFEST_SHA256
            or base.examples_by_task != {"train": {"detection": 2024, "patch": 734},
                                         "validation": {"detection": 146, "patch": 58}}):
        raise ValueError("E2+ needs the exact governed E2 full cohort")
    return base


def load_tokenizer(path):
    from transformers import AutoTokenizer
    from sentinel.train.g1 import verify_tokenizer_directory

    # A HF cache is normally symlinked. The existing pinned SHA verification
    # applies to all six tokenizer files; no Hub fallback / model load is allowed.
    path = safe_local_path(path)
    verify_tokenizer_directory(path, load_train_config(E2_CONFIG))
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def encode(tokenizer, examples):
    config = load_train_config(E2_CONFIG).data
    encoded, dropped = encode_all(tokenizer, examples, config.max_seq_len, config.end_of_turn)
    if dropped or len(encoded) != len(examples):
        raise ValueError(f"{len(dropped)} examples exceed E2's sequence budget; no truncation or exclusion")
    decision_shares(encoded)
    return encoded


def decision_shares(examples):
    groups = defaultdict(list)
    for e in examples:
        if e.task == "patch":
            continue
        if (e.task != "detection" or e.decision_index is None or not 1 <= e.decision_index < len(e.labels)
                or e.labels[e.decision_index] == IGNORE_INDEX):
            raise ValueError("a detection response has no supervised decision position")
        n = sum(value != IGNORE_INDEX for value in e.labels)
        if n < 2:
            raise ValueError("no supervised response tokens besides the decision")
        groups[e.decision].append(10 / (9 + n))
    return {k: {"rows": len(v), "legacy_min": min(v), "legacy_median": median(v), "legacy_max": max(v),
                "decision_share_v1": 0.20} for k, v in sorted(groups.items())}


def _token_lengths(encoded):
    return {"rows": len(encoded), "sum": sum(len(e.input_ids) for e in encoded),
            "median": median([len(e.input_ids) for e in encoded]), "max": max(len(e.input_ids) for e in encoded)}


def exposure_at_step(encoded, step, *, seed=1234, accumulation=16):
    remaining = step
    counts = defaultdict(Counter)
    if not encoded or step < 1:
        raise ValueError("exposure requires a nonempty encoded view and positive checkpoint step")
    for epoch in range(math.ceil(step / math.ceil(len(encoded) / accumulation))):
        order = batches(encoded, 1, epoch, seed)
        observed = order[:remaining * accumulation]
        for (row,) in observed:
            scope = "extra_slot" if row.record_id.startswith("e2plus-slot-") else "original_slot"
            bucket = counts[f"{scope}/{row.task}"]
            bucket["examples"] += 1
            bucket["tokens"] += len(row.input_ids)
            bucket["supervised_tokens"] += len(row.input_ids) - row.prompt_tokens
        remaining -= math.ceil(len(observed) / accumulation)
    if remaining:
        raise ValueError("unable to reproduce the optimizer exposure")
    return {k: dict(v) for k, v in sorted(counts.items())}


def _check_similarity(accepted, originals):
    base = defaultdict(list)
    for row in originals:
        language, code = row["input"]["language"], row["input"]["code"]
        tokens = normalized_tokens(language, code)
        base[language].append((row["record_id"], None, tokens, shingles(tokens)))
    for row in accepted:
        language = row["language"]
        tokens = normalized_tokens(language, row["code"])
        if not tokens:
            raise ValueError("new example has no normalized code tokens")
        units = shingles(tokens)
        for rid, pair, old_tokens, old in base[language]:
            same_pair = row["pair_id"] is not None and pair == row["pair_id"]
            common = len(units & old) if not same_pair else 0
            if tokens == old_tokens or (common and common >= NEAR_DUPLICATE * (len(units) + len(old) - common)):
                raise ValueError(f"duplicate or near-duplicate training examples: {row['record_id']}, {rid}")
        base[language].append((row["record_id"], row["pair_id"], tokens, units))


def match_slots(accepted, base_records, old_sizes, new_sizes):
    """Match complete pairs first, then standalone cases; no replay ID is reused.

    The same original rows remain in both arms. These IDs identify only the extra
    exposures. Prompt length is used for matching, never model scores or outcomes.
    """
    lookup = {r["record_id"]: r for r in base_records}
    availability = set(lookup)
    base_pairs = defaultdict(dict)
    for rid, pair in complete_pairs(base_records).items():
        row = lookup[rid]
        base_pairs[(row["input"]["language"], pair)][row["target"]["decision"]] = rid
    candidate_pairs, singletons = defaultdict(dict), []
    for r in accepted:
        if r["pair_id"]:
            candidate_pairs[(r["language"], r["pair_id"])][r["label"]["decision"]] = r["record_id"]
        else:
            singletons.append(r)
    slots = []
    labels = ("finding", "no_finding")
    for (language, _), group in sorted(candidate_pairs.items()):
        if set(group) != set(labels):
            raise ValueError("an accepted pair is incomplete")
        choices = [p for (lang, _), p in base_pairs.items()
                   if lang == language and set(p) == set(labels) and set(p.values()) <= availability]
        if not choices:
            raise ValueError(f"no distinct {language} E2 control pair for the accepted additions")
        def direction(v, f):
            return (v > f) - (v < f)

        wanted = direction(*(new_sizes[group[label]] for label in labels))
        best = min(choices, key=lambda p: (
            # Limit signed length shortcuts without altering or padding code.
            direction(*(old_sizes[p[label]] for label in labels)) != wanted,
            sum(abs(old_sizes[p[label]] - new_sizes[group[label]]) for label in labels),
            tuple(p[label] for label in labels),
        ))
        for label in labels:
            availability.remove(best[label])
            slots.append((best[label], group[label]))
    for row in sorted(singletons, key=lambda r: r["record_id"]):
        rid, language = row["record_id"], row["language"]
        decision = row["label"]["decision"]
        allowed = {"no_finding", "abstain"} if row.get("origin") == e2plus_authored.VERSION else {"no_finding"}
        if decision not in allowed:
            raise ValueError("standalone E2+ examples must be tested negative candidates")
        choices = [i for i in availability if lookup[i]["input"]["language"] == language
                   and lookup[i]["target"]["decision"] == decision]
        if not choices:
            raise ValueError(f"no distinct {language} E2 replay control for standalone {decision}")
        best = min(choices, key=lambda i: (abs(old_sizes[i] - new_sizes[rid]), i))
        availability.remove(best)
        slots.append((best, rid))
    return slots


def matched_views(base, accepted, tokenizer, *, authored=False):
    origins = {r["origin"] for r in accepted}
    if authored:
        if origins != {e2plus_authored.VERSION}:
            raise ValueError("authored matching requires qualified authored-v2 families only")
    else:
        if not origins <= {"upstream", "cleanroom"} or {
                r["language"] for r in accepted if r["pair_id"] and r["origin"] == "upstream"
        } != set(e2plus.LANGUAGES):
            raise ValueError("v1 freeze needs independently reviewed upstream pairs in all four languages")
        if len(accepted) > 450 or sum(1 for r in accepted if r["origin"] == "cleanroom") * 10 > len(accepted):
            raise ValueError("freeze exceeds 450 additions or the 10% standalone cleanroom cap")
    if len({r["record_id"] for r in accepted} | set(base.record_ids)) != len(accepted) + len(base.record_ids):
        raise ValueError("duplicate or existing E2 record identity")
    originals = base.verified_records.train
    _check_similarity(accepted, originals + base.verified_records.validation)
    old = encode(tokenizer, base.train)
    new = encode(tokenizer, [r["chat"] for r in accepted])
    validation = encode(tokenizer, base.validation)
    def prompt_sizes(values):
        return {e.record_id: e.prompt_tokens for e in values if e.task == "detection"}
    old_sizes, new_sizes = prompt_sizes(old), prompt_sizes(new)
    slots = match_slots(accepted, originals, old_sizes, new_sizes)
    old_chat = {r["record_id"]: r for r in base.train if r["task"] == "detection"}
    new_chat = {r["record_id"]: r["chat"] for r in accepted}
    old_enc = {e.record_id: e for e in old if e.task == "detection"}
    new_enc = {e.record_id: e for e in new}
    views, receipts = {}, {}
    for arm, chats, encoded, column in (
            ("control", old_chat, old_enc, 0), ("data", new_chat, new_enc, 1)):
        identifiers = [slot[column] for slot in slots]
        # An exposure has a distinct identity even if its governed original is
        # replayed. Only the ID in the metadata changes, not the E2 messages.
        # E2's epoch order hashes the task and ID, not the input order.
        # Use the same slot ID in both arms so patch and label exposure match
        # even before the first full epoch has completed.
        extra = [{**chats[rid], "record_id": f"e2plus-slot-{i:04d}"} for i, rid in enumerate(identifiers)]
        extra_encoded = [replace(encoded[rid], record_id=row["record_id"]) for rid, row in zip(identifiers, extra, strict=True)]
        train = base.train + extra
        ids = tuple(sorted(set(base.record_ids) | set(identifiers)))
        identity = canonical_sha256({"version": AUTHORED_VERSION if authored else VERSION,
                                     "base": base.sha256, "arm": arm, "train": train,
                                     "validation": base.validation, "slots": slots})
        stats = {"train": {**base.examples_by_task["train"], "detection": base.examples_by_task["train"]["detection"] + len(extra)},
                 "validation": base.examples_by_task["validation"]}
        digests = {"train": encoding_sha256(old + extra_encoded), "validation": encoding_sha256(validation)}
        views[arm] = replace(base, train=train, record_ids=ids, sha256=identity, examples_by_task=stats,
                             encoding_digests=digests)
        receipts[arm] = {"data_sha256": identity, "encoding_sha256": digests, "counts": stats,
                         "checkpoint_exposure": {str(step): exposure_at_step(old + extra_encoded, step)
                                                 for step in (PRIMARY_STEP, FINAL_STEP)},
                         "token_lengths": _token_lengths(old + extra_encoded),
                         "extra_token_lengths": _token_lengths(extra_encoded),
                         "extra_decision_shares": decision_shares(extra_encoded)}
    n = len(views["data"].train)
    per_epoch = math.ceil(n / 16)
    return views, {"views": receipts, "slot_sha256": canonical_sha256(slots), "slots": [list(slot) for slot in slots],
                   "prompt_match": {"median_absolute_delta": median([abs(old_sizes[a] - new_sizes[b]) for a, b in slots]),
                                    "max_absolute_delta": max(abs(old_sizes[a] - new_sizes[b]) for a, b in slots)},
                   "optimizer": {"examples_per_epoch": n, "steps_per_epoch": per_epoch, "steps": FINAL_STEP,
                                 "warmup_steps": int(FINAL_STEP * 0.03), "primary_step": PRIMARY_STEP,
                                 "primary_examples": n + (PRIMARY_STEP - per_epoch) * 16
                                 if per_epoch <= PRIMARY_STEP else PRIMARY_STEP * 16}}


def _private_file(path):
    path = safe_local_path(path)
    if not path.is_file():
        raise ValueError(f"missing local {path.name}")
    return path


def _freeze_git():
    from sentinel.train.trainer import git_state

    git = git_state(PROJECT_ROOT)
    if not git["commit"] or git["dirty"]:
        raise ValueError("use a clean committed checkout to freeze matched E2+ inputs")
    return git


def freeze_inputs(rights, reviews, tokenizer_dir):
    git = _freeze_git()
    rights, reviews, tokenizer_dir = safe_local_path(rights), _private_file(reviews), safe_local_path(tokenizer_dir)
    rights = _private_file(rights)
    # Bind the original review and rights bytes before and after interpretation.
    paths = {"rights": str(rights), "reviews": str(reviews), "tokenizer_dir": str(tokenizer_dir)}
    input_hashes = {"rights": file_sha256(rights), "reviews": file_sha256(reviews)}
    preview, summary = e2plus.review_rows(rights)
    accepted = e2plus.accepted_examples(preview, _read_private_json(reviews), summary["intake_sha256"])
    if input_hashes != {"rights": file_sha256(rights), "reviews": file_sha256(reviews)}:
        raise ValueError("inputs changed during E2+ verification")
    views, plan = matched_views(load_base(), accepted, load_tokenizer(tokenizer_dir))
    return views, {"version": VERSION, "base_data_sha256": g1_regions.BASE_DATA_SHA256, "git": git,
                   "catalog_sha256": summary["intake_sha256"], "cleanroom_sha256": summary["cleanroom_sha256"],
                   "configs": {arm: config_for(arm).sha256 for arm in E2PLUS_ARMS},
                   "local_inputs": paths, "input_sha256": input_hashes, "plan": plan}


def authored_package(verification):
    verification = _private_file(verification)
    digest = file_sha256(verification)
    package = e2plus_qualification.prepare(_read_private_json(verification), digest)
    if file_sha256(verification) != digest:
        raise ValueError("authored verification report changed during preparation")
    return package


def freeze_authored(verification, reviews, authorization, tokenizer_dir):
    git = _freeze_git()
    inputs = {name: _private_file(path) for name, path in (
        ("verification", verification), ("reviews", reviews), ("authorization", authorization))}
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    package = authored_package(inputs["verification"])
    accepted, qualification = e2plus_qualification.qualify(
        package, _read_private_json(inputs["reviews"]), _read_private_json(inputs["authorization"]), hashes["reviews"])
    if (package["bindings"]["verification_sha256"] != hashes["verification"]
            or hashes != {name: file_sha256(path) for name, path in inputs.items()}):
        raise ValueError("authored qualification inputs changed during verification")

    tokenizer_dir = safe_local_path(tokenizer_dir)
    views, plan = matched_views(load_base(), accepted, load_tokenizer(tokenizer_dir), authored=True)
    return views, {"version": AUTHORED_VERSION, "base_data_sha256": g1_regions.BASE_DATA_SHA256, "git": git,
                   "manifest_sha256": package["bindings"]["manifest_sha256"], "qualification": qualification,
                   "configs": {arm: config_for(arm, authored=True).sha256 for arm in AUTHORED_ARMS},
                   "local_inputs": {**{name: str(path) for name, path in inputs.items()}, "tokenizer_dir": str(tokenizer_dir)},
                   "input_sha256": hashes, "plan": plan}


def _reproduce(path, digest):
    if path is None or not isinstance(digest, str) or not e2plus.SHA256.fullmatch(digest):
        raise ValueError("E2+ requires the frozen readiness path and file SHA256")
    path = _private_file(path)
    if path.stat().st_size > 4_000_000:
        raise ValueError("readiness receipt size exceeds limit")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("readiness receipt hash or size mismatch")
    receipt = json.loads(raw)
    if receipt.get("version") == AUTHORED_VERSION:
        freeze, fields = freeze_authored, {"verification", "reviews", "authorization", "tokenizer_dir"}
    elif receipt.get("version") == VERSION:
        freeze, fields = freeze_inputs, {"rights", "reviews", "tokenizer_dir"}
    else:
        raise ValueError("unknown E2+ readiness version")
    if set(receipt.get("local_inputs", {})) != fields:
        raise ValueError("invalid E2+ readiness receipt")
    paths = {k: Path(v) for k, v in receipt["local_inputs"].items()}
    views, actual = freeze(**paths)
    return views, receipt, actual


def load_frozen(path, digest):
    views, receipt, actual = _reproduce(path, digest)
    if actual != receipt:
        raise ValueError("E2+ readiness does not reproduce from current governance, data and tokenizer")
    return views, receipt


def _is_ancestor(ancestor, descendant):
    import subprocess

    done = subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, descendant], cwd=PROJECT_ROOT,
                          capture_output=True, timeout=30, check=False)
    if done.returncode not in (0, 1):
        raise ValueError("the frozen readiness commit is not in local Git history; fetch the complete branch")
    return done.returncode == 0


def load_frozen_for_evaluation(path, digest):
    """Re-verify a frozen receipt from a later, clean evaluation commit; returns the evaluation Git state.

    Training keeps `load_frozen`, which binds the exact freeze commit. An evaluation implemented after
    training reproduces every other receipt field exactly from the same governed inputs with the current
    code, and keeps the receipt's own commit as training provenance. That commit must be a clean ancestor
    of the clean evaluation checkout. The receipt is never rewritten.
    """
    views, receipt, actual = _reproduce(path, digest)
    frozen, current = receipt.get("git"), actual["git"]
    if {k: v for k, v in actual.items() if k != "git"} != {k: v for k, v in receipt.items() if k != "git"}:
        raise ValueError("E2+ readiness does not reproduce from current governance, data and tokenizer")
    if (not isinstance(frozen, dict) or set(frozen) != {"commit", "dirty"} or frozen["dirty"] is not False
            or not isinstance(frozen["commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", frozen["commit"])
            or not _is_ancestor(frozen["commit"], current["commit"])):
        raise ValueError("the frozen readiness commit must be a clean ancestor of the clean evaluation checkout")
    return views, receipt, current


def bound_arm(arm, views, receipt, digest):
    authored = receipt.get("version") == AUTHORED_VERSION
    if arm not in (AUTHORED_ARMS if authored else E2PLUS_ARMS):
        raise ValueError("unknown E2+ arm")
    view = views["control" if arm == "control" else "data"]
    binding = {"arm": arm, "pairing_sha256": receipt["plan"]["slot_sha256"],
               "base_data_sha256": g1_regions.BASE_DATA_SHA256}
    if authored:
        binding["authored_manifest_sha256"] = receipt["manifest_sha256"]
    return replace(view, readiness_sha256=digest, e2plus=binding)


def load_arm(config, path, digest):
    if config.e2plus_arm not in E2PLUS_ARMS:
        raise ValueError("use a frozen E2+ arm configuration")
    views, receipt = load_frozen(path, digest)
    expected = config_for(config.e2plus_arm, authored=receipt.get("version") == AUTHORED_VERSION)
    if config != replace(expected, path=config.path):
        raise ValueError("use the frozen E2+ arm configuration for this readiness version")
    return bound_arm(config.e2plus_arm, views, receipt, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "freeze", "authored-prepare", "authored-freeze", "dry-run", "train"))
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--rights", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--out", type=Path, default=e2plus.HOME_DIR / "preflight.json")
    parser.add_argument("--arm", choices=E2PLUS_ARMS)
    parser.add_argument("--authored-v2", action="store_true")
    parser.add_argument("--readiness", type=Path)
    parser.add_argument("--readiness-sha256")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at-step", type=int, choices=(PRIMARY_STEP,))
    args = parser.parse_args(argv)
    try:
        if args.stage not in {"dry-run", "train"} and any((
                args.arm, args.authored_v2, args.readiness, args.readiness_sha256, args.resume, args.stop_at_step)):
            parser.error("training options are only available for the dry-run and training stages")
        if args.stage != "train" and (args.resume or args.stop_at_step):
            parser.error("--resume and --stop-at-step apply only to training")
        if args.stage in {"dry-run", "train"}:
            if not args.arm or any((args.tokenizer_dir, args.rights, args.reviews, args.verification, args.authorization)):
                parser.error("use an explicit arm and existing readiness for the dry-run or training")
            config = config_for(args.arm, authored=args.authored_v2)
            if args.stage == "train":
                from sentinel.train.trainer import train

                result = train(config, None, resume=args.resume, project_root=PROJECT_ROOT,
                               e2plus_readiness=args.readiness, e2plus_readiness_sha256=args.readiness_sha256,
                               stop_at_step=args.stop_at_step)
                print(f"{result['status']} {args.arm} at step {result['state']['step']}")
                return
            data = load_arm(config, args.readiness, args.readiness_sha256)
            print(json.dumps({"arm": args.arm, "data_sha256": data.sha256, "counts": data.examples_by_task,
                              "readiness_sha256": data.readiness_sha256, "weights_loaded": False}, sort_keys=True))
            return
        out = safe_local_path(args.out)
        out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if args.stage == "authored-prepare":
            if not args.verification or any((args.authorization, args.reviews, args.rights, args.tokenizer_dir)):
                parser.error("authored-prepare requires only the isolated --verification report and an output path")
            package = authored_package(args.verification)
            publish_private_json(package, out)
            print(json.dumps({"candidate_families": len(package["families"]),
                              "candidate_records": sum(len(e["members"]) for e in package["families"].values()),
                              "eligible_training": 0, "bindings": package["bindings"]}, sort_keys=True))
            return
        if not args.tokenizer_dir:
            parser.error("preflight and freeze require --tokenizer-dir")
        if args.stage in {"freeze", "authored-freeze"}:
            if args.stage == "freeze":
                if not args.rights or not args.reviews or args.verification or args.authorization:
                    raise ValueError("v1 freeze requires separate rights approval and completed semantic reviews")
                _, receipt = freeze_inputs(args.rights, args.reviews, args.tokenizer_dir)
            else:
                if args.rights or not (args.verification and args.reviews and args.authorization):
                    raise ValueError("authored-freeze requires verification, family reviews and separate owner authorization")
                _, receipt = freeze_authored(args.verification, args.reviews, args.authorization, args.tokenizer_dir)
            publish_private_json(receipt, out)
            summary = {"readiness_sha256": file_sha256(out), "optimizer": receipt["plan"]["optimizer"],
                       "prompt_match": receipt["plan"]["prompt_match"], "views": receipt["plan"]["views"]}
            if "qualification" in receipt:
                summary["qualification"] = receipt["qualification"]
            print(json.dumps(summary, sort_keys=True))
        else:
            if args.reviews or args.verification or args.authorization:
                raise ValueError("use the separate freeze stage to process completed reviewer decisions")
            rows, summary = e2plus.review_rows(args.rights)
            base = load_base()
            tokenizer = load_tokenizer(args.tokenizer_dir)
            summary["baseline_sha256"] = base.sha256
            summary["baseline"] = {name: _token_lengths(encode(tokenizer, examples)) for name, examples in (
                ("train", base.train), ("validation", base.validation))}
            # No provisional advisory supervision/token claims. Test just the
            # authored candidates' current proposals, then re-encode actual accepted reviews at freeze.
            preview = [render.to_chat_example({
                "record_id": r["record_id"], "input": {"language": r["language"], "context": "",
                    "file": "snippet." + e2plus.LANGUAGES[r["language"]], "code": r["code"]},
                "target": {"decision": "no_finding", "evidence": r["proposed_evidence"]}})
                for r in rows if r["origin"] == "cleanroom"]
            summary["cleanroom_tokens"] = _token_lengths(encode(tokenizer, preview))
            summary["activation_ready"] = False
            summary["required_next"] = "source rights and independent semantic review, then immutable paired freeze"
            publish_private_json(summary, out)
            print(json.dumps(summary, sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        # Project-authored error messages carry no raw source. Don't print
        # unknown exception details, which may contain a JSON schema input.
        message = str(exc) if type(exc) is ValueError or isinstance(exc, e2plus.IntakeError) else type(exc).__name__
        parser.exit(2, f"E2+ refused: {message}\n")


if __name__ == "__main__":
    main()
