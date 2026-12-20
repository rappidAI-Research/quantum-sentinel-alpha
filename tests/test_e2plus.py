"""E2+ governance, tokenizer boundary, matched schedule and exact loss tests."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from sentinel.garden import e2plus as intake, render
from sentinel.garden.v7_review import publish_private_json
from sentinel.garden.v7_semantics import SemanticError
from sentinel.train import e2plus
from sentinel.train.data import EncodedExample, TrainingData, VerifiedRecords, batches

REVIEW_TIME = "2026-12-06T09:00:00+00:00"


@pytest.fixture(scope="module")
def catalog():
    return intake.catalog()


def row_pair(lang="python"):
    base = {"language": lang, "origin": "upstream", "pair_id": "pair", "binding_sha256": "a" * 64}
    return [{**base, "record_id": "finding", "label": {
        "decision": "finding", "cwe": "CWE-20", "start_line": 2, "end_line": 2},
             "code": "def sample(flag):\n    return flag\n"},
            {**base, "record_id": "corrected", "label": {"decision": "no_finding"},
             "code": "def sample(flag):\n    return flag is True\n"}]


def review(row):
    return {"record_id": row["record_id"], "binding_sha256": row["binding_sha256"], "status": "accepted",
            "actor": {"type": "human", "id": "test-fixture-reviewer"}, "timestamp": REVIEW_TIME,
            "attestation": "reviewed_visible_code_and_frozen_label", "scope": "visible_excerpt_only",
            "decision": row["label"]["decision"], "anchors": [[2, 2]],
            "evidence": "Line 2 returns the predicate without consulting any other module."}


def ledger(reviews):
    return {"version": intake.VERSION, "intake_sha256": "inventory", "reviews": reviews}


def test_catalog_is_bound_and_excludes_historical_roles(catalog):
    plan, pairs = catalog
    assert plan == json.loads((intake.AMENDMENT / "upstream-candidates.json").read_text())
    assert len(pairs) == 129
    assert len({r["record_id"] for g in pairs for r in g}) == 258
    assert sum(entry["priority"] for entry in plan["pairs"]) == 117
    assert plan["omitted_pair_groups"]["historical_split_overlap"] == 60
    assert all(intake._pair_check(pair) for pair in pairs)
    assert Counter(entry["source"] for entry in plan["pairs"]) == {
        "ghsa-osv-fix-commits": 103, "morefixes-cve-fix-commits": 26}
    assert len(intake.cleanroom()[0]) == 24


@pytest.mark.parametrize("role,split", [("external_benchmark", "train"), ("final_test", "holdout_reserved"),
                                         ("development", "validation"), (None, "temporal_quarantine")])
def test_shared_repo_or_alias_with_old_split_excludes_both(catalog, role, split):
    pair = deepcopy(catalog[1][0])
    prior = deepcopy(pair[0])
    prior["record_id"] = "old-protected"
    prior["evaluation_role"], prior["split"] = role, split
    # Different repo and code; an alias alone is sufficient.
    prior["provenance"]["repository_key"] = "elsewhere/elsewhere"
    prior["provenance"]["aliases"] = [pair[0]["provenance"]["advisory_id"].lower()]
    assert intake.select_pairs([[prior], pair])[0] == []


def test_rights_checked_before_cached_source(catalog, monkeypatch, tmp_path):
    pair = catalog[1][0]
    monkeypatch.setattr(intake, "OfflineGit", lambda *_: pytest.fail("unreviewed raw bytes read"))
    source = intake.registry_sources()
    assert intake.materialize_pair(pair, {}, source, tmp_path) == (None, "repository_not_reviewed")
    assert intake.materialize_pair(pair, {}, {}, tmp_path) == (None, "source_unregistered")


def test_offline_exact_cached_pair_and_license_revision(catalog, tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(upstream), *args], text=True).strip()

    git("init", "--quiet")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "user.name", "Fixture")
    license_file = upstream / "LICENSE"
    license_file.write_text("fixture license bytes\n")
    license_sha = hashlib.sha256(license_file.read_bytes()).hexdigest()
    example = upstream / "source.py"
    snippets = ["def describe():\n    return 'sample'\n", "def describe():\n    return 'example'\n"]
    revisions = []
    for text in snippets:
        example.write_text("# fixture header\n" + text)
        git("add", "source.py", "LICENSE")
        git("commit", "--quiet", "-m", "fixture")
        revisions.append(git("rev-parse", "HEAD"))
    pair = deepcopy(catalog[1][0])
    for item, snippet, revision in zip(pair, snippets, revisions, strict=True):
        item["label"].update(lines=2, language="python")
        if item["kind"] == "vulnerable":
            item["label"].update(start_line=2, end_line=2)
        item["provenance"].update(repository_key="sample/fixture", file_path="source.py",
                                  excerpt_revision=revision, vulnerable_revision=revisions[0], fixed_revision=revisions[1],
                                  content_sha256=hashlib.sha256(snippet.encode()).hexdigest(), excerpt_file_lines=[[2, 3]])
        item["provenance"]["license"]["files"] = [{"path": "LICENSE", "sha256": license_sha}]
    # Existing read-only cache layout, no fetch or checkout inside intake.
    cache = tmp_path / "cache"
    cache.mkdir()
    (upstream / ".git").rename(cache / "sample__fixture")
    approvals = {"sample/fixture": {"decision": "approved_for_training", "license_spdx": "MIT",
                                    "license_file": "LICENSE", "license_file_sha256": license_sha}}
    sources = intake.registry_sources()
    assert intake.materialize_pair(pair, approvals, sources, cache) == (snippets, None)
    pair[1]["provenance"]["content_sha256"] = "0" * 64
    assert intake.materialize_pair(pair, approvals, sources, cache) == (None, "excerpt_identity_refused")


@pytest.mark.parametrize("change", ["actor", "label", "scope", "bounds", "binding", "one-sided", "hint"])
def test_acceptance_never_fabricates_review_or_silently_trains_one_half(change):
    rows = row_pair()
    entries = [review(row) for row in rows]
    if change == "actor":
        entries[0]["actor"]["type"] = "ai"
    elif change == "label":
        entries[0]["decision"] = "no_finding"
    elif change == "scope":
        entries[0]["scope"] = "advisory-based"
    elif change == "bounds":
        entries[0]["anchors"] = [[2, 3]]
    elif change == "binding":
        entries[0]["binding_sha256"] = "stale"
    elif change == "one-sided":
        entries.pop()
    elif change == "hint":
        rows[1]["code"] += "# security fix\n"
    with pytest.raises(intake.IntakeError):
        intake.accepted_examples(rows, ledger(entries), "inventory")


def test_review_changes_only_new_evidence_and_exposes_no_provenance():
    rows = row_pair()
    examples = intake.accepted_examples(rows, ledger([review(r) for r in rows]), "inventory")
    for e in examples:
        chat = e["chat"]
        message = chat["messages"][1]["content"]
        assert "File: snippet.py" in message and "Context: None provided." in message
        assert e["record_id"] not in message and "reviewer" not in message
        target = json.loads(chat["messages"][2]["content"])
        assert target["decision"] == e["label"]["decision"]
        assert target["evidence"].startswith("Line 2")


def _base_pair(language, idx):
    return [{"record_id": f"{language}-{idx}-{kind}", "kind": kind, "pair_id": f"{language}-{idx}",
             "input": {"language": language, "file": "original", "code": f"original-{idx}-{kind}", "context": ""},
             "target": {"decision": decision, "cwe": "CWE-20", "start_line": 1, "end_line": 1,
                        "evidence": "Original supervision."}}
            for kind, decision in (("vulnerable", "finding"), ("post_fix", "no_finding"))]


def test_pairs_and_label_length_match():
    base = _base_pair("python", 0) + _base_pair("python", 1) + _base_pair("go", 0)
    accepted = row_pair()
    sizes = {r["record_id"]: (250 if "-1-" in r["record_id"] else 400) for r in base}
    slots = e2plus.match_slots(accepted, base, sizes, {"finding": 253, "corrected": 250})
    assert slots == [("python-1-vulnerable", "finding"), ("python-1-post_fix", "corrected")]


def _encoded(row, ids=(1, 2, 3, 0), prompt=1):
    task = row.get("task", "detection")
    decision = json.loads(row["messages"][2]["content"])["decision"] if task == "detection" else None
    return EncodedExample(row["record_id"], list(ids), [-100] * prompt + list(ids[prompt:]), task=task,
                          decision_index=prompt if decision else None, decision=decision, prompt_tokens=prompt)


def test_matched_schedule_untouched_patches_and_roundtrip_receipt(monkeypatch, tmp_path):
    originals, accepted = [], []
    for lang in intake.LANGUAGES:
        originals += _base_pair(lang, 0)
        rows = row_pair(lang)
        for row in rows:
            row["record_id"] += "-" + lang
            row["pair_id"] += "-" + lang
        accepted += intake.accepted_examples(rows, ledger([review(row) for row in rows]), "inventory")
    patch = {"record_id": "patch-retained", "task": "patch", "messages": [{"role": "assistant", "content": "unchanged"}]}
    counts = {"train": {"detection": len(originals), "patch": 1}, "validation": {"detection": 1, "patch": 0}}
    chats = [render.to_chat_example(r) for r in originals]
    base = TrainingData(chats + [patch], [chats[0]], "base-test", tuple(r["record_id"] for r in originals),
                        8, examples_by_task=counts, verified_records=VerifiedRecords(originals, [], {}, "m", "v"))
    monkeypatch.setattr(e2plus, "_check_similarity", lambda *_: None)
    monkeypatch.setattr(e2plus, "encode", lambda _, examples: [_encoded(e) for e in examples])
    views, plan = e2plus.matched_views(base, accepted, None)
    control, data = views["control"], views["data"]
    assert control.train[:len(base.train)] == data.train[:len(base.train)] == base.train
    assert control.validation == data.validation == base.validation
    for epoch in (0, 1):
        a = batches([_encoded(row) for row in control.train], 1, epoch, 1234)
        b = batches([_encoded(row) for row in data.train], 1, epoch, 1234)
        assert [x[0].task for x in a] == [x[0].task for x in b]
        assert [x[0].decision for x in a] == [x[0].decision for x in b]
    assert control.sha256 != data.sha256
    assert len({e["record_id"] for e in data.train}) == len(data.train)
    receipt = {"version": e2plus.VERSION, "plan": plan, "local_inputs": {
        "rights": str(tmp_path / "rights"), "reviews": str(tmp_path / "reviews"), "tokenizer_dir": str(tmp_path)}}
    monkeypatch.setattr(e2plus, "freeze_inputs", lambda **_: (views, receipt))
    loc = tmp_path / "receipt.json"
    publish_private_json(receipt, loc)
    sha = e2plus.file_sha256(loc)
    bound = e2plus.load_arm(e2plus.config_for("objective"), loc, sha)
    assert bound.train == data.train
    assert bound.e2plus["arm"] == "objective" and bound.readiness_sha256 == sha
    with pytest.raises(ValueError, match="hash"):
        e2plus.load_arm(e2plus.config_for("data"), loc, "0" * 64)
    with pytest.raises(SemanticError, match="new non-symlink path"):
        publish_private_json(receipt, loc)


def test_config_keeps_historical_semantics_and_separate_objective():
    a, b, o = (e2plus.config_for(arm) for arm in ("control", "data", "objective"))
    assert a.training == b.training == o.training
    assert a.training.max_steps == 346 and a.training.seed == 1234
    assert a.objective.as_dict() == b.objective.as_dict() == {"decision_token_weight": 10.0, "patch_task_weight": 1.0}
    assert o.objective.normalization == "decision-share-v1"
    assert o.objective.decision_group_share == 0.2
    assert "e2plus_arm" not in e2plus.load_train_config(e2plus.E2_CONFIG).as_dict()


def test_gpu_and_objective_gate_precede_any_model(tmp_path, monkeypatch):
    from sentinel.train.trainer import train

    monkeypatch.delenv("E2PLUS_GPU_APPROVED", raising=False)
    monkeypatch.delenv("E2PLUS_OBJECTIVE_APPROVED", raising=False)
    with pytest.raises(ValueError, match="separate owner"):
        train(e2plus.config_for("data"), None, model_loader=lambda *_: pytest.fail("loaded weights"))
    monkeypatch.setenv("E2PLUS_GPU_APPROVED", "1")
    with pytest.raises(ValueError, match="separate experiment"):
        train(e2plus.config_for("objective"), None, model_loader=lambda *_: pytest.fail("loaded weights"))
    with pytest.raises(ValueError, match="readiness"):
        train(e2plus.config_for("control"), None, model_loader=lambda *_: pytest.fail("loaded weights"))


@pytest.mark.parametrize("n", [2, 6, 42])
def test_exact_detection_loss_share_and_patch_identity(n):
    torch = pytest.importorskip("torch")
    from sentinel.train.trainer import example_losses

    labels = [[-100, -100, *([2] * n)], [-100, -100, *([1] * n)]]
    logits = torch.randn((2, n + 2, 5), generator=torch.Generator().manual_seed(7), requires_grad=True)
    detection = EncodedExample("d", [0] * (n + 2), labels[0], decision_index=2, decision="finding")
    patch = EncodedExample("p", [0] * (n + 2), labels[1], task="patch")
    y = torch.tensor(labels)
    result = example_losses(logits, y, [detection, patch], decision_share=0.20)
    pe = torch.nn.functional.cross_entropy(logits[0, 1:-1], y[0, 2:], reduction="none")
    torch.testing.assert_close(result[0][0], 0.2 * pe[0] + 0.8 * pe[1:].mean())
    torch.testing.assert_close(result[1][0], example_losses(logits, y, [detection, patch], 10.0)[1][0], rtol=0, atol=0)
    with pytest.raises(ValueError, match="supervised decision"):
        example_losses(logits, y, [replace(detection, decision_index=1), patch], decision_share=0.20)


def test_real_ornith_tokenizer_cleanroom():
    path = os.environ.get("SENTINEL_FOUNDATION_DIR")
    if not path:
        pytest.skip("pinned tokenizer cache not configured")
    pytest.importorskip("transformers")
    from sentinel.eval.decision_scores import decision_token_ids

    tokenizer = e2plus.load_tokenizer(Path(path))
    cases = intake.cleanroom()[0]
    chats = [render.to_chat_example({"record_id": r["record_id"],
              "input": {"file": "snippet." + intake.LANGUAGES[r["language"]], "context": "", "code": r["code"],
                        "language": r["language"]},
              "target": {"decision": "no_finding", "evidence": r["evidence"]}}) for r in cases]
    encoded = e2plus.encode(tokenizer, chats)
    token = decision_token_ids(tokenizer)["no_finding"]
    assert len(encoded) == 24 and all(e.labels[e.decision_index] == token for e in encoded)
    assert all(e.labels[e.prompt_tokens - 1] == -100 for e in encoded)
