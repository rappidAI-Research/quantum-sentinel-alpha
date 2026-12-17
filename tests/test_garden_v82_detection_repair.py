"""The Garden v8.2 detection + repair export on harmless synthetic inputs: E2's patch contract built from a curated
pair, every per-example check, the evidence level per patch, the commit-level license binding, the offline build
from the committed rights record, the gate and the Q registration."""
import hashlib
import json
import os
import subprocess

import pytest

from sentinel.eval import patch as patch_contract
from sentinel.eval.prompt import build_messages
from sentinel.garden.gitsource import UpstreamRepo
from sentinel.garden.v8 import semantic
from sentinel.garden.v82 import detection_repair as dr

BEFORE = "def read(path):\n    with open(path) as handle:\n        return handle.read()"
AFTER = ("def read(path):\n    if '..' in path:\n        raise ValueError(path)\n    with open(path) as handle:\n"
         "        return handle.read()")


def _record(variant, code, decision, span=None, file="app/files.py", context=None):
    target = semantic.target(decision, "CWE-22" if decision == "finding" else None, span,
                             "The code in line 2 lacks an effective safeguard against Path Traversal." if decision == "finding"
                             else "The code handles the relevant input safely within the supplied scope.")
    messages = build_messages({"language": "Python", "file": file, "context": context, "code": code})
    return {"record_id": f"gv8-x:{variant}:B_context", "family_id": "gv8-x", "pair_id": "gv8-x:B_context",
            "task": "detection", "tier": "B", "split": "train", "language": "python", "variant": variant,
            "decision": decision, "weight": 0.75, "source": "garden-approved-pypi",
            "messages": messages + [{"role": "assistant", "content": target}],
            "control_target": semantic.target(decision, None, span, semantic.control_evidence(decision))}


def test_a_curated_pair_becomes_e2s_patch_example():
    finding = _record("vulnerable", BEFORE, "finding", [2, 3], context="// caller: main")
    corrected = _record("corrected", AFTER, "no_finding")
    record, changed = dr.patch_record(finding, corrected)
    assert record["record_id"] == "gv8-x:vulnerable:B_context:patch" and record["task"] == "patch"
    assert (record["decision"], record["pair_id"], record["control_target"], record["weight"]) == (None, None, None, 1.0)
    assert record["messages"][0]["content"] == patch_contract.PATCH_SYSTEM_PROMPT
    user = record["messages"][1]["content"]
    assert "Vulnerability: CWE-22 at lines 2-3" in user and "Context: // caller: main" in user
    assert "Advisory: The code in line 2 lacks an effective safeguard against Path Traversal." in user
    diff = record["messages"][2]["content"]
    assert diff.startswith("--- a/app/files.py\n+++ b/app/files.py\n@@ -1,3 +1,5 @@")
    assert dr.quality.apply_unified_patch(BEFORE, diff).rstrip("\n") == AFTER and changed == 2
    # the patch case is exactly what E2's evaluator scores: the reference reply is well formed, applies, exact
    case = {"case_id": "c", "language": "python", "file": "app/files.py", "context": "// caller: main", "code": BEFORE,
            "finding": {"cwe": "CWE-22", "start_line": 2, "end_line": 3}, "advisory_summary": "x",
            "reference_patch": diff, "reference_fixed_code": AFTER}
    score = patch_contract.score_patch(case, diff)
    assert score.well_formed and score.applies and score.normalized_match and score.touches_span and score.syntax_ok


@pytest.mark.parametrize("corrected_code, span, file, reason", [
    (AFTER, [2, 3], "other.py", "file_differs"),
    (BEFORE, [2, 3], None, "patch_not_in_contract"),  # no change
    (AFTER.replace("raise ValueError(path)", "raise ValueError(path"), [2, 3], None, "patch_adds_syntax_error"),
    (BEFORE + "\n\n\n\n\n\ndef other():\n    return 1", [1, 1], None, "patch_outside_finding_span"),
])
def test_every_patch_check_excludes_with_its_reason(corrected_code, span, file, reason):
    before = BEFORE + ("\n\n\n\n\n\ndef other():\n    return 2" if reason == "patch_outside_finding_span" else "")
    finding = _record("vulnerable", before, "finding", span)
    corrected = _record("corrected", corrected_code, "no_finding", file=file or "app/files.py")
    assert dr.patch_record(finding, corrected) == (None, reason)


def test_a_detection_prompt_must_round_trip_through_the_template():
    finding = _record("vulnerable", BEFORE, "finding", [2, 3])
    assert dr.split_prompt(finding["messages"][1]["content"])[3] == BEFORE
    broken = finding["messages"][1]["content"].replace("\n2 | ", "\n9 | ")
    assert broken != finding["messages"][1]["content"]
    with pytest.raises(dr.RepairError, match="round-trip"):
        dr.split_prompt(broken)


def test_evidence_is_per_patch_and_never_inherited_beyond_what_the_fix_covers():
    verified = {"status": "verified_property_difference", "tier": "A"}
    assert dr.evidence({"target": {"changed_lines_outside_target": {}}}, verified) == "fix_execution_verified_whole_change"
    assert dr.evidence({"target": {"changed_lines_outside_target": {"x.go": 3}}}, verified) == \
        "fix_execution_verified_partial_change"
    assert dr.evidence({"target": {}}, {**verified, "promotion": "pending"}) == "fix_verified_pending_review"
    assert dr.evidence({"target": {}}, {"status": "no_regression_test", "tier": "B"}) == "static_mechanism_in_function"
    reviewed = {"status": "no_regression_test", "tier": "C", "symbol_review": "go_vulndb_reviewed_symbol_names_target"}
    assert dr.evidence({"target": {}}, reviewed) == "human_reviewed_vulnerable_function"


ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
       "GIT_COMMITTER_EMAIL": "t@example.invalid"}


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, env=ENV, check=True, capture_output=True, text=True).stdout.strip()


def test_the_license_binding_is_checked_at_the_fix_commit_and_its_parent(tmp_path):
    up = tmp_path / "up"
    up.mkdir()
    _git(up, "init", "-q")
    _git(up, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(up, "config", "uploadpack.allowFilter", "true")
    (up / "LICENSE").write_text("MIT License\n")
    (up / "a.py").write_text("x = 1\n")
    _git(up, "add", "-A")
    _git(up, "commit", "-q", "-m", "one")
    (up / "a.py").write_text("x = 2\n")
    _git(up, "commit", "-q", "-am", "fix")
    fix = _git(up, "rev-parse", "HEAD")
    repo = UpstreamRepo(tmp_path / "cache", up.as_uri(), "org/up")
    sha = hashlib.sha256(b"MIT License\n").hexdigest()
    entry = {"decision": "approved_for_training", "license_file": "LICENSE", "license_file_sha256": sha, "file": "a.yaml"}
    assert dr.license_binding(repo, [fix], entry)["status"] == "bound"
    assert dr.license_binding(repo, [fix], {**entry, "license_file_sha256": "0" * 64})["status"] == "mismatch"
    assert dr.license_binding(repo, [fix], None) == {"status": "not_approved"}
    # pinned file hashes (PatchEval): the excerpts must come from the parent and the fix, else they are unconfirmed
    pinned = [("vulnerable", "a.py", hashlib.sha256(b"x = 1\n").hexdigest()), ("fixed", "a.py", hashlib.sha256(b"x = 2\n").hexdigest())]
    assert dr.license_binding(repo, [fix], entry, pinned)["status"] == "bound"
    elsewhere = [("vulnerable", "a.py", hashlib.sha256(b"x = 0\n").hexdigest())]
    assert dr.license_binding(repo, [fix], entry, elsewhere)["status"] == "revision_unconfirmed"
    (up / "LICENSE").write_text("Proprietary\n")
    _git(up, "commit", "-q", "-am", "relicense")
    relicensed = _git(up, "rev-parse", "HEAD")
    cache2 = UpstreamRepo(tmp_path / "cache2", up.as_uri(), "org/up")
    out = dr.license_binding(cache2, [relicensed], entry)
    assert out["status"] == "mismatch" and out["matches_at"] == [fix]  # bound at the parent only
    # every fix commit counts, not the first one in sort order
    assert dr.license_binding(cache2, sorted([fix, relicensed]), entry)["status"] == "mismatch"


def _offline(monkeypatch, tmp_path, rights):
    finding = _record("vulnerable", BEFORE, "finding", [2, 3])
    corrected = _record("corrected", AFTER, "no_finding")
    record, changed = dr.patch_record(finding, corrected)
    rows = {"train": [finding, corrected], "validation": []}
    base = {"train.jsonl": ("\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows["train"]) + "\n").encode(),
            "validation.jsonl": b"", "export_manifest.json": b"{}\n", "selection.json": b"{}"}
    entry = {"family_id": "gv8-x", "split": "train", "condition": "B_context", "_record": record, "changed_lines": changed,
             "evidence": "static_mechanism_in_function", "repository": "org/x", "fix_commits": ["a" * 40], "_files": []}
    monkeypatch.setattr(dr, "candidates", lambda paths: (base, rows, [dict(entry)]))
    monkeypatch.setattr(dr, "_approvals_sha256", lambda root: "approvals")
    from sentinel.garden.v82 import inputs

    (tmp_path / "data/garden/v82/dr").mkdir(parents=True, exist_ok=True)
    if rights is not None:
        (tmp_path / dr.RIGHTS).write_text(json.dumps(rights))
    return inputs.Paths(root=tmp_path)


def test_the_build_reads_the_committed_rights_record_and_fails_closed(tmp_path, monkeypatch):
    with pytest.raises(dr.RepairError, match="no committed rights record"):
        dr.build(_offline(monkeypatch, tmp_path, None))
    with pytest.raises(dr.RepairError, match="approval files changed"):
        dr.build(_offline(monkeypatch, tmp_path, {"approvals_sha256": "old", "families": {}}))
    with pytest.raises(dr.RepairError, match="missing from the rights record"):
        dr.build(_offline(monkeypatch, tmp_path, {"approvals_sha256": "approvals", "families": {}}))
    blobs = dr.build(_offline(monkeypatch, tmp_path, {"approvals_sha256": "approvals",
                                                      "families": {"gv8-x": {"status": "mismatch"}}}))
    selection = json.loads(blobs["selection.json"])
    assert selection["repair"]["gv8-x/B_context"]["excluded"] == "license_not_bound_at_commit"
    assert selection["summary"]["train"]["repair"] == 0
    blobs = dr.build(_offline(monkeypatch, tmp_path, {"approvals_sha256": "approvals",
                                                      "families": {"gv8-x": {"status": "bound"}}}))
    lines = blobs["train.jsonl"].decode().splitlines()
    assert [json.loads(l)["task"] for l in lines] == ["detection", "detection", "patch"]
    manifest = json.loads(blobs["export_manifest.json"])
    assert manifest["records"]["gv8-x:vulnerable:B_context:patch"] == hashlib.sha256(lines[2].encode()).hexdigest()
    assert json.loads(blobs["selection.json"])["summary"]["train"]["repair_by_evidence"] == {"static_mechanism_in_function": 1}


def test_the_detection_repair_manifest_is_governed_with_both_tasks(monkeypatch, tmp_path):
    from sentinel.sft import gates

    manifest = tmp_path / dr.MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    import sentinel.train.config as train_config

    monkeypatch.setattr(train_config, "PROJECT_ROOT", tmp_path)
    governed = gates._detection_repair()
    (entry,) = governed.values()
    assert entry["approval"] == "GARDEN_V82_REPAIR_TRAIN_APPROVED"  # its own approval, not the curated export's
    assert set(entry["variants"]) == {("detection", "patch")}
    assert entry["variants"][("detection", "patch")]["identities"] == {
        "detection": "remaining_detection_sha256", "patch": "remaining_patch_sha256"}
    assert dr.MANIFEST in gates.OPTIONAL_GARDEN_MANIFESTS


def test_the_candidate_is_registered_for_one_comparable_q_stage():
    from sentinel.eval import q
    from sentinel.sft.config import load_config
    from sentinel.train.config import E2_CONFIG, PROJECT_ROOT, load_train_config

    stage = q.STAGES[q.REPAIR_STAGE]
    assert stage == ("ornith_e2_step200", "ornith_sft_beta2_multitask", "ornith_sft_v82_multitask",
                     "ornith_sft_v82_detection_repair")
    assert q.APPROVALS[q.REPAIR_STAGE] == "SENTINEL_SFT_EVAL_APPROVED"
    plan = q.stage_preregistration(q.REPAIR_STAGE)
    assert plan["preregistration"] is None and len(plan["analysis_plan"]["comparisons"]) == 3
    config = load_config(PROJECT_ROOT / q.ARMS["ornith_sft_v82_detection_repair"][1][1])
    e2 = load_train_config(E2_CONFIG)
    assert (config.model.model_id, config.model.revision) == (e2.model_id, e2.revision)
    assert config.tasks == ("detection", "patch") and config.data.manifest == dr.MANIFEST
    assert config.reply_source("detection") == config.reply_source("patch") == "messages"
    t = config.training
    assert (t.learning_rate, t.warmup_ratio, t.num_epochs, t.micro_batch_size, t.gradient_accumulation_steps,
            t.decision_token_weight, t.seed) == (1.0e-4, 0.03, 2, 1, 16, 10.0, 1234)
