import json
import os

import pytest

from sentinel.eval import v81_archive as archive, v81_evidence, v81_fixture as fixture
from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.sandbox import ContainerExecutor, IsolationUnavailable
from sentinel.eval.v81_repair import ARMS


def test_frozen_inventory():
    report = archive.metadata()
    assert report["repair_records"] == 594
    assert (report["train_repositories"], report["validation_repositories"], report["repository_overlap"]) == (621, 55, 0)


@pytest.mark.parametrize("damage", ["duplicate", "change", "reverse", "tail", "trailing"])
def test_private_repair_integrity(tmp_path, damage):
    rows = [dict(record_id=k, task="patch", text="ä") for k in "ab"]
    expected = {r["record_id"]: canonical_sha256(r) for r in rows}
    lines = [(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode() for r in rows]
    path = tmp_path / "patches.jsonl"
    raw = b"".join(lines)
    path.write_bytes(raw)
    assert archive.verify_patches(path, expected)["records"] == 2
    path.write_bytes(dict(duplicate=lines[0]*2, change=raw.replace(b'"a"', b'"c"'), reverse=lines[1]+lines[0],
                          tail=raw[:-1], trailing=raw+b"x")[damage])
    with pytest.raises(ValueError):
        archive.verify_patches(path, expected)


@pytest.mark.parametrize("bad", [True, float("nan"), -1, 0, 3601])
def test_ledger_rejects_bad_durations_and_unsettled_budget(bad):
    row = dict(seconds=3600, limit_seconds=3600, outcome="exit 0")
    doc = dict(version=1, active=None, hourly_usd=2, attempts=[row, row])
    assert archive.ledger(doc, 2)["estimated_usd"] == 4
    for change in (dict(active={}), dict(attempts=[row]*3), dict(attempts=[dict(row, seconds=bad)])):
        with pytest.raises(ValueError):
            archive.ledger({**doc, **change}, 2)


def test_evidence_no_duplicate_fields_or_symlinks(tmp_path):
    import hashlib
    raw = b'{"a":1,"a":2}'
    p = tmp_path / "file"
    p.write_bytes(raw)
    link = tmp_path / "link"
    link.symlink_to(p)
    for path in (p, link):
        with pytest.raises(ValueError):
            v81_evidence.read_bound(path, hashlib.sha256(raw).hexdigest())


def test_no_ambiguous_test_failures():
    class Executor:
        def execute(self, source, tests):
            return False, "timeout"

    with pytest.raises(ValueError, match="inconclusive"):
        fixture._check(Executor(), "", "")


def test_isolated_privacy_fixture():
    executor = ContainerExecutor()
    try:
        executor.preflight()
    except IsolationUnavailable as exc:
        if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_JOB") == "test":
            raise
        pytest.skip(str(exc))
    original = "def public_view(row): return row.copy()"
    fixed = "def public_view(row): return {'name': row['name']}"
    sources = {"original": original, "corrected": fixed, **dict(zip(ARMS, (original, fixed, fixed)))}
    functional = "def check(): return public_view({'name':'test'}) == {'name':'test'}"
    prop = "def check(): return 'private' not in public_view({'name':'test', 'private':1})"
    suite = {"functional": functional, "property": prop}
    sha = canonical_sha256({"sources": sources, "suite": suite, "environment": executor.describe()["policy_sha256"]})
    with pytest.raises(ValueError, match="unapproved"):
        fixture.assess(sources, functional, prop, approved_digest="bad")
    out = fixture.assess(sources, functional, prop, approved_digest=sha)
    assert [out["observations"][a]["property"] for a in ARMS] == ["fail", "pass", "pass"]
    assert all(r["functional"] == "pass" for r in out["observations"].values())


def _row(fid, label, content="private text", split="train", system="system"):
    return {"task": "detection", "family_id": fid, "decision": label, "split": split,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": content},
                         {"role": "assistant", "content": label}]}


def test_label_audit_counts_all_groups_once_and_keeps_private_data_local():
    rows = [_row("private-old", "finding"), _row("private-new", "no_finding"),
            _row("private-new", "abstain"), _row("private-new", "abstain"),
            _row("private-old", "no_finding", "other"), _row("private-old", "finding", "other"),
            _row("private-new", "finding", "third"), _row("private-new", "no_finding", "third"),
            {"task": "semantic"}]
    validation = [_row("private-validation", "no_finding", split="validation")]
    result = archive.label_audit({"train": rows, "validation": validation}, {"private-new"})
    assert result == archive.label_audit({"train": rows[::-1], "validation": validation}, {"private-new"})
    assert "private" not in json.dumps(result)
    train = result["by_split"]["train"]
    assert train["conflict_groups"] == 3 and train["conflict_rows"] == 8
    assert train["by_origin"] == {"mixed": 1, "v8": 1, "addition": 1}
    assert train["affected_families"] == train["single_family_conflicts"] == 2
    assert train["by_label_set"] == {"abstain+finding+no_finding": 1, "finding+no_finding": 2}
    assert result["by_split"]["validation"]["conflict_groups"] == 0
    assert result["cross_split"]["conflict_groups"] == 1
    assert result["overall"]["conflict_groups"] == 3 and result["overall"]["conflict_rows"] == 9


def test_identical_label_duplicates_and_distinct_system_context():
    train = [_row("a", "finding"), _row("b", "finding"), _row("c", "abstain", system="different")]
    result = archive.label_audit({"train": train, "validation": []}, set())
    assert result["overall"]["conflict_groups"] == 0
    assert result["overall"]["repeat_rows"] == 1
    assert result["by_split"]["train"]["user_content_conflict_groups"] == 1


@pytest.mark.parametrize("split", ["train", "validation", "cross"])
def test_verified_export_conflicts_block_without_hiding_other_checks(tmp_path, monkeypatch, split):
    import hashlib
    from tests.test_garden_v8_train import _detection
    from tests.test_garden_v81_train import write_v81_export

    root = tmp_path / "runs/garden_v81/export"
    train, validation = [], []
    for i, part in enumerate(("train", "validation")):
        for j, variant in enumerate(("vulnerable", "corrected")):
            r = _detection(f"hidden{i}", variant, ("finding", "no_finding")[j], part)
            duplicate = part == split or (split == "cross" and i == j)
            r["messages"][1]["content"] = "private" if duplicate else f"private-{i}-{j}"
            (validation if i else train).append(r)
    source = write_v81_export(root, train, validation)
    data = tmp_path / "data/garden/v81"
    data.mkdir(parents=True)
    source.rename(data / source.name)
    (data / "families.json").write_text(json.dumps({"train": ["hidden0"], "train_new": [],
                                                   "validation": ["hidden1"]}))
    monkeypatch.setattr(archive, "PROJECT_ROOT", tmp_path)
    for name, file in (("BETA2", source.name), ("REGISTER", "families.json")):
        monkeypatch.setattr(archive.membership, name, hashlib.sha256((data / file).read_bytes()).hexdigest())
    monkeypatch.setattr(archive, "metadata", lambda: {})
    monkeypatch.setattr(archive, "smoke_budget", lambda: {"checked": True})

    def missing():
        raise FileNotFoundError("secret details")

    monkeypatch.setattr(archive, "private_repairs", missing)
    monkeypatch.setattr(archive, "calibration", missing)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(archive.LabelConflict):
        archive.beta()
    result = archive.audit()
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert result["checks"] == {"metadata": {}, "smoke_budget": {"checked": True}}
    conflict, repair, calibration = result["blocked"]
    assert conflict["error"] == "LabelConflict" and conflict["check"] == "beta"
    label = conflict["diagnostics"]["label_audit"]
    assert label["overall"]["conflict_groups"] == 1
    assert label["cross_split"]["conflict_groups"] == int(split == "cross")
    assert len(repair["missing"]) == 1 and len(calibration["missing"]) == 2
    short = archive.summary(result)
    assert "overall: conflicts=1 rows=2" in short and "blocked: beta (LabelConflict)" in short
    assert all(value not in json.dumps(result) + short for value in ("private", "hidden", "secret details"))
    with (root / "train.jsonl").open("ab") as stream:
        stream.write(b" ")
    assert "diagnostics" not in archive.audit()["blocked"][0]


def test_separate_clean_pools_can_conflict_when_combined():
    """Synthetic reconstruction of the aggregate AWS observation, no private examples."""
    old, additions = [], []
    for i, decision in enumerate(("no_finding", "no_finding", "abstain")):
        old.append(_row("base", "finding", f"example {i}"))
        additions.append(_row(f"extra{i}", decision, f"example {i}"))
    new_ids = {row["family_id"] for row in additions}
    validation = [_row("validation", "finding", "separate", "validation")]
    for pool in (old, additions):
        assert archive.label_audit({"train": pool, "validation": validation}, new_ids)["overall"]["conflict_groups"] == 0
    result = archive.label_audit({"train": old + additions, "validation": validation}, new_ids)
    counts = result["by_split"]["train"]
    assert (counts["conflict_groups"], counts["conflict_rows"], counts["affected_families"]) == (3, 6, 4)
    assert counts["single_family_conflicts"] == 0 and counts["user_content_conflict_groups"] == 3
    assert counts["by_origin"] == {"mixed": 3}
    assert counts["by_label_set"] == {"abstain+finding": 1, "finding+no_finding": 2}
    assert result["by_split"]["validation"]["conflict_groups"] == result["cross_split"]["conflict_groups"] == 0


def test_beta2_repository_approvals_cover_exact_frozen_membership():
    """Administrative bindings only. No upstream network or source checkout."""
    import hashlib
    import re
    import yaml
    from sentinel.garden.v81 import membership

    garden = archive.PROJECT_ROOT / "data/garden"
    repos = set(membership.training_index(archive.PROJECT_ROOT).values())
    rights = garden / "v81/rights"
    first = json.loads((rights / "owner_decision_2026-12-11.json").read_bytes())
    second = json.loads((rights / "owner_confirmation_second_wave_2026-12-11.json").read_bytes())
    assert first["approvals_sha256"] == second["approvals_sha256_before"]
    approvals = garden / "v81/approvals_v81.yaml"
    assert hashlib.sha256(approvals.read_bytes()).hexdigest() == second["approvals_sha256_after"]
    seen = set()
    for path in (garden / "approvals.yaml", approvals):
        for row in yaml.safe_load(path.read_bytes())["repositories"]:
            key = row["repository_key"].lower()
            if key not in repos:
                continue
            assert key not in seen
            seen.add(key)
            assert row["decision"] == "approved_for_training"
            assert row["terms_status"] == "approved_for_project"
            assert row["redistribution_status"] == "not_redistributed"
            assert row["reviewer"] and row["reviewed_at"] and row["license_file"]
            assert re.fullmatch("[a-f0-9]{64}", row["license_file_sha256"])
    assert seen == repos
