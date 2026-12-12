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
