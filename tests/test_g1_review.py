import json
from copy import deepcopy
from difflib import unified_diff
from types import SimpleNamespace

import pytest

from sentinel.eval import g1_preflight
from sentinel.garden import g1_regions, g1_review, supervision
from sentinel.train.data import VerifiedRecords, load_training_data
from tests.train_fixtures import GardenWorkdir

BASE = "a" * 64
MANIFEST = "b" * 64
OLD = "def adjust(value):\n    old_adjustment = 42\n    total = value + 1\n    return total\n"
FIXED = "def adjust(value):\n    total = value + 1\n    return total\n"


def fixed_record(rid, text=FIXED, pair=None):
    return {
        "record_id": rid, "split": "train", "kind": "post_fix", "pair_id": pair,
        "input": {"language": "python", "code": text, "file": "adjust.py", "context": "Visible context."},
        "provenance": {"repository": "example/demo", "repository_key": "example/demo",
                       "excerpt_revision": "a" * 40, "advisory_id": "test-advisory"},
        "quality": {"status": "accepted"}, "localization": {"method": "test"},
        "target": {"decision": "no_finding"},
    }


def pair(after=FIXED, *, start=2, end=3):
    fixed = fixed_record("fixed", after, pair="pair")
    vulnerable = deepcopy(fixed)
    vulnerable.update(record_id="sibling", kind="vulnerable")
    vulnerable["input"]["code"] = OLD
    patch = "".join(unified_diff(OLD.splitlines(keepends=True), after.splitlines(keepends=True),
                                 fromfile="a/adjust.py", tofile="b/adjust.py"))
    vulnerable["target"] = {"decision": "finding", "cwe": "CWE-20", "start_line": start, "end_line": end, "patch": patch}
    return fixed, vulnerable


def verified_records(*records):
    manifest = {r["record_id"]: {
        "record_id": r["record_id"], "split": r["split"], "localization": r["localization"],
        "provenance": r["provenance"], "supervision": {"input_sha256": supervision.canonical_sha256(r["input"])},
    } for r in records}
    return VerifiedRecords(list(records), [], manifest, MANIFEST, "c" * 64)


@pytest.mark.parametrize("after", [FIXED, FIXED.replace("    total", "    # Old adjustment removed.\n    total")])
def test_suggests_only_a_unique_visible_surviving_line(after):
    fixed, vulnerable = pair(after)
    assert supervision.patch_eligibility(vulnerable, fixed) == "eligible"
    assert g1_review.fixed_anchor(fixed, vulnerable) == (3 if "#" in after else 2)
    fixed, vulnerable = pair(after, start=1, end=3)  # two plausible surviving neighbours
    assert g1_review.fixed_anchor(fixed, vulnerable) is None
    fixed, vulnerable = pair(after, start=2, end=2)  # entire verified finding span was removed
    assert g1_review.fixed_anchor(fixed, vulnerable) is None
    assert g1_review.fixed_anchor(fixed, None) is None
    vulnerable["target"]["patch"] = ""
    assert g1_review.fixed_anchor(fixed, vulnerable) is None


def test_confirmed_suggestion_is_saved_and_unresolved_reason_is_reported(tmp_path, monkeypatch, capsys):
    fixed, vulnerable = pair()
    orphan = fixed_record("orphan")
    bundle = verified_records(fixed, vulnerable, orphan)
    path = tmp_path / "ledger.json"
    entries = iter(["Human Reviewer", "a", "confirm", "s", "Excerpt lacks relevant context"])
    monkeypatch.setattr("builtins.input", lambda _: next(entries))

    g1_review.review_session(path, BASE, bundle)

    out = capsys.readouterr().out
    assert "Approved sibling sibling | CWE-20 at old lines 2-3" in out
    assert "2 |     total = value + 1" in out
    assert "old_adjustment" not in out
    assert "Suggested fixed line 2" in out
    assert "orphan | no approved vulnerable sibling | Reviewer deferred: Excerpt lacks relevant context" in out
    assert "Training records still unresolved: 1" in out

    raw = json.loads(path.read_text())
    assert raw["reviews"] == [{
        "basis": "visible_deletion_site", "date": g1_review.date.today().isoformat(),
        "input_sha256": bundle.manifest["fixed"]["supervision"]["input_sha256"],
        "record_id": "fixed", "region": [{"start_line": 2, "end_line": 2}], "reviewer": "Human Reviewer",
    }]
    assert "total = " not in path.read_text()
    regions, unresolved, applied = g1_regions.derive_regions(bundle.train, bundle.manifest, g1_regions.load_reviews(path, BASE, MANIFEST),
                                                           diagnostic=True)
    assert regions["fixed"].ranges == ((2, 2),) and applied == {"fixed"} and set(unresolved) == {"orphan"}

    entries = iter(["Human Reviewer", "q"])
    previous = path.read_bytes()
    g1_review.review_session(path, BASE, bundle)
    assert "Confirmed this session: 0" in capsys.readouterr().out
    assert path.read_bytes() == previous


def test_manual_orphan_requires_a_valid_span_basis_and_explicit_confirmation(tmp_path, monkeypatch, capsys):
    orphan = fixed_record("orphan", FIXED.replace("    total", "    # comment\n    total"))
    bundle = verified_records(orphan)
    path = tmp_path / "ledger.json"
    entries = iter(["human", "r", "90", "r", "2", "r", "3", "visible_deletion_site", "r", "3", "visible_control", "no", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(entries))
    g1_review.review_session(path, BASE, bundle, "orphan")
    out = capsys.readouterr().out
    assert "No defensible automatic anchor" in out and "No attestation saved" in out
    assert "outside the excerpt" in out and "nontrivial code line" in out
    assert "Select one of the listed bases" in out
    assert not path.exists()

    entries = iter(["human", "r", "3-4", "visible_decision_context", "confirm"])
    g1_review.review_session(path, BASE, bundle)
    assert g1_regions.load_reviews(path, BASE, MANIFEST)["orphan"]["region"] == [{"start_line": 3, "end_line": 4}]


def test_review_rejects_stale_ledger_before_showing_source(tmp_path, capsys):
    orphan = fixed_record("orphan")
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"schema_version": "g1-region-reviews-v1", "base_data_sha256": "wrong",
                                "manifest_sha256": MANIFEST, "reviews": []}))
    with pytest.raises(ValueError, match="match the verified base-data"):
        g1_review.review_session(path, BASE, verified_records(orphan))
    assert capsys.readouterr().out == ""


def test_cli_requires_private_terminal_and_checks_paths_before_loading(tmp_path, monkeypatch, capsys):
    def forbidden():
        pytest.fail("opened training data before checking the terminal and ledger path")

    monkeypatch.setattr(g1_review, "load_frozen_audit_data", forbidden)
    monkeypatch.setattr(g1_review.sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit) as exc:
        g1_review.main([])
    assert exc.value.code == 2 and "private interactive AWS terminal" in capsys.readouterr().err
    monkeypatch.setattr(g1_review.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(g1_review.sys.stdout, "isatty", lambda: True)
    path = tmp_path / "ledger.json"
    path.symlink_to(tmp_path / "final_test.jsonl")
    with pytest.raises(SystemExit) as exc:
        g1_review.main(["--region-reviews", str(path)])
    assert exc.value.code == 2 and "final-test or reserved-holdout" in capsys.readouterr().err


def test_cli_writes_private_ledger_and_escapes_terminal_controls(tmp_path, monkeypatch, capsys):
    orphan = fixed_record("orphan", FIXED.replace("return total", "return total  # \x1b[2J"))
    bundle = verified_records(orphan)
    path = tmp_path / "region-reviews.json"
    monkeypatch.setattr(g1_review, "load_frozen_audit_data", lambda: (SimpleNamespace(sha256=BASE), bundle))
    monkeypatch.setattr(g1_review.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(g1_review.sys.stdout, "isatty", lambda: True)
    entries = iter(["human", "r", "2", "visible_control", "confirm"])
    monkeypatch.setattr("builtins.input", lambda _: next(entries))

    g1_review.main(["--region-reviews", str(path)])

    assert path.stat().st_mode & 0o777 == 0o600
    out = capsys.readouterr().out
    assert "\x1b" not in out and r"\u{1b}[2J" in out
    assert "Training records still unresolved: 0" in out


def test_review_checks_frozen_identity_before_showing_verified_records(tmp_path, monkeypatch, capsys):
    garden = GardenWorkdir()
    try:
        original = next(row for row in garden.train if row["kind"] == "post_fix")
        garden.train.append(garden.copy_record(original, record_id="review-orphan", pair_id=None))
        garden.write()
        train_bytes = (garden.workdir / "train.jsonl").read_bytes()
        manifest_bytes = (garden.committed / "manifest.jsonl").read_bytes()

        def fixture_loader(_config, **kwargs):
            return load_training_data(garden.config_path, approvals=garden.approvals, **kwargs)

        monkeypatch.setattr(g1_preflight, "load_training_data", fixture_loader)
        monkeypatch.setattr(g1_review.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(g1_review.sys.stdout, "isatty", lambda: True)
        path = tmp_path / "ledger.json"
        args = ["--region-reviews", str(path), "--case", "review-orphan"]
        with pytest.raises(SystemExit, match="identity differs"):
            g1_review.main(args)
        assert not path.exists()
        assert capsys.readouterr().out == ""

        data = fixture_loader(None, tasks=("detection", "patch"), retain_records=True)
        monkeypatch.setattr(g1_preflight, "BASE_DATA_SHA256", data.sha256)
        monkeypatch.setattr(g1_preflight, "BASE_MANIFEST_SHA256", data.verified_records.manifest_sha256)
        entries = iter(["human", "s", "No approved sibling"])
        monkeypatch.setattr("builtins.input", lambda _: next(entries))
        g1_review.main(args)
        assert "Approved corrected excerpt" in capsys.readouterr().out
        assert not path.exists()
        assert (garden.workdir / "train.jsonl").read_bytes() == train_bytes
        assert (garden.committed / "manifest.jsonl").read_bytes() == manifest_bytes
    finally:
        garden.cleanup()
