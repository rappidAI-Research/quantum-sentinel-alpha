"""Public checks need no upstream source, external compiler, GPU, or private cohort."""
from __future__ import annotations

import hashlib
from collections import Counter
from copy import deepcopy

import pytest

from sentinel.garden import regression_pairs as rp
from sentinel.train.data import TrainingData


def test_frozen_quality_inventory():
    doc = rp.reference()
    assert doc["added"] == len(doc["locators"]) == sum(doc["by_format"].values()) == 540
    assert doc["extracted"] == doc["added"] + sum(doc["excluded"].values()) == 4799
    assert doc["combined"] == {"total": 3304, "repairs": 1280, "repositories": 621, "detection": 2024}
    assert doc["training_approved"] and doc["tier"] == "B"
    assert 115 * 2764 <= 100 * doc["combined"]["total"] <= 120 * 2764
    src = rp.sources()
    paths = Counter()
    for rid, (repo, path, line) in doc["locators"].items():
        assert path in src[repo]["files"] and path != src[repo]["license"]
        assert rid == "quality-" + rp.canonical_sha256([repo, path, line])[:24] + ":patch"
        paths[repo, path] += 1
    assert len(paths) == doc["rules"] == 162 and max(paths.values()) <= 8
    assert set(rp.LANG.values()) == set(doc["by_format"])
    assert doc["tool_replayed"] == doc["added"] - doc["by_format"]["ruby"] == 446


@pytest.mark.parametrize("kind", ["license", "revision", "unlisted"])
def test_scoped_registry(kind):
    inventory = rp.sources()
    key = next(iter(inventory))
    spec = inventory[key]
    if kind == "license":
        spec["files"][spec["license"]] = "0" * 64
    elif kind == "revision":
        spec["revision"] = "0" * 40
    else:
        del inventory[key]
    with pytest.raises(ValueError):
        rp.approved(inventory)


def test_literal_extractors_ignore_dynamic_values_and_unpaired_cases():
    py = '''@pytest.mark.parametrize(("s", "expected"), (
        ("left", "right"), (called(), "right"), ("left", other)
    ))
def test_example(s, expected): pass'''
    assert [r["before"] for r in rp.py_cases(py)] == ["left"]
    sql = "rule: CV05\none:\n  fail_str: a\n  fix_str: b\ntwo:\n  pass_str: c\n"
    assert [r["line"] for r in rp.sql_cases(sql, "CV05")] == ["one"]
    ruby = """expect_offense(<<~RUBY)
  a
  ^ First
RUBY
unrelated
expect_offense(<<~RUBY)
  b
  ^ Second
RUBY

expect_correction(<<~RUBY)
  c
RUBY
"""
    assert [(r["before"], r["after"]) for r in rp.ruby_cases(ruby)] == [("b", "c\n")]


def test_sql_syntax_without_running_or_modifying_a_database():
    assert rp.sql_parseable("SELECT name FROM things WHERE name IS NULL")
    assert not rp.sql_parseable("SELECT FROM")
    assert not rp.sql_parseable("SELECT 1; SELECT 2")
    assert not rp.sql_parseable("CREATE TABLE example(id)")


def fixture(name="one"):
    return {"lang": "python", "repo": "local/project", "rule": "literal", "path": "tests.py", "line": 10,
            "before": f"results = list(({name}, other, last))\n",
            "after": f"results = [{name}, other, last]\n", "diagnostic": "simplify list", "options": []}


def test_conflicts_duplicates_reverse_and_identifier_only_variants():
    first = fixture()
    alternate = dict(first, after="results = [one, other, last, extra]\n")
    groups, excluded = rp.shortlist([first, alternate])
    assert not groups and excluded["conflicting_targets"] == 2
    reverse = dict(first, before=first["after"], after=first["before"])
    groups, excluded = rp.shortlist([first, deepcopy(first), fixture("two"), reverse])
    assert len(rp.select(groups)) == 1
    assert sum(excluded.values()) == 3


def test_input_has_no_oracle_metadata_and_diff_reproduces_target():
    row = fixture()
    example = rp.render(row)
    assert example["training_approved"] is False and example["split"] == "review_only"
    assert not any(row["repo"] in item["content"] for item in example["messages"])
    assert rp.apply_unified_patch(row["before"], example["messages"][-1]["content"]) == row["after"]


def test_merge_binds_exact_rows_and_does_not_change_validation(tmp_path):
    extra = rp.render(fixture(), approved_for_training=True)
    rows = [extra]
    path = tmp_path / "patches"
    rp.write_private(path, rows)
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        rp.write_private(path, rows)
    manifest = {"jsonl_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "added": 1, "locators": {extra["record_id"]: []},
                "combined": {"total": 3, "repairs": 2, "detection": 1}}
    original = {"record_id": "original", "messages": [{}, {}]}
    base = TrainingData([original, {**original, "messages": [{"role": "user"}, {}]}], [], "base",
                        ("original",), 1, tasks=("detection", "patch"),
                        examples_by_task={"train": {"patch": 1, "detection": 1}, "validation": {}})
    result = rp.combine(base, rp.read_additions(path, manifest), manifest)
    assert result.sha256 != base.sha256 and result.train == base.train + rows
    assert result.validation is base.validation and len(base.train) == 2
    base.validation.append({**extra, "record_id": "held"})
    with pytest.raises(ValueError, match="held-out"):
        rp.combine(base, rows, manifest)
    path.write_bytes(path.read_bytes().rstrip())
    with pytest.raises(ValueError, match="unverified"):
        rp.read_additions(path, manifest)
