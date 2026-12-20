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


def test_expanded_membership_and_distribution():
    first = rp.reference()
    expanded = rp.reference(expanded=True)
    assert expanded["combined"] == {"total": 3985, "repairs": 1961, "repositories": 621, "detection": 2024}
    assert expanded["growth"] == 681 and expanded["growth"] * 5 >= first["combined"]["total"]
    assert expanded["tool_replayed"] - first["tool_replayed"] == 557
    assert expanded["added"] - expanded["tool_replayed"] == expanded["by_format"]["ruby"]
    assert expanded["supervised_tokens"] - first["supervised_tokens"] == 38029
    specs = rp.sources()
    by_rule = Counter()
    formats = Counter()
    for rid, (repo, path, line) in expanded["locators"].items():
        assert path in specs[repo]["files"] and path != specs[repo]["license"]
        assert rid == "quality-" + rp.canonical_sha256([repo, path, line])[:24] + ":patch"
        by_rule[repo, path] += 1
        formats[rp.LANG[repo]] += 1
    assert len(by_rule) == expanded["rules"] == 185
    assert max(by_rule.values()) == expanded["max_per_rule"] == 24
    assert formats == expanded["by_format"]
    assert all(n > first["by_format"][key] for key, n in formats.items())


@pytest.mark.parametrize("bad", ["coverage", "id", "count", "quota", "threshold", "source"])
def test_growth_guard_rejects_drift(bad):
    first = rp.strict_json.loads((rp.DATA / "manifest.json").read_bytes())
    doc = rp.strict_json.loads((rp.DATA / "expanded.json").read_bytes())
    if bad == "coverage":
        doc["rules"] = first["rules"]
    elif bad == "id":
        doc["locators"][next(iter(first["locators"]))][2] = "changed"
    elif bad == "count":
        doc["combined"]["total"] += 1
    elif bad == "quota":
        doc["max_per_rule"] += 1
    elif bad == "threshold":
        for info in (doc, first):
            info["combined"]["total"] += 102
    else:
        doc["prefix_manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="growth"):
        rp.check_growth(doc, first)


def test_prefix_takes_priority_even_when_newer_example_scores_higher():
    original = fixture()
    longer = fixture("longer_identifier")
    longer["line"] = 20
    groups, excluded = rp.shortlist([longer, original], reserved={tuple(rp.location(original))})
    assert excluded == {"same_structure": 1}
    assert rp.select(groups, prefix=[original]) == [original]


def test_extension_blocks_comment_only_variants_and_counts_prefix_against_cap():
    base = fixture()
    variant = dict(base, before="# documentation\n" + base["before"], line=11)
    other = dict(base, before="for x in values:\n    print(x)\n", line=12)
    groups = {(base["repo"], base["rule"]): [variant, other]}
    assert rp.select(groups, prefix=[base], per_rule=1) == [base]
    assert rp.select(groups, prefix=[base], per_rule=2) == [base, other]


def test_ruby_heredoc_decodes_literal_only():
    sample = r'''expect_offense(<<~RUBY)
  message = "Hello " + name
            ^^^^^ Use interpolation.
RUBY
expect_correction(<<~RUBY)
  message = "Hello \#{name}"
RUBY
'''
    assert not list(rp.ruby_cases(sample))
    row, = rp.ruby_cases(sample, extended=True)
    assert row["after"] == 'message = "Hello #{name}"\n'
    assert not list(rp.ruby_cases(sample.replace(r"\#", "#"), extended=True))
    assert not list(rp.ruby_cases(sample.replace(r"\#", r"\n"), extended=True))
