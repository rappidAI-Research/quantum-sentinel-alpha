"""Public CPU-only adversarial checks for the optional replacement selection."""
from hashlib import sha256

import pytest

from sentinel.garden import curated_pairs as cp, regression_pairs as rp
from tests.test_regression_pairs import fixture


def test_replacement_is_bound_and_preserves_old_profiles():
    doc = cp.reference()
    assert doc["added"] == 1231 and doc["retained"] == 967
    assert doc["combined"] == dict(total=3995, detection=2024, repairs=1971, repositories=621)
    assert doc["max_per_rule"] == 24 and doc["rules"] == 188
    assert doc["tool_replayed"] == 999 and doc["ast_compared"] == 48
    assert doc["by_format"]["typescript"] == 225 and doc["by_format"]["ruby"] == 232
    assert rp.profile(False, False)["added"] == 540
    assert rp.profile(True, False)["added"] == 1221
    with pytest.raises(ValueError, match="single"):
        rp.profile(True, True)


def test_missing_column_in_derived_table_is_not_a_valid_plan():
    left = "select x.a from (select 1 as a) x join y using(id)"
    right = "select x.a from (select 1 as a) x join y on x.id = y.id"
    ok = "select x.a from x join y on x.id = y.id"
    assert list(cp.sql_gate([dict(before=a, after=b) for a, b in
                             [(left, right), (ok, right), (left, ok), (ok, ok)]])) == [False, False, False, True]
    with pytest.raises(ValueError):
        list(cp.sql_gate([dict(before="delete from x", after=ok)]))


@pytest.mark.parametrize("text", ["import a\nimport a", "(x for x in y).values()", "(lambda: 1).__func__",
                                  "f(shell=True)", "(+x).items()"])
def test_questionable_python_is_excluded(text):
    assert cp.questionable_python(text)
    assert not cp.questionable_python("for k, v in mapping.items(): print(k, v)")


def test_conflict_graph_checks_original_rows_and_reverse_edges():
    a = fixture()
    b = dict(a, before="# explanation\n" + a["before"], after="# explanation\n" + a["after"], line=11)
    reverse = dict(a, before=a["after"], after=a["before"], line=12)
    assert cp.choose([a, b], {tuple(rp.location(a))}) == [a]
    assert len(cp.choose([a, reverse], set())) == 1
    assert cp.choose([a], set(), cap=0) == []
    s = tuple("aabaabbccccc")
    t = tuple("aacbaabbccccc")
    assert cp.near(s, t) == cp.near(t, s)


def test_only_spread_syntax_and_compact_complete_cases():
    x = dict(fixture(), lang="javascript", rule="prefer-object-spread",
             before="const obj = Object.assign({}, a, b);", after="const obj = {...a, ...b};")
    assert rp.validate(x) == "context" and cp.eligible(x) is None
    assert cp.eligible(dict(x, after="const obj = {a, b, ...};")) == "context"
    assert cp.eligible(dict(x, after="const obj = {};")) == "context"
    assert cp.eligible(dict(x, after=x["after"] + " ")) == "behaviour_or_whitespace"


def test_reordered_membership_cannot_be_substituted(tmp_path):
    a = rp.render(fixture(), approved_for_training=True)
    b = rp.render(dict(fixture("two"), line=11), approved_for_training=True)
    path = tmp_path / "input"
    rp.write_private(path, [b, a])
    manifest = dict(version="garden-regression-curated-1", added=2,
                    jsonl_sha256=sha256(path.read_bytes()).hexdigest(),
                    ordered_ids_sha256=rp.canonical_sha256([a["record_id"], b["record_id"]]))
    with pytest.raises(ValueError, match="membership"):
        rp.read_additions(path, manifest)


def test_compiler_and_ast_fail_closed(monkeypatch):
    x = dict(fixture(), lang="typescript", repo="local/project", rule="no-meaningless-void-operator",
             before="function foo() {}\nvoid foo();", after="function foo() {}\nfoo();")
    y = dict(x, rule="one-var", lang="javascript", line=20)
    monkeypatch.setattr(rp, "replay_tools", lambda groups, **kw: groups)
    monkeypatch.setattr(cp, "compiler_checks", lambda rows: {tuple(rp.location(x)): [[], [2345]],
                                                            tuple(rp.location(y)): False})
    kept, reasons = cp.pool([x, y])
    assert kept == [] and reasons["ts_diagnostics"] == reasons["ast"] == 1


def test_jsdoc_type_casts_are_not_plain_parentheses():
    x = dict(fixture(), lang="javascript", rule="no-extra-parens",
             before="const input = /** @type {string} */(data);", after="const input = /** @type {string} */data;")
    assert cp.shortlist([x]) == []


def test_replay_does_not_confuse_equal_identifiers_or_different_property_names():
    a = dict(fixture(), lang="css", before="a { font-weight: normal; }")
    b = dict(a, before="a { font-weight: /* 400 */ normal; }")
    other = dict(a, before="a { font-family: normal; }")
    assert cp.structure(a) == cp.structure(b)
    assert cp.structure(a) != cp.structure(other)
