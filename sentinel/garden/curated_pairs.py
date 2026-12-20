"""Re-select training-only regression fixtures from the seven pinned sources on CPU."""
from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import ast
import json
import re
import sqlite3
import subprocess
import tempfile

from sentinel.garden import regression_pairs as rp

PIN = "68f0d9f980cac7a58b5137851340bc68ff4619d1019e3daa6f5a9aedaf406fde"
CAP = 24
AST_RULES = {"no-extra-parens", "one-var"}
KEYWORDS = rp.KEYWORDS | set("""
break continue finally throw catch switch try case else of for do while void instanceof static function
arguments this super new class extends public private protected constructor return yield implements import
export enum as from interface satisfies const readonly abstract namespace module declare override keyof
object symbol unknown bigint never infer asserts get set accessor type is null undefined true false number
boolean string default async await var let in if with debugger delete typeof then elif and or not lambda
pass match def nonlocal global raise except assert None True False dict tuple str int float bool list
frozenset range print bytes open map filter set self cls zip del unless elsif begin nil until rescue ensure
when block_given""".split())


def eligible(row):
    """Keep the original token floor. Allow compact, complete expressions and real spread syntax."""
    rule, lang = row["rule"], row["lang"]
    if rule == "require-await" or any(line.rstrip() != line for line in row["after"].splitlines()):
        return "behaviour_or_whitespace"
    if lang == "sql" and ("double_nesting" in row["line"] or
                           (rule == "ST07" and re.match(r"select\s+\*", row["before"], re.I))):
        return "sql_ambiguous"
    return rp.validate(row, curated=True)


def sql_gate(rows):
    # Synthetic empty schemas only. EXPLAIN compiles both queries without executing them.
    tables = {
        "foo": "a,b,c,d,e,x,t,col_a,col_b,col_c,col_d,col_e,col_f,col_g",
        "bar": "a,b,c,y", "baz": "a,b,c,t,foo,bar", "qux": "a,b", "foo_table": "a,id",
        "t1": "a,x", "t2": "b,y", "table1": "bar", "t": "a,b", "example_table": "testy_testy_testy,test",
        "my_tbl": "id", "my_table": "foo", "users": "id", "customers": "user_id,first_name,last_name",
        "orders": "user_id", "schema.foo": "a,x", "schema.bar": "b,y", "x": "id,a,b,name,date",
        "y": "id,a", "fancy_table": "fab,tot", "mytable": "c1,species", "tab_a": "x",
        "table_name": "b_field,end_time,a_field", "subscriptions_xf": "metadata_migrated",
    }
    db = sqlite3.connect(":memory:")
    try:
        db.execute("ATTACH DATABASE ':memory:' AS schema")
        for table, columns in tables.items():
            db.execute(f"CREATE TABLE {table}({columns})")
        db.create_function("DATE_TRUNC", 2, lambda *_: None)
        db.execute("PRAGMA query_only=ON")
        for row in rows:
            try:
                for key in ("before", "after"):
                    if not re.match(r"\s*(SELECT|WITH)\b", row[key], re.I):
                        raise ValueError("unexpected SQL statement")
                    db.execute("EXPLAIN " + row[key])
            except sqlite3.Error:
                yield False
            else:
                yield True
    finally:
        db.close()


def compiler_checks(rows):
    checks = [x for x in rows if x["lang"] == "typescript" or x["rule"] in AST_RULES]
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(["node", str(rp.ROOT / "scripts/garden_pair_checks.cjs")],
                                input=json.dumps(checks), capture_output=True, check=True,
                                encoding="utf-8", cwd=work, timeout=300)
    return {tuple(rp.location(x)): value for x, value in
            zip(checks, rp.strict_json.loads(result.stdout), strict=True)}


def pool(raw):
    groups, targets, rejected = defaultdict(list), defaultdict(set), Counter()

    def key(row):
        return row["lang"], row["before"], row["rule"], rp.canonical_sha256(row["options"])

    for x in raw:
        for field in ("before", "after"):
            x[field] = x[field].strip("\n").rstrip() + "\n"
        targets[key(x)].add(x["after"])
        problem = eligible(x)
        if problem:
            rejected[problem] += 1
        else:
            groups[x["repo"], x["rule"]].append(x)
    replayed = rp.replay_tools(groups, extended=True)
    rows = [x for group in replayed.values() for x in group]
    rejected["replay"] = sum(map(len, groups.values())) - len(rows)
    if len({tuple(rp.location(x)) for x in rows}) != len(rows):
        raise ValueError("ambiguous fixture location")
    checks = compiler_checks(rows)
    sql = [x for x in rows if x["lang"] == "sql"]
    invalid_sql = {id(x) for x, ok in zip(sql, sql_gate(sql), strict=True) if not ok}
    valid = []
    for x in rows:
        result = checks.get(tuple(rp.location(x)))
        if len(targets[key(x)]) > 1:
            rejected["conflicting_targets"] += 1
        elif x["lang"] == "typescript" and result != [[], []]:
            rejected["ts_diagnostics"] += 1
        elif x["rule"] in AST_RULES and result is not True:
            rejected["ast"] += 1
        elif id(x) in invalid_sql:
            rejected["sql_plan"] += 1
        elif rp.normalized(x, "before") == rp.normalized(x, "after"):
            rejected["unchanged"] += 1
        else:
            valid.append(x)
    return valid, rejected


def compact(row):
    return min(len(row[k].strip()) for k in ("before", "after")) < 25


def questionable_python(text):
    tree = ast.parse(text)
    imports = [ast.dump(n) for n in tree.body if isinstance(n, (ast.ImportFrom, ast.Import))]
    if len(set(imports)) != len(imports):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in {"items", "values", "keys"} and isinstance(node.value, (ast.GeneratorExp, ast.UnaryOp)):
                return True
            if node.attr in {"__self__", "__func__"} and isinstance(node.value, ast.Lambda):
                return True
        if isinstance(node, ast.keyword) and node.arg == "shell":
            return True
    return False


def shortlist(rows):
    # Short cases must either add a rule or pass compiler checks / React rule replay.
    full = {(x["repo"], x["rule"]) for x in rows if not compact(x)}
    return [x for x in rows if (not compact(x) or (x["repo"], x["rule"]) not in full
            or x["lang"] in {"typescript", "python", "jsx"})
            and not re.search(r"\b(TODO|FIXME)\b|@type\b", x["before"])
            and x["rule"] != "style/redundant_self_assignment"
            and not (x["lang"] == "python" and questionable_python(x["after"]))]


def structure(row):
    text = row["before"]
    lang = row["lang"]
    if lang in {"javascript", "typescript", "jsx", "css"}:
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    elif lang in {"python", "ruby"}:
        text = re.sub(r"^\s*#[^\n]*", "", text, flags=re.M)
    elif lang == "sql":
        text = re.sub(r"--[^\n]*|/\*.*?\*/", "", text, flags=re.S).lower()
    if lang == "css":
        # CSS property names carry meaning. Keep them distinct from arbitrary variable names.
        text = re.sub(r"([\w-]+)(?=\s*:)", lambda m: " @" + m[1].lower().replace("-", "_") + " ", text)
        return tuple(t if t.startswith("@") or not t[0].isalnum() else "_"
                     for t in re.findall(r"@[\w-]+|[a-zA-Z_$][\w$]*|\d+(?:\.\d+)?|[^\s]", text))
    return tuple(t if t in KEYWORDS or t.lower() in rp.KEYWORDS or not t[0].isalnum() else "_"
                 for t in rp.TOKEN.findall(text))


def near(s, t):
    if 2 * min(len(s), len(t)) < 0.88 * (len(s) + len(t)):
        return False
    forward = SequenceMatcher(None, s, t, autojunk=False)
    return forward.quick_ratio() >= 0.88 and (
        forward.ratio() >= 0.88 or SequenceMatcher(None, t, s, autojunk=False).ratio() >= 0.88)


def choose(rows, previous, cap=CAP):
    # Model each collision as a symmetric edge. Pick scarce rules and low-conflict cases first.
    active = set(range(len(rows)))
    groups, matches, languages = defaultdict(set), defaultdict(set), defaultdict(list)
    shapes = list(map(structure, rows))
    neighbours = [set() for _ in rows]
    for i, x in enumerate(rows):
        groups[x["repo"], x["rule"]].add(i)
        languages[x["lang"]].append(i)
        for key in ("before", "after"):
            matches[rp.normalized(x, key)].add(i)
            matches["".join(x[key].split())].add(i)
        matches[shapes[i]].add(i)
        matches[("legacy", rp.comment_free_shape(x))].add(i)
        matches[("raw", rp.shape(x["before"]))].add(i)
    for indices in matches.values():
        for i in indices:
            neighbours[i].update(indices - {i})
    for indices in languages.values():
        for pos, i in enumerate(indices):
            for j in indices[:pos]:
                if j not in neighbours[i] and near(shapes[i], shapes[j]):
                    neighbours[i].add(j)
                    neighbours[j].add(i)

    def priority(i):
        x = rows[i]
        return (len(neighbours[i] & active), tuple(rp.location(x)) not in previous,
                abs(len(x["before"]) - 130), i)

    result = []
    for _ in range(cap):
        for _, group in sorted(groups.items(), key=lambda item: (len(item[1] & active), item[0])):
            if candidates := group & active:
                i = min(candidates, key=priority)
                result.append(rows[i])
                active.difference_update(neighbours[i] | {i})
    return result


def materialize(raw, tokenizer_dir):
    base = rp.check_base(rp.sources())
    expanded = rp.reference(expanded=True)
    old = set(map(tuple, expanded["locators"].values()))
    valid, excluded = pool(raw)
    candidates = shortlist(valid)
    excluded["review_filter"] = len(valid) - len(candidates)
    chosen = choose(candidates, old)
    excluded["similar_or_quota"] = len(candidates) - len(chosen)
    rp.check_pairs(chosen, base)
    rows = [rp.render(x, approved_for_training=True) for x in chosen]
    rp.unique(rows)
    rules = Counter((x["repo"], x["rule"]) for x in chosen)
    locators = [rp.location(x) for x in chosen]
    formats = dict(Counter(x["lang"] for x in chosen))
    prior = base["candidate"]
    manifest = {
        "version": "garden-regression-curated-1", "training_approved": True, "tier": "B",
        "expanded_sha256": rp.EXPANDED_SHA256, "sources_sha256": rp.SOURCES_SHA256,
        "extracted": len(raw), "excluded": dict(excluded), "added": len(rows),
        "by_format": formats, "rules": len(rules), "max_per_rule": max(rules.values()),
        "compact": sum(map(compact, chosen)), "retained": len(set(map(tuple, locators)) & old),
        "tool_replayed": len(rows) - formats["ruby"],
        "ast_compared": sum(x["rule"] in AST_RULES for x in chosen),
        "combined": {"total": prior["total"] + len(rows), "repairs": prior["repairs"] + len(rows),
                     "repositories": prior["repositories"] + len(formats),
                     "detection": base["base"]["train"]["detection"]},
        "jsonl_sha256": sha256(rp.serialize(rows)).hexdigest(), **rp.encode(rows, tokenizer_dir),
        "locations_sha256": rp.canonical_sha256(locators),
        "ordered_ids_sha256": rp.canonical_sha256([x["record_id"] for x in rows]),
    }
    return rows, manifest, locators


def build(cache, tokenizer_dir):
    raw = rp.extract(cache, rp.check_cache(cache), extended=True)
    return materialize(raw, tokenizer_dir)[:2]


def reference():
    doc = rp.strict_json.loads(rp.six.checked(rp.DATA / "curated.json", PIN))
    expanded = rp.reference(expanded=True)
    previous = rp.reference()
    n = doc["added"]
    expected = dict(expanded["combined"])
    for k in ("total", "repairs"):
        expected[k] += n - expanded["added"]
    if (doc["expanded_sha256"] != rp.EXPANDED_SHA256 or doc["sources_sha256"] != rp.SOURCES_SHA256
            or doc["training_approved"] is not True or doc["combined"] != expected
            or 5 * expected["total"] < 6 * previous["combined"]["total"]
            or doc["max_per_rule"] > CAP or doc["rules"] < expanded["rules"]
            or set(doc["by_format"]) != set(rp.LANG.values()) or n != sum(doc["by_format"].values())
            or n + sum(doc["excluded"].values()) != doc["extracted"]
            or doc["tool_replayed"] != n - doc["by_format"]["ruby"]):
        raise ValueError("inconsistent curated profile")
    return doc
