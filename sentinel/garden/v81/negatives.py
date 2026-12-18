"""Garden v8.1 Phase B2: property-scoped verified hard negatives mined from the approved fix trees.

Every Garden v8 negative so far is the corrected twin of a vulnerable function. The cross-family errors that
limit FPR at low thresholds come from code that *looks* risky (it calls a dangerous sink) but is protected.
This miner finds such code deterministically, in the same repositories, with evidence tied to one concrete
security property:

1. The source is an approved, built Garden v8 family whose verified fix (Tier A test/PoC or Tier B mechanism)
   added a catalogued safeguard call S for a sink class K (path, markup, exec, query, redirect, request,
   deserialize). S must be a strong safeguard *for K* (`STRONG`), never a generic name such as `test`/`strip`.
2. In the family's FIXED tree, a candidate unit U (function/method) qualifies when all hold:
   - U is not the analysed function, lies in a file the fix did not change, has the same text in the
     vulnerable tree (it is not part of the known vulnerability) and is 4–150 lines long;
   - U calls a sink of class K whose arguments are derived from U's parameters (deterministic def-use);
   - U calls the SAME safeguard S on an earlier line (or the sink is nested under a condition that calls S),
     and S's arguments share an identifier with the sink's arguments;
   - U is not the target of any other Garden family (no known advisory).
3. The label is `no_finding` *relative to the family's property (CWE) at that sink*, exactly the scope of the
   existing corrected twins. Basis: static, catalog- and syntax-based (Tier B-neg), never executable proof.

Only train-bucket repositories feed training; validation-bucket repositories feed the v8.1 evaluation pool.
Nothing in data/ holds code: the committed summary lists family ids, file paths, line ranges and hashes.

    ESS_TOKENIZER_JSON=... python -m sentinel.garden.v81.negatives mine
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from sentinel.eval.io import PROJECT_ROOT
from sentinel.garden.v8 import common, semantic

VERSION = "sentinel-garden-v81-negatives-6"
RUNS = PROJECT_ROOT / "runs" / "garden_v81"
OUT = RUNS / "negatives" / "candidates.jsonl"
SUMMARY = PROJECT_ROOT / "data" / "garden" / "v81" / "negatives_summary.json"
MIN_LINES, MAX_LINES = 4, 150
MAX_PER_FAMILY = 4  # no family's repository may dominate the negatives

# safeguards that are semantically appropriate for each sink class (exact callee names or patterns)
STRONG = {
    # containment, not mere normalization: abspath/realpath/Clean/normpath alone do not stop traversal (review of run 3)
    "path": re.compile(r"^(safe_join|secure_filename|basename|Base|HasPrefix|startsWith|startswith|commonpath|"
                       r"is_relative_to|relative_to|clean_path|_sanitize_filename|sanitize\w*|Sanitize\w*|_is_valid\w*|"
                       r"isSubPath|is_subpath|within\w*|isInside\w*|is_in_or_equal)$"),
    "markup": re.compile(r"^(escape\w*|Escape\w*|conditional_escape|html_escape|sanitize\w*|Sanitize\w*|"
                         r"encodeURIComponent|bleach_clean|clean|DOMPurify|purify|escapeHTML|escapeHtml|xss)$"),
    "exec": re.compile(r"^(quote|shellEscape|shell_quote|escapeShellArg|escape\w*|Escape\w*|sanitize\w*|validate\w*)$"),
    "query": re.compile(r"^(escape\w*|Escape\w*|quote\w*|QuoteIdentifier|sanitize\w*|parameterize\w*)$"),
    "redirect": re.compile(r"^(is_safe_url|url_has_allowed_host_and_scheme|isSafeRedirect|validate\w*(?:url|redirect|next)\w*|"
                           r"validate\w*(?:Url|URL|Redirect|Next)\w*|startsWith|startswith|HasPrefix|sanitizeUrl|"
                           r"isRelative\w*|isLocal\w*)$", re.I),
    "request": re.compile(r"^(validatePublicUrl|validate\w*|isPrivate\w*|is_private\w*|allow\w*|Allow\w*|isAllowed\w*)$"),
    # hasOwnProperty alone does not stop an own "__proto__" key from JSON.parse (run-5 review)
    "deserialize": re.compile(r"^(safe_load|SafeLoader|isSafeKey|isPrototypePolluted|validate\w*|sanitize\w*)$"),
}
# sinks that ACCESS the resource of the class (construction helpers such as path.join are not sinks here)
ACCESS_SINKS = {
    "path": re.compile(r"^(open|fopen|readFile|readFileSync|writeFile|writeFileSync|createReadStream|createWriteStream|"
                       r"unlink|unlinkSync|rmtree|copyfile|move|ReadFile|WriteFile|OpenFile|Create|Remove|RemoveAll|"
                       r"Rename|send_file|send_from_directory|sendFile|extract|extractall|Open|Symlink|Chmod)$"),
    "markup": re.compile(r"^(innerHTML|render_template_string|html|send|Write|WriteString|Fprintf|write)$"),
    "exec": re.compile(r"^(exec|execSync|execFile|execFileSync|spawn|spawnSync|system|popen|Popen|check_call|"
                       r"check_output|eval|Function|Command|CommandContext|StartProcess)$"),
    "query": re.compile(r"^(execute|executemany|raw|query|Query|QueryRow|Exec|QueryContext|ExecContext|Raw)$"),
    "redirect": re.compile(r"^(redirect|Redirect|HttpResponseRedirect)$"),
    "request": re.compile(r"^(urlopen|fetch|post|Post|NewRequest|NewRequestWithContext|Dial|request)$"),
    "deserialize": re.compile(r"^(loads|unserialize|deserialize|Unmarshal|merge|defaultsDeep|extend)$"),
}
RULES = ("fix_matched", "class_catalog")
PREFIX_CHECKS = {"startsWith", "startswith", "HasPrefix", "is_relative_to", "relative_to", "commonpath"}


def call_arguments(text: str, name: str) -> list[str] | None:
    """Top-level arguments of the call `name(...)` in a statement (Python call sites carry the whole statement,
    JavaScript/Go ones the parenthesized argument list)."""
    m = re.search(rf"\b{re.escape(name)}\s*\(", text)
    if m:
        body = text[m.end():]
    elif text.lstrip().startswith("("):
        body = text.lstrip()[1:]
    else:
        return None
    depth, args, current = 0, [], []
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
        elif ch == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    args.append("".join(current).strip())
    return [x for x in args if x]


def meaningful_guard(guard) -> bool:
    """Prefix/containment checks count only against a non-literal base (a directory or host variable): a test
    such as `path.startswith("http")` selects a branch, it does not confine the value. (Reviews of runs 1-3.)"""
    if guard.name in PREFIX_CHECKS:
        args = call_arguments(guard.arguments, guard.name) or call_arguments(guard.text, guard.name) or []
        # Go strings.HasPrefix(s, prefix) and Python commonpath([a, b]) differ from x.startswith(prefix)
        prefix = args[1] if guard.name == "HasPrefix" and len(args) > 1 else args[0] if args else ""
        return bool(prefix) and not prefix.startswith(("'", '"', "`", "b'", 'b"', "r'", 'r"', "f'", 'f"'))
    return True


IDENT = re.compile(r"[A-Za-z_]\w*")
NOISE = {"self", "this", "err", "ctx", "req", "res", "nil", "None", "null", "true", "false", "True", "False", "return"}
HANDLER_NAMES = {"r", "w", "c", "rw", "request", "response", "http"}  # handler plumbing shared by every statement


def strong_safeguards(family: dict[str, Any]) -> dict[str, set[str]]:
    """Sink class -> the fix's added safeguard callees that are appropriate for that class."""
    m = family.get("mechanism") or {}
    added = [s for s in m.get("new_safeguards", []) if s and not semantic.WEAK_SAFEGUARDS.match(s)]
    out: dict[str, set[str]] = {}
    for k in m.get("sink_classes", []):
        names = {s for s in added if STRONG[k].match(s)}
        if names:
            out[k] = names
    return out


def tree_index() -> dict[str, dict[str, Any]]:
    """family id -> acquired.json of its vulnerable/fixed trees."""
    out = {}
    for path in sorted((common.RUNS / "trees").glob("*/acquired.json")):
        meta = json.loads(path.read_text())
        if meta.get("status") == "acquired":
            out[meta["family_id"]] = {**meta, "root": path.parent}
    return out


NORMALIZERS = re.compile(r"\b(abspath|realpath|normpath|normalize|Clean|resolve|EvalSymlinks|Abs)\s*\(")


def normalized_operand(unit, guard) -> bool:
    """A path prefix check confines a value only if that value was normalized first (run-4 review: an unnormalized
    `p.startswith(base)` is bypassed by `..`): the checked operand calls a normalizer inline, or is a name the unit
    assigned from a normalizer on an earlier line."""
    args = call_arguments(guard.arguments, guard.name) or call_arguments(guard.text, guard.name) or []
    operand = args[0] if guard.name == "HasPrefix" and args else (guard.receiver or "")
    if not operand:
        m = re.search(rf"([A-Za-z_][\w.()\[\]'\"]*)\.{re.escape(guard.name)}\s*\(", guard.text)
        operand = m.group(1) if m else ""
    if NORMALIZERS.search(operand):
        return True
    names = set(IDENT.findall(operand)) - NOISE
    for call in unit.calls:
        if call.line >= guard.line:
            break
        m = re.match(r"\s*(?:const|let|var)?\s*([A-Za-z_]\w*)\s*:?=", call.text)
        if m and m.group(1) in names and NORMALIZERS.search(call.text):
            return True
    return False


def relation(unit, guard, sink) -> str | None:
    """How the safeguard call `guard` protects the value `sink` receives; None when it does not structurally.
    Accepted (review of run 2: a merely shared identifier, e.g. basename(x) for a display name while open(x)
    reads the raw x, is not protection):
      nested   - the sink is nested under a condition that calls the safeguard;
      inline   - the safeguard call is inside the sink's arguments;
      assigned - a sink argument is assigned from the safeguard's result on an earlier line;
      exit     - an early exit before the sink tests a condition that calls the safeguard on a sink argument."""
    call = rf"\b{re.escape(guard.name)}\s*\("
    names = set(IDENT.findall(sink.arguments)) - NOISE - HANDLER_NAMES
    # nested: the enclosing condition is the safeguard's own line and tests a value the sink receives (run-5 review:
    # an unrelated outer condition, or a host check above a redirect to a fixed host, is not protection)
    if any(line == guard.line and re.search(call, cond) and names & set(IDENT.findall(cond)) for line, cond in sink.conditions):
        return "nested"
    if re.search(call, sink.arguments):
        return "inline"
    m = re.match(r"\s*(?:const|let|var)?\s*([A-Za-z_]\w*)\s*:?=(?!=)", guard.text)
    if m and m.group(1) in names and re.search(call, guard.text) and not guard.text.rstrip().endswith(","):
        return "assigned"  # a statement-level assignment, never a keyword argument (run-5 review)
    for line, cond in unit.early_exits:
        if guard.line <= line < sink.line and re.search(call, cond) and names & set(IDENT.findall(cond)):
            return "exit"
    return None


def qualifies(unit, sink_class: str, safeguards) -> dict[str, Any] | None:
    """Static evidence that `unit` applies a safeguard (a name in the set, or a match of the class pattern)
    to the value an access sink of class K receives, the sink argument being derived from the unit's parameters."""
    sink_re = ACCESS_SINKS[sink_class]
    accept = (lambda name: name in safeguards) if isinstance(safeguards, set) else (lambda name: bool(safeguards.match(name)))
    tainted = set(unit.params)
    for sink in unit.calls:
        if not sink_re.match(sink.name):
            continue
        if not (tainted & set(IDENT.findall(sink.arguments))) and not _derived(unit, sink):
            continue
        for guard in unit.calls:
            if not accept(guard.name) or guard.line > sink.line or not meaningful_guard(guard):
                continue
            if sink_class == "path" and guard.name in PREFIX_CHECKS - {"commonpath"} and not normalized_operand(unit, guard):
                continue
            how = relation(unit, guard, sink)
            if how:
                return {"sink": sink.name, "sink_line": sink.line, "safeguard": guard.name, "safeguard_line": guard.line,
                        "relation": how}
    return None


def _derived(unit, sink) -> bool:
    """Is a sink argument assigned (one step) from a parameter earlier in the unit?"""
    params = set(unit.params)
    names = set(IDENT.findall(sink.arguments))
    for call in unit.calls:
        if call.line >= sink.line:
            break
        m = re.match(r"\s*(?:const|let|var)?\s*([A-Za-z_]\w*)\s*:?=", call.text)
        if m and m.group(1) in names and params & set(IDENT.findall(call.arguments)):
            return True
    return False


def known_targets(families: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    out = set()
    for f in families:
        t = f.get("target") or {}
        for side in ("vulnerable_unit", "corrected_unit"):
            if t.get(side):
                out.add((f.get("repository_key", ""), t.get("file", ""), t[side]["name"]))
    return out


def mine(limit_families: int | None = None) -> dict[str, Any]:
    from sentinel.ess import context as cx

    families = [json.loads(p.read_text()) for p in sorted((common.RUNS / "families").glob("*.json"))]
    trees = tree_index()
    targets = known_targets(families)
    stats = Counter()
    rows: list[dict[str, Any]] = []
    def classes(f):  # rule fix_matched: the fix's own strong safeguard; rule class_catalog: any strong one of the class
        matched = strong_safeguards(f)
        return {k: (matched[k], "fix_matched") if k in matched else (STRONG[k], "class_catalog")
                for k in (f.get("mechanism") or {}).get("sink_classes", [])}
    eligible = [f for f in families if f.get("status") == "built" and (f.get("rights") or {}).get("pool") == "approved"
                and f.get("split") in ("train", "validation") and f["family_id"] in trees and classes(f)]
    for f in eligible[:limit_families]:
        meta = trees[f["family_id"]]
        changed = {p for _, p in meta.get("changed_files", [])}
        fixed = cx.Repository(meta["root"] / "fixed", f["language"])
        vulnerable = cx.Repository(meta["root"] / "vulnerable", f["language"])
        found = 0
        for sink_class, (names, rule) in sorted(classes(f).items()):
            for path in fixed.files:
                if path in changed or found >= MAX_PER_FAMILY:
                    continue
                text = fixed.text(path) or ""
                if isinstance(names, set) and not any(n in text for n in names):
                    continue  # cheap prefilter: the fix's safeguard name must occur in the file
                if not ACCESS_SINKS[sink_class].pattern or not re.search(
                        r"\b(" + ACCESS_SINKS[sink_class].pattern.strip("^$").strip("()") + r")\s*\(", text):
                    continue  # no access sink of the class in this file
                for unit in fixed.units(path):
                    stats["units_scanned"] += 1
                    size = unit.end - unit.start + 1
                    if not MIN_LINES <= size <= MAX_LINES or (f["repository_key"], path, unit.name) in targets:
                        continue
                    body = "\n".join(fixed.lines(path, unit.start, unit.end))
                    if body not in (vulnerable.text(path) or ""):
                        stats["changed_or_missing_in_vulnerable_tree"] += 1
                        continue
                    evidence = qualifies(unit, sink_class, names)
                    if evidence is None:
                        continue
                    found += 1
                    rows.append({"negative_id": "gv81-neg-" + hashlib.sha256(
                        f"{f['repository_key']}:{meta['fixed_revision']}:{path}:{unit.start}:{unit.name}".encode()).hexdigest()[:16],
                        "source_family": f["family_id"], "repository_key": f["repository_key"], "split": f["split"],
                        "language": f["language"], "fixed_revision": meta["fixed_revision"], "file": path,
                        "unit": unit.name, "lines": [unit.start, unit.end], "property_cwe": f["primary_cwe"],
                        "sink_class": sink_class, "evidence": evidence, "source_tier": f["tier"],
                        "tier": "B-neg", "rule": rule,
                        "basis": "static: " + ("the verified fix's own safeguard" if rule == "fix_matched" else
                                               "a class-appropriate catalogued safeguard") + " guards an access sink of the class (names, syntax)",
                        "unit_sha256": hashlib.sha256(body.encode()).hexdigest()})
                    if found >= MAX_PER_FAMILY:
                        break
        stats["families_with_negatives"] += bool(found)
    # one negative per unit text (the same helper can be reached from several families)
    unique, seen = [], set()
    for r in sorted(rows, key=lambda r: r["negative_id"]):
        if r["unit_sha256"] not in seen:
            seen.add(r["unit_sha256"])
            unique.append(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in unique))
    summary = {"version": VERSION, "eligible_families": len(eligible), "negatives": len(unique),
               "by_split": Counter(r["split"] for r in unique), "by_sink_class": Counter(r["sink_class"] for r in unique),
               "by_language": Counter(r["language"] for r in unique), "by_source_tier": Counter(r["source_tier"] for r in unique),
               "by_rule": Counter(r["rule"] for r in unique), "by_cwe": Counter(r["property_cwe"] for r in unique),
               "families_with_negatives": stats["families_with_negatives"], "units_scanned": stats["units_scanned"],
               "rejected_changed_or_missing_in_vulnerable_tree": stats["changed_or_missing_in_vulnerable_tree"],
               "candidates_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
               "items": [{k: r[k] for k in ("negative_id", "source_family", "repository_key", "split", "file", "lines",
                                            "property_cwe", "sink_class", "rule", "unit_sha256")} | {"evidence": r["evidence"]}
                         for r in unique]}
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=1, sort_keys=True, default=dict) + "\n")
    return {k: v for k, v in summary.items() if k != "items"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v81.negatives")
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--limit-families", type=int)
    sub.add_parser("verify")
    args = parser.parse_args(argv)
    if args.command == "verify":
        print(json.dumps(verify_candidates(), indent=1, sort_keys=True))
        return 0
    print(json.dumps(mine(args.limit_families), indent=1, sort_keys=True, default=dict))
    return 0



# ---------------------------------------------------------------------------------------------
# Semantic verification (sentinel.garden.v81.verify_negative): the structural candidates above are only proposals
# ---------------------------------------------------------------------------------------------
VERIFIED = RUNS / "negatives" / "verified.jsonl"


def verify_candidates() -> dict[str, Any]:
    """Every mined candidate re-checked by the AST (Python) or whole-argument (Go/JS) verifier; the verdict and
    its reason are added to the committed summary. Only verified candidates are written to VERIFIED."""
    from sentinel.ess import context as cx
    from sentinel.garden.v81 import verify_negative

    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    verdicts, verified = {}, []
    for r in rows:
        root = common.RUNS / "trees" / r["fixed_revision"] / "fixed"
        repo = cx.Repository(root, r["language"])
        unit = next((u for u in repo.units(r["file"]) if u.start == r["lines"][0] and u.name == r["unit"]), None)
        if unit is None:
            verdicts[r["negative_id"]] = {"verified": False, "reason": "unit_not_found"}
            continue
        source = "\n".join(repo.lines(r["file"], unit.start, unit.end))
        if hashlib.sha256(source.encode()).hexdigest() != r["unit_sha256"]:
            verdicts[r["negative_id"]] = {"verified": False, "reason": "unit_changed_since_mining"}
            continue
        sink = next((c for c in unit.calls if c.name == r["evidence"]["sink"] and c.line == r["evidence"]["sink_line"]), None)
        result = verify_negative.verify(r, source, sink.arguments if sink else None)
        verdicts[r["negative_id"]] = result
        if result["verified"]:
            verified.append({**r, "verification": result})
    VERIFIED.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in verified))
    summary = json.loads(SUMMARY.read_text())
    for item in summary["items"]:
        item["verification"] = {k: v for k, v in verdicts.get(item["negative_id"], {}).items() if k != "assumptions"}
    summary["verification"] = {"verifier": "sentinel.garden.v81.verify_negative", "candidates": len(rows),
                               "verified": len(verified),
                               "rejected_by_reason": dict(Counter(v.get("reason") for v in verdicts.values() if not v["verified"])),
                               "use": "property-scoped; excluded from the global detection SFT (the detection prompt asks "
                                      "for any vulnerability, these labels cover one property only)"}
    SUMMARY.write_text(json.dumps(summary, indent=1, sort_keys=True, default=dict) + "\n")
    return summary["verification"]


if __name__ == "__main__":
    raise SystemExit(main())
