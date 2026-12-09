"""ESS-0 pilot corpus: variants, matched ESS-1 conditions and evidence-linked supervision.

For each accepted family:

- **vulnerable** (variant A of the brief): the function under analysis in the vulnerable tree;
- **corrected** (variant B): the same function after the image's original fix, labelled
  `no_finding` only relative to the family's security property and analysis scope, and only
  because the fix made the executable PoC pass;
- **insufficient** (variant C): a caller of the function whose model-visible input (code and context,
  in every condition) is byte-identical in the vulnerable and corrected trees while the PoC outcome
  differs, so no decision is supported (`abstain`). Families without such a caller have no C.

Each variant is rendered under the ESS-1 conditions with one procedure for both trees:
A isolated excerpt, B reconstructed context, C context plus deterministic facts, D oracle context
(diagnostic only: units touched by the fix). Model-visible inputs carry only the fields of the frozen
detection prompt (language, file, context, code). Labels, fix diffs, CVE identifiers, test outcomes
and supervision stay in the private records.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from sentinel.ess import context as cx
from sentinel.ess import patcheval

VERSION = "ess-pilot-corpus-v1"
CONDITIONS = ("A_isolated", "B_context", "C_context_facts", "D_oracle_context")
PRIMARY_CONDITIONS = ("A_isolated", "B_context", "C_context_facts")
VARIANTS = ("vulnerable", "corrected", "insufficient")
MAX_TARGET_LINES = 150
SALT = "ess-pilot-v1-items"
_REDACT = re.compile(r"\b(CVE-\d{4}-\d{4,}|GHSA-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4})\b|"
                     r"https?://\S*(?:advisories|security/advisories|nvd\.nist\.gov|cve\.org|huntr\.dev|snyk\.io/vuln)\S*",
                     re.I)
LANGUAGE_NAMES = {"python": "Python", "javascript": "JavaScript", "typescript": "TypeScript", "go": "Go"}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def item_id(family: str, variant: str) -> str:
    # salted so the identifier reveals neither the family nor the variant
    return "ess1-" + sha(f"{SALT}:{family}:{variant}")[:16]


def redact(text: str) -> tuple[str, int]:
    return _REDACT.subn("<redacted>", text)


def changed_lines(old: str, new: str) -> tuple[set[int], set[int]]:
    """1-based lines removed/replaced in `old` and added/replaced in `new`."""
    a, b = old.split("\n"), new.split("\n")
    removed, added = set(), set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed |= set(range(i1 + 1, i2 + 1))
        if tag in ("replace", "insert"):
            added |= set(range(j1 + 1, j2 + 1))
            if i1 == i2:  # pure insertion: attribute it to the surrounding old lines
                removed |= {max(i1, 1), min(i1 + 1, len(a))}
    return removed, added


def map_region(old: str, new: str, start: int, end: int) -> tuple[int, int]:
    """The lines of `new` that correspond to old lines start..end (insertions inside the range included)."""
    a, b = old.split("\n"), new.split("\n")
    lo = hi = None
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if i2 < start and not (tag == "insert" and i1 == start - 1):
            continue
        if i1 >= end and not (tag == "insert" and i1 == end):
            break
        if tag == "equal":
            first = j1 + max(start - 1 - i1, 0)
            last = j1 + min(end, i2) - i1 - 1
        else:
            first, last = j1, max(j2 - 1, j1)
        lo = first if lo is None else min(lo, first)
        hi = last if hi is None else max(hi, last)
    return (lo + 1, hi + 1) if lo is not None else (start, end)


def region_unit(path: str, language: str, start: int, end: int) -> cx.Unit:
    """A non-function target (expression-bodied arrow, class-level constants): the region itself."""
    return cx.Unit(path, language, "<region>", None, start, end, [], [], [])


def _ranges(lines: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for n in sorted(lines):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return out


def _unit_text(repo: cx.Repository, unit: cx.Unit) -> str:
    return "\n".join(repo.lines(unit.file, unit.start, unit.end))


FACTS_HEADER = ("Analysis facts (deterministic syntax unless marked heuristic; unresolved means no repository "
                "definition was found; 'code line' refers to the numbered code below):")


def _render_fact(fact: dict[str, Any], unit: cx.Unit) -> str:
    ev = fact["evidence"]
    where = (f"code line {ev['line'] - unit.start + 1}" if ev["file"] == unit.file and unit.start <= ev["line"] <= unit.end
             else f"{ev['file']}:{ev['line']}")
    return f"- [{fact['basis']}] {where}: {fact['claim']}"


def _visible(fact: dict[str, Any], unit: cx.Unit, blocks: list[cx.Block]) -> bool:
    ev = fact["evidence"]
    if ev["file"] == unit.file and unit.start <= ev["line"] <= unit.end:
        return True
    return any(b.file == ev["file"] and b.start <= ev["line"] <= b.end and b.role != "withheld" for b in blocks)


_BASIS_ORDER = {"deterministic_syntax": 0, "unresolved": 1, "heuristic_catalog": 2}


def render_context(condition: str, unit: cx.Unit, blocks: list[cx.Block], facts: list[dict[str, Any]],
                   deps: list[dict[str, Any]], oracle: list[cx.Block], *, fact_limit: int = 60,
                   with_deps: bool = True) -> str | None:
    if condition == "A_isolated":
        return None
    parts = []
    if condition == "D_oracle_context":
        parts += [b.render() for b in oracle]
    parts += [b.render() for b in blocks]
    if condition == "C_context_facts":
        shown = sorted((f for f in facts if _visible(f, unit, blocks)),
                       key=lambda f: (_BASIS_ORDER.get(f["basis"], 9), f["evidence"]["file"] != unit.file,
                                      f["evidence"]["file"], f["evidence"]["line"], f["kind"]))[:fact_limit]
        if shown:
            parts.append(FACTS_HEADER + "\n" + "\n".join(_render_fact(f, unit) for f in shown))
        if with_deps and deps:
            parts.append("Declared dependencies: " + ", ".join(f"{d['name']} {d['version']}".strip() for d in deps[:15]))
    return "\n\n".join(parts) or None


def _oracle_blocks(repo: cx.Repository, unit: cx.Unit, touched: dict[str, set[int]]) -> list[cx.Block]:
    blocks = []
    for path in sorted(touched):
        for other in repo.units(path):
            if other.key == unit.key or not any(other.start <= n <= other.end for n in touched[path]):
                continue
            if other.end - other.start + 1 <= cx.MAX_UNIT_LINES:
                blocks.append(cx.Block("related", other.file, other.start, other.end,
                                       repo.lines(other.file, other.start, other.end), other.name))
    return blocks[:6]


def _materials(repo: cx.Repository, unit: cx.Unit, touched: dict[str, set[int]],
               withheld: frozenset[str] = frozenset(), options: dict[str, Any] | None = None) -> dict[str, Any]:
    ctx = cx.context_for(repo, unit, withheld=set(withheld), **{k: v for k, v in (options or {}).items() if k == "constant_limit"})
    blocks = ctx["blocks"]
    visible_units = [unit] + [u for b in blocks if b.role in ("callee", "caller", "caller (name match)")
                              for u in repo.units(b.file) if u.start == b.start and u.name == b.name]
    return {"unit": unit, "blocks": blocks, "facts": cx.facts_for(repo, visible_units),
            "deps": cx.dependency_facts(repo.root), "oracle": _oracle_blocks(repo, unit, touched) if touched else [],
            "meta": {"notes": ctx["notes"], "call_resolution": ctx["call_resolution"],
                     "callers_found": ctx["callers_found"], "caller_basis": ctx["caller_basis"]}}


def _fit(condition: str, m: dict[str, Any], base: dict[str, Any], budget: "Budget | None",
         options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Render one condition; drop deterministically until the prompt fits the token budget. With
    `drop_imports_first` (Garden v8) the import block is the first block dropped instead of the last: it rarely
    decides a security property, while a callee or constant may."""
    blocks, oracle, fact_limit, with_deps = list(m["blocks"]), list(m["oracle"]), 60, True
    if (options or {}).get("drop_imports_first") and blocks and blocks[0].role == "imports":
        blocks = blocks[1:] + blocks[:1]  # rendered last, dropped first; same order for every variant
    dropped = {"blocks": 0, "oracle_blocks": 0, "facts": 0, "dependencies": False}
    def item() -> dict[str, Any]:
        return {**base, "condition": condition,
                "context": render_context(condition, m["unit"], blocks, m["facts"], m["deps"], oracle,
                                          fact_limit=fact_limit, with_deps=with_deps)}
    current = item()
    while budget is not None and current["context"] is not None and budget.tokens(current) > PROMPT_BUDGET_TOKENS:
        if condition == "C_context_facts" and with_deps and m["deps"]:
            with_deps, dropped["dependencies"] = False, True
        elif condition == "D_oracle_context" and oracle and not blocks:
            oracle.pop()
            dropped["oracle_blocks"] += 1
        elif blocks:
            blocks.pop()
            dropped["blocks"] += 1
        elif oracle:
            oracle.pop()
            dropped["oracle_blocks"] += 1
        elif condition == "C_context_facts" and fact_limit > 0:
            fact_limit = max(0, fact_limit - 10)
            dropped["facts"] += 10
        else:
            break
        current = item()
    shown = [b for b in blocks]
    return current, {"dropped": dropped, "blocks": [{"role": b.role, "name": b.name, "file": b.file,
                                                     "lines": [b.start, b.end]} for b in shown],
                     "tokens": budget.tokens(current) if budget is not None else None}


def _find_fixed_unit(fixed: cx.Repository, path: str, unit: cx.Unit, added: set[int]) -> cx.Unit | None:
    units = fixed.units(path)
    same = ([u for u in units if u.name == unit.name and u.owner == unit.owner]
            or [u for u in units if u.name == unit.name])
    if not same:
        return None
    touching = [u for u in same if any(u.start <= n <= u.end for n in added)]
    pool = touching or same
    return min(pool, key=lambda u: abs(u.start - unit.start))


def build_family(candidate: dict[str, Any], outcome: dict[str, Any], case_root: Path,
                 budget: "Budget | None" = None, context_options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Model-visible inputs (per condition) and private records for one verified family. `context_options`
    (Garden v8 only; None reproduces ESS-1): `constant_limit` and `drop_imports_first`, applied identically
    to every variant and tree."""
    options = context_options or {}
    cve, family, language = candidate["cve"], candidate["family_id"], candidate["language"]
    vroot, froot = case_root / "vulnerable", case_root / "fixed"
    vrepo, frepo = cx.Repository(vroot, language), cx.Repository(froot, language)
    patch_paths = outcome["patch"]["paths"]
    touched_v, touched_f = {}, {}
    for path in patch_paths:
        old = (vroot / path).read_text(errors="replace") if (vroot / path).is_file() else ""
        new = (froot / path).read_text(errors="replace") if (froot / path).is_file() else ""
        removed, added = changed_lines(old, new)
        if old:
            touched_v[path] = removed
        if new:
            touched_f[path] = added
    record: dict[str, Any] = {"family_id": family, "cve": cve, "language": language, "status": "built", "issues": []}
    # primary target: among vulnerable regions inside a parsed function, the one with the most changed
    # lines (dataset order breaks ties); module-level regions cannot be a function-level target
    regions = [t for t in outcome["line_map"]["targets"] if t["side"] == "vulnerable" and t.get("lines")]
    scored = []
    for i, region in enumerate(regions):
        unit = cx.target_unit(vrepo, region["file_path"], *region["lines"])
        if unit is None and region["lines"][1] - region["lines"][0] + 1 <= MAX_TARGET_LINES:
            unit = region_unit(region["file_path"], language, *region["lines"])
        if unit is None:
            continue
        hits = len([n for n in touched_v.get(region["file_path"], ()) if region["lines"][0] <= n <= region["lines"][1]])
        scored.append((hits, -i, region, unit))
    best = max(scored, key=lambda s: (s[0], s[1])) if scored else None
    if best is None or best[0] == 0:
        record.update(status="excluded", reason="target_region_not_changed_by_verified_fix" if scored else "target_not_parsed")
        return {"record": record, "inputs": {}, "labels": {}}
    region, unit = best[2], best[3]
    path = region["file_path"]
    if unit.end - unit.start + 1 > MAX_TARGET_LINES:
        # the nested function with the most changed lines (earliest on ties) becomes the target
        changed = touched_v.get(path, set())
        nested = [u for u in vrepo.units(path) if unit.start <= u.start and u.end <= unit.end and u.key != unit.key
                  and u.end - u.start + 1 <= MAX_TARGET_LINES]
        ranked = sorted(nested, key=lambda u: (-sum(u.start <= n <= u.end for n in changed), u.start))
        if ranked and any(ranked[0].start <= n <= ranked[0].end for n in changed):
            record["issues"].append(f"target_narrowed_from_{unit.end - unit.start + 1}_lines")
            unit = ranked[0]
    if unit.end - unit.start + 1 > MAX_TARGET_LINES:
        record.update(status="excluded", reason=f"target_exceeds_{MAX_TARGET_LINES}_lines")
        return {"record": record, "inputs": {}, "labels": {}}
    funit = None if unit.name == "<region>" else _find_fixed_unit(frepo, path, unit, touched_f.get(path, set()))
    if unit.name == "<region>" and (froot / path).is_file():
        old_text, new_text = (vroot / path).read_text(errors="replace"), (froot / path).read_text(errors="replace")
        funit = region_unit(path, language, *map_region(old_text, new_text, unit.start, unit.end))
        record["issues"].append("non_function_region_target")
    if funit is None:
        # renamed by the fix: the corrected-side dataset region, else the function with the most added lines
        added = touched_f.get(path, set())
        mapped = [cx.target_unit(frepo, x["file_path"], *x["lines"]) for x in outcome["line_map"]["targets"]
                  if x["side"] == "fixed" and x.get("lines") and x["file_path"] == path]
        pool = [u for u in mapped if u is not None] or frepo.units(path)
        ranked = sorted(pool, key=lambda u: (-sum(u.start <= n <= u.end for n in added), abs(u.start - unit.start)))
        if ranked and any(ranked[0].start <= n <= ranked[0].end for n in added):
            funit = ranked[0]
            record["issues"].append("corrected_target_renamed")
    if funit is None:
        record.update(status="excluded", reason="corrected_target_not_found")
        return {"record": record, "inputs": {}, "labels": {}}
    if funit.end - funit.start + 1 > MAX_TARGET_LINES:
        record.update(status="excluded", reason=f"corrected_target_exceeds_{MAX_TARGET_LINES}_lines")
        return {"record": record, "inputs": {}, "labels": {}}
    v_changed = sorted(n - unit.start + 1 for n in touched_v.get(path, ()) if unit.start <= n <= unit.end)
    f_changed = sorted(n - funit.start + 1 for n in touched_f.get(path, ()) if funit.start <= n <= funit.end)
    outside = {p: len(v) for p, v in touched_v.items() if p != path or any(not unit.start <= n <= unit.end for n in v)}
    record["issues"] += [] if unit.end - unit.start + 1 <= MAX_TARGET_LINES else ["target_long"]
    variants: dict[str, dict[str, Any]] = {}
    for variant, repo, target, touched in (("vulnerable", vrepo, unit, touched_v), ("corrected", frepo, funit, touched_f)):
        variants[variant] = {"materials": _materials(repo, target, touched, options=options), "code": _unit_text(repo, target),
                             "file": target.file,
                             "unit": {"name": target.name, "owner": target.owner, "lines": [target.start, target.end]}}
    # insufficient context: an unchanged caller of the target, else of another function the fix changed, whose
    # fitted input (with every changed definition withheld) is identical in both trees in every condition
    insufficient = None
    changed_units = [unit] + [u for p, lines in sorted(touched_v.items()) for u in vrepo.units(p)
                              if u.key != unit.key and u.name != "<region>" and any(u.start <= n <= u.end for n in lines)]
    withheld = frozenset(u.name for u in changed_units if u.name != "<region>")
    candidates, seen_callers = [], set()
    for changed in changed_units:
        if changed.name == "<region>":
            continue
        for caller, basis in cx.find_callers(vrepo, changed):
            if caller.key not in seen_callers and caller.name not in withheld:
                seen_callers.add(caller.key)
                candidates.append((caller, basis, changed))
    for caller, basis, changed in candidates:
        twin = next((u for u in frepo.units(caller.file) if u.name == caller.name and u.owner == caller.owner
                     and _unit_text(frepo, u) == _unit_text(vrepo, caller)), None)
        if twin is None:
            continue
        vm, fm = _materials(vrepo, caller, {}, withheld, options), _materials(frepo, twin, {}, withheld, options)
        vm["oracle"], fm["oracle"] = [], []
        # keep only context that is literally unchanged by the fix: blocks with identical rendering and facts
        # whose rendered line is identical; the item stays undecidable without any fix-dependent content
        fixed_blocks = {b.render() for b in fm["blocks"]}
        fixed_facts = {_render_fact(fact, twin) for fact in fm["facts"]}
        kept_blocks = [b for b in vm["blocks"] if b.render() in fixed_blocks]
        kept_facts = [fact for fact in vm["facts"] if _render_fact(fact, caller) in fixed_facts]
        reduced = len(kept_blocks) < len(vm["blocks"]) or len(kept_facts) < len(vm["facts"]) or vm["deps"] != fm["deps"]
        vm = {**vm, "blocks": kept_blocks, "facts": kept_facts, "deps": vm["deps"] if vm["deps"] == fm["deps"] else []}
        fm = {**vm, "unit": twin}
        code = _unit_text(vrepo, caller)
        base = {"language": LANGUAGE_NAMES[language], "file": caller.file, "code": redact(code)[0]}
        same = True
        for condition in CONDITIONS:
            a, _ = _fit(condition, vm, base, budget, options)
            b, _ = _fit(condition, fm, base, budget, options)
            if redact(a["context"] or "")[0] != redact(b["context"] or "")[0]:
                same = False
                break
        if not same:
            continue
        if reduced:
            record["issues"].append("insufficient_context_restricted_to_unchanged_blocks")
        insufficient = {"materials": vm, "code": code, "file": caller.file, "caller_basis": basis,
                        "unit": {"name": caller.name, "owner": caller.owner, "lines": [caller.start, caller.end]},
                        "withheld_callee": changed.name,
                        "call_lines": sorted({c.line - caller.start + 1 for c in caller.calls if c.name in withheld})}
        break
    if insufficient is None:
        record["issues"].append("no_caller_with_identical_input_in_both_trees")
    else:
        variants["insufficient"] = insufficient
    inputs: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in CONDITIONS}
    rendering: dict[str, dict[str, Any]] = {}
    redactions = 0
    for variant, body in variants.items():
        code, n1 = redact(body["code"])
        redactions += n1
        base = {"item_id": item_id(family, variant), "language": LANGUAGE_NAMES[language], "file": body["file"],
                "code": code}
        rendering[variant] = {}
        for condition in CONDITIONS:
            fitted, info = _fit(condition, body["materials"], base, budget, options)
            if fitted["context"] is not None:
                fitted["context"], n2 = redact(fitted["context"])
                redactions += n2
            inputs[condition][variant] = fitted
            rendering[variant][condition] = info
    record["redactions"] = redactions
    over = [f"{v}/{c}" for v, r in rendering.items() for c, info in r.items()
            if info["tokens"] is not None and info["tokens"] > PROMPT_BUDGET_TOKENS]
    if over and all(o.startswith("insufficient/") for o in over):
        # the abstention item is optional: drop it rather than the verified family
        record["issues"].append("insufficient_variant_exceeds_budget")
        variants.pop("insufficient")
        insufficient = None
        for condition in CONDITIONS:
            inputs[condition].pop("insufficient", None)
        rendering.pop("insufficient")
    elif over:
        record.update(status="excluded", reason="prompt_exceeds_budget_without_context:" + ",".join(over))
    labels = {
        "vulnerable": {"decision": "finding", "cwe": candidate["primary_cwe"], "alternate_cwes": candidate["cwes"][1:],
                       "localization": _ranges(v_changed), "basis": "poc_fails_on_this_code"},
        "corrected": {"decision": "no_finding", "scope": "security property of the family, within the function and "
                      "the supplied context", "basis": "poc_passes_after_original_fix", "localization": _ranges(f_changed)},
    }
    if insufficient is not None:
        labels["insufficient"] = {"decision": "abstain", "basis": "identical_input_in_vulnerable_and_corrected_trees",
                                  "withheld_callee": insufficient["withheld_callee"],
                                  "localization": _ranges(insufficient["call_lines"])}
    record.update({
        "target": {"file": path, "vulnerable_unit": variants["vulnerable"]["unit"],
                   "corrected_unit": variants["corrected"]["unit"], "changed_lines_in_target": len(v_changed),
                   "changed_lines_outside_target": outside},
        "variants": sorted(variants),
        "context": {v: {**{k: b["materials"]["meta"][k] for k in ("notes", "callers_found", "caller_basis")},
                        "rendering": rendering[v]} for v, b in variants.items()},
        "insufficient_caller_basis": insufficient["caller_basis"] if insufficient else None,
    })
    # Garden v8 inferability (not part of the ESS-1 record): definitions changed by the fix outside the
    # target functions that those functions reference (callees or module constants)
    def outside_names(repo: cx.Repository, touched: dict[str, set[int]], target: cx.Unit) -> set[str]:
        names: set[str] = set()
        for p, lines in touched.items():
            rest = {n for n in lines if p != target.file or not target.start <= n <= target.end}
            if not rest:
                continue
            for u in repo.units(p):
                enclosing = u.file == target.file and u.start <= target.start and target.end <= u.end
                if u.name != "<region>" and u.key != target.key and not enclosing and any(u.start <= n <= u.end for n in rest):
                    names.add(u.name)
            for name, (a, b) in repo.module_constants(p).items():
                if any(a <= n <= b for n in rest):
                    names.add(name)
        return names
    def referenced(names: set[str], code: str) -> list[str]:
        return sorted(n for n in names if n not in (unit.name, funit.name)
                      and re.search(r"(?<![\w$])" + re.escape(n) + r"(?![\w$])", code))
    outside_dependencies = {"vulnerable": referenced(outside_names(vrepo, touched_v, unit), variants["vulnerable"]["code"]),
                            "corrected": referenced(outside_names(frepo, touched_f, funit), variants["corrected"]["code"])}
    return {"record": record, "inputs": inputs, "labels": labels,
            "units": {v: {**b["unit"], "file": b["file"]} for v, b in variants.items()},
            "outside_dependencies": outside_dependencies,
            "facts": {v: b["materials"]["facts"] for v, b in variants.items()},
            "dependencies": variants["vulnerable"]["materials"]["deps"],
            "call_resolution": {v: b["materials"]["meta"]["call_resolution"] for v, b in variants.items()}}


# ---------------------------------------------------------------------------------------------
# Token budget (the frozen detection prompt, measured with the pinned foundation tokenizer)
# ---------------------------------------------------------------------------------------------
PROMPT_BUDGET_TOKENS = 3584  # E2/Q1 trained at 4096 tokens; 512 remain for the response
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"


class Budget:
    def __init__(self, tokenizer_json: Path) -> None:
        raw = Path(tokenizer_json).read_bytes()
        if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256:
            raise ValueError("tokenizer.json does not match the pinned foundation tokenizer")
        from tokenizers import Tokenizer
        from sentinel.eval import prompt

        self.tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        self.prompt = prompt

    def tokens(self, item: dict[str, Any]) -> int:
        messages = self.prompt.build_messages({"language": item["language"], "file": item["file"],
                                               "context": item["context"], "code": item["code"]})
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids) + 8  # generation prefix

    def fit(self, item: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Drop trailing context blocks (callers, then callees, then constants) until the prompt fits."""
        dropped = 0
        while item["context"] and self.tokens(item) > PROMPT_BUDGET_TOKENS:
            parts = item["context"].split("\n\n")
            item = {**item, "context": "\n\n".join(parts[:-1]) or None}
            dropped += 1
        return item, dropped


# ---------------------------------------------------------------------------------------------
# Semantic supervision (structured, evidence-linked; private target)
# ---------------------------------------------------------------------------------------------
def supervision(family: dict[str, Any], candidate: dict[str, Any], outcome: dict[str, Any],
                built: dict[str, Any], cwe_names: dict[str, str]) -> list[dict[str, Any]]:
    record, labels = built["record"], built["labels"]
    vulnerable_run, fixed_run = outcome["vulnerable_run"], outcome["fixed_run"]
    tests = vulnerable_run["analysis"]["failed_tests"] if "analysis" in vulnerable_run else []
    prop = {
        "id": f"{family['family_id']}:property",
        "cwe": candidate["primary_cwe"], "cwe_name": cwe_names.get(candidate["primary_cwe"]),
        "statement": (f"{record['target']['vulnerable_unit']['name']} in {record['target']['file']}, together with the "
                      f"code it calls inside the analysis scope, must not exhibit "
                      f"{cwe_names.get(candidate['primary_cwe'], candidate['primary_cwe'])} for the inputs exercised by "
                      f"the PatchEval-Verified PoC of this family."),
        "operationalization": {"poc_tests": tests[:20], "image": candidate["image"],
                               "vulnerable_exit_code": vulnerable_run["exit_code"],
                               "corrected_exit_code": fixed_run["exit_code"]},
        "scope": "the function under analysis and the supplied context; other weaknesses are out of scope",
    }
    rows = []
    for variant in record["variants"]:
        facts = built["facts"][variant]
        def pick(kind: str, basis: str | None = None) -> list[dict[str, Any]]:
            return [{"claim": f["claim"], "basis": f["basis"], "evidence": f["evidence"], "fact_id": f["id"]}
                    for f in facts if f["kind"] == kind and (basis is None or f["basis"] == basis)][:12]
        label = labels[variant]
        conclusions = []
        if variant == "vulnerable":
            conclusions.append({"claim": "the family's PoC fails on the vulnerable tree", "basis": "verified_execution",
                                "evidence": {"run": "vul-run.sh", "exit_code": vulnerable_run["exit_code"],
                                             "failed_tests": tests[:20]}})
            other_sanitizers = {f["callee"] for f in built["facts"]["corrected"] if f["kind"] == "sanitizer"}
            own_sanitizers = {f["callee"] for f in facts if f["kind"] == "sanitizer"}
            missing = sorted(other_sanitizers - own_sanitizers)
        elif variant == "corrected":
            conclusions.append({"claim": "the same PoC passes after the original fix", "basis": "verified_execution",
                                "evidence": {"run": "fix-run.sh", "exit_code": fixed_run["exit_code"]}})
            missing = []
        else:
            conclusions.append({"claim": f"the supplied input is identical in the vulnerable and corrected trees, and "
                                         f"the decisive definition of {label['withheld_callee']} is not supplied",
                                "basis": "verified_identity_and_execution",
                                "evidence": {"withheld_callee": label["withheld_callee"]}})
            missing = []
        rows.append({
            "item_id": item_id(family["family_id"], variant), "family_id": family["family_id"], "variant": variant,
            "decision": label["decision"], "security_property": prop,
            "cwe": candidate["primary_cwe"] if variant == "vulnerable" else None,
            "locations": label.get("localization", []),
            "input_and_trust_boundary": pick("parameters") + pick("input_source"),
            "control_flow": pick("guard") + pick("early_exit"),
            "data_flow": pick("def_use"),
            "security_conditions": [f for f in pick("guard") if re.search(r"(?i)auth|perm|valid|safe|allow|check|admin|role",
                                                                          f["claim"])],
            "safeguards_observed": pick("sanitizer"),
            "safeguards_missing": [{"claim": f"{name} is called in the corrected function but not here",
                                    "basis": "verified_corrected_tree", "evidence": {"variant": "corrected", "callee": name}}
                                   for name in missing],
            "unresolved": pick("call", "unresolved"),
            "conclusions": conclusions,
            "uncertainty": sorted({"catalog_matches_are_heuristic", "aliasing_and_sanitization_not_modeled",
                                   "single_execution_per_state", "property_limited_to_poc_inputs",
                                   *(["callers_by_name_match"] if record["context"][variant]["caller_basis"] == "name_match" else []),
                                   *(["context_truncated"] if record["context"][variant]["notes"] else [])}),
        })
    return rows
