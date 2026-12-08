"""ESS-0 pilot: frozen candidate plan, incremental verification and deterministic acceptance.

The plan (eligibility, tiers, order, quotas, caps) is frozen before any case executes. Cases are
then verified in plan order under an explicit image-storage budget; acceptance is recomputed from
the plan and the recorded outcomes only, so concurrency or resumption cannot change the selection.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import io
import tarfile
import json
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sentinel.ess import overlap, patcheval, verify
from sentinel.eval.io import PROJECT_ROOT

VERSION = "ess-pilot-v1"
SEED = 20261208
QUOTAS = {"go": 14, "javascript": 13, "python": 13}
TARGET = sum(QUOTAS.values())
CWE_CAP = 5
DATA = PROJECT_ROOT / "data" / "ess" / "pilot_v1"
RUNS = PROJECT_ROOT / "runs" / "ess"
RULES = {
    "unit": "one family = one PatchEval-Verified CVE case (its vulnerable, corrected and context variants)",
    "exclusion": "CVE/advisory, fix or excerpt commit, or snippet hash in any Garden dataset record, or a "
                 "same-named repository under another owner (sentinel.ess.overlap)",
    "order": f"tier ascending (1: repository never in Garden records, 2: only in untrained records, 3: in approved "
             f"training data), then sha256('{VERSION}:{SEED}:<CVE>') ascending",
    "quotas": QUOTAS,
    "redistribution": "if a language runs out of eligible cases, its open slots go to the other languages in "
                      "alphabetical order, one at a time",
    "one_per_repository": "at most one accepted family per repository",
    "cwe_cap": f"at most {CWE_CAP} accepted families per primary CWE",
    "acceptance": "status verified_property_difference and a matching line map; computed in plan order from "
                  "recorded outcomes only",
    "not_used": "no model outputs, scores, context lengths or prior errors enter selection",
}


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_plan() -> dict[str, Any]:
    from sentinel.garden import code

    rows = patcheval.load()
    index = overlap.garden_index()
    candidates = []
    for row in rows:
        case = patcheval.normalize(row)
        normalized = []
        for kind in ("vul_func", "fix_func"):
            for item in row[kind]:
                language = patcheval.EXTENSIONS.get("." + item["file_path"].rsplit(".", 1)[-1])
                if language:
                    try:
                        normalized.append(code.normalized_sha256(language, item["snippet"]))
                    except Exception:  # noqa: BLE001 - an unparsable snippet just has no normalized hash
                        pass
        screen = overlap.screen(case, index, normalized)
        eligible = not screen["excluded"] and case["all_targets_are_source"] and case["language"] in QUOTAS
        candidates.append({
            "cve": case["cve"], "family_id": case["family_id"], "language": case["language"],
            "repository_key": case["repository_key"], "primary_cwe": case["cwes"][0] if case["cwes"] else None,
            "cwes": case["cwes"], "image": patcheval.image_ref(case["cve"]), "screen": screen,
            "eligible": eligible, "order_key": patcheval.order_key(case["cve"], SEED),
            "targets": case["targets"], "fix_commits": case["fix_commits"],
        })
    eligible = sorted((c for c in candidates if c["eligible"]), key=lambda c: (c["screen"]["tier"], c["order_key"]))
    for rank, c in enumerate(eligible):
        c["rank"] = rank
    plan = {
        "version": VERSION, "seed": SEED, "rules": RULES, "quotas": QUOTAS, "target_families": TARGET,
        "source": {"hf_dataset": patcheval.HF_DATASET, "hf_revision": patcheval.HF_REVISION,
                   "dataset_sha256": patcheval.HF_FILES["patcheval_verified.json"],
                   "images_sha256": patcheval.sha256_file(patcheval.IMAGES_PATH)},
        "garden_screen": overlap.summary(index),
        "counts": {"cases": len(candidates), "excluded": sum(c["screen"]["excluded"] for c in candidates),
                   "eligible": len(eligible),
                   "eligible_by_language_and_tier": dict(sorted(Counter(f"{c['language']}/tier{c['screen']['tier']}"
                                                                         for c in eligible).items()))},
        "order": [c["cve"] for c in eligible],
        "candidates": sorted(candidates, key=lambda c: c["cve"]),
    }
    plan["plan_sha256"] = hashlib.sha256(json.dumps({k: v for k, v in plan.items() if k != "plan_sha256"},
                                                    sort_keys=True).encode()).hexdigest()
    return plan


def load_plan() -> dict[str, Any]:
    plan = json.loads((DATA / "plan.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != plan["plan_sha256"]:
        raise ValueError("plan.json does not match its frozen digest")
    return plan


# ---------------------------------------------------------------------------------------------
# Acceptance (pure function of the frozen plan and recorded outcomes)
# ---------------------------------------------------------------------------------------------
def _greedy(plan: dict[str, Any], outcomes: dict[str, dict[str, Any]], quotas: dict[str, int]):
    by_cve = {c["cve"]: c for c in plan["candidates"]}
    chosen, repos, cwes, decisions, count = [], set(), Counter(), {}, Counter()
    for cve in plan["order"]:
        c = by_cve[cve]
        if cve not in outcomes:
            decisions[cve] = "not_processed"
        elif not is_accepted_outcome(outcomes[cve]):
            v = outcomes[cve].get("verification", {})
            lm = (outcomes[cve].get("line_map") or {}).get("status")
            build = outcomes[cve].get("build") or {}
            decisions[cve] = ("rejected:" + v.get("status", "error") if v.get("status") != "verified_property_difference"
                              else f"rejected:line_map_{lm}" if lm not in ("exact", "relocated")
                              else f"rejected:build_{build.get('reason') or build.get('status')}")
        elif c["repository_key"] in repos:
            decisions[cve] = "verified_not_selected:repository_already_selected"
        elif cwes[c["primary_cwe"]] >= CWE_CAP:
            decisions[cve] = "verified_not_selected:cwe_cap"
        elif count[c["language"]] >= quotas[c["language"]]:
            decisions[cve] = "verified_not_selected:language_quota_full"
        else:
            chosen.append(cve)
            repos.add(c["repository_key"])
            cwes[c["primary_cwe"]] += 1
            count[c["language"]] += 1
            decisions[cve] = "selected"
    return chosen, decisions, count


def accepted(plan: dict[str, Any], outcomes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Greedy acceptance in plan order; open slots of exhausted languages move one at a time."""
    by_cve = {c["cve"]: c for c in plan["candidates"]}
    quotas = dict(plan["quotas"])
    languages = sorted(quotas)
    moves, turn, received = [], 0, set()
    for _ in range(plan["target_families"]):
        chosen, decisions, count = _greedy(plan, outcomes, quotas)
        exhausted = {lang for lang in languages
                     if all(cve in outcomes for cve in plan["order"] if by_cve[cve]["language"] == lang)}
        donors = [lang for lang in languages if lang in exhausted and count[lang] < quotas[lang] and lang not in received]
        surplus = {by_cve[c]["language"] for c, d in decisions.items() if d == "verified_not_selected:language_quota_full"}
        receivers = [lang for lang in languages if lang not in donors and (lang not in exhausted or lang in surplus)]
        if not donors or not receivers:
            break
        donor = donors[0]
        receiver = receivers[turn % len(receivers)]
        turn += 1
        quotas[donor] -= 1
        quotas[receiver] += 1
        received.add(receiver)
        moves.append([donor, receiver])
    chosen, decisions, count = _greedy(plan, outcomes, quotas)
    return {"selected": chosen, "decisions": decisions, "quotas": quotas, "slot_moves": moves,
            "by_language": dict(sorted(count.items())),
            "open_slots": {lang: quotas[lang] - count[lang] for lang in languages if quotas[lang] > count[lang]}}


def is_accepted_outcome(outcome: dict[str, Any]) -> bool:
    return (outcome.get("verification", {}).get("status") == "verified_property_difference"
            and outcome.get("line_map", {}).get("status") in ("exact", "relocated")
            and outcome.get("build", {}).get("status") == "built")


def tokenizer_path() -> Path:
    import os
    value = os.environ.get("ESS_TOKENIZER_JSON")
    if not value:
        raise SystemExit("set ESS_TOKENIZER_JSON to the pinned foundation tokenizer.json (Qwen3.5-9B or Ornith)")
    return Path(value)


def build_status(candidate: dict[str, Any], outcome: dict[str, Any], budget: Any) -> dict[str, Any]:
    """Deterministic buildability (no model involved): target found, within budget, variants available."""
    from sentinel.ess import corpus
    if outcome.get("verification", {}).get("status") != "verified_property_difference":
        return {"status": "not_attempted"}
    try:
        built = corpus.build_family(candidate, outcome, RUNS / "cases" / candidate["cve"], budget)
    except Exception as exc:  # noqa: BLE001 - recorded, never promoted
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:200]}
    record = built["record"]
    return {"status": record["status"], "reason": record.get("reason"), "variants": record.get("variants", []),
            "issues": record.get("issues", [])}


def needs_more(plan: dict[str, Any], outcomes: dict[str, dict[str, Any]]) -> bool:
    state = accepted(plan, outcomes)
    if len(state["selected"]) >= plan["target_families"]:
        return False
    return any(cve not in outcomes for cve in plan["order"])


# ---------------------------------------------------------------------------------------------
# Line maps
# ---------------------------------------------------------------------------------------------
def _norm(lines: list[str]) -> list[str]:
    return [" ".join(line.split()) for line in lines if line.strip()]


_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


def _unescape(snippet: str) -> str:
    """Some dataset snippets store non-ASCII characters as literal \\uXXXX escapes."""
    return _UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), snippet)


def line_map(targets: list[dict[str, Any]], snippets: dict[str, str], trees: dict[str, Path]) -> dict[str, Any]:
    entries, statuses = [], []
    for t in targets:
        path = trees[t["side"]] / t["file_path"]
        snippet = snippets[t["id"]]
        entry = {"id": t["id"], "side": t["side"], "file_path": t["file_path"],
                 "dataset_lines": [t["start_line"], t["end_line"]]}
        if not path.is_file():
            entry["status"] = "file_missing"
        else:
            lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
            want = snippet.split("\n")
            got = lines[t["start_line"] - 1: t["end_line"]]
            if got != want and _norm(got) != _norm(want) and _UNICODE_ESCAPE.search(snippet):
                want = _unescape(snippet).split("\n")
                entry["unicode_escapes_decoded"] = True
            if got == want:
                entry.update(status="exact", lines=[t["start_line"], t["end_line"]])
            elif _norm(got) == _norm(want):
                entry.update(status="exact", lines=[t["start_line"], t["end_line"]], whitespace_only=True)
            else:
                found = None
                for start in range(len(lines) - len(want) + 1):
                    if lines[start] == want[0] and lines[start: start + len(want)] == want:
                        found = start + 1
                        break
                entry.update(status="relocated", lines=[found, found + len(want) - 1]) if found else entry.update(
                    status="mismatch")
            if entry.get("lines"):
                a, b = entry["lines"]
                entry["region_sha256"] = hashlib.sha256("\n".join(lines[a - 1: b]).encode()).hexdigest()
            entry["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(entry)
        statuses.append(entry["status"])
    # The vulnerable regions define the case. The image's fix may differ from the dataset's reference
    # snippets (PatchEval-Verified strengthened some fixes), so fixed-side mismatches are recorded only.
    vulnerable = [e["status"] for e in entries if e["side"] == "vulnerable"]
    fixed = [e["status"] for e in entries if e["side"] == "fixed"]
    status = ("exact" if vulnerable and all(s == "exact" for s in vulnerable) else "relocated"
              if vulnerable and all(s in ("exact", "relocated") for s in vulnerable) else "mismatch")
    fixed_status = ("exact" if all(s == "exact" for s in fixed) else "relocated"
                    if all(s in ("exact", "relocated") for s in fixed) else "differs_from_dataset")
    return {"status": status, "fixed_status": fixed_status, "targets": entries}


# ---------------------------------------------------------------------------------------------
# One case: pull, extract (no execution), probe, run both states, extract fixed files, clean up
# ---------------------------------------------------------------------------------------------
def process_case(candidate: dict[str, Any], row: dict[str, Any], runner: verify.Runner, root: Path = RUNS) -> dict[str, Any]:
    cve, image = candidate["cve"], candidate["image"]
    case_root = root / "cases" / cve
    vulnerable_tree, fixed_tree, private = case_root / "vulnerable", case_root / "fixed", root / "private" / cve
    for path in (vulnerable_tree, fixed_tree, private):
        shutil.rmtree(path, ignore_errors=True)
    outcome: dict[str, Any] = {"cve": cve, "image": image, "policy": verify.POLICY["version"],
                               "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pull = runner.pull(image)
    outcome["pull"] = pull
    if not pull["ok"]:
        outcome["verification"] = {"status": "incomplete", "reason": "image_unavailable"}
        return outcome
    try:
        created = runner.cli("create", "--network", "none", "--entrypoint", "", image, "true")
        if created.returncode != 0:
            raise RuntimeError(created.stderr.decode(errors="replace")[-300:])
        container = created.stdout.decode().strip()
        try:
            # one export pass keeps every top-level workspace directory; the run script names the repository
            export = subprocess.Popen([verify.RUNTIME, "export", container], stdout=subprocess.PIPE)
            staged = case_root / "_staged"
            extracted = verify.extract_tree(export.stdout, None, staged, private)
            if export.wait(timeout=1800) != 0:
                raise RuntimeError("docker export failed")
            repo = verify.repository_directory((private / "vul-run.sh").read_text(errors="replace"))
            outcome["repository_directory"] = repo
            if not (staged / repo).is_dir():
                raise RuntimeError("repository directory missing from the export")
            (staged / repo).rename(vulnerable_tree)
            shutil.rmtree(staged)
            outcome["vulnerable_tree"] = verify.tree_manifest(vulnerable_tree) | {"skipped": extracted["skipped"]}
        finally:
            runner.remove_container(container)
        outcome["script_review"] = verify.review_scripts(private)
        outcome["vulnerable_run"] = runner.execute(image, "vul-run.sh")
        keep = f"ess-fix-{cve.lower()}-{int(time.time())}"
        try:
            outcome["fixed_run"] = runner.execute(image, "fix-run.sh", keep=keep)
            patch = (private / "fix.patch").read_text(errors="replace")
            touched = verify.patch_paths(patch)
            shutil.copytree(vulnerable_tree, fixed_tree)
            copied = {}
            for rel in touched:
                done = runner.cli("cp", f"{keep}:/workspace/{repo}/{rel}", "-", timeout=300)
                target = fixed_tree / rel
                if done.returncode != 0:
                    if target.exists():
                        target.unlink()
                    copied[rel] = None
                    continue
                with tarfile.open(fileobj=io.BytesIO(done.stdout), mode="r") as archive:
                    member = next((m for m in archive if m.isreg()), None)
                    raw = archive.extractfile(member).read() if member else b""
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
                copied[rel] = hashlib.sha256(raw).hexdigest()
            outcome["fixed_files"] = copied
            outcome["patch"] = {"sha256": hashlib.sha256(patch.encode()).hexdigest(), "paths": touched}
        finally:
            runner.remove_container(keep)
        outcome["verification"] = verify.classify(outcome["vulnerable_run"], outcome["fixed_run"], _poc_kind(private))
        snippets = {item["id"]: item["snippet"] for kind in ("vul_func", "fix_func") for item in row[kind]}
        outcome["line_map"] = line_map(candidate["targets"], snippets,
                                       {"vulnerable": vulnerable_tree, "fixed": fixed_tree})
    except verify.IsolationUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - recorded as incomplete, never promoted
        outcome["verification"] = {"status": "incomplete", "reason": f"processing_error:{type(exc).__name__}:{exc}"[:300]}
    finally:
        runner.remove_image(image)
    outcome["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return outcome


def _poc_kind(private: Path) -> str:
    spec = private / "poc" / "poc_spec.json"
    try:
        return verify.poc_kind(json.loads(spec.read_text()).get("run_command"))
    except (OSError, ValueError):
        return "unknown"


def public_outcome(outcome: dict[str, Any]) -> dict[str, Any]:
    """Structured result without program output, code or patch text."""
    def run(r: dict[str, Any] | None) -> dict[str, Any] | None:
        if not r:
            return None
        return {k: r[k] for k in ("script", "exit_code", "timed_out", "seconds", "output_bytes", "output_sha256")} | {
            "environment_markers": r["analysis"]["environment_markers"],
            "failed_test_count": len(r["analysis"]["failed_tests"]),
            "failed_tests_sha256": hashlib.sha256(json.dumps(r["analysis"]["failed_tests"]).encode()).hexdigest(),
            "test_summary_found": bool(r["analysis"]["summaries"])}
    keep = {k: outcome.get(k) for k in ("cve", "image", "policy", "started_at", "finished_at", "pull",
                                         "repository_directory", "script_review", "verification", "patch",
                                         "line_map", "build")}
    keep["vulnerable_run"] = run(outcome.get("vulnerable_run"))
    keep["fixed_run"] = run(outcome.get("fixed_run"))
    for tree in ("vulnerable_tree",):
        if outcome.get(tree):
            keep[tree] = {k: outcome[tree].get(k) for k in ("files", "bytes", "skipped", "tree_sha256")}
    if outcome.get("fixed_files") is not None:
        keep["fixed_files"] = outcome["fixed_files"]
    return keep


def reclassify(log=print) -> int:
    """Recompute analysis, status and line maps from recorded outputs (no re-execution)."""
    from sentinel.ess import corpus
    plan = load_plan()
    rows = {r["cve_id"]: r for r in patcheval.load()}
    by_cve = {c["cve"]: c for c in plan["candidates"]}
    budget = corpus.Budget(tokenizer_path())
    changed = 0
    for path in sorted((RUNS / "private").glob("CVE-*/outcome.json")):
        outcome = json.loads(path.read_text())
        cve = outcome["cve"]
        if "vulnerable_run" not in outcome or "fixed_run" not in outcome:
            continue
        for key in ("vulnerable_run", "fixed_run"):
            outcome[key]["analysis"] = verify.analyze_output(outcome[key]["output_tail"])
        before = outcome.get("verification")
        outcome["verification"] = verify.classify(outcome["vulnerable_run"], outcome["fixed_run"],
                                                  _poc_kind(RUNS / "private" / cve))
        row = rows[cve]
        snippets = {item["id"]: item["snippet"] for kind in ("vul_func", "fix_func") for item in row[kind]}
        case_root = RUNS / "cases" / cve
        outcome["line_map"] = line_map(by_cve[cve]["targets"], snippets,
                                       {"vulnerable": case_root / "vulnerable", "fixed": case_root / "fixed"})
        outcome["build"] = build_status(by_cve[cve], outcome, budget)
        changed += before != outcome["verification"]
        _write(path, outcome)
        _write(RUNS / "verify" / f"{cve}.json", public_outcome(outcome))
    log(f"[ess] reclassified; {changed} status changes")
    return changed


def verify_all(*, workers: int = 2, budget_gb: float = 30.0, limit: int | None = None, log=print) -> dict[str, Any]:
    plan = load_plan()
    rows = {r["cve_id"]: r for r in patcheval.load()}
    by_cve = {c["cve"]: c for c in plan["candidates"]}
    out_dir = RUNS / "verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    outcomes = {p.stem: json.loads(p.read_text()) for p in out_dir.glob("CVE-*.json")}
    from sentinel.ess import corpus
    budget = corpus.Budget(tokenizer_path())
    runner = verify.Runner(log=log)
    lock = threading.Lock()
    image_bytes = {c["cve"]: patcheval.images()[c["cve"]]["compressed_bytes"] * 4 for c in plan["candidates"]}
    in_flight: dict[str, int] = {}
    processed = 0

    def next_case() -> str | None:
        nonlocal processed
        with lock:
            if limit is not None and processed >= limit:
                return None
            if not needs_more(plan, outcomes):
                return None
            state = accepted(plan, outcomes)
            pending = Counter(by_cve[c]["language"] for c in in_flight)
            for cve in plan["order"]:
                lang = by_cve[cve]["language"]
                if cve in outcomes or cve in in_flight:
                    continue
                if state["by_language"].get(lang, 0) + pending[lang] >= state["quotas"][lang]:
                    continue  # this language is full for now; redistribution can reopen it later
                if in_flight and sum(in_flight.values()) + image_bytes[cve] > budget_gb * 1e9:
                    return None
                in_flight[cve] = image_bytes[cve]
                processed += 1
                return cve
        return None

    def work() -> None:
        while True:
            cve = next_case()
            if cve is None:
                return
            log(f"[ess] {cve} start ({by_cve[cve]['language']}, tier {by_cve[cve]['screen']['tier']})")
            outcome = process_case(by_cve[cve], rows[cve], runner)
            outcome["build"] = build_status(by_cve[cve], outcome, budget)
            (RUNS / "private" / cve).mkdir(parents=True, exist_ok=True)
            _write(RUNS / "private" / cve / "outcome.json", outcome)
            public = public_outcome(outcome)
            _write(out_dir / f"{cve}.json", public)
            with lock:
                outcomes[cve] = public
                in_flight.pop(cve, None)
                state = accepted(plan, outcomes)
            log(f"[ess] {cve} {public['verification']['status']} ({public['verification']['reason']}) "
                f"build={public.get('build', {}).get('status')}; "
                f"selected {len(state['selected'])}/{plan['target_families']} {state['by_language']}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(work) for _ in range(workers)]:
            future.result()
    return accepted(plan, outcomes)




# ---------------------------------------------------------------------------------------------
# Rights: repository license files at the verified revision (read from the image, never executed)
# ---------------------------------------------------------------------------------------------
def license_files(cve: str) -> dict[str, str]:
    root = RUNS / "cases" / cve / "vulnerable"
    return {p.name: p.read_text(errors="replace") for p in sorted(root.iterdir())
            if p.is_file() and verify.is_license_file(p.name)} if root.is_dir() else {}


def fetch_licenses(log=print, workers: int = 3) -> int:
    """Extract only root license files for processed cases whose tree lacks them (older extractions)."""
    plan = load_plan()
    by_cve = {c["cve"]: c for c in plan["candidates"]}
    runner = verify.Runner(log=log)
    outcomes = {p.stem: json.loads(p.read_text()) for p in (RUNS / "verify").glob("CVE-*.json")}
    selected = set(accepted(plan, outcomes)["selected"])  # rights are recorded for corpus families
    todo = []
    for cve, outcome in sorted(outcomes.items()):
        if (cve in selected and (RUNS / "cases" / cve / "vulnerable").is_dir() and not license_files(cve)
                and not (RUNS / "private" / cve / "license.checked").exists() and outcome.get("repository_directory")):
            todo.append((cve, outcome["repository_directory"]))

    def one(job: tuple[str, str]) -> None:
        cve, repo = job
        image = by_cve[cve]["image"]
        target = RUNS / "cases" / cve / "vulnerable"
        if not runner.pull(image)["ok"]:
            return
        try:
            created = runner.cli("create", "--network", "none", "--entrypoint", "", image, "true")
            container = created.stdout.decode().strip()
            export = subprocess.Popen([verify.RUNTIME, "export", container], stdout=subprocess.PIPE)
            with tarfile.open(fileobj=export.stdout, mode="r|") as archive:
                for member in archive:
                    parts = member.name.lstrip("./").split("/")
                    if (member.isreg() and len(parts) == 3 and parts[:2] == ["workspace", repo]
                            and verify.is_license_file(parts[2]) and member.size < 1_000_000):
                        (target / parts[2]).write_bytes(archive.extractfile(member).read())
            export.wait(timeout=1800)
            runner.remove_container(container)
            (RUNS / "private" / cve / "license.checked").write_text("")
            log(f"[ess] license files for {cve}: {sorted(license_files(cve))}")
        finally:
            runner.remove_image(image)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return len(todo)


def rights(cve: str, candidate: dict[str, Any]) -> dict[str, Any]:
    from sentinel.garden import licenses
    files = license_files(cve)
    detected = licenses.detect(files)
    return {"repository": candidate["repository_key"], "license": detected.spdx, "category": detected.category,
            "files": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()},
            "basis": "root license files of the repository tree inside the digest-pinned PatchEval image",
            "use": "internal diagnostic evaluation; code is rebuilt locally and never committed or redistributed",
            "review": "automated detection only; not a legal review"}


# ---------------------------------------------------------------------------------------------
# Build: committed corpus metadata + local model-visible inputs
# ---------------------------------------------------------------------------------------------
def _canonical_input(item: dict[str, Any]) -> str:
    keys = ("item_id", "condition", "language", "file", "context", "code")
    return json.dumps({k: item[k] for k in keys}, sort_keys=True, ensure_ascii=False)


def fixed_tree_reproducible(cve: str, outcome: dict[str, Any]) -> bool:
    import tempfile
    from sentinel.ess import diffapply
    patch = (RUNS / "private" / cve / "fix.patch").read_text(errors="surrogateescape")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "tree"
        shutil.copytree(RUNS / "cases" / cve / "vulnerable", root)
        try:
            diffapply.apply(patch, root, include=verify.extractable)
        except diffapply.PatchError:
            return False
        for rel, digest in (outcome.get("fixed_files") or {}).items():
            if not verify.extractable(rel):
                continue
            path = root / rel
            got = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            if got != digest:
                return False
    return True


FACT_SECTIONS = ("input_and_trust_boundary", "control_flow", "data_flow", "security_conditions", "safeguards_observed",
                 "unresolved")


def public_supervision(row: dict[str, Any]) -> dict[str, Any]:
    """Committed form: fact claims can quote code (conditions, inputs), so only references are kept."""
    out = dict(row)
    for section in FACT_SECTIONS:
        out[section] = [{k: v for k, v in f.items() if k != "claim"} for f in row[section]]
    out["claims_rendered_locally"] = "runs/ess/pilot_v1/supervision_full.jsonl"
    return out


def exclusions(families: list[dict[str, Any]]) -> dict[str, Any]:
    """Identifiers that later ESS training and final evaluation sets must exclude (family-level)."""
    return {"version": VERSION, "reason": "frozen ESS-0 diagnostic pilot; excluded from ESS training and final evaluation",
            "family_ids": sorted(f["family_id"] for f in families), "cves": sorted(f["cve"] for f in families),
            "repositories": sorted({f["repository_key"] for f in families}),
            "fix_commits": sorted({c for f in families for c in f["fix_commits"]}),
            "region_sha256": sorted({t["region_sha256"] for f in families for t in f["line_map"]["targets"]
                                     if t.get("region_sha256")})}


def _rebuild_inputs(budget: Any, log=print) -> dict[str, list[dict[str, Any]]]:
    """Model-visible inputs from the committed families only (another host, after `materialize`)."""
    from sentinel.ess import corpus
    plan = load_plan()
    by_cve = {c["cve"]: c for c in plan["candidates"]}
    inputs = {c: [] for c in corpus.CONDITIONS}
    for line in (DATA / "families.jsonl").read_text().splitlines():
        family = json.loads(line)
        outcome = {"patch": family["patch"], "line_map": family["line_map"]}
        built = corpus.build_family(by_cve[family["cve"]], outcome, RUNS / "cases" / family["cve"], budget)
        if built["record"]["variants"] != family["variants"]:
            raise SystemExit(f"{family['cve']}: rebuilt variants differ from the frozen corpus")
        for condition, items in built["inputs"].items():
            inputs[condition] += [items[v] for v in sorted(items)]
        log(f"[ess] rebuilt {family['cve']}")
    return inputs


def build(*, check: bool = False, log=print) -> dict[str, Any]:
    """Write the frozen pilot corpus (or, with check, verify a rebuild against the committed one)."""
    from sentinel.ess import corpus
    budget = corpus.Budget(tokenizer_path())
    if check:
        inputs = _rebuild_inputs(budget, log)
        families: list[dict[str, Any]] = []
    else:
        plan = load_plan()
        rows = {r["cve_id"]: r for r in patcheval.load()}
        by_cve = {c["cve"]: c for c in plan["candidates"]}
        outcomes = {p.stem: json.loads(p.read_text()) for p in (RUNS / "verify").glob("CVE-*.json")}
        state = accepted(plan, outcomes)
        families, labels, supervision, inputs = [], [], [], {c: [] for c in corpus.CONDITIONS}
        for cve in state["selected"]:
            candidate, public = by_cve[cve], outcomes[cve]
            private = json.loads((RUNS / "private" / cve / "outcome.json").read_text())
            built = corpus.build_family(candidate, private, RUNS / "cases" / cve, budget)
            record = built["record"]
            cwe_names = {k: v.get("name") for k, v in rows[cve]["cwe_info"].items()}
            tree = verify.tree_manifest(RUNS / "cases" / cve / "vulnerable")
            families.append({
                **record, "repository_key": candidate["repository_key"], "tier": candidate["screen"]["tier"],
                "garden_flags": candidate["screen"]["flags"], "primary_cwe": candidate["primary_cwe"],
                "cwes": {k: cwe_names.get(k) for k in candidate["cwes"]}, "image": candidate["image"],
                "fix_commits": candidate["fix_commits"],
                "verification": {**public["verification"],
                                 "vulnerable_run": {k: public["vulnerable_run"][k] for k in
                                                    ("exit_code", "seconds", "failed_test_count", "output_sha256")},
                                 "fixed_run": {k: public["fixed_run"][k] for k in ("exit_code", "seconds", "output_sha256")},
                                 "policy": public["policy"], "script_review": public["script_review"]},
                "line_map": public["line_map"], "patch": public["patch"],
                "vulnerable_tree_sha256": tree["tree_sha256"], "vulnerable_tree_files": tree["files"],
                "fixed_files": public.get("fixed_files"),
                "fixed_tree_reproducible": fixed_tree_reproducible(cve, public),
                "rights": rights(cve, candidate),
            })
            for variant, label in built["labels"].items():
                labels.append({"item_id": corpus.item_id(candidate["family_id"], variant), "family_id": candidate["family_id"],
                               "variant": variant, "language": candidate["language"], **label,
                               "cwe": label.get("cwe"), "alternate_cwes": label.get("alternate_cwes", [])})
            supervision += corpus.supervision({"family_id": candidate["family_id"]}, candidate, private, built, cwe_names)
            for condition, items in built["inputs"].items():
                inputs[condition] += [items[v] for v in sorted(items)]
            log(f"[ess] built {cve}: {record['variants']} {record['issues']}")
    manifest = {"version": corpus.VERSION, "prompt_budget_tokens": corpus.PROMPT_BUDGET_TOKENS,
                "tokenizer_sha256": corpus.TOKENIZER_SHA256,
                "conditions": {c: {i["item_id"]: hashlib.sha256(_canonical_input(i).encode()).hexdigest()
                                   for i in sorted(items, key=lambda x: x["item_id"])}
                               for c, items in inputs.items()}}
    if check:
        frozen = json.loads((DATA / "inputs_manifest.json").read_text())
        if frozen != manifest:
            raise SystemExit("rebuilt inputs differ from the frozen manifest")
    else:
        _write(DATA / "inputs_manifest.json", manifest)
        (DATA / "families.jsonl").write_text("".join(json.dumps(f, sort_keys=True) + "\n" for f in families))
        (DATA / "labels.jsonl").write_text("".join(json.dumps(l, sort_keys=True) + "\n"
                                                   for l in sorted(labels, key=lambda x: x["item_id"])))
        (DATA / "supervision.jsonl").write_text("".join(json.dumps(public_supervision(s), sort_keys=True) + "\n"
                                                        for s in sorted(supervision, key=lambda x: x["item_id"])))
        (DATA / "exclusions.json").write_text(json.dumps(exclusions(families), indent=1, sort_keys=True) + "\n")
        public_rows = [{k: v for k, v in o.items() if k not in ("vulnerable_tree",)} for _, o in sorted(outcomes.items())]
        (DATA / "verification.jsonl").write_text("".join(json.dumps(o, sort_keys=True) + "\n" for o in public_rows))
    if not check:
        full = RUNS / "pilot_v1" / "supervision_full.jsonl"
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("".join(json.dumps(s, sort_keys=True) + "\n" for s in sorted(supervision, key=lambda x: x["item_id"])))
    out = RUNS / "pilot_v1" / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    for condition, items in inputs.items():
        (out / f"{condition}.jsonl").write_text("".join(_canonical_input(i) + "\n"
                                                        for i in sorted(items, key=lambda x: x["item_id"])))
    if not check:
        from sentinel.ess import audit
        audit.write(DATA / "audit.json", budget)
        _write(DATA / "summary.json", summary(plan, outcomes, state, families))
    result = {"families": len(families) if not check else len((DATA / "families.jsonl").read_text().splitlines()),
              "items": {c: len(v) for c, v in inputs.items()}}
    if check:
        result["check"] = "rebuilt inputs match the frozen manifest"
    else:
        result["selection"] = {k: state[k] for k in ("by_language", "open_slots", "quotas", "slot_moves")}
    return result


def summary(plan: dict[str, Any], outcomes: dict[str, Any], state: dict[str, Any], families: list[dict[str, Any]]) -> dict[str, Any]:
    """Exactly how many families were discovered, acquired, verified, rejected and left incomplete."""
    by_cve = {c["cve"]: c for c in plan["candidates"]}
    statuses = Counter(o["verification"]["status"] for o in outcomes.values())
    reasons = Counter(f"{o['verification']['status']}:{o['verification']['reason'].split(':')[0]}" for o in outcomes.values())
    decisions = Counter(d.split(":")[0] for d in state["decisions"].values())
    return {
        "version": VERSION,
        "discovered": {"patcheval_verified_cases": plan["counts"]["cases"],
                       "excluded_by_garden_overlap": plan["counts"]["excluded"],
                       "eligible": plan["counts"]["eligible"],
                       "eligible_by_language_and_tier": plan["counts"]["eligible_by_language_and_tier"]},
        "acquired": {"images_pulled_and_executed": sum(bool(o.get("pull", {}).get("ok")) for o in outcomes.values())},
        "verification": {"processed": len(outcomes), "by_status": dict(sorted(statuses.items())),
                         "by_reason": dict(sorted(reasons.items()))},
        "selection": {"decisions": dict(sorted(decisions.items())), "selected": len(state["selected"]),
                      "by_language": state["by_language"], "open_slots": state["open_slots"],
                      "quotas": state["quotas"], "slot_moves": state["slot_moves"], "target": plan["target_families"]},
        "not_processed_eligible": sum(1 for c in plan["order"] if c not in outcomes),
        "corpus": {"families": len(families),
                   "variants": dict(Counter(v for f in families for v in f["variants"])),
                   "languages": dict(Counter(f["language"] for f in families)),
                   "primary_cwes": dict(Counter(f["primary_cwe"] for f in families)),
                   "tiers": dict(Counter(f["tier"] for f in families)),
                   "licenses": dict(Counter(f["rights"]["license"] for f in families)),
                   "typescript_families": sum(f["language"] == "typescript" for f in families)},
        "typescript": "PatchEval-Verified has no TypeScript cases (one .ts file in one JavaScript case); "
                      "TypeScript is supported by the extractor but not represented in the pilot",
        "human_review": "none: properties, scopes and labels were derived by this pipeline, not independently reviewed",
    }


# ---------------------------------------------------------------------------------------------
# Materialize on another host (AWS): images -> trees, no execution, hash-checked
# ---------------------------------------------------------------------------------------------
def materialize(log=print) -> int:
    from sentinel.ess import diffapply
    families = [json.loads(l) for l in (DATA / "families.jsonl").read_text().splitlines() if l.strip()]
    runner = verify.Runner(log=log)
    for family in families:
        cve = family["cve"]
        case_root = RUNS / "cases" / cve
        if case_root.is_dir() and verify.tree_manifest(case_root / "vulnerable")["tree_sha256"] == family["vulnerable_tree_sha256"]:
            continue
        shutil.rmtree(case_root, ignore_errors=True)
        private = RUNS / "private" / cve
        if not runner.pull(family["image"])["ok"]:
            raise SystemExit(f"cannot pull {family['image']}")
        try:
            created = runner.cli("create", "--network", "none", "--entrypoint", "", family["image"], "true")
            container = created.stdout.decode().strip()
            export = subprocess.Popen([verify.RUNTIME, "export", container], stdout=subprocess.PIPE)
            staged = case_root / "_staged"
            verify.extract_tree(export.stdout, None, staged, private)
            export.wait(timeout=1800)
            runner.remove_container(container)
        finally:
            runner.remove_image(family["image"])
        repo = verify.repository_directory((private / "vul-run.sh").read_text(errors="replace"))
        (staged / repo).rename(case_root / "vulnerable")
        shutil.rmtree(staged)
        if verify.tree_manifest(case_root / "vulnerable")["tree_sha256"] != family["vulnerable_tree_sha256"]:
            raise SystemExit(f"{cve}: the extracted tree differs from the frozen corpus")
        shutil.copytree(case_root / "vulnerable", case_root / "fixed")
        diffapply.apply((private / "fix.patch").read_text(errors="surrogateescape"), case_root / "fixed",
                        include=verify.extractable)
        for rel, digest in (family.get("fixed_files") or {}).items():
            if not verify.extractable(rel):
                continue  # configuration and other non-source files are not part of the tree
            path = case_root / "fixed" / rel
            if (hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None) != digest:
                raise SystemExit(f"{cve}: the corrected file {rel} differs from the verified one")
        log(f"[ess] materialized {cve}")
    return len(families)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.ess.pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    sub.add_parser("plan")
    sub.add_parser("reclassify")
    sub.add_parser("licenses")
    b = sub.add_parser("build")
    b.add_argument("--check", action="store_true", help="verify a rebuild against the committed corpus")
    sub.add_parser("materialize")
    run = sub.add_parser("verify")
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--budget-gb", type=float, default=30.0)
    run.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.command == "download":
        print(json.dumps(patcheval.download(), indent=1))
    elif args.command == "plan":
        path = DATA / "plan.json"
        plan = build_plan()
        if path.exists():
            frozen = load_plan()
            if frozen["plan_sha256"] != plan["plan_sha256"]:
                print("refusing to overwrite the frozen plan with a different one", file=sys.stderr)
                return 2
        _write(path, plan)
        print(json.dumps({"plan_sha256": plan["plan_sha256"], **plan["counts"]}, indent=1))
    elif args.command == "reclassify":
        reclassify()
    elif args.command == "licenses":
        print(fetch_licenses())
    elif args.command == "build":
        print(json.dumps(build(check=args.check), indent=1))
    elif args.command == "materialize":
        print(materialize())
    elif args.command == "verify":
        state = verify_all(workers=args.workers, budget_gb=args.budget_gb, limit=args.limit)
        print(json.dumps({k: state[k] for k in ("selected", "by_language", "open_slots")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
