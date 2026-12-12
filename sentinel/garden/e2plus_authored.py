"""Verify the frozen E2+ authored policy examples, never upstream or model output."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

from sentinel.garden.e2plus import AMENDMENT, LANGUAGES, CONTROL_TOKEN, LABEL_HINT
from sentinel.garden.supervision import canonical_sha256
from sentinel.garden.v7_review import publish_private_json
from sentinel.garden.v7_semantics import safe_local_path

DATA = AMENDMENT / "authored-v2"
VERSION = "e2plus-authored-v2"
FROZEN_MANIFEST_SHA = "c87a3cdea355622b26a3b22abc6d01a211e29bbb649a6547b130a53df6718452"
EVAL_ONLY_SHA = "017c5f3b8853680b3d5266e73906f6d9e356d6820e5e8f0dc39b43d63d78c735"
IMAGE = "python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30"
CONTAINER_ISOLATION = "read-only Docker; network none"
ROLES = {"finding": "finding", "corrected": "no_finding", "hard_negative": "no_finding", "abstain": "abstain"}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def load_dataset():
    path = safe_local_path(DATA / "manifest.json")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FROZEN_MANIFEST_SHA:
        raise ValueError("unrecognized authored manifest; only the committed fixture is executable")
    manifest = json.loads(raw)
    if manifest["version"] != VERSION or set(manifest["files"]) != {"records.jsonl", "properties.json"}:
        raise ValueError("invalid authored manifest")
    payloads = {name: safe_local_path(DATA / name).read_bytes() for name in manifest["files"]}
    if any(sha256(data).hexdigest() != manifest["files"][name] for name, data in payloads.items()):
        raise ValueError("authored fixture identity mismatch")
    rows = [json.loads(line) for line in payloads["records.jsonl"].splitlines() if line.strip()]
    suites = json.loads(payloads["properties.json"])
    families = {r["family_id"]: r for r in suites["families"]}
    if (suites["version"] != VERSION or len(families) != len(suites["families"])
            or len(families) != manifest["families"] or len(rows) != manifest["records"]):
        raise ValueError("authored fixture membership differs")
    groups = defaultdict(dict)
    seen_code = set()
    for r in rows:
        k, role = r["family_id"], r["variant"]
        fam, inp, target = families[k], r["input"], r["target"]
        code = inp["code"]
        hid = sha256(code.encode()).hexdigest()
        if (role in groups[k] or hid in seen_code or hid != r["source"]["source_sha256"]
                or r["id"] != f"ep2-{k}-{role}" or r["split"] != fam["split"]
                or r["pair_id"] != (f"ep2-{k}" if role in {"finding", "corrected"} else None)
                or set(inp) != {"file", "language", "context", "code"}
                or inp["language"] not in LANGUAGES or inp["language"] != fam["language"]
                or inp["context"] != fam["property"] or not inp["file"].endswith("." + LANGUAGES[inp["language"]])
                or r["review_status"] != "candidate_unreviewed"
                or target["decision"] != ROLES[role] or LABEL_HINT.search(code) or CONTROL_TOKEN.search(code)):
            raise ValueError("authored case differs from frozen provenance or visible input contract")
        if role == "finding" and (target["cwe"] != fam["cwe"]
                or not 1 <= target["start_line"] <= target["end_line"] <= len(code.splitlines())):
            raise ValueError("authored finding must have a bounded, visible span")
        seen_code.add(hid)
        groups[k][role] = r
    from sentinel.garden import render

    for k, s in families.items():
        members = groups[k]
        if (set(members) != set(ROLES) or len({r["input"]["file"] for r in members.values()}) != 1
                or not NAME.fullmatch(s["entry"]) or (s.get("fact_symbol") and not NAME.fullmatch(s["fact_symbol"]))):
            raise ValueError("authored family is incomplete or crosses the input format")
        v = s["vectors"]
        if (len(v) < 3 or len({canonical_sha256(x["args"]) for x in v}) != len(v)
                or not any(x["protected"] != x["finding"] for x in v)
                or not any(x["protected"] == x["finding"] and bool(x["protected"]) for x in v)
                or s["missing_fact"]["fact_false"] == s["missing_fact"]["fact_true"]
                or not any(x["args"] == s["missing_fact"]["args"] and x["protected"] != x["finding"] for x in v)):
            raise ValueError("authored property is vacuous or lacks a material omitted-fact witness")
        if any(not render.reply_matches_contract(as_render_record(r)) for r in members.values()):
            raise ValueError("authored target does not parse under E2")
    for split, key in (("candidate_train", "train_candidate_families"), ("authored_eval_only", "eval_only_families")):
        if sorted(k for k, s in families.items() if s["split"] == split) != manifest[key]:
            raise ValueError("authored split differs from its frozen family assignment")
    if set(manifest["train_candidate_families"]) & set(manifest["eval_only_families"]):
        raise ValueError("authored family crosses the training/evaluation boundary")
    evaluation_ids = manifest["eval_only_families"]
    if canonical_sha256({"families": {k: families[k] for k in evaluation_ids},
                         "groups": {k: groups[k] for k in evaluation_ids}}) != EVAL_ONLY_SHA:
        raise ValueError("authored evaluation-only records or properties differ from the original split")
    return manifest, families, groups


def as_render_record(row):
    # The source, role, family, verification and expected checks are deliberately
    # not part of the chat input. Render only the existing E2 fields.
    return {"record_id": row["id"], "input": row["input"], "target": row["target"]}


def invocation_suite(families, groups, language):
    for k in sorted(families):
        s = families[k]
        if s["language"] != language:
            continue
        for role, record in sorted(groups[k].items()):
            if role == "abstain":
                fact = s["missing_fact"]
                calls = [(fact["args"], fact["fact_false"], False), (fact["args"], fact["fact_true"], True)]
            else:
                calls = [(v["args"], v["finding" if role == "finding" else "protected"], None) for v in s["vectors"]]
            yield s, record, calls


def _python(cases):
    script = ["import json, sys", "count = 0"]
    for s, record, calls in cases:
        script += ["scope = {}", f"exec({record['input']['code']!r}, scope)"]
        sym = s.get("fact_symbol")
        for i, (args, expected, fact) in enumerate(calls):
            suffix = ""
            if fact is not None:
                if sym:
                    script.append(f"scope[{sym!r}] = lambda *a: {fact!r}")
                else:
                    suffix = f", lambda *a: {fact!r}"
            script += [f"found = scope[{s['entry']!r}](*{args!r}{suffix})", f"wanted = {expected!r}",
                       f"assert type(found) is type(wanted) and found == wanted, {record['id'] + ':' + str(i)!r}",
                       "count += 1"]
    script.append("print(json.dumps({'checks': count, 'runtime': sys.version.split()[0]}))")
    return "probe.py", "\n".join(script)


def _node(cases, language):
    script = ["import {deepStrictEqual} from 'node:assert/strict';", "let count = 0;"]
    for s, record, calls in cases:
        script.append("{")
        if record["variant"] == "abstain" and s.get("fact_symbol"):
            script += ["let externalFact = false;", f"const {s['fact_symbol']} = () => externalFact;"]
        script.append(record["input"]["code"])
        for i, (args, expected, fact) in enumerate(calls):
            suffix = ""
            if fact is not None:
                if s.get("fact_symbol"):
                    script.append(f"externalFact = {json.dumps(fact)};")
                else:
                    suffix = f", () => {json.dumps(fact)}"
            script += [f"deepStrictEqual({s['entry']}(...{json.dumps(args)}{suffix}), "
                       f"{json.dumps(expected)}, {json.dumps(record['id'] + ':' + str(i))});",
                       "count++;"]
        script.append("}")
    script.append("console.log(JSON.stringify({checks: count, runtime: process.version}));")
    return "probe.mts" if language == "typescript" else "probe.mjs", "\n".join(script)


def _go_arg(value, kind):
    if kind == "[]string":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError("unexpected Go authored slice")
        return "[]string{" + ", ".join(json.dumps(v) for v in value) + "}"
    if type(value) != {"int": int, "bool": bool, "string": str}[kind]:
        raise ValueError("unexpected Go authored argument")
    return json.dumps(value)


def _go(cases):
    script = ['package main', 'import ("fmt"; "runtime")']
    calls_script = ["func main() {", "count := 0"]
    for n, (s, record, calls) in enumerate(cases):
        entry = f"entry{n}"
        code = re.sub(rf"\b{re.escape(s['entry'])}\(", entry + "(", record["input"]["code"], count=1)
        sym = s.get("fact_symbol")
        if record["variant"] == "abstain" and sym:
            code = re.sub(rf"\b{re.escape(sym)}\(", f"fact{n}(", code)
            script += [f"var supplied{n} bool", f"func fact{n}() bool {{ return supplied{n} }}"]
        script.append(code)
        for i, (args, expected, fact) in enumerate(calls):
            ordered = [_go_arg(value, kind) for value, kind in zip(args, s["go_signature"], strict=True)]
            if fact is not None:
                if sym:
                    calls_script.append(f"supplied{n} = {json.dumps(fact)}")
                else:
                    ordered.append(f"func() bool {{ return {json.dumps(fact)} }}")
            calls_script += [f"if {entry}({', '.join(ordered)}) != {json.dumps(expected)} "
                             f"{{ panic({json.dumps(record['id'] + ':' + str(i))}) }}", "count++"]
    calls_script += ['fmt.Printf("{\\"checks\\":%d,\\"runtime\\":%q}\\n", count, runtime.Version())', "}"]
    return "probe.go", "\n".join(script + calls_script)


def driver_source(cases, language):
    if language == "python":
        return _python(cases)
    if language == "go":
        return _go(cases)
    return _node(cases, language)


def _command(language, directory, filename, isolation):
    timeout = 120 if language == "go" else 45
    go_env = {"GO111MODULE": "off", "GOTOOLCHAIN": "local", "GOENV": "off", "GOPROXY": "off",
              "GOSUMDB": "off", "CGO_ENABLED": "0", "GOMAXPROCS": "2"}
    def arguments(executable, path):
        if language == "python":
            return [executable, "-I", "-B", path]
        if language == "go":
            return [executable, "run", path]
        opts = ["--permission", f"--allow-fs-read={path}"]
        if language == "typescript":
            opts += ["--experimental-strip-types"]
        return [executable, *opts, path]

    if isolation == "local-trusted":
        executable = {"python": sys.executable, "go": shutil.which("go")}.get(language, shutil.which("node"))
        if not executable:
            raise ValueError(f"{language} runtime not available")
        env = {**go_env, "GOCACHE": str(directory / "gocache"), "TMPDIR": str(directory)}
        return arguments(executable, str(directory / filename)), env, timeout, None

    docker = shutil.which("docker")
    if docker is None:
        raise ValueError("offline container verification requires the existing Docker runtime and image")
    name = "e2plus-authored-" + uuid4().hex[:12]
    cmd = [docker, "run", "--rm", "--pull=never", "--name", name, "--network=none", "--read-only",
           "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=96", "--memory=1g", "--cpus=2",
           "--user=65534:65534", "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=640m,mode=1777",
           "--mount", f"type=bind,src={directory},dst=/cases,readonly", "--workdir=/cases"]
    path = "/cases/" + filename
    executable = "/usr/local/bin/python"
    if language == "go":
        go = shutil.which("go")
        if not go:
            raise ValueError("offline Go verification needs a compatible host toolchain")
        goroot = Path(subprocess.check_output([go, "env", "GOROOT"], text=True, timeout=10).strip()).resolve()
        cmd += ["--mount", f"type=bind,src={goroot},dst=/verify/go,readonly", "-e", "GOROOT=/verify/go"]
        # go run executes its own freshly built probe. Only this UID-owned,
        # transient build location may execute binaries; /tmp stays noexec.
        cmd += ["--tmpfs=/probe-build:rw,exec,nosuid,nodev,size=192m,mode=0700,uid=65534,gid=65534"]
        for k, v in {**go_env, "GOCACHE": "/tmp/e2plus-go-cache", "GOTMPDIR": "/probe-build"}.items():
            cmd += ["-e", f"{k}={v}"]
        executable = "/verify/go/bin/go"
    elif language != "python":
        node = shutil.which("node")
        if not node:
            raise ValueError("offline JS/TS verification needs a compatible host toolchain")
        cmd += ["--mount", f"type=bind,src={Path(node).resolve()},dst=/verify/node,readonly"]
        executable = "/verify/node"
    return [*cmd, IMAGE, *arguments(executable, path)], None, timeout, (docker, name)


def verify(isolation="container"):
    if isolation not in {"container", "local-trusted"}:
        raise ValueError("unrecognized verification mode")
    manifest, families, groups = load_dataset()
    counts = {}
    for language in LANGUAGES:
        cases = list(invocation_suite(families, groups, language))
        fname, source = driver_source(cases, language)
        with tempfile.TemporaryDirectory(prefix="e2plus-authored-") as dirname:
            directory = Path(dirname).resolve()
            directory.chmod(0o755)
            path = directory / fname
            path.write_text(source)
            path.chmod(0o644)
            cmd, env, timeout, cleanup = _command(language, directory, fname, isolation)
            try:
                completed = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout, env=env,
                                           cwd=directory)
            except subprocess.CalledProcessError as exc:
                # The driver is repository-owned (no private artifacts). Use the
                # final assertion/compiler error for actionable CI diagnostics.
                raise ValueError(f"{language} property program failed: {exc.stderr[-1600:].strip()}") from None
            except subprocess.TimeoutExpired as exc:
                if cleanup:
                    subprocess.run([cleanup[0], "kill", cleanup[1]], capture_output=True, timeout=15, check=False)
                raise ValueError(f"{language} property program exceeded its CPU deadline") from exc
        observed = json.loads(completed.stdout)
        if observed["checks"] != sum(len(c) for _, _, c in cases):
            raise ValueError("property program did not finish every scheduled assertion")
        counts[language] = {**observed, "examples": len(cases),
                            "driver_sha256": sha256(source.encode()).hexdigest()}
    return {"version": VERSION, "manifest_sha256": FROZEN_MANIFEST_SHA, "inputs": manifest["files"],
            "verification_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "isolation": CONTAINER_ISOLATION if isolation == "container" else "bounded trusted local processes",
            "image": IMAGE if isolation == "container" else None, "platform": platform.platform(),
            "families": len(families), "examples": len(families) * len(ROLES),
            "checks": sum(x["checks"] for x in counts.values()), "by_language": counts,
            "human_approvals": 0, "eligible_training": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolation", choices=("container", "local-trusted"), default="container")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = verify(args.isolation)
    if args.out:
        path = safe_local_path(args.out)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        publish_private_json(result, path)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
