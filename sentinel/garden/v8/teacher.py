"""Optional teacher distillation for Garden v8: prepared locally, provider-independent, never sent from here.

`prepare` writes one request per approved training detection record (system prompt, the same model-visible
input, and an instruction for a concise evidence-grounded analysis) plus a provider-neutral configuration and
a cost estimate. Sending needs GARDEN_V8_TEACHER_APPROVED=1, an approved provider and model, and a data
authorization; only public upstream code from approved repositories is ever included.

`validate` checks a teacher answer independently of any other model: valid JSON in the expected fields, the
decision equal to the verified label, the CWE equal to the advisory's (or an alternate), every cited line
inside the visible code, and every named identifier present in the visible input. Agreement between models
is never used as evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from sentinel.ess import ess1
from sentinel.garden.v8 import assemble, common

APPROVAL = "GARDEN_V8_TEACHER_APPROVED"
OUT = common.RUNS / "teacher"
FIELDS = ("security_property", "relevant_facts", "data_flow", "conditions", "safeguards_observed",
          "safeguards_missing", "decision", "cwe", "locations", "uncertainty")
INSTRUCTION = ("Give a concise security analysis of the code as one JSON object with the fields " + ", ".join(FIELDS)
               + ". Cite only visible line numbers; name only identifiers that occur in the input; say what is "
                 "uncertain instead of guessing. Keep the whole answer under 250 words.")
PROVIDERS = {  # list prices per million tokens at preparation time; the choice needs separate approval
    "anthropic/claude-opus-5-5": {"input": 4.0, "output": 20.0, "batch_discount": 0.5},
    "anthropic/claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "batch_discount": 0.5},
}
ANSWER_TOKENS = 450


def prepare(tokenizer_json: Path | None = None) -> dict[str, Any]:
    export = assemble.EXPORT / "train.jsonl"
    rows = [json.loads(line) for line in export.read_text().splitlines() if line.strip()]
    requests, chars = [], 0
    for r in rows:
        if r["task"] != "detection":
            continue
        system, user = r["messages"][0]["content"], r["messages"][1]["content"]
        requests.append({"custom_id": r["record_id"], "system": system,
                         "messages": [{"role": "user", "content": INSTRUCTION + "\n\n" + user}]})
        chars += len(system) + len(user) + len(INSTRUCTION)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "requests.jsonl").write_text("".join(json.dumps(q, sort_keys=True) + "\n" for q in requests))
    tokens = chars / 3.4  # code-heavy text; re-count with the provider's tokenizer before approval
    if tokenizer_json is not None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_json))
        tokens = sum(len(tok.encode(q["system"] + q["messages"][0]["content"]).ids) for q in requests)
    out_tokens = len(requests) * ANSWER_TOKENS
    estimate = {name: {"standard_usd": round(tokens / 1e6 * p["input"] + out_tokens / 1e6 * p["output"], 2),
                       "batch_usd": round((tokens / 1e6 * p["input"] + out_tokens / 1e6 * p["output"]) * p["batch_discount"], 2)}
                for name, p in PROVIDERS.items()}
    config = {"version": common.VERSION, "approval_variable": APPROVAL, "provider": None, "model": None,
              "candidates": sorted(PROVIDERS), "max_output_tokens": ANSWER_TOKENS, "temperature": "provider default",
              "data": "public upstream code from owner-approved repositories only; no Garden private evaluation data",
              "validation": "sentinel.garden.v8.teacher validate (independent of model agreement)"}
    common.write_json(OUT / "provider_config.json", config)
    return {"requests": len(requests), "prompt_tokens": round(tokens), "answer_tokens": out_tokens,
            "estimate": estimate, "note": "thinking tokens and provider tokenizer differences are extra",
            "sent": False}


def validate(answer: str, record: dict[str, Any]) -> dict[str, Any]:
    """Accept a teacher analysis only if it is consistent with the verified label and the visible input."""
    problems = []
    try:
        body = json.loads(answer)
    except ValueError:
        return {"accepted": False, "problems": ["not_json"]}
    if not isinstance(body, dict) or set(FIELDS) - set(body):
        problems.append("missing_fields")
        body = body if isinstance(body, dict) else {}
    target = json.loads(record["messages"][-1]["content"])
    if body.get("decision") != target["decision"]:
        problems.append("decision_contradicts_verified_label")
    if target["decision"] == "finding" and body.get("cwe") != target.get("cwe"):
        problems.append("cwe_differs_from_advisory")
    def values(x):  # field names are the schema, not claims about the code
        if isinstance(x, dict):
            return " ".join(values(v) for v in x.values())
        if isinstance(x, list):
            return " ".join(values(v) for v in x)
        return x if isinstance(x, str) else ""
    code = record["messages"][1]["content"].split("\nCode:\n", 1)[-1]
    visible_lines = len(code.split("\n"))
    cited = [int(n) for n in re.findall(r"\bline (\d+)", values(body))]
    for loc in body.get("locations") or []:
        if isinstance(loc, (list, tuple)):
            cited += [int(x) for x in loc if isinstance(x, int)]
    if any(n < 1 or n > visible_lines for n in cited):
        problems.append("cites_invisible_lines")
    claims = {k: v for k, v in body.items() if k not in ("decision", "cwe")}  # labels are checked above
    check = ess1.unsupported_claims(values(claims), record["messages"][1]["content"])
    if check["unsupported"]:
        problems.append(f"names_{check['unsupported']}_identifiers_not_in_input")
    return {"accepted": not problems, "problems": problems}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sentinel.garden.v8.teacher")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    send = sub.add_parser("send")
    send.add_argument("--provider", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        tok = os.environ.get("ESS_TOKENIZER_JSON")
        print(json.dumps(prepare(Path(tok) if tok else None), indent=1))
    else:
        if os.environ.get(APPROVAL) != "1":
            raise SystemExit(f"teacher inference needs {APPROVAL}=1 plus an approved provider and data authorization")
        raise SystemExit("sending is intentionally not automated: submit runs/garden_v8/teacher/requests.jsonl with the "
                         "approved provider's batch tool, then validate every answer with `validate`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
