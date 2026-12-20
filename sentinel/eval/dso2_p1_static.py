"""Visible-only proposals in the repository's existing container isolation."""
from __future__ import annotations

import json
import secrets
import subprocess
import tempfile
from pathlib import Path

from sentinel.eval import g1_contract as contract
from sentinel.eval.sandbox import ContainerExecutor, IsolationUnavailable


def proposals(cases):
    executor = ContainerExecutor()
    unavailable = {"ranges": None, "missing": "static_isolation_unavailable", "screen": "abstain", "method": "none"}
    try:
        executor.preflight()
    except IsolationUnavailable:
        return {c["case_id"]: dict(unavailable) for c in cases}, {"available": False, "policy_sha256": executor.policy.sha256()}
    result = {}
    with tempfile.TemporaryDirectory(prefix="qsa-p1-analyzer-") as temporary:
        directory = Path(temporary)
        directory.chmod(0o755)  # Only the public trusted analyzer is mounted.
        script = directory / "analyzer.py"
        script.write_bytes(Path(__file__).with_name("_p1_static_worker.py").read_bytes())
        script.chmod(0o644)
        for case in cases:
            name = "qsa-p1-" + secrets.token_hex(8)
            command = executor.container_args(directory, name) + ["python", "-I", "-B", "/work/analyzer.py"]
            try:
                done = subprocess.run(command, input=json.dumps({"code": case["code"], "language": case["language"]}),
                    capture_output=True, text=True, timeout=executor.policy.timeout_seconds, check=False)
            except subprocess.TimeoutExpired:
                executor._cli("kill", name)
                result[case["case_id"]] = {**unavailable, "missing": "static_timeout"}
                continue
            if done.returncode or len(done.stdout) > 4096:
                raise ValueError("isolated static analyzer failed")
            value = json.loads(done.stdout)
            if set(value) != {"ranges", "missing", "screen", "method"} or value["screen"] not in ("finding", "abstain"):
                raise ValueError("invalid static analyzer output")
            if value["ranges"] is not None:
                value["ranges"] = contract.checked_regions(contract.region_objects(value["ranges"]), len(case["code"].splitlines()))
            if (value["ranges"] is None) != bool(value["missing"]):
                raise ValueError("inconsistent static proposal coverage")
            result[case["case_id"]] = value
    return result, {"available": True, "policy_sha256": executor.policy.sha256()}
