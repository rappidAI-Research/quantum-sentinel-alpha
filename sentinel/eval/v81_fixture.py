"""Isolated checks for reviewed, self-contained Python regression fixtures.

No application of patches, repository discovery, model calls or host execution.
The caller supplies complete source and two reviewed Python predicates. Each
predicate must define check() returning a bool, with no side effects.
"""
import hashlib

from sentinel.eval.checkpoint import canonical_sha256
from sentinel.eval.sandbox import ContainerExecutor


def _check(executor, source, predicate):
    # A generic failure (including an import error) is not evidence that the
    # tested property is absent. Require a completed complementary assertion.
    for expected in (True, False):
        tests = predicate + f"\nif check() is not {expected}: raise SystemExit(42)\n"
        ok, reason = executor.execute(source, tests)
        if ok and reason is None:
            return "pass" if expected else "fail"
        if reason != "exit_42":
            raise ValueError("inconclusive isolated fixture")
    raise ValueError("fixture did not produce a boolean result")


def assess(sources, functional, security_property, *, approved_digest):
    """Assess controls and applied, syntax-checked variants of one approved fixture."""
    from sentinel.eval.v81_repair import ARMS

    if (set(sources) != {"original", "corrected", *ARMS}
            or any(not isinstance(s, str) or not s.strip() for s in (*sources.values(), functional, security_property))
            or sources["original"] == sources["corrected"] or functional == security_property):
        raise ValueError("invalid fixture or controls")
    suite = {"functional": functional, "property": security_property}
    executor = ContainerExecutor()
    environment = executor.describe()["policy_sha256"]
    binding = canonical_sha256({"sources": sources, "suite": suite, "environment": environment})
    if approved_digest != binding:
        raise ValueError("unapproved fixture binding")
    executor.preflight()
    rows = {}
    for role in ("original", "corrected", *ARMS):
        source = sources[role]
        results = {key: _check(executor, source, predicate) for key, predicate in suite.items()}
        if ((role == "original" and results["property"] != "fail")
                or (role == "corrected" and set(results.values()) != {"pass"})):
            raise ValueError("non-discriminating fixture")
        rows[role] = {"artifact": hashlib.sha256(source.encode()).hexdigest(), **results}
    return {"fixture_sha256": binding, "suite": canonical_sha256(suite), "environment": environment,
            "observations": rows, "scope": "isolated fixture only, no screening decision"}
