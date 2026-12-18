"""Garden v8.1 final-results integration: provenance of the committed Q stage v8 result, the analysis invariants and
the rank correlation against a brute-force reference."""
import hashlib
import json
from itertools import permutations

import pytest

from sentinel.eval import v81_audit, v81_final_analysis as fa
from sentinel.eval.io import PROJECT_ROOT

RESULT = PROJECT_ROOT / "data" / "garden" / "v8" / "results" / "q_v8.json"


def test_the_committed_final_results_are_the_verified_owner_file():
    doc = json.loads(RESULT.read_text())
    canonical = json.dumps(doc["result"], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode()).hexdigest() == doc["result_sha256"]
    assert hashlib.sha256(RESULT.read_bytes()).hexdigest() == "cd1566b7970789414e85c80a436b87ef0c3af58aa9514626c9f1513f754cd453"
    verdict = v81_audit.verify_final_results(RESULT)
    assert verdict["result_sha256_verified"] and verdict["verified"] == verdict["total"] == 14
    assert doc["result"]["stage"] == "v8" and doc["result"]["git"].startswith("4c7bc163")


def test_analysis_invariants():
    out = fa.analyse()
    arms = out["arms"]
    assert {"ornith_e2_step200", "qwen_q1_step346", "qwen_v8_control", "qwen_v8_primary"} <= set(arms)
    assert all(0.5 < a["validation_cross_pair_auc"] < 1.0 for a in arms.values())
    # every recorded contrast interval contains its point estimate
    for c in out["recorded_contrasts"].values():
        for cohort in c.values():
            for v in cohort.values():
                assert v["ci95"][0] <= v["delta"] <= v["ci95"][1]
    assert out["cwe_families"] and all(0 <= r["mean_recall"] <= 1 for r in out["cwe_families"].values())


def _brute_spearman(x, y):
    import math
    n = len(x)
    def ranks(v):
        r = [0.0] * n
        for i in range(n):
            less = sum(1 for j in range(n) if v[j] < v[i])
            equal = sum(1 for j in range(n) if v[j] == v[i])
            r[i] = less + (equal - 1) / 2
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


@pytest.mark.parametrize("x,y", [([1, 2, 3, 4], [4, 3, 2, 1]), ([1, 1, 2, 3], [3, 1, 2, 2]), ([0.1, 0.5, 0.5, 0.9, 0.2], [1, 2, 3, 4, 5])])
def test_spearman_matches_brute_force(x, y):
    assert fa.spearman(x, y) == pytest.approx(_brute_spearman(x, y), abs=1e-4)
