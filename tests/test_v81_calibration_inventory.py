"""Public v1 calibration receipts only. No fetching, role assignment or cohort build."""
import hashlib
import json
from collections import Counter

from sentinel.eval.v81_archive import CALIBRATION
from sentinel.garden.v81 import cohort_build as cb, membership


def test_frozen_calibration_inventory():
    build = json.loads(membership.checked(cb.BUILD, "d13f1d99b9e217a29bb03be58de87d22a18511a821720bb7910f4d56382228c9"))
    cal = build["calibration"]
    manifest = json.loads(membership.checked(cb.CALIBRATION_MANIFEST, CALIBRATION))
    assert cal["manifest_sha256"] == CALIBRATION
    assert manifest["families"] == cal["families"] == 22
    a, b = (manifest["conditions"][k] for k in cb.CONDITIONS)
    assert not a.keys() & b.keys()
    assert {k: len(v) for k, v in manifest["conditions"].items()} == cal["items_by_condition"] == {
        "A_isolated": 35, "B_context": 55}
    assert [cal["items_by_decision"]["B_context:" + d] for d in ("finding", "no_finding", "abstain")] == [22, 22, 11]

    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in cb.APPROVAL_FILES if p.is_file()} == build["approvals_sha256"]
    approved, blocked = cb.approvals()
    verdicts = cal["verdicts"]
    assert len({v["candidate_id"] for v in verdicts}) == len(verdicts) == 301
    accepted = {v["candidate_id"]: v["family_id"] for v in verdicts if v["status"] == "accepted"}
    assert len(accepted) == len(set(accepted.values())) == 22
    pool = json.loads(membership.checked(cb.POOL, build["pool_sha256"]))
    sources = [r for r in pool["candidates"] if r["candidate_id"] in accepted]
    assert Counter(r["candidate_id"] for r in sources) == Counter(accepted.keys())
    assert len({r["advisory"] for r in sources}) == 22

    garden = cb.DATA.parent.parent
    train = membership.training_index(cb.PROJECT_ROOT)
    val = set(json.loads(membership.checked(cb.DATA.parent / "families.json", membership.REGISTER))["validation"])
    assert not set(accepted.values()) & (set(train) | val)
    base = [r for r in map(json.loads, membership.checked(garden / "v8/families.jsonl", membership.V8_ROWS).splitlines())
            if r["family_id"] in train or r["family_id"] in val]
    validation = {r["repository_key"].lower() for r in base if r["family_id"] in val}
    training = set(train.values())
    overlaps = Counter()
    repos = set()
    for row in sources:
        repo = row["repository_key"].lower()
        assert repo in approved and repo not in blocked and approved[repo]["license_file_sha256"]
        assert row["commits"] and all(len(sha) == 40 for sha in row["commits"])
        overlaps[row["cohort"], repo in training, repo in validation] += 1
        repos.add(repo)
    # Historical observations only. An independent calibration set must have no overlap.
    assert len(repos) == 12
    assert overlaps == {("temporal", True, False): 17, ("temporal", False, False): 3,
                        ("repo_disjoint", False, True): 2}

    wave = cb.DATA.parent / "intake/second_wave"
    beta = json.loads(membership.checked(cb.DATA.parent / "export_manifest.json", membership.BETA2))
    decisions = json.loads(membership.checked(wave / "candidates.json", beta["intake_candidates_sha256"]))
    ids = {v["candidate_id"] for v in decisions if v["status"] == "accepted"}
    discovery = json.loads(membership.checked(wave / "discovered.json", membership.DISCOVERY))
    additions = [r for r in discovery["candidates"] if r["candidate_id"] in ids]
    assert (len(base), len(additions)) == (789, 166)
    aliases = {v.upper() for r in base for v in r["advisories"] + r["cves"]}
    aliases.update(v.upper() for r in additions for v in [r["advisory"], *r["aliases"]])
    fixes = {sha for r in base for sha in r["fix_commits"]}
    fixes.update(sha for r in additions for sha in r["commits"])
    for row in sources:
        assert aliases.isdisjoint(v.upper() for v in [row["advisory"], *row["aliases"]])
        assert fixes.isdisjoint(row["commits"])
