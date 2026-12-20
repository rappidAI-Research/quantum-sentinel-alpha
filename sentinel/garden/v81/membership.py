"""Reconstruct the frozen Beta-2 training split from committed metadata only."""
import hashlib
import json
from pathlib import Path

BETA2 = "d6ac478a53ad28b5ecda5319f2e60673f09c8b18d33073ac0d49963e6ec03ec0"
# These sidecars are not transitively hashed by the export manifest.
REGISTER = "23b9d108ec48d220bf94e12f928a00f1da7334584c69a6ffb8797f0781ee0d34"
V8_ROWS = "890be91f44e343baf3208dfbd7d2990b5e4f530884fc3d36581ae3b5bb2d09ca"
DISCOVERY = "1522b9da38b9abe0e8569d263deb1b79997d719c5fbe0a9f833919ceac285aba"


def checked(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from its frozen digest")
    return raw


def training_index(root: Path) -> dict[str, str]:
    garden = root / "data/garden"
    beta = garden / "v81"
    wave = beta / "intake/second_wave"
    try:
        manifest = json.loads(checked(beta / "export_manifest.json", BETA2))
        checked(garden / "v8/export_manifest.json", manifest["derived_from"])
        register = json.loads(checked(beta / "families.json", REGISTER))
        train, new, validation = (set(register[k]) for k in ("train", "train_new", "validation"))
        if (len(train), len(new), len(validation)) != (887, 166, 68) or train & validation or not new <= train:
            raise ValueError("invalid family register")
        if {rid.split(":")[0] for rid in manifest["records"]} != train | validation:
            raise ValueError("register differs from exported records")
        base = [json.loads(line) for line in checked(garden / "v8/families.jsonl", V8_ROWS).splitlines()]
        index = {r["family_id"]: r["repository_key"].lower() for r in base if r["split"] == "train"}
        # The v8 inventory also contains families excluded from its final export.
        index = {fid: repo for fid, repo in index.items() if fid in train}
        if set(index) != train - new:
            raise ValueError("incomplete v8 membership")
        discovered = json.loads(checked(wave / "discovered.json", DISCOVERY))["candidates"]
        repos = {c["candidate_id"]: c["repository_key"].lower() for c in discovered}
        verdicts = json.loads(checked(wave / "candidates.json", manifest["intake_candidates_sha256"]))
        if (len(repos) != len(discovered) or len(verdicts) != len(repos)
                or {r["candidate_id"] for r in verdicts} != repos.keys()):
            raise ValueError("ambiguous intake join")
        for row in verdicts:
            if row["status"] != "accepted":
                continue
            fid = row["family_id"]
            repo = repos[row["candidate_id"]]
            if fid in index or fid not in new:
                raise ValueError("unexpected accepted family")
            path = root / "runs/garden_v81/intake/families" / f"{fid}.json"
            if path.exists():
                local = json.loads(path.read_bytes())
                if local["family_id"] != fid or local["repository_key"].lower() != repo:
                    raise ValueError("materialized family conflicts with discovery")
            index[fid] = repo
        if set(index) != train or len(set(index.values())) != 621:
            raise ValueError("incomplete membership")
        return index
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise SystemExit(f"cannot verify Beta-2 membership: {exc}") from exc
