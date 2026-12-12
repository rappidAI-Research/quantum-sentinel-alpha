"""Exploratory analysis of code-free repair outcomes on the 92 historical cases."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

CONTROL = "qwen_v8_control"
Q1 = "qwen_q1_step346"
CANDIDATE = "d4"
ARMS = (CONTROL, Q1, CANDIDATE)
FIELDS = ("applies", "syntax", "functional", "property")
SETS = ("v8_validation", "ess")


def screen(outcomes: dict) -> dict:
    """Only paired, fully observed records can advance. No confirmation inputs."""
    if set(outcomes) != {"cases", "retention"} or set(outcomes["retention"]) != set(SETS):
        raise ValueError("unexpected or incomplete screen")
    cases = outcomes["cases"]
    if len(cases) != 92 or len({c["id"] for c in cases}) != 92:
        raise ValueError("expected 92 unique historical cases")
    totals = {arm: Counter() for arm in ARMS}
    wins = losses = 0
    for case in cases:
        if set(case) != {"id", *ARMS}:
            raise ValueError("unpaired case")
        for arm in ARMS:
            row = case[arm]
            if set(row) != set(FIELDS) or any(type(row[k]) is not bool for k in FIELDS):
                raise ValueError("missing functional or property evidence")
            if (row["syntax"] and not row["applies"]) or ((row["functional"] or row["property"]) and not row["syntax"]):
                raise ValueError("inconsistent repair outcomes")
            row = {**row, "both": row["functional"] and row["property"]}
            totals[arm].update(row)
        before, after = (all(case[a].values()) for a in (CONTROL, CANDIDATE))
        wins += after and not before
        losses += before and not after
    ref, q1, d4 = (totals[a] for a in ARMS)
    if ref["applies"] != 34 or q1["applies"] != 65:
        raise ValueError("historical applicability mismatch")
    discordant = wins + losses
    p_value = sum(math.comb(discordant, i) for i in range(wins, discordant + 1)) / 2**discordant
    gates = {"applicability": d4["applies"] >= 61,
             "combined_repair": wins - losses >= 10 and p_value <= .05 and d4["both"] >= q1["both"] - 4}
    for name in SETS:
        rows = outcomes["retention"][name]
        if set(rows) != set(ARMS):
            raise ValueError("missing comparison")
        for values in rows.values():
            if (set(values) != {"auc", "recall", "fpr", "abstention", "strict_recall"}
                    or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in values.values())):
                raise ValueError("invalid operating point")
        trial = rows[CANDIDATE]
        gates[name] = trial["fpr"] <= .12 and all(
            trial[metric] >= rows[arm][metric] - margin
            for arm in (CONTROL, Q1) for metric, margin in
            (("auc", .03), ("recall", .05), ("strict_recall", .05), ("abstention", .05)))
    return {"gates": gates, "counts": totals, "paired_wins": wins, "paired_losses": losses,
            "one_sided_sign_p": p_value, "decision": "review for confirmation" if all(gates.values()) else "stop",
            "scope": "exploratory only, requires external evidence review, no study authorization"}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcomes", type=Path)
    print(json.dumps(screen(json.loads(parser.parse_args().outcomes.read_bytes())), indent=2))
