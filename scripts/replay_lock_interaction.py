"""Replay the archived 70-family lock interaction. Requires NumPy."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .replay_road_b1_quality import read_csv, replay
else:
    from replay_road_b1_quality import read_csv, replay

MODELS = ("S2", "3+1", "31", "31M5")


def paired_data(folder, families):
    expected = {(i, m, s) for i in families for m in MODELS for s in range(4)}
    locked = Counter()
    top = {}
    for row in read_csv(folder / "trajectory.csv"):
        key = row["id"], row["model"], int(row["sample"])
        if key in expected:
            locked[key] += int(not row["fail"])
            if row["j"] == row["best"]:
                top[key] = int(not row["fail"])
    if set(top) != expected:
        raise ValueError("Incomplete locked Top-1 archive")
    outcomes = {}
    for row in read_csv(folder / "unlocked_votes.csv"):
        key = row["id"], row["model"], int(row["sample"])
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate unlocked design {key}")
        expected.remove(key)
        passes, best = int(row["passes"]), int(row["top1"])
        if best not in (0, 1) or not best <= passes <= best + 4:
            raise ValueError(f"Inconsistent unlocked votes {key}")
        outcomes[key] = [(top[key], locked[key]), (best, passes)]
    if expected:
        raise ValueError("Incomplete unlocked archive")
    return np.array([[[outcomes[i, m, s] for s in range(4)] for m in MODELS] for i in families])


def contrasts(scores):
    # Family x model x sample x lock status. Pair only at the family level.
    s2, m5, base31, m531 = scores.mean(axis=2).transpose(1, 0, 2) * 100
    a, b = m5 - s2, m531 - base31
    gap = b - a
    return np.column_stack((a, b, gap, gap[:, 0] - gap[:, 1]))


def audit(folder):
    groups = replay(folder, 4, 5)["family_keys"]
    families = sorted(groups["aligned"] + groups["mismatch"])
    if len(families) != 70:
        raise ValueError("Expected all 70 archived families")
    data = paired_data(folder, families)
    metrics = {"top1": data[..., 0], "mean5": data[..., 1] / 5, "majority": data[..., 1] >= 3}
    rng = np.random.default_rng(20261214)
    for group in ("all", "aligned", "mismatch"):
        ids = [j for j, i in enumerate(families) if group == "all" or i in groups[group]]
        draws = rng.integers(0, len(ids), (20000, len(ids)))
        for name, values in metrics.items():
            matrix = contrasts(values[ids])
            for label, col in zip(("v3_locked", "v3_unlocked", "v31_locked", "v31_unlocked",
                                   "gap_locked", "gap_unlocked", "interaction"), matrix.T):
                lo, hi = np.percentile(col[draws].mean(axis=1), (2.5, 97.5))
                yield dict(group=group, n=len(ids), metric=name, contrast=label,
                           pp=float(col.mean()), low=float(lo), high=float(hi))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(audit(args.work / "p0table")), indent=2, allow_nan=False))
