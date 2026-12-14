"""Family-resampled contrasts from a completed probe. No model inference."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def contrasts(rows):
    by_family = defaultdict(list)
    for i, r in enumerate(rows):
        by_family[r["family"]].append(i)
    rng = np.random.default_rng(17)
    resample = rng.integers(len(by_family), size=(3000, len(by_family)))

    def estimate(numerator, denominator):
        totals = np.stack((numerator, denominator), 1)
        blocks = np.array([totals[ids].sum(0) for ids in by_family.values()])
        sim = blocks[resample].sum(1)
        point = numerator.sum() / denominator.sum()
        return [float(point), *np.quantile(sim[:, 0] / sim[:, 1], [0.025, 0.975]).tolist()]

    pairs = np.array([r["pairs"] for r in rows])
    result = {"first_masked_pair_fraction": 2 * int(pairs.sum()) / sum(r["valid"] for r in rows)}
    for mode in ("base", "marginal"):
        nll = np.array([r["nll"]["joint"] - r["nll"][mode] for r in rows])
        result["joint_minus_" + mode + "_nll"] = estimate(nll, pairs)
    base = np.array([r["base"]["decode_ms"] for r in rows])
    joint = np.array([r["joint"]["decode_ms"] for r in rows])
    result["joint_over_base_time"] = estimate(joint, base)
    result["per_case_median_time_ratio"] = float(np.median(joint / base))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    report = {"all": contrasts(cases)}
    for split in sorted({r["subset"] for r in cases}):
        report[split] = contrasts([r for r in cases if r["subset"] == split])
    print(json.dumps(report, indent=2))
