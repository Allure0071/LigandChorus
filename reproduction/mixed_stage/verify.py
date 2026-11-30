"""Verify the frozen Plan A mixed-stage protocol, checkpoints, calibration locks, and 140 paired results."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
TWO_STAGE_SPLIT = REPO / "reproduction/two_stage/split"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(weights=None):
    protocol = read(RESULTS / "protocol.json")
    manifest = (TWO_STAGE_SPLIT / "stage1_manifest.jsonl").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == protocol["general_sha256"]
    assert protocol["total_steps"] == 125000
    assert protocol["batch_size"] == 4
    assert protocol["cycle_slots"] == {"general": 16, "enzyme": 4}

    complete = read(RESULTS / "training_complete.json")
    assert complete["global_step"] == 125000
    assert complete["encoder_bitwise_unchanged"] is True
    assert complete["optimizer_steps"] == {"quota": 125000, "legacy": 125000}
    assert complete["cumulative_draws"] == {"general": 400000, "enzyme": 100000}

    curve = read(RESULTS / "validation_curve.json")
    assert [r["step"] for r in curve] == list(range(5000, 125001, 5000))
    selection = read(RESULTS / "selection.json")
    for mode in ("quota", "legacy"):
        peak = max(curve, key=lambda r: r[mode])
        assert selection[mode] == {"step": peak["step"], "score": peak[mode]}

    assets = read(HERE / "assets.json")
    assert len(assets["checkpoints"]) == 14
    locks = read(RESULTS / "temperature_lock.json")["locks"]
    for mode in ("quota", "legacy"):
        for arm in ("calibrated", "fixed"):
            ckpt = locks[mode][arm]["checkpoint"]
            sha = locks[mode][arm]["weight_sha256"]
            assert assets["checkpoints"][ckpt]["sha256"] == sha
            assert complete["weights"][ckpt]["sha256"] == sha

    scores = read(RESULTS / "scores.json")
    paired = read(RESULTS / "paired_comparison.json")
    cases = scores["cases"]
    assert len(cases) == 140
    for group, n in (("enzyme", 80), ("nonenzyme", 60)):
        keys = [k for k, r in cases.items() if r["group"] == group]
        assert len(keys) == n
        for k in keys:
            assert (
                cases[k]["metrics"]["archived_e18_replay"]
                == cases[k]["metrics"]["archived_e18"]
            )
        for arm_a, ref_b in (
            ("quota_calibrated", "two_stage_quota"),
            ("legacy_calibrated", "two_stage_legacy"),
            ("quota_fixed", "two_stage_quota"),
            ("legacy_fixed", "two_stage_legacy"),
        ):
            for metric, record in paired["mixed_vs_two_stage"][group][arm_a].items():
                before = [cases[k]["metrics"][ref_b][metric] for k in keys]
                after = [cases[k]["metrics"][arm_a][metric] for k in keys]
                deltas = [(a - b) * 100.0 for a, b in zip(after, before)]
                expected = {
                    "two_stage_median": median(before),
                    "mixed_median": median(after),
                    "diff_in_medians_pp": (median(after) - median(before)) * 100.0,
                    "paired_mean_pp": mean(deltas),
                    "paired_median_pp": median(deltas),
                    "improved": sum(v > 0 for v in deltas),
                    "unchanged": sum(v == 0 for v in deltas),
                    "declined": sum(v < 0 for v in deltas),
                }
                assert all(
                    isclose(record[name], value, abs_tol=1e-10)
                    for name, value in expected.items()
                ), (group, arm_a, metric)
        for tag, a_name, b_name in (
            ("calibrated", "quota_calibrated", "legacy_calibrated"),
            ("fixed", "quota_fixed", "legacy_fixed"),
        ):
            for metric, record in paired["quota_vs_legacy_within_mixed"][group][tag].items():
                qa = [cases[k]["metrics"][a_name][metric] for k in keys]
                lb = [cases[k]["metrics"][b_name][metric] for k in keys]
                deltas = [(a - b) * 100.0 for a, b in zip(qa, lb)]
                expected = {
                    "quota_median": median(qa),
                    "legacy_median": median(lb),
                    "diff_in_medians_pp": (median(qa) - median(lb)) * 100.0,
                    "paired_mean_pp": mean(deltas),
                    "paired_median_pp": median(deltas),
                    "quota_higher": sum(v > 0 for v in deltas),
                    "tied": sum(v == 0 for v in deltas),
                    "legacy_higher": sum(v < 0 for v in deltas),
                }
                assert all(
                    isclose(record[name], value, abs_tol=1e-10)
                    for name, value in expected.items()
                ), (group, tag, metric)

    if weights is not None:
        for name, spec in assets["checkpoints"].items():
            file = weights / name
            assert file.stat().st_size == spec["bytes"], name
            assert hashlib.sha256(file.read_bytes()).hexdigest() == spec["sha256"], name

    print(
        "Verified Plan A protocol, 125k mixed training receipt, 25 validation points, "
        "calibration locks, archived E18 replay, and 140 paired results."
    )
    if weights is not None:
        print(f"Verified all {len(assets['checkpoints'])} checkpoint files in {weights}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    verify(parser.parse_args().weights)
