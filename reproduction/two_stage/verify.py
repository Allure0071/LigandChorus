"""Verify the frozen training split, selected checkpoints and published paired results."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from math import isclose

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(weights=None):
    protocol = read(RESULTS / "protocol.json")
    manifest = (HERE / "split/stage1_manifest.jsonl").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == protocol["stage1_sha256"]
    entries = [json.loads(line) for line in manifest.splitlines()]
    assert len(entries) == len({r["key"] for r in entries}) == 50000
    scores = read(RESULTS / "scores.json")
    baseline = read(RESULTS / "enzyme_only_scores.json")
    comparison = read(RESULTS / "matched_two_stage_results.json")
    assert scores["cases"].keys() == baseline["cases"].keys()
    for group, n in (("enzyme", 80), ("nonenzyme", 60)):
        keys = [k for k, r in scores["cases"].items() if r["group"] == group]
        assert len(keys) == n
        for k in keys:
            assert (
                scores["cases"][k]["metrics"]["e18"]
                == scores["cases"][k]["metrics"]["archived_e18_replay"]
            )
        for mode, ref in (("quota", "quota"), ("legacy", "e18")):
            for metric, record in comparison[group][mode].items():
                before = [baseline["cases"][k]["metrics"][ref][metric] for k in keys]
                after = [scores["cases"][k]["metrics"][mode][metric] for k in keys]
                deltas = [(a - b) * 100 for a, b in zip(after, before)]
                values = {
                    "enzyme_only_median": median(before),
                    "two_stage_median": median(after),
                    "difference_in_medians_pp": 100 * (median(after) - median(before)),
                    "paired_mean_pp": mean(deltas),
                    "paired_median_pp": median(deltas),
                    "improved": sum(v > 0 for v in deltas),
                    "unchanged": sum(v == 0 for v in deltas),
                    "declined": sum(v < 0 for v in deltas),
                }
                assert all(
                    isclose(record[name], value, abs_tol=1e-10)
                    for name, value in values.items()
                )
    for stage, step in ((1, 100000), (2, 125000)):
        receipt = read(RESULTS / f"stage{stage}_complete.json")
        assert receipt["global_step"] == step and receipt["encoder_bitwise_unchanged"]
        assert receipt["optimizer_steps"] == {"quota": step, "legacy": step}
    assets = read(HERE / "checkpoints.json")
    assert len(assets) == 8
    lock = read(RESULTS / "temperature_lock.json")
    curve = read(RESULTS / "validation_curve.json")
    assert [r["step"] for r in curve] == list(range(1000, 25001, 1000))
    for mode in ("quota", "legacy"):
        peak = max(curve, key=lambda r: r[mode])
        assert read(RESULTS / "selection.json")[mode] == {
            "step": peak["step"],
            "score": peak[mode],
        }
        assert assets[f"{mode}_best.pt"]["sha256"] == lock[mode]["weight_sha256"]
    if weights is not None:
        for name, spec in assets.items():
            file = weights / name
            assert file.stat().st_size == spec["bytes"], name
            assert hashlib.sha256(file.read_bytes()).hexdigest() == spec["sha256"], name
    print(
        "Verified 50,000 split entries, both training stages, checkpoint selection and 140 paired results."
    )
    if weights is not None:
        print("Verified all eight checkpoint files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    verify(parser.parse_args().weights)
