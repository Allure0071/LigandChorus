#!/usr/bin/env python3
"""Merge the historical Dev-81 WT gate and the new Rare-12 WT audit into RoadA-WT74."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
GENERAL93 = HERE.parent / "dataset_v4_1" / "test" / "general93.tsv"
THRESHOLD = 0.80
MODEL = "protenix_mini_ism_v0.5.0"
RARE_KEYS = {
    "1w2l", "8wkd", "8bee", "4qbb", "4ntd", "1cv8",
    "1mfg", "2pie", "2w9r", "8bf3", "4yzx", "3rl4",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    hist_path = RESULTS / "historical_dev81_protenix_summary.json"
    rare_path = RESULTS / "protenix_mini_ism_v0.5.0_summary.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    rare = json.loads(rare_path.read_text(encoding="utf-8"))
    for name, obj in (("historical", hist), ("rare12", rare)):
        if obj.get("mode") != MODEL:
            raise ValueError(f"{name}: unexpected model {obj.get('mode')}")
        if any(row.get("status") != "ok" for row in obj["per_enzyme"]):
            raise ValueError(f"{name}: non-ok prediction present")
    h = {row["key"]: row for row in hist["per_enzyme"]}
    r = {row["key"]: row for row in rare["per_enzyme"]}
    if len(h) != 81 or len(r) != 12 or set(r) != RARE_KEYS:
        raise ValueError("unexpected panel sizes/keys")

    source = {}
    for line in GENERAL93.read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            pdb_id, panel_source = line.split("\t")
            source[pdb_id] = panel_source
    if len(source) != 93 or set(h) | set(r) != set(source):
        raise ValueError("WT summaries do not match General-93")

    passed = {k for k, row in h.items() if row["scTM"] >= THRESHOLD}
    passed_rare = {k for k, row in r.items() if row["scTM"] >= THRESHOLD}
    if len(passed) != 62 or passed_rare != RARE_KEYS:
        raise ValueError(f"unexpected pass counts historical={len(passed)} rare={len(passed_rare)}")

    lines = ["pdb_id\tsource\twt_scTM\twt_gate"]
    for key in source:
        if key in passed:
            lines.append(f"{key}\tDev-81\t{h[key]['scTM']:.4f}\tpass")
        elif key in passed_rare:
            lines.append(f"{key}\tRare-12\t{r[key]['scTM']:.4f}\tpass")
    (RESULTS / "road_a_wt74.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "version": "RoadA-WT74",
        "gate": {
            "criterion": "scTM >= 0.80 on WT True-Holo zero-MSA Protenix-Mini-ISM v0.5.0 refolding",
            "threshold": THRESHOLD,
            "model": MODEL,
            "seed": 101,
            "use_default_params": True,
            "note": "same model/algorithm/threshold as the historical Dev-81 WT audit; Rare-12 inputs restored missing peptide identity and native ligand counts",
        },
        "general93_source_count": 93,
        "composition": {"Dev-81": len(passed), "Rare-12": len(passed_rare)},
        "total": len(passed) + len(passed_rare),
        "historical_dev81": {
            "n": len(h), "passed": len(passed), "failed": len(h) - len(passed),
            "failed_keys": sorted(set(h) - passed, key=lambda k: list(source).index(k)),
            "summary_sha256": sha256(hist_path),
        },
        "rare12": {
            "n": len(r), "passed": len(passed_rare), "failed": len(RARE_KEYS - passed_rare),
            "mean_scTM": round(statistics.mean(row["scTM"] for row in r.values()), 4),
            "median_scTM": round(statistics.median(row["scTM"] for row in r.values()), 4),
            "per_key_scTM": {key: r[key]["scTM"] for key in sorted(RARE_KEYS)},
            "summary_sha256": sha256(rare_path),
        },
        "excluded_historical_dev81_keys": sorted(set(h) - passed, key=lambda k: list(source).index(k)),
    }
    (RESULTS / "road_a_wt74.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "excluded_historical_dev81_keys"}, indent=2))


if __name__ == "__main__":
    main()
