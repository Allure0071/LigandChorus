#!/usr/bin/env python3
"""Pooled 70-family (EnzBench-Dev 30 + EnzBench-CatInpaint 40) 5-way paired bootstrap 3D comparison:
Official AR vs V3 Stage 2 (50k) vs V3-M5 (On-Policy) vs V3.1 (95k) vs V3.1-M5 (On-Policy)."""
import json
from pathlib import Path
import numpy as np

if __package__:
    from .road_b1_quality import index_families, quality_report
else:
    from road_b1_quality import index_families, quality_report

DEV_BASE = Path("/data_raid2/yxhuang/road_b1_attribution_20261208/protenix_k4")
CAT_BASE = Path("/data_raid2/yxhuang/catinpaint_v1_eval_20261209/protenix_k4")
DEV_V31 = Path("/data_raid2/yxhuang/stage2_v31_70fam_eval_20261210/dev30/protenix_k4")
CAT_V31 = Path("/data_raid2/yxhuang/stage2_v31_70fam_eval_20261210/catinpaint40/protenix_k4")
DEV_V31M5 = Path("/data_raid2/yxhuang/v31_m5_onpolicy_20261210/eval_70fam/dev30/protenix_k4")
CAT_V31M5 = Path("/data_raid2/yxhuang/v31_m5_onpolicy_20261210/eval_70fam/catinpaint40/protenix_k4")

OUT_JSON = Path("/data_raid2/yxhuang/v31_m5_onpolicy_20261210/pooled_70fam_v31_m5_report.json")

METRICS = [
    "scTM",
    "pkt_global",
    "motif_bb_global_rmsd",
    "motif_cb_global_rmsd",
    "lig_rmsd_pkt",
    "clash_free",
    "pass_phys_strict",
    "pass_catalytic_strict",
]


def _get(e, m):
    if m in e and e[m] is not None:
        return float(e[m])
    if "mean" in e and m in e["mean"] and e["mean"][m] is not None:
        return float(e["mean"][m])
    if "samples" in e and e["samples"]:
        vals = [float(s[m]) for s in e["samples"] if s.get(m) is not None]
        if vals:
            v = float(np.mean(vals))
            if m in ("clash_free", "pass_phys_strict", "pass_catalytic_strict"):
                v *= 100.0
            return v
    return None


def boot_ci(xs, ys, n_boot=10000, seed=42):
    diffs = np.asarray(xs, dtype=float) - np.asarray(ys, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(diffs)),
        "mean_diff": round(float(diffs.mean()), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "sig_p05": bool(lo > 0 or hi < 0),
    }


def load_cond_map(dev_p: Path, cat_p: Path, fname: str):
    d1 = json.loads((dev_p / fname).read_text())["per_enzyme"]
    d2 = json.loads((cat_p / fname).read_text())["per_enzyme"]
    m = index_families(d1, "dev_")
    m.update(index_families(d2, "cat_"))
    return m


def eval_subset(subset_name: str, data: dict, keys: list[str]) -> dict:
    print(f"\n==================== {subset_name} (n={len(keys)}, K=4 -> {len(keys)*4} complexes/cond) ====================")
    means_out = {}
    for c, cmap in data.items():
        vals = {
            m: round(float(np.mean([_get(cmap[k], m) for k in keys if _get(cmap[k], m) is not None])), 4)
            for m in METRICS
        }
        means_out[c] = vals
        print(
            f"{c:26s} | scTM={vals['scTM']:.4f} pktG={vals['pkt_global']:.3f} "
            f"mBB={vals['motif_bb_global_rmsd']:.3f} mCB={vals['motif_cb_global_rmsd']:.3f} "
            f"ligR={vals['lig_rmsd_pkt']:.3f} clF={vals['clash_free']:.1f}% "
            f"phys={vals['pass_phys_strict']:.1f}% catS={vals['pass_catalytic_strict']:.1f}%"
        )

    def pair_diff(title: str, c1: str, c2: str) -> dict:
        print(f"\n--- {title} ({c1} - {c2}, n={len(keys)}) ---")
        out = {}
        for m in METRICS:
            pairs = [(_get(data[c1][k], m), _get(data[c2][k], m)) for k in keys]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            res = boot_ci([a for a, _ in pairs], [b for _, b in pairs])
            out[m] = res
            star = "*" if res["sig_p05"] else ""
            print(f"  {m:22s}: {res['mean_diff']:+.4f}{star:1s}  CI95=[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]")
        return out

    diffs = {
        "v31m5_vs_v3m5_locked": pair_diff("V3.1-M5 vs Old V3-M5 [LOCKED]", "v31_m5__locked", "m5_3p1__locked"),
        "v31m5_vs_v31_locked": pair_diff("V3.1-M5 vs V3.1 SFT [LOCKED]", "v31_m5__locked", "stage2_v31__locked"),
        "v31m5_vs_ar_locked": pair_diff("V3.1-M5 vs Official AR [LOCKED]", "v31_m5__locked", "official_ar__locked"),
        "v31m5_lock_boost": pair_diff("V3.1-M5 Lock Boost (L - U)", "v31_m5__locked", "v31_m5__unlocked"),
    }

    print(f"\n--- DIRECT DiD: (V3.1-M5_L - V3.1-M5_U) - (AR_L - AR_U) (n={len(keys)}) ---")
    did = {}
    for m in METRICS:
        vals = []
        for k in keys:
            a = _get(data["v31_m5__locked"][k], m)
            b = _get(data["v31_m5__unlocked"][k], m)
            c = _get(data["official_ar__locked"][k], m)
            d = _get(data["official_ar__unlocked"][k], m)
            if None not in (a, b, c, d):
                vals.append((a - b, c - d))
        res = boot_ci([x for x, _ in vals], [y for _, y in vals])
        did[m] = res
        star = "*" if res["sig_p05"] else ""
        print(f"  {m:22s}: {res['mean_diff']:+.4f}{star:1s}  CI95=[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]")

    return {"n": len(keys), "means": means_out, "paired_diffs": diffs, "did_v31m5_vs_ar": did}


def main():
    data = {
        "official_ar__unlocked": load_cond_map(DEV_BASE, CAT_BASE, "official_ar__unlocked.json"),
        "official_ar__locked": load_cond_map(DEV_BASE, CAT_BASE, "official_ar__locked.json"),
        "stage2_50k__unlocked": load_cond_map(DEV_BASE, CAT_BASE, "stage2_3p1__unlocked.json"),
        "stage2_50k__locked": load_cond_map(DEV_BASE, CAT_BASE, "stage2_3p1__locked.json"),
        "m5_3p1__unlocked": load_cond_map(DEV_BASE, CAT_BASE, "m5_3p1__unlocked.json"),
        "m5_3p1__locked": load_cond_map(DEV_BASE, CAT_BASE, "m5_3p1__locked.json"),
        "stage2_v31__unlocked": load_cond_map(DEV_V31, CAT_V31, "stage2_3p1__unlocked.json"),
        "stage2_v31__locked": load_cond_map(DEV_V31, CAT_V31, "stage2_3p1__locked.json"),
        "v31_m5__unlocked": load_cond_map(DEV_V31M5, CAT_V31M5, "m5_3p1__unlocked.json"),
        "v31_m5__locked": load_cond_map(DEV_V31M5, CAT_V31M5, "m5_3p1__locked.json"),
    }
    all_keys = sorted(set.intersection(*(set(v.keys()) for v in data.values())))
    dev_keys = [k for k in all_keys if k.startswith("dev_")]
    cat_keys = [k for k in all_keys if k.startswith("cat_")]

    report = {
        "quality": quality_report(data, k=4, trajectories=5),
        "dev30": eval_subset("EnzBench-Dev 30", data, dev_keys),
        "catinpaint40": eval_subset("EnzBench-CatInpaint 40", data, cat_keys),
        "pooled70": eval_subset("POOLED 70 INDEPENDENT FAMILIES", data, all_keys),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete 70-family V3.1-M5 report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
