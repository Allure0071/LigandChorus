#!/usr/bin/env python3
"""Merge Eval v2.0 (109-enz ESMFold vs Official AR & V2.3-Base + True-Holo Boltz-2 CI)
with 10,000-resample Paired Bootstrap 95% CI + W/T/L!
"""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/lyzhao/v23_posttrain_comparison_20261205",
]

from eval_boltz2_holo_scaled import V3_ROOT, VAL_V3_RESOLVED, kabsch_rmsd_tm, parse_pdb_ca
from ligandchorus.features import load_record

OUT_DIR = Path("/data_raid2/lyzhao/v23_eval_v2_20261205")
ESM_DIR = OUT_DIR / "esmfold_109"

PREV_AR_V23 = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204/esmfold_109_v23_ar_e18/esmfold_109_v23_ar_e18.per_case.jsonl")
PREV_8P2_WARM = Path("/data_raid2/yxhuang/v3_stage_diag_20261204/exp0b_8p2_warm_verify/esmfold_109_8p2_warm.per_case.jsonl")

NEW_MODELS = [
    "v23_orbqm_dpo", "evorl_v2_fixed", "m1_soup_a035",
    "m4_cotrain_alt", "m5_pareto_spatial", "m6_pcgrad_deep",
]


def paired_boot(diffs, seed=20261205, n_boot=10000, scale=1.0):
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(len(arr)),
        "mean_delta": round(float(arr.mean()) * scale, 3),
        "ci95": [round(float(lo) * scale, 3), round(float(hi) * scale, 3)],
        "W": int((arr > 1e-8).sum()),
        "T": int((np.abs(arr) <= 1e-8).sum()),
        "L": int((arr < -1e-8).sum()),
    }


def norm_samples(entry: dict) -> list[dict]:
    raw = entry.get("samples") or entry.get("candidates") or []
    out = []
    for s in raw:
        tm = float(s["scTM"])
        rmsd = float(s["scRMSD"])
        pkt_loc = float(s.get("pocket_RMSD_local", s.get("pocket_rmsd_local", rmsd)))
        pkt_glob = float(s.get("pocket_RMSD_global", s.get("pocket_rmsd_global", rmsd)))
        plddt = float(s.get("pLDDT", 0.0))
        out.append({
            "scTM": tm, "scRMSD": rmsd, "pkt_loc": pkt_loc, "pkt_glob": pkt_glob, "pLDDT": plddt,
            "pass_tm": float(s.get("pass_scTM_080", tm >= 0.80)),
            "pass_rmsd": float(s.get("pass_scRMSD_2A", rmsd <= 2.0)),
            "pass_pkt": float(s.get("pass_pocket_2A", pkt_loc <= 2.0)),
            "pass_strict": float(s.get("pass_all_strict", (tm >= 0.80 and rmsd <= 2.0 and pkt_loc <= 2.0))),
        })
    return out


def merge_esmfold_109():
    merged = {}
    for ln in PREV_AR_V23.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        k = r["key"]
        merged[k] = {"key": k, "length": r["length"], "models": {}}
        for src_k, dst_k in [("official_ligandmpnn_ar", "official_ar"), ("v2_3_200k", "v23_base_3p1")]:
            if src_k in r["models"]:
                merged[k]["models"][dst_k] = norm_samples(r["models"][src_k])

    for ln in PREV_8P2_WARM.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        k = r["key"]
        if k in merged:
            if "models" in r:
                mk = next(iter(r["models"].keys()))
                merged[k]["models"]["v23_base_8p2"] = norm_samples(r["models"][mk])
            elif "samples" in r or "candidates" in r:
                merged[k]["models"]["v23_base_8p2"] = norm_samples(r)

    for m in NEW_MODELS:
        jp = ESM_DIR / f"esmfold_109_{m}.per_case.jsonl"
        if not jp.is_file():
            continue
        for ln in jp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["key"] in merged:
                merged[r["key"]]["models"][m] = norm_samples(r["models"][m])

    rows = [merged[k] for k in sorted(merged.keys())]
    cand_models = ["official_ar", "v23_base_3p1", "v23_base_8p2"] + NEW_MODELS
    model_list = [m for m in cand_models if all(m in r["models"] and len(r["models"][m]) == 2 for r in rows)]

    agg = {}
    for m in model_list:
        all_s = [s for r in rows for s in r["models"][m]]
        agg[m] = {
            "n_structures": len(all_s),
            "scTM_mean": round(float(np.mean([s["scTM"] for s in all_s])), 4),
            "scRMSD_mean": round(float(np.mean([s["scRMSD"] for s in all_s])), 3),
            "pkt_local_mean": round(float(np.mean([s["pkt_loc"] for s in all_s])), 3),
            "pkt_global_mean": round(float(np.mean([s["pkt_glob"] for s in all_s])), 3),
            "pLDDT_mean": round(float(np.mean([s["pLDDT"] for s in all_s])), 2),
            "scTM_ge_080": round(float(np.mean([s["pass_tm"] for s in all_s])) * 100, 2),
            "scRMSD_le_2A": round(float(np.mean([s["pass_rmsd"] for s in all_s])) * 100, 2),
            "pkt_le_2A": round(float(np.mean([s["pass_pkt"] for s in all_s])) * 100, 2),
            "strict_pass": round(float(np.mean([s["pass_strict"] for s in all_s])) * 100, 2),
        }

    def enz_m(row, m, field):
        return float(np.mean([s[field] for s in row["models"][m]]))

    boot_vs_base, boot_vs_ar = {}, {}
    for m in model_list:
        if m != "v23_base_8p2" and "v23_base_8p2" in model_list:
            boot_vs_base[m] = {
                "scTM": paired_boot([enz_m(r, m, "scTM") - enz_m(r, "v23_base_8p2", "scTM") for r in rows], scale=1.0),
                "scRMSD_A": paired_boot([enz_m(r, m, "scRMSD") - enz_m(r, "v23_base_8p2", "scRMSD") for r in rows], scale=1.0),
                "pktLoc_A": paired_boot([enz_m(r, m, "pkt_loc") - enz_m(r, "v23_base_8p2", "pkt_loc") for r in rows], scale=1.0),
                "rmsd_le_2_pp": paired_boot([enz_m(r, m, "pass_rmsd") - enz_m(r, "v23_base_8p2", "pass_rmsd") for r in rows], scale=100.0),
                "pkt_le_2_pp": paired_boot([enz_m(r, m, "pass_pkt") - enz_m(r, "v23_base_8p2", "pass_pkt") for r in rows], scale=100.0),
                "strict_pp": paired_boot([enz_m(r, m, "pass_strict") - enz_m(r, "v23_base_8p2", "pass_strict") for r in rows], scale=100.0),
            }
        if m != "official_ar" and "official_ar" in model_list:
            boot_vs_ar[m] = {
                "scTM": paired_boot([enz_m(r, m, "scTM") - enz_m(r, "official_ar", "scTM") for r in rows], scale=1.0),
                "pkt_le_2_pp": paired_boot([enz_m(r, m, "pass_pkt") - enz_m(r, "official_ar", "pass_pkt") for r in rows], scale=100.0),
                "strict_pp": paired_boot([enz_m(r, m, "pass_strict") - enz_m(r, "official_ar", "pass_strict") for r in rows], scale=100.0),
            }

    out = {"n_enzymes": len(rows), "n_structures_per_model": len(rows) * 2, "aggregate": agg, "paired_boot_vs_v23_base_8p2": boot_vs_base, "paired_boot_vs_official_ar": boot_vs_ar}
    (OUT_DIR / "esmfold_109_unified_with_ci.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n================ UNIFIED 109-ENZYME ESMFOLD (n=218/model) vs OFFICIAL AR ================")
    for m in model_list:
        a = agg[m]
        bstr = ""
        if m in boot_vs_base:
            bb = boot_vs_base[m]
            bstr = f" | dStrict={bb['strict_pp']['mean_delta']:+.2f}pp {bb['strict_pp']['ci95']} | dPkt2={bb['pkt_le_2_pp']['mean_delta']:+.2f}pp {bb['pkt_le_2_pp']['ci95']}"
        print(
            f"  {m:18s} | scTM={a['scTM_mean']:.4f} scRMSD={a['scRMSD_mean']:.3f}A pktLoc={a['pkt_local_mean']:.3f}A "
            f"pLDDT={a['pLDDT_mean']:.2f} | TM>=.8:{a['scTM_ge_080']:5.2f}% "
            f"R<=2:{a['scRMSD_le_2A']:5.2f}% P<=2:{a['pkt_le_2A']:5.2f}% strict:{a['strict_pass']:5.2f}%{bstr}"
        )


def compute_boltz2_paired_ci():
    base_sum_p = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/boltz2_holo_scaled/boltz2_holo_scaled_summary.json")
    base_sum = json.loads(base_sum_p.read_text(encoding="utf-8"))
    keys = base_sum["wt_foldable_keys"]
    rows_by_key = {r["key"]: r for r in (json.loads(ln) for ln in VAL_V3_RESOLVED.read_text().splitlines() if ln.strip())}

    native_map = {}
    for k in keys:
        r = rows_by_key[k]
        rec = load_record(V3_ROOT / r["npz_relpath"])
        L = len(rec["S"])
        native_map[k] = {
            "ca": rec["X"][:, 1, :].astype(np.float64),
            "pkt": [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < L],
        }

    pred_roots = [
        Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/boltz2_holo_scaled/design_out/boltz_results_design_inputs/predictions"),
        Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/boltz2_holo_all_fusion/design_out/boltz_results_design_inputs/predictions"),
    ]
    models = ["v23_base", "v23_orbqm_dpo", "evorl_v2_fixed", "m1_soup_a035", "m4_cotrain_alt", "m5_pareto_spatial", "m6_pcgrad_deep"]
    per_mk = defaultdict(list)
    for m in models:
        for k in keys:
            for si in range(2):
                jid = f"{m}__{k}__s{si}"
                tdir = None
                for pr in pred_roots:
                    if (pr / jid).is_dir():
                        tdir = pr / jid
                        break
                if tdir is None:
                    continue
                pdbs = sorted(tdir.glob("*.pdb"))
                confs = sorted(tdir.glob("confidence_*.json"))
                if not pdbs or not confs:
                    continue
                ca_p = parse_pdb_ca(pdbs[0])
                info = native_map[k]
                rmsd, tm = kabsch_rmsd_tm(ca_p, info["ca"])
                pkt_rmsd, _ = kabsch_rmsd_tm(ca_p[info["pkt"]], info["ca"][info["pkt"]]) if len(info["pkt"]) >= 4 else (rmsd, tm)
                conf = json.loads(confs[0].read_text())
                iptm = float(conf.get("iptm", 0.0))
                per_mk[(m, k)].append({
                    "tm": tm, "rmsd": rmsd, "pkt_rmsd": pkt_rmsd, "iptm": iptm,
                    "strict": float(tm >= 0.80 and rmsd <= 2.0 and pkt_rmsd <= 2.0),
                    "holo_pass": float(tm >= 0.80 and pkt_rmsd <= 2.0 and iptm >= 0.70),
                })

    ci_out = {"n_enzymes": len(keys), "n_structures_per_model": len(keys) * 2, "paired_boot_vs_v23_base": {}}
    print("\n================ TRUE-HOLO BOLTZ-2 PAIRED BOOTSTRAP 95% CI (n=14 enzymes / 28 structs) ================")
    for m in models[1:]:
        def em(mod, k, f):
            return float(np.mean([x[f] for x in per_mk[(mod, k)]]))
        res_m = {
            "scTM": paired_boot([em(m, k, "tm") - em("v23_base", k, "tm") for k in keys], scale=1.0),
            "pktLoc_A": paired_boot([em(m, k, "pkt_rmsd") - em("v23_base", k, "pkt_rmsd") for k in keys], scale=1.0),
            "ipTM": paired_boot([em(m, k, "iptm") - em("v23_base", k, "iptm") for k in keys], scale=1.0),
            "strict_pp": paired_boot([em(m, k, "strict") - em("v23_base", k, "strict") for k in keys], scale=100.0),
            "holo_pass_pp": paired_boot([em(m, k, "holo_pass") - em("v23_base", k, "holo_pass") for k in keys], scale=100.0),
        }
        ci_out["paired_boot_vs_v23_base"][m] = res_m
        print(
            f"  {m:18s} | dTM={res_m['scTM']['mean_delta']:+.4f} {res_m['scTM']['ci95']} | "
            f"dPktLoc={res_m['pktLoc_A']['mean_delta']:+.3f}A {res_m['pktLoc_A']['ci95']} | "
            f"dipTM={res_m['ipTM']['mean_delta']:+.4f} {res_m['ipTM']['ci95']} | "
            f"dStrict={res_m['strict_pp']['mean_delta']:+.1f}pp {res_m['strict_pp']['ci95']} | "
            f"dHolo={res_m['holo_pass_pp']['mean_delta']:+.1f}pp {res_m['holo_pass_pp']['ci95']}"
        )
    (OUT_DIR / "boltz2_holo_paired_bootstrap_ci.json").write_text(json.dumps(ci_out, indent=2) + "\n", encoding="utf-8")


def main():
    merge_esmfold_109()
    compute_boltz2_paired_ci()
    print("DONE Eval v2.0 Unified Merge & Paired Bootstrap CI!", flush=True)


if __name__ == "__main__":
    main()
