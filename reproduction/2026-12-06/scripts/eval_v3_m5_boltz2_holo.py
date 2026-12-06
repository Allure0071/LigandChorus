#!/usr/bin/env python3
"""Independent True-Holo Boltz-2 3D Co-Folding Audit (14 WT-Foldable Native-CCD Crystal Enzymes, n=28/model)
with 10,000-Resample Paired Bootstrap 95% CIs for V3-Stage2-Base vs V3-Stage2-M5 (and V2.3-Base/M5 reference).
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/yxhuang/v3_two_stage_20261204",
    "/data_raid2/lyzhao/v23_posttrain_comparison_20261205",
    "/data_raid2/lyzhao/v3_m5_posttrain_20261206",
]

from eval_boltz2_holo_scaled import (
    DEVICE,
    V3_ROOT,
    VAL_V3_RESOLVED,
    infer_holo_ligand_yaml,
    kabsch_rmsd_tm,
    parse_pdb_ca,
    run_boltz_dir,
    write_boltz_yaml,
)
from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from train_v3_m5_pareto_spatial import extract_ctx48_from_rec, load_v3_stage2_wrapper

BASE_AUDIT = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/boltz2_holo_scaled/boltz2_holo_scaled_summary.json")
V23_FUSION_BOLTZ = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/boltz2_holo_all_fusion/boltz2_holo_all_fusion_summary.json")
STAGE2_DIR = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage2_enzyme_spec_192d6L")


def paired_bootstrap_ci(a, b, n_boot: int = 10000, seed: int = 20261206):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_delta": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "sig_p05": bool(lo > 0.0 or hi < 0.0),
        "wins": int((diff > 1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
        "losses": int((diff < -1e-9).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-ckpt", type=Path, default=STAGE2_DIR / "stage2_last.pt")
    ap.add_argument("--m5-ckpt", type=Path, required=True)
    ap.add_argument("--calib-json", type=Path, default=STAGE2_DIR / "stage2_calibration.json")
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    work = args.work_dir.resolve()
    des_in = work / "design_inputs"
    des_out = work / "design_out"
    des_in.mkdir(parents=True, exist_ok=True)
    des_out.mkdir(parents=True, exist_ok=True)

    calib = json.loads(args.calib_json.read_text(encoding="utf-8"))
    sel_8p2 = calib["mode_8p2"]["selected"]
    t_in, t_out = float(sel_8p2["inside"]), float(sel_8p2["outside"])
    print(f"[Boltz2-V3] Using calibrated 8+2 temps: {t_in}/{t_out}", flush=True)

    base_sum = json.loads(BASE_AUDIT.read_text(encoding="utf-8"))
    foldable_keys = base_sum["wt_foldable_keys"]
    rows_by_key = {
        r["key"]: r
        for r in (json.loads(ln) for ln in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if ln.strip())
    }

    meta_map = {}
    for key in foldable_keys:
        r = rows_by_key[key]
        rec = load_record(V3_ROOT / r["npz_relpath"])
        lig_blk, ccds = infer_holo_ligand_yaml(r, rec)
        L = len(rec["S"])
        pkt_pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < L]
        meta_map[key] = {
            "row": r,
            "rec": rec,
            "lig_blk": lig_blk,
            "ccds": ccds,
            "native_ca": rec["X"][:, 1, :].astype(np.float64),
            "pkt_pos": pkt_pos,
        }

    job_meta = []
    with torch.inference_mode():
        for mname, ckpt in [("v3_stage2_base", args.stage2_ckpt), ("v3_stage2_m5", args.m5_ckpt)]:
            wrap = load_v3_stage2_wrapper(ckpt, DEVICE).eval()
            for idx_k, key in enumerate(foldable_keys):
                info = meta_map[key]
                feat = structure_to_feature_dict(info["rec"], DEVICE, num_ligand_atoms=25)
                feat["_ctx48"] = extract_ctx48_from_rec(info["rec"], feat["X"], DEVICE)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                enc = wrap.encode(feat)
                toks = wrap.sample_v2(
                    enc,
                    feat["mask"],
                    design,
                    samples=2,
                    inside=t_in,
                    outside=t_out,
                    rounds=8,
                    refine_rounds=2,
                    remask_frac=0.20,
                    shell_bonus=-0.15,
                    seed=20261205 + idx_k,
                )
                for si in range(2):
                    seq = "".join(AA[int(x)] if int(x) < 20 else "A" for x in toks[si].cpu().numpy())
                    jid = f"{mname}__{key}__s{si}"
                    write_boltz_yaml(des_in / f"{jid}.yaml", seq, info["lig_blk"])
                    job_meta.append({"jid": jid, "model": mname, "key": key, "seed_idx": si})
            del wrap
            torch.cuda.empty_cache()

    print(f"[Boltz2-V3] Co-folding {len(job_meta)} TRUE-HOLO designs (14 WT-foldable enzymes x 2 x 2 models) ...", flush=True)
    run_boltz_dir(des_in, des_out)
    des_pred_root = des_out / f"boltz_results_{des_in.name}/predictions"

    by_model = defaultdict(list)
    for jm in job_meta:
        tdir = des_pred_root / jm["jid"]
        pdbs = sorted(tdir.glob("*.pdb"))
        confs = sorted(tdir.glob("confidence_*.json"))
        if not pdbs or not confs:
            continue
        info = meta_map[jm["key"]]
        ca_p = parse_pdb_ca(pdbs[0])
        if len(ca_p) != len(info["native_ca"]):
            continue
        rmsd, tm = kabsch_rmsd_tm(ca_p, info["native_ca"])
        pkt_idx = info["pkt_pos"]
        pkt_rmsd, _ = kabsch_rmsd_tm(ca_p[pkt_idx], info["native_ca"][pkt_idx]) if len(pkt_idx) >= 4 else (rmsd, tm)
        conf = json.loads(confs[0].read_text(encoding="utf-8"))
        by_model[jm["model"]].append({
            "key": jm["key"],
            "seed_idx": jm["seed_idx"],
            "tm": round(float(tm), 4),
            "rmsd": round(float(rmsd), 3),
            "pkt_rmsd": round(float(pkt_rmsd), 3),
            "plddt": round(float(conf.get("complex_plddt", 0.0)), 4),
            "ptm": round(float(conf.get("ptm", 0.0)), 4),
            "iptm": round(float(conf.get("iptm", 0.0)), 4),
            "strict": bool(tm >= 0.80 and rmsd <= 2.0 and pkt_rmsd <= 2.0),
            "holo_pass": bool(tm >= 0.80 and pkt_rmsd <= 2.0 and float(conf.get("iptm", 0.0)) >= 0.70),
        })

    summary = {
        "n_wt_foldable": len(foldable_keys),
        "wt_foldable_keys": foldable_keys,
        "calibrated_8p2": {"inside": t_in, "outside": t_out},
        "models": {},
        "per_structure": dict(by_model),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }

    # Add Dec 5 V2.3 reference rows if available
    if V23_FUSION_BOLTZ.is_file():
        v23_b = json.loads(V23_FUSION_BOLTZ.read_text(encoding="utf-8"))
        for k in ("v23_base", "m5_pareto_spatial"):
            if k in v23_b.get("models", {}):
                summary["models"][f"ref_{k}"] = v23_b["models"][k]

    for mname in ("v3_stage2_base", "v3_stage2_m5"):
        items = by_model[mname]
        n = max(len(items), 1)
        summary["models"][mname] = {
            "n_structures": len(items),
            "scTM_mean": round(statistics.mean(x["tm"] for x in items), 4),
            "scRMSD_mean": round(statistics.mean(x["rmsd"] for x in items), 3),
            "pkt_local_RMSD_mean": round(statistics.mean(x["pkt_rmsd"] for x in items), 3),
            "pLDDT_mean": round(statistics.mean(x["plddt"] for x in items), 4),
            "pTM_mean": round(statistics.mean(x["ptm"] for x in items), 4),
            "ipTM_mean": round(statistics.mean(x["iptm"] for x in items), 4),
            "scTM_ge_080": round(sum(x["tm"] >= 0.80 for x in items) / n * 100, 2),
            "scRMSD_le_2A": round(sum(x["rmsd"] <= 2.0 for x in items) / n * 100, 2),
            "pkt_le_2A": round(sum(x["pkt_rmsd"] <= 2.0 for x in items) / n * 100, 2),
            "strict_pass": round(sum(x["strict"] for x in items) / n * 100, 2),
            "holo_pass_iptm07": round(sum(x["holo_pass"] for x in items) / n * 100, 2),
        }

    # Enzyme-level paired bootstrap 95% CI: v3_stage2_m5 vs v3_stage2_base (n=14 enzymes)
    def per_enz_agg(items):
        grp = defaultdict(list)
        for x in items:
            grp[x["key"]].append(x)
        out = {}
        for k, lst in grp.items():
            out[k] = {
                "scTM": float(np.mean([x["tm"] for x in lst])),
                "scRMSD": float(np.mean([x["rmsd"] for x in lst])),
                "pkt_rmsd": float(np.mean([x["pkt_rmsd"] for x in lst])),
                "iptm": float(np.mean([x["iptm"] for x in lst])),
                "strict_pct": float(np.mean([x["strict"] for x in lst])) * 100.0,
                "holo_pct": float(np.mean([x["holo_pass"] for x in lst])) * 100.0,
            }
        return out

    b_agg = per_enz_agg(by_model["v3_stage2_base"])
    m_agg = per_enz_agg(by_model["v3_stage2_m5"])
    common_k = sorted(set(b_agg) & set(m_agg))
    ci_boltz = {}
    for metric in ("scTM", "scRMSD", "pkt_rmsd", "iptm", "strict_pct", "holo_pct"):
        ci_boltz[metric] = paired_bootstrap_ci(
            [m_agg[k][metric] for k in common_k],
            [b_agg[k][metric] for k in common_k],
        )
    summary["paired_ci_v3m5_vs_v3base"] = ci_boltz

    out_json = work / "v3_m5_boltz2_holo_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n================ TRUE-HOLO BOLTZ-2 LEADERBOARD (14 WT-Foldable Enzymes, n=28) ================", flush=True)
    for mname, st in summary["models"].items():
        print(
            f"  {mname:22s} | scTM={st['scTM_mean']:.4f} | scRMSD={st['scRMSD_mean']:.3f}A | "
            f"pktLoc={st['pkt_local_RMSD_mean']:.3f}A | ipTM={st['ipTM_mean']:.4f} | "
            f"Strict={st['strict_pass']:5.1f}% | HoloPass={st['holo_pass_iptm07']:5.1f}%",
            flush=True,
        )
    print("\n[Paired Bootstrap 95% CI: V3-M5 vs V3-Stage2-Base]", json.dumps(ci_boltz, indent=2), flush=True)
    print(f"DONE Boltz-2 True-Holo Audit in {summary['elapsed_s']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
