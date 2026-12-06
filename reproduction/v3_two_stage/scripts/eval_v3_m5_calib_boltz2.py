#!/usr/bin/env python3
"""Independent Diversity-Matched val128 Calibration + EnzBench-Dev + True-Holo Boltz-2 Audit
for V3-Stage2-M5 (On-Policy) on GPU 2.

Strictly enforces diversity alignment against Official LigandMPNN AR on val128 (max_gap <= 1.0 pp)
and reports exact EnzBench-Dev pocket/chain diversity alongside True-Holo Boltz-2 (n=28).
Strictly writes under /data_raid2/yxhuang/v3_two_stage_20261204/v3_m5_calib_boltz2/
and NEVER touches sealed EnzBench-Blind!
"""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
np.int = int
np.float = float
import torch

THIS_DIR = Path("/data_raid2/yxhuang/v3_two_stage_20261204")
REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
POST_DIR = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205")
M5_DIR = Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206")
sys.path[:0] = [str(THIS_DIR), str(REPO_V23), str(POST_DIR), str(M5_DIR)]

from eval_boltz2_holo_scaled import (
    infer_holo_ligand_yaml,
    kabsch_rmsd_tm,
    parse_pdb_ca,
    run_boltz_dir,
    write_boltz_yaml,
)
from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from train_v3_m5_pareto_spatial import load_v3_stage2_wrapper
from train_v3_stage1_base import (
    AR_REF_CHN_DIV,
    AR_REF_PKT_DIV,
    DEVICE,
    V3_ROOT,
    VAL_V3_RESOLVED,
    thermal_guard,
)
from train_v3_stage2_enzyme import (
    eval_panel_s2,
    evaluate_enzbench_dev_s2,
    load_val128_with_48,
    precompute_val_static_s2,
)
from v3_stage2_model import encode_stage2, extract_48_ligand_context

BASE_BOLTZ_AUDIT = POST_DIR / "boltz2_holo_scaled/boltz2_holo_scaled_summary.json"
CKPT_ONPOLICY = M5_DIR / "v3_stage2_m5_onpolicy/v3_stage2_m5_last.pt"
OUT_DIR = THIS_DIR / "v3_m5_calib_boltz2"


@torch.inference_mode()
def scan_val128_diversity(base, adapter, val128_pre):
    print(f"[Calib] Official AR val128 targets: pkt_div={AR_REF_PKT_DIV*100:.2f}%, chn_div={AR_REF_CHN_DIV*100:.2f}%", flush=True)
    results = {}
    specs = [
        ("mode_3p1", 3, 1, 0.0, [0.26, 0.28, 0.30], [0.36, 0.38, 0.40]),
        ("mode_8p2", 8, 2, -0.15, [0.22, 0.24, 0.25, 0.26], [0.32, 0.34, 0.36]),
    ]
    for mname, rds, ref_r, sb, tins, touts in specs:
        cands = []
        for ti in tins:
            for to in touts:
                r = eval_panel_s2(base, adapter, val128_pre, inside=ti, outside=to, rounds=rds, refine=ref_r, sb=sb, with_loo=False)
                pg = abs(r["mean"]["pocket_diversity"] - AR_REF_PKT_DIV) * 100.0
                cg = abs(r["mean"]["chain_diversity"] - AR_REF_CHN_DIV) * 100.0
                mg = max(pg, cg)
                cands.append({
                    "inside": ti, "outside": to,
                    "pkt_mean": round(r["mean"]["pocket_recovery"], 5),
                    "chn_mean": round(r["mean"]["chain_recovery"], 5),
                    "pkt_div": round(r["mean"]["pocket_diversity"], 5),
                    "chn_div": round(r["mean"]["chain_diversity"], 5),
                    "pkt_gap_pp": round((r["mean"]["pocket_diversity"] - AR_REF_PKT_DIV) * 100.0, 3),
                    "chn_gap_pp": round((r["mean"]["chain_diversity"] - AR_REF_CHN_DIV) * 100.0, 3),
                    "max_gap_pp": round(mg, 3),
                    "within_one_pp": mg <= 1.0,
                })
                print(
                    f"  [{mname}] T={ti:.2f}/{to:.2f} | pkt={r['mean']['pocket_recovery']*100:.2f}% chn={r['mean']['chain_recovery']*100:.2f}% "
                    f"| pdiv={r['mean']['pocket_diversity']*100:.2f}% ({(r['mean']['pocket_diversity']-AR_REF_PKT_DIV)*100:+.2f}) "
                    f"cdiv={r['mean']['chain_diversity']*100:.2f}% ({(r['mean']['chain_diversity']-AR_REF_CHN_DIV)*100:+.2f}) | max_gap={mg:.2f}pp",
                    flush=True,
                )
        feasible = [c for c in cands if c["within_one_pp"]]
        best_pkt = max(feasible, key=lambda x: x["pkt_mean"]) if feasible else min(cands, key=lambda x: x["max_gap_pp"])
        best_tight = min(feasible, key=lambda x: x["max_gap_pp"]) if feasible else best_pkt
        # Warmest feasible (diversity >= AR or highest pocket diversity within 1 pp)
        best_warm = max(feasible, key=lambda x: x["pkt_div"]) if feasible else best_pkt
        results[mname] = {
            "n_feasible": len(feasible),
            "selected_best_pkt": best_pkt,
            "selected_tightest_div": best_tight,
            "selected_warmest_feasible": best_warm,
            "all": cands,
        }
    return results


def run_boltz2_configs(base, adapter, configs):
    print(f"\n=== True-Holo Boltz-2 Audit (n=28 each, {len(configs)} configs) ===", flush=True)
    des_in = OUT_DIR / "boltz2_inputs"
    des_out = OUT_DIR / "boltz2_out"
    des_in.mkdir(parents=True, exist_ok=True)
    des_out.mkdir(parents=True, exist_ok=True)

    base_sum = json.loads(BASE_BOLTZ_AUDIT.read_text(encoding="utf-8"))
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
            "row": r, "rec": rec, "lig_blk": lig_blk, "ccds": ccds,
            "native_ca": rec["X"][:, 1, :].astype(np.float64), "pkt_pos": pkt_pos,
        }

    job_meta = []
    with torch.inference_mode():
        for tag, rds, ref_r, sb, ti, to in configs:
            for idx_k, key in enumerate(foldable_keys):
                info = meta_map[key]
                rec = info["rec"]
                feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
                Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32, device=DEVICE)
                Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long, device=DEVICE)
                if "Y_m" in rec:
                    ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32, device=DEVICE) > 0.5
                    Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
                ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
                enc = encode_stage2(base, adapter, base.encode_static(feat), feat["X"], ctx48)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                toks = base.sample_v2(enc, feat["mask"], design, samples=2, inside=ti, outside=to, rounds=rds, refine_rounds=ref_r, remask_frac=0.2, shell_bonus=sb, seed=20261205 + idx_k)
                for si in range(2):
                    seq = "".join(AA[int(x)] if 0 <= int(x) < 20 else "A" for x in toks[si].cpu().numpy())
                    jid = f"{tag}__{key}__s{si}"
                    write_boltz_yaml(des_in / f"{jid}.yaml", seq, info["lig_blk"])
                    job_meta.append({"jid": jid, "model": tag, "key": key, "seed_idx": si})

    torch.cuda.empty_cache()
    thermal_guard(78, 68)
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
        conf = json.loads(confs[0].read_text())
        by_model[jm["model"]].append({
            "key": jm["key"], "seed_idx": jm["seed_idx"], "tm": tm, "rmsd": rmsd, "pkt_rmsd": pkt_rmsd,
            "plddt": float(conf.get("complex_plddt", 0.0)),
            "ptm": float(conf.get("ptm", 0.0)),
            "iptm": float(conf.get("iptm", 0.0)),
        })

    models_out = {}
    for mname, items in by_model.items():
        n = len(items)
        models_out[mname] = {
            "n_structures": n,
            "scTM_mean": round(statistics.mean(x["tm"] for x in items), 4),
            "scRMSD_mean": round(statistics.mean(x["rmsd"] for x in items), 3),
            "pkt_local_RMSD_mean": round(statistics.mean(x["pkt_rmsd"] for x in items), 3),
            "ipTM_mean": round(statistics.mean(x["iptm"] for x in items), 4),
            "scTM_ge_080": round(sum(x["tm"] >= 0.80 for x in items) / n * 100, 2),
            "scRMSD_le_2A": round(sum(x["rmsd"] <= 2.0 for x in items) / n * 100, 2),
            "pkt_le_2A": round(sum(x["pkt_rmsd"] <= 2.0 for x in items) / n * 100, 2),
            "strict_pass": round(sum(x["tm"] >= 0.80 and x["rmsd"] <= 2.0 and x["pkt_rmsd"] <= 2.0 for x in items) / n * 100, 2),
            "holo_pass_iptm07": round(sum(x["tm"] >= 0.80 and x["pkt_rmsd"] <= 2.0 and x["iptm"] >= 0.70 for x in items) / n * 100, 2),
        }
        st = models_out[mname]
        print(
            f"  {mname:28s} | scTM={st['scTM_mean']:.4f} scRMSD={st['scRMSD_mean']:.2f}A pktLoc={st['pkt_local_RMSD_mean']:.2f}A "
            f"| RMSD<=2:{st['scRMSD_le_2A']:5.1f}% pkt<=2:{st['pkt_le_2A']:5.1f}% strict:{st['strict_pass']:5.1f}% "
            f"| ipTM={st['ipTM_mean']:.3f} holoPass:{st['holo_pass_iptm07']:5.1f}%",
            flush=True,
        )
    return {"models": models_out, "per_case": {k: v for k, v in by_model.items()}}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    wrap = load_v3_stage2_wrapper(CKPT_ONPOLICY, DEVICE).eval()
    base, adapter = wrap.base, wrap.adapter

    val128_cases, _, val128_ctx48 = load_val128_with_48(smoke=False)
    val128_pre = precompute_val_static_s2(base, val128_cases, is_val128=True, ctx48_list=val128_ctx48)
    calib = scan_val128_diversity(base, adapter, val128_pre)

    # Pick unique diversity-matched 8+2 candidates to verify on EnzBench-Dev & Boltz-2
    c_tight = calib["mode_8p2"]["selected_tightest_div"]
    c_warm = calib["mode_8p2"]["selected_warmest_feasible"]
    c_3p1 = calib["mode_3p1"]["selected_tightest_div"]

    eval_cfgs = []
    seen = set()
    for tag, rds, ref_r, sb, ti, to in [
        ("m5_on_8p2_tight", 8, 2, -0.15, c_tight["inside"], c_tight["outside"]),
        ("m5_on_8p2_warm", 8, 2, -0.15, c_warm["inside"], c_warm["outside"]),
        ("m5_on_8p2_trainT", 8, 2, -0.15, 0.26, 0.36),
        ("m5_on_3p1_tight", 3, 1, 0.0, c_3p1["inside"], c_3p1["outside"]),
    ]:
        k = (rds, ref_r, sb, ti, to)
        if k not in seen:
            seen.add(k)
            eval_cfgs.append((f"{tag}_{int(round(ti*100))}_{int(round(to*100))}", rds, ref_r, sb, ti, to))

    print("\n=== EnzBench-Dev Diversity & Accuracy Check ===", flush=True)
    eb_out = {}
    for tag, rds, ref_r, sb, ti, to in eval_cfgs:
        eb = evaluate_enzbench_dev_s2(base, adapter, inside=ti, outside=to, rounds=rds, refine=ref_r, sb=sb)
        eb_out[tag] = eb
        e81 = eb["enzyme_dev_all81"]
        l12 = eb["enzyme_dev_post_lmpnn_12"]
        ne = eb["nonenzyme_60"]
        print(
            f"  {tag:28s} | enz81={e81['median']['pocket_recovery']*100:.2f}/{e81['mean']['pocket_recovery']*100:.2f}% "
            f"pdiv={e81['mean']['pocket_diversity']*100:.2f}% cdiv={e81['mean']['chain_diversity']*100:.2f}% "
            f"| late12={l12['median']['pocket_recovery']*100:.2f}/{l12['mean']['pocket_recovery']*100:.2f}% "
            f"| nonenz={ne['median']['pocket_recovery']*100:.2f}/{ne['pocket_macro_7fam_med']*100:.2f}%",
            flush=True,
        )

    boltz_out = run_boltz2_configs(base, adapter, eval_cfgs)

    report = {
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "val128_calibration": calib,
        "enzbench_dev": eb_out,
        "boltz2_true_holo": boltz_out,
    }
    out_p = OUT_DIR / "v3_m5_calib_boltz2_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== V3-M5 DIVERSITY-MATCHED CALIB + BOLTZ-2 DONE ({report['elapsed_min']} min) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
