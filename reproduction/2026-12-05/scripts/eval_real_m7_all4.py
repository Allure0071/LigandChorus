#!/usr/bin/env python3
"""Evaluate REAL M7 (Online Physics-in-the-Loop Evo+OrbQM GRPO) on ALL 4 AXES (GPU 0, RTX 5090):
  1. EnzBench-Dev (3+1 & 8+2) + val_v3 (294) -> overwrites m7_online_evoqm in all_models_enzbench_valv3.json
  2. 25-enzyme val_v3 4-Judge Evo+Stability + OrbMol+ALPB -> updates all_models_evo4_valv3.json & all_models_orbqm_valv3.json
  3. 14-enzyme (n=28) True-Holo Boltz-2 3D audit -> writes m7_boltz2_summary.json (merged with all-fusion Boltz-2 JSON!)
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
np.int = int
np.float = float
import torch

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/lyzhao/projects/LigandChorus/reproduction/2026-11-27/scripts",
    "/data_raid2/yxhuang/ligandmpnn_official",
    "/data_raid2/lyzhao/v23_posttrain_comparison_20261205",
    "/data_raid2/lyzhao/v23_orbqm_5mod_20261205",
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
]

from eval_both_posttrain_suite import SCHEDULES, eval_enzbench, eval_val_v3, load_model
from eval_boltz2_holo_scaled import (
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
from sample_pack_250_5mod import load_sc_packer, pack_one
import score_orbqm_alpb_250 as qm
from train_v23_evorl_online_modeb import OnlineModeBScorer

DEVICE = torch.device("cuda:0")
A2I = {a: i for i, a in enumerate(AA)}
FUSION_ROOT = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205")
M7_CKPT = FUSION_ROOT / "m7_online_evoqm_grpo/last.pt"
OUT_DIR = FUSION_ROOT / "unified_eval_all"
CROSS_DIR = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/cross_audit_valv3")
BASE_BOLTZ = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/boltz2_holo_scaled/boltz2_holo_scaled_summary.json")


def main():
    t0 = time.monotonic()
    name = "m7_online_evoqm"
    model = load_model(M7_CKPT)

    # 1. EnzBench-Dev (3+1 & 8+2) + val_v3 (294)
    res = {"ckpt": str(M7_CKPT), "enzbench_dev": {}, "val_v3": {}}
    for sname, sched in SCHEDULES:
        eb = eval_enzbench(model, sched)
        res["enzbench_dev"][sname] = eb
        print(
            f"  [REAL M7 EnzBench-Dev {sname}] enz81={eb['enz81_pkt_med']}/{eb['enz81_pkt_mean']}% "
            f"late12={eb['late12_pkt_mean']}% nonenz={eb['nonenz60_7fam_macro']}% "
            f"metal={eb['by_modality_pkt_mean'].get('catalytic_metal')}% cov={eb['by_modality_pkt_mean'].get('covalent')}% div={eb['enz81_pkt_div']}%",
            flush=True,
        )
    v3 = eval_val_v3(model, SCHEDULES[1][1])
    res["val_v3"]["8p2_prec"] = v3
    print(f"  [REAL M7 val_v3 8p2_prec] pkt={v3['pkt_mean']}% full={v3['full_mean']}% novel={v3['by_subset_pkt'].get('val_v3_novel_fam')}%", flush=True)

    eb_path = OUT_DIR / "all_models_enzbench_valv3.json"
    rep = json.loads(eb_path.read_text(encoding="utf-8"))
    rep["models"][name] = res
    eb_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    # 2. Generate K=4 designs on 25 val_v3 enzymes + pack K=2 for OrbMol+ALPB
    panel_25 = [json.loads(ln) for ln in (CROSS_DIR / "panel_25.jsonl").read_text().splitlines() if ln.strip()]
    model_sc = load_sc_packer()
    pack_dir = OUT_DIR / "packed_pdbs_m7_real"
    pack_dir.mkdir(parents=True, exist_ok=True)
    m7_designs = {}
    m7_pack_jobs = []
    with torch.inference_mode():
        for idx_p, it in enumerate(panel_25):
            rec = load_record(Path(it["npz_path"]))
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
            valid = feat["mask"].bool() & feat["chain_mask"].bool()
            enc = model.encode(feat)
            toks = model.sample_v2(
                enc, feat["mask"], valid,
                samples=4, inside=0.31, outside=0.46,
                rounds=8, refine_rounds=2, remask_frac=0.2, shell_bonus=-0.15,
                seed=20261205 + idx_p,
            ).clamp(0, 19).cpu().numpy()
            m7_designs[it["key"]] = ["".join(AA[int(x)] for x in row_t) for row_t in toks]
            for ci in range(2):
                ukey = f"m7real__{it['key']}__c{ci}"
                out_pdb = pack_dir / f"{ukey}.pdb"
                pack_one(model_sc, rec, torch.from_numpy(toks[ci]).long(), 42, out_pdb)
                m7_pack_jobs.append({
                    "unique_key": ukey, "model": name, "key": it["key"], "modality": it["modality"],
                    "packed_pdb": str(out_pdb), "fixed_pocket_res_1based": it["fixed_pocket_res_1based"],
                    "candidate_idx": ci, "sequence": m7_designs[it["key"]][ci],
                })

    # Also generate Boltz-2 inputs for the 14 WT-foldable True-Holo enzymes while model is loaded
    base_b = json.loads(BASE_BOLTZ.read_text(encoding="utf-8"))
    foldable_keys = base_b["wt_foldable_keys"]
    rows_by_key = {r["key"]: r for r in (json.loads(ln) for ln in VAL_V3_RESOLVED.read_text().splitlines() if ln.strip())}
    bwork = FUSION_ROOT / "boltz2_m7_real"
    des_in = bwork / "design_inputs"
    des_out = bwork / "design_out"
    des_in.mkdir(parents=True, exist_ok=True)
    des_out.mkdir(parents=True, exist_ok=True)
    meta_map = {}
    job_meta = []
    with torch.inference_mode():
        for idx_k, key in enumerate(foldable_keys):
            r = rows_by_key[key]
            rec = load_record(V3_ROOT / r["npz_relpath"])
            lig_blk, _ = infer_holo_ligand_yaml(r, rec)
            L = len(rec["S"])
            pkt_pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < L]
            meta_map[key] = {"native_ca": rec["X"][:, 1, :].astype(np.float64), "pkt_pos": pkt_pos}
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
            design = feat["mask"].bool() & feat["chain_mask"].bool()
            enc = model.encode(feat)
            toks = model.sample_v2(
                enc, feat["mask"], design,
                samples=2, inside=0.31, outside=0.46,
                rounds=8, refine_rounds=2, remask_frac=0.2, shell_bonus=-0.15,
                seed=20261205 + idx_k,
            )
            for si in range(2):
                seq = "".join(AA[int(x)] if int(x) < 20 else "A" for x in toks[si].cpu().numpy())
                jid = f"m7real__{key}__s{si}"
                write_boltz_yaml(des_in / f"{jid}.yaml", seq, lig_blk)
                job_meta.append({"jid": jid, "key": key})

    del model, model_sc
    torch.cuda.empty_cache()

    # 3. 4-Judge Evo+Stability on 25 val_v3 enzymes (compare against v23_base with exact same RNG!)
    des_path = OUT_DIR / "all_designs_25x4.json"
    all_designs = json.loads(des_path.read_text())
    all_designs[name] = m7_designs
    des_path.write_text(json.dumps(all_designs) + "\n", encoding="utf-8")

    scorer = OnlineModeBScorer(DEVICE)
    cache_dir = CROSS_DIR / "cache_25"
    per_m = {"v23_base": [], name: []}
    d_base, d_m7 = {k: [] for k in ("vespag_w", "prosst_3d", "esm3_3d", "thermo_sum_nddg", "pkt_rec_pct")}, {k: [] for k in ("vespag_w", "prosst_3d", "esm3_3d", "thermo_sum_nddg", "pkt_rec_pct")}
    for idx_e, it in enumerate(panel_25):
        key = it["key"]
        wt_np = np.array([A2I[c] for c in it["sequence"]], dtype=np.int64)
        L = len(wt_np)
        pkt_bool = np.zeros(L, dtype=bool)
        for p in it["pkt_0"]:
            if 0 <= p < L:
                pkt_bool[p] = True
        pos_arange = np.arange(L)
        pos_w = np.where(pkt_bool, 2.0, 1.0)
        pos_w = pos_w / pos_w.sum()
        with np.load(cache_dir / f"{key}.npz") as z:
            vg_tab = z["vespag_v2"].astype(np.float32)
            th_tab = z["thermompnn25"].astype(np.float32)
            prosst_ss = z["prosst_ss"]
            esm3_st = z["esm3_st"]
        for m, dd in (("v23_base", d_base), (name, d_m7)):
            arr = np.array([[A2I[c] for c in s] for s in all_designs[m][key]], dtype=np.int64)
            pr_m, e3_m = scorer.score_group_online(torch.from_numpy(arr).long().to(DEVICE), prosst_ss, esm3_st, pkt_bool, np.random.default_rng(20261205 + idx_e))
            dd["vespag_w"].append(statistics.mean(float((vg_tab[pos_arange, r] * pos_w).sum()) for r in arr))
            dd["prosst_3d"].append(float(pr_m.mean()))
            dd["esm3_3d"].append(float(e3_m.mean()))
            dd["thermo_sum_nddg"].append(statistics.mean(float(th_tab[r != wt_np, r[r != wt_np]].sum()) if (r != wt_np).any() else 0.0 for r in arr))
            dd["pkt_rec_pct"].append(statistics.mean(float((r[pkt_bool] == wt_np[pkt_bool]).mean()) for r in arr) * 100.0)
    del scorer
    torch.cuda.empty_cache()

    evo_st = {k: round(statistics.mean(v), 4) for k, v in d_m7.items()}
    for metric in ("vespag_w", "prosst_3d", "esm3_3d", "thermo_sum_nddg"):
        wins = sum(a > b for a, b in zip(d_m7[metric], d_base[metric]))
        evo_st[f"{metric}_win_pct"] = round(wins / len(panel_25) * 100, 1)
    print(f"  [REAL M7 4-Judge Evo] {evo_st}", flush=True)
    evo_path = OUT_DIR / "all_models_evo4_valv3.json"
    evo_j = json.loads(evo_path.read_text())
    evo_j["models"][name] = evo_st
    evo_path.write_text(json.dumps(evo_j, indent=2) + "\n", encoding="utf-8")

    # 4. OrbMol + ALPB on 25 val_v3 enzymes
    qm.WORK_ROOT = OUT_DIR / "work_alpb_m7real"
    qm.WORK_ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        cpu_recs = list(ex.map(qm.cpu_worker_one, m7_pack_jobs))
    from ase.io import read as ase_read
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    orbff, adapter = pretrained.orb_v3_conservative_omol(weights_path=qm.ORB_CKPT, device="cuda:0", precision="float32-high")
    calc = ORBCalculator(orbff, atoms_adapter=adapter, device="cuda:0")
    for rec in cpu_recs:
        if not rec.get("prep_ok") or not rec.get("alpb_ok"):
            rec["qc_pass"] = False
            continue
        def _ev(p, q, u):
            a = ase_read(p); a.info["charge"] = int(q); a.info["spin"] = int(u) + 1; a.calc = calc
            return float(a.get_potential_energy())
        de_vac = (_ev(rec["cpx_xyz"], rec["q_cpx"], rec["uhf_cpx"]) - _ev(rec["partA_xyz"], rec["q_A"], rec["uhf_A"]) - _ev(rec["partB_xyz"], rec["q_B"], rec["uhf_B"])) * qm.EV_TO_KCAL
        dg_aq = de_vac + float(rec["ddG_solv_alpb"])
        lo, hi = qm.qc_window(rec["q_B"])
        rec["dG_orbmol_alpb"] = round(dg_aq, 3)
        rec["qc_pass"] = bool((lo <= dg_aq <= hi) and (rec.get("min_heavy_dist", 0.0) >= 0.90))
    del calc, orbff, adapter
    torch.cuda.empty_cache()

    base_qm = [json.loads(ln) for ln in (CROSS_DIR / "orbqm_valv3_150.jsonl").read_text().splitlines() if ln.strip() and json.loads(ln)["model"] == "v23_base"]
    by_b, by_m = {}, {}
    for r in base_qm:
        if r.get("qc_pass"):
            by_b.setdefault(r["key"], []).append(r["dG_orbmol_alpb"])
    p_ok = 0
    for r in cpu_recs:
        if r.get("qc_pass"):
            p_ok += 1
            by_m.setdefault(r["key"], []).append(r["dG_orbmol_alpb"])
    common = sorted(set(by_b) & set(by_m))
    vals = [statistics.mean(by_m[k]) for k in common]
    bvals = [statistics.mean(by_b[k]) for k in common]
    orb_st = {
        "qc_pass": f"{p_ok}/{len(cpu_recs)}",
        "n_paired_enzymes": len(common),
        "dG_median_kcal": round(statistics.median(vals), 2),
        "dG_mean_kcal": round(statistics.mean(vals), 2),
        "delta_vs_base_med_kcal": round(statistics.median(v - b for v, b in zip(vals, bvals)), 2),
        "win_rate_vs_base_pct": round(sum(v < b for v, b in zip(vals, bvals)) / max(len(common), 1) * 100, 1),
    }
    print(f"  [REAL M7 OrbMol+ALPB] {orb_st}", flush=True)
    orb_path = OUT_DIR / "all_models_orbqm_valv3.json"
    orb_j = json.loads(orb_path.read_text())
    orb_j["models"][name] = orb_st
    orb_path.write_text(json.dumps(orb_j, indent=2) + "\n", encoding="utf-8")

    # 5. True-Holo Boltz-2 3D Audit on the exact same 14 WT-foldable enzymes (n=28)
    print(f"[REAL M7 Boltz-2] Folding {len(job_meta)} True-Holo designs on GPU 0 ...", flush=True)
    run_boltz_dir(des_in, des_out)
    pred_root = des_out / f"boltz_results_{des_in.name}/predictions"
    items = []
    for jm in job_meta:
        tdir = pred_root / jm["jid"]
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
        items.append({"tm": tm, "rmsd": rmsd, "pkt_rmsd": pkt_rmsd, "plddt": float(conf.get("complex_plddt", 0.0)), "ptm": float(conf.get("ptm", 0.0)), "iptm": float(conf.get("iptm", 0.0))})
    n = len(items)
    b_st = {
        "n_structures": n,
        "scTM_mean": round(statistics.mean(x["tm"] for x in items), 4),
        "scRMSD_mean": round(statistics.mean(x["rmsd"] for x in items), 3),
        "pkt_local_RMSD_mean": round(statistics.mean(x["pkt_rmsd"] for x in items), 3),
        "pLDDT_mean": round(statistics.mean(x["plddt"] for x in items), 4),
        "pTM_mean": round(statistics.mean(x["ptm"] for x in items), 4),
        "ipTM_mean": round(statistics.mean(x["iptm"] for x in items), 4),
        "scTM_ge_080": round(sum(x["tm"] >= 0.80 for x in items) / n * 100, 2),
        "scRMSD_le_2A": round(sum(x["rmsd"] <= 2.0 for x in items) / n * 100, 2),
        "pkt_le_2A": round(sum(x["pkt_rmsd"] <= 2.0 for x in items) / n * 100, 2),
        "strict_pass": round(sum(x["tm"] >= 0.80 and x["rmsd"] <= 2.0 and x["pkt_rmsd"] <= 2.0 for x in items) / n * 100, 2),
        "holo_pass_iptm07": round(sum(x["tm"] >= 0.80 and x["pkt_rmsd"] <= 2.0 and x["iptm"] >= 0.70 for x in items) / n * 100, 2),
    }
    print(f"  [REAL M7 True-Holo Boltz-2] {b_st}", flush=True)
    (bwork / "m7_real_boltz2_summary.json").write_text(json.dumps(b_st, indent=2) + "\n", encoding="utf-8")
    print(f"DONE ALL-4-AXIS REAL M7 EVAL in {time.monotonic()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
