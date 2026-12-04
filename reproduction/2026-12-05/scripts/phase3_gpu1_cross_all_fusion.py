#!/usr/bin/env python3
"""Phase 3 Part B (GPU 1, mlip): Unified 4-Judge Evo+Stability + OrbMol+ALPB Cross-Target Audit for ALL Fusion Models!"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path[:0] = [
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
    "/data_raid2/lyzhao/v23_orbqm_5mod_20261205",
]

import score_orbqm_alpb_250 as qm
from train_v23_evorl_online_modeb import OnlineModeBScorer

AA = "ACDEFGHIKLMNPQRSTVWY"
A2I = {a: i for i, a in enumerate(AA)}
DEVICE = torch.device("cuda:0")

CROSS_DIR = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/cross_audit_valv3")
CACHE_DIR = CROSS_DIR / "cache_25"
OUT_DIR = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/unified_eval_all")
WORK_ALPB = OUT_DIR / "work_alpb"


def main():
    t0 = time.monotonic()
    WORK_ALPB.mkdir(parents=True, exist_ok=True)
    panel_25 = [json.loads(ln) for ln in (CROSS_DIR / "panel_25.jsonl").read_text().splitlines() if ln.strip()]
    all_designs = json.loads((OUT_DIR / "all_designs_25x4.json").read_text())
    model_names = list(all_designs.keys())

    # 1. Unified 4-Judge Evo + Stability Audit (all models stacked together for IDENTICAL K=4 mask folds -> zero MC noise!)
    scorer = OnlineModeBScorer(DEVICE)
    per_model = {m: defaultdict(list) for m in model_names}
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

        with np.load(CACHE_DIR / f"{key}.npz") as z:
            vg_tab = z["vespag_v2"].astype(np.float32)
            th_tab = z["thermompnn25"].astype(np.float32)
            prosst_ss = z["prosst_ss"]
            esm3_st = z["esm3_st"]

        # Score in batches of 16 to stay ultra-light on VRAM while sharing the exact K=4 mask folds
        rng_np = np.random.default_rng(20261205 + idx_e)
        # Re-seed identically per model chunk so every model gets the exact same K=4 folds!
        for m in model_names:
            seqs = all_designs[m][key]
            arr = np.array([[A2I[c] for c in s] for s in seqs], dtype=np.int64)
            cands_t = torch.from_numpy(arr).long().to(DEVICE)
            pr_m, e3_m = scorer.score_group_online(cands_t, prosst_ss, esm3_st, pkt_bool, np.random.default_rng(20261205 + idx_e))
            vg_vals, th_sum_vals, pkt_rec_vals = [], [], []
            for row in arr:
                vg_vals.append(float((vg_tab[pos_arange, row] * pos_w).sum()))
                mut = np.where(row != wt_np)[0]
                th_sum_vals.append(float(th_tab[mut, row[mut]].sum()) if len(mut) > 0 else 0.0)
                pkt_rec_vals.append(float((row[pkt_bool] == wt_np[pkt_bool]).mean()))
            per_model[m]["vespag_w"].append(statistics.mean(vg_vals))
            per_model[m]["prosst_3d"].append(float(pr_m.mean()))
            per_model[m]["esm3_3d"].append(float(e3_m.mean()))
            per_model[m]["thermo_sum_nddg"].append(statistics.mean(th_sum_vals))
            per_model[m]["pkt_rec_pct"].append(statistics.mean(pkt_rec_vals) * 100.0)

    del scorer
    torch.cuda.empty_cache()

    evo_sum = {"n_enzymes": len(panel_25), "models": {}}
    print("\n================ UNIFIED 4-JUDGE EVO + STABILITY LEADERBOARD (val_v3 25) ================")
    for m in model_names:
        d = per_model[m]
        st = {k: round(statistics.mean(v), 4) for k, v in d.items()}
        for metric in ("vespag_w", "prosst_3d", "esm3_3d", "thermo_sum_nddg"):
            wins = sum(a > b for a, b in zip(d[metric], per_model["v23_base"][metric]))
            st[f"{metric}_win_pct"] = round(wins / len(panel_25) * 100, 1)
        evo_sum["models"][m] = st
        print(
            f"  {m:20s} | pktRec={st['pkt_rec_pct']:5.2f}% | "
            f"VespaG={st['vespag_w']:+.4f} ({st['vespag_w_win_pct']:4.1f}%) | "
            f"ProSST={st['prosst_3d']:+.4f} ({st['prosst_3d_win_pct']:4.1f}%) | "
            f"ESM3={st['esm3_3d']:+.4f} ({st['esm3_3d_win_pct']:4.1f}%) | "
            f"ThSum={st['thermo_sum_nddg']:+6.2f} ({st['thermo_sum_nddg_win_pct']:4.1f}%)"
        )
    (OUT_DIR / "all_models_evo4_valv3.json").write_text(json.dumps(evo_sum, indent=2) + "\n", encoding="utf-8")

    # 2. Unified OrbMol + ALPB Quantum Binding Audit (resumable by unique_key!)
    qm.WORK_ROOT = WORK_ALPB
    new_jobs = [json.loads(ln) for ln in (OUT_DIR / "all_pack_jobs.jsonl").read_text().splitlines() if ln.strip()]
    cpu_cache_jsonl = OUT_DIR / "all_models_cpu_alpb_cache.jsonl"
    done_cpu = {}
    if cpu_cache_jsonl.is_file():
        for ln in cpu_cache_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_cpu[r["unique_key"]] = r
    todo_jobs = [j for j in new_jobs if j["unique_key"] not in done_cpu]
    print(f"[AllFusion CPU ALPB] total={len(new_jobs)}, cached={len(done_cpu)}, todo={len(todo_jobs)}", flush=True)
    if todo_jobs:
        with cpu_cache_jsonl.open("a", encoding="utf-8") as fout:
            with ProcessPoolExecutor(max_workers=12) as ex:
                futs = [ex.submit(qm.cpu_worker_one, j) for j in todo_jobs]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done_cpu[rec["unique_key"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if idx % 100 == 0 or idx == len(todo_jobs):
                        ok_n = sum(1 for r in done_cpu.values() if r.get("alpb_ok"))
                        print(f"  [AllFusion CPU ALPB {len(done_cpu)}/{len(new_jobs)}] alpb_ok={ok_n} ({time.monotonic()-t0:.1f}s)", flush=True)
    cpu_recs = [done_cpu[j["unique_key"]] for j in new_jobs if j["unique_key"] in done_cpu]

    from ase.io import read as ase_read
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    orbff, adapter = pretrained.orb_v3_conservative_omol(
        weights_path=qm.ORB_CKPT, device="cuda:0", precision="float32-high",
    )
    calc = ORBCalculator(orbff, atoms_adapter=adapter, device="cuda:0")

    def eval_xyz(xyz_p: str, chrg: int, uhf: int) -> float:
        atoms = ase_read(xyz_p)
        atoms.info["charge"] = int(chrg)
        atoms.info["spin"] = int(uhf) + 1
        atoms.calc = calc
        return float(atoms.get_potential_energy())

    for rec in cpu_recs:
        if not rec.get("prep_ok") or not rec.get("alpb_ok"):
            rec["qc_pass"] = False
            continue
        try:
            e_cpx = eval_xyz(rec["cpx_xyz"], rec["q_cpx"], rec["uhf_cpx"])
            e_A = eval_xyz(rec["partA_xyz"], rec["q_A"], rec["uhf_A"])
            e_B = eval_xyz(rec["partB_xyz"], rec["q_B"], rec["uhf_B"])
            de_vac = (e_cpx - e_A - e_B) * qm.EV_TO_KCAL
            dg_aq = de_vac + float(rec["ddG_solv_alpb"])
            lo, hi = qm.qc_window(rec["q_B"])
            rec["dE_orbmol_vac"] = round(de_vac, 3)
            rec["dG_orbmol_alpb"] = round(dg_aq, 3)
            rec["qc_pass"] = bool((lo <= dg_aq <= hi) and (rec.get("min_heavy_dist", 0.0) >= 0.90))
        except Exception as exc:
            rec["qc_pass"] = False
            rec["orbmol_err"] = str(exc)[:120]

    base_qm_recs = [json.loads(ln) for ln in (CROSS_DIR / "orbqm_valv3_150.jsonl").read_text().splitlines() if ln.strip()]
    all_qm_recs = base_qm_recs + cpu_recs
    (OUT_DIR / "all_models_orbqm_raw.jsonl").write_text("\n".join(json.dumps(r) for r in all_qm_recs) + "\n", encoding="utf-8")

    by_mk = defaultdict(list)
    qc_by_m = defaultdict(lambda: [0, 0])
    for r in all_qm_recs:
        qc_by_m[r["model"]][1] += 1
        if r.get("qc_pass"):
            qc_by_m[r["model"]][0] += 1
            by_mk[(r["model"], r["key"])].append(r["dG_orbmol_alpb"])

    orb_sum = {"models": {}}
    print("\n================ UNIFIED ORBMOL+ALPB QUANTUM LEADERBOARD (val_v3 25) ================")
    for m in model_names:
        # Pair each model against v23_base on their common QC-passed enzymes
        common = sorted(set(k for (mm, k) in by_mk if mm == m) & set(k for (mm, k) in by_mk if mm == "v23_base"))
        vals = [statistics.mean(by_mk[(m, k)]) for k in common]
        bvals = [statistics.mean(by_mk[("v23_base", k)]) for k in common]
        wins = sum(v < b for v, b in zip(vals, bvals))
        delta = [v - b for v, b in zip(vals, bvals)]
        p, tot = qc_by_m[m]
        st = {
            "qc_pass": f"{p}/{tot}",
            "n_paired_enzymes": len(common),
            "dG_median_kcal": round(statistics.median(vals), 2) if vals else None,
            "dG_mean_kcal": round(statistics.mean(vals), 2) if vals else None,
            "delta_vs_base_med_kcal": round(statistics.median(delta), 2) if delta else None,
            "win_rate_vs_base_pct": round(wins / max(len(common), 1) * 100, 1),
        }
        orb_sum["models"][m] = st
        print(
            f"  {m:20s} | QC={st['qc_pass']:6s} (n={st['n_paired_enzymes']:2d}) | "
            f"dG_med={st['dG_median_kcal']:7.2f} | d_vs_base_med={st['delta_vs_base_med_kcal']:+6.2f} | "
            f"win_vs_base={st['win_rate_vs_base_pct']:5.1f}%"
        )
    (OUT_DIR / "all_models_orbqm_valv3.json").write_text(json.dumps(orb_sum, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Phase 3 Part B in {time.monotonic()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
