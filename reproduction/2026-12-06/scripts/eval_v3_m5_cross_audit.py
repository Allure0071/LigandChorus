#!/usr/bin/env python3
"""Cross-Target 4-Judge Evo+Stability & OrbMol+ALPB Quantum Audit on panel_25 for V3-Stage2 vs V3-Stage2-M5."""

import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    eval_dir = args.eval_dir.resolve()
    work_alpb = eval_dir / "work_alpb"
    work_alpb.mkdir(parents=True, exist_ok=True)

    panel_25 = [json.loads(ln) for ln in (CROSS_DIR / "panel_25.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    designs_v3 = json.loads((eval_dir / "designs_25x4.json").read_text(encoding="utf-8"))
    # Include v23_base & v23_m5 from Dec 5 for direct cross-generation apples-to-apples comparison!
    v23_designs_path = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/unified_eval_all/all_designs_25x4.json")
    all_designs = dict(designs_v3)
    if v23_designs_path.is_file():
        v23_d = json.loads(v23_designs_path.read_text(encoding="utf-8"))
        for k in ("v23_base", "m5_pareto_spatial"):
            if k in v23_d:
                all_designs[k] = v23_d[k]
    model_names = list(all_designs.keys())

    # 1. 4-Judge Evo + Stability Audit with IDENTICAL K=4 mask folds per enzyme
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

        for m in model_names:
            seqs = all_designs[m][key]
            arr = np.array([[A2I[c] for c in s] for s in seqs], dtype=np.int64)
            cands_t = torch.from_numpy(arr).long().to(DEVICE)
            pr_m, e3_m = scorer.score_group_online(
                cands_t, prosst_ss, esm3_st, pkt_bool, np.random.default_rng(20261205 + idx_e)
            )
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
    print("\n================ 4-JUDGE EVO + STABILITY (val_v3 25) ================", flush=True)
    for m in model_names:
        d = per_model[m]
        st = {k: round(statistics.mean(v), 4) for k, v in d.items()}
        for ref_tag, ref_name in [("vs_v3base", "v3_stage2_base"), ("vs_v23base", "v23_base")]:
            if ref_name in per_model:
                for metric in ("vespag_w", "prosst_3d", "esm3_3d", "thermo_sum_nddg"):
                    wins = sum(a > b for a, b in zip(d[metric], per_model[ref_name][metric]))
                    st[f"{metric}_win_{ref_tag}"] = round(wins / len(panel_25) * 100, 1)
        evo_sum["models"][m] = st
        print(
            f"  {m:20s} | pktRec={st['pkt_rec_pct']:5.2f}% | "
            f"VespaG={st['vespag_w']:+.4f} ({st.get('vespag_w_win_vs_v3base',0):4.1f}%) | "
            f"ProSST={st['prosst_3d']:+.4f} ({st.get('prosst_3d_win_vs_v3base',0):4.1f}%) | "
            f"ESM3={st['esm3_3d']:+.4f} ({st.get('esm3_3d_win_vs_v3base',0):4.1f}%) | "
            f"ThSum={st['thermo_sum_nddg']:+6.2f} ({st.get('thermo_sum_nddg_win_vs_v3base',0):4.1f}%)",
            flush=True,
        )
    (eval_dir / "v3_m5_evo4_valv3.json").write_text(json.dumps(evo_sum, indent=2) + "\n", encoding="utf-8")

    # 2. OrbMol + GFN2-ALPB Quantum Binding Audit
    qm.WORK_ROOT = work_alpb
    jobs = [json.loads(ln) for ln in (eval_dir / "pack_jobs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cpu_cache = eval_dir / "cpu_alpb_cache.jsonl"
    done_cpu = {}
    if cpu_cache.is_file():
        for ln in cpu_cache.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_cpu[r["unique_key"]] = r
    todo = [j for j in jobs if j["unique_key"] not in done_cpu]
    print(f"[CPU ALPB] total={len(jobs)}, cached={len(done_cpu)}, todo={len(todo)}", flush=True)
    if todo:
        with cpu_cache.open("a", encoding="utf-8") as fout:
            with ProcessPoolExecutor(max_workers=12) as ex:
                futs = [ex.submit(qm.cpu_worker_one, j) for j in todo]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done_cpu[rec["unique_key"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if idx % 25 == 0 or idx == len(todo):
                        print(f"  [CPU ALPB {len(done_cpu)}/{len(jobs)}] ({time.monotonic()-t0:.1f}s)", flush=True)

    cpu_recs = [done_cpu[j["unique_key"]] for j in jobs if j["unique_key"] in done_cpu]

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

    by_model_key = defaultdict(lambda: defaultdict(list))
    qc_counts = defaultdict(int)
    tot_counts = defaultdict(int)
    for rec in cpu_recs:
        m = rec["model"]
        tot_counts[m] += 1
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
            if rec["qc_pass"]:
                qc_counts[m] += 1
                by_model_key[m][rec["key"]].append(dg_aq)
        except Exception as exc:
            rec["qc_pass"] = False
            rec["orbmol_err"] = str(exc)[:120]

    qm_sum = {"models": {}}
    base_k = by_model_key["v3_stage2_base"]
    print("\n================ ORBMOL + ALPB QUANTUM AUDIT (val_v3 25 x 2) ================", flush=True)
    for m in ("v3_stage2_base", "v3_stage2_m5"):
        vals = [v for lst in by_model_key[m].values() for v in lst]
        common_k = sorted(set(by_model_key[m]) & set(base_k))
        wins = sum(statistics.mean(by_model_key[m][k]) < statistics.mean(base_k[k]) for k in common_k)
        qm_sum["models"][m] = {
            "qc_pass": qc_counts[m],
            "total": tot_counts[m],
            "median_dG_kcal": round(statistics.median(vals), 3) if vals else None,
            "mean_dG_kcal": round(statistics.mean(vals), 3) if vals else None,
            "n_common_vs_v3base": len(common_k),
            "win_pct_vs_v3base": round(wins / max(len(common_k), 1) * 100, 1),
        }
        print(f"  {m:20s} | QC={qc_counts[m]}/{tot_counts[m]} | med dG={qm_sum['models'][m]['median_dG_kcal']} kcal/mol | win_vs_v3base={qm_sum['models'][m]['win_pct_vs_v3base']}% (n={len(common_k)})", flush=True)

    (eval_dir / "v3_m5_orbqm_valv3.json").write_text(json.dumps(qm_sum, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Cross-Target Evo4 + OrbMol+ALPB in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
