#!/usr/bin/env python3
"""Unified EnzBench-Dev 5-Judge Cross-Domain Audit (Evo + Stability + OrbMol+ALPB Quantum).

Evaluates 5 systems (Official LigandMPNN AR, V3 Stage 2, and V3-M5 across warm_8p2 / co_8p2 / strict_3p1)
on a deterministic 5-modality stratified 25-enzyme panel (5 per modality) drawn strictly from
the 62 Protenix-Mini-ISM WT-foldable EnzBench-Dev enzymes (reusing exact Stage A sequences).

Judges:
  1. VespaG v2 (weighted pocket 2x + chain 1x)
  2. ProSST-2048 3D (online masked 3D structural log-likelihood)
  3. ESM3-open 1.4B 3D (online masked 3D structural log-likelihood)
  4. ThermoMPNN-2025-ens3 (mutated-site sum(-ddG))
  5. OrbMol v3 + GFN2-ALPB quantum binding free energy (dG_bind, kcal/mol, K=2)

Writes strictly under `--out-dir` (never modifies external directories or sealed EnzBench-Blind).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np
import torch

AA = "ACDEFGHIKLMNPQRSTVWY"
A2I = {a: i for i, a in enumerate(AA)}
MODALITIES = ("organic_small_mol", "catalytic_metal", "covalent", "multi_ligand", "short_peptide")
DEFAULT_MODELS = ("official_ar", "v3_stage2_8p2", "v3_m5_warm_8p2", "v3_m5_co_8p2", "v3_m5_strict_3p1")


def build_stratified_panel_25(
    panel_path: Path,
    refs_path: Path,
    ism_wt_summary: Path,
    sc_npz_dir: Path,
) -> list[dict]:
    """Select deterministic 5-per-modality (25 total) EnzBench-Dev enzymes and write clean single-chain NPZs."""
    sc_npz_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in panel_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    enz = [r for r in rows if r["group"] == "enzyme_dev"]
    refs = {
        r["key"]: r
        for r in (json.loads(ln) for ln in refs_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    wt = json.loads(ism_wt_summary.read_text(encoding="utf-8"))
    foldable = {x["key"] for x in wt["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80}

    by_mod: dict[str, list[tuple[int, int, str, dict, dict, np.ndarray]]] = defaultdict(list)
    for r in enz:
        key = r["key"]
        if key not in foldable:
            continue
        rec = dict(np.load(r["e18_input_path"], allow_pickle=False))
        mp = json.loads(Path(r["alignment_path"]).read_text(encoding="utf-8"))
        cl = mp["input_chain_order"].index(mp["target_chain"])
        ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
        L = int(len(ch_idx))
        if L > 450:
            continue
        Y = np.asarray(rec["Y"], dtype=np.float32)
        if "Y_m" in rec:
            Y = Y[np.asarray(rec["Y_m"], dtype=np.float32) > 0.5]
        if len(Y) == 0:
            continue
        n_chains = len(set(int(c) for c in rec["chain_labels"]))
        is_oligo = 0 if n_chains == 1 else 1
        by_mod[r["modality"]].append((is_oligo, L, key, r, rec, ch_idx))

    panel_25 = []
    for mod in MODALITIES:
        cands = sorted(by_mod[mod], key=lambda t: (t[0], t[2]))[:5]
        if len(cands) < 5:
            raise RuntimeError(f"Modality {mod} only has {len(cands)} candidates (<5)")
        for is_oligo, L, key, r, rec, ch_idx in cands:
            ref = refs[key]
            seq = ref["native_sequence"]
            pkt_0 = sorted(set(int(p) for p in ref["pocket_positions"] if 0 <= int(p) < L))
            pkt_1 = [p + 1 for p in pkt_0]
            X_ch = np.asarray(rec["X"], dtype=np.float32)[ch_idx]
            S_ch = np.array([A2I[c] for c in seq], dtype=np.int64)
            mask_ch = np.ones(L, dtype=np.float32)
            cl_ch = np.zeros(L, dtype=np.int64)
            Y = np.asarray(rec["Y"], dtype=np.float32)
            Yt = np.asarray(rec["Y_t"], dtype=np.int64)
            if "Y_m" in rec:
                ym = np.asarray(rec["Y_m"], dtype=np.float32) > 0.5
                Y, Yt = Y[ym], Yt[ym]
            npz_out = sc_npz_dir / f"{key}.npz"
            if not npz_out.is_file():
                np.savez(
                    npz_out,
                    X=X_ch,
                    S=S_ch,
                    residue_mask=mask_ch,
                    chain_labels=cl_ch,
                    Y=Y,
                    Y_t=Yt,
                )
            panel_25.append(
                {
                    "key": key,
                    "modality": mod,
                    "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)),
                    "is_monomer": bool(is_oligo == 0),
                    "length": L,
                    "npz_path": str(npz_out),
                    "sequence": seq,
                    "pkt_0": pkt_0,
                    "fixed_pocket_res_1based": pkt_1,
                }
            )
    return panel_25


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seq-dir", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--ism-wt-summary", type=Path, required=True)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--evo-k", type=int, default=4)
    ap.add_argument("--qm-k", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    cache_dir = out_dir / "cache_25"
    pack_dir = out_dir / "packed_pdbs"
    work_alpb = out_dir / "work_alpb"
    for d in (tmp_dir, cache_dir, pack_dir, work_alpb):
        d.mkdir(parents=True, exist_ok=True)

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]

    # Step 1: Build stratified 25-enzyme EnzBench-Dev panel
    panel_25 = build_stratified_panel_25(args.panel, args.references, args.ism_wt_summary, out_dir / "single_chain_npz")
    (out_dir / "panel_25.jsonl").write_text(
        "\n".join(json.dumps(it) for it in panel_25) + "\n", encoding="utf-8"
    )
    print(f"[Step 1] Built stratified 25-enzyme EnzBench-Dev panel (monomers={sum(x['is_monomer'] for x in panel_25)}/25)", flush=True)

    # Load exact Stage-A sequences for all selected models
    designs_by_model: dict[str, dict[str, list[str]]] = {}
    for m in model_names:
        sdata = json.loads((args.seq_dir / f"{m}.json").read_text(encoding="utf-8"))
        designs_by_model[m] = {e["key"]: e["sequences"] for e in sdata["entries"] if e["group"] == "enzyme_dev"}

    # Step 2: Precompute VespaG v2, ThermoMPNN-2025, ESM3-3D, ProSST-2048 3D caches strictly under out_dir
    sys.path[:0] = [
        "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
        "/data_raid2/lyzhao/v23_orbqm_5mod_20261205",
    ]
    import precompute_evorl_600_5mod as pre
    from train_v23_evorl_online_modeb import OnlineModeBScorer

    pre.CACHE_DIR = cache_dir
    orig_td = tempfile.TemporaryDirectory

    def _safe_td(*a, **kw):
        kw["dir"] = str(tmp_dir)
        return orig_td(*a, **kw)

    pre.tempfile.TemporaryDirectory = _safe_td

    print("[Step 2] Precomputing 4-judge tables (VespaG v2, ThermoMPNN-2025, ESM3-3D, ProSST-3D) ...", flush=True)
    pre.precompute_vespag(panel_25)
    pre.precompute_thermompnn25(panel_25)
    pre.precompute_esm3_struct(panel_25)
    pre.precompute_prosst_struct(panel_25)

    # Step 3: Score all models with IDENTICAL K=4 mask folds per enzyme
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    scorer = OnlineModeBScorer(device)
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

        with np.load(cache_dir / f"{key}.npz") as z:
            vg_tab = z["vespag_v2"].astype(np.float32)
            th_tab = z["thermompnn25"].astype(np.float32)
            prosst_ss = z["prosst_ss"]
            esm3_st = z["esm3_st"]

        for m in model_names:
            seqs = designs_by_model[m][key][: args.evo_k]
            arr = np.array([[A2I[c] for c in s] for s in seqs], dtype=np.int64)
            cands_t = torch.from_numpy(arr).long().to(device)
            pr_m, e3_m = scorer.score_group_online(
                cands_t, prosst_ss, esm3_st, pkt_bool, np.random.default_rng(20261207 + idx_e)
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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    evo_sum = {"n_enzymes": len(panel_25), "k_per_enzyme": args.evo_k, "models": {}}
    print("\n================ 4-JUDGE EVO + STABILITY (EnzBench-Dev 25) ================", flush=True)
    for m in model_names:
        d = per_model[m]
        st = {k: round(statistics.mean(v), 4) for k, v in d.items()}
        for ref_tag, ref_name in [("vs_ar", "official_ar"), ("vs_stage2", "v3_stage2_8p2")]:
            if ref_name in per_model:
                for metric in ("vespag_w", "prosst_3d", "esm3_3d", "thermo_sum_nddg"):
                    wins = sum(a > b for a, b in zip(d[metric], per_model[ref_name][metric]))
                    st[f"{metric}_win_{ref_tag}"] = round(wins / len(panel_25) * 100.0, 1)
        evo_sum["models"][m] = st
        print(
            f"  {m:18s} | pktRec={st['pkt_rec_pct']:5.2f}% | "
            f"VG={st['vespag_w']:+.4f} (AR:{st.get('vespag_w_win_vs_ar',0):4.1f}% S2:{st.get('vespag_w_win_vs_stage2',0):4.1f}%) | "
            f"ProSST={st['prosst_3d']:+.4f} (AR:{st.get('prosst_3d_win_vs_ar',0):4.1f}% S2:{st.get('prosst_3d_win_vs_stage2',0):4.1f}%) | "
            f"ESM3={st['esm3_3d']:+.4f} (AR:{st.get('esm3_3d_win_vs_ar',0):4.1f}% S2:{st.get('esm3_3d_win_vs_stage2',0):4.1f}%) | "
            f"Th={st['thermo_sum_nddg']:+6.2f} (AR:{st.get('thermo_sum_nddg_win_vs_ar',0):4.1f}% S2:{st.get('thermo_sum_nddg_win_vs_stage2',0):4.1f}%)",
            flush=True,
        )
    (out_dir / "evo4_enzbench_dev_25.json").write_text(json.dumps(evo_sum, indent=2) + "\n", encoding="utf-8")

    # Step 4: Side-chain packing for OrbMol + GFN2-ALPB (K=2)
    import sample_pack_250_5mod as sp

    sp.PACK_DIR = pack_dir
    jobs = []
    need_pack = []
    for it in panel_25:
        key = it["key"]
        for m in model_names:
            for ci, seq in enumerate(designs_by_model[m][key][: args.qm_k]):
                ukey = f"{m}__{key}__c{ci}"
                out_pdb = pack_dir / f"{ukey}.pdb"
                j = {
                    "unique_key": ukey,
                    "model": m,
                    "key": key,
                    "modality": it["modality"],
                    "packed_pdb": str(out_pdb),
                    "fixed_pocket_res_1based": it["fixed_pocket_res_1based"],
                    "candidate_idx": ci,
                    "sequence": seq,
                }
                jobs.append(j)
                if not out_pdb.is_file():
                    need_pack.append((it, j, out_pdb))

    if need_pack:
        print(f"\n[Step 4] Side-chain packing {len(need_pack)}/{len(jobs)} complexes ...", flush=True)
        model_sc = sp.load_sc_packer()
        rec_cache = {it["key"]: dict(np.load(it["npz_path"], allow_pickle=False)) for it in panel_25}
        for idx_p, (it, j, out_pdb) in enumerate(need_pack, 1):
            s_np = np.array([A2I[c] for c in j["sequence"]], dtype=np.int64)
            sp.pack_one(model_sc, rec_cache[it["key"]], torch.from_numpy(s_np).long(), sp.PACK_SEED, out_pdb)
            if idx_p % 50 == 0 or idx_p == len(need_pack):
                print(f"  [pack] {idx_p}/{len(need_pack)} ({time.monotonic()-t0:.1f}s)", flush=True)
        del model_sc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out_dir / "pack_jobs.jsonl").write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")

    # Step 5: CPU GFN2-ALPB solvation + GPU OrbMol v3 conservative forcefield
    import score_orbqm_alpb_250 as qm

    qm.WORK_ROOT = work_alpb
    cpu_cache = out_dir / "cpu_alpb_cache.jsonl"
    done_cpu = {}
    if cpu_cache.is_file():
        for ln in cpu_cache.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_cpu[r["unique_key"]] = r
    todo = [j for j in jobs if j["unique_key"] not in done_cpu]
    print(f"\n[Step 5a] CPU GFN2-ALPB: total={len(jobs)}, cached={len(done_cpu)}, todo={len(todo)}", flush=True)
    if todo:
        with cpu_cache.open("a", encoding="utf-8") as fout:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(qm.cpu_worker_one, j) for j in todo]
                for idx_c, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done_cpu[rec["unique_key"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if idx_c % 25 == 0 or idx_c == len(todo):
                        print(f"  [CPU ALPB {len(done_cpu)}/{len(jobs)}] ({time.monotonic()-t0:.1f}s)", flush=True)

    cpu_recs = [done_cpu[j["unique_key"]] for j in jobs if j["unique_key"] in done_cpu]

    print("\n[Step 5b] GPU OrbMol v3 Conservative Forcefield ...", flush=True)
    from ase.io import read as ase_read
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    orbff, adapter = pretrained.orb_v3_conservative_omol(
        weights_path=qm.ORB_CKPT,
        device="cuda:0",
        precision="float32-high",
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

    qm_sum = {"n_enzymes": len(panel_25), "k_per_enzyme": args.qm_k, "models": {}}
    print("\n================ ORBMOL + ALPB QUANTUM AUDIT (EnzBench-Dev 25 x 2) ================", flush=True)
    for m in model_names:
        vals = [v for lst in by_model_key[m].values() for v in lst]
        entry = {
            "qc_pass": qc_counts[m],
            "total": tot_counts[m],
            "median_dG_kcal": round(statistics.median(vals), 3) if vals else None,
            "mean_dG_kcal": round(statistics.mean(vals), 3) if vals else None,
        }
        for ref_tag, ref_name in [("vs_ar", "official_ar"), ("vs_stage2", "v3_stage2_8p2")]:
            if ref_name in by_model_key:
                common_k = sorted(set(by_model_key[m]) & set(by_model_key[ref_name]))
                wins = sum(statistics.mean(by_model_key[m][k]) < statistics.mean(by_model_key[ref_name][k]) for k in common_k)
                entry[f"n_common_{ref_tag}"] = len(common_k)
                entry[f"win_pct_{ref_tag}"] = round(wins / max(len(common_k), 1) * 100.0, 1)
        qm_sum["models"][m] = entry
        print(
            f"  {m:18s} | QC={entry['qc_pass']}/{entry['total']} | med dG={entry['median_dG_kcal']} kcal/mol "
            f"| win_AR={entry.get('win_pct_vs_ar')}% (n={entry.get('n_common_vs_ar')}) "
            f"| win_S2={entry.get('win_pct_vs_stage2')}% (n={entry.get('n_common_vs_stage2')})",
            flush=True,
        )

    final_report = {
        "benchmark": "EnzBench-Dev 5-Judge Cross-Domain Audit (25 stratified enzymes: 5 per modality)",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "panel_keys": [x["key"] for x in panel_25],
        "panel_modalities": {mod: [x["key"] for x in panel_25 if x["modality"] == mod] for mod in MODALITIES},
        "evo4": evo_sum,
        "orbmol_alpb": qm_sum,
    }
    out_report = out_dir / "enzbench_dev_5judge_report.json"
    out_report.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE EnzBench-Dev 5-Judge Audit in {final_report['elapsed_s']}s -> {out_report}", flush=True)


if __name__ == "__main__":
    main()
