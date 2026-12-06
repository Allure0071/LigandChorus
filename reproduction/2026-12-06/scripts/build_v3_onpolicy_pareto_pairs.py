#!/usr/bin/env python3
"""Build 100% On-Policy 5-Modality OrbMol+ALPB + Pareto-Gated Preference Pairs directly from V3 Stage 2 (50k).

Reuses the exact 250 zero-leakage Tier-1 crystal enzymes from Dec 5 (selection_audit.json / jobs_250_5mod.jsonl),
samples K=5 unique on-policy pocket candidates from locked V3 Stage 2 (50k) at calibrated 8+2 slightly warmed
(T_in=0.28, T_out=0.38, sb=-0.15), packs sidechains on GPU, scores with GFN-FF + GFN2-ALPB + OrbMol (OMol25),
and applies the exact M5 Pareto Gate (dG_gain >= 4.0, winner_dG <= -5.0, pocket_dTh_sum >= -1.5, pocket_dVg >= -0.25).

Stages:
  --stage sample  (runs in rlpt env on GPU 0)
  --stage score   (runs in mlip env on GPU 0 + 24 CPU workers)
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
np.int = int
np.float = float
import torch

os.environ["HF_HUB_OFFLINE"] = "1"

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/yxhuang/v3_two_stage_20261204",
    "/data_raid2/yxhuang/ligandmpnn_official",
    "/data_raid2/lyzhao/v23_orbqm_5mod_20261205",
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
    "/data_raid2/lyzhao/v3_m5_posttrain_20261206",
]

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict

DEVICE = torch.device("cuda:0")
A2I = {a: i for i, a in enumerate(AA)}
SOURCE_JOBS = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/jobs_250_5mod.jsonl")
STAGE2_CKPT = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage2_enzyme_spec_192d6L/stage2_last.pt")
DEFAULT_OUT = Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206/v3_onpolicy_qm")
QM_CACHE_DIR = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/qm_pair_evo_cache")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def run_sample(out_dir: Path, stage2_ckpt: Path, t_in: float, t_out: float, seed: int):
    from sample_pack_250_5mod import load_sc_packer, pack_one
    from train_v3_m5_pareto_spatial import extract_ctx48_from_rec, load_v3_stage2_wrapper

    t0 = time.monotonic()
    pack_dir = out_dir / "packed_pdbs"
    pack_dir.mkdir(parents=True, exist_ok=True)
    jobs_file = out_dir / "v3_onpolicy_jobs_250.jsonl"

    # Extract exact 250 zero-leakage enzymes (unique by key) from Dec 5 audited list
    src_rows = [json.loads(ln) for ln in SOURCE_JOBS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    enzymes = []
    seen_k = set()
    for r in src_rows:
        if r["key"] in seen_k:
            continue
        seen_k.add(r["key"])
        enzymes.append({
            "key": r["key"],
            "pdb_id": r["pdb_id"],
            "c30_id": r["c30_id"],
            "ec1": r["ec1"],
            "modality": r["modality"],
            "npz_path": r["npz_path"],
            "fixed_pocket_res_1based": r["fixed_pocket_res_1based"],
            "shell_positions": r["shell_positions"],
        })
    print(f"[V3-OnPolicy Sample] Loaded {len(enzymes)} audited zero-leakage Tier-1 enzymes | T={t_in}/{t_out}", flush=True)

    wrap = load_v3_stage2_wrapper(stage2_ckpt, DEVICE).eval()
    model_sc = load_sc_packer()

    jobs = []
    mod_counts = defaultdict(int)
    with torch.inference_mode():
        for idx, meta in enumerate(enzymes):
            rec = load_record(Path(meta["npz_path"]))
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
            feat["_ctx48"] = extract_ctx48_from_rec(rec, feat["X"], DEVICE)
            valid = feat["mask"].bool() & feat["chain_mask"].bool()
            enc = wrap.encode(feat)
            toks = wrap.sample_v2(
                enc,
                feat["mask"],
                valid,
                samples=8,
                inside=t_in,
                outside=t_out,
                rounds=8,
                refine_rounds=2,
                remask_frac=0.20,
                shell_bonus=-0.15,
                seed=seed + idx,
            )
            wt_S = feat["S"][0].cpu().numpy()
            pkt_0 = meta["shell_positions"]
            seen_sig = set()
            kept = []
            for ci in range(8):
                s_np = toks[ci].clamp(0, 19).cpu().numpy()
                sig = "".join(AA[int(s_np[p])] for p in pkt_0)
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                full_seq = "".join(AA[int(x)] for x in s_np)
                pkt_rec = float(np.mean([s_np[p] == wt_S[p] for p in pkt_0]))
                kept.append((ci, s_np, full_seq, pkt_rec))
                if len(kept) >= 5:
                    break
            if len(kept) < 3:
                continue

            enz_jobs = []
            ok = True
            for ci, s_np, full_seq, pkt_rec in kept:
                sh = sha256_str(full_seq)
                ukey = f"v3op_{meta['modality']}_{meta['key']}_c{ci}_{sh[:8]}"
                out_pdb = pack_dir / f"{ukey}.pdb"
                try:
                    if not out_pdb.is_file():
                        pack_one(model_sc, rec, torch.from_numpy(s_np).long(), 42, out_pdb)
                except Exception:
                    ok = False
                    break
                enz_jobs.append({
                    **meta,
                    "unique_key": ukey,
                    "target_id": meta["key"],
                    "packed_pdb": str(out_pdb),
                    "candidate_idx": ci,
                    "sequence": full_seq,
                    "pkt_rec": round(pkt_rec, 4),
                })
            if not ok:
                continue
            mod_counts[meta["modality"]] += 1
            jobs.extend(enz_jobs)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(enzymes):
                print(
                    f"  [Sample+Pack {idx+1}/{len(enzymes)}] packed={len(jobs)} mods={dict(mod_counts)} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    jobs_file.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    summary = {
        "n_enzymes_packed": sum(mod_counts.values()),
        "n_jobs": len(jobs),
        "per_modality": dict(mod_counts),
        "stage2_ckpt": str(stage2_ckpt),
        "schedule": {"rounds": 8, "refine": 2, "sb": -0.15, "T_in": t_in, "T_out": t_out},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "sample_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE V3-OnPolicy Sample+Pack: {summary}", flush=True)


def run_score_and_pareto(out_dir: Path, workers: int):
    import precompute_evorl_600_5mod as pre
    import score_orbqm_alpb_250 as qm

    t0 = time.perf_counter()
    jobs_file = out_dir / "v3_onpolicy_jobs_250.jsonl"
    work_root = out_dir / "work_alpb"
    work_root.mkdir(parents=True, exist_ok=True)
    qm.WORK_ROOT = work_root

    cpu_jsonl = out_dir / "v3_onpolicy_cpu_alpb.jsonl"
    final_jsonl = out_dir / "v3_onpolicy_scored.jsonl"
    raw_pairs_jsonl = out_dir / "v3_onpolicy_pairs_raw.jsonl"
    pareto_pairs_jsonl = out_dir / "v3_onpolicy_pareto_pairs.jsonl"

    jobs = [json.loads(ln) for ln in jobs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    done_cpu = {}
    if cpu_jsonl.is_file():
        for ln in cpu_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_cpu[r["unique_key"]] = r
    todo = [j for j in jobs if j["unique_key"] not in done_cpu]
    print(f"[V3-OnPolicy ALPB] total={len(jobs)}, cached={len(done_cpu)}, todo={len(todo)}, workers={workers}", flush=True)

    if todo:
        with cpu_jsonl.open("a", encoding="utf-8") as fout:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(qm.cpu_worker_one, j) for j in todo]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done_cpu[rec["unique_key"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if idx == 1 or idx % 100 == 0 or idx == len(todo):
                        ok_n = sum(1 for r in done_cpu.values() if r.get("alpb_ok"))
                        print(f"  [CPU ALPB {len(done_cpu)}/{len(jobs)}] alpb_ok={ok_n} ({time.perf_counter()-t0:.1f}s)", flush=True)

    records = sorted(done_cpu.values(), key=lambda r: r["unique_key"])

    # GPU OrbMol (OMol25)
    from ase.io import read as ase_read
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    tg = time.perf_counter()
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

    for idx, rec in enumerate(records, 1):
        if not rec.get("prep_ok") or not rec.get("alpb_ok"):
            rec["orbmol_ok"] = False
            rec["qc_pass"] = False
            continue
        try:
            e_cpx = eval_xyz(rec["cpx_xyz"], rec["q_cpx"], rec["uhf_cpx"])
            e_A = eval_xyz(rec["partA_xyz"], rec["q_A"], rec["uhf_A"])
            e_B = eval_xyz(rec["partB_xyz"], rec["q_B"], rec["uhf_B"])
            de_vac = (e_cpx - e_A - e_B) * qm.EV_TO_KCAL
            dg_aq = de_vac + float(rec["ddG_solv_alpb"])
            lo, hi = qm.qc_window(rec["q_B"])
            qc = (lo <= dg_aq <= hi) and (rec.get("min_heavy_dist", 0.0) >= 0.90)
            rec["orbmol_ok"] = True
            rec["dE_orbmol_vac"] = round(de_vac, 3)
            rec["dG_orbmol_alpb"] = round(dg_aq, 3)
            rec["qc_pass"] = bool(qc)
        except Exception as exc:
            rec["orbmol_ok"] = False
            rec["qc_pass"] = False
            rec["orbmol_err"] = str(exc)[:150]
        if idx % 200 == 0 or idx == len(records):
            qcn = sum(1 for r in records[:idx] if r.get("qc_pass"))
            print(f"  [OrbMol GPU {idx}/{len(records)}] qc_pass={qcn}/{idx} ({time.perf_counter()-tg:.1f}s)", flush=True)

    del calc, orbff, adapter
    torch.cuda.empty_cache()

    final_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Build raw preference pairs (exact same criteria as Dec 5)
    by_key = defaultdict(list)
    mod_stats = defaultdict(lambda: {"total": 0, "qc_pass": 0, "pairs_raw": 0, "pairs_pareto": 0})
    for r in records:
        m = r["modality"]
        mod_stats[m]["total"] += 1
        if r.get("qc_pass"):
            mod_stats[m]["qc_pass"] += 1
            by_key[r["key"]].append(r)

    raw_pairs = []
    for key, grp in sorted(by_key.items()):
        grp.sort(key=lambda x: x["dG_orbmol_alpb"])
        epairs = []
        for i in range(len(grp)):
            w = grp[i]
            for j in range(i + 1, len(grp)):
                l = grp[j]
                if w["sequence"] == l["sequence"]:
                    continue
                dg_w = float(w["dG_orbmol_alpb"])
                dg_l = float(l["dG_orbmol_alpb"])
                gain = round(dg_l - dg_w, 3)
                if dg_w > -5.0 or gain < 4.0 or gain > 120.0:
                    continue
                epairs.append({
                    "key": key,
                    "pdb_id": w["pdb_id"],
                    "modality": w["modality"],
                    "npz_path": w["npz_path"],
                    "shell_positions": w["shell_positions"],
                    "winner_seq": w["sequence"],
                    "loser_seq": l["sequence"],
                    "winner_dG": dg_w,
                    "loser_dG": dg_l,
                    "dG_gain": gain,
                })
        epairs.sort(key=lambda x: x["dG_gain"], reverse=True)
        kept = epairs[:6]
        raw_pairs.extend(kept)
        if kept:
            mod_stats[kept[0]["modality"]]["pairs_raw"] += len(kept)

    raw_pairs_jsonl.write_text("\n".join(json.dumps(p) for p in raw_pairs) + "\n", encoding="utf-8")

    # Pareto Gate using VespaG v2 + ThermoMPNN-2025 (reusing QM_CACHE_DIR + computing any missing keys)
    QM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    uniq = {}
    for p in raw_pairs:
        if p["key"] not in uniq:
            rec = load_record(Path(p["npz_path"]))
            wt_seq = "".join(AA[int(x)] if 0 <= int(x) < 20 else "A" for x in rec["S"])
            uniq[p["key"]] = {"key": p["key"], "npz_path": p["npz_path"], "sequence": wt_seq}
    items = list(uniq.values())
    pre.CACHE_DIR = QM_CACHE_DIR
    pre.precompute_vespag(items)
    pre.precompute_thermompnn25(items)

    pareto_pairs = []
    for p in raw_pairs:
        key = p["key"]
        wt_seq = uniq[key]["sequence"]
        L = len(wt_seq)
        w_np = np.array([A2I.get(c, 0) for c in p["winner_seq"]], dtype=np.int64)
        l_np = np.array([A2I.get(c, 0) for c in p["loser_seq"]], dtype=np.int64)
        if len(w_np) != L or len(l_np) != L:
            continue
        pkt = [int(x) for x in p["shell_positions"] if 0 <= int(x) < L]
        if not pkt:
            continue
        with np.load(QM_CACHE_DIR / f"{key}.npz") as z:
            vg = z["vespag_v2"].astype(np.float32)
            th = z["thermompnn25"].astype(np.float32)
        dvg = float(vg[pkt, w_np[pkt]].mean() - vg[pkt, l_np[pkt]].mean())
        dth = float(th[pkt, w_np[pkt]].sum() - th[pkt, l_np[pkt]].sum())
        if float(p["dG_gain"]) >= 2.0 and dth >= -1.5 and dvg >= -0.25:
            pareto_pairs.append({**p, "pocket_dvg": round(dvg, 4), "pocket_dth_sum": round(dth, 3)})
            mod_stats[p["modality"]]["pairs_pareto"] += 1

    pareto_pairs_jsonl.write_text("\n".join(json.dumps(p) for p in pareto_pairs) + "\n", encoding="utf-8")
    summary = {
        "n_total_pockets": len(records),
        "n_qc_pass": sum(1 for r in records if r.get("qc_pass")),
        "qc_pass_rate": round(sum(1 for r in records if r.get("qc_pass")) / max(len(records), 1), 4),
        "n_raw_pairs": len(raw_pairs),
        "n_pareto_pairs": len(pareto_pairs),
        "pareto_keep_pct": round(len(pareto_pairs) / max(len(raw_pairs), 1) * 100, 2),
        "n_unique_enzymes_pareto": len({p["key"] for p in pareto_pairs}),
        "median_dG_gain": round(statistics.median([p["dG_gain"] for p in pareto_pairs]), 2) if pareto_pairs else 0.0,
        "per_modality": dict(mod_stats),
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "v3_onpolicy_pareto_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== V3 ON-POLICY 5-MODALITY ORBMOL+ALPB + PARETO SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sample", "score"], required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stage2-ckpt", type=Path, default=STAGE2_CKPT)
    ap.add_argument("--t-in", type=float, default=0.28)
    ap.add_argument("--t-out", type=float, default=0.38)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "sample":
        run_sample(args.out_dir, args.stage2_ckpt, args.t_in, args.t_out, args.seed)
    else:
        run_score_and_pareto(args.out_dir, args.workers)


if __name__ == "__main__":
    main()
