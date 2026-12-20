#!/usr/bin/env python3
"""Build V4.2-M5.1 On-Policy QM-DPO Pareto-gated preference pairs directly from MmapPool.

Fixes P0-03, P0-06, P0-07, P0-08, P1-07:
  - Explicit versioned pool & output dir (never reads historical Dec 5/6 job defaults)
  - Rejects unknown ligand elements explicitly (never falls back to Carbon)
  - Strict job-key + job_sha256 inner-join resume for CPU GFN2-ALPB JSONL
  - Requires relax_ok=True and finite Pareto fields (no defaulting missing fields to 0.0)
  - Reads VespaG v2 & ThermoMPNN-2025 directly from verified evo_cache/
  - Uses explicit OMP/OPENBLAS/MKL=2 threads per worker (36 workers = 72 threads <= 96 physical cores)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_prep import RawEnzymeMmap, sha256_file
from ligandchorus.data import structure_to_feature_dict
from ligandchorus.models import load_checkpoint, verify_encoder_frozen
from m5_1_core import (
    AA20,
    AA20_TO_IDX,
    ATOMIC_NUM_TO_SYM,
    METALS_Z,
    strict_pareto_accepts,
    validate_pair_record,
)


def _short_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _job_sha(job: dict) -> str:
    payload = json.dumps(
        {
            "unique_key": job["unique_key"],
            "key": job["key"],
            "sequence": job["sequence"],
            "shell_positions": job["shell_positions"],
            "stage2_sha256": job["stage2_sha256"],
        },
        sort_keys=True,
    )
    return _short_hash(payload)


def stage_sample(args) -> None:
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    qcfg = cfg["qm_sample"]
    fp = cfg["fingerprints"]

    t0 = time.monotonic()
    out_dir = args.out_dir.resolve()
    qm_dir = out_dir / "qm"
    pack_dir = qm_dir / "packed_pdbs"
    pack_dir.mkdir(parents=True, exist_ok=True)

    ckpt_sha = sha256_file(args.stage2_ckpt)
    if ckpt_sha != fp["init_stage2_sha256"]:
        raise RuntimeError(f"stage2 ckpt SHA mismatch: {ckpt_sha} != {fp['init_stage2_sha256']}")

    device = torch.device(args.device)
    model, kind = load_checkpoint(args.stage2_ckpt, device)
    if kind != "v3_stage2":
        raise RuntimeError(f"Expected v3_stage2 checkpoint, got {kind}")
    model.eval()
    if args.encoder_weights is not None and not verify_encoder_frozen(model, args.encoder_weights):
        raise RuntimeError("Gate-0 failed: official encoder mismatch")

    sys.path.insert(0, str(args.sample_pack_dir))
    sys.path.insert(0, str(args.ligandmpnn_dir))
    from sample_pack_250_5mod import load_sc_packer, pack_one

    model_sc = load_sc_packer()
    mm = RawEnzymeMmap(args.enzyme_mmap)
    pool = [json.loads(ln) for ln in (out_dir / "qm_pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        pool = pool[: args.limit]

    jobs = []
    mod_ok = Counter()
    drops = Counter()
    t_in = float(qcfg["t_in"])
    t_out = float(qcfg["t_out"])
    rounds = int(qcfg["rounds"])
    refine = int(qcfg["refine_rounds"])
    remask = float(qcfg["remask_frac"])
    sb = float(qcfg["shell_bonus"])
    samples_k = int(qcfg["samples"])
    keep_k = int(qcfg["keep_k"])
    min_uniq = int(qcfg["min_unique_pockets"])
    seed = int(qcfg["seed"])

    with torch.inference_mode():
        for idx, meta in enumerate(pool):
            rec = mm.get_numpy_record(int(meta["raw_index"]))
            yt_list = [int(z) for z in rec["Y_t"]]
            if any(z not in ATOMIC_NUM_TO_SYM for z in yt_list):
                drops["unknown_element"] += 1
                continue
            if meta["modality"] == "catalytic_metal" and not any(z in METALS_Z for z in yt_list):
                drops["metal_missing"] += 1
                continue

            feat = structure_to_feature_dict(rec, device, num_ligand_atoms=25, include_ctx48=True)
            valid = feat["mask"].bool() & feat["chain_mask"].bool()
            enc = model.encode(feat)
            toks = model.sample_v2(
                enc, feat["mask"], valid,
                samples=samples_k, inside=t_in, outside=t_out,
                rounds=rounds, refine_rounds=refine, remask_frac=remask, shell_bonus=sb,
                seed=seed + idx,
            )
            wt_S = feat["S"][0].cpu().numpy()
            pkt_0 = [int(p) for p in meta["shell_positions"]]
            seen_sig = set()
            kept = []
            for ci in range(samples_k):
                s_np = toks[ci].clamp(0, 19).cpu().numpy()
                sig = "".join(AA20[int(s_np[p])] for p in pkt_0)
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                full_seq = "".join(AA20[int(x)] for x in s_np)
                pkt_rec = float(np.mean([s_np[p] == wt_S[p] for p in pkt_0]))
                kept.append((ci, s_np, full_seq, pkt_rec))
                if len(kept) >= keep_k:
                    break
            if len(kept) < min_uniq:
                drops["lt_min_unique_pockets"] += 1
                continue

            enz_jobs = []
            ok = True
            for ci, s_np, full_seq, pkt_rec in kept:
                sh = _short_hash(full_seq)
                ukey = f"v42m51_{meta['modality']}_{meta['key']}_c{ci}_{sh[:8]}"
                out_pdb = pack_dir / f"{ukey}.pdb"
                try:
                    if not out_pdb.is_file():
                        pack_one(model_sc, rec, torch.from_numpy(s_np).long(), 42, out_pdb)
                except Exception:
                    ok = False
                    break
                j = {
                    "unique_key": ukey,
                    "key": meta["key"],
                    "raw_index": int(meta["raw_index"]),
                    "pdb_id": meta["pdb_id"],
                    "c30_id": meta["c30_id"],
                    "ec1": meta["ec1"],
                    "modality": meta["modality"],
                    "length": int(meta["length"]),
                    "fixed_pocket_res_1based": meta["fixed_pocket_res_1based"],
                    "shell_positions": pkt_0,
                    "packed_pdb": str(out_pdb),
                    "candidate_idx": ci,
                    "sequence": full_seq,
                    "pkt_rec": round(pkt_rec, 4),
                    "stage2_sha256": ckpt_sha,
                }
                j["job_sha256"] = _job_sha(j)
                enz_jobs.append(j)
            if not ok:
                drops["pack_err"] += 1
                continue
            mod_ok[meta["modality"]] += 1
            jobs.extend(enz_jobs)
            if (idx + 1) % 100 == 0 or (idx + 1) == len(pool):
                print(
                    f"[M5.1 Sample+Pack {idx+1}/{len(pool)}] enzymes_ok={sum(mod_ok.values())} "
                    f"jobs={len(jobs)} drops={dict(drops)} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    jobs_file = qm_dir / "qm_jobs.jsonl"
    jobs_file.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    summary = {
        "n_pool": len(pool),
        "n_enzymes_packed": sum(mod_ok.values()),
        "n_jobs": len(jobs),
        "per_modality": dict(mod_ok),
        "drops": dict(drops),
        "stage2_sha256": ckpt_sha,
        "schedule": {"t_in": t_in, "t_out": t_out, "rounds": rounds, "refine": refine, "sb": sb, "samples": samples_k, "keep_k": keep_k},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (qm_dir / "sample_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def stage_score(args) -> None:
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    qcfg = cfg["qm_sample"]
    dcfg = cfg["qm_dpo"]
    workers = int(args.workers if args.workers is not None else qcfg["workers"])
    threads = int(qcfg["threads_per_worker"])
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    sys.path.insert(0, str(args.qm_script_dir))
    import score_orbqm_alpb_250 as qm

    t0 = time.perf_counter()
    out_dir = args.out_dir.resolve()
    qm_dir = out_dir / "qm"
    work_root = qm_dir / "work_alpb"
    work_root.mkdir(parents=True, exist_ok=True)
    qm.WORK_ROOT = work_root

    jobs_file = qm_dir / "qm_jobs.jsonl"
    cpu_jsonl = qm_dir / "cpu_alpb.jsonl"
    scored_jsonl = qm_dir / "qm_scored.jsonl"
    raw_pairs_jsonl = qm_dir / "raw_pairs.jsonl"
    pareto_pairs_jsonl = qm_dir / "pareto_pairs.jsonl"

    jobs = [json.loads(ln) for ln in jobs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_sha = {j["unique_key"]: j["job_sha256"] for j in jobs}

    # P0-07 fix: inner-join resume strictly on current unique_key + job_sha256
    done_cpu = {}
    if cpu_jsonl.is_file():
        for ln in cpu_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            uk = r.get("unique_key")
            if uk in expected_sha and r.get("job_sha256") == expected_sha[uk]:
                done_cpu[uk] = r

    todo = [j for j in jobs if j["unique_key"] not in done_cpu]
    print(f"[M5.1 ALPB] jobs={len(jobs)} cached_verified={len(done_cpu)} todo={len(todo)} workers={workers} ({workers*threads} threads)", flush=True)

    if todo:
        with cpu_jsonl.open("a", encoding="utf-8") as fout:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(qm.cpu_worker_one, j) for j in todo]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done_cpu[rec["unique_key"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if idx == 1 or idx % 200 == 0 or idx == len(todo):
                        ok_n = sum(1 for r in done_cpu.values() if r.get("alpb_ok") and r.get("relax_ok"))
                        print(f"  [CPU ALPB {len(done_cpu)}/{len(jobs)}] relax+alpb_ok={ok_n} ({time.perf_counter()-t0:.1f}s)", flush=True)

    records = [done_cpu[j["unique_key"]] for j in jobs if j["unique_key"] in done_cpu]

    # GPU OrbMol (OMol25)
    from ase.io import read as ase_read
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    tg = time.perf_counter()
    orbff, adapter = pretrained.orb_v3_conservative_omol(
        weights_path=str(args.orb_ckpt), device="cuda:0", precision="float32-high",
    )
    calc = ORBCalculator(orbff, atoms_adapter=adapter, device="cuda:0")

    def eval_xyz(xyz_p: str, chrg: int, uhf: int) -> float:
        atoms = ase_read(xyz_p)
        atoms.info["charge"] = int(chrg)
        atoms.info["spin"] = int(uhf) + 1
        atoms.calc = calc
        return float(atoms.get_potential_energy())

    req_relax = bool(qcfg["require_relax_ok"])
    for idx, rec in enumerate(records, 1):
        relax_ok = bool(rec.get("relax_ok"))
        if not rec.get("prep_ok") or not rec.get("alpb_ok") or (req_relax and not relax_ok):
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
        if idx % 300 == 0 or idx == len(records):
            qcn = sum(1 for r in records[:idx] if r.get("qc_pass"))
            print(f"  [OrbMol GPU {idx}/{len(records)}] qc_pass={qcn}/{idx} ({time.perf_counter()-tg:.1f}s)", flush=True)

    del calc, orbff, adapter
    torch.cuda.empty_cache()
    scored_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Build raw pairs (strict 4.0 <= dG_gain <= 120.0, winner_dG <= -5.0, >=1 diff inside shell)
    by_key = defaultdict(list)
    mod_stats = defaultdict(lambda: {"total": 0, "relax_ok": 0, "qc_pass": 0, "pairs_raw": 0, "pairs_pareto": 0})
    for r in records:
        ms = mod_stats[r["modality"]]
        ms["total"] += 1
        if r.get("relax_ok"):
            ms["relax_ok"] += 1
        if r.get("qc_pass"):
            ms["qc_pass"] += 1
            by_key[r["key"]].append(r)

    min_gain = float(dcfg["pareto_min_dg_gain"])
    max_gain = float(dcfg["pareto_max_dg_gain"])
    max_w_dg = float(dcfg["pareto_max_winner_dg"])
    max_per_enz = int(qcfg["max_pairs_per_enzyme"])

    raw_pairs = []
    skipped_no_pkt_diff = 0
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
                if dg_w > max_w_dg or gain < min_gain or gain > max_gain:
                    continue
                pkt = [int(p) for p in w["shell_positions"]]
                if not any(w["sequence"][p] != l["sequence"][p] for p in pkt):
                    skipped_no_pkt_diff += 1
                    continue
                epairs.append({
                    "pair_id": f"{key}_c{w['candidate_idx']}_vs_c{l['candidate_idx']}",
                    "key": key,
                    "raw_index": int(w["raw_index"]),
                    "pdb_id": w["pdb_id"],
                    "c30_id": w["c30_id"],
                    "modality": w["modality"],
                    "length": int(w["length"]),
                    "shell_positions": pkt,
                    "winner_seq": w["sequence"],
                    "loser_seq": l["sequence"],
                    "winner_dG": dg_w,
                    "loser_dG": dg_l,
                    "dG_gain": gain,
                    "stage2_sha256": w["stage2_sha256"],
                })
        epairs.sort(key=lambda x: x["dG_gain"], reverse=True)
        kept = epairs[:max_per_enz]
        raw_pairs.extend(kept)
        if kept:
            mod_stats[kept[0]["modality"]]["pairs_raw"] += len(kept)

    raw_pairs_jsonl.write_text("\n".join(json.dumps(p) for p in raw_pairs) + "\n", encoding="utf-8")

    # Apply strict Pareto gate using verified evo_cache/ (no redundant recomputation, no missing defaults)
    evo_cache_dir = out_dir / "evo_cache"
    pareto_pairs = []
    for p in raw_pairs:
        key = p["key"]
        L = int(p["length"])
        pkt = validate_pair_record(p, L)
        cp = evo_cache_dir / f"{key}.npz"
        if not cp.is_file():
            raise FileNotFoundError(f"Missing verified evo cache for QM key {key}: {cp}")
        with np.load(cp) as z:
            vg = z["vespag_v2"].astype(np.float32)
            th = z["thermompnn25"].astype(np.float32)
        w_np = np.array([AA20_TO_IDX[c] for c in p["winner_seq"]], dtype=np.int64)
        l_np = np.array([AA20_TO_IDX[c] for c in p["loser_seq"]], dtype=np.int64)
        dvg = float(vg[pkt, w_np[pkt]].mean() - vg[pkt, l_np[pkt]].mean())
        dth = float(th[pkt, w_np[pkt]].sum() - th[pkt, l_np[pkt]].sum())
        row = {**p, "pocket_dvg": round(dvg, 4), "pocket_dth_sum": round(dth, 3)}
        if strict_pareto_accepts(
            row,
            min_dg_gain=min_gain,
            max_dg_gain=max_gain,
            max_winner_dg=max_w_dg,
            min_dth_sum=float(dcfg["pareto_min_dth_sum"]),
            min_dvg=float(dcfg["pareto_min_dvg"]),
        ):
            pareto_pairs.append(row)
            mod_stats[p["modality"]]["pairs_pareto"] += 1

    pareto_pairs_jsonl.write_text("\n".join(json.dumps(p) for p in pareto_pairs) + "\n", encoding="utf-8")
    pdb_counts = Counter(p["pdb_id"] for p in pareto_pairs)
    summary = {
        "n_total_jobs": len(records),
        "n_relax_ok": sum(1 for r in records if r.get("relax_ok")),
        "n_alpb_ok": sum(1 for r in records if r.get("alpb_ok")),
        "n_qc_pass": sum(1 for r in records if r.get("qc_pass")),
        "qc_pass_rate": round(sum(1 for r in records if r.get("qc_pass")) / max(len(records), 1), 4),
        "skipped_no_pkt_diff": skipped_no_pkt_diff,
        "n_raw_pairs": len(raw_pairs),
        "n_pareto_pairs": len(pareto_pairs),
        "pareto_keep_pct": round(len(pareto_pairs) / max(len(raw_pairs), 1) * 100.0, 2),
        "n_unique_enzymes_pareto": len({p["key"] for p in pareto_pairs}),
        "n_unique_pdbs_pareto": len(pdb_counts),
        "n_unique_c30_pareto": len({p["c30_id"] for p in pareto_pairs}),
        "pairs_per_pdb_hist": dict(sorted(Counter(pdb_counts.values()).items())),
        "median_dG_gain": round(statistics.median([p["dG_gain"] for p in pareto_pairs]), 2) if pareto_pairs else 0.0,
        "per_modality": dict(mod_stats),
        "workers": workers,
        "threads_per_worker": threads,
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }
    (qm_dir / "qm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["sample", "score"], required=True)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "v4_2_m5_1.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stage2-ckpt", type=Path, default=None)
    ap.add_argument("--encoder-weights", type=Path, default=None)
    ap.add_argument("--enzyme-mmap", type=Path, default=None)
    ap.add_argument("--sample-pack-dir", type=Path, default=None)
    ap.add_argument("--ligandmpnn-dir", type=Path, default=None)
    ap.add_argument("--qm-script-dir", type=Path, default=None)
    ap.add_argument("--orb-ckpt", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.stage == "sample":
        for req in ("stage2_ckpt", "enzyme_mmap", "sample_pack_dir", "ligandmpnn_dir"):
            if getattr(args, req) is None:
                raise ValueError(f"--{req.replace('_', '-')} is required for sample")
        stage_sample(args)
    else:
        for req in ("qm_script_dir", "orb_ckpt"):
            if getattr(args, req) is None:
                raise ValueError(f"--{req.replace('_', '-')} is required for score")
        stage_score(args)


if __name__ == "__main__":
    main()
