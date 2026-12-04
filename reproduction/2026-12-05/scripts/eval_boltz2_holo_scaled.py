#!/usr/bin/env python3
"""Scaled True-Holo Boltz-2 3D Verification (GPU 0, RTX 5090):
  - Scans 80 stratified single-chain val_v3 crystal enzymes (L <= 360) with TRUE native CCD ligands parsed from `lig_sig`
    (plus metal fallback from Y_t) so Boltz-2 co-folds real enzyme+ligand Holo complexes!
  - WT Foldability Gate (WT TM >= 0.80) -> ~20+ WT-foldable Holo enzymes (n ~ 40+ designs per model).
  - Evaluates V2.3-200k Base vs V2.3-EvoRL-NextGen vs V2.3-OrbQM-DPO (K=2 designs, 8+2 sb=-0.15 precision schedule).
"""

from collections import defaultdict
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
sys.path.insert(0, str(REPO_V23))

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from reproduction.v2_enzyme.eval import build_from_protocol

DEVICE = torch.device("cuda:0")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
BOLTZ_BIN = "/data_raid2/lyzhao/envs/boltz/bin/boltz"
BOLTZ_CACHE = "/data_raid2/lyzhao/cache/boltz"

WORK = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/boltz2_holo_scaled")
SUMMARY_OUT = WORK / "boltz2_holo_scaled_summary.json"

MODELS = [
    ("v23_base", Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")),
    ("v23_evorl_nextgen", Path("/data_raid2/lyzhao/v23_evorl_nextgen_20261205/grpo_online_modeb_1200/grpo_last.pt")),
    ("v23_orbqm_dpo", Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/dpo_model/v23_orbqm_dpo_last.pt")),
]
Z_TO_CCD_METAL = {11: "NA", 12: "MG", 19: "K", 20: "CA", 25: "MN", 26: "FE", 27: "CO", 28: "NI", 29: "CU", 30: "ZN"}
CHAIN_IDS = "BCDEFGHIJK"


def kabsch_rmsd_tm(P: np.ndarray, Q: np.ndarray):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_al = Pc @ R.T
    diff = np.linalg.norm(P_al - Qc, axis=-1)
    rmsd = float(np.sqrt(np.mean(diff ** 2)))
    L = len(P)
    d0 = max(0.5, 1.24 * ((max(L, 16) - 15) ** (1.0 / 3.0)) - 1.8)
    tm = float(np.mean(1.0 / (1.0 + (diff / d0) ** 2)))
    return rmsd, tm


def parse_pdb_ca(pdb_path: Path) -> np.ndarray:
    ca = []
    for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA" and ln[21] == "A":
            ca.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return np.array(ca, dtype=np.float64)


def run_boltz_dir(in_dir: Path, out_dir: Path):
    cmd = [
        BOLTZ_BIN, "predict", str(in_dir),
        "--out_dir", str(out_dir),
        "--cache", BOLTZ_CACHE,
        "--model", "boltz2",
        "--accelerator", "gpu",
        "--devices", "1",
        "--diffusion_samples", "1",
        "--recycling_steps", "3",
        "--sampling_steps", "50",
        "--output_format", "pdb",
        "--num_workers", "2",
        "--no_kernels",
    ]
    subprocess.run(cmd, check=True)


def infer_holo_ligand_yaml(row: dict, rec: dict) -> tuple[str, list[str]]:
    """Parse exact native CCD ligand(s) from val_v3 `lig_sig` (and metal fallback) verified against Boltz-2 mols/."""
    mols_dir = Path(BOLTZ_CACHE) / "mols"
    raw_sig = str(row.get("lig_sig") or row.get("ligand_ccd") or "").upper()
    ccds = []
    for tok in re.split(r"[+,;|/\s]+", raw_sig):
        tok = tok.strip()
        if not tok or tok in ("PEP", "PEPTIDE", "UNL", "UNK", "HOH"):
            continue
        if (mols_dir / f"{tok}.pkl").is_file() and tok not in ccds:
            ccds.append(tok)
    if not ccds:
        for z in rec["Y_t"]:
            zi = int(z)
            if zi in Z_TO_CCD_METAL:
                m_ccd = Z_TO_CCD_METAL[zi]
                if (mols_dir / f"{m_ccd}.pkl").is_file() and m_ccd not in ccds:
                    ccds.append(m_ccd)
    ccds = ccds[:3]
    blk = ""
    for i, ccd in enumerate(ccds):
        blk += f"  - ligand:\n      id: {CHAIN_IDS[i]}\n      ccd: {ccd}\n"
    return blk, ccds


def write_boltz_yaml(path: Path, seq: str, lig_block: str):
    txt = f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n{lig_block}"
    path.write_text(txt, encoding="utf-8")


def main():
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    wt_in = WORK / "wt_inputs"; wt_out = WORK / "wt_out"
    wt_in.mkdir(exist_ok=True); wt_out.mkdir(exist_ok=True)

    rows = [json.loads(ln) for ln in VAL_V3_RESOLVED.read_text().splitlines() if ln.strip()]
    by_mod = defaultdict(list)
    for r in rows:
        npz_p = V3_ROOT / r["npz_relpath"]
        if not npz_p.is_file():
            continue
        rec = load_record(npz_p)
        L = len(rec["S"])
        if not (90 <= L <= 360):
            continue
        if len(set(int(c) for c in rec["chain_labels"])) != 1:
            continue
        if np.isnan(rec["X"]).any() or any(int(x) < 0 or int(x) >= 20 for x in rec["S"]):
            continue
        lig_blk, ccds = infer_holo_ligand_yaml(r, rec)
        if not ccds:
            continue  # Require true Holo ligand CCD in Boltz-2 mols/!
        by_mod[r.get("modality", "organic_small_mol")].append((r, rec, lig_blk, ccds))

    panel = []
    for mod in ("organic_small_mol", "catalytic_metal", "covalent", "multi_ligand", "short_peptide"):
        panel.extend(by_mod[mod][:20])
    panel = panel[:80]
    mod_dist = defaultdict(int)
    for r, _, _, _ in panel:
        mod_dist[r.get("modality", "unk")] += 1
    print(f"[Boltz2-Holo-Scaled] Selected {len(panel)} TRUE-HOLO val_v3 enzymes: {dict(mod_dist)}", flush=True)

    meta_map = {}
    for r, rec, lig_blk, ccds in panel:
        key = r["key"]
        seq = "".join(AA[int(x)] for x in rec["S"])
        pkt_pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < len(seq)]
        meta_map[key] = {
            "row": r, "rec": rec, "wt_seq": seq, "lig_blk": lig_blk, "ccds": ccds,
            "native_ca": rec["X"][:, 1, :].astype(np.float64), "pkt_pos": pkt_pos,
        }
        write_boltz_yaml(wt_in / f"{key}.yaml", seq, lig_blk)

    # Step 1: WT Foldability Gate
    print("[Boltz2-Holo-Scaled] Running WT Holo foldability gate ...", flush=True)
    run_boltz_dir(wt_in, wt_out)
    wt_pred_root = wt_out / f"boltz_results_{wt_in.name}/predictions"

    foldable_keys = []
    wt_stats = {}
    for key, info in meta_map.items():
        tdir = wt_pred_root / key
        pdbs = sorted(tdir.glob("*.pdb"))
        confs = sorted(tdir.glob("confidence_*.json"))
        if not pdbs or not confs:
            continue
        ca_p = parse_pdb_ca(pdbs[0])
        if len(ca_p) != len(info["native_ca"]):
            continue
        rmsd, tm = kabsch_rmsd_tm(ca_p, info["native_ca"])
        conf = json.loads(confs[0].read_text())
        wt_stats[key] = {
            "tm": round(tm, 4), "rmsd": round(rmsd, 2),
            "ptm": round(conf.get("ptm", 0), 3), "iptm": round(conf.get("iptm", 0), 3),
            "modality": info["row"].get("modality"), "ccds": info["ccds"],
        }
        if tm >= 0.80:
            foldable_keys.append(key)
    fold_mod = defaultdict(int)
    for k in foldable_keys:
        fold_mod[wt_stats[k]["modality"]] += 1
    print(f"[Boltz2-Holo-Scaled] WT-foldable (TM>=0.80): {len(foldable_keys)}/{len(panel)} enzymes | {dict(fold_mod)}", flush=True)

    # Step 2: Generate K=2 designs per WT-foldable Holo enzyme for all 3 models (8+2 sb=-0.15)
    des_in = WORK / "design_inputs"; des_out = WORK / "design_out"
    des_in.mkdir(exist_ok=True); des_out.mkdir(exist_ok=True)
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))

    job_meta = []
    with torch.inference_mode():
        for mname, ckpt in MODELS:
            model = build_from_protocol(proto).to(DEVICE).eval()
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(sd.get("model_state_dict", sd), strict=True)
            for idx_k, key in enumerate(foldable_keys):
                info = meta_map[key]
                feat = structure_to_feature_dict(info["rec"], DEVICE, num_ligand_atoms=25)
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
                    jid = f"{mname}__{key}__s{si}"
                    write_boltz_yaml(des_in / f"{jid}.yaml", seq, info["lig_blk"])
                    job_meta.append({"jid": jid, "model": mname, "key": key, "seed_idx": si, "modality": info["row"].get("modality")})
            del model
            torch.cuda.empty_cache()

    print(f"[Boltz2-Holo-Scaled] Co-folding {len(job_meta)} TRUE-HOLO designs in one Boltz-2 batch ...", flush=True)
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
            "key": jm["key"], "modality": jm["modality"],
            "tm": tm, "rmsd": rmsd, "pkt_rmsd": pkt_rmsd,
            "plddt": float(conf.get("complex_plddt", 0.0)),
            "ptm": float(conf.get("ptm", 0.0)),
            "iptm": float(conf.get("iptm", 0.0)),
        })

    summary = {
        "n_panel_checked": len(panel),
        "n_wt_foldable": len(foldable_keys),
        "wt_foldable_by_modality": dict(fold_mod),
        "wt_foldable_keys": foldable_keys,
        "models": {},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print("\n================ SCALED TRUE-HOLO BOLTZ-2 3D AUDIT ================")
    for mname, items in by_model.items():
        n = len(items)
        st = {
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
        summary["models"][mname] = st
        print(
            f"  {mname:20s} (n={n:2d}) | scTM={st['scTM_mean']:.4f} | scRMSD={st['scRMSD_mean']:.2f}A | "
            f"pktLoc={st['pkt_local_RMSD_mean']:.2f}A | TM>=.8:{st['scTM_ge_080']:.1f}% | "
            f"RMSD<=2:{st['scRMSD_le_2A']:.1f}% | pkt<=2:{st['pkt_le_2A']:.1f}% | strict:{st['strict_pass']:.1f}% | "
            f"ipTM={st['ipTM_mean']:.3f} | holo(ipTM>=.7):{st['holo_pass_iptm07']:.1f}%"
        )

    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Scaled True-Holo Boltz-2 Audit in {summary['elapsed_s']}s -> {SUMMARY_OUT}", flush=True)


if __name__ == "__main__":
    main()
