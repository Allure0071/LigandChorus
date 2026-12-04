#!/usr/bin/env python3
"""Phase 3A-GPU: Select 240 zero-overlap Tier-1 organic crystal enzymes, sample K=6 from V2.3-200k, and pack sidechains.

Runs in ~2-3 minutes on RTX 5090 (GPU 2). Strictly excludes all PDB IDs and c30_id clusters
appearing in val128, val_v3, test140, sealed test_v3_struct, and sealed 59-family temporal test.
"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
np.int = int
np.float = float
import torch

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
LMPNN_DIR = Path("/data_raid2/yxhuang/ligandmpnn_official")
QM_PROTO = Path("/data_raid2/yxhuang/qm_proto")
sys.path[:0] = [str(REPO_V23), str(LMPNN_DIR), str(QM_PROTO)]

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from reproduction.v2_enzyme.eval import build_from_protocol
from run_q1_noise_benchmark import load_sc_packer, pack_npz_with_seed

DEVICE = torch.device("cuda:0")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
TRAIN_META = V3_ROOT / "manifests/train_enzyme_v3_metadata.jsonl"
VAL_V3_META = V3_ROOT / "manifests/val_v3.jsonl"
SEALED_V3_META = V3_ROOT / "manifests/test_v3_struct_panel.jsonl"
VAL128_META = Path("/data_raid2/yxhuang/data_10666/planA/validation.jsonl")
TEST140_META = Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140/common_panel.jsonl")
SEALED_59_META = Path("/data_raid2/yxhuang/data_10666/enzyme_dataset_v2/manifests/new_temporal_enzyme_test_panel.jsonl")

V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")

OUT_DIR = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204/qmdpo_v23_240")
PACK_DIR = OUT_DIR / "packed_pdbs"
JOBS_FILE = OUT_DIR / "jobs.jsonl"
META_FILE = OUT_DIR / "selection_audit.json"

TARGET_N = 240
SAMPLES_K = 6
MAX_UNIQUE_PER_ENZ = 5
T_IN = 0.35
T_OUT = 0.43
SEED = 20261204
PACK_SEED = 42


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_forbidden():
    pdbs, c30s = set(), set()
    for p in (VAL128_META, VAL_V3_META, TEST140_META, SEALED_V3_META, SEALED_59_META):
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = str(r.get("pdb_id") or r.get("key", "").split("_")[0]).lower()[:4]
            if len(pid) == 4:
                pdbs.add(pid)
            c30 = r.get("c30_id")
            if c30:
                c30s.add(str(c30))
    return pdbs, c30s


def native_pocket_1based(feat: dict) -> list[int]:
    """Fixed native pocket definition matching Q1/Q3: CA distance <= 7.5A to ligand heavy atoms."""
    ca = feat["X"][0, :, 1, :].detach().cpu().numpy().astype(np.float32)  # [L, 3]
    mask = feat["mask"][0].detach().cpu().numpy().astype(np.float32)
    Y = feat["Y"][0].detach().cpu().numpy().astype(np.float32)
    Y_m = feat["Y_m"][0].detach().cpu().numpy().astype(np.float32)
    # feat["Y"] may be [L, M, 3] or [M, 3]
    if Y.ndim == 3:
        # Per-residue nearest ligand atom distance directly!
        d_all = np.linalg.norm(ca[:, None, :] - Y, axis=-1) + (1.0 - Y_m) * 1e6
        d = d_all.min(axis=-1)
    else:
        lig = Y[Y_m > 0.5]
        if len(lig) == 0:
            return []
        d = np.linalg.norm(ca[:, None, :] - lig[None, :, :], axis=-1).min(axis=-1)
    idx = [int(i) + 1 for i in range(len(ca)) if mask[i] > 0.5 and d[i] <= 7.5]
    return idx


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    forb_pdbs, forb_c30 = load_forbidden()
    print(f"Loaded forbidden exclusions: {len(forb_pdbs)} PDB IDs, {len(forb_c30)} c30 clusters", flush=True)

    # Filter clean Tier-1 organic_small_mol crystal training enzymes
    by_ec = defaultdict(list)
    seen_c30 = set()
    total_scanned = 0
    for ln in TRAIN_META.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        total_scanned += 1
        r = json.loads(ln)
        if r.get("role") != "train" or r.get("status") != "ok":
            continue
        if int(r.get("tier") or 0) != 1:
            continue
        if r.get("modality") != "organic_small_mol":
            continue
        if not r.get("ligand_has_carbon", False):
            continue
        rel = str(r.get("release_date") or "9999-99-99")
        if rel > "2025-07-31":
            continue
        res = float(r.get("resolution") or 9.9)
        if res > 2.5:
            continue
        n_res = int(r.get("residues") or 0)
        n_lig = int(r.get("ligand_heavy_atoms") or 0)
        if not (80 <= n_res <= 480 and 8 <= n_lig <= 40):
            continue
        pid = str(r.get("pdb_id") or "").lower()[:4]
        c30 = str(r.get("c30_id") or "")
        if pid in forb_pdbs or (c30 and c30 in forb_c30):
            continue
        if c30 and c30 in seen_c30:
            continue
        npz_p = V3_ROOT / str(r.get("npz_relpath") or "")
        if not npz_p.is_file():
            continue
        if c30:
            seen_c30.add(c30)
        ec1 = str(r.get("ec1") or "0")
        by_ec[ec1].append({
            "key": r["key"],
            "pdb_id": pid,
            "c30_id": c30,
            "ec1": ec1,
            "resolution": res,
            "residues": n_res,
            "ligand_heavy_atoms": n_lig,
            "npz_path": str(npz_p),
        })

    rng = random.Random(SEED)
    for ec in by_ec:
        rng.shuffle(by_ec[ec])

    # Round-robin stratified selection across EC classes
    candidates = []
    ec_keys = sorted(by_ec.keys())
    ptrs = {ec: 0 for ec in ec_keys}
    while len(candidates) < TARGET_N * 2:
        progressed = False
        for ec in ec_keys:
            if ptrs[ec] < len(by_ec[ec]):
                candidates.append(by_ec[ec][ptrs[ec]])
                ptrs[ec] += 1
                progressed = True
        if not progressed:
            break

    print(f"Scanned {total_scanned} train rows -> {sum(len(v) for v in by_ec.values())} unique clean Tier-1 organic c30 families", flush=True)

    # Load V2.3-200k and official sidechain packer
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    v23 = build_from_protocol(proto).to(DEVICE).eval()
    v23.load_state_dict(torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True))
    v23.eval()
    model_sc = load_sc_packer()

    selected = []
    jobs = []
    with torch.inference_mode():
        for idx_c, meta in enumerate(candidates):
            if len(selected) >= TARGET_N:
                break
            try:
                rec = load_record(Path(meta["npz_path"]))
            except Exception:
                continue
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=16)
            valid = feat["mask"].bool() & feat["chain_mask"].bool()
            if int(valid.sum().item()) != int(feat["S"].shape[-1]):
                # Require clean full single-chain length match for pack_npz_with_seed
                continue
            fixed_res = native_pocket_1based(feat)
            if not (8 <= len(fixed_res) <= 22):
                continue

            enc = v23.encode(feat)
            toks = v23.sample_v2(
                enc, feat["mask"], valid,
                samples=SAMPLES_K, inside=T_IN, outside=T_OUT,
                rounds=3, refine_rounds=1, remask_frac=0.2, shell_bonus=0.0,
                seed=SEED + len(selected),
            )
            wt_S = feat["S"][0].cpu().numpy()
            pkt_0based = [r1 - 1 for r1 in fixed_res]

            seen_pkt = set()
            kept_cands = []
            for ci in range(SAMPLES_K):
                s_np = toks[ci].cpu().numpy()
                pkt_sig = "".join(AA[int(s_np[p])] if int(s_np[p]) < 20 else "X" for p in pkt_0based)
                if pkt_sig in seen_pkt:
                    continue
                seen_pkt.add(pkt_sig)
                full_seq = "".join(AA[int(x)] if int(x) < 20 else "X" for x in s_np)
                pkt_rec = float(np.mean([s_np[p] == wt_S[p] for p in pkt_0based]))
                kept_cands.append((ci, s_np, full_seq, pkt_sig, pkt_rec))
                if len(kept_cands) >= MAX_UNIQUE_PER_ENZ:
                    break

            if len(kept_cands) < 3:
                continue

            # Pack each kept candidate on GPU 2
            enz_jobs = []
            ok_enz = True
            for ci, s_np, full_seq, pkt_sig, pkt_rec in kept_cands:
                seq_h = sha256_str(full_seq)
                ukey = f"{meta['key']}_c{ci}_{seq_h[:8]}"
                out_pdb = PACK_DIR / f"{ukey}.pdb"
                try:
                    if not out_pdb.is_file():
                        pack_npz_with_seed(model_sc, rec, torch.from_numpy(s_np).long(), PACK_SEED, out_pdb)
                except Exception:
                    ok_enz = False
                    break
                enz_jobs.append({
                    "unique_key": ukey,
                    "target_id": meta["key"],
                    "key": meta["key"],
                    "pdb_id": meta["pdb_id"],
                    "c30_id": meta["c30_id"],
                    "ec1": meta["ec1"],
                    "size_bin": f"L{meta['residues']//100*100}",
                    "npz_path": meta["npz_path"],
                    "packed_pdb": str(out_pdb),
                    "fixed_pocket_res_1based": fixed_res,
                    "shell_positions": pkt_0based,
                    "candidate_idx": ci,
                    "sequence": full_seq,
                    "pocket_sig": pkt_sig,
                    "sequence_hash": seq_h,
                    "packing_seed": PACK_SEED,
                    "pkt_rec": round(pkt_rec, 4),
                })
            if not ok_enz:
                continue

            selected.append({**meta, "n_fixed_pocket": len(fixed_res), "n_candidates": len(enz_jobs)})
            jobs.extend(enz_jobs)
            if len(selected) == 1 or len(selected) % 25 == 0 or len(selected) == TARGET_N:
                print(
                    f"[{len(selected)}/{TARGET_N}] packed {len(jobs)} candidates "
                    f"(last={meta['key']}, pkt={len(fixed_res)}, elapsed={time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    JOBS_FILE.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    ec_dist = defaultdict(int)
    for s in selected:
        ec_dist[s["ec1"]] += 1
    audit = {
        "n_enzymes_selected": len(selected),
        "n_jobs_total": len(jobs),
        "ec_distribution": dict(sorted(ec_dist.items())),
        "forbidden_pdbs_checked": len(forb_pdbs),
        "forbidden_c30_checked": len(forb_c30),
        "overlap_with_forbidden_pdbs": sum(1 for s in selected if s["pdb_id"] in forb_pdbs),
        "overlap_with_forbidden_c30": sum(1 for s in selected if s["c30_id"] in forb_c30),
        "sampling": {"model": str(V23_WEIGHTS), "T_in": T_IN, "T_out": T_OUT, "K": SAMPLES_K, "pack_seed": PACK_SEED},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    META_FILE.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: {len(selected)} enzymes, {len(jobs)} packed jobs -> {JOBS_FILE} ({audit['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
