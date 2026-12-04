#!/usr/bin/env python3
"""Track 2 Step 2.1: Select 250 zero-leakage Tier-1 crystal enzymes across ALL 5 modalities,
sample K=5 unique pocket candidates from V2.3-200k (num_ligand_atoms=25, latest 26ea835 8+2 sb=-0.15 schedule),
and pack sidechains deterministically on GPU 1 (RTX 4090 D 48GB). Resumable!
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
sys.path[:0] = [str(REPO_V23), str(LMPNN_DIR)]

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from reproduction.v2_enzyme.eval import build_from_protocol
from data_utils import write_full_PDB
from sc_utils import Packer, pack_side_chains

DEVICE = torch.device("cuda:0")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
TRAIN_META = V3_ROOT / "manifests/train_enzyme_v3_metadata.jsonl"
FORBIDDEN_FILES = [
    V3_ROOT / "manifests/val_v3.jsonl",
    V3_ROOT / "manifests/test_v3_struct_panel.jsonl",
    Path("/data_raid2/yxhuang/data_10666/planA/validation.jsonl"),
    Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140/common_panel.jsonl"),
    Path("/data_raid2/yxhuang/data_10666/enzyme_dataset_v2/manifests/new_temporal_enzyme_test_panel.jsonl"),
    Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_panel.jsonl"),
    Path("/data_raid2/lyzhao/enzbench_v1/manifests/enzbench_dev.jsonl"),
    Path("/data_raid2/lyzhao/enzbench_v1/manifests/enzbench_blind.jsonl"),
]

V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
SC_PACKER_PATH = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_sc_v_32_002_16.pt")

OUT_DIR = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205")
PACK_DIR = OUT_DIR / "packed_pdbs"
JOBS_FILE = OUT_DIR / "jobs_250_5mod.jsonl"
AUDIT_FILE = OUT_DIR / "selection_audit.json"

# Target quotas across all 5 modalities (total ~250 enzymes; short_peptide & multi_ligand take all clean Tier-1, rest filled by organic/metal/covalent)
QUOTAS = {
    "short_peptide": 30,
    "multi_ligand": 40,
    "covalent": 60,
    "catalytic_metal": 60,
    "organic_small_mol": 80,
}
TARGET_TOTAL = 250
SAMPLES_K = 6
KEEP_K = 5
# Latest 26ea835 scaffold-first 8+2 schedule (slightly warm for candidate diversity)
T_IN = 0.35
T_OUT = 0.46
ROUNDS = 8
REFINE = 2
SHELL_BONUS = -0.15
SEED = 20261205
PACK_SEED = 42

ATOMIC_NUM_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "NA", 12: "MG",
    14: "SI", 15: "P", 16: "S", 17: "CL", 19: "K", 20: "CA", 25: "MN",
    26: "FE", 27: "CO", 28: "NI", 29: "CU", 30: "ZN", 33: "AS", 34: "SE",
    35: "BR", 42: "MO", 53: "I",
}
METALS_Z = {11, 12, 19, 20, 25, 26, 27, 28, 29, 30, 42}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_forbidden():
    pdbs, c30s = set(), set()
    for p in FORBIDDEN_FILES:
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
    ca = feat["X"][0, :, 1, :].detach().cpu().numpy().astype(np.float32)
    mask = feat["mask"][0].detach().cpu().numpy().astype(np.float32)
    Y = feat["Y"][0].detach().cpu().numpy().astype(np.float32)
    Y_m = feat["Y_m"][0].detach().cpu().numpy().astype(np.float32)
    if Y.ndim == 3:
        d = (np.linalg.norm(ca[:, None, :] - Y, axis=-1) + (1.0 - Y_m) * 1e6).min(axis=-1)
    else:
        lig = Y[Y_m > 0.5]
        if len(lig) == 0:
            return []
        d = np.linalg.norm(ca[:, None, :] - lig[None, :, :], axis=-1).min(axis=-1)
    return [int(i) + 1 for i in range(len(ca)) if mask[i] > 0.5 and d[i] <= 7.5]


def load_sc_packer():
    ckpt = torch.load(SC_PACKER_PATH, map_location="cpu", weights_only=False)
    model_sc = Packer(
        node_features=128, edge_features=128,
        num_positional_embeddings=16, num_chain_embeddings=16,
        num_rbf=16, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3,
        atom_context_num=16, lower_bound=0.0, upper_bound=20.0,
        top_k=32, dropout=0.0, augment_eps=0.0, atom37_order=False,
        device=DEVICE,
    )
    model_sc.load_state_dict(ckpt["model_state_dict"])
    return model_sc.to(DEVICE).eval()


@torch.inference_mode()
def pack_one(model_sc, rec: dict, S_long: torch.Tensor, pack_seed: int, out_pdb: Path):
    torch.manual_seed(pack_seed)
    torch.cuda.manual_seed_all(pack_seed)
    np.random.seed(pack_seed)
    feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=16)
    feat["S"] = S_long[None, :].long().to(DEVICE)
    feat["chain_mask"] = feat["mask"].clone()
    sc_dict = pack_side_chains(
        feat, model_sc,
        num_denoising_steps=3, num_samples=16, repack_everything=True,
    )
    L = int(S_long.shape[0])
    R_idx = np.arange(1, L + 1, dtype=np.int32)
    chain_letters = np.array(["A"] * L)
    icodes = np.array([""] * L)
    tmp_prot = out_pdb.with_suffix(".prot.pdb")
    write_full_PDB(
        str(tmp_prot),
        sc_dict["X"][0].cpu().numpy(),
        sc_dict["X_m"][0].cpu().numpy(),
        sc_dict["b_factors"][0].cpu().numpy(),
        R_idx, chain_letters, S_long.cpu().numpy(),
        other_atoms=None, icodes=icodes, force_hetatm=False,
    )
    prot_lines = [ln for ln in tmp_prot.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.startswith("ATOM  ")]
    tmp_prot.unlink(missing_ok=True)
    het_lines = []
    for i, (xyz, z) in enumerate(zip(rec["Y"], rec["Y_t"]), 1):
        sym = ATOMIC_NUM_TO_SYM.get(int(z), "C")
        aname = f"{sym}{i}"[:4].rjust(4)
        het_lines.append(
            f"HETATM{i:5d} {aname:4s} LIG Z   1    "
            f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
            f"  1.00 20.00          {sym:>2s}"
        )
    out_pdb.write_text("\n".join(prot_lines + het_lines) + "\nEND\n", encoding="utf-8")


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    forb_pdbs, forb_c30 = load_forbidden()
    print(f"[Track2-2.1] Forbidden exclusions: {len(forb_pdbs)} PDBs, {len(forb_c30)} c30 clusters", flush=True)

    lig_limits = {
        "organic_small_mol": (8, 36),
        "catalytic_metal": (1, 22),
        "covalent": (6, 36),
        "multi_ligand": (6, 48),
        "short_peptide": (12, 65),
    }
    by_mod = defaultdict(list)
    seen_c30 = set()
    for ln in TRAIN_META.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("role") != "train" or r.get("status") != "ok" or int(r.get("tier") or 0) != 1:
            continue
        mod = r.get("modality")
        if mod not in lig_limits:
            continue
        if str(r.get("release_date") or "9999-99-99") > "2025-07-31":
            continue
        res = float(r.get("resolution") or 9.9)
        if res > 2.5:
            continue
        n_res = int(r.get("residues") or 0)
        n_lig = int(r.get("ligand_heavy_atoms") or 0)
        lo, hi = lig_limits[mod]
        if not (80 <= n_res <= 450 and lo <= n_lig <= hi):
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
        by_mod[mod].append({
            "key": r["key"], "pdb_id": pid, "c30_id": c30, "ec1": str(r.get("ec1") or "0"),
            "modality": mod, "resolution": res, "residues": n_res,
            "ligand_heavy_atoms": n_lig, "npz_path": str(npz_p),
        })

    rng = random.Random(SEED)
    for m in QUOTAS:
        rng.shuffle(by_mod[m])
        print(f"  Pool[{m}]: {len(by_mod[m])} clean Tier-1 c30 enzymes (quota={QUOTAS[m]})", flush=True)

    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    v23 = build_from_protocol(proto).to(DEVICE).eval()
    v23.load_state_dict(torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True))
    v23.eval()
    model_sc = load_sc_packer()

    selected = []
    jobs = []
    mod_counts = defaultdict(int)

    with torch.inference_mode():
        # Pass 1: fill quotas in priority order (rare modalities first, organic fills remaining up to TARGET_TOTAL)
        order_mods = ["short_peptide", "multi_ligand", "covalent", "catalytic_metal", "organic_small_mol"]
        for mod in order_mods:
            cap = QUOTAS[mod]
            if mod == "organic_small_mol":
                cap = max(cap, TARGET_TOTAL - len(selected))
            for meta in by_mod[mod]:
                if mod_counts[mod] >= cap or len(selected) >= TARGET_TOTAL:
                    break
                try:
                    rec = load_record(Path(meta["npz_path"]))
                except Exception:
                    continue
                yt = [int(z) for z in rec["Y_t"]]
                if any(z not in ATOMIC_NUM_TO_SYM for z in yt):
                    continue
                if mod == "catalytic_metal" and not any(z in METALS_Z for z in yt):
                    continue

                feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
                valid = feat["mask"].bool() & feat["chain_mask"].bool()
                if int(valid.sum().item()) != int(feat["S"].shape[-1]):
                    continue
                fixed_res = native_pocket_1based(feat)
                if not (6 <= len(fixed_res) <= 22):
                    continue

                enc = v23.encode(feat)
                toks = v23.sample_v2(
                    enc, feat["mask"], valid,
                    samples=SAMPLES_K, inside=T_IN, outside=T_OUT,
                    rounds=ROUNDS, refine_rounds=REFINE, remask_frac=0.2, shell_bonus=SHELL_BONUS,
                    seed=SEED + len(selected),
                )
                wt_S = feat["S"][0].cpu().numpy()
                pkt_0 = [r1 - 1 for r1 in fixed_res]
                seen_sig = set()
                kept = []
                for ci in range(SAMPLES_K):
                    s_np = toks[ci].cpu().numpy()
                    sig = "".join(AA[int(s_np[p])] if int(s_np[p]) < 20 else "X" for p in pkt_0)
                    if sig in seen_sig:
                        continue
                    seen_sig.add(sig)
                    full_seq = "".join(AA[int(x)] if int(x) < 20 else "X" for x in s_np)
                    pkt_rec = float(np.mean([s_np[p] == wt_S[p] for p in pkt_0]))
                    kept.append((ci, s_np, full_seq, sig, pkt_rec))
                    if len(kept) >= KEEP_K:
                        break
                if len(kept) < 3:
                    continue

                enz_jobs = []
                ok = True
                for ci, s_np, full_seq, sig, pkt_rec in kept:
                    sh = sha256_str(full_seq)
                    ukey = f"{mod}_{meta['key']}_c{ci}_{sh[:8]}"
                    out_pdb = PACK_DIR / f"{ukey}.pdb"
                    try:
                        if not out_pdb.is_file():
                            pack_one(model_sc, rec, torch.from_numpy(s_np).long(), PACK_SEED, out_pdb)
                    except Exception:
                        ok = False
                        break
                    enz_jobs.append({
                        "unique_key": ukey,
                        "key": meta["key"],
                        "target_id": meta["key"],
                        "pdb_id": meta["pdb_id"],
                        "c30_id": meta["c30_id"],
                        "ec1": meta["ec1"],
                        "modality": mod,
                        "npz_path": meta["npz_path"],
                        "packed_pdb": str(out_pdb),
                        "fixed_pocket_res_1based": fixed_res,
                        "shell_positions": pkt_0,
                        "candidate_idx": ci,
                        "sequence": full_seq,
                        "pkt_rec": round(pkt_rec, 4),
                    })
                if not ok:
                    continue
                mod_counts[mod] += 1
                selected.append({**meta, "n_pocket": len(fixed_res), "n_cands": len(enz_jobs)})
                jobs.extend(enz_jobs)
                if len(selected) == 1 or len(selected) % 25 == 0 or len(selected) == TARGET_TOTAL:
                    print(f"  [{len(selected)}/{TARGET_TOTAL}] packed={len(jobs)} counts={dict(mod_counts)} ({time.monotonic()-t0:.1f}s)", flush=True)

    JOBS_FILE.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    audit = {
        "n_enzymes": len(selected),
        "n_jobs": len(jobs),
        "per_modality": dict(mod_counts),
        "overlap_pdbs": sum(1 for s in selected if s["pdb_id"] in forb_pdbs),
        "overlap_c30": sum(1 for s in selected if s["c30_id"] in forb_c30),
        "schedule": {"rounds": ROUNDS, "refine": REFINE, "sb": SHELL_BONUS, "T_in": T_IN, "T_out": T_OUT, "ctx": 25},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    AUDIT_FILE.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Track2-2.1: {len(selected)} enzymes, {len(jobs)} packed pockets in {audit['elapsed_s']}s | {dict(mod_counts)}", flush=True)


if __name__ == "__main__":
    main()
