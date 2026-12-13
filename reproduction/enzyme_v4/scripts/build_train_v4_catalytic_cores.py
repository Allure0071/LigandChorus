#!/usr/bin/env python3
"""Stage 5 Step 3: Build 100% Real-DB Verified Catalytic-Core Mask for V4 MmapPool (zero mutation of V3 or /data_raid2/yxhuang)."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data_raid2/yxhuang/catalytic_db_20261209")
from build_train_v3_catalytic_cores import (  # noqa: E402
    AA,
    COVALENT_NUCLEOPHILE_AA,
    METAL_COORDINATING_AA,
    METAL_Z,
    compute_vcb,
    load_biolip_csa_sites,
    load_uniprot_sequences_and_actsites,
    map_ref_sites_to_chain_seq,
)

MMAP_DIR = Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v4_pre202508")
V4_META_JSONL = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/train_enzyme_v4_metadata.jsonl")
DB_DIR = Path("/data_raid2/yxhuang/catalytic_db_20261209")
BIOLIP_GZ = Path("/data_raid2/lyzhao/enzyme_dataset_v2_20261130/meta/BioLiP.txt.gz")
UNIPROT_TSV = DB_DIR / "uniprot_sprot_actsite.tsv.gz"
OUT_DIR = MMAP_DIR / "catalytic_cores"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mmap_meta = [json.loads(l) for l in (MMAP_DIR / "meta.jsonl").open("r", encoding="utf-8") if l.strip()]
    rich_by_key = {}
    with V4_META_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                rich_by_key[r["key"]] = r

    target_pdbs = set()
    for m in mmap_meta:
        r = rich_by_key.get(m["key"], {})
        pid = str(r.get("pdb_id") or m.get("pdb_id") or "").lower()[:4]
        if pid and pid not in ("t2_s", "t2_e", "t2_a") and len(pid) == 4:
            target_pdbs.add(pid)
    print(f"V4 catalytic core scan: {len(mmap_meta):,} entries ({len(target_pdbs):,} Tier-1 PDBs)", flush=True)

    up_sites, up_pdb_map = load_uniprot_sequences_and_actsites(UNIPROT_TSV)
    biolip_entries, biolip_pdb_up = load_biolip_csa_sites(BIOLIP_GZ, target_pdbs)
    print(f"Loaded UniProt ACT_SITE={len(up_sites):,}, BioLiP CSA PDBs={len(biolip_entries):,}", flush=True)

    offsets = np.load(MMAP_DIR / "offsets.npy")
    assert len(mmap_meta) == len(offsets) - 1
    total_res = int(offsets[-1, 0])
    total_atoms = int(offsets[-1, 1])

    X_mm = np.memmap(MMAP_DIR / "X.bin", dtype=np.float32, mode="r", shape=(total_res, 4, 3))
    S_mm = np.memmap(MMAP_DIR / "S.bin", dtype=np.int8, mode="r", shape=(total_res,))
    rm_mm = np.memmap(MMAP_DIR / "residue_mask.bin", dtype=np.uint8, mode="r", shape=(total_res,))
    cl_mm = np.memmap(MMAP_DIR / "chain_labels.bin", dtype=np.int16, mode="r", shape=(total_res,))
    lm_mm = np.memmap(MMAP_DIR / "loss_mask.bin", dtype=np.uint8, mode="r", shape=(total_res,))
    Y_mm = np.memmap(MMAP_DIR / "Y.bin", dtype=np.float32, mode="r", shape=(total_atoms, 3))
    Yt_mm = np.memmap(MMAP_DIR / "Y_t.bin", dtype=np.uint8, mode="r", shape=(total_atoms,))

    cat_mask_all = np.zeros(total_res, dtype=np.uint8)
    stats_covered = 0
    stats_by_tier = Counter()
    stats_cov_by_tier = Counter()
    stats_by_mod = Counter()
    stats_cov_by_mod = Counter()
    stats_by_src = Counter()
    fixed_counts = []
    dropped_dist = 0
    dropped_cap = 0

    jsonl_path = OUT_DIR / "train_v4_catalytic_cores.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for i, m in enumerate(mmap_meta):
            key = m["key"]
            r = rich_by_key.get(key, {})
            tier = int(m.get("tier") or r.get("tier") or 0)
            mod = str(m.get("modality") or r.get("modality") or "")
            ec1 = str(m.get("ec1") or r.get("ec1") or "")
            pid = str(r.get("pdb_id") or m.get("pdb_id") or "").lower()[:4]
            if pid in ("t2_s", "t2_e", "t2_a"):
                pid = ""
            up_direct = str(r.get("uniprot") or "").upper().strip()

            stats_by_tier[f"tier_{tier}"] += 1
            stats_by_mod[mod] += 1

            r0, a0 = int(offsets[i, 0]), int(offsets[i, 1])
            r1, a1 = int(offsets[i + 1, 0]), int(offsets[i + 1, 1])
            L = r1 - r0
            if L <= 0 or a1 <= a0:
                continue

            X = np.array(X_mm[r0:r1], dtype=np.float32)
            S = np.array(S_mm[r0:r1], dtype=np.int16)
            rm = np.array(rm_mm[r0:r1], dtype=np.uint8)
            cl = np.array(cl_mm[r0:r1], dtype=np.int16)
            lm = np.array(lm_mm[r0:r1], dtype=np.uint8)
            Y = np.array(Y_mm[a0:a1], dtype=np.float32)
            Yt = np.array(Yt_mm[a0:a1], dtype=np.int32)

            sup = (rm > 0) & (lm > 0) & (S >= 0) & (S < 20)
            n_sup = int(sup.sum())
            if n_sup < 20:
                continue

            vcb = compute_vcb(X)
            ca = X[:, 1, :]
            d_cb_all = np.linalg.norm(vcb[:, None, :] - Y[None, :, :], axis=-1).min(axis=1)
            d_ca_all = np.linalg.norm(ca[:, None, :] - Y[None, :, :], axis=-1).min(axis=1)

            sup_chains = []
            for cid in np.unique(cl[sup]):
                idx_c = np.where((cl == cid) & (rm > 0) & (S >= 0) & (S < 20))[0]
                if len(idx_c) >= 15:
                    seq_c = "".join(AA[int(S[p])] for p in idx_c)
                    sup_chains.append((idx_c, seq_c))

            found_pos: dict[int, set[str]] = defaultdict(set)

            if pid and pid in biolip_entries:
                for ref_seq, ref_sites in biolip_entries[pid]:
                    for idx_c, seq_c in sup_chains:
                        for op, _aa in map_ref_sites_to_chain_seq(ref_seq, ref_sites, seq_c):
                            gpos = int(idx_c[op])
                            if sup[gpos] and (d_cb_all[gpos] <= 8.5 or d_ca_all[gpos] <= 9.5):
                                found_pos[gpos].add("biolip_csa")
                            elif sup[gpos]:
                                dropped_dist += 1

            cand_ups = set()
            if up_direct:
                cand_ups.add(up_direct)
            if pid:
                cand_ups.update(up_pdb_map.get(pid, set()))
                cand_ups.update(biolip_pdb_up.get(pid, set()))
            for acc in cand_ups:
                if acc not in up_sites:
                    continue
                u_seq, u_sites = up_sites[acc]
                ref_sites = [(p, aa) for p, aa, _ in u_sites]
                for idx_c, seq_c in sup_chains:
                    for op, _aa in map_ref_sites_to_chain_seq(u_seq, ref_sites, seq_c):
                        gpos = int(idx_c[op])
                        if sup[gpos] and (d_cb_all[gpos] <= 8.5 or d_ca_all[gpos] <= 9.5):
                            found_pos[gpos].add("uniprot_actsite")
                        elif sup[gpos]:
                            dropped_dist += 1

            metal_idx = np.where(np.isin(Yt, list(METAL_Z)))[0]
            if metal_idx.size > 0 and mod in ("catalytic_metal", "multi_ligand"):
                Y_met = Y[metal_idx]
                d_cb_met = np.linalg.norm(vcb[:, None, :] - Y_met[None, :, :], axis=-1)
                d_ca_met = np.linalg.norm(ca[:, None, :] - Y_met[None, :, :], axis=-1)
                u_cb = vcb - ca
                u_cb = u_cb / np.clip(np.linalg.norm(u_cb, axis=-1, keepdims=True), 1e-6, None)
                min_m_idx = d_cb_met.argmin(axis=1)
                min_d_cb = d_cb_met[np.arange(L), min_m_idx]
                min_d_ca = d_ca_met[np.arange(L), min_m_idx]
                vec_m = Y_met[min_m_idx] - ca
                u_m = vec_m / np.clip(np.linalg.norm(vec_m, axis=-1, keepdims=True), 1e-6, None)
                cos_m = (u_cb * u_m).sum(axis=-1)
                for gpos in np.where(sup)[0]:
                    if AA[int(S[gpos])] in METAL_COORDINATING_AA:
                        if (min_d_cb[gpos] <= 4.5 and cos_m[gpos] > -0.1) or (min_d_ca[gpos] <= 5.0 and cos_m[gpos] > 0.1):
                            found_pos[int(gpos)].add("crystal_metal_coord")

            if mod == "covalent":
                cand_cov = []
                for gpos in np.where(sup)[0]:
                    if AA[int(S[gpos])] in COVALENT_NUCLEOPHILE_AA and (d_cb_all[gpos] <= 3.8 or d_ca_all[gpos] <= 4.8):
                        cand_cov.append((float(d_cb_all[gpos]), int(gpos)))
                if cand_cov:
                    cand_cov.sort()
                    best_d = cand_cov[0][0]
                    for d_val, gpos in cand_cov[:2]:
                        if d_val <= best_d + 0.5:
                            found_pos[gpos].add("crystal_covalent_anchor")

            if not found_pos:
                continue

            max_allowed = min(12, max(1, int(0.10 * n_sup)))
            if len(found_pos) > max_allowed:
                dropped_cap += 1
                ranked = sorted(found_pos.keys(), key=lambda p: float(d_cb_all[p]))[:max_allowed]
                found_pos = {p: found_pos[p] for p in ranked}

            fixed_sorted = sorted(found_pos.keys())
            for gpos in fixed_sorted:
                cat_mask_all[r0 + gpos] = 1

            srcs = sorted({s for ss in found_pos.values() for s in ss})
            stats_covered += 1
            stats_cov_by_tier[f"tier_{tier}"] += 1
            stats_cov_by_mod[mod] += 1
            for s in srcs:
                stats_by_src[s] += 1
            fixed_counts.append(len(fixed_sorted))

            fout.write(json.dumps({
                "idx": i,
                "key": key,
                "tier": tier,
                "modality": mod,
                "ec1": ec1,
                "sources": srcs,
                "fixed_positions": fixed_sorted,
            }, ensure_ascii=False, separators=(",", ":")) + "\n")

    mask_path = OUT_DIR / "catalytic_mask.bin"
    mask_path.write_bytes(cat_mask_all.tobytes())
    assert mask_path.stat().st_size == (MMAP_DIR / "S.bin").stat().st_size == total_res

    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "total_entries": len(mmap_meta),
        "covered_entries": stats_covered,
        "coverage_rate": round(stats_covered / len(mmap_meta), 4),
        "total_residues": total_res,
        "catalytic_residues_masked": int(cat_mask_all.sum()),
        "mask_bytes": int(mask_path.stat().st_size),
        "mask_sha256": sha256_file(mask_path),
        "by_tier": dict(stats_by_tier),
        "covered_by_tier": dict(stats_cov_by_tier),
        "by_modality": dict(stats_by_mod),
        "covered_by_modality": dict(stats_cov_by_mod),
        "source_counts": dict(stats_by_src),
        "mean_fixed_per_covered": round(float(np.mean(fixed_counts)), 2) if fixed_counts else 0.0,
        "dropped_dist_outliers": dropped_dist,
        "dropped_cap_trimmed": dropped_cap,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
