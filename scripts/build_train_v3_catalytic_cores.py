#!/usr/bin/env python3
"""Phase 2A-1: Build 100% real-database, residue-verified catalytic-core mask for `train_enzyme_v3_31634`.

Zero AI pseudo-labels, zero mutation of original mmap files.
Generates:
  - `catalytic_mask.bin` (uint8, shape (15983619,), 1:1 aligned with `train_enzyme_v3_31634/S.bin` & `offsets.npy`)
  - `train_v3_catalytic_cores.jsonl` (full per-enzyme provenance)
  - `summary.json` (verified coverage statistics + SHA-256)

Verification gates for EVERY mapped catalytic residue:
  1. Sequence alignment to observed chain in `S.bin` with 100% exact AA identity (`AA[S[pos]] == db_aa`)
     and local 11-mer window identity >= 80% (prevents PDB numbering offset bugs).
  2. 3D spatial proximity to active-site ligand (`d_vcb <= 8.5 A` or `d_ca <= 9.5 A`, preventing
     multi-domain false hits on non-liganded domains).
  3. Only supervised (`loss_mask > 0` & `residue_mask > 0`) positions.
  4. Core size sanity cap: `1 <= n_fixed <= 12` and `fixed_frac <= 0.10`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
MMAP_DIR = Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634")
V3_META_JSONL = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/manifests/train_enzyme_v3_metadata.jsonl")
DB_DIR = Path("/data_raid2/yxhuang/catalytic_db_20261209")
BIOLIP_GZ = Path("/data_raid2/lyzhao/enzyme_dataset_v2_20261130/meta/BioLiP.txt.gz")
UNIPROT_TSV = DB_DIR / "uniprot_sprot_actsite.tsv.gz"
OUT_DIR = DB_DIR / "train_v3_catalytic_cores"

# Catalytic metal atomic numbers (Mg, Ca, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Mo, W)
METAL_Z = {12, 20, 23, 24, 25, 26, 27, 28, 29, 30, 42, 74}
METAL_COORDINATING_AA = {"H", "C", "D", "E"}
COVALENT_NUCLEOPHILE_AA = {"C", "S", "T", "K", "H", "D", "E", "Y"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_uniprot_sequences_and_actsites(path: Path):
    """Returns:
      up_sites: dict[acc -> (seq, list[(pos_0based, aa, is_exp)])]
      pdb_to_ups: dict[pdb4 -> set[acc]]
    """
    up_sites: dict[str, tuple[str, list[tuple[int, str, bool]]]] = {}
    pdb_to_ups: dict[str, set[str]] = defaultdict(set)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        i_acc = hdr.index("Entry")
        i_act = hdr.index("Active site")
        i_pdb = hdr.index("PDB")
        i_seq = hdr.index("Sequence")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= max(i_acc, i_act, i_pdb, i_seq):
                continue
            acc = p[i_acc].strip().upper()
            act = p[i_act].strip()
            seq = p[i_seq].strip().upper()
            if not acc or not act or not seq:
                continue
            sites = []
            seen_p = set()
            for seg in act.split("ACT_SITE "):
                seg = seg.strip()
                if not seg:
                    continue
                m = re.match(r"(\d+)", seg)
                if not m:
                    continue
                pos0 = int(m.group(1)) - 1
                if 0 <= pos0 < len(seq) and pos0 not in seen_p:
                    seen_p.add(pos0)
                    is_exp = ("ECO:0000269" in seg) or ("ECO:0000305" in seg) or ("ECO:0007744" in seg)
                    sites.append((pos0, seq[pos0], is_exp))
            if sites:
                up_sites[acc] = (seq, sites)
                if p[i_pdb].strip():
                    for pid in p[i_pdb].split(";"):
                        pid = pid.strip().lower()[:4]
                        if len(pid) == 4:
                            pdb_to_ups[pid].add(acc)
    return up_sites, pdb_to_ups


def load_biolip_csa_sites(path: Path, target_pdbs: set[str]):
    """Load BioLiP CSA catalytic sites + receptor seq ONLY for PDBs present in train_enzyme_v3."""
    pdb_entries: dict[str, list[tuple[str, list[tuple[int, str]]]]] = defaultdict(list)
    pdb_to_ups: dict[str, set[str]] = defaultdict(set)
    seen_seq_sites: dict[str, set[tuple[str, tuple[tuple[int, str], ...]]]] = defaultdict(set)

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 21:
                continue
            pid = p[0].strip().lower()[:4]
            if pid not in target_pdbs:
                continue
            up = p[17].strip().upper()
            if up and len(up) >= 6:
                pdb_to_ups[pid].add(up)
            cat_renum = p[10].strip()
            seq = p[20].strip().upper()
            if not cat_renum or not seq:
                continue
            sites = []
            for tok in cat_renum.split():
                m = re.match(r"^([A-Z])(\d+)$", tok.strip())
                if not m:
                    continue
                aa = m.group(1)
                pos0 = int(m.group(2)) - 1
                if 0 <= pos0 < len(seq) and seq[pos0] == aa:
                    sites.append((pos0, aa))
            if sites:
                sites_t = tuple(sorted(set(sites)))
                sig = (seq, sites_t)
                if sig not in seen_seq_sites[pid]:
                    seen_seq_sites[pid].add(sig)
                    pdb_entries[pid].append((seq, list(sites_t)))
    return pdb_entries, pdb_to_ups


def map_ref_sites_to_chain_seq(
    ref_seq: str,
    ref_sites: list[tuple[int, str]],
    obs_seq: str,
) -> list[tuple[int, str]]:
    """Map 0-based sites from ref_seq onto obs_seq via fast exact/window alignment.
    Guarantees 100% exact AA match and >=80% local 11-mer window identity.
    """
    L_obs = len(obs_seq)
    L_ref = len(ref_seq)
    if L_obs < 15 or L_ref < 15:
        return []

    # Fast path 1: exact identical sequence (covers almost all Tier-2 AFDB entries!)
    if ref_seq == obs_seq:
        return [(p, aa) for p, aa in ref_sites if 0 <= p < L_obs and obs_seq[p] == aa]

    # Fast path 2: exact substring match
    idx = ref_seq.find(obs_seq)
    if idx != -1:
        mapped = []
        for p, aa in ref_sites:
            op = p - idx
            if 0 <= op < L_obs and obs_seq[op] == aa:
                mapped.append((op, aa))
        return mapped
    idx2 = obs_seq.find(ref_seq)
    if idx2 != -1:
        mapped = []
        for p, aa in ref_sites:
            op = p + idx2
            if 0 <= op < L_obs and obs_seq[op] == aa:
                mapped.append((op, aa))
        return mapped

    # General path: local window matching around each catalytic residue (handles N/C truncations & missing loops!)
    mapped = []
    for p, aa in ref_sites:
        if not (0 <= p < L_ref and ref_seq[p] == aa):
            continue
        # Try exact 9-mer -> 7-mer -> 5-mer anchor centered on site, then verify >=80% on 11-mer window
        best_op = None
        best_score = -1.0
        w_l = max(0, p - 5)
        w_r = min(L_ref, p + 6)
        ref_win = ref_seq[w_l:w_r]
        rel_center = p - w_l

        # Collect candidate offsets from exact 5-mer or 4-mer seeds around p
        cand_ops = set()
        for klen in (7, 5):
            half = klen // 2
            s_l = max(0, p - half)
            s_r = min(L_ref, s_l + klen)
            if s_r - s_l < klen:
                continue
            seed = ref_seq[s_l:s_r]
            seed_rel = p - s_l
            start = 0
            while True:
                hit = obs_seq.find(seed, start)
                if hit == -1:
                    break
                op = hit + seed_rel
                if 0 <= op < L_obs and obs_seq[op] == aa:
                    cand_ops.add(op)
                start = hit + 1
            if cand_ops:
                break

        # Fallback: try shifted 5-mers immediately left/right of p (in case of 1 point mutation right next to active site)
        if not cand_ops:
            for s_l in (p - 6, p + 1):
                s_r = s_l + 5
                if 0 <= s_l and s_r <= L_ref:
                    seed = ref_seq[s_l:s_r]
                    seed_rel = p - s_l
                    start = 0
                    while True:
                        hit = obs_seq.find(seed, start)
                        if hit == -1:
                            break
                        op = hit + seed_rel
                        if 0 <= op < L_obs and obs_seq[op] == aa:
                            cand_ops.add(op)
                        start = hit + 1

        for op in cand_ops:
            # Verify 11-mer window identity around op
            o_l = op - rel_center
            o_r = o_l + len(ref_win)
            if o_l < 0 or o_r > L_obs:
                # clip both
                dl = max(0, -o_l)
                dr = max(0, o_r - L_obs)
                rw = ref_win[dl : len(ref_win) - dr]
                ow = obs_seq[o_l + dl : o_r - dr]
            else:
                rw = ref_win
                ow = obs_seq[o_l:o_r]
            if len(rw) < 6:
                continue
            ident = sum(1 for a, b in zip(rw, ow) if a == b) / len(rw)
            if ident >= 0.80 and ident > best_score:
                best_score = ident
                best_op = op

        if best_op is not None:
            mapped.append((best_op, aa))
    return mapped


def compute_vcb(X_bb: np.ndarray) -> np.ndarray:
    """Compute virtual C-beta from [L, 4, 3] (N, CA, C, O) backbone coordinates."""
    N = X_bb[:, 0, :]
    CA = X_bb[:, 1, :]
    C = X_bb[:, 2, :]
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 2A-1: Building 100% Real-DB Verified Catalytic-Core Index for train_enzyme_v3_31634 ===", flush=True)

    # Load mmap metadata + rich metadata (for uniprot IDs)
    mmap_meta = [json.loads(l) for l in (MMAP_DIR / "meta.jsonl").open("r", encoding="utf-8") if l.strip()]
    rich_by_key = {}
    with V3_META_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                rich_by_key[r["key"]] = r
    assert len(mmap_meta) == 31634, f"Expected 31634 mmap records, got {len(mmap_meta)}"

    target_pdbs = set()
    for m in mmap_meta:
        r = rich_by_key.get(m["key"], {})
        pid = str(r.get("pdb_id") or m.get("pdb_id") or "").lower()[:4]
        if pid and pid != "t2_s" and pid != "t2_e" and len(pid) == 4:
            target_pdbs.add(pid)
    print(f"  Loaded 31,634 mmap entries ({len(target_pdbs):,} unique Tier-1 PDBs)", flush=True)

    up_sites, up_pdb_map = load_uniprot_sequences_and_actsites(UNIPROT_TSV)
    print(f"  Loaded UniProt reviewed ACT_SITE: {len(up_sites):,} entries", flush=True)

    biolip_entries, biolip_pdb_up = load_biolip_csa_sites(BIOLIP_GZ, target_pdbs)
    print(f"  Loaded BioLiP CSA catalytic sites for train PDBs: {len(biolip_entries):,} PDBs", flush=True)

    # Open mmap arrays read-only
    offsets = np.load(MMAP_DIR / "offsets.npy")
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

    stats_total = 0
    stats_covered = 0
    stats_by_tier = Counter()
    stats_cov_by_tier = Counter()
    stats_by_mod = Counter()
    stats_cov_by_mod = Counter()
    stats_by_src = Counter()
    fixed_counts = []
    dropped_dist = 0
    dropped_cap = 0

    jsonl_path = OUT_DIR / "train_v3_catalytic_cores.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for i, m in enumerate(mmap_meta):
            stats_total += 1
            key = m["key"]
            r = rich_by_key.get(key, {})
            tier = int(m.get("tier") or r.get("tier") or 0)
            mod = str(m.get("modality") or r.get("modality") or "")
            ec1 = str(m.get("ec1") or r.get("ec1") or "")
            pid = str(r.get("pdb_id") or "").lower()[:4]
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
            # Pairwise distance to all ligand atoms: [L, A]
            d_cb_all = np.linalg.norm(vcb[:, None, :] - Y[None, :, :], axis=-1).min(axis=1)
            d_ca_all = np.linalg.norm(ca[:, None, :] - Y[None, :, :], axis=-1).min(axis=1)

            # Group supervised chains for sequence matching
            sup_chains = []
            for cid in np.unique(cl[sup]):
                idx_c = np.where((cl == cid) & (rm > 0) & (S >= 0) & (S < 20))[0]
                if len(idx_c) >= 15:
                    seq_c = "".join(AA[int(S[p])] for p in idx_c)
                    sup_chains.append((idx_c, seq_c))

            found_pos: dict[int, set[str]] = defaultdict(set)

            # 1) L1C: BioLiP CSA catalytic sites (exact PDB match)
            if pid and pid in biolip_entries:
                for ref_seq, ref_sites in biolip_entries[pid]:
                    for idx_c, seq_c in sup_chains:
                        for op, aa in map_ref_sites_to_chain_seq(ref_seq, ref_sites, seq_c):
                            gpos = int(idx_c[op])
                            if sup[gpos] and (d_cb_all[gpos] <= 8.5 or d_ca_all[gpos] <= 9.5):
                                found_pos[gpos].add("biolip_csa")
                            elif sup[gpos]:
                                dropped_dist += 1

            # 2) L1B: UniProt reviewed ACT_SITE (direct UniProt or PDB->UniProt)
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
                exp_set = {p for p, _, is_exp in u_sites if is_exp}
                for idx_c, seq_c in sup_chains:
                    for op, aa in map_ref_sites_to_chain_seq(u_seq, ref_sites, seq_c):
                        gpos = int(idx_c[op])
                        if sup[gpos] and (d_cb_all[gpos] <= 8.5 or d_ca_all[gpos] <= 9.5):
                            found_pos[gpos].add("uniprot_actsite")
                        elif sup[gpos]:
                            dropped_dist += 1

            # 3) L2A: Direct catalytic metal coordination (H/C/D/E pointing toward catalytic metal ion)
            metal_idx = np.where(np.isin(Yt, list(METAL_Z)))[0]
            if metal_idx.size > 0 and (mod == "catalytic_metal" or mod == "multi_ligand"):
                Y_met = Y[metal_idx]
                d_cb_met = np.linalg.norm(vcb[:, None, :] - Y_met[None, :, :], axis=-1)
                d_ca_met = np.linalg.norm(ca[:, None, :] - Y_met[None, :, :], axis=-1)
                # Sidechain direction check: cos(u_cb, u_to_metal) > 0.0
                u_cb = vcb - ca
                u_cb = u_cb / np.clip(np.linalg.norm(u_cb, axis=-1, keepdims=True), 1e-6, None)
                min_m_idx = d_cb_met.argmin(axis=1)
                min_d_cb = d_cb_met[np.arange(L), min_m_idx]
                min_d_ca = d_ca_met[np.arange(L), min_m_idx]
                vec_m = Y_met[min_m_idx] - ca
                u_m = vec_m / np.clip(np.linalg.norm(vec_m, axis=-1, keepdims=True), 1e-6, None)
                cos_m = (u_cb * u_m).sum(axis=-1)

                for gpos in np.where(sup)[0]:
                    aa = AA[int(S[gpos])]
                    if aa not in METAL_COORDINATING_AA:
                        continue
                    if (min_d_cb[gpos] <= 4.5 and cos_m[gpos] > -0.1) or (min_d_ca[gpos] <= 5.0 and cos_m[gpos] > 0.1):
                        found_pos[int(gpos)].add("crystal_metal_coord")

            # 4) L2B: Direct covalent attachment residue (closest reactive residue to covalent ligand)
            if mod == "covalent":
                cand_cov = []
                for gpos in np.where(sup)[0]:
                    aa = AA[int(S[gpos])]
                    if aa in COVALENT_NUCLEOPHILE_AA and (d_cb_all[gpos] <= 3.8 or d_ca_all[gpos] <= 4.8):
                        cand_cov.append((float(d_cb_all[gpos]), int(gpos)))
                if cand_cov:
                    cand_cov.sort()
                    best_d = cand_cov[0][0]
                    for d_val, gpos in cand_cov[:2]:
                        if d_val <= best_d + 0.5:
                            found_pos[gpos].add("crystal_covalent_anchor")

            if not found_pos:
                continue

            # Sanity cap: keep at most 12 closest-to-ligand catalytic residues and <= 10% of chain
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
                "fixed_positions_0based": fixed_sorted,
                "fixed_aas": [AA[int(S[p])] for p in fixed_sorted],
                "min_lig_dist_cb_A": round(float(min(d_cb_all[p] for p in fixed_sorted)), 2),
                "fixed_frac": round(len(fixed_sorted) / n_sup, 5),
            }) + "\n")

            if (i + 1) % 5000 == 0:
                print(f"  Processed {i+1:,}/31,634 | verified_covered={stats_covered:,} ({stats_covered*100/(i+1):.1f}%)", flush=True)

    mask_path = OUT_DIR / "catalytic_mask.bin"
    cat_mask_all.tofile(mask_path)

    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "total_enzymes": stats_total,
        "verified_covered_enzymes": stats_covered,
        "verified_coverage_pct": round(stats_covered * 100.0 / max(stats_total, 1), 2),
        "total_catalytic_residues_marked": int(cat_mask_all.sum()),
        "fixed_count_mean": round(float(np.mean(fixed_counts)), 2) if fixed_counts else 0.0,
        "fixed_count_median": float(np.median(fixed_counts)) if fixed_counts else 0.0,
        "fixed_count_p90": float(np.percentile(fixed_counts, 90)) if fixed_counts else 0.0,
        "by_tier": {
            k: {"total": stats_by_tier[k], "covered": stats_cov_by_tier[k], "pct": round(stats_cov_by_tier[k] * 100.0 / max(stats_by_tier[k], 1), 2)}
            for k in sorted(stats_by_tier)
        },
        "by_modality": {
            k: {"total": stats_by_mod[k], "covered": stats_cov_by_mod[k], "pct": round(stats_cov_by_mod[k] * 100.0 / max(stats_by_mod[k], 1), 2)}
            for k in sorted(stats_by_mod)
        },
        "by_source_hits": dict(sorted(stats_by_src.items())),
        "dropped_dist_gt_8p5A": dropped_dist,
        "capped_entries": dropped_cap,
        "catalytic_mask_bin": str(mask_path),
        "catalytic_mask_bytes": mask_path.stat().st_size,
        "catalytic_mask_sha256": sha256_file(mask_path),
        "jsonl_path": str(jsonl_path),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== Phase 2A-1 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
