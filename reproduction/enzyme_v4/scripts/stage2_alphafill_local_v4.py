#!/usr/bin/env python3
"""Exact AlphaFill Strict Local-Superposition Transplant Engine for Enzyme Dataset V3 (Tier-2).

Implements the Hekkelman et al. (Nature Methods 2023) AlphaFill strict transplantation protocol locally
using:
  - Verified, zero-leakage Tier-1 experimental holo-enzyme NPZs as donors (0.0% donor eval leakage by construction),
  - MMseqs2 >=25% sequence alignments with exact CIGAR residue correspondences,
  - AlphaFold DB v6 target structures (streamed from Google Cloud / EBI CDN with zero rate limiting).

Enforces EVERY locked V3 Tier-2 strict quality gate:
  1. Aligned pocket C-alpha Kabsch SVD local_rmsd <= 1.0 A (>=6 aligned pocket pairs; >=4 for catalytic metal).
  2. Transplant Clash Score (TCS) <= 0.64 A (RMS VdW overlap against target heavy atoms within 4.0 A).
  3. Mean AlphaFold pocket pLDDT >= 85.0.
  4. Native side-chain contact gate (>=4 residues <5.0 A organic; >=2 N/O/S <=3.0 A & >=3 <5.0 A metal).
  5. LigandChorus structure_to_feature_dict + load_record(allow_pickle=False) verification.
"""

import argparse
import concurrent.futures
import gzip
import json
import math
import pathlib
import re
import sys
import time
from collections import Counter, defaultdict

import gemmi
import numpy as np

sys.path.insert(0, "/data_raid2/lyzhao/projects/LigandChorus")
from ligandchorus.features import load_record, structure_to_feature_dict

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}
THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
BACKBONE_ATOMS = ("N", "CA", "C", "O")
BACKBONE_SET = {"N", "CA", "C", "O", "OXT"}
VDW_RADII = {
    1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 11: 2.27, 12: 1.30,
    15: 1.80, 16: 1.80, 17: 1.75, 19: 2.75, 20: 1.35, 23: 1.35, 25: 1.35,
    26: 1.35, 27: 1.35, 28: 1.35, 29: 1.35, 30: 1.35, 34: 1.90, 35: 1.85,
    42: 1.45, 53: 1.98, 74: 1.45,
}
METALS_Z = {12, 20, 23, 25, 26, 27, 28, 29, 30, 42, 74}
CIGAR_RE = re.compile(r"(\d+)([MID])")


def parse_cigar_pairs(qstart_1: int, tstart_1: int, cigar: str) -> list[tuple[int, int]]:
    """Return 0-indexed aligned residue pairs (q_idx, t_idx) from MMseqs2 CIGAR."""
    qi = qstart_1 - 1
    ti = tstart_1 - 1
    pairs = []
    for n_str, op in CIGAR_RE.findall(cigar):
        n = int(n_str)
        if op == "M":
            for k in range(n):
                pairs.append((qi + k, ti + k))
            qi += n
            ti += n
        elif op == "I":
            qi += n
        elif op == "D":
            ti += n
    return pairs


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    """Optimal rigid transform (R, t) minimizing ||P @ R.T + t - Q||_F."""
    pc = P.mean(axis=0)
    qc = Q.mean(axis=0)
    P0 = P - pc
    Q0 = Q - qc
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = qc - pc @ R.T
    aligned = P @ R.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))
    return R, t, rmsd


def compute_tcs(lig_xyz: np.ndarray, lig_z: np.ndarray, prot_xyz: np.ndarray, prot_z: np.ndarray) -> float:
    """AlphaFill Transplant Clash Score (RMS VdW overlap for heavy atom pairs within 4.0 A)."""
    if prot_xyz.shape[0] == 0 or lig_xyz.shape[0] == 0:
        return 99.0
    # Bounding-box pre-filter for speed
    lo = lig_xyz.min(axis=0) - 4.1
    hi = lig_xyz.max(axis=0) + 4.1
    m = np.all((prot_xyz >= lo) & (prot_xyz <= hi), axis=1)
    if not np.any(m):
        return 0.0
    px = prot_xyz[m]
    pz = prot_z[m]
    diff = lig_xyz[:, None, :] - px[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    li, pi = np.where(d2 <= 16.0)  # <= 4.0 A
    if len(li) == 0:
        return 0.0
    d = np.sqrt(d2[li, pi])
    r_l = np.array([VDW_RADII.get(int(z), 1.70) for z in lig_z[li]], dtype=np.float32)
    r_p = np.array([VDW_RADII.get(int(z), 1.70) for z in pz[pi]], dtype=np.float32)
    # Metal-N/O/S coordination allowance (-0.45 A) as in AlphaFill
    is_coord = np.isin(lig_z[li], list(METALS_Z)) & np.isin(pz[pi], [7, 8, 16])
    r_sum = r_l + r_p - np.where(is_coord, 0.45, 0.0)
    ov = np.maximum(0.0, r_sum - d)
    return float(np.sqrt(np.mean(ov * ov)))


def parse_afdb_structure(path: pathlib.Path):
    """Parse AFDB v6 PDB/CIF into backbone, pLDDT, side-chain & all-heavy atom arrays."""
    st = gemmi.read_structure(str(path))
    model = st[0]
    for chain in model:
        poly = chain.get_polymer()
        if len(poly) < 50:
            continue
        bb_list, aa_list, plddt_list = [], [], []
        sc_xyz_list, sc_z_list = [], []
        all_xyz, all_z = [], []
        for res in poly:
            bb = []
            ca_p = None
            ok = True
            for aname in BACKBONE_ATOMS:
                a = res.find_atom(aname, "*")
                if a is None:
                    ok = False
                    break
                xyz = (float(a.pos.x), float(a.pos.y), float(a.pos.z))
                if not all(math.isfinite(v) for v in xyz):
                    ok = False
                    break
                bb.append(xyz)
                if aname == "CA":
                    ca_p = float(a.b_iso)
            if not ok or ca_p is None:
                continue
            one = THREE_TO_ONE.get(res.name.upper())
            aa_idx = AA_TO_IDX[one] if one is not None else 20
            s_xyz, s_z = [], []
            for a in res:
                if a.is_hydrogen() or a.element.atomic_number <= 1:
                    continue
                xyz = (float(a.pos.x), float(a.pos.y), float(a.pos.z))
                if not all(math.isfinite(v) for v in xyz):
                    continue
                zn = int(a.element.atomic_number)
                all_xyz.append(xyz)
                all_z.append(zn)
                if a.name not in BACKBONE_SET:
                    s_xyz.append(xyz)
                    s_z.append(zn)
            bb_list.append(bb)
            aa_list.append(aa_idx)
            plddt_list.append(ca_p)
            sc_xyz_list.append(np.asarray(s_xyz, dtype=np.float32) if s_xyz else np.zeros((0, 3), dtype=np.float32))
            sc_z_list.append(np.asarray(s_z, dtype=np.int32) if s_z else np.zeros((0,), dtype=np.int32))
        if bb_list:
            X = np.asarray(bb_list, dtype=np.float32)
            S = np.asarray(aa_list, dtype=np.int64)
            plddt = np.asarray(plddt_list, dtype=np.float32)
            valid_frac = float(np.mean(S < 20))
            return (
                X, S, plddt, valid_frac, sc_xyz_list, sc_z_list,
                np.asarray(all_xyz, dtype=np.float32), np.asarray(all_z, dtype=np.int32),
            )
    return None


def compute_pocket_contacts(sc_xyz_list, sc_z_list, plddt: np.ndarray, Y: np.ndarray):
    p_idx = []
    coord_nos_3a = 0
    for i, (sx, sz) in enumerate(zip(sc_xyz_list, sc_z_list)):
        if sx.shape[0] == 0:
            continue
        diff = sx[:, None, :] - Y[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=-1))
        if float(dists.min()) < 5.0:
            p_idx.append(i)
        nos = (sz == 7) | (sz == 8) | (sz == 16)
        if np.any(nos):
            coord_nos_3a += int((dists[nos].min(axis=1) <= 3.0).sum())
    mean_p = float(plddt[p_idx].mean()) if p_idx else 0.0
    return p_idx, mean_p, coord_nos_3a


# Global donor cache per worker process (lazy loaded, tiny ~10 KB per donor)
_DONOR_CACHE = {}
_V3_ROOT = None
_DONOR_META = {}


def init_worker(v3_root_str: str, donor_meta: dict):
    global _V3_ROOT, _DONOR_META
    _V3_ROOT = pathlib.Path(v3_root_str)
    _DONOR_META = donor_meta


def load_donor(donor_key: str, donor_ch: int):
    ck = (donor_key, donor_ch)
    if ck in _DONOR_CACHE:
        return _DONOR_CACHE[ck]
    dm = _DONOR_META.get(donor_key)
    if not dm:
        return None
    p = pathlib.Path(dm["abs_npz_path"]) if "abs_npz_path" in dm else (_V3_ROOT / dm["npz_relpath"])
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=False)
    cl = z["chain_labels"]
    idx = np.where(cl == donor_ch)[0]
    if len(idx) < 50:
        return None
    ca = z["X"][idx, 1, :].astype(np.float32)
    Y = z["Y"].astype(np.float32)
    Y_t = z["Y_t"].astype(np.int64)
    # Donor pocket C-alphas within 8.0 A of donor ligand (equiv to AlphaFill 6 A heavy-atom shell)
    d_ca = np.sqrt(np.sum((ca[:, None, :] - Y[None, :, :]) ** 2, axis=-1)).min(axis=1)
    pkt_set = set(np.where(d_ca <= 8.0)[0].tolist())
    val = (ca, Y, Y_t, pkt_set, dm)
    if len(_DONOR_CACHE) < 4000:
        _DONOR_CACHE[ck] = val
    return val


def process_one_target(task):
    rec, hits, af_dir_str, out_dir_str = task
    eid = rec["id"]
    uni = rec["uniprot"]
    af_dir = pathlib.Path(af_dir_str)
    af_file = None
    for ext in (".pdb.gz", ".cif.gz", ".pdb", ".cif"):
        cand = af_dir / f"AF-{uni}-F1-model_v6{ext}"
        if cand.is_file():
            af_file = cand
            break
    if af_file is None:
        return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_missing_afdb_v6"}

    try:
        parsed = parse_afdb_structure(af_file)
        if parsed is None:
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_bad_afdb_parse"}
        X, S, plddt, valid_frac, sc_xyz, sc_z, prot_xyz, prot_z = parsed
        L = X.shape[0]
        if not (80 <= L <= 800) or valid_frac < 0.95:
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_len_or_aa"}
        target_ca = X[:, 1, :]

        # Try top MMseqs2 hits (preferring organic/multi-ligand donors first, then lowest local_rmsd)
        best_result = None
        last_reason = "drop_no_pocket_alignment"
        for h in hits:
            d_key, d_ch_str = h["target"].split("|")
            d_ch = int(d_ch_str)
            donor = load_donor(d_key, d_ch)
            if donor is None:
                continue
            d_ca, d_Y, d_Yt, d_pkt_set, dm = donor
            pairs = parse_cigar_pairs(h["qstart"], h["tstart"], h["cigar"])
            pkt_pairs = [(qi, ti) for qi, ti in pairs if (ti in d_pkt_set and 0 <= qi < L and 0 <= ti < len(d_ca))]
            is_metal_only = (d_Y.shape[0] == 1 and int(d_Yt[0]) in METALS_Z)
            min_pairs = 4 if is_metal_only else 6
            if len(pkt_pairs) < min_pairs:
                last_reason = "drop_few_aligned_pocket_res"
                continue
            q_idx = [p[0] for p in pkt_pairs]
            t_idx = [p[1] for p in pkt_pairs]
            R, t_vec, local_rmsd = kabsch_align(d_ca[t_idx], target_ca[q_idx])
            if local_rmsd > 1.0:
                last_reason = "drop_local_rmsd_gt1"
                continue

            Y_new = (d_Y @ R.T + t_vec).astype(np.float32)
            tcs = compute_tcs(Y_new, d_Yt, prot_xyz, prot_z)
            if tcs > 0.64:
                last_reason = "drop_tcs_gt064"
                continue

            p_idx, p_plddt, nos3 = compute_pocket_contacts(sc_xyz, sc_z, plddt, Y_new)
            if p_plddt < 85.0:
                last_reason = "drop_pocket_plddt_lt85"
                continue
            if is_metal_only:
                if not (nos3 >= 2 and 3 <= len(p_idx) <= 45):
                    last_reason = "drop_metal_coord"
                    continue
            else:
                if not (4 <= len(p_idx) <= 45):
                    last_reason = "drop_pocket_contact_count"
                    continue

            # Rank: organic/multi-ligand > metal-only, then lowest local_rmsd, then lowest TCS
            sc = (0 if is_metal_only else 1, -local_rmsd, -tcs, h["fident"])
            if best_result is None or sc > best_result[0]:
                best_result = (sc, Y_new, d_Yt, p_idx, p_plddt, nos3, local_rmsd, tcs, h, dm, is_metal_only)

        if best_result is None:
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": last_reason}

        _, Y_new, Y_t, p_idx, p_plddt, nos3, local_rmsd, tcs, h, dm, is_metal_only = best_result
        residue_mask = np.ones((L,), dtype=np.float32)
        chain_labels = np.zeros((L,), dtype=np.int64)
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y_new))):
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_nonfinite"}

        feats = structure_to_feature_dict(
            {"X": X, "S": S, "Y": Y_new, "Y_t": Y_t, "residue_mask": residue_mask, "chain_labels": chain_labels},
            "cpu",
        )
        if not bool(np.isfinite(feats["X"].numpy()).all() and np.isfinite(feats["Y"].numpy()).all()):
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_feature_nonfinite"}

        out_dir = pathlib.Path(out_dir_str)
        npz_name = f"{eid}.npz"
        npz_path = out_dir / npz_name
        np.savez_compressed(
            npz_path,
            X=X, S=S, Y=Y_new, Y_t=Y_t,
            residue_mask=residue_mask, chain_labels=chain_labels,
        )
        _ = load_record(npz_path)

        return {
            **rec,
            "status": "ok",
            "role": "train",
            "tier": 2,
            "sample_weight": float(rec.get("sample_weight", 0.5)),
            "key": eid,
            "npz_relpath": f"{out_dir.name}/{npz_name}",
            "residues": int(L),
            "known_residues": int(((S >= 0) & (S < 20)).sum()),
            "num_chains": 1,
            "target_chain_labels": [0],
            "primary_target_chain_label": 0,
            "primary_target_chain_len": int(L),
            "pocket_positions_global": [int(i) for i in p_idx],
            "pocket_positions_count": int(len(p_idx)),
            "pocket_plddt": round(p_plddt, 2),
            "coord_nos_3a": int(nos3),
            "ligand_ccd": dm.get("ligand_ccd", dm.get("lig_sig", "")),
            "ligand_heavy_atoms": int(Y_new.shape[0]),
            "ligand_has_carbon": bool(np.any(Y_t == 6)),
            "modality": ("catalytic_metal" if is_metal_only else ("short_peptide" if dm.get("modality") == "short_peptide" else ("multi_ligand" if dm.get("modality") == "multi_ligand" else "organic_small_mol"))),
            "local_rmsd": round(local_rmsd, 4),
            "tcs": round(tcs, 4),
            "donor_key": dm["key"],
            "donor_pdbs": [dm["pdb_id"]],
            "donor_seq_id": round(float(h["fident"]), 4),
            "afdb_version": "v6",
        }
    except Exception as exc:
        return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": f"error:{type(exc).__name__}:{str(exc)[:100]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-root", type=pathlib.Path, default=pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213"))
    ap.add_argument("--afdb-dir", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.monotonic()
    man_s1 = args.v4_root / "stage1"
    out_dir = args.v4_root / "npz_new_t2"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = args.v4_root / "logs/results_new_t2.jsonl"

    # Load unified verified zero-leakage Tier-1 donor metadata
    donor_meta = json.loads((args.v4_root / "tmp/v4_donor_meta.json").read_text(encoding="utf-8"))
    print(f"Loaded {len(donor_meta):,} verified zero-leakage Tier-1 holo donors.", flush=True)

    # Load MMseqs2 donor hits
    hits_by_q = defaultdict(list)
    with gzip.open(args.v4_root / "tmp/v4_t2_donor_hits.tsv.gz", "rt") as f:
        for l in f:
            p = l.rstrip("\n").split("\t")
            if len(p) >= 11:
                hits_by_q[p[0]].append({
                    "target": p[1], "fident": float(p[2]), "alnlen": int(p[3]),
                    "qstart": int(p[4]), "qend": int(p[5]),
                    "tstart": int(p[6]), "tend": int(p[7]),
                    "cigar": p[8], "bits": float(p[10]),
                })

    # Preserve already-ok Tier-2 NPZs from earlier AlphaFill run
    already_ok = {}
    if res_path.exists():
        for l in res_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("status") == "ok" and (args.v4_root / r["npz_relpath"]).is_file():
                already_ok[r["id"]] = r
    print(f"Preserved {len(already_ok):,} existing Tier-2 NPZs.", flush=True)

    prim_all = [json.loads(l) for l in (man_s1 / "v4_new_tier2_a_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prim_af = [r for r in prim_all if r.get("src") != "covpdb_af3" and r["id"] not in already_ok]
    bkps_all = [json.loads(l) for l in (man_s1 / "v4_new_tier2_a_backups.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    prim_tasks = [(r, hits_by_q[r["id"]], str(args.afdb_dir), str(out_dir)) for r in prim_af if r["id"] in hits_by_q]
    print(f"Primary Tier-2 with >=25% donor hit: {len(prim_tasks):,}/{len(prim_af):,}", flush=True)

    final_rows = list(already_ok.values())
    fam_deficit = Counter(r["c30_id"] for r in prim_af if r["id"] not in hits_by_q)

    ok_cnt = drop_cnt = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(str(args.v4_root), donor_meta)) as ex:
        for i, res in enumerate(ex.map(process_one_target, prim_tasks, chunksize=32), 1):
            final_rows.append(res)
            if res.get("status") == "ok":
                ok_cnt += 1
            else:
                drop_cnt += 1
                fam_deficit[res["c30_id"]] += 1
            if i % 2000 == 0 or i == len(prim_tasks):
                rate = i / max(time.monotonic() - t0, 1e-3)
                print(f"[LocalAlphaFill/primary] {i:,}/{len(prim_tasks):,} | ok={ok_cnt:,} ({100*ok_cnt/i:.1f}%) | drop={drop_cnt:,} | {rate:.1f}/s", flush=True)

        # Phase 2: Backup promotion for deficit families
        by_fam_bkp = defaultdict(list)
        for b in bkps_all:
            if b["id"] not in already_ok and b["id"] in hits_by_q:
                by_fam_bkp[b["c30_id"]].append(b)
        bkp_tasks = []
        for cid, d in fam_deficit.items():
            if d > 0 and cid in by_fam_bkp:
                by_fam_bkp[cid].sort(key=lambda x: x.get("backup_rank", 0))
                for b in by_fam_bkp[cid][: d + 1]:
                    bkp_tasks.append((b, hits_by_q[b["id"]], str(args.afdb_dir), str(out_dir)))
        print(f"\n[LocalAlphaFill/backup] Promoting {len(bkp_tasks):,} backups across {sum(1 for d in fam_deficit.values() if d>0):,} deficit families", flush=True)
        b_ok = b_drop = 0
        for i, res in enumerate(ex.map(process_one_target, bkp_tasks, chunksize=32), 1):
            final_rows.append(res)
            if res.get("status") == "ok":
                b_ok += 1
            else:
                b_drop += 1
            if i % 1000 == 0 or i == len(bkp_tasks):
                print(f"[LocalAlphaFill/backup] {i:,}/{len(bkp_tasks):,} | ok={b_ok:,} | drop={b_drop:,}", flush=True)

    with res_path.open("w", encoding="utf-8") as fout:
        for r in final_rows:
            fout.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    st_cnt = Counter(r.get("status", "unknown") for r in final_rows)
    print(f"\n=== LOCAL ALPHAFILL STRICT COMPLETE in {time.monotonic()-t0:.1f}s ===", flush=True)
    for k, v in st_cnt.most_common():
        print(f"  {k:40s}: {v:,}", flush=True)


if __name__ == "__main__":
    main()
