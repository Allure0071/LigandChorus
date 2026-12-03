#!/usr/bin/env python3
"""Stage 2/3 Tier-2 AlphaFill Strict Builder for Enzyme Dataset V3 (Official Rsync + Local Parallel Gemmi).

Pipeline:
1. Official AlphaFill rsync (--files-from, sharded) fetches ONLY the targeted primary + backup
   `{u[:2]}/AF-{u}-F1-filled_v4.cif.json` files (zero REST API rate limits).
2. Local multi-core JSON pre-filter enforces:
   - Donor PDB zero-leakage (rejects any transplant whose hit.pdb_id is in protected_eval_pdbs_v3.json).
   - Strict geometric quality: local_rmsd <= 1.0 A AND clash.score (TCS) <= 0.64 A.
   - Biological non-artifact ligand only (excludes NA/K/CL/SO4/PO4/GOL/EDO/PEG/NO3/buffers).
3. Official AlphaFill rsync fetches ONLY passing `.cif.gz` files.
4. Local ProcessPoolExecutor(workers) parses `.cif.gz` via gemmi, enforces:
   - Pocket AlphaFold pLDDT >= 85.0,
   - Native side-chain contact gate (>=4 res <5.0 A organic; >=2 N/O/S <=3.0 A & >=3 res <5.0 A metal),
   - LigandChorus structure_to_feature_dict + load_record(allow_pickle=False),
   and automatically promotes per-family backups whenever any primary drops.
"""

import argparse
import concurrent.futures
import gzip
import json
import math
import pathlib
import subprocess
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
COCATALYTIC_METALS = {"ZN", "MG", "MN", "FE", "FE2", "CA", "CU", "CU1", "CO", "3CO", "NI", "3NI", "MO", "W", "V"}
ARTIFACTS = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "DMS", "ACT", "ACY",
    "CL", "NA", "K", "BR", "IOD", "NO3", "FMT", "MES", "TRS", "EPE", "CIT", "MPD",
    "PG4", "1PE", "2PE", "P6G", "BCT", "UNX", "UNL", "ACE", "NH2", "NME", "BME",
    "DTT", "EOH", "IPA", "MRD", "NHE", "POP", "TBU", "FLC", "TAR", "MLI", "OXL", "MLA",
}


def rsync_files_sharded(rel_paths: list[str], dest_dir: pathlib.Path, tmp_dir: pathlib.Path, n_shards: int, tag: str):
    """Download explicit relative paths from rsync://rsync.alphafill.eu/alphafill/ using sharded --files-from."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    todo = [rp for rp in sorted(set(rel_paths)) if not (dest_dir / rp).is_file()]
    print(f"[rsync/{tag}] Total requested={len(set(rel_paths)):,}, already present={len(set(rel_paths))-len(todo):,}, to fetch={len(todo):,}", flush=True)
    if not todo:
        return

    # Chunk into batches of ~1,500 files per rsync invocation so progress streams steadily & retries are granular
    batch_size = 1500
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]

    def run_batch_rsync(b_idx: int, items: list[str]):
        flist = tmp_dir / f"rsync_{tag}_b{b_idx}.txt"
        flist.write_text("\n".join(items) + "\n", encoding="utf-8")
        for attempt in range(3):
            res = subprocess.run(
                [
                    "rsync", "-az", "--no-perms", "--no-owner", "--no-group",
                    "--ignore-missing-args", "--timeout=60",
                    f"--files-from={flist}",
                    "rsync://rsync.alphafill.eu/alphafill/",
                    str(dest_dir) + "/",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            # rsync exit 0 (ok) or 23/24 (partial transfer because some UniProts not in AlphaFill v4) are normal
            if res.returncode in (0, 23, 24):
                got = sum(1 for rp in items if (dest_dir / rp).is_file())
                return b_idx, len(items), got, res.returncode
            time.sleep(2.0 * (attempt + 1))
        got = sum(1 for rp in items if (dest_dir / rp).is_file())
        return b_idx, len(items), got, -1

    t0 = time.monotonic()
    done_files = 0
    got_files = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_shards) as ex:
        futs = [ex.submit(run_batch_rsync, i, b) for i, b in enumerate(batches)]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            b_idx, n_req, n_got, rc = fut.result()
            done_files += n_req
            got_files += n_got
            rate = got_files / max(time.monotonic() - t0, 1e-3)
            print(f"[rsync/{tag}] batch {k}/{len(batches)} | done={done_files:,}/{len(todo):,} | fetched={got_files:,} ({rate:.1f} files/s, rc={rc}, {time.monotonic()-t0:.1f}s)", flush=True)


def screen_json_file(args_tuple):
    rec, af_dir_str, protected_pdbs = args_tuple
    uni = rec["uniprot"]
    jp = pathlib.Path(af_dir_str) / uni[:2] / f"AF-{uni}-F1-filled_v4.cif.json"
    if not jp.is_file():
        return rec["id"], rec["c30_id"], "drop_no_af_json", []
    try:
        meta = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return rec["id"], rec["c30_id"], "drop_bad_af_json", []

    valid_ts = []
    donor_blocked = False
    for hit in (meta.get("hits") or []):
        donor = str(hit.get("pdb_id") or "").lower()[:4]
        if donor in protected_pdbs:
            donor_blocked = True
            continue
        for t in (hit.get("transplants") or []):
            cid = str(t.get("compound_id") or "").upper().strip()
            if not cid or cid in ARTIFACTS:
                continue
            rmsd = float(t.get("local_rmsd", 99.0))
            tcs = float((t.get("clash") or {}).get("score", 99.0))
            asym = str(t.get("asym_id") or "").strip()
            if not asym or rmsd > 1.0 or tcs > 0.64:
                continue
            valid_ts.append({
                "cid": cid,
                "asym_id": asym,
                "donor_pdb": donor,
                "local_rmsd": rmsd,
                "tcs": tcs,
                "is_metal": cid in COCATALYTIC_METALS,
            })

    if not valid_ts:
        st = "drop_donor_blocked" if donor_blocked else "drop_no_strict_bio_transplant"
        return rec["id"], rec["c30_id"], st, []

    valid_ts.sort(key=lambda x: (1 if x["is_metal"] else 0, x["local_rmsd"], x["tcs"], x["asym_id"]))
    return rec["id"], rec["c30_id"], "pass_json", valid_ts[:12]


def extract_chain_a_with_plddt(model):
    for chain in model:
        poly = chain.get_polymer()
        if len(poly) < 50:
            continue
        residues = []
        for res in poly:
            bb = []
            ca_plddt = None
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
                    ca_plddt = float(a.b_iso)
            if not ok or ca_plddt is None:
                continue
            one = THREE_TO_ONE.get(res.name.upper())
            aa_idx = AA_TO_IDX[one] if one is not None else 20
            sc_xyz, sc_elem = [], []
            for a in res:
                if a.is_hydrogen() or a.element.atomic_number <= 1 or a.name in BACKBONE_SET:
                    continue
                xyz = (float(a.pos.x), float(a.pos.y), float(a.pos.z))
                if all(math.isfinite(v) for v in xyz):
                    sc_xyz.append(xyz)
                    sc_elem.append(int(a.element.atomic_number))
            residues.append({
                "bb": bb,
                "aa_idx": aa_idx,
                "plddt": ca_plddt,
                "sc_xyz": np.asarray(sc_xyz, dtype=np.float32) if sc_xyz else np.zeros((0, 3), dtype=np.float32),
                "sc_elem": np.asarray(sc_elem, dtype=np.int32) if sc_elem else np.zeros((0,), dtype=np.int32),
            })
        if residues:
            valid_frac = sum(1 for r in residues if r["aa_idx"] < 20) / len(residues)
            return residues, valid_frac
    return None, 0.0


def extract_subchain_ligand(model, asym_id: str):
    coords, znums = [], []
    for chain in model:
        for res in chain:
            if res.subchain == asym_id or chain.name == asym_id:
                if res.entity_type == gemmi.EntityType.Polymer:
                    continue
                for a in res:
                    if a.is_hydrogen() or a.element.atomic_number <= 1:
                        continue
                    xyz = (float(a.pos.x), float(a.pos.y), float(a.pos.z))
                    if all(math.isfinite(v) for v in xyz):
                        coords.append(xyz)
                        znums.append(int(a.element.atomic_number))
    if not coords:
        return None, None
    return np.asarray(coords, dtype=np.float32), np.asarray(znums, dtype=np.int64)


def compute_pocket_and_plddt(residues, lig_coords: np.ndarray):
    pocket_idx = []
    pocket_plddts = []
    coord_nos_3a = 0
    for i, r in enumerate(residues):
        if r["sc_xyz"].shape[0] == 0:
            continue
        diff = r["sc_xyz"][:, None, :] - lig_coords[None, :, :]
        dists = np.sqrt((diff * diff).sum(axis=-1))
        if float(dists.min()) < 5.0:
            pocket_idx.append(i)
            pocket_plddts.append(r["plddt"])
        nos_mask = (r["sc_elem"] == 7) | (r["sc_elem"] == 8) | (r["sc_elem"] == 16)
        if np.any(nos_mask):
            coord_nos_3a += int((dists[nos_mask].min(axis=1) <= 3.0).sum())
    mean_plddt = float(np.mean(pocket_plddts)) if pocket_plddts else 0.0
    return pocket_idx, mean_plddt, coord_nos_3a


def build_one_local_cif(args_tuple):
    rec, valid_ts, af_dir_str, out_dir_str = args_tuple
    eid = rec["id"]
    uni = rec["uniprot"]
    cif_path = pathlib.Path(af_dir_str) / uni[:2] / f"AF-{uni}-F1-filled_v4.cif.gz"
    if not cif_path.is_file():
        return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_missing_cif"}
    try:
        st = gemmi.read_structure(str(cif_path))
        model = st[0]
        residues, valid_frac = extract_chain_a_with_plddt(model)
        if not residues or not (80 <= len(residues) <= 800) or valid_frac < 0.95:
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_bad_chain_a"}

        chosen = None
        for cand_t in valid_ts[:8]:
            coords, znums = extract_subchain_ligand(model, cand_t["asym_id"])
            if coords is None or coords.shape[0] == 0 or coords.shape[0] > 100:
                continue
            p_idx, p_plddt, nos3 = compute_pocket_and_plddt(residues, coords)
            if p_plddt < 85.0:
                continue
            if cand_t["is_metal"] and coords.shape[0] == 1:
                ok = (nos3 >= 2 and 3 <= len(p_idx) <= 45)
            else:
                ok = (4 <= len(p_idx) <= 45)
            if ok:
                chosen = (cand_t, coords, znums, p_idx, p_plddt, nos3)
                break

        if chosen is None:
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_pocket_plddt_lt85_or_contact"}

        best_t, Y, Y_t, p_idx, p_plddt, nos3 = chosen
        used_ccds = [best_t["cid"]]
        donor_pdbs = {best_t["donor_pdb"]}

        if not best_t["is_metal"]:
            for ot in valid_ts:
                if ot["asym_id"] == best_t["asym_id"] or not ot["is_metal"]:
                    continue
                oc, oz = extract_subchain_ligand(model, ot["asym_id"])
                if oc is None or oc.shape[0] != 1:
                    continue
                d_min = float(np.sqrt(((Y - oc[0]) ** 2).sum(axis=1)).min())
                if d_min <= 5.0 and Y.shape[0] + 1 <= 100:
                    Y = np.concatenate([Y, oc], axis=0).astype(np.float32)
                    Y_t = np.concatenate([Y_t, oz], axis=0).astype(np.int64)
                    used_ccds.append(ot["cid"])
                    donor_pdbs.add(ot["donor_pdb"])
            p_idx, p_plddt, nos3 = compute_pocket_and_plddt(residues, Y)
            if p_plddt < 85.0 or len(p_idx) > 48:
                return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_post_merge_qc"}

        X = np.asarray([r["bb"] for r in residues], dtype=np.float32)
        S = np.asarray([r["aa_idx"] for r in residues], dtype=np.int64)
        residue_mask = np.ones((len(residues),), dtype=np.float32)
        chain_labels = np.zeros((len(residues),), dtype=np.int64)
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_nonfinite"}

        feats = structure_to_feature_dict(
            {"X": X, "S": S, "Y": Y, "Y_t": Y_t, "residue_mask": residue_mask, "chain_labels": chain_labels},
            "cpu",
        )
        if not bool(np.isfinite(feats["X"].numpy()).all() and np.isfinite(feats["Y"].numpy()).all()):
            return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": "drop_feature_nonfinite"}

        out_dir = pathlib.Path(out_dir_str)
        npz_name = f"T2_{eid}.npz"
        npz_path = out_dir / npz_name
        np.savez_compressed(
            npz_path,
            X=X, S=S, Y=Y, Y_t=Y_t,
            residue_mask=residue_mask, chain_labels=chain_labels,
        )
        _ = load_record(npz_path)

        modality = "catalytic_metal" if (best_t["is_metal"] and Y.shape[0] == 1) else ("multi_ligand" if len(set(used_ccds)) >= 2 else "organic_small_mol")
        return {
            **rec,
            "status": "ok",
            "role": "train",
            "key": f"T2_{eid}",
            "npz_relpath": f"{out_dir.name}/{npz_name}",
            "residues": int(X.shape[0]),
            "known_residues": int(((S >= 0) & (S < 20)).sum()),
            "num_chains": 1,
            "target_chain_labels": [0],
            "primary_target_chain_label": 0,
            "primary_target_chain_len": int(X.shape[0]),
            "pocket_positions_global": [int(i) for i in p_idx],
            "pocket_positions_count": int(len(p_idx)),
            "pocket_plddt": round(p_plddt, 2),
            "coord_nos_3a": int(nos3),
            "ligand_ccd": "+".join(sorted(set(used_ccds))),
            "ligand_heavy_atoms": int(Y.shape[0]),
            "ligand_has_carbon": bool(np.any(Y_t == 6)),
            "modality": modality,
            "local_rmsd": round(best_t["local_rmsd"], 4),
            "tcs": round(best_t["tcs"], 4),
            "donor_pdbs": sorted(donor_pdbs),
        }
    except Exception as exc:
        return {"id": eid, "uniprot": uni, "c30_id": rec["c30_id"], "status": f"error:{type(exc).__name__}:{str(exc)[:100]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--backup-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--protected-pdbs", type=pathlib.Path, required=True)
    ap.add_argument("--af-cache-dir", type=pathlib.Path, required=True)
    ap.add_argument("--tmp-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--results-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--rsync-shards", type=int, default=6)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t_all = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    protected_pdbs = set(json.loads(args.protected_pdbs.read_text(encoding="utf-8")))

    prim_all = [json.loads(l) for l in args.primary_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    prim_af = [r for r in prim_all if r.get("src") != "covpdb_af3"]
    bkps_all = [json.loads(l) for l in args.backup_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Preserve already-built ok records from any previous partial run
    already_ok = {}
    if args.results_jsonl.exists():
        for line in args.results_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "ok" and (args.out_dir.parent / r["npz_relpath"]).is_file():
                already_ok[r["id"]] = r
    print(f"Preserved {len(already_ok):,} already-verified Tier-2 NPZs. Primary={len(prim_af):,}, Backups={len(bkps_all):,}", flush=True)

    # === Step 1: Rsync ALL primary + backup JSONs (tiny, zero rate-limit!) ===
    all_cands = [r for r in (prim_af + bkps_all) if r["id"] not in already_ok]
    json_rels = [f"{r['uniprot'][:2]}/AF-{r['uniprot']}-F1-filled_v4.cif.json" for r in all_cands]
    rsync_files_sharded(json_rels, args.af_cache_dir, args.tmp_dir, args.rsync_shards, "jsons")

    # === Step 2: Parallel local JSON pre-filter ===
    print("\n=== Step 2: Local JSON strict pre-filter (donor leak + RMSD<=1.0 + TCS<=0.64 + non-artifact) ===", flush=True)
    t_j = time.monotonic()
    pass_ts = {}
    json_status = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for eid, cid, st, vts in ex.map(screen_json_file, [(r, str(args.af_cache_dir), protected_pdbs) for r in all_cands]):
            json_status[eid] = st
            if st == "pass_json":
                pass_ts[eid] = vts
    st_j_cnt = Counter(json_status.values())
    print(f"JSON pre-filter finished in {time.monotonic()-t_j:.1f}s: {dict(st_j_cnt)}", flush=True)

    # Decide which primary & backup CIFs to rsync (only JSON-passing primaries + enough JSON-passing backups per family!)
    prim_pass = [r for r in prim_af if r["id"] in pass_ts]
    prim_fail_by_fam = Counter(r["c30_id"] for r in prim_af if (r["id"] not in already_ok and r["id"] not in pass_ts))
    by_fam_bkp = defaultdict(list)
    for b in bkps_all:
        if b["id"] in pass_ts:
            by_fam_bkp[b["c30_id"]].append(b)
    for cid in by_fam_bkp:
        by_fam_bkp[cid].sort(key=lambda x: x.get("backup_rank", 0))

    # Fetch CIFs for all passing primaries + up to (json_deficit + 2) passing backups per family to also absorb pLDDT<85 drops
    bkp_selected = []
    for cid, blist in by_fam_bkp.items():
        need = prim_fail_by_fam[cid] + 2
        bkp_selected.extend(blist[:need])

    to_fetch_cifs = prim_pass + bkp_selected
    print(f"\n=== Step 3: Rsyncing passing CIFs: primary={len(prim_pass):,} + backup_pool={len(bkp_selected):,} = {len(to_fetch_cifs):,} ===", flush=True)
    cif_rels = [f"{r['uniprot'][:2]}/AF-{r['uniprot']}-F1-filled_v4.cif.gz" for r in to_fetch_cifs]
    rsync_files_sharded(cif_rels, args.af_cache_dir, args.tmp_dir, args.rsync_shards, "cifs")

    # === Step 4: Parallel local gemmi NPZ build (primary first, then backup promotion for exact deficit!) ===
    print(f"\n=== Step 4A: Building {len(prim_pass):,} primary Tier-2 NPZs ({args.workers} processes) ===", flush=True)
    t_b = time.monotonic()
    final_rows = list(already_ok.values())
    prim_ok_cnt = prim_drop_cnt = 0
    fam_deficit = Counter(prim_fail_by_fam)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        tasks = [(r, pass_ts[r["id"]], str(args.af_cache_dir), str(args.out_dir)) for r in prim_pass]
        for i, res in enumerate(ex.map(build_one_local_cif, tasks, chunksize=16), 1):
            final_rows.append(res)
            if res.get("status") == "ok":
                prim_ok_cnt += 1
            else:
                prim_drop_cnt += 1
                fam_deficit[res["c30_id"]] += 1
            if i % 2000 == 0 or i == len(tasks):
                rate = i / max(time.monotonic() - t_b, 1e-3)
                print(f"[Build/primary] {i:,}/{len(tasks):,} (ok={prim_ok_cnt:,}, drop={prim_drop_cnt:,}, {rate:.1f}/s, {time.monotonic()-t_b:.1f}s)", flush=True)

    # Record JSON-level primary drops too for audit completeness
    for r in prim_af:
        if r["id"] not in already_ok and r["id"] not in pass_ts:
            final_rows.append({"id": r["id"], "uniprot": r["uniprot"], "c30_id": r["c30_id"], "status": json_status.get(r["id"], "drop_json")})

    # Step 4B: Promote backups for families with deficit > 0
    bkp_to_build = []
    for cid, d in fam_deficit.items():
        if d <= 0:
            continue
        # Pass slightly more than d to absorb pLDDT drops (Stage 4 enforces exact cap=10)
        bkp_to_build.extend(by_fam_bkp[cid][: d + 1])

    print(f"\n=== Step 4B: Promoting {len(bkp_to_build):,} backups across {sum(1 for d in fam_deficit.values() if d>0):,} deficit families ===", flush=True)
    t_b2 = time.monotonic()
    bkp_ok_cnt = bkp_drop_cnt = 0
    if bkp_to_build:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            tasks = [(r, pass_ts[r["id"]], str(args.af_cache_dir), str(args.out_dir)) for r in bkp_to_build]
            for i, res in enumerate(ex.map(build_one_local_cif, tasks, chunksize=16), 1):
                final_rows.append(res)
                if res.get("status") == "ok":
                    bkp_ok_cnt += 1
                else:
                    bkp_drop_cnt += 1
                if i % 1000 == 0 or i == len(tasks):
                    print(f"[Build/backup] {i:,}/{len(tasks):,} (ok={bkp_ok_cnt:,}, drop={bkp_drop_cnt:,}, {time.monotonic()-t_b2:.1f}s)", flush=True)

    # Write clean consolidated results_train_tier2.jsonl
    with args.results_jsonl.open("w", encoding="utf-8") as fout:
        for r in final_rows:
            fout.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    st_all = Counter(r.get("status", "unknown") for r in final_rows)
    print(f"\n=== TIER-2 ALPHAFILL BUILD COMPLETE in {time.monotonic()-t_all:.1f}s ===", flush=True)
    for k, v in st_all.most_common():
        print(f"  {k:40s}: {v:,}", flush=True)


if __name__ == "__main__":
    main()
