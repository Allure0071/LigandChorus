#!/usr/bin/env python3
"""Stage 2/3 Tier-1 Builder for Enzyme Dataset V3 (Train + Val V3 + Test V3).

Features:
- Reuses verified V2 NPZs directly (hardlink/copy) when modality matches (zero redundant download).
- Concurrent RCSB/PDBe mmCIF download + gemmi multi-modality parsing:
  * multi_ligand: anchor proper ligand + all non-artifact ligands/co-metals within 6.0 A (<=100 heavy atoms).
  * covalent: covalent ligand non-polymer heavy atoms only (excludes enzyme anchor side chain).
  * short_peptide: partner peptide chain (3..30 aa), catalytic-contact centered [p0-3, p0+3] clip (<=90 heavy atoms), excluded from X/S.
  * catalytic_metal: >=2 coordinating N/O/S atoms <=3.0 A & >=3 pocket residues <5.0 A; merges multi-nuclear metal clusters within 5.0 A.
  * organic_small_mol: primary organic ligand (>=4 pocket residues <5.0 A) + co-catalytic metals within 5.0 A.
- Enforces LigandChorus structure_to_feature_dict + load_record(allow_pickle=False) verification.
- Resumable, memory-lean (<4 GiB RSS), deletes temporary mmCIFs after parsing.
"""

import argparse
import concurrent.futures
import gzip
import hashlib
import http.client
import json
import math
import os
import pathlib
import shutil
import ssl
import sys
import threading
import time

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
HARD_WATER = {"HOH", "DOD", "WAT"}
ARTIFACTS = {
    "HOH", "DOD", "WAT", "SO4", "GOL", "EDO", "PEG", "PGE", "DMS", "ACT", "ACY",
    "CL", "NA", "K", "BR", "IOD", "NO3", "FMT", "MES", "TRS", "EPE", "CIT", "MPD",
    "PG4", "1PE", "2PE", "P6G", "BCT", "UNX", "UNL", "ACE", "NH2", "NME", "BME",
    "DTT", "EOH", "IPA", "MPD", "MRD", "NHE", "POP", "TBU",
}
PDB_CHAIN_POOL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"

_HTTP_TLS = threading.local()
_SSL_CTX = ssl.create_default_context()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_cif(pdb_id: str, mmcif_dir: pathlib.Path, v2_mmcif_dir: pathlib.Path, retries: int = 4) -> tuple[pathlib.Path, bool]:
    pdb_low = pdb_id.lower()
    v2_existing = v2_mmcif_dir / f"{pdb_low}.cif.gz"
    if v2_existing.is_file() and v2_existing.stat().st_size > 200:
        return v2_existing, False
    out = mmcif_dir / f"{pdb_low}.cif.gz"
    if out.is_file() and out.stat().st_size > 200:
        return out, True
    part = mmcif_dir / f"{pdb_low}.cif.gz.part.{os.getpid()}.{threading.get_ident()}"
    host_paths = [
        ("files.rcsb.org", f"/pub/pdb/data/structures/divided/mmCIF/{pdb_low[1:3]}/{pdb_low}.cif.gz", {"Connection": "keep-alive", "User-Agent": "EnzymeV3/1.0"}),
        ("www.ebi.ac.uk", f"/pdbe/entry-files/download/{pdb_low}_updated.cif", {"Accept-Encoding": "gzip", "Connection": "keep-alive", "User-Agent": "EnzymeV3/1.0"}),
        ("files.rcsb.org", f"/download/{pdb_low.upper()}.cif.gz", {"Connection": "keep-alive", "User-Agent": "EnzymeV3/1.0"}),
        ("www.ebi.ac.uk", f"/pdbe/entry-files/download/{pdb_low}_updated.cif", {"Accept-Encoding": "gzip", "Connection": "keep-alive", "User-Agent": "EnzymeV3/1.0"}),
    ]
    for attempt in range(retries):
        host, req_path, hdrs = host_paths[min(attempt, len(host_paths) - 1)]
        conn_attr = f"conn_{host.replace('.', '_')}"
        conn = getattr(_HTTP_TLS, conn_attr, None)
        if conn is None:
            conn = http.client.HTTPSConnection(host, 443, timeout=30, context=_SSL_CTX)
            setattr(_HTTP_TLS, conn_attr, conn)
        try:
            conn.request("GET", req_path, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            if resp.status == 200 and len(data) > 200:
                if data[:2] != b"\x1f\x8b":
                    data = gzip.compress(data, compresslevel=1)
                part.write_bytes(data)
                os.replace(part, out)
                return out, True
            if resp.status == 404:
                continue
            raise RuntimeError(f"HTTP {resp.status} from {host} for {pdb_id}")
        except Exception:
            part.unlink(missing_ok=True)
            try:
                conn.close()
            except Exception:
                pass
            setattr(_HTTP_TLS, conn_attr, None)
            if attempt == retries - 1:
                raise
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed download for {pdb_id}")


def pick_primary_atom(res, atom_name: str):
    best = None
    best_rank = None
    for atom in res:
        if atom.name != atom_name:
            continue
        alt = atom.altloc
        alt_rank = 2 if alt in ("\x00", " ", "") else (1 if alt == "A" else 0)
        rank = (alt_rank, float(atom.occ))
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = atom
    return best


def residue_primary_heavy_atoms(res):
    by_name = {}
    for atom in res:
        if atom.is_hydrogen() or atom.element.atomic_number <= 1:
            continue
        pos = (atom.pos.x, atom.pos.y, atom.pos.z)
        if not all(math.isfinite(v) for v in pos):
            continue
        alt = atom.altloc
        alt_rank = 2 if alt in ("\x00", " ", "") else (1 if alt == "A" else 0)
        rank = (alt_rank, float(atom.occ))
        prev = by_name.get(atom.name)
        if prev is None or rank > prev[0]:
            by_name[atom.name] = (rank, atom)
    return [v[1] for v in by_name.values()]


def build_assembly_model(st: gemmi.Structure):
    if st.assemblies:
        try:
            asm = gemmi.make_assembly(st.assemblies[0], st[0], gemmi.HowToNameCopiedChain.AddNumber)
            if len(asm) > 0:
                return asm, st.assemblies[0].name
        except Exception:
            pass
    return st[0], "asym_unit"


def extract_polymer_chains(model, min_len: int = 3):
    chains = []
    for chain in model:
        poly = chain.get_polymer()
        if len(poly) < min_len:
            continue
        ptype = poly.check_polymer_type()
        if ptype not in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD, gemmi.PolymerType.Unknown):
            continue
        residues = []
        for res in poly:
            bb = []
            ok = True
            for aname in BACKBONE_ATOMS:
                a = pick_primary_atom(res, aname)
                if a is None:
                    ok = False
                    break
                xyz = (float(a.pos.x), float(a.pos.y), float(a.pos.z))
                if not all(math.isfinite(v) for v in xyz):
                    ok = False
                    break
                bb.append(xyz)
            if not ok:
                continue
            one = THREE_TO_ONE.get(res.name.upper())
            aa_idx = AA_TO_IDX[one] if one is not None else 20
            heavy = residue_primary_heavy_atoms(res)
            sc_xyz, sc_elem, all_xyz, all_elem, all_names, all_en = [], [], [], [], [], []
            for a in heavy:
                pt = (float(a.pos.x), float(a.pos.y), float(a.pos.z))
                all_xyz.append(pt)
                all_elem.append(int(a.element.atomic_number))
                all_names.append(a.name)
                all_en.append(a.element.name)
                if a.name not in BACKBONE_SET:
                    sc_xyz.append(pt)
                    sc_elem.append(int(a.element.atomic_number))
            icode = res.seqid.icode.strip() if res.seqid.icode not in ("\x00", " ") else ""
            residues.append({
                "bb": bb,
                "aa_idx": aa_idx,
                "one": one if one is not None else "X",
                "res_num": f"{res.seqid.num}{icode}",
                "seq_num": int(res.seqid.num),
                "icode": icode,
                "sc_xyz": np.asarray(sc_xyz, dtype=np.float32) if sc_xyz else np.zeros((0, 3), dtype=np.float32),
                "sc_elem": np.asarray(sc_elem, dtype=np.int32) if sc_elem else np.zeros((0,), dtype=np.int32),
                "all_xyz": np.asarray(all_xyz, dtype=np.float32) if all_xyz else np.zeros((0, 3), dtype=np.float32),
                "all_elem": np.asarray(all_elem, dtype=np.int64) if all_elem else np.zeros((0,), dtype=np.int64),
                "all_names": all_names,
                "all_en": all_en,
            })
        if len(residues) >= min_len:
            raw_name = chain.name
            base_name = raw_name.split("-")[0]
            seq_str = "".join(r["one"] for r in residues)
            valid_frac = sum(1 for r in residues if r["aa_idx"] < 20) / len(residues)
            chains.append({
                "asm_chain": raw_name,
                "base_chain": base_name,
                "residues": residues,
                "length": len(residues),
                "seq": seq_str,
                "valid_frac": valid_frac,
            })
    return chains


def extract_nonpoly_instances(model):
    ligs = []
    for chain in model:
        for res in chain:
            ccd = res.name.upper().strip()
            if ccd in HARD_WATER or res.entity_type == gemmi.EntityType.Polymer or ccd in THREE_TO_ONE:
                continue
            atoms = residue_primary_heavy_atoms(res)
            if not atoms:
                continue
            coords = np.asarray([(float(a.pos.x), float(a.pos.y), float(a.pos.z)) for a in atoms], dtype=np.float32)
            znums = np.asarray([int(a.element.atomic_number) for a in atoms], dtype=np.int64)
            ligs.append({
                "ccd": ccd,
                "asm_chain": chain.name,
                "base_chain": chain.name.split("-")[0],
                "seq_num": str(res.seqid.num),
                "coords": coords,
                "znums": znums,
                "names": [a.name for a in atoms],
                "elems": [a.element.name for a in atoms],
                "bfacs": [float(a.b_iso) for a in atoms],
                "n_atoms": int(len(atoms)),
                "has_c": bool(np.any(znums == 6)),
            })
    return ligs


def compute_chain_contacts(chain, lig_coords: np.ndarray):
    pocket_5a = []
    coord_nos_3a = 0
    min_ca_dist = 999.0
    for i, r in enumerate(chain["residues"]):
        ca = np.asarray(r["bb"][1], dtype=np.float32)
        d_ca = float(np.sqrt(((lig_coords - ca) ** 2).sum(axis=1)).min())
        if d_ca < min_ca_dist:
            min_ca_dist = d_ca
        if r["sc_xyz"].shape[0] == 0:
            continue
        diff = r["sc_xyz"][:, None, :] - lig_coords[None, :, :]
        dists = np.sqrt((diff * diff).sum(axis=-1))
        if float(dists.min()) < 5.0:
            pocket_5a.append(i)
        nos_mask = (r["sc_elem"] == 7) | (r["sc_elem"] == 8) | (r["sc_elem"] == 16)
        if np.any(nos_mask):
            coord_nos_3a += int((dists[nos_mask].min(axis=1) <= 3.0).sum())
    return pocket_5a, coord_nos_3a, min_ca_dist


def format_pdb_atom_name(name: str, elem: str) -> str:
    n = name.strip()[:4]
    if len(n) == 4:
        return n
    if len(elem.strip()) == 2:
        return f"{n:<4s}"
    return f" {n:<3s}"


def write_blind_backbone_pdb(out_path: pathlib.Path, chains, chain_ids_pdb, Y_coords, Y_elems, Y_names, ccd3: str):
    lines = []
    ccd3 = (ccd3[:3] if ccd3 else "LIG").rjust(3)
    lines.append(f"HET    {ccd3}  L   1   {len(Y_coords):5d}{'':54s}")
    lines.append("CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1                      ")
    serial = 1
    for ch_idx, ch in enumerate(chains):
        cid = chain_ids_pdb[ch_idx]
        for r in ch["residues"]:
            seqn = r["seq_num"]
            icode = r["icode"] if r["icode"] else " "
            for a_i, aname in enumerate(BACKBONE_ATOMS):
                x, y, z = r["bb"][a_i]
                lines.append(
                    f"ATOM  {serial:5d}  {aname:<3s} GLY {cid}{seqn:4d}{icode}   "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {aname[0]:>2s}  "
                )
                serial += 1
        lines.append(f"TER   {serial:5d}      GLY {cid}{ch['residues'][-1]['seq_num']:4d}")
        serial += 1
    for a_i in range(len(Y_coords)):
        x, y, z = Y_coords[a_i]
        elem = Y_elems[a_i].upper()[:2]
        aname_fmt = format_pdb_atom_name(Y_names[a_i], elem)
        lines.append(
            f"HETATM{serial:5d} {aname_fmt} {ccd3} L   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}  "
        )
        serial += 1
    lines.append("END")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_expected_ccds(lig_sig: str) -> set[str]:
    out = set()
    for part in str(lig_sig or "").replace(";", ",").split(","):
        c = part.strip().upper()
        if c and c not in HARD_WATER:
            out.add(c)
    return out


def process_one(rec: dict, role: str, mmcif_dir: pathlib.Path, v2_root: pathlib.Path, out_dir: pathlib.Path, delete_cif: bool):
    pdb = rec["pdb_id"].lower()
    modality = rec.get("modality", "organic_small_mol")

    # Fast reuse of verified V2 NPZ for train/val when modality is standard organic/metal
    if role in ("train", "val") and rec.get("has_v2_npz") and rec.get("v2_npz_relpath") and modality in ("organic_small_mol", "catalytic_metal"):
        src_npz = v2_root / rec["v2_npz_relpath"]
        if src_npz.is_file():
            dst_npz = out_dir / f"T1_{pdb}.npz"
            if not dst_npz.exists():
                try:
                    os.link(src_npz, dst_npz)
                except OSError:
                    shutil.copy2(src_npz, dst_npz)
            z = load_record(dst_npz)
            return {
                **rec,
                "status": "ok",
                "role": role,
                "reused_v2": True,
                "key": f"T1_{pdb}",
                "npz_relpath": f"{out_dir.name}/{dst_npz.name}",
                "residues": int(z["X"].shape[0]),
                "ligand_heavy_atoms": int(z["Y"].shape[0]),
                "ligand_has_carbon": bool(np.any(z["Y_t"] == 6)),
            }

    cif_path = None
    is_temp = False
    try:
        cif_path, is_temp = download_cif(pdb, mmcif_dir, v2_root / "mmcif")
        st = gemmi.read_structure(str(cif_path))
        model, asm_name = build_assembly_model(st)
        all_chains = extract_polymer_chains(model, min_len=3)
        if not all_chains:
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_no_protein_chains"}

        # Separate enzyme chains (length >= 50) from potential short peptide substrates (3..30 aa)
        max_enz_len = 800 if role == "test" else 1200
        prot_chains = [c for c in all_chains if c["length"] >= 50]
        pep_chains = [c for c in all_chains if 3 <= c["length"] <= 30]
        if not prot_chains:
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_no_enzyme_chain"}

        # If assembly > 2048 residues, fall back to asymmetric unit before dropping
        total_L = sum(c["length"] for c in prot_chains)
        if total_L > 2048 and asm_name != "asym_unit":
            model, asm_name = st[0], "asym_unit"
            all_chains = extract_polymer_chains(model, min_len=3)
            prot_chains = [c for c in all_chains if c["length"] >= 50]
            pep_chains = [c for c in all_chains if 3 <= c["length"] <= 30]
            total_L = sum(c["length"] for c in prot_chains)
        if total_L > 2048 or total_L < 80:
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": f"drop_total_L_{total_L}"}

        target_hint = str(rec.get("target_chain") or "").strip()
        enz_idxs = [i for i, c in enumerate(prot_chains) if 80 <= c["length"] <= max_enz_len and c["valid_frac"] >= 0.95]
        if not enz_idxs:
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_no_enz_80_len"}
        # Prioritize matching target_chain if provided
        if target_hint:
            hinted = [i for i in enz_idxs if prot_chains[i]["asm_chain"] == target_hint or prot_chains[i]["base_chain"] == target_hint]
            if hinted:
                enz_idxs = hinted + [i for i in enz_idxs if i not in hinted]

        exp_ccds = parse_expected_ccds(rec.get("lig_sig", ""))
        all_ligs = extract_nonpoly_instances(model)

        Y = Y_t = Y_elems = Y_names = None
        lig_label = ""
        component_instances = []
        contacting_chains = []
        actual_modality = modality

        # --- Branch A: Short-peptide substrate modality ---
        if modality == "short_peptide" and pep_chains:
            best_pep = None
            for pc in pep_chains:
                # Concatenate peptide residue heavy atoms
                p_res_coords = [r["all_xyz"] for r in pc["residues"] if r["all_xyz"].shape[0] > 0]
                if not p_res_coords:
                    continue
                full_p_xyz = np.concatenate(p_res_coords, axis=0)
                for ch_idx in enz_idxs:
                    if role == "test" and "X" in prot_chains[ch_idx]["seq"]:
                        continue
                    # Find which peptide residue p0 has the most contacts (<5.0 A) to enzyme side chains
                    enz_sc = [r["sc_xyz"] for r in prot_chains[ch_idx]["residues"] if r["sc_xyz"].shape[0] > 0]
                    if not enz_sc:
                        continue
                    enz_sc_all = np.concatenate(enz_sc, axis=0)
                    res_scores = []
                    for r_i, pr in enumerate(pc["residues"]):
                        if pr["all_xyz"].shape[0] == 0:
                            res_scores.append(0)
                            continue
                        d = np.sqrt(((pr["all_xyz"][:, None, :] - enz_sc_all[None, :, :]) ** 2).sum(axis=-1))
                        res_scores.append(int((d.min(axis=1) < 5.0).sum()))
                    p0 = int(np.argmax(res_scores))
                    # Clip catalytic window [p0-3, p0+3] if full peptide > 90 heavy atoms
                    if full_p_xyz.shape[0] <= 90:
                        win = pc["residues"]
                    else:
                        lo = max(0, p0 - 3)
                        hi = min(len(pc["residues"]), p0 + 4)
                        win = pc["residues"][lo:hi]
                    w_xyz = np.concatenate([r["all_xyz"] for r in win if r["all_xyz"].shape[0] > 0], axis=0)
                    if not (10 <= w_xyz.shape[0] <= 100):
                        continue
                    p5, nos3, min_ca = compute_chain_contacts(prot_chains[ch_idx], w_xyz)
                    if 4 <= len(p5) <= 45:
                        sc = (len(p5), -w_xyz.shape[0], -min_ca)
                        if best_pep is None or sc > best_pep[0]:
                            w_z = np.concatenate([r["all_elem"] for r in win if r["all_elem"].shape[0] > 0], axis=0)
                            w_en = [x for r in win for x in r["all_en"]]
                            w_nm = [x for r in win for x in r["all_names"]]
                            best_pep = (sc, ch_idx, p5, nos3, min_ca, w_xyz, w_z, w_en, w_nm, f"PEP_{len(win)}aa")
            if best_pep is not None:
                _, primary_ch_idx, primary_p5, primary_nos3, primary_min_ca, Y, Y_t, Y_elems, Y_names, lig_label = best_pep
                contacting_chains = [(primary_ch_idx, primary_p5, primary_nos3, primary_min_ca)]

        # --- Branch B: Non-polymer ligands (organic, multi-ligand, covalent, catalytic metal) ---
        if Y is None and all_ligs:
            # Filter candidate anchor ligands
            cand_ligs = [l for l in all_ligs if l["ccd"] in exp_ccds] if exp_ccds else []
            if not cand_ligs:
                cand_ligs = [l for l in all_ligs if l["ccd"] not in ARTIFACTS]
            best_choice = None
            for lig in cand_ligs:
                is_metal_only = (lig["ccd"] in COCATALYTIC_METALS and lig["n_atoms"] == 1)
                if not is_metal_only and lig["n_atoms"] > 100:
                    continue
                if role == "test" and len(lig["ccd"]) > 3:
                    continue
                cc = []
                for ch_idx in enz_idxs:
                    if role == "test" and "X" in prot_chains[ch_idx]["seq"]:
                        continue
                    p5, nos3, min_ca = compute_chain_contacts(prot_chains[ch_idx], lig["coords"])
                    if is_metal_only:
                        passed = (nos3 >= 2 and 3 <= len(p5) <= 45)
                    else:
                        passed = (4 <= len(p5) <= 45)
                    if passed:
                        cc.append((ch_idx, p5, nos3, min_ca))
                if not cc:
                    continue
                cc.sort(key=lambda t: (len(t[1]), t[2], -t[3]), reverse=True)
                in_exp = 1 if lig["ccd"] in exp_ccds else 0
                score = (in_exp, 1 if lig["has_c"] else 0, len(cc[0][1]), cc[0][2], -cc[0][3])
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, lig, cc)

            if best_choice is not None:
                _, lig, contacting_chains = best_choice
                Y_coords = [lig["coords"]]
                Y_znums = [lig["znums"]]
                Y_elems = list(lig["elems"])
                Y_names = list(lig["names"])
                used_ccds = [lig["ccd"]]
                cur_atoms = lig["n_atoms"]

                # Include same-pocket partner ligands (for multi_ligand) or co-catalytic metals within 5-6 A
                for other in all_ligs:
                    if other is lig:
                        continue
                    if other["ccd"] in ARTIFACTS and other["ccd"] not in exp_ccds:
                        continue
                    is_m = (other["ccd"] in COCATALYTIC_METALS and other["n_atoms"] == 1)
                    d_min = float(np.sqrt(((lig["coords"][:, None, :] - other["coords"][None, :, :]) ** 2).sum(axis=-1)).min())
                    include = False
                    if modality == "multi_ligand" and d_min <= 6.0 and cur_atoms + other["n_atoms"] <= 100:
                        include = True
                    elif is_m and d_min <= 5.0 and cur_atoms + other["n_atoms"] <= 100:
                        include = True
                    if include:
                        Y_coords.append(other["coords"])
                        Y_znums.append(other["znums"])
                        Y_elems.extend(other["elems"])
                        Y_names.extend(other["names"])
                        used_ccds.append(other["ccd"])
                        cur_atoms += other["n_atoms"]

                Y = np.concatenate(Y_coords, axis=0).astype(np.float32)
                Y_t = np.concatenate(Y_znums, axis=0).astype(np.int64)
                lig_label = "+".join(sorted(set(used_ccds)))
                # The display label deduplicates CCDs. Preserve row boundaries separately.
                component_instances = [
                    {"ccd": code, "atoms": len(coords)}
                    for code, coords in zip(used_ccds, Y_coords, strict=True)
                ]
                if len(set(used_ccds)) == 1 and lig["ccd"] in COCATALYTIC_METALS and lig["n_atoms"] == 1:
                    actual_modality = "catalytic_metal"

        if Y is None or Y.shape[0] == 0 or Y.shape[0] > 100 or not np.all(np.isfinite(Y)):
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_no_valid_ligand_contact"}

        # Recompute pocket contacts against final unified Y on primary target chain
        primary_ch_idx = contacting_chains[0][0]
        primary_p5, primary_nos3, primary_min_ca = compute_chain_contacts(prot_chains[primary_ch_idx], Y)
        if len(primary_p5) < (3 if actual_modality == "catalytic_metal" else 4) or len(primary_p5) > 50:
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": f"drop_pocket_size_{len(primary_p5)}"}

        # Assemble protein tensors (prot_chains only; short peptide already excluded!)
        X_list, S_list, mask_list, cl_list = [], [], [], []
        chain_offsets = []
        offset = 0
        for ch_idx, ch in enumerate(prot_chains):
            chain_offsets.append(offset)
            for r in ch["residues"]:
                X_list.append(r["bb"])
                S_list.append(r["aa_idx"])
                mask_list.append(1.0)
                cl_list.append(ch_idx)
            offset += ch["length"]

        X = np.asarray(X_list, dtype=np.float32)
        S = np.asarray(S_list, dtype=np.int64)
        residue_mask = np.asarray(mask_list, dtype=np.float32)
        chain_labels = np.asarray(cl_list, dtype=np.int64)
        if not np.all(np.isfinite(X)):
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_nonfinite_X"}

        feats = structure_to_feature_dict(
            {"X": X, "S": S, "Y": Y, "Y_t": Y_t, "residue_mask": residue_mask, "chain_labels": chain_labels},
            "cpu",
        )
        if not bool(np.isfinite(feats["X"].numpy()).all() and np.isfinite(feats["Y"].numpy()).all()):
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_feature_nonfinite"}

        target_chain_labels = [int(c[0]) for c in contacting_chains]
        known_on_targets = (residue_mask > 0.5) & (S >= 0) & (S < 20) & np.isin(chain_labels, target_chain_labels)
        if int(known_on_targets.sum()) < 80:
            return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_insufficient_known_res"}

        primary_offset = chain_offsets[primary_ch_idx]
        global_pocket_pos = [int(primary_offset + i) for i in primary_p5]

        if role in ("train", "val"):
            npz_path = out_dir / f"T1_{pdb}.npz"
            np.savez_compressed(
                npz_path,
                X=X, S=S, Y=Y, Y_t=Y_t,
                residue_mask=residue_mask, chain_labels=chain_labels,
            )
            _ = load_record(npz_path)
            res = {
                **rec,
                "status": "ok",
                "role": role,
                "reused_v2": False,
                "key": f"T1_{pdb}",
                "assembly": asm_name,
                "npz_relpath": f"{out_dir.name}/{npz_path.name}",
                "residues": int(X.shape[0]),
                "known_residues": int(((S >= 0) & (S < 20)).sum()),
                "num_chains": int(len(prot_chains)),
                "target_chain_labels": target_chain_labels,
                "primary_target_chain_label": int(primary_ch_idx),
                "primary_target_chain_len": int(prot_chains[primary_ch_idx]["length"]),
                "pocket_positions_global": global_pocket_pos,
                "pocket_positions_count": int(len(primary_p5)),
                "coord_nos_3a": int(primary_nos3),
                "min_ca_dist": round(float(primary_min_ca), 3),
                "ligand_ccd": lig_label,
                "ligand_heavy_atoms": int(Y.shape[0]),
                "ligand_has_carbon": bool(np.any(Y_t == 6)),
                "modality": actual_modality,
            }
        else:
            # Test role: write sequence-blinded backbone.pdb + e18_input.npz + alignment.json + reference
            if len(prot_chains) > len(PDB_CHAIN_POOL) - 1:
                return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_too_many_chains"}
            for ch in prot_chains:
                seen_rids = set()
                for r in ch["residues"]:
                    if r["seq_num"] < -999 or r["seq_num"] > 9999:
                        return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_seqnum_overflow"}
                    rid = f"{r['seq_num']}{r['icode']}"
                    if rid in seen_rids:
                        return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": "drop_dup_res_id"}
                    seen_rids.add(rid)

            case_dir = out_dir / pdb
            case_dir.mkdir(parents=True, exist_ok=True)
            avail_cids = [c for c in PDB_CHAIN_POOL if c != "L"]
            chain_ids_pdb = avail_cids[:len(prot_chains)]
            target_pdb_cid = chain_ids_pdb[primary_ch_idx]

            bb_pdb = case_dir / "backbone.pdb"
            ccd3 = lig_label.split("+")[0][:3] if lig_label else "LIG"
            write_blind_backbone_pdb(bb_pdb, prot_chains, chain_ids_pdb, Y, Y_elems, Y_names, ccd3)
            bb_sha = sha256_file(bb_pdb)

            S_blind = np.full_like(S, 5, dtype=np.int64)
            e18_npz = case_dir / "e18_input.npz"
            np.savez_compressed(
                e18_npz,
                X=X, S=S_blind, Y=Y, Y_t=Y_t,
                residue_mask=residue_mask, chain_labels=chain_labels,
            )
            _ = load_record(e18_npz)

            # Also save unblinded eval NPZ for direct LigandChorus/ESMFold scoring
            eval_npz = case_dir / "native_eval.npz"
            np.savez_compressed(
                eval_npz,
                X=X, S=S, Y=Y, Y_t=Y_t,
                residue_mask=residue_mask, chain_labels=chain_labels,
            )

            input_rids, target_rids = [], []
            for ch_idx, ch in enumerate(prot_chains):
                cid = chain_ids_pdb[ch_idx]
                for r in ch["residues"]:
                    rid = f"{cid}:{r['res_num']}"
                    input_rids.append(rid)
                    if ch_idx == primary_ch_idx:
                        target_rids.append(rid)
            align = {
                "key": pdb,
                "backbone_sha256": bb_sha,
                "input_chain_order": chain_ids_pdb,
                "target_chain": target_pdb_cid,
                "target_chain_label": int(primary_ch_idx),
                "input_residue_ids": input_rids,
            }
            (case_dir / "alignment.json").write_text(json.dumps(align, separators=(",", ":")), encoding="utf-8")

            res = {
                **rec,
                "status": "ok",
                "role": "test",
                "key": pdb,
                "assembly": asm_name,
                "input_path": str(bb_pdb),
                "e18_input_path": str(e18_npz),
                "native_eval_npz": str(eval_npz),
                "total_residues": int(X.shape[0]),
                "target_chain": target_pdb_cid,
                "target_chain_label": int(primary_ch_idx),
                "target_positions": int(prot_chains[primary_ch_idx]["length"]),
                "pocket_positions": int(len(primary_p5)),
                "ligand_component": lig_label,
                "ligand_instances": component_instances,
                "ligand_heavy_atoms": int(Y.shape[0]),
                "ligand_has_carbon": bool(np.any(Y_t == 6)),
                "modality": actual_modality,
                "reference": {
                    "key": pdb,
                    "residue_ids": target_rids,
                    "native_sequence": prot_chains[primary_ch_idx]["seq"],
                    "pocket_positions": [int(i) for i in primary_p5],
                },
            }

        if delete_cif and is_temp and cif_path is not None:
            cif_path.unlink(missing_ok=True)
        return res
    except Exception as exc:
        if delete_cif and is_temp and cif_path is not None:
            cif_path.unlink(missing_ok=True)
        return {"pdb_id": pdb, "id": rec.get("id", pdb), "status": f"error:{type(exc).__name__}:{str(exc)[:120]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--role", choices=["train", "val", "test"], required=True)
    ap.add_argument("--mmcif-dir", type=pathlib.Path, required=True)
    ap.add_argument("--v2-root", type=pathlib.Path, default=pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v2_20261130"))
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--results-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--delete-cif-after", action="store_true")
    args = ap.parse_args()

    recs = [json.loads(line) for line in args.manifest_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.mmcif_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    done_pdbs = set()
    if args.results_jsonl.exists():
        for line in args.results_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            st = str(r.get("status", ""))
            if st == "ok" or st.startswith("drop_"):
                done_pdbs.add(r["pdb_id"])

    todo = [r for r in recs if r["pdb_id"].lower() not in done_pdbs]
    print(f"[Tier1/{args.role}] Total={len(recs):,}, done={len(done_pdbs):,}, todo={len(todo):,}", flush=True)

    t0 = time.monotonic()
    ok_cnt = drop_cnt = reuse_cnt = 0
    mode = "a" if args.results_jsonl.exists() else "w"
    with args.results_jsonl.open(mode, encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_one, r, args.role, args.mmcif_dir, args.v2_root, args.out_dir, args.delete_cif_after) for r in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fut.result()
                fout.write(json.dumps(res, ensure_ascii=False, separators=(",", ":")) + "\n")
                if res.get("status") == "ok":
                    ok_cnt += 1
                    if res.get("reused_v2"):
                        reuse_cnt += 1
                else:
                    drop_cnt += 1
                if i % 250 == 0 or i == len(todo):
                    fout.flush()
                    print(f"[Tier1/{args.role}] {i:,}/{len(todo):,} (ok={ok_cnt:,}, reused_v2={reuse_cnt:,}, drop={drop_cnt:,}, {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
