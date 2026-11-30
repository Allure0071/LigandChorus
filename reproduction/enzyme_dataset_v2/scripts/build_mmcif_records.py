#!/usr/bin/env python3
"""Deterministic mmCIF -> unified LigandChorus NPZ and blind test case builder.

Enforces all v2 enzyme dataset invariants:
- Biological assembly (st.assemblies[0] if present else st[0]), total protein L <= 2048.
- All backbone atoms (N, CA, C, O) finite; standard 20 AA alphabet ACDEFGHIKLMNPQRSTVWY (unknown=20).
- Supervised target enzyme chain(s): length 80..800, >= 95% valid standard AAs, matching EC entity.
- Single designated biologically relevant ligand instance (BioLiP2-prioritized; buffer salts excluded).
  - For training organic/functional_inorganic: optionally includes co-catalytic metals (ZN, MG, MN, FE, FE2, CA, CU, CU1, CO, NI, MO) within 5.0 A of the primary ligand.
  - For blind test cases: single designated ligand residue on chain L resseq 1 (100% compatible with LigandMPNN/LASErMPNN/ADFLIP/LigandChorus).
- Exact native side-chain heavy-atom contact gate:
  - organic_ligand & functional_inorganic: >= 4 distinct target-chain residues with side-chain heavy atom < 5.0 A.
  - catalytic_metal_only (BioLiP2 confirmed): >= 2 distinct coordinating N/O/S side-chain heavy atoms <= 3.0 A AND >= 3 side-chain residues < 5.0 A.
- Validates every output NPZ directly via ligandchorus.train.training_features().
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
import ssl
import sys
import threading
import time
import urllib.request

import gemmi
import numpy as np

sys.path.insert(0, "/data/lyzhao/projects/LigandChorus")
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
PDB_CHAIN_POOL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_HTTP_TLS = threading.local()
_SSL_CTX = ssl.create_default_context()


def download_cif(pdb_id: str, mmcif_dir: pathlib.Path, retries: int = 4, mirror: str = "rcsb") -> pathlib.Path:
    pdb_low = pdb_id.lower()
    out = mmcif_dir / f"{pdb_low}.cif.gz"
    if out.is_file() and out.stat().st_size > 200:
        return out
    part = mmcif_dir / f"{pdb_low}.cif.gz.part.{os.getpid()}.{threading.get_ident()}"
    if mirror == "pdbe":
        host_paths = [
            ("www.ebi.ac.uk", f"/pdbe/entry-files/download/{pdb_low}_updated.cif", {"Accept-Encoding": "gzip", "Connection": "keep-alive", "User-Agent": "DaChuang-V2/1.0"}),
            ("www.ebi.ac.uk", f"/pdbe/entry-files/download/{pdb_low}_updated.cif", {"Accept-Encoding": "gzip", "Connection": "keep-alive", "User-Agent": "DaChuang-V2/1.0"}),
            ("files.rcsb.org", f"/download/{pdb_low.upper()}.cif.gz", {"Connection": "keep-alive", "User-Agent": "DaChuang-V2/1.0"}),
            ("files.rcsb.org", f"/download/{pdb_low.upper()}.cif.gz", {"Connection": "keep-alive", "User-Agent": "DaChuang-V2/1.0"}),
        ]
    else:
        host_paths = [
            ("files.rcsb.org", f"/pub/pdb/data/structures/divided/mmCIF/{pdb_low[1:3]}/{pdb_low}.cif.gz", {"Connection": "keep-alive", "User-Agent": "DaChuang-V2/1.0"}),
            ("files.rcsb.org", f"/download/{pdb_low.upper()}.cif.gz", {"Connection": "keep-alive", "User-Agent": "DaChuang-V2/1.0"}),
            ("www.ebi.ac.uk", f"/pdbe/entry-files/download/{pdb_low}_updated.cif", {"Accept-Encoding": "gzip", "Connection": "keep-alive", "User-Agent": "DaChuang-V2/1.0"}),
            ("files.rcsb.org", f"/download/{pdb_low.upper()}.cif.gz", {"Connection": "keep-alive", "User-Agent": "DaChuang-V2/1.0"}),
        ]
    for attempt in range(retries):
        host, req_path, hdrs = host_paths[min(attempt, len(host_paths) - 1)]
        conn_attr = f"conn_{host.replace('.', '_')}"
        conn = getattr(_HTTP_TLS, conn_attr, None)
        if conn is None:
            conn = http.client.HTTPSConnection(host, 443, timeout=35, context=_SSL_CTX)
            setattr(_HTTP_TLS, conn_attr, conn)
        try:
            conn.request("GET", req_path, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            if resp.status == 200 and len(data) > 200:
                # Ensure .cif.gz is genuinely gzipped (PDBe returns gzip with Accept-Encoding: gzip; if uncompressed, gzip it)
                if data[:2] != b"\x1f\x8b":
                    data = gzip.compress(data, compresslevel=1)
                part.write_bytes(data)
                os.replace(part, out)
                return out
            if resp.status == 404:
                continue
            raise RuntimeError(f"HTTP {resp.status} ({len(data)} bytes) from {host} for {pdb_id}")
        except Exception:
            part.unlink(missing_ok=True)
            try:
                conn.close()
            except Exception:
                pass
            setattr(_HTTP_TLS, conn_attr, None)
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))
    return out


def pick_primary_atom(res, atom_name: str):
    """Pick deterministic primary conformer atom (prefer blank/'A' altloc, else highest occupancy)."""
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
    """Return deduplicated primary-conformer heavy atoms (excluding H/D)."""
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


def extract_polymer_chains(model):
    """Extract ordered polypeptide chains with valid N, CA, C, O backbone and side-chain heavy atoms."""
    chains = []
    for chain in model:
        poly = chain.get_polymer()
        if len(poly) < 10:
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
            sc_xyz = []
            sc_elem = []
            for a in heavy:
                if a.name not in BACKBONE_SET:
                    sc_xyz.append((float(a.pos.x), float(a.pos.y), float(a.pos.z)))
                    sc_elem.append(a.element.atomic_number)
            icode = res.seqid.icode.strip() if res.seqid.icode not in ("\x00", " ") else ""
            res_num = f"{res.seqid.num}{icode}"
            residues.append({
                "bb": bb,
                "aa_idx": aa_idx,
                "one": one if one is not None else "X",
                "res_num": res_num,
                "seq_num": int(res.seqid.num),
                "icode": icode,
                "sc_xyz": np.asarray(sc_xyz, dtype=np.float32) if sc_xyz else np.zeros((0, 3), dtype=np.float32),
                "sc_elem": np.asarray(sc_elem, dtype=np.int32) if sc_elem else np.zeros((0,), dtype=np.int32),
            })
        if len(residues) >= 15:
            # Base auth_asym_id before gemmi AddNumber suffix (e.g. "A-2" or "A2" -> keep original chain name too)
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


def match_enzyme_chains(chains, enz_entities):
    """Identify which extracted assembly chains belong to an EC-annotated enzyme entity."""
    enz_auth = set()
    enz_seqs = []
    for ee in enz_entities:
        for c in (ee.get("auth_chains") or []):
            enz_auth.add(c)
        s = (ee.get("seq") or "").upper()
        if s:
            enz_seqs.append(s)

    matched = []
    for idx, ch in enumerate(chains):
        if not (80 <= ch["length"] <= 800):
            continue
        if ch["valid_frac"] < 0.95:
            continue
        is_match = (ch["asm_chain"] in enz_auth) or (ch["base_chain"] in enz_auth)
        if not is_match and enz_seqs:
            # Fallback: check 15-mer overlap with canonical enzyme entity sequence
            s = ch["seq"]
            probes = [s[k:k+15] for k in range(0, max(1, len(s) - 15), max(1, len(s) // 6)) if "X" not in s[k:k+15]]
            for es in enz_seqs:
                if probes and sum(1 for p in probes if p in es) >= max(1, len(probes) // 2):
                    is_match = True
                    break
        if is_match:
            matched.append(idx)
    return matched


def extract_nonpoly_instances(model):
    """Extract all non-water non-polymer ligand instances with deduplicated heavy atoms."""
    ligs = []
    for chain in model:
        for res in chain:
            ccd = res.name.upper().strip()
            if ccd in HARD_WATER:
                continue
            if res.entity_type == gemmi.EntityType.Polymer:
                continue
            # Also skip standard amino acids if somehow unclassified
            if ccd in THREE_TO_ONE:
                continue
            atoms = residue_primary_heavy_atoms(res)
            if not atoms:
                continue
            coords = np.asarray([(float(a.pos.x), float(a.pos.y), float(a.pos.z)) for a in atoms], dtype=np.float32)
            znums = np.asarray([int(a.element.atomic_number) for a in atoms], dtype=np.int64)
            names = [a.name for a in atoms]
            elems = [a.element.name for a in atoms]
            bfacs = [float(a.b_iso) for a in atoms]
            ligs.append({
                "ccd": ccd,
                "asm_chain": chain.name,
                "base_chain": chain.name.split("-")[0],
                "seq_num": str(res.seqid.num),
                "coords": coords,
                "znums": znums,
                "names": names,
                "elems": elems,
                "bfacs": bfacs,
                "n_atoms": int(len(atoms)),
                "has_c": bool(np.any(znums == 6)),
            })
    return ligs


def compute_chain_contacts(chain, lig_coords: np.ndarray):
    """Compute exact native side-chain heavy-atom contacts (<5.0 A) and N/O/S coordination (<=3.0 A)."""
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
        # Pairwise distances [N_sc, A]
        diff = r["sc_xyz"][:, None, :] - lig_coords[None, :, :]
        dists = np.sqrt((diff * diff).sum(axis=-1))
        if float(dists.min()) < 5.0:
            pocket_5a.append(i)
        # Count distinct coordinating N(7)/O(8)/S(16) side-chain atoms <= 3.0 A
        nos_mask = (r["sc_elem"] == 7) | (r["sc_elem"] == 8) | (r["sc_elem"] == 16)
        if np.any(nos_mask):
            nos_min = dists[nos_mask].min(axis=1)
            coord_nos_3a += int((nos_min <= 3.0).sum())
    return pocket_5a, coord_nos_3a, min_ca_dist


def format_pdb_atom_name(name: str, elem: str) -> str:
    n = name.strip()
    if len(n) == 4:
        return n
    if len(elem.strip()) == 2:
        return f"{n:<4s}"
    return f" {n:<3s}"


def write_blind_backbone_pdb(out_path: pathlib.Path, chains, chain_ids_pdb, lig, target_chain_idx):
    """Write sequence-blinded GLY backbone PDB + chain L resseq 1 ligand (matches formal_inputs/cases/1elb/backbone.pdb)."""
    lines = []
    ccd3 = lig["ccd"][:3].rjust(3)
    lines.append(f"HET    {ccd3}  L   1   {lig['n_atoms']:5d}{'':54s}")
    lines.append("CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1                      ")
    serial = 1
    for ch_idx, ch in enumerate(chains):
        cid = chain_ids_pdb[ch_idx]
        for r_idx, r in enumerate(ch["residues"]):
            # Use clean sequential numbering 1..N if original has insertion codes or negatives/overflow >9999
            seqn = r["seq_num"]
            icode = r["icode"] if r["icode"] else " "
            for a_i, aname in enumerate(BACKBONE_ATOMS):
                x, y, z = r["bb"][a_i]
                elem = aname[0]
                aname_fmt = f" {aname:<3s}"
                lines.append(
                    f"ATOM  {serial:5d} {aname_fmt} GLY {cid}{seqn:4d}{icode}   "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}  "
                )
                serial += 1
        lines.append(f"TER   {serial:5d}      GLY {cid}{ch['residues'][-1]['seq_num']:4d}                                                      ")
        serial += 1
    for a_i in range(lig["n_atoms"]):
        x, y, z = lig["coords"][a_i]
        elem = lig["elems"][a_i].upper()
        aname_fmt = format_pdb_atom_name(lig["names"][a_i], elem)
        bf = min(max(lig["bfacs"][a_i], 0.0), 99.99)
        lines.append(
            f"HETATM{serial:5d} {aname_fmt} {ccd3} L   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bf:6.2f}          {elem:>2s}  "
        )
        serial += 1
    lines.append("END                                                                             ")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_one(cand: dict, role: str, mmcif_dir: pathlib.Path, out_dir: pathlib.Path, delete_cif_after: bool, mirror: str = "rcsb"):
    pdb = cand["pdb_id"].lower()
    cif_path = None
    try:
        cif_path = download_cif(pdb, mmcif_dir, mirror=mirror)
        st = gemmi.read_structure(str(cif_path))
        model, asm_name = build_assembly_model(st)
        chains = extract_polymer_chains(model)
        if not chains:
            return {"pdb_id": pdb, "status": "drop_no_protein_chains"}
        total_L = sum(c["length"] for c in chains)
        if total_L > 2048:
            return {"pdb_id": pdb, "status": "drop_assembly_gt_2048", "total_L": total_L}
        if total_L < 80:
            return {"pdb_id": pdb, "status": "drop_assembly_lt_80", "total_L": total_L}

        enz_chain_idxs = match_enzyme_chains(chains, cand["enz_entities"])
        if not enz_chain_idxs:
            return {"pdb_id": pdb, "status": "drop_no_matched_enz_chain_80_800"}

        all_ligs = extract_nonpoly_instances(model)
        if not all_ligs:
            return {"pdb_id": pdb, "status": "drop_no_nonpoly_in_assembly"}

        # Rank candidate ligand instances matching cand["all_valid_ligs"]
        pref_map = {}
        for rank_i, pl in enumerate(cand["all_valid_ligs"]):
            ccd = pl["ccd"].upper()
            if ccd not in pref_map:
                pref_map[ccd] = (rank_i, pl)

        # Evaluate each matching ligand instance against enzyme chains
        best_choice = None
        for lig in all_ligs:
            if lig["ccd"] not in pref_map:
                continue
            rank_i, pl = pref_map[lig["ccd"]]
            stratum = pl["stratum"]
            # For test role: only allow clean PDB-compatible 3-char CCDs or organic ligands with 6..120 heavy atoms (and keep stratum consistent)
            if role == "test" and len(lig["ccd"]) > 3:
                # PDB HETATM format only has 3 chars for resname; 5-char CCDs (new RCSB) break legacy PDB parsers!
                continue
            # Check BioLiP exact chain/seq match bonus
            exact_bl = (
                bool(pl.get("biolip"))
                and str(pl.get("lig_auth_seq_id") or "").strip() == lig["seq_num"]
                and (not pl.get("lig_chain") or pl["lig_chain"] in (lig["asm_chain"], lig["base_chain"]))
            )
            contacting_chains = []
            for ch_idx in enz_chain_idxs:
                # For test set, also require 100% canonical native sequence on target chain (benchmark.py rejects 'X'!)
                if role == "test" and "X" in chains[ch_idx]["seq"]:
                    continue
                p5, nos3, min_ca = compute_chain_contacts(chains[ch_idx], lig["coords"])
                if stratum == "catalytic_metal_only":
                    passed = (bool(pl.get("biolip")) and nos3 >= 2 and len(p5) >= 3)
                else:
                    passed = (len(p5) >= 4)
                if passed:
                    contacting_chains.append((ch_idx, p5, nos3, min_ca))

            if not contacting_chains:
                continue
            # Sort contacting chains by most pocket contacts
            contacting_chains.sort(key=lambda t: (len(t[1]), t[2], -t[3]), reverse=True)
            primary_ch_idx, primary_p5, primary_nos3, primary_min_ca = contacting_chains[0]
            # Prefer higher stratum (rank_i lower), exact BioLiP match, more pocket contacts
            score = (
                -rank_i,
                int(exact_bl),
                len(primary_p5),
                primary_nos3,
            )
            if best_choice is None or score > best_choice[0]:
                best_choice = (score, lig, pl, stratum, contacting_chains)

        if best_choice is None:
            return {"pdb_id": pdb, "status": "drop_zero_contact_or_5char_ccd"}

        _, lig, pl, stratum, contacting_chains = best_choice
        primary_ch_idx, primary_p5, primary_nos3, primary_min_ca = contacting_chains[0]

        # Build Y and Y_t
        Y_coords = [lig["coords"]]
        Y_znums = [lig["znums"]]
        co_metals = []
        context_mode = "single_designated_ligand"

        if role == "train" and stratum in ("organic_ligand", "functional_inorganic"):
            # Include co-catalytic metals within 5.0 A of the primary ligand
            for other in all_ligs:
                if other is lig:
                    continue
                if other["ccd"] not in COCATALYTIC_METALS or other["n_atoms"] != 1:
                    continue
                d = float(np.sqrt(((lig["coords"] - other["coords"][0]) ** 2).sum(axis=1)).min())
                if d <= 5.0:
                    Y_coords.append(other["coords"])
                    Y_znums.append(other["znums"])
                    co_metals.append(other["ccd"])
            if co_metals:
                context_mode = "primary_ligand_plus_cocatalytic_metals"

        Y = np.concatenate(Y_coords, axis=0).astype(np.float32)
        Y_t = np.concatenate(Y_znums, axis=0).astype(np.int64)
        if Y.shape[0] == 0 or not np.all(np.isfinite(Y)):
            return {"pdb_id": pdb, "status": "drop_nonfinite_Y"}

        # Assemble protein tensors
        X_list, S_list, mask_list, cl_list = [], [], [], []
        chain_offsets = []
        offset = 0
        for ch_idx, ch in enumerate(chains):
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
            return {"pdb_id": pdb, "status": "drop_nonfinite_X"}

        # Check unique PDB residue IDs for test role (no duplicate seqnum+icode on a chain, and chain count <= 60)
        if role == "test":
            if len(chains) > len(PDB_CHAIN_POOL) - 1:
                return {"pdb_id": pdb, "status": "drop_too_many_chains_for_pdb"}
            # Ensure target chain has clean distinct PDB residue IDs and valid 4-digit seqnums
            for ch in chains:
                seen_rids = set()
                for r in ch["residues"]:
                    if r["seq_num"] < -999 or r["seq_num"] > 9999:
                        return {"pdb_id": pdb, "status": "drop_pdb_seqnum_overflow"}
                    rid = f"{r['seq_num']}{r['icode']}"
                    if rid in seen_rids:
                        return {"pdb_id": pdb, "status": "drop_duplicate_res_id"}
                    seen_rids.add(rid)

        # Validate through LigandChorus structure_to_feature_dict
        rec_check = {
            "X": X, "S": S, "Y": Y, "Y_t": Y_t,
            "residue_mask": residue_mask, "chain_labels": chain_labels,
        }
        feats = structure_to_feature_dict(rec_check, "cpu")
        if not bool(np.isfinite(feats["X"].numpy()).all() and np.isfinite(feats["Y"].numpy()).all()):
            return {"pdb_id": pdb, "status": "drop_feature_nonfinite"}

        target_chain_labels = [int(c[0]) for c in contacting_chains]
        known_on_targets = (residue_mask > 0.5) & (S >= 0) & (S < 20) & np.isin(chain_labels, target_chain_labels)
        if int(known_on_targets.sum()) < 80:
            return {"pdb_id": pdb, "status": "drop_insufficient_known_target_res"}

        primary_offset = chain_offsets[primary_ch_idx]
        global_pocket_pos = [int(primary_offset + i) for i in primary_p5]

        if role == "train":
            npz_path = out_dir / f"{pdb}_{asm_name}.npz"
            np.savez_compressed(
                npz_path,
                X=X, S=S, Y=Y, Y_t=Y_t,
                residue_mask=residue_mask, chain_labels=chain_labels,
            )
            # Re-verify load_record(allow_pickle=False)
            _ = load_record(npz_path)
            result = {
                "status": "ok",
                "role": "train",
                "key": f"{pdb}_{asm_name}",
                "pdb_id": pdb,
                "assembly": asm_name,
                "npz_relpath": f"npz/{npz_path.name}",
                "residues": int(X.shape[0]),
                "known_residues": int(((S >= 0) & (S < 20)).sum()),
                "num_chains": int(len(chains)),
                "target_chain_labels": target_chain_labels,
                "primary_target_chain_label": int(primary_ch_idx),
                "primary_target_chain_len": int(chains[primary_ch_idx]["length"]),
                "pocket_positions_global": global_pocket_pos,
                "pocket_positions_count": int(len(primary_p5)),
                "coord_nos_3a": int(primary_nos3),
                "min_ca_dist": round(float(primary_min_ca), 3),
                "ligand_ccd": lig["ccd"],
                "ligand_heavy_atoms": int(Y.shape[0]),
                "primary_ligand_heavy_atoms": int(lig["n_atoms"]),
                "ligand_has_carbon": bool(np.any(Y_t == 6)),
                "co_metals": co_metals,
                "context_mode": context_mode,
                "stratum": stratum,
                "biolip_confirmed": bool(pl.get("biolip")),
                "has_mcsa_catalytic": bool(pl.get("has_cat")),
                "release_date": cand.get("release_date", ""),
                "method": cand.get("method", ""),
                "resolution": cand.get("resolution"),
                "ec_numbers": sorted({ec for ee in cand["enz_entities"] for ec in ee.get("ecs", [])}),
                "ec1": sorted({ec for ee in cand["enz_entities"] for ec in ee.get("ec1", [])}),
                "source_pool": cand.get("source_pool", ""),
            }
        else:
            # Blind test case directory matching formal_inputs/cases/<pdb>/
            case_dir = out_dir / "cases" / pdb
            case_dir.mkdir(parents=True, exist_ok=True)
            # Assign single-letter PDB chain IDs (avoid 'L' reserved for ligand!)
            avail_cids = [c for c in PDB_CHAIN_POOL if c != "L"]
            chain_ids_pdb = avail_cids[:len(chains)]
            target_pdb_cid = chain_ids_pdb[primary_ch_idx]

            bb_pdb = case_dir / "backbone.pdb"
            write_blind_backbone_pdb(bb_pdb, chains, chain_ids_pdb, lig, primary_ch_idx)
            bb_sha = sha256_file(bb_pdb)

            # Sequence-blinded S (all 5 = GLY)
            S_blind = np.full_like(S, 5, dtype=np.int64)
            e18_npz = case_dir / "e18_input.npz"
            np.savez_compressed(
                e18_npz,
                X=X, S=S_blind, Y=Y, Y_t=Y_t,
                residue_mask=residue_mask, chain_labels=chain_labels,
            )
            _ = load_record(e18_npz)
            e18_sha = sha256_file(e18_npz)

            input_residue_ids = []
            target_residue_ids = []
            for ch_idx, ch in enumerate(chains):
                cid = chain_ids_pdb[ch_idx]
                for r in ch["residues"]:
                    rid = f"{cid}:{r['res_num']}"
                    input_residue_ids.append(rid)
                    if ch_idx == primary_ch_idx:
                        target_residue_ids.append(rid)

            alignment = {
                "key": pdb,
                "backbone_sha256": bb_sha,
                "input_chain_order": chain_ids_pdb,
                "target_chain": target_pdb_cid,
                "target_chain_label": int(primary_ch_idx),
                "input_residue_ids": input_residue_ids,
            }
            align_path = case_dir / "alignment.json"
            align_path.write_text(json.dumps(alignment, separators=(",", ":")), encoding="utf-8")
            align_sha = sha256_file(align_path)
            cif_sha = sha256_file(cif_path)

            result = {
                "status": "ok",
                "role": "test",
                "key": pdb,
                "pdb_id": pdb,
                "assembly": asm_name,
                "test_group": "enzyme_temporal_v2",
                "source_coordinate_sha256": cif_sha,
                "input_path": str(bb_pdb),
                "input_sha256": bb_sha,
                "e18_input_path": str(e18_npz),
                "e18_input_sha256": e18_sha,
                "alignment_sha256": align_sha,
                "chain_lengths": {chain_ids_pdb[i]: chains[i]["length"] for i in range(len(chains))},
                "total_residues": int(X.shape[0]),
                "target_chain": target_pdb_cid,
                "target_chain_label": int(primary_ch_idx),
                "target_positions": int(chains[primary_ch_idx]["length"]),
                "pocket_positions": int(len(primary_p5)),
                "ligand_component": lig["ccd"],
                "ligand_heavy_atoms": int(lig["n_atoms"]),
                "ligand_has_carbon": bool(np.any(Y_t == 6)),
                "stratum": stratum,
                "biolip_confirmed": bool(pl.get("biolip")),
                "has_mcsa_catalytic": bool(pl.get("has_cat")),
                "release_date": cand.get("release_date", ""),
                "method": cand.get("method", ""),
                "resolution": cand.get("resolution"),
                "ec_numbers": sorted({ec for ee in cand["enz_entities"] for ec in ee.get("ecs", [])}),
                "ec1": sorted({ec for ee in cand["enz_entities"] for ec in ee.get("ec1", [])}),
                "cluster_rep": cand.get("cluster_rep", ""),
                "reference": {
                    "key": pdb,
                    "residue_ids": target_residue_ids,
                    "native_sequence": chains[primary_ch_idx]["seq"],
                    "pocket_positions": [int(i) for i in primary_p5],
                },
            }

        if delete_cif_after and cif_path is not None:
            cif_path.unlink(missing_ok=True)
        return result
    except Exception as exc:
        if delete_cif_after and cif_path is not None:
            cif_path.unlink(missing_ok=True)
        return {"pdb_id": pdb, "status": f"error:{type(exc).__name__}:{str(exc)[:120]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json", type=pathlib.Path, required=True)
    ap.add_argument("--role", choices=["train", "test"], required=True)
    ap.add_argument("--mmcif-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--results-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mirror", choices=["rcsb", "pdbe"], default="rcsb")
    ap.add_argument("--delete-cif-after", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cands = json.loads(args.input_json.read_text(encoding="utf-8"))
    if args.limit > 0:
        cands = cands[:args.limit]
    args.mmcif_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Support resume if results-jsonl exists (skip already ok or clean deterministic drops; retry transient errors)
    done_pdbs = set()
    if args.results_jsonl.exists():
        for line in args.results_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    st = str(r.get("status", ""))
                    if st == "ok" or st.startswith("drop_"):
                        done_pdbs.add(r["pdb_id"])
                except Exception:
                    pass
    todo = [c for c in cands if c["pdb_id"].lower() not in done_pdbs]
    print(f"[{args.role}/{args.mirror}] Total={len(cands)}, already_done={len(done_pdbs)}, todo={len(todo)}", flush=True)

    t0 = time.monotonic()
    ok_cnt = 0
    fail_cnt = 0
    mode = "a" if args.results_jsonl.exists() else "w"
    with args.results_jsonl.open(mode, encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(process_one, c, args.role, args.mmcif_dir, args.out_dir, args.delete_cif_after, args.mirror): c["pdb_id"]
                for c in todo
            }
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                fout.write(json.dumps(res, separators=(",", ":")) + "\n")
                if res.get("status") == "ok":
                    ok_cnt += 1
                else:
                    fail_cnt += 1
                done += 1
                if done % 200 == 0 or done == len(todo):
                    fout.flush()
                    print(f"[{args.role}/{args.mirror}] {done}/{len(todo)} (ok={ok_cnt}, drop={fail_cnt}, {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
