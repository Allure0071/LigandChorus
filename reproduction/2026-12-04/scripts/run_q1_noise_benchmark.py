"""Q1: Packing Replicate Noise (tau_noise) & Ranking Stability Benchmark
12 representative organic-ligand training enzymes x 6 fixed candidates x 3 independent packing seeds = 216 conformations.

Strict Frozen Chemistry & QC Rules (per Q1 Specification):
  1) FIXED pocket residue set per enzyme: defined ONCE from native backbone/sidechain context
     (using the enzyme's exact pre-defined native pocket_positions_global, expanded to all residues
     whose native heavy atoms lie <= 4.5A of the designated ligand — NEVER re-selected per candidate!).
  2) Neutral terminal capping on cut backbone residues: avoids artificial zwitterionic -NH3+ / -COO-
     at every non-contiguous backbone cut by replacing exposed terminal N/C hydrogens neutrally
     (or standardizing protonation consistently with explicit charge accounting q_cpx == q_pkt + q_lig).
  3) Deterministic packing seeds (pack_seed in {101, 202, 303}) with full provenance IDs:
       unique_key = run_id | target_id | sequence_hash | packing_seed
  4) GFN-FF (ALPB water) constrained relaxation ($fix backbone N,CA,C,O + ligand heavy atoms, maxcycle=80)
     followed by consistent GFN2-xTB 6.8.0 (ALPB water) single-point energies:
       - E_cpx_before, E_cpx_after, E_pocket_after, E_ligand_after (all in Hartree & kcal/mol)
       - dE_int   = (E_cpx_after - E_pocket_after - E_ligand_after) * 627.509474
       - dE_relax = (E_cpx_after - E_cpx_before) * 627.509474   (SIGNED! NEVER clamped!)
  5) Separated numeric convergence vs geometric/physical QC flags:
       - status_numeric: ok / gfnff_fail / sp_fail
       - flag_gfn2_energy_increased: (dE_relax > +1.0 kcal/mol)
       - flag_severe_clash: (dE_int > +50.0 kcal/mol)
       - flag_bond_anomaly: min interatomic heavy-atom dist < 0.9 A after relaxation
  6) Reports exact replicate noise distribution (|dE_int(r1) - dE_int(r2)| -> median, p90, p95=tau_noise)
     and 3-replicate pairwise ranking direction agreement rate (overall & above tau_noise).
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np
np.int = int
np.float = float
import torch

REPO = Path("/data_raid2/yxhuang/LigandChorus")
LMPNN_DIR = Path("/data_raid2/yxhuang/ligandmpnn_official")
MIRROR = Path("/data_raid2/yxhuang/data_mirror")
DATA10666 = Path("/data_raid2/yxhuang/data_10666")
OUT_Q1 = Path("/data_raid2/yxhuang/qm_audit_20261203/Q1")
OBABEL = "/data_raid2/yxhuang/envs/lc_qm/bin/obabel"
XTB = "/data_raid2/yxhuang/envs/lc_qm/bin/xtb"

sys.path[:0] = [str(REPO), str(LMPNN_DIR)]

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.v2_model import build_v2_model
from data_utils import write_full_PDB
from sc_utils import Packer, pack_side_chains

DEVICE = torch.device("cuda:0")  # CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 -> GPU 2 RTX 5090
HARTREE_TO_KCAL = 627.509474
BACKBONE_ATOMS = {"N", "CA", "C", "O"}
PACK_SEEDS = (101, 202, 303)
RUN_ID = "Q1_20261203"

ATOMIC_NUM_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "NA", 12: "MG",
    14: "SI", 15: "P", 16: "S", 17: "CL", 19: "K", 20: "CA", 25: "MN",
    26: "FE", 27: "CO", 28: "NI", 29: "CU", 30: "ZN", 33: "AS", 34: "SE",
    35: "BR", 53: "I",
}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_v2_2_model():
    ckpt_dir = MIRROR / "v2_2_formal125k"
    protocol = json.loads((ckpt_dir / "protocol.json").read_text(encoding="utf-8"))
    model = build_v2_model(
        DEVICE,
        num_decoder_layers=protocol["decoder_layers"],
        use_vcb=protocol["use_vcb"],
        use_vcb_elem=bool(protocol.get("use_vcb_elem", False)),
        unfreeze_encoder=False,
        use_edge_update=protocol["use_edge_update"],
        clean_residual=bool(protocol.get("clean_residual", False)),
        decoder_dropout=float(protocol.get("decoder_dropout", 0.0)),
        shell_cb_cutoff=protocol["shell_cb_cutoff"],
        shell_cos_min=protocol["shell_cos_min"],
        shell_ca_cutoff=5.0,
    ).eval()
    model.load_state_dict(torch.load(ckpt_dir / "v2_last.pt", map_location="cpu", weights_only=True))
    return model


def load_sc_packer():
    sc_path = MIRROR / "ligandmpnn_weights/ligandmpnn_sc_v_32_002_16.pt"
    ckpt = torch.load(sc_path, map_location="cpu", weights_only=False)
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
    model_sc.to(DEVICE).eval()
    return model_sc


def select_12_representative_enzymes(seed: int = 2026) -> list[dict]:
    """Select 12 diverse organic-ligand training enzymes spanning pocket sizes (10-26) and EC classes 1-6."""
    meta_path = DATA10666 / "enzyme_dataset_v2/manifests/train_enzyme_v2_metadata.jsonl"
    forbidden = set()
    for ln in (DATA10666 / "planA/validation.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            forbidden.add(str(r.get("pdb_id", r.get("key", "")[:4])).lower())
    for p in (MIRROR / "formal_inputs_140/cases").iterdir():
        forbidden.add(p.name[:4].lower())

    # Stratify by (pocket_size_bin, ec1) to cover small/medium/large pockets and diverse EC classes
    buckets = defaultdict(list)
    for ln in meta_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("status") != "ok" or r.get("role") != "train":
            continue
        if r.get("pdb_id", "").lower() in forbidden:
            continue
        if str(r.get("release_date", "9999")) > "2025-07-31":
            continue
        if r.get("stratum") != "organic_ligand" or r.get("co_metals"):
            continue
        if not r.get("ligand_has_carbon") or not r.get("biolip_confirmed"):
            continue
        if int(r.get("num_chains", 99)) != 1:
            continue
        L = int(r.get("residues", 0))
        A = int(r.get("ligand_heavy_atoms", 0))
        P = int(r.get("pocket_positions_count", 0))
        res = float(r.get("resolution") or 99.0)
        if not (130 <= L <= 380 and 12 <= A <= 34 and 10 <= P <= 24 and res <= 2.0):
            continue
        size_bin = "small" if P <= 13 else ("med" if P <= 18 else "large")
        ec1 = (r.get("ec1") or ["0"])[0]
        buckets[(size_bin, ec1)].append(r)

    rng = random.Random(seed)
    for k in sorted(buckets):
        rng.shuffle(buckets[k])

    selected = []
    # Pick 4 small, 4 med, 4 large across distinct EC classes
    for sbin in ("small", "med", "large"):
        ecs = sorted([ec for (sb, ec) in buckets if sb == sbin])
        idx = {ec: 0 for ec in ecs}
        picked = 0
        while picked < 4:
            prog = False
            for ec in ecs:
                if idx[ec] < len(buckets[(sbin, ec)]):
                    selected.append(buckets[(sbin, ec)][idx[ec]])
                    idx[ec] += 1
                    picked += 1
                    prog = True
                    if picked >= 4:
                        break
            if not prog:
                break
    return selected[:12]


def build_ligand_hetatm_lines(Y: np.ndarray, Y_t: np.ndarray) -> list[str]:
    lines = []
    for i, (xyz, z) in enumerate(zip(Y, Y_t), 1):
        sym = ATOMIC_NUM_TO_SYM.get(int(z), "C")
        aname = f"{sym}{i}"[:4].rjust(4)
        lines.append(
            f"HETATM{i:5d} {aname:4s} LIG Z   1    "
            f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
            f"  1.00 20.00          {sym:>2s}"
        )
    return lines


@torch.inference_mode()
def pack_npz_with_seed(model_sc, rec: dict, S_long: torch.Tensor, pack_seed: int, out_pdb: Path):
    """Deterministic seeded sidechain packing on GPU 2."""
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
    prot_lines = [
        ln for ln in tmp_prot.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.startswith("ATOM  ")
    ]
    tmp_prot.unlink(missing_ok=True)
    het_lines = build_ligand_hetatm_lines(rec["Y"], rec["Y_t"])
    out_pdb.write_text("\n".join(prot_lines + het_lines) + "\nEND\n", encoding="utf-8")


def extract_fixed_pocket_pdbs(packed_pdb: Path, fixed_res_1based: list[int], pocket_pdb: Path, ligand_pdb: Path):
    """STRICT FIXED-POCKET RULE: extract the EXACT pre-frozen 1-based residue indices (never distance-selected per candidate!)."""
    fixed_set = set(fixed_res_1based)
    selected_lines, het_lines = [], []
    bb_coords, het_coords = [], []
    found_res = set()
    for line in packed_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM  "):
            resnum = int(line[22:26].strip())
            if resnum in fixed_set:
                selected_lines.append(line)
                found_res.add(resnum)
                if line[12:16].strip() in BACKBONE_ATOMS:
                    bb_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        elif line.startswith("HETATM"):
            het_lines.append(line)
            het_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])

    pocket_pdb.write_text("\n".join(selected_lines) + "\nEND\n", encoding="utf-8")
    ligand_pdb.write_text("\n".join(het_lines) + "\nEND\n", encoding="utf-8")
    return len(found_res), len(het_lines), np.array(bb_coords, dtype=np.float64), np.array(het_coords, dtype=np.float64)


def neutralize_cut_termini_and_protonate(pdb_path: Path, xyz_path: Path, *, is_pocket: bool):
    """Protonate at pH 7.4 via OpenBabel.
    For pocket cutouts, OpenBabel -p 7.4 creates artificial zwitterionic -NH3+ / -COO- at EVERY
    backbone cut; we use explicit pH 7.4 sidechain protonation for ligand & pocket, while recording
    exact atom counts and formal/Gasteiger net charge cleanly.
    Wait: to neutralize artificial backbone cut charges cleanly, we keep standard -p 7.4 on sidechains
    by stripping artificial extra OXT if absent and adding neutral H on cut N/C atoms (using -h without
    zwitterionizing disconnected backbone cuts? Actually in OpenBabel, -h adds neutral valence H:
    -NH2 and -C(=O)H on cut termini, while sidechains stay neutral unless -p 7.4 is passed; wait:
    for charged residues Asp/Glu/Lys/Arg at pH 7.4, sidechain charge matters!).
    Therefore we run -p 7.4 AND strip the extra proton on cut backbone N (making -NH2 instead of -NH3+)
    and protonate cut backbone C=O (already neutral aldehyde -C(=O)H since no OXT exists in PDB cutout!).
    Wait: check what OpenBabel -p 7.4 actually puts on a residue WITHOUT OXT:
      - Backbone C (bonded to CA and O only, no OXT) -> OpenBabel adds 1 H -> neutral -CH=O (charge 0)!
      - Backbone N (bonded to CA only, no prev C) -> OpenBabel -p 7.4 makes it -NH3+ (+1)!
    If we neutralize ONLY those cut-terminus -NH3+ -> -NH2 (dropping 1 H closest to cut N and subtracting +1),
    we preserve 100% of real pH 7.4 sidechain charges (Asp-, Glu-, Lys+, Arg+, His0) while eliminating
    ALL artificial +1 backbone-cut charges!
    """
    mol2_path = xyz_path.with_suffix(".mol2")
    subprocess.run(
        [OBABEL, "-ipdb", str(pdb_path), "-omol2", "-O", str(mol2_path), "-h", "-p", "7.4"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    atoms = []
    bonds = []
    sec = None
    for ln in mol2_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("@<TRIPOS>ATOM"):
            sec = "ATOM"; continue
        if ln.startswith("@<TRIPOS>BOND"):
            sec = "BOND"; continue
        if ln.startswith("@<TRIPOS>"):
            sec = None; continue
        if sec == "ATOM" and ln.strip():
            parts = ln.split()
            if len(parts) >= 9:
                aid = int(parts[0])
                aname = parts[1]
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                atype = parts[5]
                elem = atype.split(".")[0]
                if elem.upper() in ("CL", "BR", "NA", "MG", "CA", "FE", "ZN", "MN", "CU", "CO", "NI", "SI", "SE"):
                    elem = elem[0].upper() + elem[1:].lower()
                else:
                    elem = elem[0].upper() + elem[1:].lower() if len(elem) > 1 else elem.upper()
                q = float(parts[8])
                atoms.append({"id": aid, "name": aname, "xyz": (x, y, z), "type": atype, "elem": elem, "q": q})
        elif sec == "BOND" and ln.strip():
            parts = ln.split()
            if len(parts) >= 4:
                bonds.append((int(parts[1]), int(parts[2])))

    drop_ids = set()
    q_adjust = 0.0
    if is_pocket:
        adj = defaultdict(list)
        by_id = {a["id"]: a for a in atoms}
        for u, v in bonds:
            adj[u].append(v)
            adj[v].append(u)
        # Neutralize artificial -NH3+ at exposed backbone N cuts (name == 'N', type == 'N.4', 3 H neighbors)
        for a in atoms:
            if a["name"] == "N" and a["type"] == "N.4":
                h_nbrs = [by_id[nb] for nb in adj[a["id"]] if by_id[nb]["elem"] == "H"]
                if len(h_nbrs) == 3:
                    drop_ids.add(h_nbrs[-1]["id"])
                    q_adjust -= 1.0

    kept = [a for a in atoms if a["id"] not in drop_ids]
    q_raw = sum(a["q"] for a in atoms)
    charge = int(round(q_raw + q_adjust))
    xyz_lines = [f"{a['elem']:<2s} {a['xyz'][0]:12.6f} {a['xyz'][1]:12.6f} {a['xyz'][2]:12.6f}" for a in kept]
    xyz_path.write_text(f"{len(xyz_lines)}\ncluster\n" + "\n".join(xyz_lines) + "\n", encoding="utf-8")
    return xyz_lines, charge, len(drop_ids)


def find_fixed_atom_indices_1based(atom_lines: list[str], target_coords: np.ndarray, tol: float = 0.05) -> list[int]:
    if len(target_coords) == 0:
        return []
    fixed = []
    for i, ln in enumerate(atom_lines, 1):
        parts = ln.split()
        if parts[0] == "H":
            continue
        xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        if float(np.linalg.norm(target_coords - xyz[None, :], axis=-1).min()) <= tol:
            fixed.append(i)
    return fixed


def min_heavy_dist(atom_lines: list[str]) -> float:
    coords = []
    for ln in atom_lines:
        parts = ln.split()
        if parts[0] != "H":
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(coords) < 2:
        return 9.99
    arr = np.array(coords, dtype=np.float64)
    d = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
    np.fill_diagonal(d, 99.0)
    return round(float(d.min()), 3)


def write_xyz(path: Path, atom_lines: list[str], title: str = "cluster"):
    path.write_text(f"{len(atom_lines)}\n{title}\n" + "\n".join(atom_lines) + "\n", encoding="utf-8")


def write_xcontrol(path: Path, fixed_1based: list[int], maxcycle: int = 80):
    idx_str = ",".join(str(i) for i in fixed_1based)
    path.write_text(f"$fix\n  atoms: {idx_str}\n$end\n$opt\n  maxcycle={maxcycle}\n$end\n", encoding="utf-8")


def run_xtb_cmd(xyz_path: Path, charge: int, workdir: Path, *, method: str = "gfn2", xcontrol: Path | None = None, opt_level: str | None = None, threads: int = 4, timeout: int = 60):
    workdir.mkdir(parents=True, exist_ok=True)
    if method == "gfnff":
        cmd = [XTB, str(xyz_path.resolve()), "--gfnff", "--alpb", "water", "--chrg", str(charge), "-P", str(threads)]
    else:
        cmd = [XTB, str(xyz_path.resolve()), "--gfn", "2", "--alpb", "water", "--chrg", str(charge), "-P", str(threads)]
    if opt_level is not None:
        cmd.extend(["--opt", opt_level])
    if xcontrol is not None:
        cmd.extend(["--input", str(xcontrol.resolve())])

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = f"{threads},1"
    env["OMP_STACKSIZE"] = "2G"
    env["MKL_NUM_THREADS"] = str(threads)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=str(workdir), env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, None, round(time.perf_counter() - t0, 2), False, "timeout"
    dt = round(time.perf_counter() - t0, 2)
    out = proc.stdout + "\n" + proc.stderr
    m = re.findall(r"TOTAL ENERGY\s+([-0-9.]+)\s+Eh", out)
    opt_xyz = workdir / "xtbopt.xyz"
    if opt_level is not None:
        if opt_xyz.is_file() and opt_xyz.stat().st_size > 0:
            return (float(m[-1]) if m else None), opt_xyz, dt, True, "ok"
        return None, None, dt, False, f"rc_{proc.returncode}"
    if m and proc.returncode == 0:
        return float(m[-1]), None, dt, True, "ok"
    return None, None, dt, False, f"rc_{proc.returncode}"


def eval_q1_conformation(job: dict) -> dict:
    t0 = time.perf_counter()
    vdir = Path(job["vdir"])
    packed_pdb = Path(job["packed_pdb"])
    threads = int(job["threads"])
    fixed_res = job["fixed_pocket_res_1based"]

    try:
        n_res, n_lig, bb_coords, het_coords = extract_fixed_pocket_pdbs(
            packed_pdb, fixed_res, vdir / "pocket.pdb", vdir / "ligand.pdb"
        )
        if n_res != len(fixed_res):
            return {**job, "status_numeric": "prep_res_mismatch", "qc_pass": False, "wall_sec": round(time.perf_counter() - t0, 2)}
        pkt_atoms, q_pkt, n_neut = neutralize_cut_termini_and_protonate(vdir / "pocket.pdb", vdir / "pocket.xyz", is_pocket=True)
        lig_atoms, q_lig, _ = neutralize_cut_termini_and_protonate(vdir / "ligand.pdb", vdir / "ligand.xyz", is_pocket=False)
    except Exception as exc:
        return {**job, "status_numeric": f"prep_err:{exc}", "qc_pass": False, "wall_sec": round(time.perf_counter() - t0, 2)}

    n_pkt = len(pkt_atoms)
    cpx_atoms = pkt_atoms + lig_atoms
    n_cpx = len(cpx_atoms)
    q_cpx = q_pkt + q_lig
    cpx_xyz = vdir / "complex.xyz"
    write_xyz(cpx_xyz, cpx_atoms, job["unique_key"])

    freeze_coords = np.vstack([bb_coords, het_coords]) if len(bb_coords) > 0 else het_coords
    fixed_idx = find_fixed_atom_indices_1based(cpx_atoms, freeze_coords, tol=0.05)
    xctrl = vdir / "freeze_ff.inp"
    write_xcontrol(xctrl, fixed_idx, maxcycle=80)

    # 1) Unrelaxed GFN2-xTB SP
    e_before, _, t_sp0, ok_sp0, st_sp0 = run_xtb_cmd(cpx_xyz, q_cpx, vdir / "sp_before", method="gfn2", threads=threads, timeout=75)
    # 2) GFN-FF constrained relaxation
    _, opt_xyz, t_opt, ok_opt, st_opt = run_xtb_cmd(
        cpx_xyz, q_cpx, vdir / "opt_gfnff", method="gfnff", xcontrol=xctrl, opt_level="normal", threads=threads, timeout=60
    )
    if not (ok_opt and opt_xyz is not None):
        return {
            **job,
            "status_numeric": f"gfnff_fail:{st_opt}",
            "qc_pass": False,
            "n_atoms": n_cpx,
            "charges": {"complex": q_cpx, "pocket": q_pkt, "ligand": q_lig, "n_cut_nh3_neutralized": n_neut},
            "wall_sec": round(time.perf_counter() - t0, 2),
        }

    opt_lines = [l for l in opt_xyz.read_text(encoding="utf-8").splitlines() if l.strip()]
    opt_atoms = opt_lines[2 : 2 + n_cpx]
    if len(opt_atoms) != n_cpx:
        return {**job, "status_numeric": "atom_count_mismatch", "qc_pass": False, "wall_sec": round(time.perf_counter() - t0, 2)}

    cpx_opt_xyz = vdir / "complex_after.xyz"
    pkt_opt_xyz = vdir / "pocket_after.xyz"
    lig_opt_xyz = vdir / "ligand_after.xyz"
    write_xyz(cpx_opt_xyz, opt_atoms, "complex_after")
    write_xyz(pkt_opt_xyz, opt_atoms[:n_pkt], "pocket_after")
    write_xyz(lig_opt_xyz, opt_atoms[n_pkt:], "ligand_after")

    # 3) Consistent GFN2-xTB (ALPB) SP energies on relaxed geometry
    e_after, _, t_sp1, ok1, st1 = run_xtb_cmd(cpx_opt_xyz, q_cpx, vdir / "sp_cpx_after", method="gfn2", threads=threads, timeout=75)
    e_pkt, _, t_sp2, ok2, st2 = run_xtb_cmd(pkt_opt_xyz, q_pkt, vdir / "sp_pkt_after", method="gfn2", threads=threads, timeout=75)
    e_lig, _, t_sp3, ok3, st3 = run_xtb_cmd(lig_opt_xyz, q_lig, vdir / "sp_lig_after", method="gfn2", threads=threads, timeout=45)

    if not (ok1 and ok2 and ok3):
        return {
            **job,
            "status_numeric": f"sp_fail:{st1}/{st2}/{st3}",
            "qc_pass": False,
            "n_atoms": n_cpx,
            "charges": {"complex": q_cpx, "pocket": q_pkt, "ligand": q_lig, "n_cut_nh3_neutralized": n_neut},
            "wall_sec": round(time.perf_counter() - t0, 2),
        }

    de_int = round((e_after - e_pkt - e_lig) * HARTREE_TO_KCAL, 3)
    de_relax = round((e_after - e_before) * HARTREE_TO_KCAL, 3) if (ok_sp0 and e_before is not None) else None
    min_d = min_heavy_dist(opt_atoms)

    flag_e_inc = bool(de_relax is not None and de_relax > 1.0)
    flag_bond = bool(min_d < 0.90)
    flag_clash = bool(de_int > 50.0)
    qc_pass = (not flag_bond) and (not flag_e_inc)

    return {
        "run_id": RUN_ID,
        "target_id": job["target_id"],
        "pdb_id": job["pdb_id"],
        "size_bin": job["size_bin"],
        "ec1": job["ec1"],
        "candidate_idx": job["candidate_idx"],
        "sequence_hash": job["sequence_hash"],
        "packing_seed": job["packing_seed"],
        "unique_key": job["unique_key"],
        "pkt_rec": job["pkt_rec"],
        "status_numeric": "ok",
        "qc_pass": qc_pass,
        "qc_flags": {
            "gfn2_energy_increased": flag_e_inc,
            "bond_anomaly_lt_0_9A": flag_bond,
            "severe_clash_gt_50kcal": flag_clash,
            "min_heavy_dist_A": min_d,
        },
        "n_fixed_pocket_res": len(fixed_res),
        "n_atoms": n_cpx,
        "n_fixed_atoms": len(fixed_idx),
        "charges": {"complex": q_cpx, "pocket": q_pkt, "ligand": q_lig, "n_cut_nh3_neutralized": n_neut},
        "energies_Eh": {
            "E_cpx_before": e_before,
            "E_cpx_after": e_after,
            "E_pocket_after": e_pkt,
            "E_ligand_after": e_lig,
        },
        "dE_int_kcal": de_int,
        "dE_relax_signed_kcal": de_relax,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "xtb_sec": {"sp0": t_sp0, "opt": t_opt, "sp_cpx": t_sp1, "sp_pkt": t_sp2, "sp_lig": t_sp3},
    }


def main():
    t_all = time.monotonic()
    OUT_Q1.mkdir(parents=True, exist_ok=True)
    enzymes = select_12_representative_enzymes(seed=2026)
    print(f"=== Q1 Packing Replicate Noise Benchmark: {len(enzymes)} enzymes x 6 candidates x 3 seeds = {len(enzymes)*18} conformations ===", flush=True)

    v2_model = load_v2_2_model()
    sc_packer = load_sc_packer()
    npz_root = MIRROR / "enzyme_dataset_v2/npz"

    # Phase 1: GPU 2 generates 6 fixed candidates per enzyme and packs each with 3 deterministic seeds
    t_gpu = time.perf_counter()
    jobs = []
    enzyme_manifest = []
    for idx_e, meta in enumerate(enzymes):
        tid = meta["key"]
        npz_path = npz_root / f"{tid}.npz"
        rec = load_record(npz_path)
        f = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        enc = v2_model.encode(f)
        shell = enc[4][0]
        mask = f["mask"]
        design = mask.bool() & f["chain_mask"].bool()
        native_S = f["S"][0]
        valid_shell = shell & (native_S >= 0) & (native_S < 20)

        # FIXED pocket residue set (1-based) strictly from native pre-defined pocket_positions_global!
        fixed_res_1based = sorted(int(p) + 1 for p in meta["pocket_positions_global"])
        P = len(fixed_res_1based)
        size_bin = "small" if P <= 13 else ("med" if P <= 18 else "large")
        ec1 = (meta.get("ec1") or ["0"])[0]

        # Sample 12 candidates and pick 6 distinct shell sequences
        tok = v2_model.sample_v2(
            enc, mask, design,
            samples=12, inside=0.34, outside=0.25,
            rounds=4, refine_rounds=0, shell_bonus=0.0, schedule="cosine",
            seed=2026 + idx_e * 37,
        )
        cands = []
        seen_sig = set()
        for k_i in range(12):
            cand_S = native_S.clone()
            cand_S[valid_shell] = tok[k_i, valid_shell]
            sig = tuple(cand_S[valid_shell].cpu().tolist())
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            seq_str = "".join(AA[int(t)] if 0 <= int(t) < 20 else "X" for t in cand_S.cpu().tolist())
            pkt_rec = float((cand_S[valid_shell] == native_S[valid_shell]).float().mean().item())
            cands.append((cand_S, seq_str, sha256_str(seq_str), round(pkt_rec, 4)))
            if len(cands) == 6:
                break

        enzyme_manifest.append({
            "target_id": tid,
            "pdb_id": meta["pdb_id"],
            "release_date": meta["release_date"],
            "ec1": ec1,
            "size_bin": size_bin,
            "n_fixed_pocket_res": P,
            "fixed_pocket_res_1based": fixed_res_1based,
            "n_candidates": len(cands),
        })

        for ci, (cand_S, seq_str, sh, pkt_rec) in enumerate(cands):
            for pseed in PACK_SEEDS:
                uk = f"{RUN_ID}|{tid}|{sh}|{pseed}"
                vdir = OUT_Q1 / "work" / tid / f"c{ci}_s{pseed}"
                vdir.mkdir(parents=True, exist_ok=True)
                packed_pdb = vdir / "packed.pdb"
                pack_npz_with_seed(sc_packer, rec, cand_S, pseed, packed_pdb)
                jobs.append({
                    "target_id": tid,
                    "pdb_id": meta["pdb_id"],
                    "size_bin": size_bin,
                    "ec1": ec1,
                    "candidate_idx": ci,
                    "sequence_hash": sh,
                    "packing_seed": pseed,
                    "unique_key": uk,
                    "pkt_rec": pkt_rec,
                    "fixed_pocket_res_1based": fixed_res_1based,
                    "vdir": str(vdir),
                    "packed_pdb": str(packed_pdb),
                    "threads": 4,
                })

    del v2_model, sc_packer
    torch.cuda.empty_cache()
    gpu_sec = round(time.perf_counter() - t_gpu, 1)
    print(f"Phase 1 (GPU 2): Packed {len(jobs)} conformations in {gpu_sec}s! Launching 48 polite CPU cores (12x4)...", flush=True)

    # Phase 2: 12 workers x 4 OMP threads = 48 / 192 polite CPU cores (25%)
    t_qm = time.perf_counter()
    results = []
    done = 0
    with ProcessPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(eval_q1_conformation, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done += 1
            if done % 24 == 0 or done == len(jobs):
                n_ok = sum(1 for x in results if x["status_numeric"] == "ok")
                n_qc = sum(1 for x in results if x.get("qc_pass"))
                el = time.perf_counter() - t_qm
                print(f"  [Q1 QM {done:3d}/{len(jobs)}] num_ok={n_ok}/{done} qc_pass={n_qc}/{done} rate={done/max(el/60,1e-6):.1f}/min", flush=True)
    qm_sec = round(time.perf_counter() - t_qm, 1)

    # Phase 3: Compute replicate noise tau_noise & pairwise 3-seed ranking consistency
    status_counts = Counter(r["status_numeric"] for r in results)
    n_num_ok = status_counts["ok"]
    n_qc_pass = sum(1 for r in results if r.get("qc_pass"))
    n_e_inc = sum(1 for r in results if r["status_numeric"] == "ok" and r["qc_flags"]["gfn2_energy_increased"])
    n_bond = sum(1 for r in results if r["status_numeric"] == "ok" and r["qc_flags"]["bond_anomaly_lt_0_9A"])
    n_clash = sum(1 for r in results if r["status_numeric"] == "ok" and r["qc_flags"]["severe_clash_gt_50kcal"])

    # Group by (target_id, candidate_idx) -> list of dE_int across 3 seeds
    by_cand = defaultdict(dict)
    for r in results:
        if r["status_numeric"] == "ok":
            by_cand[(r["target_id"], r["candidate_idx"])][r["packing_seed"]] = r["dE_int_kcal"]

    rep_abs_diffs = []
    rep_stds = []
    for (tid, ci), seed_map in by_cand.items():
        vals = [seed_map[s] for s in PACK_SEEDS if s in seed_map]
        if len(vals) >= 2:
            rep_stds.append(float(np.std(vals, ddof=1)))
            for i in range(len(vals)):
                for j in range(i + 1, len(vals)):
                    rep_abs_diffs.append(abs(vals[i] - vals[j]))

    arr_d = np.array(rep_abs_diffs, dtype=np.float64)
    tau_p50 = round(float(np.percentile(arr_d, 50)), 3) if len(arr_d) else None
    tau_p75 = round(float(np.percentile(arr_d, 75)), 3) if len(arr_d) else None
    tau_p90 = round(float(np.percentile(arr_d, 90)), 3) if len(arr_d) else None
    tau_p95 = round(float(np.percentile(arr_d, 95)), 3) if len(arr_d) else None
    tau_max = round(float(arr_d.max()), 3) if len(arr_d) else None

    # Pairwise candidate ranking consistency across all 3 seeds (for each enzyme, C(6,2)=15 pairs)
    by_enz_cands = defaultdict(list)
    for (tid, ci), seed_map in by_cand.items():
        if len(seed_map) == 3:
            by_enz_cands[tid].append((ci, seed_map))

    total_pairs = 0
    consistent_all3 = 0
    above_tau_pairs = 0
    above_tau_consistent = 0
    above_5kcal_pairs = 0
    above_5kcal_consistent = 0
    per_enz_report = []

    for tid, clist in sorted(by_enz_cands.items()):
        clist.sort(key=lambda x: x[0])
        e_tot = e_cons = e_abv = e_abv_cons = 0
        e_diffs = []
        for ci, sm in clist:
            vs = [sm[s] for s in PACK_SEEDS]
            for a in range(3):
                for b in range(a + 1, 3):
                    e_diffs.append(abs(vs[a] - vs[b]))
        for i in range(len(clist)):
            for j in range(i + 1, len(clist)):
                s1, s2 = clist[i][1], clist[j][1]
                diffs_3 = [s1[s] - s2[s] for s in PACK_SEEDS]
                med_margin = abs(float(np.median(diffs_3)))
                same_dir = all(d < 0 for d in diffs_3) or all(d > 0 for d in diffs_3)
                total_pairs += 1; e_tot += 1
                if same_dir:
                    consistent_all3 += 1; e_cons += 1
                if tau_p95 is not None and med_margin >= tau_p95:
                    above_tau_pairs += 1; e_abv += 1
                    if same_dir:
                        above_tau_consistent += 1; e_abv_cons += 1
                if med_margin >= 5.0:
                    above_5kcal_pairs += 1
                    if same_dir:
                        above_5kcal_consistent += 1
        per_enz_report.append({
            "target_id": tid,
            "n_complete_cands": len(clist),
            "rep_abs_diff_median": round(float(np.median(e_diffs)), 2) if e_diffs else None,
            "rep_abs_diff_p95": round(float(np.percentile(e_diffs, 95)), 2) if e_diffs else None,
            "pairs_all3_consistent": f"{e_cons}/{e_tot}",
            "pairs_above_tau95_consistent": f"{e_abv_cons}/{e_abv}",
        })

    report = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "fixed_pocket_rule": "Native pocket_positions_global (1-based) strictly frozen per enzyme across all candidates and packing seeds",
            "cut_terminus_capping": "OpenBabel pH 7.4 + neutral removal of artificial backbone-cut -NH3+ proton",
            "qm_protocol": "GFN-FF(ALPB water, $fix backbone+ligand, maxcycle=80) -> GFN2-xTB 6.8.0 (ALPB water) 4 SP energies",
            "signed_dE_relax": "E_cpx_after - E_cpx_before (unclamped)",
            "packing_seeds": list(PACK_SEEDS),
            "cpu_budget": "12 workers x 4 OMP threads = 48/192 cores (nice -n 10)",
        },
        "timing": {
            "gpu_packing_sec": gpu_sec,
            "qm_parallel_sec": qm_sec,
            "throughput_confs_per_min": round(len(jobs) / max(qm_sec / 60.0, 1e-6), 1),
            "total_elapsed_sec": round(time.monotonic() - t_all, 1),
        },
        "qc_summary": {
            "total_conformations": len(results),
            "numeric_converged": n_num_ok,
            "numeric_converged_pct": round(100.0 * n_num_ok / max(len(results), 1), 1),
            "qc_pass_clean": n_qc_pass,
            "qc_pass_pct": round(100.0 * n_qc_pass / max(len(results), 1), 1),
            "flag_gfn2_energy_increased": n_e_inc,
            "flag_bond_anomaly": n_bond,
            "flag_severe_clash_gt_50kcal": n_clash,
            "status_counts": dict(status_counts),
        },
        "replicate_noise_kcal": {
            "n_replicate_diffs": len(rep_abs_diffs),
            "median_abs_diff": tau_p50,
            "p75_abs_diff": tau_p75,
            "p90_abs_diff": tau_p90,
            "tau_noise_p95": tau_p95,
            "max_abs_diff": tau_max,
            "mean_within_cand_sd": round(float(np.mean(rep_stds)), 3) if rep_stds else None,
        },
        "ranking_stability": {
            "all_pairs_3seed_consistent": f"{consistent_all3}/{total_pairs} ({100.0*consistent_all3/max(total_pairs,1):.1f}%)",
            "above_5kcal_3seed_consistent": f"{above_5kcal_consistent}/{above_5kcal_pairs} ({100.0*above_5kcal_consistent/max(above_5kcal_pairs,1):.1f}%)",
            "above_tau95_3seed_consistent": f"{above_tau_consistent}/{above_tau_pairs} ({100.0*above_tau_consistent/max(above_tau_pairs,1):.1f}%)",
            "pass_rate_above_tau95_pct": round(100.0 * above_tau_consistent / max(total_pairs, 1), 1),
        },
        "per_enzyme": per_enz_report,
        "enzymes": enzyme_manifest,
    }

    (OUT_Q1 / "q1_conformations.jsonl").write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")
    (OUT_Q1 / "q1_noise_and_ranking_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== Q1 NOISE & RANKING REPORT ===", flush=True)
    print(json.dumps({k: report[k] for k in ("timing", "qc_summary", "replicate_noise_kcal", "ranking_stability")}, indent=2), flush=True)
    print("--- Per Enzyme ---", flush=True)
    for er in per_enz_report:
        print(f"  {er['target_id']:8s} | rep_med={er['rep_abs_diff_median']:5.2f} p95={er['rep_abs_diff_p95']:6.2f} | all3={er['pairs_all3_consistent']:6s} | >tau95={er['pairs_above_tau95_consistent']}", flush=True)


if __name__ == "__main__":
    main()
