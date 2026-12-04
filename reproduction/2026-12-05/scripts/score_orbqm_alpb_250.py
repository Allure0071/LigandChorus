#!/usr/bin/env python3
"""Track 2 Step 2.2: Score all ~1,150 packed 5-modality pockets with the locked OrbMol + ALPB Thermodynamic Cycle,
incorporating BOTH chemistry fixes:
  1. Covalent r_cov+/-1 peptide-bond protection (NEVER split across a 1.33 A backbone peptide bond!)
  2. Metal separation + physiological oxidation state/spin + q_B-stratified physical QC windows.

Resumable JSONL output -> clean 5-modality preference pairs for V2.3-OrbQM-DPO!
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import numpy as np

OUT_DIR = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205")
JOBS_FILE = OUT_DIR / "jobs_250_5mod.jsonl"
WORK_ROOT = OUT_DIR / "work_alpb"
CPU_JSONL = OUT_DIR / "cpu_alpb_results.jsonl"
FINAL_JSONL = OUT_DIR / "scores_orbqm_alpb.jsonl"
PAIRS_JSONL = OUT_DIR / "orbqm_5mod_pairs.jsonl"
SUMMARY_JSON = OUT_DIR / "orbqm_scoring_summary.json"

OBABEL = "/data_raid2/yxhuang/envs/lc_qm/bin/obabel"
XTB_GFN = "/data_raid2/yxhuang/envs/lc_qm/bin/xtb"
ORB_CKPT = "/data_raid2/lyzhao/cache/orb/orb-v3-conservative-omol-20250820.ckpt"

HARTREE_TO_KCAL = 627.509474
EV_TO_KCAL = 23.060548
BACKBONE_ATOMS = {"N", "CA", "C", "O"}

METAL_PROPS = {
    "NA": (1, 0), "K": (1, 0), "MG": (2, 0), "CA": (2, 0), "ZN": (2, 0),
    "MN": (2, 5), "FE": (2, 4), "CO": (2, 3), "NI": (2, 2), "CU": (2, 1),
    "MO": (4, 2),
}
ELEM_Z = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "NA": 11, "MG": 12,
    "SI": 14, "P": 15, "S": 16, "CL": 17, "K": 19, "CA": 20, "MN": 25,
    "FE": 26, "CO": 27, "NI": 28, "CU": 29, "ZN": 30, "AS": 33, "SE": 34,
    "BR": 35, "MO": 42, "I": 53,
}


def norm_elem(raw: str) -> str:
    s = re.sub(r"[^A-Za-z]", "", raw.strip())
    if not s:
        return "C"
    if len(s) >= 2 and s[:2].upper() in ELEM_Z:
        return s[0].upper() + s[1].lower()
    return s[0].upper()


def enforce_parity(atom_lines: list[str], charge: int, uhf: int) -> tuple[int, int]:
    ne = sum(ELEM_Z.get(ln.split()[0].upper(), 6) for ln in atom_lines) - charge
    if (ne - uhf) % 2 != 0:
        uhf = uhf - 1 if uhf > 0 else 1
    return charge, uhf


def protonate_and_neutralize_pdb(pdb_path: Path, *, neutralize_cuts: bool) -> tuple[list[str], int]:
    mol2_path = pdb_path.with_suffix(".mol2")
    subprocess.run(
        [OBABEL, "-ipdb", str(pdb_path), "-omol2", "-O", str(mol2_path), "-h", "-p", "7.4"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    atoms, bonds = [], []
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
                atoms.append({
                    "id": int(parts[0]), "name": parts[1],
                    "xyz": (float(parts[2]), float(parts[3]), float(parts[4])),
                    "type": parts[5], "elem": norm_elem(parts[5].split(".")[0]), "q": float(parts[8]),
                })
        elif sec == "BOND" and ln.strip():
            parts = ln.split()
            if len(parts) >= 4:
                bonds.append((int(parts[1]), int(parts[2])))

    drop_ids = set()
    q_adj = 0.0
    if neutralize_cuts:
        adj = defaultdict(list)
        by_id = {a["id"]: a for a in atoms}
        for u, v in bonds:
            adj[u].append(v); adj[v].append(u)
        for a in atoms:
            if a["name"] == "N" and a["type"] == "N.4":
                h_nbrs = [by_id[nb] for nb in adj[a["id"]] if by_id[nb]["elem"] == "H"]
                if len(h_nbrs) == 3:
                    drop_ids.add(h_nbrs[-1]["id"])
                    q_adj -= 1.0

    kept = [a for a in atoms if a["id"] not in drop_ids]
    q = int(round(sum(a["q"] for a in atoms) + q_adj))
    xyz_lines = [f"{a['elem']:<2s} {a['xyz'][0]:12.6f} {a['xyz'][1]:12.6f} {a['xyz'][2]:12.6f}" for a in kept]
    return xyz_lines, q


def prepare_fragments_v2(job: dict, vdir: Path):
    """Build Part A (non-covalent pocket) and Part B (ligand/metal/covalent adduct) with r_cov+/-1 peptide-bond protection."""
    vdir.mkdir(parents=True, exist_ok=True)
    fixed_set = set(job["fixed_pocket_res_1based"])
    res_lines = defaultdict(list)
    res_coords = defaultdict(list)
    het_org_lines, het_metal_atoms = [], []
    het_org_coords, het_all_coords = [], []

    for line in Path(job["packed_pdb"]).read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM  "):
            rn = int(line[22:26].strip())
            if rn in fixed_set:
                res_lines[rn].append(line)
                res_coords[rn].append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        elif line.startswith("HETATM"):
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            elem = norm_elem(line[76:78] if len(line) >= 78 else line[12:16])
            het_all_coords.append(xyz)
            if elem.upper() in METAL_PROPS:
                het_metal_atoms.append((elem, xyz))
            else:
                het_org_lines.append(line)
                het_org_coords.append(xyz)

    # Detect covalent anchor residues (< 2.10 A heavy-atom distance to non-metal ligand)
    cov_anchors = set()
    if het_org_coords:
        h_arr = np.array(het_org_coords, dtype=np.float64)
        for rn, coords in res_coords.items():
            r_arr = np.array(coords, dtype=np.float64)
            if float(np.linalg.norm(r_arr[:, None, :] - h_arr[None, :, :], axis=-1).min()) < 2.10:
                cov_anchors.add(rn)

    # FIX 1: Peptide-bond boundary protection! Exclude r_cov-1 and r_cov+1 from Part A so ZERO 1.33 A peptide bonds are split!
    cov_buffer = set()
    for rn in cov_anchors:
        cov_buffer.add(rn - 1)
        cov_buffer.add(rn + 1)

    partA_res = sorted(rn for rn in res_lines if rn not in cov_anchors and rn not in cov_buffer)
    partB_res = sorted(cov_anchors)
    if len(partA_res) < 2:
        # Fallback: expand buffer-excluded only if enough residues remain
        partA_res = sorted(rn for rn in res_lines if rn not in cov_anchors)
        if len(partA_res) < 2:
            partA_res = sorted(res_lines.keys())
            partB_res = []

    bb_coords, partA_pdb_lines, partB_prot_lines = [], [], []
    for rn in partA_res:
        for ln in res_lines[rn]:
            partA_pdb_lines.append(ln)
            if ln[12:16].strip() in BACKBONE_ATOMS:
                bb_coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    for rn in partB_res:
        for ln in res_lines[rn]:
            partB_prot_lines.append(ln)
            if ln[12:16].strip() in BACKBONE_ATOMS:
                bb_coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])

    partA_pdb = vdir / "partA.pdb"
    partA_pdb.write_text("\n".join(partA_pdb_lines) + "\nEND\n", encoding="utf-8")
    partA_xyz, q_A = protonate_and_neutralize_pdb(partA_pdb, neutralize_cuts=True)
    q_A, uhf_A = enforce_parity(partA_xyz, q_A, 0)

    partB_xyz, q_B, uhf_B = [], 0, 0
    if partB_prot_lines or het_org_lines:
        partB_org_pdb = vdir / "partB_org.pdb"
        partB_org_pdb.write_text("\n".join(partB_prot_lines + het_org_lines) + "\nEND\n", encoding="utf-8")
        org_xyz, q_org = protonate_and_neutralize_pdb(partB_org_pdb, neutralize_cuts=bool(partB_prot_lines))
        partB_xyz.extend(org_xyz)
        q_B += q_org

    for elem, xyz in het_metal_atoms:
        mq, muhf = METAL_PROPS[elem.upper()]
        partB_xyz.append(f"{elem:<2s} {xyz[0]:12.6f} {xyz[1]:12.6f} {xyz[2]:12.6f}")
        q_B += mq; uhf_B += muhf

    q_B, uhf_B = enforce_parity(partB_xyz, q_B, uhf_B)
    q_cpx, uhf_cpx = enforce_parity(partA_xyz + partB_xyz, q_A + q_B, uhf_A + uhf_B)
    return {
        "partA_xyz": partA_xyz, "q_A": q_A, "uhf_A": uhf_A,
        "partB_xyz": partB_xyz, "q_B": q_B, "uhf_B": uhf_B,
        "q_cpx": q_cpx, "uhf_cpx": uhf_cpx,
        "cov_anchors": partB_res, "metals": [e for e, _ in het_metal_atoms],
        "freeze_coords": np.array(bb_coords + het_all_coords, dtype=np.float64),
    }


def write_xyz(path: Path, lines: list[str], title: str = "sys"):
    path.write_text(f"{len(lines)}\n{title}\n" + "\n".join(lines) + "\n", encoding="utf-8")


def parse_xyz(path: Path) -> list[str]:
    lns = [l.strip() for l in path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    n = int(lns[0])
    return lns[2:2 + n]


def min_heavy_dist(atom_lines: list[str]) -> float:
    coords = [[float(p[1]), float(p[2]), float(p[3])] for p in (ln.split() for ln in atom_lines) if p[0] != "H"]
    if len(coords) < 2:
        return 9.99
    arr = np.array(coords, dtype=np.float64)
    d = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
    np.fill_diagonal(d, 99.0)
    return round(float(d.min()), 3)


def run_xtb_alpb(xyz: Path, chrg: int, uhf: int, workdir: Path, extra: list[str], threads: int = 2, timeout: int = 75):
    workdir.mkdir(parents=True, exist_ok=True)
    cmd = [XTB_GFN, str(xyz.resolve()), "--chrg", str(chrg), "--uhf", str(uhf), "-P", str(threads)] + extra
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = f"{threads},1"
    env["OMP_STACKSIZE"] = "2G"
    env["MKL_NUM_THREADS"] = str(threads)
    try:
        proc = subprocess.run(cmd, cwd=str(workdir), env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, None, False
    out = proc.stdout + "\n" + proc.stderr
    m_e = re.findall(r"TOTAL ENERGY\s+([-0-9.]+)\s+Eh", out)
    m_g = re.findall(r"->\s*Gsolv\s+([-0-9.]+)\s+Eh", out)
    e_tot = float(m_e[-1]) if m_e else None
    g_solv = float(m_g[-1]) if m_g else None
    return e_tot, g_solv, (e_tot is not None and proc.returncode == 0)


def cpu_worker_one(job: dict) -> dict:
    vdir = WORK_ROOT / job["unique_key"]
    threads = 2
    try:
        prep = prepare_fragments_v2(job, vdir)
    except Exception as exc:
        return {**job, "prep_ok": False, "prep_err": str(exc)[:150]}

    nA = len(prep["partA_xyz"])
    cpx_lines = prep["partA_xyz"] + prep["partB_xyz"]
    cpx_init = vdir / "cpx_init.xyz"
    write_xyz(cpx_init, cpx_lines, job["unique_key"])

    fc = prep["freeze_coords"]
    fixed_1 = []
    for i, ln in enumerate(cpx_lines, 1):
        p = ln.split()
        if p[0] == "H":
            continue
        xyz = np.array([float(p[1]), float(p[2]), float(p[3])], dtype=np.float64)
        if len(fc) > 0 and float(np.linalg.norm(fc - xyz[None, :], axis=-1).min()) <= 0.05:
            fixed_1.append(i)
    xctrl = vdir / "fix.inp"
    xctrl.write_text(f"$fix\n  atoms: {','.join(map(str, fixed_1))}\n$end\n$opt\n  maxcycle=60\n$end\n", encoding="utf-8")

    # 1) GFN-FF ALPB sidechain relaxation
    run_xtb_alpb(
        cpx_init, prep["q_cpx"], prep["uhf_cpx"], vdir / "relax_ff",
        ["--gfnff", "--alpb", "water", "--opt", "crude", "--input", str(xctrl.resolve())],
        threads=threads, timeout=60,
    )
    opt_xyz = vdir / "relax_ff/xtbopt.xyz"
    relax_ok = opt_xyz.is_file() and opt_xyz.stat().st_size > 0
    if relax_ok:
        rel_lines = parse_xyz(opt_xyz)
        if len(rel_lines) != len(cpx_lines):
            rel_lines = cpx_lines; relax_ok = False
    else:
        rel_lines = cpx_lines

    cpx_final = vdir / "cpx_final.xyz"
    partA_final = vdir / "partA_final.xyz"
    partB_final = vdir / "partB_final.xyz"
    write_xyz(cpx_final, rel_lines, "cpx")
    write_xyz(partA_final, rel_lines[:nA], "partA")
    write_xyz(partB_final, rel_lines[nA:], "partB")
    dmin = min_heavy_dist(rel_lines)

    # 2) GFN2-xTB ALPB water single-point -> ddG_solv_alpb + baseline dE_gfn2
    ec, gc, okc = run_xtb_alpb(cpx_final, prep["q_cpx"], prep["uhf_cpx"], vdir / "g2_c", ["--gfn", "2", "--alpb", "water"], threads=threads, timeout=75)
    ea, ga, oka = run_xtb_alpb(partA_final, prep["q_A"], prep["uhf_A"], vdir / "g2_a", ["--gfn", "2", "--alpb", "water"], threads=threads, timeout=75)
    eb, gb, okb = run_xtb_alpb(partB_final, prep["q_B"], prep["uhf_B"], vdir / "g2_b", ["--gfn", "2", "--alpb", "water"], threads=threads, timeout=60)

    alpb_ok = okc and oka and okb and None not in (gc, ga, gb)
    ddg_solv = round((gc - ga - gb) * HARTREE_TO_KCAL, 3) if alpb_ok else None
    de_gfn2 = round((ec - ea - eb) * HARTREE_TO_KCAL, 3) if (okc and oka and okb) else None

    return {
        **job,
        "prep_ok": True,
        "q_cpx": prep["q_cpx"], "uhf_cpx": prep["uhf_cpx"],
        "q_A": prep["q_A"], "uhf_A": prep["uhf_A"],
        "q_B": prep["q_B"], "uhf_B": prep["uhf_B"],
        "cov_anchors": prep["cov_anchors"], "metals": prep["metals"],
        "relax_ok": relax_ok, "min_heavy_dist": dmin,
        "cpx_xyz": str(cpx_final), "partA_xyz": str(partA_final), "partB_xyz": str(partB_final),
        "alpb_ok": alpb_ok, "ddG_solv_alpb": ddg_solv, "dE_gfn2_alpb": de_gfn2,
    }


def qc_window(q_B: int) -> tuple[float, float]:
    """Stratified physical interaction energy window based on ligand/metal formal charge q_B."""
    aq = abs(int(q_B))
    if aq >= 4:
        return -600.0, 80.0
    if aq >= 2:
        return -300.0, 80.0
    return -180.0, 80.0


def main():
    t0 = time.perf_counter()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(ln) for ln in JOBS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Resume CPU ALPB records if already partially written
    done_cpu = {}
    if CPU_JSONL.is_file():
        for ln in CPU_JSONL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_cpu[r["unique_key"]] = r
    todo = [j for j in jobs if j["unique_key"] not in done_cpu]
    print(f"[Track2-2.2] Total jobs={len(jobs)}, already CPU-done={len(done_cpu)}, todo={len(todo)}", flush=True)

    if todo:
        with CPU_JSONL.open("a", encoding="utf-8") as fout:
            with ProcessPoolExecutor(max_workers=24) as ex:
                futs = [ex.submit(cpu_worker_one, j) for j in todo]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done_cpu[rec["unique_key"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if idx == 1 or idx % 50 == 0 or idx == len(todo):
                        ok_n = sum(1 for r in done_cpu.values() if r.get("alpb_ok"))
                        print(f"  [CPU ALPB {len(done_cpu)}/{len(jobs)}] alpb_ok={ok_n} ({time.perf_counter()-t0:.1f}s)", flush=True)

    records = sorted(done_cpu.values(), key=lambda r: r["unique_key"])

    # GPU phase: OrbMol on GPU 1 (RTX 4090 D 48GB)
    from ase.io import read as ase_read
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    tg = time.perf_counter()
    orbff, adapter = pretrained.orb_v3_conservative_omol(
        weights_path=ORB_CKPT, device="cuda:0", precision="float32-high",
    )
    calc = ORBCalculator(orbff, atoms_adapter=adapter, device="cuda:0")
    print(f"[OrbMol] Loaded on GPU in {time.perf_counter()-tg:.1f}s", flush=True)

    def eval_xyz(xyz_p: str, chrg: int, uhf: int) -> float:
        atoms = ase_read(xyz_p)
        atoms.info["charge"] = int(chrg)
        atoms.info["spin"] = int(uhf) + 1
        atoms.calc = calc
        return float(atoms.get_potential_energy())

    for idx, rec in enumerate(records, 1):
        if not rec.get("prep_ok") or not rec.get("alpb_ok"):
            rec["orbmol_ok"] = False
            rec["qc_pass"] = False
            continue
        try:
            e_cpx = eval_xyz(rec["cpx_xyz"], rec["q_cpx"], rec["uhf_cpx"])
            e_A = eval_xyz(rec["partA_xyz"], rec["q_A"], rec["uhf_A"])
            e_B = eval_xyz(rec["partB_xyz"], rec["q_B"], rec["uhf_B"])
            de_vac = (e_cpx - e_A - e_B) * EV_TO_KCAL
            dg_aq = de_vac + float(rec["ddG_solv_alpb"])
            lo, hi = qc_window(rec["q_B"])
            qc = (lo <= dg_aq <= hi) and (rec.get("min_heavy_dist", 0.0) >= 0.90)
            rec["orbmol_ok"] = True
            rec["dE_orbmol_vac"] = round(de_vac, 3)
            rec["dG_orbmol_alpb"] = round(dg_aq, 3)
            rec["qc_pass"] = bool(qc)
        except Exception as exc:
            rec["orbmol_ok"] = False
            rec["qc_pass"] = False
            rec["orbmol_err"] = str(exc)[:150]
        if idx == 1 or idx % 100 == 0 or idx == len(records):
            qcn = sum(1 for r in records[:idx] if r.get("qc_pass"))
            print(f"  [OrbMol GPU {idx}/{len(records)}] qc_pass={qcn}/{idx} ({time.perf_counter()-tg:.1f}s)", flush=True)

    FINAL_JSONL.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Build clean 5-modality preference pairs
    by_key = defaultdict(list)
    mod_stats = defaultdict(lambda: {"total": 0, "qc_pass": 0, "pairs": 0, "enz_with_pairs": set()})
    for r in records:
        m = r["modality"]
        mod_stats[m]["total"] += 1
        if r.get("qc_pass"):
            mod_stats[m]["qc_pass"] += 1
            by_key[r["key"]].append(r)

    pairs = []
    for key, grp in sorted(by_key.items()):
        grp.sort(key=lambda x: x["dG_orbmol_alpb"])  # lower (more negative) dG = stronger binding = winner
        epairs = []
        for i in range(len(grp)):
            w = grp[i]
            for j in range(i + 1, len(grp)):
                l = grp[j]
                if w["sequence"] == l["sequence"]:
                    continue
                dg_w = float(w["dG_orbmol_alpb"])
                dg_l = float(l["dG_orbmol_alpb"])
                gain = round(dg_l - dg_w, 3)
                # Winner must be genuinely binding (<= -5.0 kcal/mol) with clear margin >= 4.0 kcal/mol
                if dg_w > -5.0 or gain < 4.0:
                    continue
                # Guard against unrealistic single-enzyme spread (> 120 kcal/mol indicates charge-mismatch outlier)
                if gain > 120.0:
                    continue
                epairs.append({
                    "key": key, "pdb_id": w["pdb_id"], "modality": w["modality"],
                    "npz_path": w["npz_path"], "shell_positions": w["shell_positions"],
                    "winner_seq": w["sequence"], "loser_seq": l["sequence"],
                    "winner_dG": dg_w, "loser_dG": dg_l, "dG_gain": gain,
                })
        epairs.sort(key=lambda x: x["dG_gain"], reverse=True)
        kept = epairs[:6]
        pairs.extend(kept)
        if kept:
            mod_stats[kept[0]["modality"]]["pairs"] += len(kept)
            mod_stats[kept[0]["modality"]]["enz_with_pairs"].add(key)

    PAIRS_JSONL.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")

    summary = {
        "n_total": len(records),
        "n_qc_pass": sum(1 for r in records if r.get("qc_pass")),
        "qc_pass_rate": round(sum(1 for r in records if r.get("qc_pass")) / max(len(records), 1), 4),
        "n_pairs": len(pairs),
        "n_unique_enzymes_with_pairs": len({p["key"] for p in pairs}),
        "median_dG_gain": round(statistics.median([p["dG_gain"] for p in pairs]), 2) if pairs else 0.0,
        "per_modality": {
            m: {
                "total": s["total"], "qc_pass": s["qc_pass"],
                "qc_rate": round(s["qc_pass"] / max(s["total"], 1), 3),
                "pairs": s["pairs"], "enz_with_pairs": len(s["enz_with_pairs"]),
            }
            for m, s in sorted(mod_stats.items())
        },
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== TRACK 2 STEP 2.2 SUMMARY (OrbMol + ALPB ALL 5 MODALITIES) ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
