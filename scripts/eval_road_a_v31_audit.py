#!/usr/bin/env python3
"""Road A Eval v3.1 zero-GPU post-hoc physical & statistical audit on EnzBench-Dev.

Reuses already-generated Stage A sequences (10 models x 141 structures) and Stage C True-Holo
Protenix-Mini-ISM v0.5.0 (-e 5) CIFs (10 models x 124 complexes = 1,240 structures) to compute:
  1. Pocket-aligned heavy-atom `ligand_RMSD` (element-matched optimal bipartite assignment)
  2. Protein-ligand steric `clash_score` (< 2.0 A heavy-atom contacts; raw + covalent-aware)
  3. `multi_ligand` per-entity centroid matching (mean & max per-entity shift)
  4. Stage A 10,000-resample Paired Bootstrap 95% CIs vs. Official AR & V3 Stage 2
  5. Experimentally annotated M-CSA + UniProt ACT_SITE catalytic residue exact retention
     (all catalytic residues & strictly non-metal catalytic residues)

Strictly NEVER touches sealed EnzBench-Blind.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ligandchorus.data import load_record
from ligandchorus.evaluation import paired_bootstrap_ci
from ligandchorus.rl_rewards import AA_TO_IDX
from eval_enzbench_dev_3d import kabsch_full, load_panel_and_refs, target_chain_indices

MODEL_ORDER = [
    "proteinmpnn",
    "official_ar",
    "lasermpnn",
    "adflip",
    "v3_stage1_8p2",
    "v3_stage2_8p2",
    "v3_m5_warm_8p2",
    "v3_m5_co_8p2",
    "v3_m5_co_5p1",
    "v3_m5_strict_3p1",
]


_COV_RADII = {
    "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "P": 1.07, "S": 1.05,
    "CL": 1.02, "BR": 1.20, "I": 1.39, "B": 0.84, "SI": 1.11, "SE": 1.20, "AS": 1.19,
}
_FREE_ION_METALS = {
    "MG", "CA", "MN", "ZN", "NA", "K", "NI", "CU", "CO",
    "CD", "HG", "SR", "BA", "LI", "RB", "CS",
}
_COORD_CLUSTER_METALS = {"FE", "MO", "W", "V", "CR"}


def _split_covalent_components(elems: list[str], coords: np.ndarray, resname: str, base_key: tuple) -> list[dict]:
    """Split a merged HETATM group into physical molecular/ionic entities via covalent connectivity.

    `EnzBench-Dev` `backbone.pdb` merges all native ligand/ion atoms under a single dummy residue
    label (`L 1`). Free monoatomic metal ions stay singleton entities, while covalently bonded
    ligands, peptides, porphyrins (Fe-N), Fe-S clusters, and oxo-anions (V/Mo/W/Cr-O) stay intact.
    """
    n = len(elems)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    for i in range(n):
        ei = elems[i]
        if ei in _FREE_ION_METALS:
            continue
        for j in range(i + 1, n):
            ej = elems[j]
            if ej in _FREE_ION_METALS:
                continue
            if ei in _COORD_CLUSTER_METALS or ej in _COORD_CLUSTER_METALS:
                other = ej if ei in _COORD_CLUSTER_METALS else ei
                thr = 2.55 if other == "S" else (2.35 if other in ("N", "C") else (2.15 if other == "O" else 0.0))
            else:
                thr = _COV_RADII.get(ei, 0.85) + _COV_RADII.get(ej, 0.85) + 0.42
            if dmat[i, j] <= thr:
                ra, rb = _find(i), _find(j)
                if ra != rb:
                    parent[ra] = rb

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[_find(i)].append(i)

    out = []
    for c_idx, idxs in enumerate(sorted(groups.values(), key=lambda g: (-len(g), g[0]))):
        sub_elems = [elems[i] for i in idxs]
        sub_coords = coords[idxs]
        out.append({
            "key": (*base_key, c_idx),
            "resname": resname,
            "elems": sub_elems,
            "coords": sub_coords,
            "centroid": sub_coords.mean(0),
        })
    return out


def parse_native_hetatm_entities(pdb_path: Path) -> list[dict]:
    """Extract physically separated HETATM ligand/ion/peptide entities from backbone.pdb."""
    entities: dict[tuple, list[tuple[str, np.ndarray]]] = defaultdict(list)
    order: list[tuple] = []
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln.startswith("HETATM"):
                continue
            resname = ln[17:20].strip().upper()
            if resname in ("HOH", "WAT", "DOD"):
                continue
            chain = ln[21:22].strip()
            resseq = ln[22:26].strip()
            icode = ln[26:27].strip()
            atom_name = ln[12:16].strip()
            elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
            if not elem:
                elem = "".join(ch for ch in atom_name if ch.isalpha())[:2].upper()
            if elem in ("H", "D"):
                continue
            try:
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
            except ValueError:
                continue
            k = (chain, resseq, icode, resname)
            if k not in entities:
                order.append(k)
            entities[k].append((elem, xyz))
    out = []
    for k in order:
        atoms = entities[k]
        elems = [e for e, _ in atoms]
        coords = np.stack([c for _, c in atoms], axis=0)
        out.extend(_split_covalent_components(elems, coords, k[3], k))
    return out


def parse_cif_full(cif_path: Path):
    """Parse protein CA, all protein heavy atoms, and per-chain ligand/peptide entities from Protenix CIF."""
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    ca_xyz = []
    prot_heavy = []
    lig_entities = []
    for idx_ch, ch in enumerate(model):
        if idx_ch == 0:
            for res in ch:
                if "CA" in res:
                    p = res["CA"][0].pos
                    ca_xyz.append([p.x, p.y, p.z])
                for atom in res:
                    if atom.element.name not in ("H", "D"):
                        prot_heavy.append([atom.pos.x, atom.pos.y, atom.pos.z])
        else:
            # Each non-receptor chain in Protenix CIF is one entity (small ligand, ion, or short peptide)
            elems, coords = [], []
            res_names = []
            for res in ch:
                res_names.append(res.name.strip().upper())
                for atom in res:
                    el = atom.element.name.upper()
                    if el in ("H", "D"):
                        continue
                    elems.append(el)
                    coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
            if coords:
                arr = np.asarray(coords, dtype=np.float64)
                lig_entities.append({
                    "resname": "+".join(res_names[:3]) if len(res_names) > 1 else res_names[0],
                    "elems": elems,
                    "coords": arr,
                    "centroid": arr.mean(0),
                })
    return (
        np.asarray(ca_xyz, dtype=np.float64),
        np.asarray(prot_heavy, dtype=np.float64),
        lig_entities,
    )


def element_matched_heavy_rmsd(pred_coords: np.ndarray, pred_elems: list[str], nat_coords: np.ndarray, nat_elems: list[str]) -> float:
    """Symmetry-aware heavy-atom RMSD via optimal element-grouped bipartite matching."""
    if len(pred_coords) == 0 or len(nat_coords) == 0:
        return float("nan")
    # Build cost matrix (Euclidean distance^2) with large penalty for element mismatch
    diff = pred_coords[:, None, :] - nat_coords[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    # Match strictly within same element when counts allow, otherwise heavy-penalty fallback
    pe = np.asarray(pred_elems)
    ne = np.asarray(nat_elems)
    mismatch = pe[:, None] != ne[None, :]
    cost = d2 + mismatch.astype(np.float64) * 1e6
    r_idx, c_idx = linear_sum_assignment(cost)
    matched_d2 = d2[r_idx, c_idx]
    return float(np.sqrt(np.mean(matched_d2)))


def match_ligand_entities(pred_ents: list[dict], nat_ents: list[dict]) -> tuple[list[float], list[float]]:
    """Match predicted ligand entities to native HETATM entities via composition + centroid Hungarian matching.

    Returns `(entity_centroid_shifts, entity_heavy_rmsds)`.
    """
    if not pred_ents or not nat_ents:
        return [], []
    # Build cost matrix between native (rows) and predicted (cols)
    n_nat, n_pred = len(nat_ents), len(pred_ents)
    cost = np.zeros((n_nat, n_pred), dtype=np.float64)
    for i, ne in enumerate(nat_ents):
        c_nat = Counter(ne["elems"])
        for j, pe in enumerate(pred_ents):
            c_pred = Counter(pe["elems"])
            # L1 element count mismatch penalty (keeps ions matched to ions, NAD to NAD, etc.)
            all_k = set(c_nat) | set(c_pred)
            elem_pen = sum(abs(c_nat[k] - c_pred[k]) for k in all_k)
            dist = float(np.linalg.norm(ne["centroid"] - pe["centroid"]))
            cost[i, j] = dist + 25.0 * elem_pen
    r_idx, c_idx = linear_sum_assignment(cost)
    shifts, rmsds = [], []
    for i, j in zip(r_idx, c_idx):
        ne, pe = nat_ents[i], pred_ents[j]
        shifts.append(float(np.linalg.norm(ne["centroid"] - pe["centroid"])))
        rmsds.append(element_matched_heavy_rmsd(pe["coords"], pe["elems"], ne["coords"], ne["elems"]))
    return shifts, rmsds


def compute_clashes(prot_heavy: np.ndarray, lig_entities: list[dict], modality: str, cutoff: float = 2.0) -> tuple[int, int]:
    """Return `(raw_clashes_lt_2A, noncov_clashes_lt_2A)` between protein and ligand heavy atoms."""
    if len(prot_heavy) == 0 or not lig_entities:
        return 0, 0
    lig_all = np.concatenate([e["coords"] for e in lig_entities], axis=0)
    # Chunked distance computation to stay tiny in RAM
    raw_c = 0
    min_d_per_lig = np.full(len(lig_all), 1e9, dtype=np.float64)
    # Vectorized pairwise squared distances
    d2 = np.sum((prot_heavy[:, None, :] - lig_all[None, :, :]) ** 2, axis=-1)
    lt = d2 < (cutoff * cutoff)
    raw_c = int(lt.sum())
    if modality == "covalent" and raw_c > 0:
        # Exclude the single covalent attachment bond (closest protein-ligand atom pair, typically 1.3-1.9A)
        # plus its immediate 1-bond neighbor (< 2.0A) at the attachment site
        flat = np.sort(np.sqrt(d2[lt]))
        # Count clashes excluding up to 2 atoms from the covalent junction if distance >= 1.2A
        noncov_c = max(0, raw_c - 2) if flat[0] >= 1.15 else raw_c
    else:
        noncov_c = raw_c
    return raw_c, noncov_c


def audit_3d_structures(args, rows_by_key: dict, refs: dict, out_dir: Path) -> dict:
    ptx_dir = out_dir / "protenix_ism_62"
    wt = json.loads(args.ism_wt_summary.read_text(encoding="utf-8"))
    foldable_keys = [x["key"] for x in wt["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80]

    # Preload native CA, pocket indices, and per-entity HETATM ligands
    nat_cache = {}
    for k in foldable_keys:
        r = rows_by_key[k]
        rec = load_record(Path(r["e18_input_path"]))
        ch_idx = target_chain_indices(r, rec)
        nat_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        pkt_idx = [int(p) for p in refs[k]["pocket_positions"]]
        nat_ents = parse_native_hetatm_entities(Path(r["backbone_pdb_path"]))
        nat_cache[k] = (nat_ca, pkt_idx, nat_ents, r["modality"])

    results_by_model = {}
    per_enz_maps = {}
    for m in MODEL_ORDER:
        m_json = ptx_dir / f"{m}.json"
        if not m_json.is_file():
            continue
        md = json.loads(m_json.read_text(encoding="utf-8"))
        pred_dir = ptx_dir / m / "preds"

        enz_records = []
        for enz_item in md["per_enzyme"]:
            k = enz_item["key"]
            if k not in nat_cache:
                continue
            nat_ca, pkt_idx, nat_ents, modality = nat_cache[k]
            s_metrics = []
            for srec in enz_item["samples"]:
                si = srec["sample_idx"]
                best_s = srec["best_sample"]
                jname = f"{k}__s{si}"
                cifs = sorted((pred_dir / jname).rglob(f"*_sample_{best_s}.cif"))
                if not cifs:
                    continue
                ca_p, prot_h, pred_ents = parse_cif_full(cifs[0])
                if len(ca_p) != len(nat_ca) or not pred_ents or not nat_ents:
                    continue

                # Pocket-aligned Kabsch superposition (standard for ligand_RMSD!)
                if len(pkt_idx) >= 4:
                    _, R_pkt, t_p_pkt, t_q_pkt, _, _ = kabsch_full(ca_p[pkt_idx], nat_ca[pkt_idx])
                else:
                    _, R_pkt, t_p_pkt, t_q_pkt, _, _ = kabsch_full(ca_p, nat_ca)
                # Global-aligned Kabsch superposition (for comparison)
                _, R_glb, t_p_glb, t_q_glb, _, _ = kabsch_full(ca_p, nat_ca)

                pred_ents_pkt = [
                    {
                        **e,
                        "coords": (e["coords"] - t_p_pkt) @ R_pkt.T + t_q_pkt,
                        "centroid": ((e["coords"] - t_p_pkt) @ R_pkt.T + t_q_pkt).mean(0),
                    }
                    for e in pred_ents
                ]
                pred_ents_glb = [
                    {
                        **e,
                        "coords": (e["coords"] - t_p_glb) @ R_glb.T + t_q_glb,
                        "centroid": ((e["coords"] - t_p_glb) @ R_glb.T + t_q_glb).mean(0),
                    }
                    for e in pred_ents
                ]

                pkt_shifts, pkt_rmsds = match_ligand_entities(pred_ents_pkt, nat_ents)
                glb_shifts, _ = match_ligand_entities(pred_ents_glb, nat_ents)
                raw_cl, noncov_cl = compute_clashes(prot_h, pred_ents, modality, cutoff=2.0)

                lig_rmsd_pkt = float(np.mean(pkt_rmsds)) if pkt_rmsds else float("nan")
                ent_shift_mean = float(np.mean(glb_shifts)) if glb_shifts else float("nan")
                ent_shift_max = float(np.max(glb_shifts)) if glb_shifts else float("nan")
                sc_tm = float(srec["scTM"])
                pkt_g = float(srec["pkt_global"])
                s_metrics.append({
                    "lig_rmsd_pkt": lig_rmsd_pkt,
                    "pass_lig_rmsd2": float(sc_tm >= 0.80 and np.isfinite(lig_rmsd_pkt) and lig_rmsd_pkt <= 2.0) * 100.0,
                    "pass_lig_rmsd3": float(sc_tm >= 0.80 and np.isfinite(lig_rmsd_pkt) and lig_rmsd_pkt <= 3.0) * 100.0,
                    "pass_strict_v31": float(sc_tm >= 0.80 and pkt_g <= 2.0 and np.isfinite(lig_rmsd_pkt) and lig_rmsd_pkt <= 3.0 and noncov_cl == 0) * 100.0,
                    "ent_shift_mean": ent_shift_mean,
                    "ent_shift_max": ent_shift_max,
                    "pass_all_ents_3A": float(sc_tm >= 0.80 and np.isfinite(ent_shift_max) and ent_shift_max <= 3.0) * 100.0,
                    "raw_clashes": float(raw_cl),
                    "noncov_clashes": float(noncov_cl),
                    "clash_free_raw": float(raw_cl == 0) * 100.0,
                    "clash_free_noncov": float(noncov_cl == 0) * 100.0,
                })
            if not s_metrics:
                continue
            mean_d = {
                mk: round(float(np.nanmean([x[mk] for x in s_metrics])), 4)
                for mk in s_metrics[0]
            }
            enz_records.append({"key": k, "modality": modality, "n_nat_entities": len(nat_ents), "mean": mean_d})

        def _agg(xs: list[dict]) -> dict:
            if not xs:
                return {"n": 0}
            return {
                "n_enzymes": len(xs),
                "lig_rmsd_pkt_mean": round(float(np.nanmean([e["mean"]["lig_rmsd_pkt"] for e in xs])), 3),
                "lig_rmsd_pkt_median": round(float(np.nanmedian([e["mean"]["lig_rmsd_pkt"] for e in xs])), 3),
                "pass_lig_rmsd2_pct": round(statistics.mean(e["mean"]["pass_lig_rmsd2"] for e in xs), 2),
                "pass_lig_rmsd3_pct": round(statistics.mean(e["mean"]["pass_lig_rmsd3"] for e in xs), 2),
                "pass_strict_v31_pct": round(statistics.mean(e["mean"]["pass_strict_v31"] for e in xs), 2),
                "ent_shift_mean_A": round(float(np.nanmean([e["mean"]["ent_shift_mean"] for e in xs])), 3),
                "ent_shift_max_A": round(float(np.nanmean([e["mean"]["ent_shift_max"] for e in xs])), 3),
                "pass_all_ents_3A_pct": round(statistics.mean(e["mean"]["pass_all_ents_3A"] for e in xs), 2),
                "mean_raw_clashes_2A": round(statistics.mean(e["mean"]["raw_clashes"] for e in xs), 3),
                "mean_noncov_clashes_2A": round(statistics.mean(e["mean"]["noncov_clashes"] for e in xs), 3),
                "clash_free_raw_pct": round(statistics.mean(e["mean"]["clash_free_raw"] for e in xs), 2),
                "clash_free_noncov_pct": round(statistics.mean(e["mean"]["clash_free_noncov"] for e in xs), 2),
            }

        ml = [e for e in enz_records if e["modality"] == "multi_ligand"]
        results_by_model[m] = {"all62": _agg(enz_records), "multi_ligand_13": _agg(ml)}
        per_enz_maps[m] = {e["key"]: e["mean"] for e in enz_records}
        a = results_by_model[m]["all62"]
        ml_s = results_by_model[m]["multi_ligand_13"]
        print(
            f"  [3D v3.1] {m:18s} | ligRMSD={a['lig_rmsd_pkt_median']:.2f}/{a['lig_rmsd_pkt_mean']:.2f}A "
            f"(<=2A:{a['pass_lig_rmsd2_pct']:5.2f}% <=3A:{a['pass_lig_rmsd3_pct']:5.2f}%) | "
            f"clashFree={a['clash_free_noncov_pct']:5.2f}% (mean={a['mean_noncov_clashes_2A']:.2f}) | "
            f"strictV31={a['pass_strict_v31_pct']:5.2f}% | multiLig_all<=3A={ml_s['pass_all_ents_3A_pct']:5.2f}%",
            flush=True,
        )

    # Paired bootstrap vs official_ar & v3_stage2_8p2 on new v3.1 3D metrics
    boot = {"vs_official_ar": {}, "vs_v3_stage2": {}}
    for ref_tag, ref_name in [("vs_official_ar", "official_ar"), ("vs_v3_stage2", "v3_stage2_8p2")]:
        if ref_name not in per_enz_maps:
            continue
        rm = per_enz_maps[ref_name]
        for m, cm in per_enz_maps.items():
            if m == ref_name:
                continue
            keys = sorted(set(rm) & set(cm))
            boot[ref_tag][m] = {}
            for met in ("lig_rmsd_pkt", "pass_lig_rmsd2", "pass_lig_rmsd3", "pass_strict_v31", "clash_free_noncov", "pass_all_ents_3A"):
                va = np.array([cm[k][met] for k in keys if np.isfinite(cm[k][met]) and np.isfinite(rm[k][met])])
                vb = np.array([rm[k][met] for k in keys if np.isfinite(cm[k][met]) and np.isfinite(rm[k][met])])
                if len(va) > 0:
                    boot[ref_tag][m][met] = paired_bootstrap_ci(va, vb, n_boot=10000, seed=20261207)

    return {"models": results_by_model, "bootstrap": boot}


def audit_stage_a_and_mcsa(args, refs: dict, out_dir: Path) -> dict:
    seq_dir = out_dir / "sequences"
    motifs = json.loads(args.mcsa_manifest.read_text(encoding="utf-8"))
    cat_by_key = {e["key"]: e for e in motifs["entries"] if e["catalytic_positions_0based"]}

    seq_maps: dict[str, dict[str, dict]] = {}
    mcsa_summary = {}

    for m in MODEL_ORDER:
        p = seq_dir / f"{m}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        entries = {e["key"]: e for e in d["entries"]}
        seq_maps[m] = entries

        # Compute M-CSA / UniProt ACT_SITE catalytic residue exact retention
        all_cat_per_enz = []
        nonmetal_cat_per_enz = []
        all_cat_micro_hits, all_cat_micro_tot = 0, 0
        nm_micro_hits, nm_micro_tot = 0, 0
        for key, cinfo in cat_by_key.items():
            if key not in entries:
                continue
            ent = entries[key]
            nat_seq = refs[key]["native_sequence"]
            pos_list = cinfo["catalytic_positions_0based"]
            seqs = ent["sequences"]
            hits = sum(s[pos] == nat_seq[pos] for s in seqs for pos in pos_list)
            tot = len(seqs) * len(pos_list)
            rate = hits / tot
            all_cat_per_enz.append(rate)
            all_cat_micro_hits += hits
            all_cat_micro_tot += tot
            if ent.get("modality") != "catalytic_metal":
                nonmetal_cat_per_enz.append(rate)
                nm_micro_hits += hits
                nm_micro_tot += tot
            # Store per-enzyme rate for paired bootstrap
            ent["_mcsa_all_rate"] = rate
            if ent.get("modality") != "catalytic_metal":
                ent["_mcsa_nonmetal_rate"] = rate

        mcsa_summary[m] = {
            "n_enzymes_all": len(all_cat_per_enz),
            "n_enzymes_nonmetal": len(nonmetal_cat_per_enz),
            "mcsa_all_macro_pct": round(statistics.mean(all_cat_per_enz) * 100.0, 2) if all_cat_per_enz else None,
            "mcsa_all_micro_pct": round(all_cat_micro_hits / max(all_cat_micro_tot, 1) * 100.0, 2),
            "mcsa_nonmetal_macro_pct": round(statistics.mean(nonmetal_cat_per_enz) * 100.0, 2) if nonmetal_cat_per_enz else None,
            "mcsa_nonmetal_micro_pct": round(nm_micro_hits / max(nm_micro_tot, 1) * 100.0, 2),
        }
        ms = mcsa_summary[m]
        print(
            f"  [M-CSA]   {m:18s} | all({ms['n_enzymes_all']} enz)={ms['mcsa_all_macro_pct']:5.2f}% (micro {ms['mcsa_all_micro_pct']:5.2f}%) | "
            f"non-metal({ms['n_enzymes_nonmetal']} enz)={ms['mcsa_nonmetal_macro_pct']:5.2f}% (micro {ms['mcsa_nonmetal_micro_pct']:5.2f}%)",
            flush=True,
        )

    # Stage A 10,000-resample Paired Bootstrap 95% CIs
    boot = {"vs_official_ar": {}, "vs_v3_stage2": {}}
    subsets = [
        ("enz81_pocket", lambda e: e["group"] == "enzyme_dev", lambda e: e["pocket_recovery"] * 100.0),
        ("enz81_chain", lambda e: e["group"] == "enzyme_dev", lambda e: e["chain_recovery"] * 100.0),
        ("post12_pocket", lambda e: e["group"] == "enzyme_dev" and e.get("is_post_lmpnn"), lambda e: e["pocket_recovery"] * 100.0),
        ("nonenz60_pocket", lambda e: e["group"] != "enzyme_dev", lambda e: e["pocket_recovery"] * 100.0),
        ("inner_45", lambda e: e.get("inner_45_recovery") is not None, lambda e: e["inner_45_recovery"] * 100.0),
        ("metal_hcde_exact", lambda e: e.get("metal_hcde_exact_recovery") is not None, lambda e: e["metal_hcde_exact_recovery"] * 100.0),
        ("mcsa_all", lambda e: "_mcsa_all_rate" in e, lambda e: e["_mcsa_all_rate"] * 100.0),
        ("mcsa_nonmetal", lambda e: "_mcsa_nonmetal_rate" in e, lambda e: e["_mcsa_nonmetal_rate"] * 100.0),
    ]
    for ref_tag, ref_name in [("vs_official_ar", "official_ar"), ("vs_v3_stage2", "v3_stage2_8p2")]:
        if ref_name not in seq_maps:
            continue
        rm = seq_maps[ref_name]
        for m, cm in seq_maps.items():
            if m == ref_name:
                continue
            boot[ref_tag][m] = {}
            for sname, filt, val_fn in subsets:
                keys = sorted(k for k in (set(rm) & set(cm)) if filt(rm[k]) and filt(cm[k]))
                if not keys:
                    continue
                va = np.array([val_fn(cm[k]) for k in keys], dtype=np.float64)
                vb = np.array([val_fn(rm[k]) for k in keys], dtype=np.float64)
                boot[ref_tag][m][sname] = paired_bootstrap_ci(va, vb, n_boot=10000, seed=20261207)

    return {"mcsa_catalytic_retention": mcsa_summary, "stage_a_bootstrap": boot}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--report-out", type=Path, default=None, help="Optional output JSON path (keeps --out-dir read-only)")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--ism-wt-summary", type=Path, required=True)
    ap.add_argument("--mcsa-manifest", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    rows, refs = load_panel_and_refs(args.panel, args.references)
    rows_by_key = {r["key"]: r for r in rows}

    print("[1/2] Auditing 1,240 True-Holo Protenix-Mini-ISM CIFs (ligand_RMSD, clash_score, multi_ligand entities) ...", flush=True)
    d3 = audit_3d_structures(args, rows_by_key, refs, args.out_dir)

    print("\n[2/2] Auditing M-CSA catalytic retention & Stage A 10,000-resample Paired Bootstrap CIs ...", flush=True)
    sa = audit_stage_a_and_mcsa(args, refs, args.out_dir)

    report = {
        "benchmark": "EnzBench-Dev Road A Eval v3.1 Physical & Statistical Audit",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "protenix_v31_3d": d3,
        "stage_a_v31": sa,
    }
    out_p = args.report_out if args.report_out is not None else (args.out_dir / "enzbench_dev_road_a_v31_audit.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE Road A Eval v3.1 Audit in {report['elapsed_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
