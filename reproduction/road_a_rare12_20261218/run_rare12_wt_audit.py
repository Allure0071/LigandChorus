#!/usr/bin/env python3
"""WT refolding gate for the frozen V4.1 Rare-12 panel.

Minimal adaptation of the historical run_protenix_wt_audit.py that produced
Protenix-Mini-ISM v0.5.0 WT results for Dev-81. Model, CLI flags, input
construction, Kabsch/TM implementation and threshold scTM >= 0.80 are retained.
Only the panel/reference paths and target-chain lookup are switched to the
new General-93 / Rare-12 records.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import gemmi
import numpy as np

MOLS_DIR = Path("/data_raid2/lyzhao/cache/boltz/mols")
PANEL = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_panel.jsonl")
REFS = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_references.jsonl")
RARE_SUBSET = "T1-RareSupplement-V4"
RARE_KEYS = (
    "1w2l", "8wkd", "8bee", "4qbb", "4ntd", "1cv8",
    "1mfg", "2pie", "2w9r", "8bf3", "4yzx", "3rl4",
)
SC_TM_PASS = 0.80

# The V4.1 panel stores peptide ligands as clipped heavy-atom ensembles named
# PEP_xaa and does not always preserve their residue names. These five entries
# need explicit one-letter sequences. Sources:
#   8wkd: HETATM topology = ASKDPG; RCSB chain B RELASKDPGAVDAKPLVVEI contains it.
#   8bee: HETATM topology = PVRYARR (lig_sig points to cofactors 8Q1/NDP instead).
#   1mfg: GLU-TYR-LEU-GLY-LEU-ASP-VAL-PRO-VAL / RCSB chain B EYLGLDVPV.
#   2pie: GLU-LEU-LYS-TPO-GLU-ARG-TYR / RCSB chain B ELKTERY. TPO->T follows
#         the historical AA3 mapping in run_protenix_wt_audit.py.
#   2w9r: HETATM topology = LVKSKATNLLY; identical to RCSB chain B.
SHORT_PEPTIDE_SEQUENCES = {
    "8wkd": "ASKDPG",
    "8bee": "PVRYARR",
    "1mfg": "EYLGLDVPV",
    "2pie": "ELKTERY",
    "2w9r": "LVKSKATNLLY",
}

# Non-peptide native ligand composition of each Rare-12 entry, checked against
# the V4 native_eval/e18_input Y elements and CCD heavy-atom counts. The
# historical auto-builder used stale lig_sig tokens and deduplicated metals;
# these explicit entries avoid missing peptide ligands, duplicated heme iron,
# stale GSH, and under-counted Ca/Mn/xylobiose copies. HEC already contains Fe.
NONPEPTIDE_COMPONENTS = {
    "1w2l": (("HEC", "ligand", 1),),
    "4qbb": (("E69", "ligand", 1),),
    "4ntd": (("FAD", "ligand", 1),),
    "1cv8": (("E64", "ligand", 1),),
    "8bf3": (("XYP", "ligand", 2),),
    "4yzx": (("ADA", "ligand", 1), ("CA", "ion", 2)),
    "3rl4": (("5GP", "ligand", 1), ("MN", "ion", 2)),
}

AA3 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
    "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
    "MSE":"M","SEP":"S","TPO":"T","PTR":"Y","CSO":"C","CME":"C","MLY":"K","KCX":"K","HYP":"P","LLP":"K",
}
Z_TO_CCD_METAL = {11:"NA",12:"MG",19:"K",20:"CA",25:"MN",26:"FE",27:"CO",28:"NI",29:"CU",30:"ZN"}
METAL_CCDS = set(Z_TO_CCD_METAL.values()) | {"HG", "CD", "BA", "SR", "PT", "AU", "AG", "PB", "CS", "RB", "LI", "MO", "W", "V", "CR"}


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    t_p, t_q = P.mean(0), Q.mean(0)
    Pc, Qc = P - t_p, Q - t_q
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    P_al = Pc @ R.T + t_q
    diff = np.linalg.norm(P_al - Q, axis=-1)
    rmsd = float(np.sqrt(np.mean(diff ** 2)))
    L = len(P)
    d0 = max(0.5, 1.24 * ((max(L, 16) - 15) ** (1.0 / 3.0)) - 1.8)
    tm = float(np.mean(1.0 / (1.0 + (diff / d0) ** 2)))
    return P_al, R, t_p, t_q, rmsd, tm


def build_protenix_entry(row: dict, ref: dict, rec: dict) -> tuple[dict, list[str]]:
    seq = ref["native_sequence"]
    mod = row["modality"]
    entities = [{"proteinChain": {"sequence": seq, "count": 1}}]
    desc = []

    added_lig = False
    if mod == "short_peptide":
        pep = SHORT_PEPTIDE_SEQUENCES.get(row["key"])
        if pep is None:
            parts = [p.strip() for p in re.split(r"[-,;+\s]+", str(row.get("lig_sig") or "").upper()) if p.strip()]
            pep = "".join(AA3.get(p, "") for p in parts)
        if len(pep) >= 2:
            entities.append({"proteinChain": {"sequence": pep, "count": 1}})
            desc.append(f"PEP:{pep}")
            added_lig = True

    if not added_lig and row["key"] in NONPEPTIDE_COMPONENTS:
        for ccd, kind, count in NONPEPTIDE_COMPONENTS[row["key"]]:
            if kind == "ion":
                entities.append({"ion": {"ion": ccd, "count": count}})
                desc.append(f"ION:{ccd}x{count}")
            else:
                entities.append({"ligand": {"ligand": f"CCD_{ccd}", "count": count}})
                desc.append(f"CCD:{ccd}x{count}")
        added_lig = True

    if not added_lig:
        # Historical fallback for any other EnzBench-Dev entry; not used by Rare-12.
        pdb_lines = Path(row["input_path"]).read_text(encoding="utf-8", errors="ignore").splitlines()
        het_res = []
        for ln in pdb_lines:
            if ln.startswith("HETATM"):
                rn = ln[17:20].strip().upper()
                if rn not in het_res:
                    het_res.append(rn)
        ccds = []
        for rn in het_res:
            if rn not in ("PEP", "UNL", "UNK", "HOH") and (MOLS_DIR / f"{rn}.pkl").is_file() and rn not in ccds:
                ccds.append(rn)
        for tok in re.split(r"[+,;|/\-\s]+", str(row.get("lig_sig") or "").upper()):
            tok = tok.strip()
            if tok and tok not in ("PEP", "UNL", "UNK", "HOH") and (MOLS_DIR / f"{tok}.pkl").is_file() and tok not in ccds:
                ccds.append(tok)
        for z in rec["Y_t"]:
            m = Z_TO_CCD_METAL.get(int(z))
            if m and (MOLS_DIR / f"{m}.pkl").is_file() and m not in ccds:
                ccds.append(m)
        for ccd in ccds[:3]:
            if ccd in METAL_CCDS:
                entities.append({"ion": {"ion": ccd, "count": 1}})
                desc.append(f"ION:{ccd}")
            else:
                entities.append({"ligand": {"ligand": f"CCD_{ccd}", "count": 1}})
                desc.append(f"CCD:{ccd}")
    return {"name": row["key"], "sequences": entities}, desc


def parse_cif_coords(cif_path: Path):
    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    ca_a = []
    lig_xyz = []
    for idx_ch, ch in enumerate(model):
        for res in ch:
            if idx_ch == 0:
                if "CA" in res:
                    pos = res["CA"][0].pos
                    ca_a.append([pos.x, pos.y, pos.z])
            else:
                for atom in res:
                    if atom.element.name != "H":
                        lig_xyz.append([atom.pos.x, atom.pos.y, atom.pos.z])
    return np.asarray(ca_a, dtype=np.float64), np.asarray(lig_xyz, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="protenix_mini_ism_v0.5.0")
    ap.add_argument("--panel", type=Path, default=PANEL)
    ap.add_argument("--refs", type=Path, default=REFS)
    ap.add_argument("--cycle", type=int, default=10)
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--use-default-params", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in args.panel.read_text().splitlines() if l.strip()]
    enz = [r for r in rows if r["key"] in RARE_KEYS]
    if len(enz) != len(RARE_KEYS) or {r["key"] for r in enz} != set(RARE_KEYS):
        raise ValueError(f"Rare-12 panel membership mismatch: {sorted(r['key'] for r in enz)}")
    if any(r.get("test_subset") != RARE_SUBSET for r in enz):
        raise ValueError("unexpected test_subset in Rare-12 panel")
    refs = {r["key"]: r for r in (json.loads(l) for l in args.refs.read_text().splitlines() if l.strip())}

    jobs = []
    meta = {}
    for r in enz:
        key = r["key"]
        ref = refs[key]
        rec = dict(np.load(r["e18_input_path"], allow_pickle=False))
        entry, desc = build_protenix_entry(r, ref, rec)
        jobs.append(entry)
        meta[key] = (r, ref, rec, desc)

    in_json = args.out_dir / "protenix_inputs.json"
    in_json.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"[Rare-12 WT] built {len(jobs)} Protenix inputs -> {in_json}", flush=True)
    for r in enz:
        _, ref, rec, desc = meta[r["key"]]
        print(
            f"  {r['key']} modality={r['modality']:17s} L={len(ref['native_sequence']):3d} "
            f"lig_sig={r.get('lig_sig')!r} entities={desc}",
            flush=True,
        )
    if args.prepare_only:
        return
    pred_out = args.out_dir / "preds"
    pred_out.mkdir(exist_ok=True)

    cmd = [
        "/data_raid2/lyzhao/envs/protenix/bin/protenix", "pred",
        "-i", str(in_json),
        "-o", str(pred_out),
        "-n", args.model_name,
        "-s", "101",
        "-e", "1",
        "-d", "bf16",
        "--use_msa", "false",
        "--use_template", "false",
        "--trimul_kernel", "torch",
        "--triatt_kernel", "torch",
    ]
    if args.use_default_params:
        cmd.extend(["--use_default_params", "true"])
    else:
        cmd.extend(["-c", str(args.cycle), "-p", str(args.step)])

    print(f"[protenix:{args.model_name}] Running on {len(enz)} WT enzymes: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    elapsed = time.monotonic() - t0
    print(f"[protenix:{args.model_name}] CLI exited rc={proc.returncode} in {elapsed:.1f}s", flush=True)

    results = []
    for idx, r in enumerate(enz, 1):
        key = r["key"]
        _, ref, rec, desc = meta[key]
        cl = r.get("target_chain_label")
        if cl is None:
            mp = json.loads((Path(r["input_path"]).parent / "alignment.json").read_text())
            cl = mp["input_chain_order"].index(mp["target_chain"])
        ch_idx = np.flatnonzero(rec["chain_labels"] == cl)
        native_ca = rec["X"][ch_idx, 1, :].astype(np.float64)
        if len(native_ca) != len(ref["native_sequence"]):
            raise ValueError(f"{key}: native CA length {len(native_ca)} != reference sequence {len(ref['native_sequence'])}")
        native_y = rec["Y"].astype(np.float64)
        if "Y_m" in rec:
            native_y = native_y[rec["Y_m"] > 0.5]

        cifs = sorted((pred_out / key).rglob("*_sample_0.cif"))
        if not cifs:
            cifs = sorted((pred_out / key).rglob("*.cif"))
        if not cifs:
            results.append({"key": key, "status": "missing_cif", "modality": r["modality"]})
            print(f"  [{idx:2d}/{len(enz)}] {key}: MISSING CIF", flush=True)
            continue
        cif_p = cifs[0]
        ca_p, lig_p = parse_cif_coords(cif_p)
        if len(ca_p) != len(native_ca):
            results.append({"key": key, "status": f"len_mismatch:{len(ca_p)}!={len(native_ca)}", "modality": r["modality"]})
            print(f"  [{idx:2d}/{len(enz)}] {key}: LEN MISMATCH {len(ca_p)}!={len(native_ca)}", flush=True)
            continue

        ca_al, R, t_p, t_q, sc_rmsd, sc_tm = kabsch_align(ca_p, native_ca)
        pkt_idx = ref["pocket_positions"]
        pkt_g = float(np.sqrt(np.mean(np.sum((ca_al[pkt_idx] - native_ca[pkt_idx]) ** 2, axis=-1))))
        _, _, _, _, pkt_l, _ = kabsch_align(ca_p[pkt_idx], native_ca[pkt_idx]) if len(pkt_idx) >= 4 else (None, None, None, None, pkt_g, sc_tm)
        lig_c = None
        if len(lig_p) > 0 and len(native_y) > 0:
            lig_al = (lig_p - t_p) @ R.T + t_q
            lig_c = round(float(np.linalg.norm(lig_al.mean(0) - native_y.mean(0))), 3)

        iptm, ptm = 0.0, 0.0
        conf_jsons = sorted(cif_p.parent.glob("*summary_confidence*sample_0.json"))
        if conf_jsons:
            cj = json.loads(conf_jsons[0].read_text())
            iptm = float(cj.get("iptm", 0.0))
            ptm = float(cj.get("ptm", 0.0))

        item = {
            "key": key, "status": "ok", "modality": r["modality"], "length": len(native_ca),
            "is_post_lmpnn": bool(r.get("is_post_lmpnn")), "n_lig_atoms": int(len(lig_p)), "lig_desc": desc,
            "scTM": round(sc_tm, 4), "scRMSD": round(sc_rmsd, 3),
            "pkt_global_RMSD": round(pkt_g, 3), "pkt_local_RMSD": round(pkt_l, 3),
            "lig_centroid_err": lig_c, "iptm": round(iptm, 4), "ptm": round(ptm, 4),
            "pass_scTM_ge_0.80": bool(sc_tm >= SC_TM_PASS),
            "cif_path": str(cif_p),
        }
        results.append(item)
        print(
            f"  [{idx:2d}/{len(enz)}] {key} ({r['modality']:17s} L={len(native_ca):3d} nL={len(lig_p):2d}) | "
            f"scTM={sc_tm:.4f} {'PASS' if sc_tm >= SC_TM_PASS else 'FAIL'} scRMSD={sc_rmsd:5.2f} "
            f"pktG={pkt_g:5.2f} pktL={pkt_l:5.2f} ligC={str(lig_c):>6s} ipTM={iptm:.3f}",
            flush=True,
        )

    ok = [x for x in results if x["status"] == "ok"]
    summary = {
        "mode": args.model_name,
        "elapsed_s": round(elapsed, 1),
        "n_total": len(results),
        "n_ok": len(ok),
        "n_with_lig": sum(x["n_lig_atoms"] > 0 for x in ok),
        "mean_scTM": round(statistics.mean(x["scTM"] for x in ok), 4) if ok else 0.0,
        "median_scTM": round(statistics.median(x["scTM"] for x in ok), 4) if ok else 0.0,
        "pass_threshold": SC_TM_PASS,
        "n_tm_ge_080": sum(x["scTM"] >= SC_TM_PASS for x in ok),
        "passed_keys": [x["key"] for x in ok if x["scTM"] >= SC_TM_PASS],
        "failed_keys": [x["key"] for x in ok if x["scTM"] < SC_TM_PASS],
        "n_pktg_le_2": sum(x["scTM"] >= 0.80 and x["pkt_global_RMSD"] <= 2.0 for x in ok),
        "n_ligC_le_3": sum(x["scTM"] >= 0.80 and x["lig_centroid_err"] is not None and x["lig_centroid_err"] <= 3.0 for x in ok),
        "n_holo_pass": sum(x["scTM"] >= 0.80 and x["pkt_local_RMSD"] <= 2.0 and x["iptm"] >= 0.70 for x in ok),
        "mean_time_s": round(elapsed / max(1, len(ok)), 2),
        "panel": str(args.panel),
        "refs": str(args.refs),
        "model_name": args.model_name,
        "use_default_params": bool(args.use_default_params),
        "seed": 101,
        "protenix_exit_code": proc.returncode,
        "protenix_cli_flags": {"samples": 1, "cycles": None if args.use_default_params else args.cycle,
                               "step": None if args.use_default_params else args.step,
                               "use_default_params": bool(args.use_default_params),
                               "use_msa": False, "use_template": False, "dtype": "bf16",
                               "trimul_kernel": "torch", "triatt_kernel": "torch"},
        "short_peptide_sequences": SHORT_PEPTIDE_SEQUENCES,
        "nonpeptide_components": {k: [list(x) for x in v] for k, v in NONPEPTIDE_COMPONENTS.items()},
        "scoring_source": "historical run_protenix_wt_audit.py; scTM >= 0.80 gate",
        "per_enzyme": results,
    }
    out_json = args.out_dir / f"{args.model_name}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== {args.model_name.upper()} SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_enzyme"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
