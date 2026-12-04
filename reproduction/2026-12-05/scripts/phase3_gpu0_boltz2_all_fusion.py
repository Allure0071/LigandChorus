#!/usr/bin/env python3
"""Phase 3 (GPU 0, RTX 5090): Scaled True-Holo Boltz-2 3D Audit for ALL Evo-QM Coupling Methods!

Reuses the EXACT 14 WT-foldable True-Holo crystal enzymes (and exact seeds 20261205+idx_k) from
boltz2_holo_scaled_summary.json so every single coupling method is 100% apple-to-apple comparable
with V2.3-Base, V2.3-EvoRL-NextGen, and V2.3-OrbQM-DPO!
"""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/lyzhao/v23_posttrain_comparison_20261205",
]

from eval_boltz2_holo_scaled import (
    DEVICE,
    V23_PROTO,
    V3_ROOT,
    VAL_V3_RESOLVED,
    infer_holo_ligand_yaml,
    kabsch_rmsd_tm,
    parse_pdb_ca,
    run_boltz_dir,
    write_boltz_yaml,
)
from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from reproduction.v2_enzyme.eval import build_from_protocol

BASE_AUDIT = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/boltz2_holo_scaled/boltz2_holo_scaled_summary.json")
FUSION_ROOT = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205")
WORK = FUSION_ROOT / "boltz2_holo_all_fusion"
OUT_JSON = WORK / "boltz2_holo_all_fusion_summary.json"

FUSION_MODELS = [
    ("evorl_v2_fixed", FUSION_ROOT / "evorl_v2_800/last.pt"),
    ("m1_soup_a035", FUSION_ROOT / "m1_soup/soup_a035.pt"),
    ("m1_soup_a050", FUSION_ROOT / "m1_soup/m1_soup_best.pt"),
    ("m1b_soupv2_best", FUSION_ROOT / "m1b_soup_v2/m1b_soup_best.pt"),
    ("m2_seqA_evo2qm", FUSION_ROOT / "m2_seqA_evo2qm/last.pt"),
    ("m3_seqB_qm2evo", FUSION_ROOT / "m3_seqB_qm2evo/last.pt"),
    ("m4_cotrain_alt", FUSION_ROOT / "m4_cotrain_alt/last.pt"),
    ("m5_pareto_spatial", FUSION_ROOT / "m5_cotrain_pareto_spatial/last.pt"),
    ("m6_pcgrad_deep", FUSION_ROOT / "m6_cotrain_pcgrad/last.pt"),
]


def main():
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    des_in = WORK / "design_inputs"
    des_out = WORK / "design_out"
    des_in.mkdir(exist_ok=True)
    des_out.mkdir(exist_ok=True)

    base_sum = json.loads(BASE_AUDIT.read_text(encoding="utf-8"))
    foldable_keys = base_sum["wt_foldable_keys"]
    rows_by_key = {
        r["key"]: r
        for r in (json.loads(ln) for ln in VAL_V3_RESOLVED.read_text().splitlines() if ln.strip())
    }

    meta_map = {}
    for key in foldable_keys:
        r = rows_by_key[key]
        rec = load_record(V3_ROOT / r["npz_relpath"])
        lig_blk, ccds = infer_holo_ligand_yaml(r, rec)
        L = len(rec["S"])
        pkt_pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < L]
        meta_map[key] = {
            "row": r, "rec": rec, "lig_blk": lig_blk, "ccds": ccds,
            "native_ca": rec["X"][:, 1, :].astype(np.float64), "pkt_pos": pkt_pos,
        }

    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    job_meta = []
    with torch.inference_mode():
        for mname, ckpt in FUSION_MODELS:
            if not ckpt.is_file():
                print(f"[SKIP] {mname}: missing {ckpt}", flush=True)
                continue
            model = build_from_protocol(proto).to(DEVICE).eval()
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(sd.get("model_state_dict", sd), strict=True)
            for idx_k, key in enumerate(foldable_keys):
                info = meta_map[key]
                feat = structure_to_feature_dict(info["rec"], DEVICE, num_ligand_atoms=25)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                enc = model.encode(feat)
                toks = model.sample_v2(
                    enc, feat["mask"], design,
                    samples=2, inside=0.31, outside=0.46,
                    rounds=8, refine_rounds=2, remask_frac=0.2, shell_bonus=-0.15,
                    seed=20261205 + idx_k,
                )
                for si in range(2):
                    seq = "".join(AA[int(x)] if int(x) < 20 else "A" for x in toks[si].cpu().numpy())
                    jid = f"{mname}__{key}__s{si}"
                    write_boltz_yaml(des_in / f"{jid}.yaml", seq, info["lig_blk"])
                    job_meta.append({"jid": jid, "model": mname, "key": key, "seed_idx": si})
            del model
            torch.cuda.empty_cache()

    print(f"[Boltz2-AllFusion] Co-folding {len(job_meta)} TRUE-HOLO designs across {len(set(j['model'] for j in job_meta))} fusion models ...", flush=True)
    run_boltz_dir(des_in, des_out)
    des_pred_root = des_out / f"boltz_results_{des_in.name}/predictions"

    by_model = defaultdict(list)
    for jm in job_meta:
        tdir = des_pred_root / jm["jid"]
        pdbs = sorted(tdir.glob("*.pdb"))
        confs = sorted(tdir.glob("confidence_*.json"))
        if not pdbs or not confs:
            continue
        info = meta_map[jm["key"]]
        ca_p = parse_pdb_ca(pdbs[0])
        if len(ca_p) != len(info["native_ca"]):
            continue
        rmsd, tm = kabsch_rmsd_tm(ca_p, info["native_ca"])
        pkt_idx = info["pkt_pos"]
        pkt_rmsd, _ = kabsch_rmsd_tm(ca_p[pkt_idx], info["native_ca"][pkt_idx]) if len(pkt_idx) >= 4 else (rmsd, tm)
        conf = json.loads(confs[0].read_text())
        by_model[jm["model"]].append({
            "key": jm["key"], "tm": tm, "rmsd": rmsd, "pkt_rmsd": pkt_rmsd,
            "plddt": float(conf.get("complex_plddt", 0.0)),
            "ptm": float(conf.get("ptm", 0.0)),
            "iptm": float(conf.get("iptm", 0.0)),
        })

    # Merge baseline 3 models + all new fusion models into one unified leaderboard!
    summary = {
        "n_wt_foldable": len(foldable_keys),
        "wt_foldable_keys": foldable_keys,
        "models": dict(base_sum["models"]),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    for mname, items in by_model.items():
        n = len(items)
        summary["models"][mname] = {
            "n_structures": n,
            "scTM_mean": round(statistics.mean(x["tm"] for x in items), 4),
            "scRMSD_mean": round(statistics.mean(x["rmsd"] for x in items), 3),
            "pkt_local_RMSD_mean": round(statistics.mean(x["pkt_rmsd"] for x in items), 3),
            "pLDDT_mean": round(statistics.mean(x["plddt"] for x in items), 4),
            "pTM_mean": round(statistics.mean(x["ptm"] for x in items), 4),
            "ipTM_mean": round(statistics.mean(x["iptm"] for x in items), 4),
            "scTM_ge_080": round(sum(x["tm"] >= 0.80 for x in items) / n * 100, 2),
            "scRMSD_le_2A": round(sum(x["rmsd"] <= 2.0 for x in items) / n * 100, 2),
            "pkt_le_2A": round(sum(x["pkt_rmsd"] <= 2.0 for x in items) / n * 100, 2),
            "strict_pass": round(sum(x["tm"] >= 0.80 and x["rmsd"] <= 2.0 and x["pkt_rmsd"] <= 2.0 for x in items) / n * 100, 2),
            "holo_pass_iptm07": round(sum(x["tm"] >= 0.80 and x["pkt_rmsd"] <= 2.0 and x["iptm"] >= 0.70 for x in items) / n * 100, 2),
        }

    print("\n================ UNIFIED TRUE-HOLO BOLTZ-2 3D LEADERBOARD (n=28) ================")
    for mname, st in summary["models"].items():
        print(
            f"  {mname:20s} | scTM={st['scTM_mean']:.4f} | scRMSD={st['scRMSD_mean']:.2f}A | pktLoc={st['pkt_local_RMSD_mean']:.2f}A | "
            f"RMSD<=2:{st['scRMSD_le_2A']:5.1f}% | pkt<=2:{st['pkt_le_2A']:5.1f}% | strict:{st['strict_pass']:5.1f}% | "
            f"ipTM={st['ipTM_mean']:.3f} | holoPass:{st['holo_pass_iptm07']:5.1f}%"
        )

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE All-Fusion True-Holo Boltz-2 Audit in {summary['elapsed_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
