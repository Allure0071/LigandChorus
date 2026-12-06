#!/usr/bin/env python3
"""Unified Axis-1 (EnzBench-Dev, val_v3, val128), 109-Enz Apo ESMFold + Paired Bootstrap CI,
and panel_25 Design+Pack Generation for V3 Stage 2 (50k) vs V3-Stage2-M5.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
np.int = int
np.float = float
import torch

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/yxhuang/v3_two_stage_20261204",
    "/data_raid2/lyzhao/projects/LigandChorus/reproduction/2026-11-27/scripts",
    "/data_raid2/yxhuang/ligandmpnn_official",
    "/data_raid2/lyzhao/v23_orbqm_5mod_20261205",
    "/data_raid2/lyzhao/v3_m5_posttrain_20261206",
]

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from sample_pack_250_5mod import load_sc_packer, pack_one
from train_v3_m5_pareto_spatial import extract_ctx48_from_rec, load_v3_stage2_wrapper
from train_v3_stage2_enzyme import (
    DEVICE,
    eval_panel_s2,
    evaluate_enzbench_dev_s2,
    evaluate_esmfold_109_s2,
    load_val128_with_48,
    load_val_v3_with_48,
    precompute_val_static_s2,
)

CROSS_DIR = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/cross_audit_valv3")
STAGE2_DIR = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage2_enzyme_spec_192d6L")
V23_ESMFOLD_DIR = Path("/data_raid2/lyzhao/v23_eval_v2_20261205")


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261206):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_delta": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "sig_p05": bool(lo > 0.0 or hi < 0.0),
        "wins": int((diff > 1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
        "losses": int((diff < -1e-9).sum()),
    }


def load_esmfold_per_enzyme(jsonl_path: Path):
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_key = {}
    for r in rows:
        m_dict = next(iter((r.get("models") or {}).values()), None)
        if not m_dict or "mean" not in m_dict:
            continue
        m = m_dict["mean"]
        by_key[r["key"]] = {
            "scTM": float(m["scTM"]),
            "scRMSD": float(m["scRMSD"]),
            "pkt_local": float(m["pocket_RMSD_local"]),
            "pkt_global": float(m["pocket_RMSD_global"]),
            "pLDDT": float(m["pLDDT"]),
            "pkt_pLDDT": float(m["pocket_pLDDT"]),
            "tm08": float(m["pass_scTM_080"]) * 100.0,
            "r2": float(m["pass_scRMSD_2A"]) * 100.0,
            "p2": float(m["pass_pocket_2A"]) * 100.0,
            "strict": float(m["pass_all_strict"]) * 100.0,
        }
    return by_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-ckpt", type=Path, default=STAGE2_DIR / "stage2_last.pt")
    ap.add_argument("--m5-ckpt", type=Path, required=True)
    ap.add_argument("--calib-json", type=Path, default=STAGE2_DIR / "stage2_calibration.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_dir = out_dir / "packed_pdbs"
    pack_dir.mkdir(exist_ok=True)

    calib = json.loads(args.calib_json.read_text(encoding="utf-8"))
    sel_3p1 = calib["mode_3p1"]["selected"]
    sel_8p2 = calib["mode_8p2"]["selected"]
    print(f"[Eval-Axis1] Using V3 Stage 2 calibrated temps: 3+1={sel_3p1['inside']}/{sel_3p1['outside']} | 8+2={sel_8p2['inside']}/{sel_8p2['outside']}", flush=True)

    val128_cases, val128_keys, val128_ctx48 = load_val128_with_48(smoke=False)
    valv3_cases = load_val_v3_with_48(smoke=False)
    panel_25 = [json.loads(ln) for ln in (CROSS_DIR / "panel_25.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    models_spec = [
        ("v3_stage2_base", args.stage2_ckpt),
        ("v3_stage2_m5", args.m5_ckpt),
    ]

    report = {
        "calibrated_3p1": sel_3p1,
        "calibrated_8p2": sel_8p2,
        "models": {},
    }
    designs_25 = {}
    pack_jobs = []
    model_sc = load_sc_packer()

    for mname, ckpt in models_spec:
        print(f"\n================ EVALUATING {mname} ({ckpt.name}) ================", flush=True)
        wrap = load_v3_stage2_wrapper(ckpt, DEVICE)
        wrap.eval()
        base, adapter = wrap.base, wrap.adapter

        # 1. val_v3 (294 enzymes) at 8+2 calibrated + LOO
        valv3_pre = precompute_val_static_s2(base, valv3_cases, is_val128=False)
        rv3_8p2 = eval_panel_s2(
            base, adapter, valv3_pre,
            inside=sel_8p2["inside"], outside=sel_8p2["outside"],
            rounds=8, refine=2, sb=-0.15, with_loo=True,
        )
        rv3_3p1 = eval_panel_s2(
            base, adapter, valv3_pre,
            inside=sel_3p1["inside"], outside=sel_3p1["outside"],
            rounds=3, refine=1, sb=0.0, with_loo=False,
        )
        print(
            f"  [val_v3 8+2] pkt={rv3_8p2['mean']['pocket_recovery']*100:.2f}% "
            f"in={rv3_8p2['in_family_pkt_mean']*100:.2f}% nov={rv3_8p2['novel_fam_pkt_mean']*100:.2f}% "
            f"chn={rv3_8p2['mean']['chain_recovery']*100:.2f}% loo={rv3_8p2['oracle_loo_mean']*100:.2f}% "
            f"div={rv3_8p2['mean']['pocket_diversity']*100:.2f}%",
            flush=True,
        )

        # 2. EnzBench-Dev (3+1 & 8+2)
        eb_3p1 = evaluate_enzbench_dev_s2(
            base, adapter,
            inside=sel_3p1["inside"], outside=sel_3p1["outside"],
            rounds=3, refine=1, sb=0.0,
        )
        eb_8p2 = evaluate_enzbench_dev_s2(
            base, adapter,
            inside=sel_8p2["inside"], outside=sel_8p2["outside"],
            rounds=8, refine=2, sb=-0.15,
        )
        for tag, r in [("3+1", eb_3p1), ("8+2", eb_8p2)]:
            e81, p12, n60 = r["enzyme_dev_all81"], r["enzyme_dev_post_lmpnn_12"], r["nonenzyme_60"]
            cov = r["by_modality"].get("covalent", {}).get("mean", {}).get("pocket_recovery", 0.0)
            met = r["by_modality"].get("catalytic_metal", {}).get("mean", {}).get("pocket_recovery", 0.0)
            print(
                f"  [EnzBench-Dev {tag}] enz81={e81['median']['pocket_recovery']*100:.2f}/{e81['mean']['pocket_recovery']*100:.2f}% "
                f"chn={e81['mean']['chain_recovery']*100:.2f}% late12={p12['median']['pocket_recovery']*100:.2f}/{p12['mean']['pocket_recovery']*100:.2f}% "
                f"nonenz={n60['median']['pocket_recovery']*100:.2f}/{n60['pocket_macro_7fam_med']*100:.2f}% "
                f"metal={met*100:.2f}% cov={cov*100:.2f}% div={e81['mean']['pocket_diversity']*100:.2f}%",
                flush=True,
            )

        # 3. 109-enzyme Apo ESMFold (reuse completed JSONL if already present!)
        esm_sub_dir = out_dir / f"esmfold_{mname}"
        esm_sub_dir.mkdir(exist_ok=True)
        target_jsonl = esm_sub_dir / "esmfold_109_stage2_8p2.per_case.jsonl"
        existing_s2_jsonl = STAGE2_DIR / "esmfold_109_stage2_8p2.per_case.jsonl"
        if mname == "v3_stage2_base" and existing_s2_jsonl.is_file():
            target_jsonl.write_text(existing_s2_jsonl.read_text(encoding="utf-8"), encoding="utf-8")
            s2_final = json.loads((STAGE2_DIR / "stage2_final_report.json").read_text(encoding="utf-8"))
            esm_res = s2_final["esmfold_109"]
            print(f"  [ESMFold 109] Reused Stage 2 50k JSONL", flush=True)
        elif target_jsonl.is_file() and sum(1 for _ in target_jsonl.open(encoding="utf-8")) >= 109:
            per_e = load_esmfold_per_enzyme(target_jsonl)
            esm_res = {
                "n_enzymes": len(per_e),
                "reused_jsonl": str(target_jsonl),
                "mean": {k: round(float(np.mean([v[k] for v in per_e.values()])), 4) for k in next(iter(per_e.values()))},
            }
            print(f"  [ESMFold 109] Reused fresh {mname} JSONL ({len(per_e)} enz): {esm_res['mean']}", flush=True)
        else:
            esm_res = evaluate_esmfold_109_s2(
                base, adapter, val128_cases, val128_keys, val128_ctx48, esm_sub_dir,
                inside=sel_8p2["inside"], outside=sel_8p2["outside"],
                rounds=8, refine=2, sb=-0.15,
            )
            print(f"  [ESMFold 109] Computed fresh", flush=True)

        # Ensure wrap/base/adapter are back on CUDA after evaluate_esmfold_109_s2 offloads them to CPU
        wrap.to(DEVICE).eval()
        # 4. Generate K=4 designs on panel_25 + pack K=2 PDBs for OrbMol+ALPB
        designs_25[mname] = {}
        with torch.inference_mode():
            for idx_p, it in enumerate(panel_25):
                rec = load_record(Path(it["npz_path"]))
                feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
                feat["_ctx48"] = extract_ctx48_from_rec(rec, feat["X"], DEVICE)
                valid = feat["mask"].bool() & feat["chain_mask"].bool()
                enc = wrap.encode(feat)
                toks = wrap.sample_v2(
                    enc, feat["mask"], valid,
                    samples=4, inside=sel_8p2["inside"], outside=sel_8p2["outside"],
                    rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
                    seed=20261205 + idx_p,
                ).clamp(0, 19).cpu().numpy()
                designs_25[mname][it["key"]] = ["".join(AA[int(x)] for x in row_t) for row_t in toks]
                for ci in range(2):
                    ukey = f"{mname}__{it['key']}__c{ci}"
                    out_pdb = pack_dir / f"{ukey}.pdb"
                    if not out_pdb.is_file():
                        pack_one(model_sc, rec, torch.from_numpy(toks[ci]).long(), 42, out_pdb)
                    pack_jobs.append({
                        "unique_key": ukey,
                        "model": mname,
                        "key": it["key"],
                        "modality": it["modality"],
                        "packed_pdb": str(out_pdb),
                        "fixed_pocket_res_1based": it["fixed_pocket_res_1based"],
                        "candidate_idx": ci,
                        "sequence": designs_25[mname][it["key"]][ci],
                    })

        report["models"][mname] = {
            "ckpt": str(ckpt),
            "val_v3_8p2": rv3_8p2,
            "val_v3_3p1": rv3_3p1,
            "enzbench_dev_3p1": eb_3p1,
            "enzbench_dev_8p2": eb_8p2,
            "esmfold_109": esm_res,
        }
        del wrap, base, adapter
        torch.cuda.empty_cache()

    # Paired bootstrap on 109-enzyme Apo ESMFold (v3_stage2_m5 vs v3_stage2_base)
    j_base = out_dir / "esmfold_v3_stage2_base" / "esmfold_109_stage2_8p2.per_case.jsonl"
    j_m5 = out_dir / "esmfold_v3_stage2_m5" / "esmfold_109_stage2_8p2.per_case.jsonl"
    if j_base.is_file() and j_m5.is_file():
        eb_d = load_esmfold_per_enzyme(j_base)
        em_d = load_esmfold_per_enzyme(j_m5)
        common = sorted(set(eb_d) & set(em_d))
        ci_esm = {}
        for metric in ("scTM", "scRMSD", "pkt_local", "pkt_global", "pLDDT", "pkt_pLDDT", "tm08", "r2", "p2", "strict"):
            ci_esm[metric] = paired_bootstrap_ci(
                [em_d[k][metric] for k in common],
                [eb_d[k][metric] for k in common],
            )
        report["esmfold_109_paired_ci_m5_vs_stage2"] = ci_esm
        print("\n[ESMFold 109 Paired CI: V3-M5 vs V3-Stage2-Base]", json.dumps(ci_esm, indent=2), flush=True)

    (out_dir / "v3_m5_axis1_and_esmfold.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "designs_25x4.json").write_text(json.dumps(designs_25, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "pack_jobs.jsonl").open("w", encoding="utf-8") as fout:
        for pj in pack_jobs:
            fout.write(json.dumps(pj) + "\n")
    print(f"\nDONE Axis1 + ESMFold109 + Pack25 in {time.monotonic()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
