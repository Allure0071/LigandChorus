#!/usr/bin/env python3
"""Phase 3 Part A (GPU 1, rlpt): Unified EnzBench-Dev (3+1 & 8+2) + val_v3 (294) + Design/Pack Gen for ALL Fusion Models!"""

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
    "/data_raid2/lyzhao/projects/LigandChorus/reproduction/2026-11-27/scripts",
    "/data_raid2/yxhuang/ligandmpnn_official",
    "/data_raid2/lyzhao/v23_posttrain_comparison_20261205",
    "/data_raid2/lyzhao/v23_orbqm_5mod_20261205",
]

from eval_both_posttrain_suite import SCHEDULES, eval_enzbench, eval_val_v3, load_model
from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from sample_pack_250_5mod import load_sc_packer, pack_one

DEVICE = torch.device("cuda:0")
FUSION_ROOT = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205")
BASE_EVAL_JSON = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/eval_enzbench_and_valv3.json")
CROSS_DIR = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/cross_audit_valv3")
OUT_DIR = FUSION_ROOT / "unified_eval_all"
PACK_DIR = OUT_DIR / "packed_pdbs"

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
    ("m7_online_evoqm", FUSION_ROOT / "m7_online_evoqm_grpo/last.pt"),
]


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    out_eb_json = OUT_DIR / "all_models_enzbench_valv3.json"
    out_des_json = OUT_DIR / "all_designs_25x4.json"
    out_pack_jsonl = OUT_DIR / "all_pack_jobs.jsonl"

    if out_eb_json.is_file():
        report = json.loads(out_eb_json.read_text(encoding="utf-8"))
    else:
        base_rep = json.loads(BASE_EVAL_JSON.read_text(encoding="utf-8"))
        report = {"models": dict(base_rep["models"])}

    panel_25 = [json.loads(ln) for ln in (CROSS_DIR / "panel_25.jsonl").read_text().splitlines() if ln.strip()]
    if out_des_json.is_file():
        all_designs = json.loads(out_des_json.read_text())
    else:
        base_designs = json.loads((CROSS_DIR / "designs_25x4.json").read_text())
        all_designs = {k: base_designs[k] for k in ("v23_base", "v23_orbqm_dpo", "v23_evorl_nextgen") if k in base_designs}

    existing_pack = {}
    if out_pack_jsonl.is_file():
        for ln in out_pack_jsonl.read_text().splitlines():
            if ln.strip():
                j = json.loads(ln)
                existing_pack[j["unique_key"]] = j

    model_sc = load_sc_packer()

    for name, ckpt in FUSION_MODELS:
        if name in report["models"] and name in all_designs:
            print(f"[SKIP-DONE] {name} already evaluated", flush=True)
            continue
        if not ckpt.is_file():
            print(f"[SKIP] {name}: missing {ckpt}", flush=True)
            continue
        print(f"\n=== EVALUATING {name} ===", flush=True)
        model = load_model(ckpt)
        res = {"ckpt": str(ckpt), "enzbench_dev": {}, "val_v3": {}}
        for sname, sched in SCHEDULES:
            eb = eval_enzbench(model, sched)
            res["enzbench_dev"][sname] = eb
            print(
                f"  [EnzBench-Dev {sname}] enz81={eb['enz81_pkt_med']}/{eb['enz81_pkt_mean']}% "
                f"late12={eb['late12_pkt_mean']}% nonenz={eb['nonenz60_7fam_macro']}% "
                f"metal={eb['by_modality_pkt_mean'].get('catalytic_metal')}% cov={eb['by_modality_pkt_mean'].get('covalent')}% div={eb['enz81_pkt_div']}%",
                flush=True,
            )
        v3 = eval_val_v3(model, SCHEDULES[1][1])
        res["val_v3"]["8p2_prec"] = v3
        print(f"  [val_v3 8p2_prec] pkt={v3['pkt_mean']}% full={v3['full_mean']}% novel={v3['by_subset_pkt'].get('val_v3_novel_fam')}%", flush=True)
        report["models"][name] = res

        # Generate K=4 designs on the exact same 25 held-out val_v3 enzymes + pack K=2 for OrbMol+ALPB!
        all_designs[name] = {}
        with torch.inference_mode():
            for idx_p, it in enumerate(panel_25):
                rec = load_record(Path(it["npz_path"]))
                feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
                valid = feat["mask"].bool() & feat["chain_mask"].bool()
                enc = model.encode(feat)
                toks = model.sample_v2(
                    enc, feat["mask"], valid,
                    samples=4, inside=0.31, outside=0.46,
                    rounds=8, refine_rounds=2, remask_frac=0.2, shell_bonus=-0.15,
                    seed=20261205 + idx_p,
                ).clamp(0, 19).cpu().numpy()
                all_designs[name][it["key"]] = ["".join(AA[int(x)] for x in row_t) for row_t in toks]
                for ci in range(2):
                    ukey = f"{name}__{it['key']}__c{ci}"
                    out_pdb = PACK_DIR / f"{ukey}.pdb"
                    if not out_pdb.is_file():
                        pack_one(model_sc, rec, torch.from_numpy(toks[ci]).long(), 42, out_pdb)
                    existing_pack[ukey] = {
                        "unique_key": ukey, "model": name, "key": it["key"], "modality": it["modality"],
                        "packed_pdb": str(out_pdb), "fixed_pocket_res_1based": it["fixed_pocket_res_1based"],
                        "candidate_idx": ci, "sequence": all_designs[name][it["key"]][ci],
                    }
        del model
        torch.cuda.empty_cache()

    pack_jobs = sorted(existing_pack.values(), key=lambda x: x["unique_key"])
    report["elapsed_s"] = round(time.monotonic() - t0, 1)
    out_eb_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_des_json.write_text(json.dumps(all_designs) + "\n", encoding="utf-8")
    out_pack_jsonl.write_text("\n".join(json.dumps(j) for j in pack_jobs) + "\n", encoding="utf-8")
    print(f"DONE Phase 3 Part A in {report['elapsed_s']}s (models={len(report['models'])}, pack_jobs={len(pack_jobs)})", flush=True)


if __name__ == "__main__":
    main()
