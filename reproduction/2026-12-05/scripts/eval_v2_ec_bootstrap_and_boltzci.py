#!/usr/bin/env python3
"""Fused Evaluation Protocol v2.0 — Part 1 (GPU 1, ~3 min):
  1. Per-case EnzBench-Dev (8+2 & 3+1) for all 7 finalists -> EC 1-7 breakdown, 5 modalities,
     other69 (<=2022-12-16) vs late12 (>2022-12-16), NonEnz-60 7-fam macro, pocket & chain diversity,
     AND 10,000-resample Paired Bootstrap 95% CI + W/T/L vs V2.3-Base!
  2. Diversity-matched check on EnzBench-Dev 8+2 (small temperature adjustment for OrbQM-DPO & EvoRL-v2
     to verify whether gains persist at identical ~17.5% pocket diversity!).
  3. Per-case Paired Bootstrap 95% CI + W/T/L on existing True-Holo Boltz-2 (n=28) and OrbMol+ALPB (n=21)!
"""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys
import time

import numpy as np
import torch

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/lyzhao/projects/LigandChorus/reproduction/2026-11-27/scripts",
    "/data_raid2/lyzhao/v23_posttrain_comparison_20261205",
]

from e18_formal_benchmark_runner import SEED_BASE
from eval_both_posttrain_suite import load_model
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict

DEVICE = torch.device("cuda:0")
ENZBENCH_DIR = Path("/data_raid2/lyzhao/enzbench_dev_v3")
OUT_DIR = Path("/data_raid2/lyzhao/v23_eval_v2_20261205")
FUSION_ROOT = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205")

FINALISTS = [
    ("v23_base", Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")),
    ("v23_orbqm_dpo", Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/dpo_model/v23_orbqm_dpo_last.pt")),
    ("evorl_v2_fixed", FUSION_ROOT / "evorl_v2_800/last.pt"),
    ("m1_soup_a035", FUSION_ROOT / "m1_soup/soup_a035.pt"),
    ("m4_cotrain_alt", FUSION_ROOT / "m4_cotrain_alt/last.pt"),
    ("m5_pareto_spatial", FUSION_ROOT / "m5_cotrain_pareto_spatial/last.pt"),
    ("m6_pcgrad_deep", FUSION_ROOT / "m6_cotrain_pcgrad/last.pt"),
]


def paired_bootstrap_ci(diffs, seed=20261205, n_boot=10000, scale=100.0):
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(len(arr)),
        "mean_delta": round(float(arr.mean()) * scale, 3),
        "ci95": [round(float(lo) * scale, 3), round(float(hi) * scale, 3)],
        "W": int((arr > 1e-8).sum()),
        "T": int((np.abs(arr) <= 1e-8).sum()),
        "L": int((arr < -1e-8).sum()),
    }


@torch.inference_mode()
def eval_enzbench_per_case(model, panel, refs, *, inside=0.31, outside=0.46, rounds=8, refine=2, sb=-0.15):
    cases = {}
    pairs_idx = np.triu_indices(10, k=1)
    for idx, row in enumerate(panel):
        key = row["key"]
        ref = refs[key]
        input_path = ENZBENCH_DIR / row["e18_input_path"]
        alignment = json.loads((ENZBENCH_DIR / row["alignment_path"]).read_text(encoding="utf-8"))
        cl = alignment["input_chain_order"].index(alignment["target_chain"])
        feat = structure_to_feature_dict(load_record(input_path), DEVICE, num_ligand_atoms=25)
        tpos = (feat["chain_labels"][0] == cl).nonzero().flatten()
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        enc = model.encode(feat)
        toks = model.sample_v2(
            enc, feat["mask"], design,
            samples=10, inside=inside, outside=outside,
            rounds=rounds, refine_rounds=refine, remask_frac=0.2,
            shell_bonus=sb, seed=SEED_BASE + idx,
        )[:, tpos].cpu().numpy()
        seqs = ["".join(AA[int(t)] for t in seq) for seq in toks]
        sc = score_panel({key: ref}, {"arm": {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}}, 10)["cases"][0]["models"]["arm"]
        sc["chain_diversity"] = float((toks[pairs_idx[0]] != toks[pairs_idx[1]]).mean())
        cases[key] = sc
    return cases


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = [json.loads(ln) for ln in (ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl").read_text().splitlines() if ln.strip()]
    refs = {r["key"]: r for r in (json.loads(ln) for ln in (ENZBENCH_DIR / "enzbench_dev_v3_references.jsonl").read_text().splitlines() if ln.strip())}
    pmap = {r["key"]: r for r in panel}

    enz_keys = [r["key"] for r in panel if r["group"] == "enzyme_dev"]
    late12_keys = [k for k in enz_keys if pmap[k]["is_post_lmpnn"]]
    other69_keys = [k for k in enz_keys if not pmap[k]["is_post_lmpnn"]]
    nonenz_by_fam = defaultdict(list)
    for r in panel:
        if r["group"] == "nonenzyme_60":
            nonenz_by_fam[str(r["family_id"])].append(r["key"])
    ec_groups = defaultdict(list)
    mod_groups = defaultdict(list)
    for k in enz_keys:
        ec1 = str(pmap[k].get("ec1") or pmap[k].get("ec_class") or str(pmap[k].get("ec_number", "0")).split(".")[0] or "0")
        ec_groups[ec1].append(k)
        mod_groups[str(pmap[k].get("modality") or "unk")].append(k)

    # 1. Per-case 8+2 evaluation for all 7 finalists
    all_cases = {}
    summary = {"models": {}, "paired_bootstrap_vs_base": {}, "diversity_matched_check": {}}
    for mname, ckpt in FINALISTS:
        m = load_model(ckpt)
        cases = eval_enzbench_per_case(m, panel, refs, inside=0.31, outside=0.46, rounds=8, refine=2, sb=-0.15)
        all_cases[mname] = cases
        summary["models"][mname] = {
            "enz81_pkt_med": round(median(cases[k]["pocket_recovery"] for k in enz_keys) * 100, 2),
            "enz81_pkt_mean": round(mean(cases[k]["pocket_recovery"] for k in enz_keys) * 100, 2),
            "enz81_full_mean": round(mean(cases[k]["chain_recovery"] for k in enz_keys) * 100, 2),
            "enz81_pdiv": round(mean(cases[k]["pocket_diversity"] for k in enz_keys) * 100, 2),
            "enz81_cdiv": round(mean(cases[k]["chain_diversity"] for k in enz_keys) * 100, 2),
            "other69_pkt_mean": round(mean(cases[k]["pocket_recovery"] for k in other69_keys) * 100, 2),
            "late12_pkt_mean": round(mean(cases[k]["pocket_recovery"] for k in late12_keys) * 100, 2),
            "nonenz60_7fam_macro": round(mean(median(cases[k]["pocket_recovery"] for k in ks) for ks in nonenz_by_fam.values()) * 100, 2),
            "by_ec1_pkt_mean": {ec: round(mean(cases[k]["pocket_recovery"] for k in ks) * 100, 2) for ec, ks in sorted(ec_groups.items())},
            "by_modality_pkt_mean": {md: round(mean(cases[k]["pocket_recovery"] for k in ks) * 100, 2) for md, ks in sorted(mod_groups.items())},
        }
        s = summary["models"][mname]
        print(
            f"  [EvalV2 EnzBench 8+2 {mname:18s}] enz81={s['enz81_pkt_mean']:5.2f}% (o69={s['other69_pkt_mean']:5.2f} l12={s['late12_pkt_mean']:5.2f}) "
            f"pdiv={s['enz81_pdiv']:5.2f}% cdiv={s['enz81_cdiv']:5.2f}% | EC1={s['by_ec1_pkt_mean'].get('1')} EC2={s['by_ec1_pkt_mean'].get('2')} EC3={s['by_ec1_pkt_mean'].get('3')}",
            flush=True,
        )

        # Diversity-matched check for OrbQM-DPO (warm +0.02 -> pdiv ~17.5%) and EvoRL-v2 (cool -0.02 -> pdiv ~17.5%)
        if mname == "v23_orbqm_dpo":
            dm = eval_enzbench_per_case(m, panel, refs, inside=0.33, outside=0.47, rounds=8, refine=2, sb=-0.15)
            summary["diversity_matched_check"]["v23_orbqm_dpo_T033_047"] = {
                "enz81_pkt_mean": round(mean(dm[k]["pocket_recovery"] for k in enz_keys) * 100, 2),
                "enz81_pdiv": round(mean(dm[k]["pocket_diversity"] for k in enz_keys) * 100, 2),
                "enz81_cdiv": round(mean(dm[k]["chain_diversity"] for k in enz_keys) * 100, 2),
                "late12_pkt_mean": round(mean(dm[k]["pocket_recovery"] for k in late12_keys) * 100, 2),
                "metal": round(mean(dm[k]["pocket_recovery"] for k in mod_groups["catalytic_metal"]) * 100, 2),
                "covalent": round(mean(dm[k]["pocket_recovery"] for k in mod_groups["covalent"]) * 100, 2),
            }
        elif mname == "evorl_v2_fixed":
            dm = eval_enzbench_per_case(m, panel, refs, inside=0.28, outside=0.43, rounds=8, refine=2, sb=-0.15)
            summary["diversity_matched_check"]["evorl_v2_fixed_T028_043"] = {
                "enz81_pkt_mean": round(mean(dm[k]["pocket_recovery"] for k in enz_keys) * 100, 2),
                "enz81_pdiv": round(mean(dm[k]["pocket_diversity"] for k in enz_keys) * 100, 2),
                "enz81_cdiv": round(mean(dm[k]["chain_diversity"] for k in enz_keys) * 100, 2),
                "late12_pkt_mean": round(mean(dm[k]["pocket_recovery"] for k in late12_keys) * 100, 2),
                "metal": round(mean(dm[k]["pocket_recovery"] for k in mod_groups["catalytic_metal"]) * 100, 2),
                "covalent": round(mean(dm[k]["pocket_recovery"] for k in mod_groups["covalent"]) * 100, 2),
            }
        del m
        torch.cuda.empty_cache()

    # Paired bootstrap 95% CI vs v23_base on EnzBench-Dev
    base_c = all_cases["v23_base"]
    for mname, _ in FINALISTS[1:]:
        mc = all_cases[mname]
        summary["paired_bootstrap_vs_base"][mname] = {
            "enz81": paired_bootstrap_ci([mc[k]["pocket_recovery"] - base_c[k]["pocket_recovery"] for k in enz_keys]),
            "other69": paired_bootstrap_ci([mc[k]["pocket_recovery"] - base_c[k]["pocket_recovery"] for k in other69_keys]),
            "late12": paired_bootstrap_ci([mc[k]["pocket_recovery"] - base_c[k]["pocket_recovery"] for k in late12_keys]),
            "nonenz_7fam": paired_bootstrap_ci([
                median(mc[k]["pocket_recovery"] for k in ks) - median(base_c[k]["pocket_recovery"] for k in ks)
                for ks in nonenz_by_fam.values()
            ]),
            "metal": paired_bootstrap_ci([mc[k]["pocket_recovery"] - base_c[k]["pocket_recovery"] for k in mod_groups["catalytic_metal"]]),
            "covalent": paired_bootstrap_ci([mc[k]["pocket_recovery"] - base_c[k]["pocket_recovery"] for k in mod_groups["covalent"]]),
        }

    # Save per-case JSONL + summary
    with (OUT_DIR / "enzbench_dev_8p2_finalists.per_case.jsonl").open("w", encoding="utf-8") as fout:
        for k in [r["key"] for r in panel]:
            fout.write(json.dumps({"key": k, "group": pmap[k]["group"], "modality": pmap[k].get("modality"), "ec1": pmap[k].get("ec1"), "models": {m: all_cases[m][k] for m in all_cases}}) + "\n")
    summary["elapsed_s"] = round(time.monotonic() - t0, 1)
    (OUT_DIR / "enzbench_dev_8p2_ec_bootstrap.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE EvalV2 EnzBench EC1-7 + Paired Bootstrap + Diversity Check in {summary['elapsed_s']}s!", flush=True)
    print("  Diversity-matched:", json.dumps(summary["diversity_matched_check"], indent=2), flush=True)


if __name__ == "__main__":
    main()
