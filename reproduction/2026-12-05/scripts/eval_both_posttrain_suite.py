#!/usr/bin/env python3
"""Unified Apple-to-Apple Evaluation Suite for V2.3-200k Base vs V2.3-EvoRL-NextGen vs V2.3-OrbQM-DPO.

Evaluates on:
  1. EnzBench-Dev (81 enzyme families, 12 post-LMPNN zero-memory families, 60 non-enzymes 7-family macro)
     in BOTH 3+1 fast mode (0.28/0.43, sb=0.0) AND latest commit 26ea835 8+2 precision mode (0.31/0.46, sb=-0.15).
  2. val_v3 (294 Tier-1 crystal enzymes across all 5 modalities & in_family/novel_family) in 8+2 precision mode.
  3. Strictly NEVER touches sealed EnzBench-Blind / test_blind_v3!
"""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys
import time

import numpy as np
import torch

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
PEER = REPO_V23 / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO_V23), str(PEER / "scripts")]

from e18_formal_benchmark_runner import SEED_BASE
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from reproduction.v2_enzyme.eval import build_from_protocol

DEVICE = torch.device("cuda:0")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
ENZBENCH_DIR = Path("/data_raid2/lyzhao/enzbench_dev_v3")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
OUT_JSON = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205/eval_enzbench_and_valv3.json")

MODELS = [
    ("v23_base", Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")),
    ("v23_orbqm_dpo", Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/dpo_model/v23_orbqm_dpo_last.pt")),
    ("v23_evorl_nextgen", Path("/data_raid2/lyzhao/v23_evorl_nextgen_20261205/grpo_online_modeb_1200/grpo_last.pt")),
]

SCHEDULES = [
    ("3p1_fast", {"rounds": 3, "refine": 1, "sb": 0.0, "inside": 0.28, "outside": 0.43}),
    ("8p2_prec", {"rounds": 8, "refine": 2, "sb": -0.15, "inside": 0.31, "outside": 0.46}),
]


def load_model(ckpt_path: Path):
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    model = build_from_protocol(proto).to(DEVICE)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    return model.eval()


@torch.inference_mode()
def eval_enzbench(model, sched: dict, samples: int = 10) -> dict:
    panel = [json.loads(ln) for ln in (ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl").read_text().splitlines() if ln.strip()]
    refs = {r["key"]: r for r in (json.loads(ln) for ln in (ENZBENCH_DIR / "enzbench_dev_v3_references.jsonl").read_text().splitlines() if ln.strip())}

    enz_rows, nonenz_rows, times_ms = [], [], []
    for idx, row in enumerate(panel):
        key = row["key"]
        ref = refs[key]
        input_path = ENZBENCH_DIR / row["e18_input_path"]
        alignment = json.loads((ENZBENCH_DIR / row["alignment_path"]).read_text(encoding="utf-8"))
        chain_label = alignment["input_chain_order"].index(alignment["target_chain"])
        feat = structure_to_feature_dict(load_record(input_path), DEVICE, num_ligand_atoms=25)
        target_positions = (feat["chain_labels"][0] == chain_label).nonzero().flatten()
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        torch.cuda.synchronize()
        ts = time.perf_counter()
        enc = model.encode(feat)
        toks = model.sample_v2(
            enc, feat["mask"], design,
            samples=samples, inside=sched["inside"], outside=sched["outside"],
            rounds=sched["rounds"], refine_rounds=sched["refine"], remask_frac=0.2,
            shell_bonus=sched["sb"], seed=SEED_BASE + idx,
        )[:, target_positions].cpu().numpy()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - ts) * 1000.0)
        seqs = ["".join(AA[int(t)] for t in seq) for seq in toks]
        preds = {"arm": {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}}
        scored = score_panel({key: ref}, preds, samples)["cases"][0]["models"]["arm"]
        rec_out = {**scored, "modality": row["modality"], "family": row["family_id"], "is_post_lmpnn": row["is_post_lmpnn"]}
        if row["group"] == "enzyme_dev":
            enz_rows.append(rec_out)
        else:
            nonenz_rows.append(rec_out)

    enz_pkt = [r["pocket_recovery"] for r in enz_rows]
    enz_full = [r["chain_recovery"] for r in enz_rows]
    late_pkt = [r["pocket_recovery"] for r in enz_rows if r["is_post_lmpnn"]]
    mod_pkt = defaultdict(list)
    for r in enz_rows:
        mod_pkt[str(r.get("modality") or "unk")].append(r["pocket_recovery"])
    nonenz_by_fam = defaultdict(list)
    for r in nonenz_rows:
        nonenz_by_fam[str(r["family"])].append(r["pocket_recovery"])

    return {
        "enz81_pkt_med": round(median(enz_pkt) * 100, 2),
        "enz81_pkt_mean": round(mean(enz_pkt) * 100, 2),
        "enz81_full_mean": round(mean(enz_full) * 100, 2),
        "enz81_pkt_div": round(mean(r["pocket_diversity"] for r in enz_rows) * 100, 2),
        "late12_pkt_med": round(median(late_pkt) * 100, 2),
        "late12_pkt_mean": round(mean(late_pkt) * 100, 2),
        "nonenz60_7fam_macro": round(mean(median(v) for v in nonenz_by_fam.values()) * 100, 2),
        "by_modality_pkt_mean": {k: round(mean(v) * 100, 2) for k, v in sorted(mod_pkt.items())},
        "mean_ms": round(mean(times_ms), 2),
    }


@torch.inference_mode()
def eval_val_v3(model, sched: dict, samples: int = 10) -> dict:
    rows = [json.loads(ln) for ln in VAL_V3_RESOLVED.read_text().splitlines() if ln.strip()]
    pkt_all, full_all = [], []
    by_mod, by_sub = defaultdict(list), defaultdict(list)
    for idx, r in enumerate(rows):
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        native = feat["S"][0]
        tcl = torch.tensor(r["target_chain_labels"], dtype=torch.long, device=DEVICE)
        score_mask = feat["mask"].bool()[0] & torch.isin(feat["chain_labels"][0], tcl) & (native >= 0) & (native < 20)
        pkt_pos = torch.tensor([int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < len(native) and bool(score_mask[int(p)])], dtype=torch.long, device=DEVICE)
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        enc = model.encode(feat)
        toks = model.sample_v2(
            enc, feat["mask"], design,
            samples=samples, inside=sched["inside"], outside=sched["outside"],
            rounds=sched["rounds"], refine_rounds=sched["refine"], remask_frac=0.2,
            shell_bonus=sched["sb"], seed=SEED_BASE + idx,
        )
        full_rec = float((toks[:, score_mask] == native[score_mask].unsqueeze(0)).float().mean().item())
        pkt_rec = float((toks[:, pkt_pos] == native[pkt_pos].unsqueeze(0)).float().mean().item())
        pkt_all.append(pkt_rec)
        full_all.append(full_rec)
        by_mod[r.get("modality", "unk")].append(pkt_rec)
        by_sub[r.get("val_subset", "unk")].append(pkt_rec)
    return {
        "n": len(rows),
        "pkt_mean": round(mean(pkt_all) * 100, 2),
        "full_mean": round(mean(full_all) * 100, 2),
        "by_subset_pkt": {k: round(mean(v) * 100, 2) for k, v in sorted(by_sub.items())},
        "by_modality_pkt": {k: round(mean(v) * 100, 2) for k, v in sorted(by_mod.items())},
    }


def main():
    t0 = time.monotonic()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report = {"models": {}}
    for name, ckpt in MODELS:
        if not ckpt.is_file():
            print(f"[SKIP] {name}: missing {ckpt}", flush=True)
            continue
        print(f"\n=== EVALUATING {name} ({ckpt.name}) ===", flush=True)
        model = load_model(ckpt)
        res = {"ckpt": str(ckpt), "enzbench_dev": {}, "val_v3": {}}
        for sname, sched in SCHEDULES:
            eb = eval_enzbench(model, sched)
            res["enzbench_dev"][sname] = eb
            print(f"  [EnzBench-Dev {sname}] enz81={eb['enz81_pkt_med']}/{eb['enz81_pkt_mean']}% full={eb['enz81_full_mean']}% late12={eb['late12_pkt_mean']}% nonenz={eb['nonenz60_7fam_macro']}% ({eb['mean_ms']}ms)", flush=True)
        v3 = eval_val_v3(model, SCHEDULES[1][1])  # 8+2 precision mode on val_v3
        res["val_v3"]["8p2_prec"] = v3
        print(f"  [val_v3 8p2_prec] pkt={v3['pkt_mean']}% full={v3['full_mean']}% sub={v3['by_subset_pkt']} mod={v3['by_modality_pkt']}", flush=True)
        report["models"][name] = res
        del model
        torch.cuda.empty_cache()

    report["elapsed_s"] = round(time.monotonic() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE Unified Evaluation in {report['elapsed_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
