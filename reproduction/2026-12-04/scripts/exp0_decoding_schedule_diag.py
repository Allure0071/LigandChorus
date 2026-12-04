#!/usr/bin/env python3
"""Exp 0: Zero-Training Decoding Schedule Diagnosis on locked V2.3-200k (RTX 5090 GPU 2).

Separates 'coarse 3+1 unmasking schedule' vs 'decoder capacity/training objective' in ~12 minutes:
  Part A (~2 min): Evaluates 7 decoding schedules on full val_v3 (294 crystal enzymes):
    1. 1shot (rounds=1, refine=0, sb=0.0, T=0.28/0.43)
    2. 3p1_sb0 (locked V2.3: rounds=3, refine=1, sb=0.0, T=0.28/0.43)
    3. 3p1_sbm15 (rounds=3, refine=1, sb=-0.15, T=0.28/0.43)
    4. 6p2_sbm15 (rounds=6, refine=2, sb=-0.15, T=0.28/0.43)
    5. 8p2_sbm15 (rounds=8, refine=2, sb=-0.15, T=0.28/0.43)
    6. 8p2_sbm15_warm (rounds=8, refine=2, sb=-0.15, T=0.31/0.46 — diversity-matched check)
    7. 12p2_sbm15 (rounds=12, refine=2, sb=-0.15, T=0.28/0.43)
  Part B (~10 min): Runs independent 109-enzyme ESMFold (<=550 aa, fold-k=2, seed=1000)
    for 8p2_sbm15 (0.28/0.43) and merges paired per-case deltas against archived
    v2_3_200k (3+1, sb=0.0) and official_ligandmpnn_ar!

Strictly never touches EnzBench-Blind (65 sealed families). Enforces GPU 2 thermal guard (78C/68C).
"""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer, EsmForProteinFolding

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
WORK_REPO = Path("/data_raid2/yxhuang/work_r1r2_repo")
PEER = REPO_V23 / "reproduction/2026-11-27"
sys.path[:0] = [str(WORK_REPO), str(REPO_V23), str(PEER / "scripts")]

from calibrate import metrics as val_metrics
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.records import RecordStore, manifest_entries, targeted_training_entries
from ligandchorus.rl_rewards import tokens_to_sequence
from ligandchorus.validation import load_validation
from reproduction.enzyarena_rl.eval_esmfold_refold import (
    aggregate_report,
    fold_sequence,
    score_fold_vs_native,
)
from reproduction.v2_enzyme.eval import build_from_protocol

DEVICE = torch.device("cuda:0")  # CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
OUT_DIR = Path("/data_raid2/yxhuang/v3_stage_diag_20261204/exp0_decoding_diag")
OUT_DIR.mkdir(parents=True, exist_ok=True)

V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")

PLANA_DIR = Path("/data_raid2/yxhuang/data_10666/planA")
SHARD_ROOT = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_shards")
ESMFOLD_DIR = Path("/data_raid2/lyzhao/rl_scorers/esmfold_v1")
PREV_ESMFOLD_JSONL = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204/esmfold_109_v23_ar_e18/esmfold_109_v23_ar_e18.per_case.jsonl")

SCHEDULES = [
    {"name": "1shot_028_043",     "rounds": 1,  "refine": 0, "remask": 0.20, "sb":  0.00, "inside": 0.28, "outside": 0.43},
    {"name": "3p1_sb0_locked",    "rounds": 3,  "refine": 1, "remask": 0.20, "sb":  0.00, "inside": 0.28, "outside": 0.43},
    {"name": "3p1_sbm15",         "rounds": 3,  "refine": 1, "remask": 0.20, "sb": -0.15, "inside": 0.28, "outside": 0.43},
    {"name": "6p2_sbm15",         "rounds": 6,  "refine": 2, "remask": 0.20, "sb": -0.15, "inside": 0.28, "outside": 0.43},
    {"name": "8p2_sbm15",         "rounds": 8,  "refine": 2, "remask": 0.20, "sb": -0.15, "inside": 0.28, "outside": 0.43},
    {"name": "8p2_sbm15_warm",    "rounds": 8,  "refine": 2, "remask": 0.20, "sb": -0.15, "inside": 0.31, "outside": 0.46},
    {"name": "12p2_sbm15",        "rounds": 12, "refine": 2, "remask": 0.20, "sb": -0.15, "inside": 0.28, "outside": 0.43},
]


def gpu2_temp_c() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "2", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def thermal_guard(hi: int = 78, lo: int = 68):
    t = gpu2_temp_c()
    if t >= hi:
        print(f"[thermal_guard] GPU 2 at {t}C >= {hi}C, pausing until <= {lo}C...", flush=True)
        while gpu2_temp_c() > lo:
            time.sleep(15)
        print(f"[thermal_guard] Resumed at {gpu2_temp_c()}C", flush=True)


def run_part_a_val_v3(v23):
    print("=== Part A: val_v3 (294 enzymes) x 7 decoding schedules ===", flush=True)
    t0 = time.monotonic()
    rows = [json.loads(l) for l in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = torch.triu_indices(10, 10, offset=1, device=DEVICE)

    # Pre-encode all 294 val_v3 structures once (static encoder!)
    encoded_cases = []
    enc_times_ms = []
    with torch.inference_mode():
        for idx, r in enumerate(rows):
            rec = load_record(V3_ROOT / r["npz_relpath"])
            feat = structure_to_feature_dict(rec, DEVICE)
            native = feat["S"]
            tcl = r["target_chain_labels"]
            score_mask = feat["mask"].bool() & torch.isin(feat["chain_labels"], torch.tensor(tcl, dtype=torch.long, device=DEVICE))
            score_mask = score_mask & (native >= 0) & (native < 20)
            pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < native.shape[1] and bool(score_mask[0, int(p)])]
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            enc = v23.encode(feat)
            torch.cuda.synchronize()
            enc_times_ms.append((time.perf_counter() - te0) * 1000.0)
            encoded_cases.append({
                "idx": idx,
                "key": r["key"],
                "subset": r["val_subset"],
                "modality": r.get("modality", "unknown"),
                "enc": tuple(x.cpu() if torch.is_tensor(x) else x for x in enc),
                "mask": feat["mask"].cpu(),
                "design": (feat["mask"].bool() & feat["chain_mask"].bool()).cpu(),
                "native": native.cpu(),
                "chain_m": score_mask[0].cpu(),
                "pocket_p": torch.tensor(pos, dtype=torch.long),
            })
    enc_mean_ms = mean(enc_times_ms[3:])  # skip warmup
    print(f"Encoded 294 val_v3 structures in {time.monotonic()-t0:.1f}s (encode mean={enc_mean_ms:.2f} ms)", flush=True)

    results = {}
    with torch.inference_mode():
        for sch in SCHEDULES:
            sname = sch["name"]
            per_struct = []
            samp_ms = []
            for item in encoded_cases:
                enc = tuple(x.to(DEVICE) if torch.is_tensor(x) else x for x in item["enc"])
                mask = item["mask"].to(DEVICE)
                design = item["design"].to(DEVICE)
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                pred = v23.sample_v2(
                    enc, mask, design,
                    samples=10,
                    inside=sch["inside"],
                    outside=sch["outside"],
                    rounds=sch["rounds"],
                    refine_rounds=sch["refine"],
                    remask_frac=sch["remask"],
                    shell_bonus=sch["sb"],
                    seed=item["idx"],
                )
                torch.cuda.synchronize()
                samp_ms.append((time.perf_counter() - ts0) * 1000.0)
                m = val_metrics(pred, item["native"].to(DEVICE), item["chain_m"].to(DEVICE), item["pocket_p"].to(DEVICE), pairs)
                per_struct.append({**m, "subset": item["subset"], "modality": item["modality"]})

            def agg(rs):
                ks = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
                return {
                    "n": len(rs),
                    "mean": {k: round(mean(x[k] for x in rs), 5) for k in ks},
                    "median": {k: round(median(x[k] for x in rs), 5) for k in ks},
                }

            in_rs = [x for x in per_struct if x["subset"] == "val_v3_in_family"]
            nov_rs = [x for x in per_struct if x["subset"] == "val_v3_novel_fam"]
            by_mod = defaultdict(list)
            for x in per_struct:
                by_mod[x["modality"]].append(x)

            samp_mean_ms = mean(samp_ms[3:])
            total_mean_ms = enc_mean_ms + samp_mean_ms
            results[sname] = {
                "config": sch,
                "timing_ms": {
                    "encode_mean": round(enc_mean_ms, 2),
                    "sample_mean": round(samp_mean_ms, 2),
                    "total_mean": round(total_mean_ms, 2),
                },
                "overall": agg(per_struct),
                "in_family": agg(in_rs),
                "novel_fam": agg(nov_rs),
                "by_modality": {k: agg(v) for k, v in sorted(by_mod.items())},
            }
            ov = results[sname]["overall"]["mean"]
            in_m = results[sname]["in_family"]["mean"]["pocket_recovery"]
            nv_m = results[sname]["novel_fam"]["mean"]["pocket_recovery"]
            print(
                f"  {sname:18s} | pkt={ov['pocket_recovery']*100:5.2f}% chn={ov['chain_recovery']*100:5.2f}% "
                f"pdiv={ov['pocket_diversity']*100:5.2f}% cdiv={ov['chain_diversity']*100:5.2f}% | "
                f"in={in_m*100:5.2f}% nov={nv_m*100:5.2f}% | {total_mean_ms:5.1f} ms",
                flush=True,
            )

    (OUT_DIR / "part_a_val_v3_schedules.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def run_part_b_esmfold_109(v23):
    print("\n=== Part B: 109-Enzyme ESMFold for 8p2_sbm15 (0.28/0.43) vs archived 3p1 & Official AR ===", flush=True)
    t0 = time.monotonic()
    ds_meta = json.loads((PLANA_DIR / "dataset.json").read_text(encoding="utf-8"))
    enzyme_combined = PLANA_DIR / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = PLANA_DIR / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = PLANA_DIR / ds_meta["partitions"]["validation"]["targets"]

    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, SHARD_ROOT)
    val_keys = [row["key"] for row in manifest_entries(val_panel)]
    cases = load_validation(val_panel, enzyme_combined, store, entries)

    jsonl_path = OUT_DIR / "esmfold_109_8p2_sbm15.per_case.jsonl"
    done_by_key = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_key[rec["key"]] = rec
        print(f"Resuming ESMFold: {len(done_by_key)} already done", flush=True)

    case_bank = []
    for i, case in enumerate(cases):
        cm = case.chain_mask[0]
        pos_idx = torch.nonzero(cm.bool(), as_tuple=False).flatten()
        L = int(pos_idx.numel())
        if L > 550:
            continue
        pos_list = pos_idx.tolist()
        g2l = {gp: li for li, gp in enumerate(pos_list)}
        local_pocket = [g2l[int(p)] for p in case.pocket_positions.tolist() if int(p) in g2l]
        wt_tok = case.features["S"][0, pos_idx].numpy()
        native_ca = case.features["X"][0, pos_idx, 1, :].numpy().astype(np.float32)
        case_bank.append({
            "orig_idx": i,
            "key": val_keys[i],
            "length": L,
            "wt_seq": tokens_to_sequence(wt_tok),
            "native_ca": native_ca,
            "local_pocket": local_pocket,
            "pos_idx": pos_idx,
            "case": case,
            "seqs": [],
        })

    pending = [r for r in case_bank if r["key"] not in done_by_key]
    if pending:
        with torch.inference_mode():
            for rec in pending:
                feat = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in rec["case"].features.items()}
                enc = v23.encode(feat)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                tok = v23.sample_v2(
                    enc, feat["mask"], design,
                    samples=10, inside=0.28, outside=0.43,
                    rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
                    seed=1000 + rec["orig_idx"],
                )
                sub = tok[:2, rec["pos_idx"].to(DEVICE)].cpu().numpy()
                rec["seqs"] = [tokens_to_sequence(row) for row in sub]
        for r in case_bank:
            r.pop("case", None)
            r.pop("pos_idx", None)

    del v23
    torch.cuda.empty_cache()

    if pending:
        tf0 = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(str(ESMFOLD_DIR), local_files_only=True)
        esmfold = EsmForProteinFolding.from_pretrained(str(ESMFOLD_DIR), local_files_only=True, low_cpu_mem_usage=True)
        esmfold.esm = esmfold.esm.half()
        esmfold.trunk.set_chunk_size(64)
        esmfold = esmfold.to(DEVICE).eval()
        print(f"Loaded ESMFold in {time.monotonic()-tf0:.1f}s; folding {len(pending)} enzymes (218 structures)...", flush=True)

        with jsonl_path.open("a", encoding="utf-8") as fout:
            for idx_p, rec in enumerate(pending, start=1):
                thermal_guard(78, 68)
                t_c = time.monotonic()
                cand_scores = []
                for seq in rec["seqs"]:
                    pred_ca, plddt = fold_sequence(esmfold, tokenizer, seq, DEVICE, base_chunk_size=64)
                    cand_scores.append(
                        score_fold_vs_native(
                            pred_ca, plddt, rec["native_ca"], seq, rec["wt_seq"], rec["local_pocket"]
                        )
                    )
                m_keys = list(cand_scores[0].keys())
                out_row = {
                    "key": rec["key"],
                    "orig_idx": rec["orig_idx"],
                    "length": rec["length"],
                    "pocket_size": len(rec["local_pocket"]),
                    "models": {
                        "v2_3_8p2_sbm15": {
                            "samples": cand_scores,
                            "mean": {k: float(mean(c[k] for c in cand_scores)) for k in m_keys},
                        }
                    },
                }
                fout.write(json.dumps(out_row) + "\n")
                fout.flush()
                done_by_key[rec["key"]] = out_row
                if idx_p == 1 or idx_p % 15 == 0 or idx_p == len(pending):
                    m = out_row["models"]["v2_3_8p2_sbm15"]["mean"]
                    print(
                        f"  [{idx_p}/{len(pending)}] {rec['key']} (L={rec['length']}): "
                        f"scTM={m['scTM']:.3f} scRMSD={m['scRMSD']:.2f} ({time.monotonic()-t_c:.1f}s, T={gpu2_temp_c()}C)",
                        flush=True,
                    )

    # Merge with archived V2.3 (3+1, sb=0) & Official AR
    prev_by_key = {}
    if PREV_ESMFOLD_JSONL.exists():
        for line in PREV_ESMFOLD_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pr = json.loads(line)
                prev_by_key[pr["key"]] = pr["models"]

    merged = []
    for rec in case_bank:
        k = rec["key"]
        if k not in done_by_key:
            continue
        md = dict(done_by_key[k]["models"])
        if k in prev_by_key:
            md.update(prev_by_key[k])
        merged.append({"key": k, "length": rec["length"], "models": md})

    model_order = [m for m in ["v2_3_200k", "v2_3_8p2_sbm15", "official_ligandmpnn_ar"] if m in merged[0]["models"]]
    summary = aggregate_report(merged, model_order, "v2_3_200k")
    report = {
        "n_enzymes": len(merged),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "baseline_for_deltas": "v2_3_200k",
        "summary": summary,
    }
    out_sum = OUT_DIR / "part_b_esmfold_109_comparison.json"
    out_sum.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Part B ESMFold comparison to {out_sum}", flush=True)
    for m in model_order:
        s = summary[m]
        print(
            f"  {m:24s} | scTM={s['scTM']['mean']:.4f} scRMSD={s['scRMSD']['mean']:.3f} "
            f"pLDDT={s['pLDDT']['mean']:.2f} scRMSD<=2A={s['pass_scRMSD_2A']['mean']*100:.2f}% "
            f"pkt<=2A={s['pass_pocket_2A']['mean']*100:.2f}% strict={s['pass_all_strict']['mean']*100:.2f}%",
            flush=True,
        )


def main():
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    v23 = build_from_protocol(proto).to(DEVICE).eval()
    v23.load_state_dict(torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True))
    v23.eval()

    run_part_a_val_v3(v23)
    run_part_b_esmfold_109(v23)
    print("\n=== Exp 0 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
