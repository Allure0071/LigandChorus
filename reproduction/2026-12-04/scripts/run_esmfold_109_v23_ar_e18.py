#!/usr/bin/env python3
"""Independent 109-Enzyme ESMFold 3D Refolding for V2.3-200k, Official LigandMPNN (AR), and E18.

Uses the EXACT same 109 validation enzymes (<=550 aa, fold-k=2, seed=1000) and
score_fold_vs_native() metrics as r4_esmfold_armB_qmdpo_vs_base, then merges
the archived V2.2-Base / Arm B / Q3 QM-DPO per-case results for a unified
6-model apples-to-apples comparison!
"""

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

from ligandchorus.model import build_model as build_e18_model
from ligandchorus.records import RecordStore, manifest_entries, targeted_training_entries
from ligandchorus.rl_rewards import tokens_to_sequence
from ligandchorus.sampling import sample as sample_e18
from ligandchorus.validation import load_validation
from reproduction.enzyarena_rl.eval_esmfold_refold import (
    aggregate_report,
    fold_sequence,
    score_fold_vs_native,
)
from reproduction.v2_enzyme.eval import build_from_protocol

DEVICE = torch.device("cuda:0")
OUT_DIR = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204/esmfold_109_v23_ar_e18")
OUT_DIR.mkdir(parents=True, exist_ok=True)
JSONL_PATH = OUT_DIR / "esmfold_109_v23_ar_e18.per_case.jsonl"
SUMMARY_PATH = OUT_DIR / "esmfold_109_v23_ar_e18_summary.json"

PREV_JSONL = Path("/data_raid2/yxhuang/qm_audit_20261203/R3_R4_d05/r4_esmfold_armB_qmdpo_vs_base/esmfold_summary.per_case.jsonl")
PLANA_DIR = Path("/data_raid2/yxhuang/data_10666/planA")
SHARD_ROOT = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_shards")
ESMFOLD_DIR = Path("/data_raid2/lyzhao/rl_scorers/esmfold_v1")

AR_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt")
E18_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/val_batches/ligandchorus_enzyme_validation_20261127.GvlUGC/best.pt")
V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")

SAMPLES = 10
FOLD_K = 2
MAX_LEN = 550
SEED = 1000


def gpu_temp_c() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()
        # GPU 2 is physical index 2
        idx = 2 if len(out) > 2 else 0
        return int(out[idx].strip())
    except Exception:
        return 0


def thermal_guard(hi: int = 78, lo: int = 68):
    t = gpu_temp_c()
    if t >= hi:
        print(f"[thermal_guard] GPU temp {t}C >= {hi}C, pausing until <= {lo}C...", flush=True)
        while gpu_temp_c() > lo:
            time.sleep(15)
        print(f"[thermal_guard] Resumed at {gpu_temp_c()}C", flush=True)


def main():
    t0 = time.monotonic()
    ds_meta = json.loads((PLANA_DIR / "dataset.json").read_text(encoding="utf-8"))
    enzyme_combined = PLANA_DIR / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = PLANA_DIR / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = PLANA_DIR / ds_meta["partitions"]["validation"]["targets"]

    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, SHARD_ROOT)
    val_keys = [row["key"] for row in manifest_entries(val_panel)]
    cases = load_validation(val_panel, enzyme_combined, store, entries)

    done_by_key = {}
    if JSONL_PATH.exists():
        for line in JSONL_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_key[rec["key"]] = rec
        print(f"Resuming: {len(done_by_key)} enzymes already completed", flush=True)

    case_bank = []
    for i, case in enumerate(cases):
        cm = case.chain_mask[0]
        pos_idx = torch.nonzero(cm.bool(), as_tuple=False).flatten()
        L = int(pos_idx.numel())
        if L > MAX_LEN:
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
            "seqs": {},
        })

    print(f"Loaded {len(case_bank)} target enzymes (<= {MAX_LEN} aa)", flush=True)
    pending = [r for r in case_bank if r["key"] not in done_by_key]

    # Step 1: Sample FOLD_K candidates for each pending enzyme across the 3 new models
    if pending:
        ts = time.monotonic()
        proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))

        # 1a. V2.3-200k (0.28/0.43, 3+1)
        v23 = build_from_protocol(proto).to(DEVICE).eval()
        v23.load_state_dict(torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True))
        v23.eval()
        with torch.inference_mode():
            for rec in pending:
                feat = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in rec["case"].features.items()}
                enc = v23.encode(feat)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                tok = v23.sample_v2(
                    enc, feat["mask"], design, samples=SAMPLES,
                    inside=0.28, outside=0.43,
                    rounds=3, refine_rounds=1, remask_frac=0.2, shell_bonus=0.0,
                    seed=SEED + rec["orig_idx"],
                )
                sub = tok[:FOLD_K, rec["pos_idx"].to(DEVICE)].cpu().numpy()
                rec["seqs"]["v2_3_200k"] = [tokens_to_sequence(row) for row in sub]
        del v23
        torch.cuda.empty_cache()

        # 1b. Official LigandMPNN (AR, T=0.1)
        ar = build_e18_model(DEVICE).ligandmpnn.eval()
        ar.load_state_dict(torch.load(AR_WEIGHTS, map_location="cpu", weights_only=True)["model_state_dict"])
        ar.eval()
        with torch.inference_mode():
            for rec in pending:
                feat = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in rec["case"].features.items()}
                native = feat["S"]
                feat["S"] = torch.full_like(native, 20)
                seed_i = SEED + rec["orig_idx"]
                order = torch.randn(
                    (SAMPLES, native.shape[-1]),
                    device=DEVICE,
                    generator=torch.Generator(device=DEVICE).manual_seed(seed_i),
                )
                torch.manual_seed(seed_i)
                tok = ar.sample(dict(feat, randn=order, batch_size=SAMPLES, temperature=0.1))["S"]
                sub = tok[:FOLD_K, rec["pos_idx"].to(DEVICE)].cpu().numpy()
                rec["seqs"]["official_ligandmpnn_ar"] = [tokens_to_sequence(row) for row in sub]
        del ar
        torch.cuda.empty_cache()
        for r in case_bank:
            r.pop("case", None)
            r.pop("pos_idx", None)
        print(f"Sampled {len(pending)} pending enzymes across 2 models (V2.3-200k & Official AR) in {time.monotonic() - ts:.1f}s", flush=True)

        # Step 2: Load ESMFold and fold all pending candidates
        tf0 = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(str(ESMFOLD_DIR), local_files_only=True)
        esmfold = EsmForProteinFolding.from_pretrained(str(ESMFOLD_DIR), local_files_only=True, low_cpu_mem_usage=True)
        esmfold.esm = esmfold.esm.half()
        esmfold.trunk.set_chunk_size(64)
        esmfold = esmfold.to(DEVICE).eval()
        print(f"Loaded ESMFold in {time.monotonic() - tf0:.1f}s", flush=True)

        new_names = ["v2_3_200k", "official_ligandmpnn_ar"]
        with JSONL_PATH.open("a", encoding="utf-8") as fout:
            for idx_p, rec in enumerate(pending, start=1):
                thermal_guard(78, 68)
                t_case = time.monotonic()
                row_models = {}
                for mname in new_names:
                    cand_scores = []
                    for seq in rec["seqs"][mname]:
                        pred_ca, plddt = fold_sequence(esmfold, tokenizer, seq, DEVICE, base_chunk_size=64)
                        cand_scores.append(
                            score_fold_vs_native(
                                pred_ca, plddt, rec["native_ca"], seq, rec["wt_seq"], rec["local_pocket"]
                            )
                        )
                    m_keys = list(cand_scores[0].keys())
                    row_models[mname] = {
                        "samples": cand_scores,
                        "mean": {k: float(mean(c[k] for c in cand_scores)) for k in m_keys},
                    }
                out_row = {
                    "key": rec["key"],
                    "orig_idx": rec["orig_idx"],
                    "length": rec["length"],
                    "pocket_size": len(rec["local_pocket"]),
                    "models": row_models,
                }
                fout.write(json.dumps(out_row) + "\n")
                fout.flush()
                done_by_key[rec["key"]] = out_row
                if idx_p == 1 or idx_p % 10 == 0 or idx_p == len(pending):
                    v23_tm = row_models["v2_3_200k"]["mean"]["scTM"]
                    ar_tm = row_models["official_ligandmpnn_ar"]["mean"]["scTM"]
                    print(
                        f"[{idx_p}/{len(pending)}] {rec['key']} (L={rec['length']}): "
                        f"v2_3={v23_tm:.3f} ar={ar_tm:.3f} ({time.monotonic()-t_case:.1f}s, T={gpu_temp_c()}C)",
                        flush=True,
                    )

    # Step 3: Merge with archived V2.2-Base / Arm B / Q3 QM-DPO per-case records
    prev_by_key = {}
    if PREV_JSONL.exists():
        for line in PREV_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pr = json.loads(line)
                prev_by_key[pr["key"]] = pr["models"]

    merged_cases = []
    for rec in case_bank:
        k = rec["key"]
        if k not in done_by_key:
            continue
        m_dict = dict(done_by_key[k]["models"])
        if k in prev_by_key:
            for pm_name, pm_val in prev_by_key[k].items():
                m_dict[pm_name] = pm_val
        merged_cases.append({
            "key": k,
            "length": rec["length"],
            "models": m_dict,
        })

    model_order = [m for m in ["v2_2_base", "v2_3_200k", "official_ligandmpnn_ar", "armB_winner", "q3_qm_dpo"] if m in merged_cases[0]["models"]]
    base_name = "v2_2_base" if "v2_2_base" in model_order else model_order[0]
    summary = aggregate_report(merged_cases, model_order, base_name)

    report = {
        "n_enzymes": len(merged_cases),
        "fold_k": FOLD_K,
        "total_structures_per_model": len(merged_cases) * FOLD_K,
        "max_len": MAX_LEN,
        "seed": SEED,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "baseline_for_deltas": base_name,
        "summary": summary,
    }
    SUMMARY_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved unified 6-model ESMFold summary to {SUMMARY_PATH}", flush=True)
    for m in model_order:
        s = summary[m]
        print(
            f"  {m:24s} | scTM={s['scTM']['mean']:.4f} scRMSD={s['scRMSD']['mean']:.3f} "
            f"pktLoc={s['pocket_RMSD_local']['mean']:.3f} pLDDT={s['pLDDT']['mean']:.2f} "
            f"pkt<=2A={s['pass_pocket_2A']['mean']*100:.2f}% strict={s['pass_all_strict']['mean']*100:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
