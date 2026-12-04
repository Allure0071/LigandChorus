#!/usr/bin/env python3
"""109-Enzyme ESMFold Refolding Worker (100% identical protocol to teammate's exp0b_8p2_warm_verify.py):
  - Same 109 val128 enzymes (L <= 550 aa), fold-k=2 (218 folds/model), exact seeds 1000 + orig_idx,
    exact 8+2 sb=-0.15 T=0.31/0.46 precision schedule!
  - Strictly READ-ONLY on /data_raid2/yxhuang/; writes all outputs to /data_raid2/lyzhao/v23_eval_v2_20261205/esmfold_109/.
  - Resumable per-case JSONL + GPU thermal guard (78C/68C).
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer, EsmForProteinFolding

os.environ["HF_HUB_OFFLINE"] = "1"
REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
WORK_REPO = Path("/data_raid2/yxhuang/work_r1r2_repo")
sys.path[:0] = [str(WORK_REPO), str(REPO_V23)]

from ligandchorus.records import RecordStore, manifest_entries, targeted_training_entries
from ligandchorus.rl_rewards import tokens_to_sequence
from ligandchorus.validation import load_validation
from reproduction.enzyarena_rl.eval_esmfold_refold import aggregate_report, fold_sequence, score_fold_vs_native
from reproduction.v2_enzyme.eval import build_from_protocol

DEVICE = torch.device("cuda:0")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
PLANA_DIR = Path("/data_raid2/yxhuang/data_10666/planA")
SHARD_ROOT = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_shards")
ESMFOLD_DIR = Path("/data_raid2/lyzhao/rl_scorers/esmfold_v1")
OUT_DIR = Path("/data_raid2/lyzhao/v23_eval_v2_20261205/esmfold_109")

CKPT_MAP = {
    "v23_orbqm_dpo": Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/dpo_model/v23_orbqm_dpo_last.pt"),
    "evorl_v2_fixed": Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/evorl_v2_800/last.pt"),
    "m1_soup_a035": Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/m1_soup/soup_a035.pt"),
    "m4_cotrain_alt": Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/m4_cotrain_alt/last.pt"),
    "m5_pareto_spatial": Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/m5_cotrain_pareto_spatial/last.pt"),
    "m6_pcgrad_deep": Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/m6_cotrain_pcgrad/last.pt"),
}

T_IN, T_OUT, ROUNDS, REFINE, REMASK, SB = 0.31, 0.46, 8, 2, 0.20, -0.15


def thermal_guard(gpu_id: int, hi: int = 78, lo: int = 68):
    try:
        t = int(subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip().splitlines()[0].strip())
        if t >= hi:
            print(f"[THERMAL] GPU {gpu_id} at {t}C >= {hi}C, cooling to <= {lo}C...", flush=True)
            while t > lo:
                time.sleep(15)
                t = int(subprocess.check_output(
                    ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                    text=True, timeout=5,
                ).strip().splitlines()[0].strip())
    except Exception:
        pass


def main():
    gpu_id = int(sys.argv[1])
    model_names = sys.argv[2:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    ds_meta = json.loads((PLANA_DIR / "dataset.json").read_text(encoding="utf-8"))
    enzyme_combined = PLANA_DIR / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = PLANA_DIR / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = PLANA_DIR / ds_meta["partitions"]["validation"]["targets"]
    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, SHARD_ROOT)
    val_keys = [row["key"] for row in manifest_entries(val_panel)]
    cases = load_validation(val_panel, enzyme_combined, store, entries)

    # Build 109-enzyme bank once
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
            "orig_idx": i, "key": val_keys[i], "length": L,
            "wt_seq": tokens_to_sequence(wt_tok), "native_ca": native_ca,
            "local_pocket": local_pocket, "pos_idx": pos_idx, "case": case,
        })
    print(f"[ESMFold-109 GPU {gpu_id}] Bank ready: {len(case_bank)} enzymes | models={model_names}", flush=True)

    # Step 1: Sample all pending sequences for assigned models before loading ESMFold (saves VRAM & avoids reload!)
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    seqs_by_model = {}
    done_by_model = {}
    with torch.inference_mode():
        for mname in model_names:
            jp = OUT_DIR / f"esmfold_109_{mname}.per_case.jsonl"
            done = {}
            if jp.is_file():
                for ln in jp.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        r = json.loads(ln)
                        done[r["key"]] = r
            done_by_model[mname] = done
            pending = [r for r in case_bank if r["key"] not in done]
            if not pending:
                seqs_by_model[mname] = {}
                continue
            model = build_from_protocol(proto).to(DEVICE).eval()
            sd = torch.load(CKPT_MAP[mname], map_location="cpu", weights_only=True)
            model.load_state_dict(sd.get("model_state_dict", sd), strict=True)
            m_seqs = {}
            for rec in pending:
                feat = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in rec["case"].features.items()}
                enc = model.encode(feat)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                tok = model.sample_v2(
                    enc, feat["mask"], design,
                    samples=10, inside=T_IN, outside=T_OUT,
                    rounds=ROUNDS, refine_rounds=REFINE, remask_frac=REMASK, shell_bonus=SB,
                    seed=1000 + rec["orig_idx"],
                )
                sub = tok[:2, rec["pos_idx"].to(DEVICE)].cpu().numpy()
                m_seqs[rec["key"]] = [tokens_to_sequence(row) for row in sub]
            seqs_by_model[mname] = m_seqs
            del model
            torch.cuda.empty_cache()
            print(f"  [Sampled] {mname}: {len(m_seqs)} pending enzymes", flush=True)

    for r in case_bank:
        r.pop("case", None)
        r.pop("pos_idx", None)

    # Step 2: Load ESMFold ONCE and fold all pending sequences
    if any(len(v) > 0 for v in seqs_by_model.values()):
        tf0 = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(str(ESMFOLD_DIR), local_files_only=True)
        esmfold = EsmForProteinFolding.from_pretrained(str(ESMFOLD_DIR), local_files_only=True, low_cpu_mem_usage=True)
        esmfold.esm = esmfold.esm.half()
        esmfold.trunk.set_chunk_size(64)
        esmfold = esmfold.to(DEVICE).eval()
        print(f"[ESMFold-109 GPU {gpu_id}] Loaded ESMFold in {time.monotonic()-tf0:.1f}s", flush=True)

        for mname in model_names:
            m_seqs = seqs_by_model[mname]
            if not m_seqs:
                continue
            jp = OUT_DIR / f"esmfold_109_{mname}.per_case.jsonl"
            tm0 = time.monotonic()
            pending = [r for r in case_bank if r["key"] in m_seqs]
            with jp.open("a", encoding="utf-8") as fout:
                for idx_p, rec in enumerate(pending, 1):
                    if idx_p % 15 == 1:
                        thermal_guard(gpu_id, 78, 68)
                    cand_scores = []
                    for seq in m_seqs[rec["key"]]:
                        pred_ca, plddt = fold_sequence(esmfold, tokenizer, seq, DEVICE, base_chunk_size=64)
                        cand_scores.append(score_fold_vs_native(pred_ca, plddt, rec["native_ca"], seq, rec["wt_seq"], rec["local_pocket"]))
                    m_keys = list(cand_scores[0].keys())
                    out_row = {
                        "key": rec["key"], "length": rec["length"],
                        "models": {
                            mname: {
                                "candidates": cand_scores,
                                "mean": {k: float(np.mean([c[k] for c in cand_scores])) for k in m_keys},
                            }
                        },
                    }
                    fout.write(json.dumps(out_row) + "\n")
                    fout.flush()
                    if idx_p == 1 or idx_p % 25 == 0 or idx_p == len(pending):
                        print(f"  [ESMFold GPU {gpu_id} {mname}] {idx_p}/{len(pending)} ({time.monotonic()-tm0:.1f}s)", flush=True)

    # Summarize each assigned model
    for mname in model_names:
        jp = OUT_DIR / f"esmfold_109_{mname}.per_case.jsonl"
        rows = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        agg = aggregate_report(rows, [mname])[mname]
        print(
            f"  [SUMMARY {mname:18s}] scTM={agg['scTM']['mean']:.4f} scRMSD={agg['scRMSD']['mean']:.3f}A "
            f"pktLoc={agg['pocket_rmsd_local']['mean']:.3f}A pLDDT={agg['pLDDT']['mean']:.2f} | "
            f"TM>=.8:{agg['pass_rates']['scTM_ge_0.8']*100:.2f}% RMSD<=2:{agg['pass_rates']['scRMSD_le_2.0']*100:.2f}% "
            f"pkt<=2:{agg['pass_rates']['pocket_rmsd_local_le_2.0']*100:.2f}% strict:{agg['pass_rates']['all_strict']*100:.2f}%",
            flush=True,
        )
    print(f"DONE ESMFold-109 GPU {gpu_id} in {time.monotonic()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
