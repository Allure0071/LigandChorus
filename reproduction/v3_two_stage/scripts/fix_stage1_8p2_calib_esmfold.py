#!/usr/bin/env python3
"""Fix Stage 1 8+2 (sb=-0.15) calibration with expanded lower outside-T grid + re-evaluate EnzBench-Dev & 109-enzyme ESMFold.

Why: Original Stage-1 calibration grid stopped at outside=0.38, where 8+2 hit cdiv=24.13% (+3.77 pp hotter than AR 20.36%, feasible=0),
over-heating outer scaffold residues and hurting ESMFold scRMSD<=2A / strict pass rates despite superior mean scTM/scRMSD/pLDDT.
"""

import json
from pathlib import Path
import sys
import time
from collections import defaultdict
from statistics import mean

import numpy as np
import torch
from transformers import AutoTokenizer, EsmForProteinFolding

sys.path[:0] = ["/data_raid2/yxhuang/v3_two_stage_20261204"]

from train_v3_stage1_base import (
    AR_REF_CHN_DIV,
    AR_REF_PKT_DIV,
    DEVICE,
    ENCODER_WEIGHTS,
    ESMFOLD_DIR,
    PREV_ESMFOLD_8P2W,
    PREV_ESMFOLD_AR_V23,
    aggregate_report,
    build_v3_stage1_model,
    eval_panel,
    evaluate_enzbench_dev,
    fold_sequence,
    gpu2_temp_c,
    load_val128_cases,
    precompute_val_static,
    score_fold_vs_native,
    sha256_file,
    thermal_guard,
    tokens_to_sequence,
)

OUT_DIR = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage1_general_base_192d6L")
CKPT_PATH = OUT_DIR / "stage1_last.pt"
EXPECTED_CKPT_SHA = "363f26b7bda9adf72fcb68ddabfdeb1230cd03a37c23d9933adceaa9c389ab74"


def main():
    t0 = time.monotonic()
    sha = sha256_file(CKPT_PATH)
    assert sha == EXPECTED_CKPT_SHA, f"Stage1 SHA mismatch: {sha}"
    print(f"=== Stage 1 8+2 Calib-Fix & ESMFold | ckpt={CKPT_PATH.name} sha={sha[:12]} ===", flush=True)

    model = build_v3_stage1_model(
        DEVICE, ENCODER_WEIGHTS,
        enc_dim=128, hidden_dim=192, num_decoder_layers=6,
        use_vcb=True, use_edge_update=True, decoder_dropout=0.0,
    )
    sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    val128_cases, val128_keys = load_val128_cases(smoke=False)
    val128_pre = precompute_val_static(model, val128_cases, is_val128=True)

    print("\n--- Step 1: Expanded 8+2 (sb=-0.15) calibration grid on val128 ---", flush=True)
    t_ins = [0.20, 0.22, 0.24, 0.26]
    t_outs = [0.26, 0.28, 0.30, 0.32, 0.34, 0.36]
    cands = []
    for ti in t_ins:
        for to in t_outs:
            r = eval_panel(model, val128_pre, inside=ti, outside=to, rounds=8, refine=2, sb=-0.15, with_loo=False)
            pg = abs(r["mean"]["pocket_diversity"] - AR_REF_PKT_DIV) * 100.0
            cg = abs(r["mean"]["chain_diversity"] - AR_REF_CHN_DIV) * 100.0
            mg = max(pg, cg)
            c = {
                "inside": ti, "outside": to,
                "pkt_mean": r["mean"]["pocket_recovery"],
                "pkt_med": r["median"]["pocket_recovery"],
                "chn_mean": r["mean"]["chain_recovery"],
                "pkt_div": r["mean"]["pocket_diversity"],
                "chn_div": r["mean"]["chain_diversity"],
                "max_gap_pp": round(mg, 3),
                "within_one_pp": mg <= 1.0,
            }
            cands.append(c)
            if mg <= 1.5:
                print(
                    f"  T={ti:.2f}/{to:.2f} | pkt={c['pkt_mean']*100:.2f}% chn={c['chn_mean']*100:.2f}% "
                    f"pdiv={c['pkt_div']*100:.2f}% cdiv={c['chn_div']*100:.2f}% max_gap={mg:.2f}pp",
                    flush=True,
                )

    feasible = [c for c in cands if c["within_one_pp"]]
    best = max(feasible, key=lambda x: x["pkt_mean"]) if feasible else min(cands, key=lambda x: x["max_gap_pp"])
    print(
        f"  >>> SELECTED 8+2: T={best['inside']}/{best['outside']} pkt={best['pkt_mean']*100:.2f}% "
        f"chn={best['chn_mean']*100:.2f}% pdiv={best['pkt_div']*100:.2f}% cdiv={best['chn_div']*100:.2f}% "
        f"max_gap={best['max_gap_pp']:.2f}pp (feasible={len(feasible)})",
        flush=True,
    )

    print("\n--- Step 2: Re-evaluate EnzBench-Dev at TRUE diversity-matched 8+2 ---", flush=True)
    dev_8p2 = evaluate_enzbench_dev(model, inside=best["inside"], outside=best["outside"], rounds=8, refine=2, sb=-0.15)
    e81, p12, n60 = dev_8p2["enzyme_dev_all81"], dev_8p2["enzyme_dev_post_lmpnn_12"], dev_8p2["nonenzyme_60"]
    print(
        f"  Stage1 [8+2 calfix] | 81-enz pkt={e81['median']['pocket_recovery']*100:.2f}%/{e81['mean']['pocket_recovery']*100:.2f}% "
        f"chn={e81['mean']['chain_recovery']*100:.2f}% pdiv={e81['mean']['pocket_diversity']*100:.2f}% cdiv={e81['mean']['chain_diversity']*100:.2f}% "
        f"| post12={p12['median']['pocket_recovery']*100:.2f}%/{p12['mean']['pocket_recovery']*100:.2f}% "
        f"| nonenz60={n60['median']['pocket_recovery']*100:.2f}%/{n60['pocket_macro_7fam_med']*100:.2f}%",
        flush=True,
    )

    print(f"\n--- Step 3: 109-Enzyme ESMFold at T={best['inside']}/{best['outside']} (8+2, sb=-0.15) ---", flush=True)
    case_bank = []
    for i, case in enumerate(val128_cases):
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
        case_bank.append({"orig_idx": i, "key": val128_keys[i], "length": L, "wt_seq": tokens_to_sequence(wt_tok), "native_ca": native_ca, "local_pocket": local_pocket, "pos_idx": pos_idx, "case": case, "seqs": []})

    with torch.inference_mode():
        for rec in case_bank:
            feat = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in rec["case"].features.items()}
            enc = model.encode(feat)
            design = feat["mask"].bool() & feat["chain_mask"].bool()
            tok = model.sample_v2(enc, feat["mask"], design, samples=10, inside=best["inside"], outside=best["outside"], rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, seed=1000 + rec["orig_idx"])
            sub = tok[:2, rec["pos_idx"].to(DEVICE)].cpu().numpy()
            rec["seqs"] = [tokens_to_sequence(row) for row in sub]
    for r in case_bank:
        r.pop("case", None)
        r.pop("pos_idx", None)

    model.cpu()
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(str(ESMFOLD_DIR), local_files_only=True)
    esmfold = EsmForProteinFolding.from_pretrained(str(ESMFOLD_DIR), local_files_only=True, low_cpu_mem_usage=True)
    esmfold.esm = esmfold.esm.half()
    esmfold.trunk.set_chunk_size(64)
    esmfold = esmfold.to(DEVICE).eval()

    jsonl_path = OUT_DIR / "esmfold_109_stage1_8p2_calfix.per_case.jsonl"
    done_by_key = {}
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for idx_p, rec in enumerate(case_bank, start=1):
            thermal_guard(78, 68)
            cand_scores = []
            for seq in rec["seqs"]:
                pred_ca, plddt = fold_sequence(esmfold, tokenizer, seq, DEVICE, base_chunk_size=64)
                cand_scores.append(score_fold_vs_native(pred_ca, plddt, rec["native_ca"], seq, rec["wt_seq"], rec["local_pocket"]))
            m_keys = list(cand_scores[0].keys())
            out_row = {
                "key": rec["key"], "orig_idx": rec["orig_idx"], "length": rec["length"], "pocket_size": len(rec["local_pocket"]),
                "models": {"v3_stage1_base_8p2_calfix": {"samples": cand_scores, "mean": {k: float(mean(c[k] for c in cand_scores)) for k in m_keys}}},
            }
            fout.write(json.dumps(out_row) + "\n")
            fout.flush()
            done_by_key[rec["key"]] = out_row
            if idx_p == 1 or idx_p % 25 == 0 or idx_p == len(case_bank):
                m = out_row["models"]["v3_stage1_base_8p2_calfix"]["mean"]
                print(f"  [ESMFold {idx_p}/{len(case_bank)}] {rec['key']} scTM={m['scTM']:.3f} scRMSD={m['scRMSD']:.2f} T={gpu2_temp_c()}C", flush=True)

    prev_map = defaultdict(dict)
    for src in (PREV_ESMFOLD_AR_V23, PREV_ESMFOLD_8P2W, OUT_DIR / "esmfold_109_stage1_8p2.per_case.jsonl"):
        if src.exists():
            for ln in src.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    pr = json.loads(ln)
                    prev_map[pr["key"]].update(pr["models"])

    merged = []
    for rec in case_bank:
        k = rec["key"]
        md = dict(done_by_key[k]["models"])
        md.update(prev_map.get(k, {}))
        merged.append({"key": k, "length": rec["length"], "models": md})

    order = [m for m in ["v2_3_200k", "v2_3_8p2_sbm15_warm", "v3_stage1_base_8p2", "v3_stage1_base_8p2_calfix", "official_ligandmpnn_ar"] if m in merged[0]["models"]]
    summary = aggregate_report(merged, order, "official_ligandmpnn_ar")
    print("\n=== 109-Enzyme ESMFold Summary (Cal-Fixed Stage 1) ===", flush=True)
    for m in order:
        s = summary[m]
        print(
            f"  {m:26s} | scTM={s['scTM']['mean']:.4f} scRMSD={s['scRMSD']['mean']:.3f} "
            f"pLDDT={s['pLDDT']['mean']:.2f} scRMSD<=2A={s['pass_scRMSD_2A']['mean']*100:.2f}% "
            f"pkt<=2A={s['pass_pocket_2A']['mean']*100:.2f}% strict={s['pass_all_strict']['mean']*100:.2f}%",
            flush=True,
        )

    rep = {
        "ckpt": str(CKPT_PATH),
        "ckpt_sha256": sha,
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "calibration_8p2_calfix": {"selected": best, "n_feasible": len(feasible), "all": cands},
        "enzbench_dev_8p2_calfix": dev_8p2,
        "esmfold_109": {"n_enzymes": len(merged), "order": order, "summary": summary},
    }
    rep_path = OUT_DIR / "stage1_8p2_calfix_report.json"
    rep_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== DONE ({rep['elapsed_min']} min) -> {rep_path} ===", flush=True)


if __name__ == "__main__":
    main()
