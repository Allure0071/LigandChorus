#!/usr/bin/env python3
"""Fair Same-Card RTX 5090 Speed & BF16 Parity Benchmark on test140 (140 structures x 10 seqs).

Measures V3 Stage 1 (192d x 6L) and V3 Stage 2 (192d x 6L + 48-atom CatalyticShellAdapter)
under the exact same formal_inputs_140 protocol as bench_5090_fair_and_valv3.py
(Official LigandMPNN AR baseline on same RTX 5090: mean = 663.56 ms, median = 575.09 ms).

All outputs strictly under /data_raid2/yxhuang/v3_two_stage_20261204/step1_boltz2_bf16_eval/.
Strictly NEVER touches sealed EnzBench-Blind!
"""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

THIS_DIR = Path("/data_raid2/yxhuang/v3_two_stage_20261204")
REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
sys.path[:0] = [str(THIS_DIR), str(REPO_V23)]

from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from train_v3_stage1_base import DEVICE, ENCODER_WEIGHTS, build_v3_stage1_model
from train_v3_stage2_enzyme import STAGE1_CKPT
from v3_stage2_model import build_v3_stage2_from_stage1, encode_stage2, extract_48_ligand_context

F140_DIR = Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140")
STAGE1_CALFIX_REP = THIS_DIR / "stage1_general_base_192d6L/stage1_8p2_calfix_report.json"
STAGE2_DIR = THIS_DIR / "stage2_enzyme_spec_192d6L"
STAGE2_CKPT = STAGE2_DIR / "stage2_last.pt"
STAGE2_REP = STAGE2_DIR / "stage2_final_report.json"
OUT_PATH = THIS_DIR / "step1_boltz2_bf16_eval/v3_test140_speed_report.json"

AR_TEST140_MEAN_MS = 663.56
AR_TEST140_MEDIAN_MS = 575.09
SAMPLES = 10


def summarize_test140_scores(scored_cases: dict) -> dict:
    enz_pkts, enz_chns, non_pkts, non_chns = [], [], [], []
    fam_non = defaultdict(list)
    for item in scored_cases.values():
        m = item["metrics"]
        if item["group"] == "enzyme":
            enz_pkts.append(m["pocket_recovery"])
            enz_chns.append(m["chain_recovery"])
        else:
            non_pkts.append(m["pocket_recovery"])
            non_chns.append(m["chain_recovery"])
            fam_non[item["family"]].append(m["pocket_recovery"])
    return {
        "enzyme_80_pocket_median_pct": round(statistics.median(enz_pkts) * 100, 2),
        "enzyme_80_pocket_mean_pct": round(statistics.mean(enz_pkts) * 100, 2),
        "enzyme_80_chain_mean_pct": round(statistics.mean(enz_chns) * 100, 2),
        "nonenzyme_60_pocket_median_pct": round(statistics.median(non_pkts) * 100, 2),
        "nonenzyme_60_family_macro_pct": round(statistics.mean(statistics.mean(v) for v in fam_non.values()) * 100, 2),
        "nonenzyme_60_chain_mean_pct": round(statistics.mean(non_chns) * 100, 2),
    }


@torch.inference_mode()
def main():
    t_all = time.monotonic()
    s1_cal = json.loads(STAGE1_CALFIX_REP.read_text(encoding="utf-8"))["calibration_8p2_calfix"]["selected"]
    s2_rep = json.loads(STAGE2_REP.read_text(encoding="utf-8"))
    s1_t8 = (float(s1_cal["inside"]), float(s1_cal["outside"]))
    s1_t3 = (0.28, 0.38)
    s2_t8 = (float(s2_rep["calibration"]["mode_8p2"]["inside"]), float(s2_rep["calibration"]["mode_8p2"]["outside"]))
    s2_t3 = (float(s2_rep["calibration"]["mode_3p1"]["inside"]), float(s2_rep["calibration"]["mode_3p1"]["outside"]))

    panel_rows = [json.loads(l) for l in (F140_DIR / "common_panel.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    refs = {}
    for grp, fn in [("enzyme", "scoring_references_enzyme.jsonl"), ("nonenzyme", "scoring_references_nonenzyme.jsonl")]:
        refs[grp] = {r["key"]: r for r in (json.loads(l) for l in (F140_DIR / fn).read_text(encoding="utf-8-sig").splitlines() if l.strip())}

    pre = []
    for i, row in enumerate(panel_rows):
        cdir = F140_DIR / "cases" / row["key"]
        rec = load_record(cdir / "e18_input.npz")
        mapping = json.loads((cdir / "alignment.json").read_text(encoding="utf-8"))
        cl = mapping["input_chain_order"].index(mapping["target_chain"])
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        ch_idx = (feat["chain_labels"][0] == cl).nonzero().flatten()
        Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32, device=DEVICE)
        Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long, device=DEVICE)
        if "Y_m" in rec:
            ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32, device=DEVICE) > 0.5
            Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
        pre.append((i, row, feat, ch_idx, Y_g, Yt_g, refs[row["test_group"]][row["key"]]))

    print(f"[test140] Loaded {len(pre)} structures on GPU 2 (RTX 5090).", flush=True)
    results = {
        "panel": "formal_inputs_140 (80 enzymes + 60 non-enzymes, 10 seqs/structure)",
        "ar_baseline_ms": {"mean_ms": AR_TEST140_MEAN_MS, "median_ms": AR_TEST140_MEDIAN_MS},
        "v3_stage1": {},
        "v3_stage2": {},
    }

    # --- V3 Stage 1 ---
    s1 = build_v3_stage1_model(DEVICE, ENCODER_WEIGHTS, enc_dim=128, hidden_dim=192, num_decoder_layers=6, use_vcb=True, use_edge_update=True, decoder_dropout=0.0)
    s1.load_state_dict(torch.load(STAGE1_CKPT, map_location="cpu", weights_only=True), strict=True)
    s1.eval()

    s1_configs = [
        ("fp32_3p1", False, 3, 1, 0.0, s1_t3),
        ("bf16_3p1", True, 3, 1, 0.0, s1_t3),
        ("fp32_8p2", False, 8, 2, -0.15, s1_t8),
        ("bf16_8p2", True, 8, 2, -0.15, s1_t8),
    ]
    print("\n=== V3 Stage 1 (192d x 6L, 0 enzymes) on test140 ===", flush=True)
    for name, use_bf16, rds, ref, sb, (ti, to) in s1_configs:
        for _, _, feat, _, _, _, _ in pre[:3]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                enc = s1.encode(feat)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                _ = s1.sample_v2(enc, feat["mask"], design, samples=SAMPLES, inside=ti, outside=to, rounds=rds, refine_rounds=ref, remask_frac=0.20, shell_bonus=sb, seed=0)
        torch.cuda.synchronize()

        ms_list = []
        for idx, row, feat, ch_idx, _, _, _ in pre:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                enc = s1.encode(feat)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                _ = s1.sample_v2(enc, feat["mask"], design, samples=SAMPLES, inside=ti, outside=to, rounds=rds, refine_rounds=ref, remask_frac=0.20, shell_bonus=sb, seed=idx)
            torch.cuda.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0)

        m_ms = round(statistics.mean(ms_list), 2)
        med_ms = round(statistics.median(ms_list), 2)
        p95_ms = round(float(np.percentile(ms_list, 95)), 2)
        sp = round(AR_TEST140_MEAN_MS / m_ms, 2)
        results["v3_stage1"][name] = {
            "mean_ms": m_ms, "median_ms": med_ms, "p95_ms": p95_ms, "speedup_vs_ar_663_56ms": sp,
        }
        print(f"  S1 {name:10s} | mean={m_ms:6.2f} ms | median={med_ms:6.2f} ms | p95={p95_ms:6.2f} ms | speedup={sp:5.2f}x", flush=True)

    del s1
    torch.cuda.empty_cache()

    # --- V3 Stage 2 ---
    s2, adapter = build_v3_stage2_from_stage1(DEVICE, ENCODER_WEIGHTS, STAGE1_CKPT, hidden_dim=192, num_decoder_layers=6)
    ck = torch.load(STAGE2_CKPT, map_location="cpu", weights_only=True)
    s2.load_state_dict(ck["model"], strict=True)
    adapter.load_state_dict(ck["adapter"], strict=True)
    s2.eval()
    adapter.eval()

    s2_configs = [
        ("fp32_3p1", False, 3, 1, 0.0, s2_t3, True),
        ("bf16_3p1", True, 3, 1, 0.0, s2_t3, True),
        ("bf16_5p1", True, 5, 1, -0.15, s2_t8, True),
        ("fp32_8p2", False, 8, 2, -0.15, s2_t8, True),
        ("bf16_8p2", True, 8, 2, -0.15, s2_t8, True),
    ]
    print("\n=== V3 Stage 2 (192d x 6L + 48-atom CatalyticShellAdapter) on test140 ===", flush=True)
    for name, use_bf16, rds, ref, sb, (ti, to), do_score in s2_configs:
        for _, _, feat, _, Y_g, Yt_g, _ in pre[:3]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
                enc = encode_stage2(s2, adapter, s2.encode_static(feat), feat["X"], ctx48)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                _ = s2.sample_v2(enc, feat["mask"], design, samples=SAMPLES, inside=ti, outside=to, rounds=rds, refine_rounds=ref, remask_frac=0.20, shell_bonus=sb, seed=0)
        torch.cuda.synchronize()

        ms_list = []
        scored = {}
        for idx, row, feat, ch_idx, Y_g, Yt_g, ref_obj in pre:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
                enc = encode_stage2(s2, adapter, s2.encode_static(feat), feat["X"], ctx48)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                tok_gpu = s2.sample_v2(enc, feat["mask"], design, samples=SAMPLES, inside=ti, outside=to, rounds=rds, refine_rounds=ref, remask_frac=0.20, shell_bonus=sb, seed=idx)
            torch.cuda.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0)

            if do_score:
                tok = tok_gpu[:, ch_idx].cpu().numpy()
                seqs = ["".join(AA[int(t)] if 0 <= int(t) < 20 else "A" for t in s) for s in tok]
                key = row["key"]
                vals = score_panel({key: ref_obj}, {name: {key: {"key": key, "residue_ids": ref_obj["residue_ids"], "sequences": seqs}}}, SAMPLES)["cases"][0]["models"][name]
                scored[key] = {"group": row["test_group"], "family": row["family_id"], "metrics": vals}

        m_ms = round(statistics.mean(ms_list), 2)
        med_ms = round(statistics.median(ms_list), 2)
        p95_ms = round(float(np.percentile(ms_list, 95)), 2)
        sp = round(AR_TEST140_MEAN_MS / m_ms, 2)
        entry = {
            "mean_ms": m_ms, "median_ms": med_ms, "p95_ms": p95_ms, "speedup_vs_ar_663_56ms": sp,
        }
        if do_score:
            entry["accuracy"] = summarize_test140_scores(scored)
            acc = entry["accuracy"]
            acc_str = f" | enz80={acc['enzyme_80_pocket_median_pct']:.2f}%/{acc['enzyme_80_pocket_mean_pct']:.2f}% nonenz60={acc['nonenzyme_60_pocket_median_pct']:.2f}%/{acc['nonenzyme_60_family_macro_pct']:.2f}%"
        else:
            acc_str = ""
        results["v3_stage2"][name] = entry
        print(f"  S2 {name:10s} | mean={m_ms:6.2f} ms | median={med_ms:6.2f} ms | p95={p95_ms:6.2f} ms | speedup={sp:5.2f}x{acc_str}", flush=True)

    results["elapsed_s"] = round(time.monotonic() - t_all, 1)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE test140 benchmark ({results['elapsed_s']}s) -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
