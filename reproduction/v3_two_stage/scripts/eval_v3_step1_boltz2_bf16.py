#!/usr/bin/env python3
"""Step 1 Post-Stage-2 Evaluation Suite (GPU 2, RTX 5090):
  Part A: Unified True-Holo Boltz-2 3D Co-Folding (n=28 on exact 14 WT-foldable val_v3 enzymes, seed=20261205+idx_k)
          comparing Official LigandMPNN AR vs V3 Stage 1 (8+2) vs V3 Stage 2 (8+2 & 3+1), merged with V2.3 Base & M5!
  Part B: RTX 5090 FP32 vs BF16 Autocast Speed & Parity Benchmark (3+1, 5+1, 8+2) on EnzBench-Dev (141 structures).
  Part C: V3 Stage 2 (3+1) 109-Enzyme Apo ESMFold (n=218) to complete the fast vs precision Pareto frontier.

All outputs strictly under /data_raid2/yxhuang/v3_two_stage_20261204/step1_boltz2_bf16_eval/.
Strictly NEVER touches sealed EnzBench-Blind!
"""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

THIS_DIR = Path("/data_raid2/yxhuang/v3_two_stage_20261204")
REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
POST_DIR = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205")
sys.path[:0] = [str(THIS_DIR), str(REPO_V23), str(POST_DIR)]

from eval_boltz2_holo_scaled import (
    infer_holo_ligand_yaml,
    kabsch_rmsd_tm,
    parse_pdb_ca,
    run_boltz_dir,
    write_boltz_yaml,
)
from ligandchorus._vendor.model_utils import ProteinMPNN
from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from train_v3_stage1_base import (
    DEVICE,
    ENCODER_WEIGHTS,
    ENZBENCH_DIR,
    V3_ROOT,
    VAL_V3_RESOLVED,
    build_v3_stage1_model,
    thermal_guard,
)
from train_v3_stage2_enzyme import (
    STAGE1_CKPT,
    evaluate_esmfold_109_s2,
    load_val128_with_48,
)
from v3_stage2_model import build_v3_stage2_from_stage1, encode_stage2, extract_48_ligand_context

BASE_BOLTZ_AUDIT = POST_DIR / "boltz2_holo_scaled/boltz2_holo_scaled_summary.json"
FUSION_BOLTZ_AUDIT = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/boltz2_holo_all_fusion/boltz2_holo_all_fusion_summary.json")
STAGE1_CALFIX_REP = THIS_DIR / "stage1_general_base_192d6L/stage1_8p2_calfix_report.json"
STAGE2_DIR = THIS_DIR / "stage2_enzyme_spec_192d6L"
STAGE2_CKPT = STAGE2_DIR / "stage2_last.pt"
STAGE2_REP = STAGE2_DIR / "stage2_final_report.json"

OUT_DIR = THIS_DIR / "step1_boltz2_bf16_eval"


def sample_official_ar(ar_model, feat, *, samples=2, temp=0.10, seed=0):
    torch.manual_seed(seed)
    f = dict(feat)
    f["batch_size"] = samples
    f["temperature"] = temp
    f["randn"] = torch.randn([samples, feat["S"].shape[1]], device=DEVICE)
    out = ar_model.sample(f)
    return out["S"]  # [samples, L]


def load_official_ar():
    ar = ProteinMPNN(
        node_features=128, edge_features=128, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3, k_neighbors=32,
        device=DEVICE, atom_context_num=25, model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=True,
    )
    ck = torch.load(ENCODER_WEIGHTS, map_location="cpu", weights_only=True)
    ar.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck, strict=True)
    return ar.to(DEVICE).eval()


def run_part_a_boltz2(s1_t8, s2_t8, s2_t3):
    print("\n================ PART A: TRUE-HOLO BOLTZ-2 CO-FOLDING (n=28) ================", flush=True)
    t0 = time.monotonic()
    des_in = OUT_DIR / "boltz2_inputs"
    des_out = OUT_DIR / "boltz2_out"
    des_in.mkdir(parents=True, exist_ok=True)
    des_out.mkdir(parents=True, exist_ok=True)

    base_sum = json.loads(BASE_BOLTZ_AUDIT.read_text(encoding="utf-8"))
    foldable_keys = base_sum["wt_foldable_keys"]
    rows_by_key = {
        r["key"]: r
        for r in (json.loads(ln) for ln in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if ln.strip())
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

    job_meta = []
    with torch.inference_mode():
        # 1. Official LigandMPNN AR
        ar = load_official_ar()
        for idx_k, key in enumerate(foldable_keys):
            info = meta_map[key]
            feat = structure_to_feature_dict(info["rec"], DEVICE, num_ligand_atoms=25)
            toks = sample_official_ar(ar, feat, samples=2, temp=0.10, seed=20261205 + idx_k)
            for si in range(2):
                seq = "".join(AA[int(x)] if 0 <= int(x) < 20 else "A" for x in toks[si].cpu().numpy())
                jid = f"official_ar__{key}__s{si}"
                write_boltz_yaml(des_in / f"{jid}.yaml", seq, info["lig_blk"])
                job_meta.append({"jid": jid, "model": "official_ar", "key": key, "seed_idx": si})
        del ar
        torch.cuda.empty_cache()

        # 2. V3 Stage 1 (8+2 calfix)
        s1 = build_v3_stage1_model(DEVICE, ENCODER_WEIGHTS, enc_dim=128, hidden_dim=192, num_decoder_layers=6, use_vcb=True, use_edge_update=True, decoder_dropout=0.0)
        s1.load_state_dict(torch.load(STAGE1_CKPT, map_location="cpu", weights_only=True), strict=True)
        s1.eval()
        for idx_k, key in enumerate(foldable_keys):
            info = meta_map[key]
            feat = structure_to_feature_dict(info["rec"], DEVICE, num_ligand_atoms=25)
            design = feat["mask"].bool() & feat["chain_mask"].bool()
            enc = s1.encode(feat)
            toks = s1.sample_v2(enc, feat["mask"], design, samples=2, inside=s1_t8[0], outside=s1_t8[1], rounds=8, refine_rounds=2, remask_frac=0.2, shell_bonus=-0.15, seed=20261205 + idx_k)
            for si in range(2):
                seq = "".join(AA[int(x)] if 0 <= int(x) < 20 else "A" for x in toks[si].cpu().numpy())
                jid = f"v3_stage1_8p2__{key}__s{si}"
                write_boltz_yaml(des_in / f"{jid}.yaml", seq, info["lig_blk"])
                job_meta.append({"jid": jid, "model": "v3_stage1_8p2", "key": key, "seed_idx": si})
        del s1
        torch.cuda.empty_cache()

        # 3 & 4. V3 Stage 2 (8+2 AND 3+1)
        s2, adapter = build_v3_stage2_from_stage1(DEVICE, ENCODER_WEIGHTS, STAGE1_CKPT, hidden_dim=192, num_decoder_layers=6)
        ck = torch.load(STAGE2_CKPT, map_location="cpu", weights_only=True)
        s2.load_state_dict(ck["model"], strict=True)
        adapter.load_state_dict(ck["adapter"], strict=True)
        s2.eval()
        adapter.eval()

        for mname, (ti, to), rds, ref, sb in [
            ("v3_stage2_8p2", s2_t8, 8, 2, -0.15),
            ("v3_stage2_3p1", s2_t3, 3, 1, 0.0),
        ]:
            for idx_k, key in enumerate(foldable_keys):
                info = meta_map[key]
                rec = info["rec"]
                feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
                Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32, device=DEVICE)
                Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long, device=DEVICE)
                if "Y_m" in rec:
                    ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32, device=DEVICE) > 0.5
                    Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
                ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
                enc = encode_stage2(s2, adapter, s2.encode_static(feat), feat["X"], ctx48)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                toks = s2.sample_v2(enc, feat["mask"], design, samples=2, inside=ti, outside=to, rounds=rds, refine_rounds=ref, remask_frac=0.2, shell_bonus=sb, seed=20261205 + idx_k)
                for si in range(2):
                    seq = "".join(AA[int(x)] if 0 <= int(x) < 20 else "A" for x in toks[si].cpu().numpy())
                    jid = f"{mname}__{key}__s{si}"
                    write_boltz_yaml(des_in / f"{jid}.yaml", seq, info["lig_blk"])
                    job_meta.append({"jid": jid, "model": mname, "key": key, "seed_idx": si})
        del s2, adapter
        torch.cuda.empty_cache()

    print(f"[Boltz-2] Co-folding {len(job_meta)} True-Holo complexes on GPU 2...", flush=True)
    thermal_guard(78, 68)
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
            "key": jm["key"], "seed_idx": jm["seed_idx"], "tm": tm, "rmsd": rmsd, "pkt_rmsd": pkt_rmsd,
            "plddt": float(conf.get("complex_plddt", 0.0)),
            "ptm": float(conf.get("ptm", 0.0)),
            "iptm": float(conf.get("iptm", 0.0)),
        })

    models_out = {}
    if FUSION_BOLTZ_AUDIT.is_file():
        fa = json.loads(FUSION_BOLTZ_AUDIT.read_text(encoding="utf-8"))["models"]
        for ref_k in ("v23_base", "m5_pareto_spatial", "v23_orbqm_dpo"):
            if ref_k in fa:
                models_out[ref_k] = fa[ref_k]

    for mname, items in by_model.items():
        n = len(items)
        models_out[mname] = {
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

    for mname, st in models_out.items():
        print(
            f"  {mname:20s} | scTM={st['scTM_mean']:.4f} scRMSD={st['scRMSD_mean']:.2f}A pktLoc={st['pkt_local_RMSD_mean']:.2f}A "
            f"| RMSD<=2:{st['scRMSD_le_2A']:5.1f}% pkt<=2:{st['pkt_le_2A']:5.1f}% strict:{st['strict_pass']:5.1f}% "
            f"| ipTM={st['ipTM_mean']:.3f} holoPass:{st['holo_pass_iptm07']:5.1f}%",
            flush=True,
        )
    return {
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "wt_foldable_keys": foldable_keys,
        "models": models_out,
        "per_case": {k: v for k, v in by_model.items()},
    }


@torch.inference_mode()
def run_part_b_bf16_speed(s2_t3, s2_t8):
    print("\n================ PART B: RTX 5090 FP32 vs BF16 SPEED BENCHMARK ================", flush=True)
    panel = [json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    s2, adapter = build_v3_stage2_from_stage1(DEVICE, ENCODER_WEIGHTS, STAGE1_CKPT, hidden_dim=192, num_decoder_layers=6)
    ck = torch.load(STAGE2_CKPT, map_location="cpu", weights_only=True)
    s2.load_state_dict(ck["model"], strict=True)
    adapter.load_state_dict(ck["adapter"], strict=True)
    s2.eval()
    adapter.eval()

    pre = []
    for row in panel:
        rec = load_record(Path(row["e18_input_path"]))
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32, device=DEVICE)
        Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long, device=DEVICE)
        if "Y_m" in rec:
            ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32, device=DEVICE) > 0.5
            Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
        pre.append((feat, Y_g, Yt_g))

    results = {}
    configs = [
        ("fp32_3p1", False, 3, 1, 0.0, s2_t3),
        ("bf16_3p1", True, 3, 1, 0.0, s2_t3),
        ("bf16_5p1", True, 5, 1, -0.15, s2_t8),
        ("fp32_8p2", False, 8, 2, -0.15, s2_t8),
        ("bf16_8p2", True, 8, 2, -0.15, s2_t8),
    ]
    for name, use_bf16, rds, ref, sb, (ti, to) in configs:
        # Warmup 3 structures
        for feat, Y_g, Yt_g in pre[:3]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
                enc = encode_stage2(s2, adapter, s2.encode_static(feat), feat["X"], ctx48)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                _ = s2.sample_v2(enc, feat["mask"], design, samples=10, inside=ti, outside=to, rounds=rds, refine_rounds=ref, remask_frac=0.20, shell_bonus=sb, seed=0)
        torch.cuda.synchronize()

        ms_list = []
        for idx, (feat, Y_g, Yt_g) in enumerate(pre):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
                enc = encode_stage2(s2, adapter, s2.encode_static(feat), feat["X"], ctx48)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                _ = s2.sample_v2(enc, feat["mask"], design, samples=10, inside=ti, outside=to, rounds=rds, refine_rounds=ref, remask_frac=0.20, shell_bonus=sb, seed=idx)
            torch.cuda.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0)

        m_ms = round(statistics.mean(ms_list), 2)
        med_ms = round(statistics.median(ms_list), 2)
        sp = round(985.82 / m_ms, 2)
        results[name] = {"mean_ms": m_ms, "median_ms": med_ms, "speedup_vs_ar_985_82ms": sp}
        print(f"  {name:12s} | mean={m_ms:6.2f} ms | median={med_ms:6.2f} ms | speedup={sp:5.2f}x vs AR", flush=True)

    del s2, adapter
    torch.cuda.empty_cache()
    return results


def run_part_c_stage2_3p1_esmfold(s2_t3):
    print("\n================ PART C: V3 STAGE 2 (3+1) 109-ENZYME APO ESMFOLD ================", flush=True)
    s2, adapter = build_v3_stage2_from_stage1(DEVICE, ENCODER_WEIGHTS, STAGE1_CKPT, hidden_dim=192, num_decoder_layers=6)
    ck = torch.load(STAGE2_CKPT, map_location="cpu", weights_only=True)
    s2.load_state_dict(ck["model"], strict=True)
    adapter.load_state_dict(ck["adapter"], strict=True)
    val128_cases, val128_keys, val128_ctx48 = load_val128_with_48(smoke=False)
    sub_out = OUT_DIR / "stage2_3p1_esmfold"
    sub_out.mkdir(parents=True, exist_ok=True)
    res = evaluate_esmfold_109_s2(s2, adapter, val128_cases, val128_keys, val128_ctx48, sub_out, inside=s2_t3[0], outside=s2_t3[1], rounds=3, refine=1, sb=0.0)
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert STAGE2_REP.is_file() and STAGE2_CKPT.is_file(), f"Stage 2 not finished yet: {STAGE2_REP}"
    s1_cal = json.loads(STAGE1_CALFIX_REP.read_text(encoding="utf-8"))["calibration_8p2_calfix"]["selected"]
    s2_rep = json.loads(STAGE2_REP.read_text(encoding="utf-8"))
    s2_c8 = s2_rep["calibration"]["mode_8p2"]
    s2_c3 = s2_rep["calibration"]["mode_3p1"]

    s1_t8 = (float(s1_cal["inside"]), float(s1_cal["outside"]))
    s2_t8 = (float(s2_c8["inside"]), float(s2_c8["outside"]))
    s2_t3 = (float(s2_c3["inside"]), float(s2_c3["outside"]))
    print(f"Loaded calibrated temps: S1_8p2={s1_t8}, S2_8p2={s2_t8}, S2_3p1={s2_t3}", flush=True)

    t0 = time.monotonic()
    part_b = run_part_b_bf16_speed(s2_t3, s2_t8)
    part_a = run_part_a_boltz2(s1_t8, s2_t8, s2_t3)
    part_c = run_part_c_stage2_3p1_esmfold(s2_t3)

    report = {
        "temps": {"s1_8p2": s1_t8, "s2_8p2": s2_t8, "s2_3p1": s2_t3},
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "part_b_bf16_speed": part_b,
        "part_a_boltz2_true_holo": part_a,
        "part_c_stage2_3p1_esmfold": part_c,
    }
    out_p = OUT_DIR / "step1_boltz2_bf16_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== STEP 1 COMPLETE ({report['elapsed_min']} min) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
