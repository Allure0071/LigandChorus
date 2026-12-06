#!/usr/bin/env python3
"""Plan B Full-Fill Benchmark for V3-Stage2-M5 (On-Policy) Diversity-Matched Configs on GPU 2:
  Configs:
    1. m5_on_3p1_tight_30_36   (3+1, sb=0.0,   T=0.30/0.36 | val128 max_gap=0.63pp | 1:1 AR diversity)
    2. m5_on_8p2_tight_24_32   (8+2, sb=-0.15, T=0.24/0.32 | val128 max_gap=0.51pp | tightest val128)
    3. m5_on_8p2_warm_26_32    (8+2, sb=-0.15, T=0.26/0.32 | val128 max_gap=0.60pp | >AR diversity)

  For ALL 3 configs:
    - Part A (~1.5 min): val_v3 (294 enzymes) pocket / novel_fam / chain recovery & diversity
    - Part B (~1.5 min): test140 (80 enzymes + 60 non-enzymes, BF16) accuracy
    - Part C (~48 min):  109-Enzyme Apo ESMFold (n=218) + 10,000-resample paired bootstrap 95% CI vs V3 Stage 2 & Official AR

All outputs strictly under /data_raid2/yxhuang/v3_two_stage_20261204/v3_m5_calib_full_fill/.
Strictly NEVER writes under /data_raid2/lyzhao/ and NEVER touches sealed EnzBench-Blind!
"""

from collections import defaultdict
import json
from pathlib import Path
import shutil
import statistics
import sys
import time

import numpy as np
np.int = int
np.float = float
import torch

THIS_DIR = Path("/data_raid2/yxhuang/v3_two_stage_20261204")
REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
M5_DIR = Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206")
sys.path[:0] = [str(THIS_DIR), str(REPO_V23), str(M5_DIR)]

from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from train_v3_m5_pareto_spatial import load_v3_stage2_wrapper
from train_v3_stage1_base import DEVICE
from train_v3_stage2_enzyme import (
    eval_panel_s2,
    evaluate_esmfold_109_s2,
    load_val128_with_48,
    load_val_v3_with_48,
    precompute_val_static_s2,
)
from v3_stage2_model import encode_stage2, extract_48_ligand_context

F140_DIR = Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140")
CKPT_ONPOLICY = M5_DIR / "v3_stage2_m5_onpolicy/v3_stage2_m5_last.pt"
STAGE2_8P2_JSONL = THIS_DIR / "stage2_enzyme_spec_192d6L/esmfold_109_stage2_8p2.per_case.jsonl"
STAGE2_3P1_JSONL = THIS_DIR / "step1_boltz2_bf16_eval/stage2_3p1_esmfold/esmfold_109_stage2_8p2.per_case.jsonl"
OUT_DIR = THIS_DIR / "v3_m5_calib_full_fill"
SAMPLES_140 = 10

CONFIGS = [
    ("m5_on_3p1_tight_30_36", 3, 1, 0.0,   0.30, 0.36, STAGE2_3P1_JSONL),
    ("m5_on_8p2_tight_24_32", 8, 2, -0.15, 0.24, 0.32, STAGE2_8P2_JSONL),
    ("m5_on_8p2_warm_26_32",  8, 2, -0.15, 0.26, 0.32, STAGE2_8P2_JSONL),
]


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261207):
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


def summarize_esmfold_from_jsonl(jsonl_path: Path):
    m_map = load_esmfold_per_enzyme(jsonl_path)
    vals = list(m_map.values())
    out = {"n_enzymes": len(vals)}
    for k in ("scTM", "scRMSD", "pkt_global", "pkt_local", "pLDDT", "pkt_pLDDT", "tm08", "r2", "p2", "strict"):
        arr = [v[k] for v in vals]
        out[k] = {"mean": round(statistics.mean(arr), 5), "median": round(statistics.median(arr), 5)}
    return out


def summarize_test140(scored_cases: dict) -> dict:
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
def run_part_a_val_v3(base, adapter):
    print("\n================ PART A: val_v3 (294 ENZYMES) FOR 3 DIVERSITY-MATCHED CONFIGS ================", flush=True)
    valv3_cases = load_val_v3_with_48(smoke=False)
    valv3_pre = precompute_val_static_s2(base, valv3_cases, is_val128=False)
    out = {}
    for tag, rds, ref_r, sb, ti, to, _ in CONFIGS:
        r = eval_panel_s2(base, adapter, valv3_pre, inside=ti, outside=to, rounds=rds, refine=ref_r, sb=sb, with_loo=False)
        out[tag] = r
        print(
            f"  {tag:24s} | val_v3 pkt={r['mean']['pocket_recovery']*100:.2f}% in={r['in_family_pkt_mean']*100:.2f}% "
            f"nov={r['novel_fam_pkt_mean']*100:.2f}% chn={r['mean']['chain_recovery']*100:.2f}% "
            f"pdiv={r['mean']['pocket_diversity']*100:.2f}% cdiv={r['mean']['chain_diversity']*100:.2f}%",
            flush=True,
        )
    return out


@torch.inference_mode()
def run_part_b_test140(base, adapter):
    print("\n================ PART B: test140 (BF16) FOR 3 DIVERSITY-MATCHED CONFIGS ================", flush=True)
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

    out = {}
    for tag, rds, ref_r, sb, ti, to, _ in CONFIGS:
        scored = {}
        for idx, row, feat, ch_idx, Y_g, Yt_g, ref_obj in pre:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
                enc = encode_stage2(base, adapter, base.encode_static(feat), feat["X"], ctx48)
                design = feat["mask"].bool() & feat["chain_mask"].bool()
                tok_gpu = base.sample_v2(enc, feat["mask"], design, samples=SAMPLES_140, inside=ti, outside=to, rounds=rds, refine_rounds=ref_r, remask_frac=0.20, shell_bonus=sb, seed=idx)
            tok = tok_gpu[:, ch_idx].cpu().numpy()
            seqs = ["".join(AA[int(t)] if 0 <= int(t) < 20 else "A" for t in s) for s in tok]
            key = row["key"]
            vals = score_panel({key: ref_obj}, {tag: {key: {"key": key, "residue_ids": ref_obj["residue_ids"], "sequences": seqs}}}, SAMPLES_140)["cases"][0]["models"][tag]
            scored[key] = {"group": row["test_group"], "family": row["family_id"], "metrics": vals}
        acc = summarize_test140(scored)
        out[tag] = acc
        print(
            f"  {tag:24s} | enz80={acc['enzyme_80_pocket_median_pct']:.2f}%/{acc['enzyme_80_pocket_mean_pct']:.2f}% "
            f"chn={acc['enzyme_80_chain_mean_pct']:.2f}% | nonenz60={acc['nonenzyme_60_pocket_median_pct']:.2f}%/{acc['nonenzyme_60_family_macro_pct']:.2f}%",
            flush=True,
        )
    return out


def run_part_c_esmfold(base, adapter):
    print("\n================ PART C: 109-ENZYME APO ESMFOLD FOR ALL 3 DIVERSITY-MATCHED CONFIGS ================", flush=True)
    val128_cases, val128_keys, val128_ctx48 = load_val128_with_48(smoke=False)
    out = {}
    for tag, rds, ref_r, sb, ti, to, ref_jsonl in CONFIGS:
        print(f"\n--- Running 109-Enzyme ESMFold: {tag} (rounds={rds}+{ref_r}, sb={sb}, T={ti}/{to}) ---", flush=True)
        sub_out = OUT_DIR / f"esmfold_{tag}"
        sub_out.mkdir(parents=True, exist_ok=True)
        dst_jsonl = OUT_DIR / f"esmfold_109_{tag}.per_case.jsonl"
        if not (dst_jsonl.is_file() and len(dst_jsonl.read_text(encoding="utf-8").splitlines()) >= 109):
            base.to(DEVICE)
            adapter.to(DEVICE)
            _ = evaluate_esmfold_109_s2(
                base, adapter, val128_cases, val128_keys, val128_ctx48, sub_out,
                inside=ti, outside=to, rounds=rds, refine=ref_r, sb=sb,
            )
            src_jsonl = sub_out / "esmfold_109_stage2_8p2.per_case.jsonl"
            if src_jsonl.is_file():
                shutil.copy2(src_jsonl, dst_jsonl)
        summ = summarize_esmfold_from_jsonl(dst_jsonl)
        ci = {}
        if dst_jsonl.is_file() and ref_jsonl.is_file():
            a_map = load_esmfold_per_enzyme(dst_jsonl)
            b_map = load_esmfold_per_enzyme(ref_jsonl)
            keys = sorted(set(a_map) & set(b_map))
            for m in ("scTM", "scRMSD", "pkt_global", "pkt_local", "pLDDT", "tm08", "r2", "p2", "strict"):
                ci[m] = paired_bootstrap_ci(
                    np.array([a_map[k][m] for k in keys]),
                    np.array([b_map[k][m] for k in keys]),
                )
        out[tag] = {
            "summary": summ,
            "paired_bootstrap_vs_stage2_ref": ci,
            "per_case_jsonl": str(dst_jsonl),
        }
        print(
            f"  [SUMMARY {tag}] scTM={summ['scTM']['mean']:.4f} scRMSD={summ['scRMSD']['mean']:.3f}A "
            f"pktG={summ['pkt_global']['mean']:.3f}A pktL={summ['pkt_local']['mean']:.3f}A "
            f"pLDDT={summ['pLDDT']['mean']:.2f} tm08={summ['tm08']['mean']:.2f}% r2={summ['r2']['mean']:.2f}% "
            f"p2={summ['p2']['mean']:.2f}% strict={summ['strict']['mean']:.2f}%",
            flush=True,
        )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    wrap = load_v3_stage2_wrapper(CKPT_ONPOLICY, DEVICE).eval()
    base, adapter = wrap.base, wrap.adapter

    part_a = run_part_a_val_v3(base, adapter)
    part_b = run_part_b_test140(base, adapter)
    part_c = run_part_c_esmfold(base, adapter)

    report = {
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "configs": [{"tag": c[0], "rounds": c[1], "refine": c[2], "sb": c[3], "inside": c[4], "outside": c[5]} for c in CONFIGS],
        "part_a_val_v3": part_a,
        "part_b_test140": part_b,
        "part_c_esmfold_109": part_c,
    }
    out_p = OUT_DIR / "v3_m5_calib_full_fill_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== PLAN B FULL-FILL COMPLETE ({report['elapsed_min']} min) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
