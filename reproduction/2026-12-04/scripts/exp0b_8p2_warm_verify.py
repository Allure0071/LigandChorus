#!/usr/bin/env python3
"""Exp 0b: Strict Diversity-Matched Verification of V2.3-200k 8+2 (sb=-0.15, T=0.31/0.46).

Verifies zero diversity confound in ~11 minutes on RTX 5090 GPU 2:
  1. test140 exact RTX 5090 timing & accuracy (vs Official AR 663.56 ms & locked 3+1 40.85 ms)
  2. EnzBench-Dev (81 independent enzyme families + 12 post-LMPNN + 60 non-enzymes) recovery & diversity
  3. 109-enzyme ESMFold refolding (<=550 aa, fold-k=2, seed=1000) merged with archived 3+1, 8+2 (0.28/0.43), and Official AR.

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

from e18_formal_benchmark_runner import SEED_BASE
from ligandchorus.benchmark import AA, score_panel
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
OUT_DIR = Path("/data_raid2/yxhuang/v3_stage_diag_20261204/exp0b_8p2_warm_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)

V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
F140_DIR = Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140")
ENZBENCH_DIR = Path("/data_raid2/lyzhao/enzbench_dev_v3")
PLANA_DIR = Path("/data_raid2/yxhuang/data_10666/planA")
SHARD_ROOT = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_shards")
ESMFOLD_DIR = Path("/data_raid2/lyzhao/rl_scorers/esmfold_v1")

PREV_ESMFOLD_AR_V23 = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204/esmfold_109_v23_ar_e18/esmfold_109_v23_ar_e18.per_case.jsonl")
PREV_ESMFOLD_8P2 = Path("/data_raid2/yxhuang/v3_stage_diag_20261204/exp0_decoding_diag/esmfold_109_8p2_sbm15.per_case.jsonl")

T_IN = 0.31
T_OUT = 0.46
ROUNDS = 8
REFINE = 2
REMASK = 0.20
SB = -0.15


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


@torch.inference_mode()
def eval_test140_timing_and_score(v23):
    print("=== Part 1a: test140 RTX 5090 timing & score (8+2, sb=-0.15, T=0.31/0.46) ===", flush=True)
    panel = [json.loads(l) for l in (F140_DIR / "common_panel.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    refs = {}
    for grp, fn in [("enzyme", "scoring_references_enzyme.jsonl"), ("nonenzyme", "scoring_references_nonenzyme.jsonl")]:
        refs[grp] = {r["key"]: r for r in (json.loads(l) for l in (F140_DIR / fn).read_text(encoding="utf-8-sig").splitlines() if l.strip())}

    cases = []
    for i, row in enumerate(panel):
        cdir = F140_DIR / "cases" / row["key"]
        rec = load_record(cdir / "e18_input.npz")
        mapping = json.loads((cdir / "alignment.json").read_text(encoding="utf-8"))
        cl = mapping["input_chain_order"].index(mapping["target_chain"])
        cases.append((i, row, rec, cl, refs[row["test_group"]][row["key"]]))

    # Warmup on 3 structures
    for _, _, rec, _, _ in cases[:3]:
        feat = structure_to_feature_dict(rec, DEVICE)
        enc = v23.encode(feat)
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        _ = v23.sample_v2(enc, feat["mask"], design, samples=10, inside=T_IN, outside=T_OUT, rounds=ROUNDS, refine_rounds=REFINE, remask_frac=REMASK, shell_bonus=SB, seed=999)
    torch.cuda.synchronize()

    enc_ms, samp_ms, tot_ms = [], [], []
    enz_rows, nonenz_rows = [], []
    pairs = np.triu_indices(10, k=1)
    for idx, row, rec, cl, ref in cases:
        key = row["key"]
        feat = structure_to_feature_dict(rec, DEVICE)
        ch_idx = (feat["chain_labels"][0] == cl).nonzero().flatten()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc = v23.encode(feat)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        tok = v23.sample_v2(enc, feat["mask"], design, samples=10, inside=T_IN, outside=T_OUT, rounds=ROUNDS, refine_rounds=REFINE, remask_frac=REMASK, shell_bonus=SB, seed=SEED_BASE + idx)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        enc_ms.append((t1 - t0) * 1000.0)
        samp_ms.append((t2 - t1) * 1000.0)
        tot_ms.append((t2 - t0) * 1000.0)

        sub = tok[:, ch_idx].cpu().numpy()
        seqs = ["".join(AA[int(c)] if int(c) < 20 else "X" for c in s) for s in sub]
        sc = score_panel({key: ref}, {"m": {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}}, 10)["cases"][0]["models"]["m"]
        sc["chain_diversity"] = float((sub[pairs[0]] != sub[pairs[1]]).mean())
        if row["test_group"] == "enzyme":
            enz_rows.append(sc)
        else:
            nonenz_rows.append(sc)

    mean_tot = mean(tot_ms)
    med_tot = median(tot_ms)
    p95_tot = float(np.percentile(tot_ms, 95))
    res = {
        "timing_ms": {
            "n": len(tot_ms),
            "encode_mean": round(mean(enc_ms), 2),
            "sample_mean": round(mean(samp_ms), 2),
            "total_mean": round(mean_tot, 2),
            "total_median": round(med_tot, 2),
            "total_p95": round(p95_tot, 2),
            "speedup_vs_ar_663_56ms": round(663.56 / mean_tot, 2),
            "speedup_vs_ar_med_575_09ms": round(575.09 / med_tot, 2),
        },
        "enzyme_80_median": {k: round(median(r[k] for r in enz_rows), 5) for k in ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")},
        "nonenzyme_60_median": {k: round(median(r[k] for r in nonenz_rows), 5) for k in ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")},
    }
    print(
        f"  test140 5090 timing: mean={mean_tot:.2f} ms (med={med_tot:.2f} ms, p95={p95_tot:.2f} ms) -> {res['timing_ms']['speedup_vs_ar_663_56ms']}x vs AR | "
        f"80-enz pkt={res['enzyme_80_median']['pocket_recovery']*100:.2f}% | 60-nonenz pkt={res['nonenzyme_60_median']['pocket_recovery']*100:.2f}%",
        flush=True,
    )
    return res


@torch.inference_mode()
def eval_enzbench_dev(v23):
    print("=== Part 1b: EnzBench-Dev (81 enz + 12 post-LMPNN + 60 nonenz) ===", flush=True)
    panel = [json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {r["key"]: r for r in (json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_references.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    enz_rows, nonenz_rows = [], []
    tot_ms = []
    pairs = np.triu_indices(10, k=1)
    for idx, row in enumerate(panel):
        key = row["key"]
        ref = refs[key]
        rec = load_record(Path(row["e18_input_path"]))
        mapping = json.loads(Path(row["alignment_path"]).read_text(encoding="utf-8"))
        cl = mapping["input_chain_order"].index(mapping["target_chain"])
        feat = structure_to_feature_dict(rec, DEVICE)
        ch_idx = (feat["chain_labels"][0] == cl).nonzero().flatten()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc = v23.encode(feat)
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        tok = v23.sample_v2(enc, feat["mask"], design, samples=10, inside=T_IN, outside=T_OUT, rounds=ROUNDS, refine_rounds=REFINE, remask_frac=REMASK, shell_bonus=SB, seed=SEED_BASE + idx)
        torch.cuda.synchronize()
        tot_ms.append((time.perf_counter() - t0) * 1000.0)
        sub = tok[:, ch_idx].cpu().numpy()
        seqs = ["".join(AA[int(c)] if int(c) < 20 else "X" for c in s) for s in sub]
        sc = score_panel({key: ref}, {"m": {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}}, 10)["cases"][0]["models"]["m"]
        sc["chain_diversity"] = float((sub[pairs[0]] != sub[pairs[1]]).mean())
        rec_s = {**sc, "group": row["group"], "is_post_lmpnn": bool(row.get("is_post_lmpnn")), "family_id": row["family_id"]}
        if row["group"] == "enzyme_dev":
            enz_rows.append(rec_s)
        else:
            nonenz_rows.append(rec_s)

    def agg(rs):
        ks = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
        return {
            "n": len(rs),
            "median": {k: round(median(x[k] for x in rs), 5) for k in ks},
            "mean": {k: round(mean(x[k] for x in rs), 5) for k in ks},
        }

    post12 = [r for r in enz_rows if r["is_post_lmpnn"]]
    by_fam = defaultdict(list)
    for r in nonenz_rows:
        by_fam[r["family_id"]].append(r["pocket_recovery"])
    nonenz_macro = round(mean(median(v) for v in by_fam.values()), 5)
    res = {
        "timing_ms_mean": round(mean(tot_ms), 2),
        "timing_ms_median": round(median(tot_ms), 2),
        "speedup_vs_ar_985_82ms": round(985.82 / mean(tot_ms), 2),
        "enzyme_dev_all81": agg(enz_rows),
        "enzyme_dev_post_lmpnn_12": agg(post12),
        "nonenzyme_60": {**agg(nonenz_rows), "pocket_macro_7fam_med": nonenz_macro},
    }
    e81 = res["enzyme_dev_all81"]
    p12 = res["enzyme_dev_post_lmpnn_12"]
    n60 = res["nonenzyme_60"]
    print(
        f"  EnzBench-Dev 8+2 warm | 81-enz pkt={e81['median']['pocket_recovery']*100:.2f}%/{e81['mean']['pocket_recovery']*100:.2f}% "
        f"chn={e81['mean']['chain_recovery']*100:.2f}% pdiv={e81['mean']['pocket_diversity']*100:.2f}% cdiv={e81['mean']['chain_diversity']*100:.2f}% | "
        f"post12={p12['median']['pocket_recovery']*100:.2f}%/{p12['mean']['pocket_recovery']*100:.2f}% | "
        f"nonenz60={n60['median']['pocket_recovery']*100:.2f}%/{nonenz_macro*100:.2f}% | {res['timing_ms_mean']} ms ({res['speedup_vs_ar_985_82ms']}x)",
        flush=True,
    )
    return res


def eval_esmfold_109(v23):
    print("\n=== Part 2: 109-Enzyme ESMFold for 8+2 warm (T=0.31/0.46, sb=-0.15) ===", flush=True)
    t0 = time.monotonic()
    ds_meta = json.loads((PLANA_DIR / "dataset.json").read_text(encoding="utf-8"))
    enzyme_combined = PLANA_DIR / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = PLANA_DIR / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = PLANA_DIR / ds_meta["partitions"]["validation"]["targets"]

    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, SHARD_ROOT)
    val_keys = [row["key"] for row in manifest_entries(val_panel)]
    cases = load_validation(val_panel, enzyme_combined, store, entries)

    jsonl_path = OUT_DIR / "esmfold_109_8p2_warm.per_case.jsonl"
    done_by_key = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_key[rec["key"]] = rec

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
                    samples=10, inside=T_IN, outside=T_OUT,
                    rounds=ROUNDS, refine_rounds=REFINE, remask_frac=REMASK, shell_bonus=SB,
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
                        "v2_3_8p2_sbm15_warm": {
                            "samples": cand_scores,
                            "mean": {k: float(mean(c[k] for c in cand_scores)) for k in m_keys},
                        }
                    },
                }
                fout.write(json.dumps(out_row) + "\n")
                fout.flush()
                done_by_key[rec["key"]] = out_row
                if idx_p == 1 or idx_p % 15 == 0 or idx_p == len(pending):
                    m = out_row["models"]["v2_3_8p2_sbm15_warm"]["mean"]
                    print(
                        f"  [{idx_p}/{len(pending)}] {rec['key']} (L={rec['length']}): "
                        f"scTM={m['scTM']:.3f} scRMSD={m['scRMSD']:.2f} ({time.monotonic()-t_c:.1f}s, T={gpu2_temp_c()}C)",
                        flush=True,
                    )

    # Merge all 4 models on exact same 109 enzymes
    prev_map = defaultdict(dict)
    for src in (PREV_ESMFOLD_AR_V23, PREV_ESMFOLD_8P2):
        if src.exists():
            for line in src.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    pr = json.loads(line)
                    prev_map[pr["key"]].update(pr["models"])

    merged = []
    for rec in case_bank:
        k = rec["key"]
        if k not in done_by_key:
            continue
        md = dict(done_by_key[k]["models"])
        md.update(prev_map.get(k, {}))
        merged.append({"key": k, "length": rec["length"], "models": md})

    model_order = [m for m in ["v2_3_200k", "v2_3_8p2_sbm15", "v2_3_8p2_sbm15_warm", "official_ligandmpnn_ar"] if m in merged[0]["models"]]
    summary = aggregate_report(merged, model_order, "v2_3_200k")
    return {"n_enzymes": len(merged), "elapsed_s": round(time.monotonic() - t0, 1), "summary": summary, "model_order": model_order}


def main():
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    v23 = build_from_protocol(proto).to(DEVICE).eval()
    v23.load_state_dict(torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True))
    v23.eval()

    res_140 = eval_test140_timing_and_score(v23)
    res_dev = eval_enzbench_dev(v23)
    res_esm = eval_esmfold_109(v23)

    report = {
        "config": {"weights": str(V23_WEIGHTS), "rounds": ROUNDS, "refine": REFINE, "remask": REMASK, "shell_bonus": SB, "inside": T_IN, "outside": T_OUT},
        "test140": res_140,
        "enzbench_dev": res_dev,
        "esmfold_109": res_esm,
    }
    out_p = OUT_DIR / "exp0b_8p2_warm_full_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full Exp 0b report to {out_p}", flush=True)
    for m in res_esm["model_order"]:
        s = res_esm["summary"][m]
        print(
            f"  {m:24s} | scTM={s['scTM']['mean']:.4f} scRMSD={s['scRMSD']['mean']:.3f} "
            f"pLDDT={s['pLDDT']['mean']:.2f} scRMSD<=2A={s['pass_scRMSD_2A']['mean']*100:.2f}% "
            f"pkt<=2A={s['pass_pocket_2A']['mean']*100:.2f}% strict={s['pass_all_strict']['mean']*100:.2f}%",
            flush=True,
        )
    print("=== Exp 0b COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
