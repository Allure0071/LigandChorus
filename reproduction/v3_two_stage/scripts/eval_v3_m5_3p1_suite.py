#!/usr/bin/env python3
"""Complete 3+1 Fast-Mode & test140 Supplement for V3-Stage2-M5 (On-Policy & Off-Policy) on GPU 2:
  Part 1 (~1.5 min): test140 (80 enzymes + 60 non-enzymes, BF16) accuracy for On-Policy & Off-Policy (3+1 and 8+2).
  Part 2 (~3.5 min): True-Holo Boltz-2 (n=28 each, 56 complexes, exact 14 WT-foldable val_v3 enzymes) for 3+1 fast mode.
  Part 3 (~18 min):  V3-Stage2-M5 (On-Policy, 3+1) 109-Enzyme Apo ESMFold (n=218) + paired bootstrap 95% CI.
  Part 4 (~18 min):  V3-Stage2-M5 (Off-Policy, 3+1) 109-Enzyme Apo ESMFold (n=218) + paired bootstrap 95% CI.

All outputs strictly under /data_raid2/yxhuang/v3_two_stage_20261204/v3_m5_3p1_eval/.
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
POST_DIR = Path("/data_raid2/lyzhao/v23_posttrain_comparison_20261205")
M5_DIR = Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206")
sys.path[:0] = [str(THIS_DIR), str(REPO_V23), str(POST_DIR), str(M5_DIR)]

from eval_boltz2_holo_scaled import (
    infer_holo_ligand_yaml,
    kabsch_rmsd_tm,
    parse_pdb_ca,
    run_boltz_dir,
    write_boltz_yaml,
)
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from train_v3_m5_pareto_spatial import load_v3_stage2_wrapper
from train_v3_stage1_base import DEVICE, V3_ROOT, VAL_V3_RESOLVED, thermal_guard
from train_v3_stage2_enzyme import evaluate_esmfold_109_s2, load_val128_with_48
from v3_stage2_model import encode_stage2, extract_48_ligand_context

F140_DIR = Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140")
BASE_BOLTZ_AUDIT = POST_DIR / "boltz2_holo_scaled/boltz2_holo_scaled_summary.json"
STAGE2_3P1_ESMFOLD_JSONL = THIS_DIR / "step1_boltz2_bf16_eval/stage2_3p1_esmfold/esmfold_109_stage2_8p2.per_case.jsonl"

CKPT_ONPOLICY = M5_DIR / "v3_stage2_m5_onpolicy/v3_stage2_m5_last.pt"
CKPT_OFFPOLICY = M5_DIR / "v3_stage2_m5_pareto_spatial/v3_stage2_m5_last.pt"
OUT_DIR = THIS_DIR / "v3_m5_3p1_eval"

T_3P1 = (0.28, 0.38)
T_8P2 = (0.22, 0.32)
SAMPLES_140 = 10


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261206):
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
def run_part1_test140():
    print("\n================ PART 1: test140 ACCURACY (V3-M5 On-Policy & Off-Policy, BF16) ================", flush=True)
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
    for mtag, ckpt in [("v3_m5_onpolicy", CKPT_ONPOLICY), ("v3_m5_offpolicy", CKPT_OFFPOLICY)]:
        wrap = load_v3_stage2_wrapper(ckpt, DEVICE)
        wrap.eval()
        s2, adapter = wrap.base, wrap.adapter
        out[mtag] = {}
        for cfg_name, rds, ref_r, sb, (ti, to) in [
            ("bf16_3p1", 3, 1, 0.0, T_3P1),
            ("bf16_8p2", 8, 2, -0.15, T_8P2),
        ]:
            scored = {}
            for idx, row, feat, ch_idx, Y_g, Yt_g, ref_obj in pre:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
                    enc = encode_stage2(s2, adapter, s2.encode_static(feat), feat["X"], ctx48)
                    design = feat["mask"].bool() & feat["chain_mask"].bool()
                    tok_gpu = s2.sample_v2(enc, feat["mask"], design, samples=SAMPLES_140, inside=ti, outside=to, rounds=rds, refine_rounds=ref_r, remask_frac=0.20, shell_bonus=sb, seed=idx)
                tok = tok_gpu[:, ch_idx].cpu().numpy()
                seqs = ["".join(AA[int(t)] if 0 <= int(t) < 20 else "A" for t in s) for s in tok]
                key = row["key"]
                vals = score_panel({key: ref_obj}, {cfg_name: {key: {"key": key, "residue_ids": ref_obj["residue_ids"], "sequences": seqs}}}, SAMPLES_140)["cases"][0]["models"][cfg_name]
                scored[key] = {"group": row["test_group"], "family": row["family_id"], "metrics": vals}
            acc = summarize_test140(scored)
            out[mtag][cfg_name] = acc
            print(f"  {mtag:16s} {cfg_name:8s} | enz80={acc['enzyme_80_pocket_median_pct']:.2f}%/{acc['enzyme_80_pocket_mean_pct']:.2f}% chn={acc['enzyme_80_chain_mean_pct']:.2f}% | nonenz60={acc['nonenzyme_60_pocket_median_pct']:.2f}%/{acc['nonenzyme_60_family_macro_pct']:.2f}%", flush=True)
        del wrap, s2, adapter
        torch.cuda.empty_cache()
    return out


def run_part2_boltz2_3p1():
    print("\n================ PART 2: TRUE-HOLO BOLTZ-2 (3+1 FAST MODE, n=28 each) ================", flush=True)
    t0 = time.monotonic()
    des_in = OUT_DIR / "boltz2_3p1_inputs"
    des_out = OUT_DIR / "boltz2_3p1_out"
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
        for mtag, ckpt in [("v3_m5_onpolicy_3p1", CKPT_ONPOLICY), ("v3_m5_offpolicy_3p1", CKPT_OFFPOLICY)]:
            wrap = load_v3_stage2_wrapper(ckpt, DEVICE)
            wrap.eval()
            s2, adapter = wrap.base, wrap.adapter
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
                toks = s2.sample_v2(enc, feat["mask"], design, samples=2, inside=T_3P1[0], outside=T_3P1[1], rounds=3, refine_rounds=1, remask_frac=0.2, shell_bonus=0.0, seed=20261205 + idx_k)
                for si in range(2):
                    seq = "".join(AA[int(x)] if 0 <= int(x) < 20 else "A" for x in toks[si].cpu().numpy())
                    jid = f"{mtag}__{key}__s{si}"
                    write_boltz_yaml(des_in / f"{jid}.yaml", seq, info["lig_blk"])
                    job_meta.append({"jid": jid, "model": mtag, "key": key, "seed_idx": si})
            del wrap, s2, adapter
            torch.cuda.empty_cache()

    print(f"[Boltz-2] Checking/Co-folding {len(job_meta)} True-Holo complexes (3+1) on GPU 2...", flush=True)
    des_pred_root = des_out / f"boltz_results_{des_in.name}/predictions"
    if not (des_pred_root.is_dir() and len(list(des_pred_root.glob("*/*.pdb"))) >= len(job_meta)):
        thermal_guard(78, 68)
        run_boltz_dir(des_in, des_out)
    else:
        print(f"  [Reused] Found all {len(job_meta)} existing Boltz-2 3+1 predictions in {des_pred_root}", flush=True)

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
        st = models_out[mname]
        print(
            f"  {mname:22s} | scTM={st['scTM_mean']:.4f} scRMSD={st['scRMSD_mean']:.2f}A pktLoc={st['pkt_local_RMSD_mean']:.2f}A "
            f"| RMSD<=2:{st['scRMSD_le_2A']:5.1f}% pkt<=2:{st['pkt_le_2A']:5.1f}% strict:{st['strict_pass']:5.1f}% "
            f"| ipTM={st['ipTM_mean']:.3f} holoPass:{st['holo_pass_iptm07']:5.1f}%",
            flush=True,
        )
    return {
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "models": models_out,
        "per_case": {k: v for k, v in by_model.items()},
    }


def summarize_esmfold_from_jsonl(jsonl_path: Path):
    m_map = load_esmfold_per_enzyme(jsonl_path)
    vals = list(m_map.values())
    out = {}
    for k in ("scTM", "scRMSD", "pkt_global", "pkt_local", "pLDDT", "pkt_pLDDT", "tm08", "r2", "p2", "strict"):
        arr = [v[k] for v in vals]
        out[k] = {"mean": round(statistics.mean(arr), 5), "median": round(statistics.median(arr), 5)}
    out["n_enzymes"] = len(vals)
    return out


def run_esmfold_3p1(tag: str, ckpt: Path, val128_bundle):
    dst_jsonl = OUT_DIR / f"esmfold_109_{tag}.per_case.jsonl"
    if dst_jsonl.is_file() and len(dst_jsonl.read_text(encoding="utf-8").splitlines()) >= 109:
        print(f"\n=== [Reused] 109-Enzyme Apo ESMFold {tag} from {dst_jsonl} ===", flush=True)
    else:
        print(f"\n================ 109-ENZYME APO ESMFOLD: {tag} (3+1, T=0.28/0.38, sb=0.0) ================", flush=True)
        val128_cases, val128_keys, val128_ctx48 = val128_bundle
        wrap = load_v3_stage2_wrapper(ckpt, DEVICE)
        wrap.eval()
        sub_out = OUT_DIR / f"esmfold_{tag}"
        sub_out.mkdir(parents=True, exist_ok=True)
        _ = evaluate_esmfold_109_s2(
            wrap.base, wrap.adapter, val128_cases, val128_keys, val128_ctx48, sub_out,
            inside=T_3P1[0], outside=T_3P1[1], rounds=3, refine=1, sb=0.0,
        )
        src_jsonl = sub_out / "esmfold_109_stage2_8p2.per_case.jsonl"
        if src_jsonl.is_file():
            shutil.copy2(src_jsonl, dst_jsonl)
        del wrap
        torch.cuda.empty_cache()

    ci_vs_s2_3p1 = {}
    if dst_jsonl.is_file() and STAGE2_3P1_ESMFOLD_JSONL.is_file():
        a_map = load_esmfold_per_enzyme(dst_jsonl)
        b_map = load_esmfold_per_enzyme(STAGE2_3P1_ESMFOLD_JSONL)
        keys = sorted(set(a_map) & set(b_map))
        for metric in ("scTM", "scRMSD", "pkt_global", "pkt_local", "pLDDT", "tm08", "r2", "p2", "strict"):
            ci_vs_s2_3p1[metric] = paired_bootstrap_ci(
                np.array([a_map[k][metric] for k in keys]),
                np.array([b_map[k][metric] for k in keys]),
            )
    return {
        "summary": summarize_esmfold_from_jsonl(dst_jsonl),
        "paired_bootstrap_vs_stage2_3p1": ci_vs_s2_3p1,
        "per_case_jsonl": str(dst_jsonl),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    part1 = run_part1_test140()
    part2 = run_part2_boltz2_3p1()

    val128_bundle = load_val128_with_48(smoke=False)
    part3_on = run_esmfold_3p1("v3_m5_onpolicy_3p1", CKPT_ONPOLICY, val128_bundle)
    part4_off = run_esmfold_3p1("v3_m5_offpolicy_3p1", CKPT_OFFPOLICY, val128_bundle)

    report = {
        "temps": {"mode_3p1": T_3P1, "mode_8p2": T_8P2},
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "part1_test140_accuracy": part1,
        "part2_boltz2_3p1": part2,
        "part3_esmfold_109_onpolicy_3p1": part3_on,
        "part4_esmfold_109_offpolicy_3p1": part4_off,
    }
    out_p = OUT_DIR / "v3_m5_3p1_suite_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL V3-M5 3+1 & test140 BENCHMARKS COMPLETE ({report['elapsed_min']} min) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
