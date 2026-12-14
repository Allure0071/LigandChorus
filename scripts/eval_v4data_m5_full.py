#!/usr/bin/env python3
"""Comprehensive Zero-Leakage Evaluation Suite for V3-M5 Trained on Enzyme Dataset V4 (pre-2025-08).

NEVER touches sealed 65-family EnzBench-Blind!

Stages:
  --stage select_stage2  (rlpt env, ~2 min):
      Compare `stage2_v4_pure_60k` vs `stage2_v4_lightpin_60k` on `val_v3` curves, `EnzBench-Dev 141`,
      and `test_v4_general_93` / `rare12` (plus original V3 Stage 2 & V3-M5 baseline reference).
  --stage cal_seq_evo    (mlip env, ~12 min):
      1. Zero-leakage `val_v3` (294 crystals) diversity calibration for V4-M5 `3+1`, `sg_8p2`, `psg_8p2`.
      2. `EnzBench-Dev 141` (all modalities, post-LMPNN 12, M-CSA non-metal, metal) +
         `test_v4_general_93` & `rare12` (head-to-head V4-M5 vs original V3-M5).
      3. 25-enzyme 4-Judge Evo+Stability (`VespaG`, `ProSST-2048 3D`, `ESM3-1.4B 3D`, `ThermoMPNN`).
      4. Road B-1 sequence generation (`Dev-35` + `CatInpaint-48`, K=10) for:
         `v4m5_3p1__unlocked`, `v4m5_3p1__locked`, `v4m5_sg_8p2__locked`, `v4m5_psg_8p2__locked`.
  --stage fold_road_a    (rlpt env, ~15 min on GPU 0):
      Road A 62-enzyme True-Holo Protenix-Mini-ISM v0.5.0 (-e 5, K=2) + Eval v3.1 physical audit
      for `v4m5_3p1`, `v4m5_sg_8p2`, `v4m5_psg_8p2`.
  --stage fold_road_b1   (rlpt env, ~45 min on GPU 2):
      Road B-1 70-family (`Dev-30` + `CatInpaint-40`, K=4) True-Holo Protenix-Mini-ISM for
      `v4m5_3p1__unlocked`, `v4m5_3p1__locked`, `v4m5_sg_8p2__locked`, `v4m5_psg_8p2__locked`.
  --stage summarize      (rlpt env, ~30s):
      Aggregate full Road A (62 enz) + Road B-1 (70 families, 10,000x paired bootstrap 95% CIs & DiD)
      head-to-head vs cached Official AR & original V3-M5.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"

REPO_ROOT = Path("/data_raid2/yxhuang/LigandChorus_v3")
for _p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "scripts"),
    "/data_raid2/yxhuang/v3_two_stage_20261204",
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.models import load_checkpoint
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence
from ligand_inventory import check_cached_context, save_context, save_context_keys
from road_b1_quality import entity_count, index_families, quality_report

ORIG_V3_M5_CKPT = Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206/v3_stage2_m5_onpolicy/v3_stage2_m5_last.pt")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")

DEV_PANEL = Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_panel.jsonl")
DEV_REFS = Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_references.jsonl")
DEV_MCSA = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/enzbench_dev_catalytic_motifs.json")
DEV_B1_MANIFEST = Path("/data_raid2/yxhuang/road_b1_inpainting_20261208/road_b1_anchors_manifest.json")
DEV_WT_SUM = Path("/data_raid2/lyzhao/enzbench_dev_boltz2_wt_audit_20261207/protenix_mini_ism_81/protenix_mini_ism_v0.5.0_summary.json")
DEV_WT_INP = Path("/data_raid2/lyzhao/enzbench_dev_boltz2_wt_audit_20261207/protenix_mini_ism_81/protenix_inputs.json")
DEV_WT_CIF = Path("/data_raid2/lyzhao/enzbench_dev_boltz2_wt_audit_20261207/protenix_mini_ism_81/preds")

CAT_PANEL = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_panel.jsonl")
CAT_REFS = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_references.jsonl")
CAT_B1_MANIFEST = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_anchors_manifest.json")
CAT_WT_SUM = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/protenix_wt_audit/protenix_mini_ism_v0.5.0_summary.json")
CAT_WT_INP = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/protenix_wt_audit/protenix_inputs.json")
CAT_WT_CIF = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/protenix_wt_audit/preds")

V4_GEN93_PANEL = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_panel.jsonl")
V4_GEN93_REFS = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_references.jsonl")

EVO_PANEL_25 = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/evoqm_25/panel_25.jsonl")
EVO_CACHE_25 = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/evoqm_25/cache_25")
ROAD_A_BASE_PTX = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/protenix_ism_62")
SG_PREV_ROOT = Path("/data_raid2/yxhuang/spatial_gibbs_3d_verify_20261211")
PSG_PREV_ROOT = Path("/data_raid2/yxhuang/pocket_protected_sg_20261213")
DEV_B1_BASE_PTX = Path("/data_raid2/yxhuang/road_b1_attribution_20261208/protenix_k4")
CAT_B1_BASE_PTX = Path("/data_raid2/yxhuang/catinpaint_v1_eval_20261209/protenix_k4")

PTX_BIN = Path("/data_raid2/lyzhao/envs/protenix/bin/protenix")
PTX_ROOT = Path("/data_raid2/lyzhao/cache/protenix")
TORCH_CACHE = Path("/data_raid2/lyzhao/cache/torch")


def _sample_with_cfg(model, enc, X_bb, mask, design, *, samples: int, seed: int, cfg: dict, fixed_tokens=None):
    ca_coords = X_bb[:, :, 1, :] if (cfg.get("spatial_r_cut", 0.0) > 0.0 or cfg.get("remask_spatial", False)) else None
    return model.sample_v2(
        enc,
        mask,
        design,
        samples=samples,
        inside=float(cfg["inside"]),
        outside=float(cfg["outside"]),
        rounds=int(cfg["rounds"]),
        refine_rounds=int(cfg["refine_rounds"]),
        remask_frac=float(cfg.get("remask_frac", 0.20)),
        shell_bonus=float(cfg.get("shell_bonus", 0.0)),
        seed=seed,
        use_bf16=True,
        fixed_tokens=fixed_tokens,
        conf_mode=str(cfg.get("conf_mode", "max_p")),
        schedule=str(cfg.get("schedule", "linear")),
        spatial_r_cut=float(cfg.get("spatial_r_cut", 0.0)),
        spatial_scope=str(cfg.get("spatial_scope", "all")),
        remask_mode=str(cfg.get("remask_mode", "stale")),
        remask_no_repeat=bool(cfg.get("remask_no_repeat", False)),
        remask_spatial=bool(cfg.get("remask_spatial", False)),
        pocket_remask_bias=float(cfg.get("pocket_remask_bias", 0.0)),
        ca_coords=ca_coords,
    )


def eval_gen93_panel(model, device: torch.device, cfg: dict, tag: str) -> dict:
    rows = [json.loads(l) for l in V4_GEN93_PANEL.read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {r["key"]: r for r in (json.loads(l) for l in V4_GEN93_REFS.read_text(encoding="utf-8").splitlines() if l.strip())}
    all_pkt, all_chn, all_pdiv, all_cdiv = [], [], [], []
    rare_pkt, rare_chn = [], []
    by_mod = defaultdict(list)
    by_rare_mod = defaultdict(list)

    for idx, r in enumerate(rows):
        rec = load_record(Path(r["e18_input_path"]))
        cl = int(r.get("target_chain_label", 0))
        ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
        ref = refs[r["key"]]
        nat_tok = np.array([AA_TO_IDX.get(c, 0) for c in ref["native_sequence"]], dtype=np.int64)
        if len(ch_idx) != len(nat_tok):
            ch_idx = ch_idx[: len(nat_tok)]
        pkt_pos = [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat_tok)]
        feat = structure_to_feature_dict(rec, device, include_ctx48=True)
        with torch.inference_mode():
            enc = model.encode(feat)
            tok_full = _sample_with_cfg(
                model, enc, feat["X"], feat["mask"], feat["mask"].bool() & feat["chain_mask"].bool(),
                samples=10, seed=20261214 + idx, cfg=cfg,
            )
        tok_sub = tok_full[:, ch_idx].detach().cpu().numpy()
        m = sequence_recovery_and_diversity(tok_sub, nat_tok, pkt_pos)
        all_pkt.append(m["pocket_recovery"]); all_chn.append(m["chain_recovery"])
        all_pdiv.append(m["pocket_diversity"]); all_cdiv.append(m["chain_diversity"])
        mod = str(r.get("modality", "unknown"))
        by_mod[mod].append(m["pocket_recovery"])
        if r.get("test_subset") == "T1-RareSupplement-V4":
            rare_pkt.append(m["pocket_recovery"]); rare_chn.append(m["chain_recovery"])
            by_rare_mod[mod].append(m["pocket_recovery"])

    res = {
        "n_all": len(all_pkt),
        "all93_pkt": round(statistics.mean(all_pkt) * 100, 2),
        "all93_chn": round(statistics.mean(all_chn) * 100, 2),
        "all93_div": f"{statistics.mean(all_pdiv)*100:.2f}/{statistics.mean(all_cdiv)*100:.2f}%",
        "rare12_pkt": round(statistics.mean(rare_pkt) * 100, 2) if rare_pkt else 0.0,
        "rare12_chn": round(statistics.mean(rare_chn) * 100, 2) if rare_chn else 0.0,
        "by_modality_93": {k: round(statistics.mean(v) * 100, 2) for k, v in sorted(by_mod.items())},
        "by_modality_rare12": {k: round(statistics.mean(v) * 100, 2) for k, v in sorted(by_rare_mod.items())},
    }
    print(
        f"  [Gen93/Rare12] {tag:22s} | all93={res['all93_pkt']:.2f}/{res['all93_chn']:.2f}% (div={res['all93_div']}) | "
        f"rare12={res['rare12_pkt']:.2f}/{res['rare12_chn']:.2f}% | "
        f"pep={res['by_modality_93'].get('short_peptide',0):.2f}% mlig={res['by_modality_93'].get('multi_ligand',0):.2f}% "
        f"cov={res['by_modality_93'].get('covalent',0):.2f}%",
        flush=True,
    )
    return res


def run_select_stage2(base_root: Path, device: torch.device):
    pure_dir = base_root / "stage2_v4_pure_60k"
    lpin_dir = base_root / "stage2_v4_lightpin_60k"
    summary = {}
    for name, d in (("pure_60k", pure_dir), ("lightpin_60k", lpin_dir)):
        cpath = d / "val_v3_curve.json"
        if not cpath.is_file():
            continue
        curve = json.loads(cpath.read_text(encoding="utf-8"))
        last = curve[-1]
        step50 = next((x for x in curve if int(x.get("step", -1)) == 50000), None)
        best_nov = max(curve[1:], key=lambda x: x.get("novel_fam_pkt_mean", 0.0)) if len(curve) > 1 else last
        best_ov = max(curve[1:], key=lambda x: x["mean"]["pocket_recovery"]) if len(curve) > 1 else last
        summary[name] = {
            "last_step": last["step"],
            "last_pkt": round(last["mean"]["pocket_recovery"] * 100, 2),
            "last_nov": round(last.get("novel_fam_pkt_mean", 0.0) * 100, 2),
            "last_chn": round(last["mean"]["chain_recovery"] * 100, 2),
            "last_gate": last.get("gate_abs_mean", 0.0),
            "last_by_mod": {k: round(v * 100, 2) for k, v in last.get("by_modality_pkt_mean", {}).items()},
            "step50_pkt": round(step50["mean"]["pocket_recovery"] * 100, 2) if step50 else None,
            "step50_nov": round(step50.get("novel_fam_pkt_mean", 0.0) * 100, 2) if step50 else None,
            "best_nov_step": best_nov["step"],
            "best_nov_val": round(best_nov.get("novel_fam_pkt_mean", 0.0) * 100, 2),
            "best_ov_step": best_ov["step"],
            "best_ov_val": round(best_ov["mean"]["pocket_recovery"] * 100, 2),
        }
        print(
            f"[Stage2-V4 Compare] {name:12s} | last({last['step']}): pkt={summary[name]['last_pkt']:.2f}% "
            f"nov={summary[name]['last_nov']:.2f}% chn={summary[name]['last_chn']:.2f}% gate={summary[name]['last_gate']:.4f} | "
            f"50k: pkt={summary[name]['step50_pkt']} nov={summary[name]['step50_nov']} | "
            f"mods={summary[name]['last_by_mod']}",
            flush=True,
        )

    # Default: pure_60k last (clean single-variable V4 data upgrade with full Phase 2B Tier-1 polish)
    # Switch to lightpin_60k only if lightpin beats pure on BOTH overall AND novel_fam by >= +0.30 pp without inflating gate > 0.04
    chosen_name = "pure_60k"
    chosen_ckpt = pure_dir / "stage2_v4_last.pt"
    if "pure_60k" in summary and "lightpin_60k" in summary:
        p, l = summary["pure_60k"], summary["lightpin_60k"]
        if (l["last_nov"] - p["last_nov"] >= 0.30) and (l["last_pkt"] - p["last_pkt"] >= 0.15) and (l["last_gate"] <= 0.04):
            chosen_name = "lightpin_60k"
            chosen_ckpt = lpin_dir / "stage2_v4_last.pt"

    # Quick Gen93/Rare12 check for both Stage 2-V4 checkpoints at standard 3+1
    cfg_3p1 = dict(inside=0.30, outside=0.36, rounds=3, refine_rounds=1, remask_frac=0.20, shell_bonus=0.0)
    gen93_s2 = {}
    for name, ck in (("stage2_v4_pure_60k", pure_dir / "stage2_v4_last.pt"), ("stage2_v4_lightpin_60k", lpin_dir / "stage2_v4_last.pt")):
        if ck.is_file():
            m, _ = load_checkpoint(ck, device)
            gen93_s2[name] = eval_gen93_panel(m, device, cfg_3p1, name)
            del m
            torch.cuda.empty_cache()

    out = {
        "stage2_comparison": summary,
        "gen93_stage2_3p1": gen93_s2,
        "selected_name": chosen_name,
        "selected_ckpt": str(chosen_ckpt),
    }
    (base_root / "selected_stage2.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f">>> SELECTED STAGE 2 FOR ON-POLICY M5: {chosen_name} -> {chosen_ckpt}", flush=True)


def run_cal_seq_evo(m5_ckpt: Path, out_root: Path, device: torch.device, *, cal_mode: str = "tight"):
    from train_v23_evorl_online_modeb import OnlineModeBScorer
    from eval_road_b1_inpainting import build_road_b1_cache, score_inpainting_tokens, summarize_b1_seq_entries

    out_root.mkdir(parents=True, exist_ok=True)
    seq_a_dir = out_root / "road_a_sequences"
    seq_b1_dev_dir = out_root / "road_b1_dev30" / "sequences"
    seq_b1_cat_dir = out_root / "road_b1_cat40" / "sequences"
    for d in (seq_a_dir, seq_b1_dev_dir, seq_b1_cat_dir):
        d.mkdir(parents=True, exist_ok=True)

    model, kind = load_checkpoint(m5_ckpt, device)
    assert kind == "v3_stage2"

    # === 1. Zero-leakage val_v3 diversity calibration ===
    print("=== [Eval 1A] Zero-Leakage val_v3 (294 crystals) Calibration for V4-M5 ===", flush=True)
    val_rows = [json.loads(ln) for ln in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_pre = []
    for r in val_rows:
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, device, include_ctx48=True)
        with torch.inference_mode():
            enc = model.encode(feat)
        native = feat["S"]
        tcl = r["target_chain_labels"]
        sm = (
            feat["mask"].bool()
            & torch.isin(feat["chain_labels"], torch.tensor(tcl, device=device, dtype=torch.long))
            & (native >= 0) & (native < 20)
        )
        ch_idx = torch.nonzero(sm[0], as_tuple=False).flatten().cpu().numpy()
        nat_sub = native[0, ch_idx].cpu().numpy()
        g2l = {int(g): li for li, g in enumerate(ch_idx.tolist())}
        pkt_local = [g2l[int(p)] for p in r["pocket_positions_global"] if int(p) in g2l]
        val_pre.append({
            "subset": r["val_subset"],
            "enc": tuple(t.detach() if torch.is_tensor(t) else t for t in enc),
            "X": feat["X"], "mask": feat["mask"], "design": feat["mask"].bool() & feat["chain_mask"].bool(),
            "ch_idx": ch_idx, "nat_sub": nat_sub, "pkt_local": pkt_local,
        })

    def eval_v3(cfg: dict) -> dict:
        pr, cr, pd, cd, nov_pr = [], [], [], [], []
        for i, v in enumerate(val_pre):
            tok = _sample_with_cfg(model, v["enc"], v["X"], v["mask"], v["design"], samples=10, seed=1000 + i, cfg=cfg)
            sub = tok[:, v["ch_idx"]].detach().cpu().numpy()
            m = sequence_recovery_and_diversity(sub, v["nat_sub"], v["pkt_local"])
            pr.append(m["pocket_recovery"]); cr.append(m["chain_recovery"])
            pd.append(m["pocket_diversity"]); cd.append(m["chain_diversity"])
            if v["subset"] == "val_v3_novel_fam":
                nov_pr.append(m["pocket_recovery"])
        return {
            "pkt_rec": round(statistics.mean(pr) * 100, 2),
            "nov_pkt_rec": round(statistics.mean(nov_pr) * 100, 2),
            "chn_rec": round(statistics.mean(cr) * 100, 2),
            "pkt_div": round(statistics.mean(pd) * 100, 2),
            "chn_div": round(statistics.mean(cd) * 100, 2),
        }

    # Reference targets established strictly on val_v3 (zero test leakage).
    # `tight` caps outside <= 0.37 and 3+1 inside <= 0.30 so pocket diversity does not overheat on transfer.
    if cal_mode == "tight":
        target_pdiv, target_cdiv = 15.10, 20.00
        preset_specs = {
            "v4m5_3p1": (
                dict(rounds=3, refine_rounds=1, remask_frac=0.20, shell_bonus=0.0, conf_mode="max_p", schedule="linear",
                     spatial_r_cut=0.0, spatial_scope="all", remask_mode="stale", remask_no_repeat=False, remask_spatial=False, pocket_remask_bias=0.0),
                [(0.28, 0.35), (0.29, 0.35), (0.29, 0.36), (0.30, 0.36)],
            ),
            "v4m5_sg_8p2": (
                dict(rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="margin", schedule="ramp15",
                     spatial_r_cut=7.0, spatial_scope="all", remask_mode="early_first", remask_no_repeat=True, remask_spatial=True, pocket_remask_bias=0.0),
                [(0.24, 0.36), (0.25, 0.36), (0.25, 0.37), (0.26, 0.36), (0.26, 0.37)],
            ),
            "v4m5_psg_8p2": (
                dict(rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="hybrid_margin", schedule="ramp15",
                     spatial_r_cut=7.0, spatial_scope="scaffold_only", remask_mode="early_first", remask_no_repeat=True, remask_spatial=True, pocket_remask_bias=-0.25),
                [(0.24, 0.36), (0.25, 0.36), (0.25, 0.37), (0.26, 0.37)],
            ),
        }
        dp_lo, dp_hi, dc_lo = -0.45, 0.55, -0.50
    else:
        target_pdiv, target_cdiv = 15.51, 20.50
        preset_specs = {
            "v4m5_3p1": (
                dict(rounds=3, refine_rounds=1, remask_frac=0.20, shell_bonus=0.0, conf_mode="max_p", schedule="linear",
                     spatial_r_cut=0.0, spatial_scope="all", remask_mode="stale", remask_no_repeat=False, remask_spatial=False, pocket_remask_bias=0.0),
                [(0.29, 0.36), (0.30, 0.36), (0.30, 0.37), (0.31, 0.37)],
            ),
            "v4m5_sg_8p2": (
                dict(rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="margin", schedule="ramp15",
                     spatial_r_cut=7.0, spatial_scope="all", remask_mode="early_first", remask_no_repeat=True, remask_spatial=True, pocket_remask_bias=0.0),
                [(0.25, 0.36), (0.26, 0.36), (0.26, 0.37), (0.26, 0.38)],
            ),
            "v4m5_psg_8p2": (
                dict(rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="hybrid_margin", schedule="ramp15",
                     spatial_r_cut=7.0, spatial_scope="scaffold_only", remask_mode="early_first", remask_no_repeat=True, remask_spatial=True, pocket_remask_bias=-0.25),
                [(0.24, 0.36), (0.25, 0.36), (0.25, 0.37), (0.26, 0.37)],
            ),
        }
        dp_lo, dp_hi, dc_lo = -0.35, 99.0, -0.35

    selected_cfgs = {}
    cal_grids = {}
    for pname, (spec, pts) in preset_specs.items():
        grid, chosen, best_sc = [], None, 1e9
        for t_in, t_out in pts:
            c = {"inside": t_in, "outside": t_out, **spec}
            res = eval_v3(c)
            grid.append({"inside": t_in, "outside": t_out, **res})
            print(f"    [val_v3] {pname:14s} ({t_in:.2f}/{t_out:.2f}): pkt={res['pkt_rec']:.2f}% nov={res['nov_pkt_rec']:.2f}% div={res['pkt_div']:.2f}/{res['chn_div']:.2f}%", flush=True)
            dp, dc = res["pkt_div"] - target_pdiv, res["chn_div"] - target_cdiv
            if dp >= dp_lo and dp <= dp_hi and dc >= dc_lo:
                sc = abs(dp) * 1.2 + abs(dc)
                if sc < best_sc:
                    best_sc, chosen = sc, (c, res)
        if chosen is None:
            br = min(grid, key=lambda x: abs(x["pkt_div"] - target_pdiv) * 1.2 + abs(x["chn_div"] - target_cdiv))
            chosen = ({"inside": br["inside"], "outside": br["outside"], **spec}, br)
        selected_cfgs[pname] = chosen[0]
        cal_grids[pname] = grid
        print(f"  >>> SELECTED {pname}: T={chosen[0]['inside']:.2f}/{chosen[0]['outside']:.2f} | val_v3={chosen[1]}", flush=True)

    val_pre.clear()
    torch.cuda.empty_cache()

    # === 2. EnzBench-Dev Stage A (141) ===
    print("\n=== [Eval 1B] EnzBench-Dev Stage A (141) ===", flush=True)
    rows = [json.loads(ln) for ln in DEV_PANEL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {r["key"]: r for r in (json.loads(ln) for ln in DEV_REFS.read_text(encoding="utf-8").splitlines() if ln.strip())}
    mcsa_data = json.loads(DEV_MCSA.read_text(encoding="utf-8"))
    mcsa_nm_map = {e["key"]: [int(p) for p in e["catalytic_positions_0based"]]
                   for e in mcsa_data.get("entries", []) if e.get("modality") != "catalytic_metal" and e.get("catalytic_positions_0based")}
    metal_cat_map = {e["key"]: [int(p) for p in e["catalytic_positions_0based"]]
                     for e in mcsa_data.get("entries", []) if e.get("modality") == "catalytic_metal" and e.get("catalytic_positions_0based")}

    stage_a_summary, seqs_a_map = {}, {}
    for pname, cfg in selected_cfgs.items():
        torch.cuda.synchronize()
        t0 = time.monotonic()
        entries_out, v_seqs = [], {}
        enz_pkt, enz_chn, enz_pdiv, enz_cdiv, post_pkt, nonenz_pkt, mcsa_nm, metal_c = [], [], [], [], [], [], [], []
        by_mod = defaultdict(list)
        for idx, r in enumerate(rows):
            rec = load_record(Path(r["e18_input_path"]))
            mp = json.loads(Path(r["alignment_path"]).read_text(encoding="utf-8"))
            cl = mp["input_chain_order"].index(mp["target_chain"])
            ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
            ref = refs[r["key"]]
            nat_tok = np.array([AA_TO_IDX.get(c, 0) for c in ref["native_sequence"]], dtype=np.int64)
            pkt_pos = [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat_tok)]
            feat = structure_to_feature_dict(rec, device, include_ctx48=True)
            with torch.inference_mode():
                enc = model.encode(feat)
                tok_full = _sample_with_cfg(
                    model, enc, feat["X"], feat["mask"], feat["mask"].bool() & feat["chain_mask"].bool(),
                    samples=10, seed=20261207 + idx, cfg=cfg,
                )
            tok_sub = tok_full[:, ch_idx].detach().cpu().numpy()
            m = sequence_recovery_and_diversity(tok_sub, nat_tok, pkt_pos)
            seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
            entries_out.append({"key": r["key"], "group": r["group"], "modality": r.get("modality", ""), "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)), **m, "sequences": seqs})
            if r["group"] == "enzyme_dev":
                enz_pkt.append(m["pocket_recovery"]); enz_chn.append(m["chain_recovery"])
                enz_pdiv.append(m["pocket_diversity"]); enz_cdiv.append(m["chain_diversity"])
                by_mod[str(r.get("modality", ""))].append(m["pocket_recovery"])
                if r.get("is_post_lmpnn"):
                    post_pkt.append(m["pocket_recovery"])
                if r["key"] in mcsa_nm_map:
                    cpos = [p for p in mcsa_nm_map[r["key"]] if 0 <= p < len(nat_tok)]
                    if cpos:
                        mcsa_nm.append(float((tok_sub[:, cpos] == nat_tok[None, cpos]).mean()))
                if r["key"] in metal_cat_map:
                    cpos = [p for p in metal_cat_map[r["key"]] if 0 <= p < len(nat_tok)]
                    if cpos:
                        metal_c.append(float((tok_sub[:, cpos] == nat_tok[None, cpos]).mean()))
                v_seqs[r["key"]] = seqs
            else:
                nonenz_pkt.append(m["pocket_recovery"])
        torch.cuda.synchronize()
        elapsed = round(time.monotonic() - t0, 1)
        st = {
            "T": f"{cfg['inside']:.2f}/{cfg['outside']:.2f}", "elapsed_s": elapsed,
            "pkt_div": round(statistics.mean(enz_pdiv) * 100, 2), "chn_div": round(statistics.mean(enz_cdiv) * 100, 2),
            "enz81_pkt": round(statistics.mean(enz_pkt) * 100, 2), "enz81_chn": round(statistics.mean(enz_chn) * 100, 2),
            "post12_pkt": round(statistics.mean(post_pkt) * 100, 2), "nonenz60_pkt": round(statistics.mean(nonenz_pkt) * 100, 2),
            "mcsa_nm21": round(statistics.mean(mcsa_nm) * 100, 2), "metal_cat": round(statistics.mean(metal_c) * 100, 2) if metal_c else 0.0,
            "by_modality": {k: round(statistics.mean(v) * 100, 2) for k, v in sorted(by_mod.items())},
        }
        stage_a_summary[pname] = st
        seqs_a_map[pname] = v_seqs
        (seq_a_dir / f"{pname}.json").write_text(json.dumps({"summary": st, "entries": entries_out}, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [RoadA-Seq] {pname:14s} | t={elapsed:4.1f}s | div={st['pkt_div']:.2f}/{st['chn_div']:.2f}% | "
            f"enz81={st['enz81_pkt']:.2f}/{st['enz81_chn']:.2f}% | post12={st['post12_pkt']:.2f}% | "
            f"mcsaNM={st['mcsa_nm21']:.2f}% | mods={st['by_modality']}",
            flush=True,
        )

    # === 3. test_v4_general_93 & rare12 Head-to-Head (V4-M5 vs Original V3-M5) ===
    print("\n=== [Eval 1C] test_v4_general_93 & rare12 Head-to-Head ===", flush=True)
    gen93_summary = {}
    for pname, cfg in selected_cfgs.items():
        gen93_summary[pname] = eval_gen93_panel(model, device, cfg, pname)

    # Also score original V3-M5 on Gen93/Rare12 for exact 1:1 comparison
    orig_model, _ = load_checkpoint(ORIG_V3_M5_CKPT, device)
    orig_cfgs = {
        "orig_v3m5_3p1": dict(inside=0.30, outside=0.36, rounds=3, refine_rounds=1, remask_frac=0.20, shell_bonus=0.0),
        "orig_v3m5_sg_8p2": dict(inside=0.26, outside=0.37, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
                                 conf_mode="margin", schedule="ramp15", spatial_r_cut=7.0, spatial_scope="all",
                                 remask_mode="early_first", remask_no_repeat=True, remask_spatial=True, pocket_remask_bias=0.0),
        "orig_v3m5_psg_8p2": dict(inside=0.25, outside=0.37, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
                                  conf_mode="hybrid_margin", schedule="ramp15", spatial_r_cut=7.0, spatial_scope="scaffold_only",
                                  remask_mode="early_first", remask_no_repeat=True, remask_spatial=True, pocket_remask_bias=-0.25),
    }
    for oname, ocfg in orig_cfgs.items():
        gen93_summary[oname] = eval_gen93_panel(orig_model, device, ocfg, oname)
    del orig_model
    torch.cuda.empty_cache()

    # === 4. Road B-1 Sequences (Dev-35 & CatInpaint-48, K=10) ===
    print("\n=== [Eval 1D] Road B-1 Sequences (Dev-35 & CatInpaint-48, K=10) ===", flush=True)
    b1_seq_summary = {}

    def gen_b1(panel_p: Path, refs_p: Path, man_p: Path, out_dir: Path, tag: str, cfg: dict, locked: bool):
        cache, _ = build_road_b1_cache(panel_p, refs_p, man_p, second_shell_cutoff=6.5)
        t0 = time.monotonic()
        per_entry = []
        for item in cache:
            feat = structure_to_feature_dict(item["rec"], device, include_ctx48=True)
            mask = feat["mask"]
            design = (mask.bool() & feat["chain_mask"].bool()).clone()
            ft = None
            if locked:
                ft = feat["S"].clone()
                for p_full, tok_id in item["fixed_tok_map"].items():
                    design[:, int(p_full)] = False
                    ft[:, int(p_full)] = int(tok_id)
            with torch.inference_mode():
                enc = model.encode(feat)
                tok_full = _sample_with_cfg(
                    model, enc, feat["X"], mask, design,
                    samples=10, seed=20261208 + item["idx"], cfg=cfg, fixed_tokens=ft,
                )
            tok_sub = tok_full[:, item["ch_idx"]].detach().cpu().numpy()
            anchor = item["anchor"]
            m = score_inpainting_tokens(tok_sub, item["native_tok"], anchor, require_locked=locked)
            seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
            per_entry.append({
                "key": anchor["key"], "modality": anchor["modality"], "ec1": anchor["ec1"],
                "family_id": anchor["family_id"], "is_post_lmpnn": anchor["is_post_lmpnn"],
                "length": anchor["length"], "anchor_type": anchor["anchor_type"],
                "fixed_positions_0based": anchor["fixed_positions_0based"], **m, "sequences": seqs,
            })
        summ = summarize_b1_seq_entries(per_entry, tag, round(time.monotonic() - t0, 1))
        (out_dir / f"{tag}.json").write_text(json.dumps({"summary": summ, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
        a = summ["all_anchors"]
        print(
            f"  [B1-Seq] {tag:24s} (n={a['n']}) | lock={a['anchor_lock_rate']*100:.1f}% | "
            f"2nd={a['second_shell_recovery_mean']*100:.2f}% (pol={a['second_shell_polar_retention_mean']*100:.2f}%) | "
            f"uPkt={a['unfixed_pocket_recovery_mean']*100:.2f}% (div={a['unfixed_pocket_diversity_mean']*100:.2f}%)",
            flush=True,
        )
        return a

    b1_jobs = [
        ("v4m5_3p1__unlocked", selected_cfgs["v4m5_3p1"], False),
        ("v4m5_3p1__locked", selected_cfgs["v4m5_3p1"], True),
        ("v4m5_sg_8p2__locked", selected_cfgs["v4m5_sg_8p2"], True),
        ("v4m5_psg_8p2__locked", selected_cfgs["v4m5_psg_8p2"], True),
    ]
    for tag, cfg, is_lk in b1_jobs:
        d_res = gen_b1(DEV_PANEL, DEV_REFS, DEV_B1_MANIFEST, seq_b1_dev_dir, tag, cfg, is_lk)
        c_res = gen_b1(CAT_PANEL, CAT_REFS, CAT_B1_MANIFEST, seq_b1_cat_dir, tag, cfg, is_lk)
        b1_seq_summary[tag] = {"dev35": d_res, "cat48": c_res}

    del model
    torch.cuda.empty_cache()

    # === 5. 4-Judge Evo+Stability on 25 enzymes ===
    print("\n=== [Eval 1E] 4-Judge Evo+Stability (25 Enzymes, K=4) ===", flush=True)
    panel_25 = [json.loads(ln) for ln in EVO_PANEL_25.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scorer = OnlineModeBScorer(device)
    evo_summary = {}
    for pname in selected_cfgs:
        vg_l, pr_l, e3_l, th_tot_l, th_pkt_l, th_scf_l = [], [], [], [], [], []
        for idx_e, it in enumerate(panel_25):
            k = it["key"]
            wt_np = np.array([AA_TO_IDX[ch] for ch in it["sequence"]], dtype=np.int64)
            L = len(wt_np)
            pkt_bool = np.zeros(L, dtype=bool)
            for p in it["pkt_0"]:
                if 0 <= p < L:
                    pkt_bool[p] = True
            pos_arange = np.arange(L)
            pos_w = np.where(pkt_bool, 2.0, 1.0); pos_w = pos_w / pos_w.sum()
            with np.load(EVO_CACHE_25 / f"{k}.npz") as z:
                vg_tab, th_tab = z["vespag_v2"].astype(np.float32), z["thermompnn25"].astype(np.float32)
                prosst_ss, esm3_st = z["prosst_ss"], z["esm3_st"]
            arr = np.array([[AA_TO_IDX[ch] for ch in s] for s in seqs_a_map[pname][k][:4]], dtype=np.int64)
            pr_m, e3_m = scorer.score_group_online(
                torch.from_numpy(arr).long().to(device), prosst_ss, esm3_st, pkt_bool, np.random.default_rng(20261207 + idx_e)
            )
            vg_v, th_t, th_p, th_s = [], [], [], []
            for row in arr:
                vg_v.append(float((vg_tab[pos_arange, row] * pos_w).sum()))
                mut = row != wt_np
                ma, mp, ms = np.where(mut)[0], np.where(mut & pkt_bool)[0], np.where(mut & ~pkt_bool)[0]
                th_t.append(float(th_tab[ma, row[ma]].sum()) if len(ma) else 0.0)
                th_p.append(float(th_tab[mp, row[mp]].sum()) if len(mp) else 0.0)
                th_s.append(float(th_tab[ms, row[ms]].sum()) if len(ms) else 0.0)
            vg_l.append(statistics.mean(vg_v)); pr_l.append(float(pr_m.mean())); e3_l.append(float(e3_m.mean()))
            th_tot_l.append(statistics.mean(th_t)); th_pkt_l.append(statistics.mean(th_p)); th_scf_l.append(statistics.mean(th_s))
        er = {
            "vespag_w": round(statistics.mean(vg_l), 4), "prosst_3d": round(statistics.mean(pr_l), 4),
            "esm3_3d": round(statistics.mean(e3_l), 4), "thermo_total": round(statistics.mean(th_tot_l), 2),
            "thermo_pocket": round(statistics.mean(th_pkt_l), 2), "thermo_scaffold": round(statistics.mean(th_scf_l), 2),
        }
        evo_summary[pname] = er
        sa = stage_a_summary[pname]
        print(
            f"  [Evo4] {pname:14s} | div={sa['pkt_div']:.2f}/{sa['chn_div']:.2f}% | mcsa={sa['mcsa_nm21']:.2f}% | "
            f"VG={er['vespag_w']:+.4f} | ProSST={er['prosst_3d']:+.4f} | ESM3={er['esm3_3d']:+.4f} | "
            f"ThTot={er['thermo_total']:+6.2f} (scf={er['thermo_scaffold']:+5.2f})",
            flush=True,
        )

    out_p = out_root / "cal_seq_evo_summary.json"
    out_p.write_text(
        json.dumps({
            "ckpt": str(m5_ckpt), "selected_cfgs": selected_cfgs, "cal_grids": cal_grids,
            "stage_a_141": stage_a_summary, "gen93_rare12": gen93_summary,
            "evo4_25": evo_summary, "b1_seq": b1_seq_summary,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"=== STAGE cal_seq_evo COMPLETE -> {out_p} ===", flush=True)


def _boot_ci(xs, ys, n_boot=10000, seed=42):
    diffs = np.asarray(xs, dtype=float) - np.asarray(ys, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(diffs)), "mean_diff": round(float(diffs.mean()), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "sig_p05": bool(lo > 0 or hi < 0)}


def _run_protenix_cli(todo_jobs: list[dict], work_dir: Path, pred_out: Path, n_samples: int = 5):
    pred_out.mkdir(parents=True, exist_ok=True)
    if not todo_jobs:
        return
    in_json = work_dir / "protenix_inputs.json"
    in_json.write_text(json.dumps(todo_jobs, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["PROTENIX_ROOT_DIR"] = str(PTX_ROOT)
    env["TORCH_HOME"] = str(TORCH_CACHE)
    env["LAYERNORM_TYPE"] = "torch"
    env["PATH"] = f"{PTX_BIN.parent}:{env.get('PATH', '')}"
    cmd = [
        str(PTX_BIN), "pred", "-i", str(in_json), "-o", str(pred_out),
        "-n", "protenix_mini_ism_v0.5.0", "-s", "101", "-e", str(n_samples), "-d", "bf16",
        "--use_msa", "false", "--use_template", "false", "--trimul_kernel", "torch", "--triatt_kernel", "torch",
        "--use_default_params", "true",
    ]
    proc = subprocess.run(cmd, env=env, cwd=str(work_dir), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Protenix failed in {work_dir} with rc={proc.returncode}")


def _load_road_a_nat():
    from eval_enzbench_dev_3d import load_panel_and_refs, target_chain_indices
    from eval_road_a_v31_audit import parse_native_hetatm_entities

    rows, refs = load_panel_and_refs(DEV_PANEL, DEV_REFS)
    rows_by_key = {r["key"]: r for r in rows if r["group"] == "enzyme_dev"}
    wt = json.loads(DEV_WT_SUM.read_text(encoding="utf-8"))
    foldable_62 = [x["key"] for x in wt["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80]
    base_inp_62 = {j["name"]: j for j in json.loads(DEV_WT_INP.read_text(encoding="utf-8"))}

    nat_62 = {}
    for k in foldable_62:
        r = rows_by_key[k]
        rec = load_record(Path(r["e18_input_path"]))
        ch_idx = target_chain_indices(r, rec)
        nat_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        nat_y = np.asarray(rec["Y"], dtype=np.float64)
        if "Y_m" in rec:
            nat_y = nat_y[np.asarray(rec["Y_m"], dtype=np.float64) > 0.5]
        pkt_idx = [int(p) for p in refs[k]["pocket_positions"]]
        nat_ents = parse_native_hetatm_entities(Path(r["backbone_pdb_path"]))
        nat_62[k] = (nat_ca, pkt_idx, nat_y, nat_ents, r["modality"])
    return foldable_62, base_inp_62, nat_62


def _score_road_a_one(mname: str, ptx_root_dir: Path, seq_a_dir: Path, foldable_62, base_inp_62, nat_62, run_fold: bool):
    from eval_enzbench_dev_3d import eval_protenix_best_sample, kabsch_full, thermal_guard
    from eval_road_a_v31_audit import compute_clashes, match_ligand_entities, parse_cif_full

    m_json = ptx_root_dir / f"{mname}.json"
    work_dir = ptx_root_dir / mname
    pred_out = work_dir / "preds"
    if run_fold:
        check_cached_context(work_dir, base_inp_62)
    if run_fold and not m_json.is_file():
        thermal_guard()
        sdata = json.loads((seq_a_dir / f"{mname}.json").read_text(encoding="utf-8"))
        seq_map = {e["key"]: e["sequences"][:2] for e in sdata["entries"] if e["group"] == "enzyme_dev"}
        pred_out.mkdir(parents=True, exist_ok=True)
        todo = []
        for k in foldable_62:
            for si, seq in enumerate(seq_map[k]):
                jn = f"{k}__s{si}"
                if not list((pred_out / jn).rglob("*_sample_4.cif")):
                    e = json.loads(json.dumps(base_inp_62[k]))
                    e["name"] = jn
                    e["sequences"][0]["proteinChain"]["sequence"] = seq
                    todo.append(e)
        save_context_keys(work_dir, base_inp_62, foldable_62)
        print(f"  [RoadA Protenix:{mname}] Folding {len(todo)}/{len(foldable_62)*2} complexes ...", flush=True)
        _run_protenix_cli(todo, work_dir, pred_out, n_samples=5)

        per_enz = []
        for k in foldable_62:
            nat_ca, pkt_idx, nat_y, _, mod = nat_62[k]
            srecs = []
            for si in range(2):
                rec = eval_protenix_best_sample(pred_out, f"{k}__s{si}", nat_ca, pkt_idx, nat_y, n_samples=5)
                if rec is not None:
                    rec["sample_idx"] = si
                    srecs.append(rec)
            per_enz.append({"key": k, "modality": mod, "samples": srecs})
        m_json.write_text(json.dumps({"per_enzyme": per_enz}, indent=2) + "\n", encoding="utf-8")

    md = json.loads(m_json.read_text(encoding="utf-8"))
    per_key = {}
    for enz in md["per_enzyme"]:
        k = enz["key"]
        if k not in nat_62:
            continue
        nat_ca, pkt_idx, _, nat_ents, mod = nat_62[k]
        sm = []
        for srec in enz["samples"]:
            si, bs = srec["sample_idx"], srec["best_sample"]
            cifs = sorted((pred_out / f"{k}__s{si}").rglob(f"*_sample_{bs}.cif"))
            if not cifs:
                continue
            ca_p, prot_h, pred_ents = parse_cif_full(cifs[0])
            if len(ca_p) != len(nat_ca) or not pred_ents or not nat_ents:
                continue
            _, R_pkt, tp_p, tq_p, _, _ = kabsch_full(ca_p[pkt_idx], nat_ca[pkt_idx]) if len(pkt_idx) >= 4 else kabsch_full(ca_p, nat_ca)
            _, R_glb, tp_g, tq_g, _, _ = kabsch_full(ca_p, nat_ca)
            pe_pkt = [{**e, "coords": (e["coords"] - tp_p) @ R_pkt.T + tq_p, "centroid": ((e["coords"] - tp_p) @ R_pkt.T + tq_p).mean(0)} for e in pred_ents]
            pe_glb = [{**e, "coords": (e["coords"] - tp_g) @ R_glb.T + tq_g, "centroid": ((e["coords"] - tp_g) @ R_glb.T + tq_g).mean(0)} for e in pred_ents]
            _, pkt_rmsds = match_ligand_entities(pe_pkt, nat_ents)
            glb_shifts, _ = match_ligand_entities(pe_glb, nat_ents)
            _, noncov_cl = compute_clashes(prot_h, pred_ents, mod, cutoff=2.0)
            lrmsd = float(np.mean(pkt_rmsds)) if pkt_rmsds else float("nan")
            emax = float(np.max(glb_shifts)) if glb_shifts else float("nan")
            sc_tm, sc_rmsd, pkt_g, pkt_l = float(srec["scTM"]), float(srec["scRMSD"]), float(srec["pkt_global"]), float(srec["pkt_local"])
            sm.append({
                "scTM": sc_tm, "scRMSD": sc_rmsd, "pkt_global": pkt_g, "pkt_local": pkt_l,
                "ipTM": float(srec.get("ipTM", 0.0)),
                "pass_phys_strict": float(bool(srec.get("pass_phys_strict"))) * 100.0,
                "lig_rmsd_pkt": lrmsd,
                "pass_lig_rmsd3": float(sc_tm >= 0.80 and np.isfinite(lrmsd) and lrmsd <= 3.0) * 100.0,
                "clash_free": float(noncov_cl == 0) * 100.0,
                "quad_strict_v31": float(sc_tm >= 0.80 and pkt_g <= 2.0 and np.isfinite(lrmsd) and lrmsd <= 3.0 and noncov_cl == 0) * 100.0,
                "all_ents_3A": float(sc_tm >= 0.80 and np.isfinite(emax) and emax <= 3.0) * 100.0,
                "modality": mod,
            })
        if sm:
            per_key[k] = {mk: float(np.nanmean([x[mk] for x in sm])) for mk in sm[0] if mk != "modality"}
            per_key[k]["modality"] = mod
    return per_key


def run_fold_road_a(out_root: Path):
    foldable_62, base_inp_62, nat_62 = _load_road_a_nat()
    ptx_dir = out_root / "road_a_protenix_62"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    seq_a_dir = out_root / "road_a_sequences"
    for v in ("v4m5_3p1", "v4m5_sg_8p2", "v4m5_psg_8p2"):
        _score_road_a_one(v, ptx_dir, seq_a_dir, foldable_62, base_inp_62, nat_62, run_fold=True)
    print("=== Road A 62-Enzyme Protenix COMPLETE ===", flush=True)


def _fold_b1_one(panel_p, refs_p, man_p, wt_sum_p, wt_inp_p, wt_cif_p, seq_dir, ptx_dir, cond: str):
    from eval_enzbench_dev_3d import thermal_guard
    from eval_road_a_v31_audit import parse_native_hetatm_entities
    from eval_road_b1_inpainting import build_road_b1_cache, eval_b1_protenix_best_sample, parse_cif_backbone_and_heavy

    ptx_dir.mkdir(parents=True, exist_ok=True)
    res_json = ptx_dir / f"{cond}.json"
    work = ptx_dir / cond
    b_inp = {j["name"]: j for j in json.loads(wt_inp_p.read_text(encoding="utf-8"))}
    check_cached_context(work, b_inp)
    if res_json.is_file():
        return json.loads(res_json.read_text(encoding="utf-8"))["per_enzyme"]
    thermal_guard()
    cache, _ = build_road_b1_cache(panel_p, refs_p, man_p, second_shell_cutoff=6.5)
    wt_s = json.loads(wt_sum_p.read_text(encoding="utf-8"))
    fold_set = {x["key"] for x in wt_s["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80}
    b1_fold = [it for it in cache if it["anchor"]["key"] in fold_set and it["anchor"]["key"] in b_inp]
    nat_ents_m = {it["anchor"]["key"]: parse_native_hetatm_entities(Path(it["row"]["backbone_pdb_path"])) for it in b1_fold}
    wt_heavy_m = {}
    for it in b1_fold:
        k = it["anchor"]["key"]
        cifs = sorted((wt_cif_p / k).rglob("*_sample_0.cif"))
        if cifs:
            _, wh, _, _ = parse_cif_backbone_and_heavy(cifs[0])
            wt_heavy_m[k] = wh

    sdata = json.loads((seq_dir / f"{cond}.json").read_text(encoding="utf-8"))
    seq_by_k = {e["key"]: e["sequences"][:4] for e in sdata["entries"]}
    pred_out = work / "preds"
    pred_out.mkdir(parents=True, exist_ok=True)
    all_jobs, todo = [], []
    for it in b1_fold:
        k = it["anchor"]["key"]
        for si, seq in enumerate(seq_by_k[k]):
            jn = f"{k}__s{si}"
            all_jobs.append((it, si, jn))
            if not list((pred_out / jn).rglob("*_sample_4.cif")):
                e = json.loads(json.dumps(b_inp[k]))
                e["name"] = jn
                e["sequences"][0]["proteinChain"]["sequence"] = seq
                todo.append(e)
    save_context(work, b_inp, all_jobs)
    print(f"  [B1 Protenix:{cond}] Folding {len(todo)}/{len(all_jobs)} complexes ...", flush=True)
    _run_protenix_cli(todo, work, pred_out, n_samples=5)

    by_k = defaultdict(list)
    for it, si, jn in all_jobs:
        k = it["anchor"]["key"]
        rec = eval_b1_protenix_best_sample(
            pred_out,
            jn,
            it,
            nat_ents_m[k],
            5,
            wt_res_heavy=wt_heavy_m.get(k),
            expected_entities=entity_count(b_inp[k]),
        )
        if rec is not None:
            rec["sample_idx"] = si
            by_k[k].append(rec)
    per_enz = [{"key": it["anchor"]["key"], "samples": by_k[it["anchor"]["key"]]} for it in b1_fold if by_k[it["anchor"]["key"]]]
    quality = quality_report(
        {cond: index_families(per_enz)},
        k=4,
        trajectories=5,
        expected_keys=[it["anchor"]["key"] for it in b1_fold],
    )
    res_json.write_text(json.dumps({"summary": {"name": cond, "k_per_enzyme": 4, "ode_samples": 5, "quality": quality}, "per_enzyme": per_enz}, indent=2) + "\n", encoding="utf-8")
    return per_enz


def run_fold_road_b1(out_root: Path):
    for cond in ("v4m5_3p1__unlocked", "v4m5_3p1__locked", "v4m5_sg_8p2__locked", "v4m5_psg_8p2__locked"):
        _fold_b1_one(DEV_PANEL, DEV_REFS, DEV_B1_MANIFEST, DEV_WT_SUM, DEV_WT_INP, DEV_WT_CIF,
                     out_root / "road_b1_dev30" / "sequences", out_root / "road_b1_dev30" / "protenix_k4", cond)
        _fold_b1_one(CAT_PANEL, CAT_REFS, CAT_B1_MANIFEST, CAT_WT_SUM, CAT_WT_INP, CAT_WT_CIF,
                     out_root / "road_b1_cat40" / "sequences", out_root / "road_b1_cat40" / "protenix_k4", cond)
    print("=== Road B-1 70-Family Protenix COMPLETE ===", flush=True)


def run_summarize(out_root: Path):
    foldable_62, base_inp_62, nat_62 = _load_road_a_nat()
    ptx_a_dir = out_root / "road_a_protenix_62"
    seq_a_dir = out_root / "road_a_sequences"

    road_a_maps = {
        "official_ar": _score_road_a_one("official_ar", ROAD_A_BASE_PTX, seq_a_dir, foldable_62, base_inp_62, nat_62, False),
        "orig_v3m5_warm_8p2": _score_road_a_one("v3_m5_warm_8p2", ROAD_A_BASE_PTX, seq_a_dir, foldable_62, base_inp_62, nat_62, False),
        "orig_v3m5_sg_8p2": _score_road_a_one("sg_8p2_cal", SG_PREV_ROOT / "road_a_protenix_62", seq_a_dir, foldable_62, base_inp_62, nat_62, False),
        "orig_v3m5_psg_8p2": _score_road_a_one("v4_psg_hybrid_protrem", PSG_PREV_ROOT / "road_a_protenix_62", seq_a_dir, foldable_62, base_inp_62, nat_62, False),
    }
    for vn in ("v4m5_3p1", "v4m5_sg_8p2", "v4m5_psg_8p2"):
        if (ptx_a_dir / f"{vn}.json").is_file():
            road_a_maps[vn] = _score_road_a_one(vn, ptx_a_dir, seq_a_dir, foldable_62, base_inp_62, nat_62, False)

    common_62 = sorted(set.intersection(*(set(v.keys()) for v in road_a_maps.values())))
    print(f"\n================ ROAD A TRUE-HOLO 3D + EVAL v3.1 (n={len(common_62)}) ================", flush=True)
    road_a_sum = {}
    for mname, mp in road_a_maps.items():
        ml_k = [k for k in common_62 if mp[k]["modality"] == "multi_ligand"]
        s = {
            "scTM": round(float(np.mean([mp[k]["scTM"] for k in common_62])), 4),
            "scRMSD": round(float(np.mean([mp[k]["scRMSD"] for k in common_62])), 3),
            "pktG": round(float(np.mean([mp[k]["pkt_global"] for k in common_62])), 3),
            "pktL": round(float(np.mean([mp[k]["pkt_local"] for k in common_62])), 3),
            "ipTM": round(float(np.mean([mp[k]["ipTM"] for k in common_62])), 4),
            "physStrict": round(float(np.mean([mp[k]["pass_phys_strict"] for k in common_62])), 2),
            "ligRMSD_med": round(float(np.nanmedian([mp[k]["lig_rmsd_pkt"] for k in common_62])), 2),
            "ligRMSD_le3": round(float(np.mean([mp[k]["pass_lig_rmsd3"] for k in common_62])), 2),
            "clashFree": round(float(np.mean([mp[k]["clash_free"] for k in common_62])), 2),
            "quadStrict_v31": round(float(np.mean([mp[k]["quad_strict_v31"] for k in common_62])), 2),
            "multiLig_all3A": round(float(np.mean([mp[k]["all_ents_3A"] for k in ml_k])), 2),
        }
        road_a_sum[mname] = s
        print(
            f"  {mname:20s} | scTM={s['scTM']:.4f} scRMSD={s['scRMSD']:.3f} pktG/L={s['pktG']:.3f}/{s['pktL']:.3f} "
            f"ipTM={s['ipTM']:.4f} phys={s['physStrict']:5.2f}% | ligR<=3={s['ligRMSD_le3']:5.2f}% clF={s['clashFree']:5.2f}% "
            f"QuadV31={s['quadStrict_v31']:5.2f}% mLig={s['multiLig_all3A']:5.2f}%",
            flush=True,
        )

    def _to_70_map(d1_list, d2_list):
        mp = index_families(d1_list, "dev_")
        mp.update(index_families(d2_list, "cat_"))
        return mp

    b1_70 = {
        "official_ar__unlocked": _to_70_map(
            json.loads((DEV_B1_BASE_PTX / "official_ar__unlocked.json").read_text())["per_enzyme"],
            json.loads((CAT_B1_BASE_PTX / "official_ar__unlocked.json").read_text())["per_enzyme"],
        ),
        "official_ar__locked": _to_70_map(
            json.loads((DEV_B1_BASE_PTX / "official_ar__locked.json").read_text())["per_enzyme"],
            json.loads((CAT_B1_BASE_PTX / "official_ar__locked.json").read_text())["per_enzyme"],
        ),
        "orig_v3m5_3p1__locked": _to_70_map(
            json.loads((DEV_B1_BASE_PTX / "m5_3p1__locked.json").read_text())["per_enzyme"],
            json.loads((CAT_B1_BASE_PTX / "m5_3p1__locked.json").read_text())["per_enzyme"],
        ),
        "orig_v3m5_sg_8p2__locked": _to_70_map(
            json.loads((SG_PREV_ROOT / "road_b1_dev30" / "protenix_k4" / "sg_8p2_cal__locked.json").read_text())["per_enzyme"],
            json.loads((SG_PREV_ROOT / "road_b1_cat40" / "protenix_k4" / "sg_8p2_cal__locked.json").read_text())["per_enzyme"],
        ),
        "orig_v3m5_psg_8p2__locked": _to_70_map(
            json.loads((PSG_PREV_ROOT / "road_b1_dev30" / "protenix_k4" / "v4_psg_hybrid_protrem__locked.json").read_text())["per_enzyme"],
            json.loads((PSG_PREV_ROOT / "road_b1_cat40" / "protenix_k4" / "v4_psg_hybrid_protrem__locked.json").read_text())["per_enzyme"],
        ),
    }

    dev_new = out_root / "road_b1_dev30" / "protenix_k4"
    cat_new = out_root / "road_b1_cat40" / "protenix_k4"
    new_conds = []
    for cond in ("v4m5_3p1__unlocked", "v4m5_3p1__locked", "v4m5_sg_8p2__locked", "v4m5_psg_8p2__locked"):
        df, cf = dev_new / f"{cond}.json", cat_new / f"{cond}.json"
        if df.is_file() and cf.is_file():
            b1_70[cond] = _to_70_map(json.loads(df.read_text())["per_enzyme"], json.loads(cf.read_text())["per_enzyme"])
            new_conds.append(cond)

    b1_keys = sorted(set.intersection(*(set(v.keys()) for v in b1_70.values())))
    b1_metrics = ["scTM", "pkt_global", "motif_bb_global_rmsd", "motif_cb_global_rmsd", "lig_rmsd_pkt", "clash_free", "pass_phys_strict", "pass_catalytic_strict"]

    def _get_m(e, m):
        vals = [float(s[m]) for s in e["samples"] if s.get(m) is not None]
        if not vals:
            return None
        v = float(np.mean(vals))
        return v * 100.0 if m in ("clash_free", "pass_phys_strict", "pass_catalytic_strict") else v

    print(f"\n================ ROAD B-1 POOLED 70 FAMILIES (n={len(b1_keys)}, K=4) ================", flush=True)
    b1_sum = {}
    for c, mp in b1_70.items():
        vals = {m: round(float(np.mean([_get_m(mp[k], m) for k in b1_keys if _get_m(mp[k], m) is not None])), 4) for m in b1_metrics}
        b1_sum[c] = vals
        print(
            f"  {c:28s} | scTM={vals['scTM']:.4f} pktG={vals['pkt_global']:.3f} mBB={vals['motif_bb_global_rmsd']:.3f} "
            f"mCB={vals['motif_cb_global_rmsd']:.3f} ligR={vals['lig_rmsd_pkt']:.3f} clF={vals['clash_free']:.1f}% "
            f"phys={vals['pass_phys_strict']:.1f}% catS={vals['pass_catalytic_strict']:.1f}%",
            flush=True,
        )

    b1_diffs = {}
    compare_pairs = [
        ("v4m5_3p1__locked vs official_ar__locked [70]", "v4m5_3p1__locked", "official_ar__locked"),
        ("v4m5_3p1__locked vs orig_v3m5_3p1__locked [70]", "v4m5_3p1__locked", "orig_v3m5_3p1__locked"),
        ("v4m5_3p1 L-U [70]", "v4m5_3p1__locked", "v4m5_3p1__unlocked"),
        ("v4m5_sg_8p2__locked vs orig_v3m5_sg_8p2__locked [70]", "v4m5_sg_8p2__locked", "orig_v3m5_sg_8p2__locked"),
        ("v4m5_psg_8p2__locked vs official_ar__locked [70]", "v4m5_psg_8p2__locked", "official_ar__locked"),
        ("v4m5_psg_8p2__locked vs orig_v3m5_psg_8p2__locked [70]", "v4m5_psg_8p2__locked", "orig_v3m5_psg_8p2__locked"),
    ]
    for title, c1, c2 in compare_pairs:
        if c1 not in b1_70 or c2 not in b1_70:
            continue
        b1_diffs[title] = {}
        print(f"\n--- {title} ---", flush=True)
        for m in b1_metrics:
            pairs = [(_get_m(b1_70[c1][k], m), _get_m(b1_70[c2][k], m)) for k in b1_keys]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            res = _boot_ci([a for a, _ in pairs], [b for _, b in pairs])
            b1_diffs[title][m] = res
            star = "*" if res["sig_p05"] else ""
            print(f"  {m:22s}: {res['mean_diff']:+.4f}{star:1s}  CI95=[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]", flush=True)

    # Direct DiD for v4m5_3p1 vs official_ar
    if "v4m5_3p1__locked" in b1_70 and "v4m5_3p1__unlocked" in b1_70:
        b1_diffs["DiD v4m5_3p1 vs official_ar [70]"] = {}
        print("\n--- DiD (v4m5_3p1 L-U) - (AR L-U) [70] ---", flush=True)
        for m in b1_metrics:
            xs, ys = [], []
            for k in b1_keys:
                a1, a0 = _get_m(b1_70["v4m5_3p1__locked"][k], m), _get_m(b1_70["v4m5_3p1__unlocked"][k], m)
                b1, b0 = _get_m(b1_70["official_ar__locked"][k], m), _get_m(b1_70["official_ar__unlocked"][k], m)
                if None not in (a1, a0, b1, b0):
                    xs.append(a1 - a0); ys.append(b1 - b0)
            res = _boot_ci(xs, ys)
            b1_diffs["DiD v4m5_3p1 vs official_ar [70]"][m] = res
            star = "*" if res["sig_p05"] else ""
            print(f"  {m:22s}: {res['mean_diff']:+.4f}{star:1s}  CI95=[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]", flush=True)

    b1_quality = quality_report(b1_70, k=4, trajectories=5)
    fk = b1_quality["family_keys"]
    print(
        f"  [Road B-1 Quality] aligned={len(fk['aligned'])} mismatch={len(fk['mismatch'])} "
        f"incomplete={len(fk['incomplete'])} unknown={len(fk['unknown'])}",
        flush=True,
    )
    out_p = out_root / "v4data_m5_final_report.json"
    out_p.write_text(
        json.dumps(
            {
                "road_a_62": road_a_sum,
                "road_b1_70_quality": b1_quality,
                "road_b1_70_means": b1_sum,
                "road_b1_70_diffs": b1_diffs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n=== ALL V4-DATA M5 EVALUATION COMPLETE -> {out_p} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select_stage2", "cal_seq_evo", "fold_road_a", "fold_road_b1", "summarize"], required=True)
    ap.add_argument("--base-root", type=Path, default=Path("/data_raid2/yxhuang/v3_v4data_20261214"))
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=Path("/data_raid2/yxhuang/v3_v4data_20261214/eval_v4m5"))
    ap.add_argument("--cal-mode", choices=["tight", "legacy"], default="tight")
    args = ap.parse_args()
    if args.stage == "select_stage2":
        run_select_stage2(args.base_root, torch.device("cuda:0"))
    elif args.stage == "cal_seq_evo":
        assert args.ckpt is not None and args.ckpt.is_file(), f"Missing --ckpt: {args.ckpt}"
        run_cal_seq_evo(args.ckpt, args.out_root, torch.device("cuda:0"), cal_mode=args.cal_mode)
    elif args.stage == "fold_road_a":
        run_fold_road_a(args.out_root)
    elif args.stage == "fold_road_b1":
        run_fold_road_b1(args.out_root)
    else:
        run_summarize(args.out_root)


if __name__ == "__main__":
    main()
