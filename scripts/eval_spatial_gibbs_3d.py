#!/usr/bin/env python3
"""Diversity-Calibrated (val_v3) + True-Holo 3D Verification of Zero-Retrain Spatial-Gibbs ReMDM
on Locked V3-M5 (On-Policy) Weights.

Stages:
  --stage cal_evo  (mlip env):
      1. Zero-leakage diversity calibration of `sg_8p2` strictly on `val_v3` (294 crystals) against
         `base_warm_8p2` (0.26/0.32).
      2. EnzBench-Dev 141 Stage-A + 25-enzyme 4-Judge Evo+Stability audit for `sg_8p2_cal` & `sg_8p4`.
      3. Road B-1 locked sequence generation (`K=10`) for `sg_8p2_cal` (Dev-35 + CatInpaint-48) and
         `base_warm_8p2` (CatInpaint-48; Dev-35 already cached).
  --stage fold_3d  (rlpt env):
      1. Road A 62-enzyme True-Holo Protenix-Mini-ISM v0.5.0 (-e 5, K=2) + Eval v3.1 physical audit
         for `sg_8p2_cal` and `sg_8p4`, paired bootstrap vs cached `official_ar` & `v3_m5_warm_8p2`.
      2. Road B-1 70-family (`Dev 30` + `CatInpaint 40`, Locked, K=4) True-Holo Protenix-Mini-ISM
         comparison: `official_ar` vs `v3_m5_3p1` vs `v3_m5_8p2_base` vs `v3_m5_8p2_sg_cal`.

Strictly NEVER touches sealed EnzBench-Blind or any model weights.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
import math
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

V3_M5_CKPT = Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206/v3_stage2_m5_onpolicy/v3_stage2_m5_last.pt")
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

EVO_PANEL_25 = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/evoqm_25/panel_25.jsonl")
EVO_CACHE_25 = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/evoqm_25/cache_25")
ROAD_A_BASE_PTX = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/protenix_ism_62")
DEV_B1_BASE_PTX = Path("/data_raid2/yxhuang/road_b1_attribution_20261208/protenix_k4")
CAT_B1_BASE_PTX = Path("/data_raid2/yxhuang/catinpaint_v1_eval_20261209/protenix_k4")

PTX_BIN = Path("/data_raid2/lyzhao/envs/protenix/bin/protenix")
PTX_ROOT = Path("/data_raid2/lyzhao/cache/protenix")
TORCH_CACHE = Path("/data_raid2/lyzhao/cache/torch")
OUT_ROOT = Path("/data_raid2/yxhuang/spatial_gibbs_3d_verify_20261211")


def _select_spatial_nms(score, eligible, adj_f, quota: int, penalty: float = 10.0):
    S, L = score.shape
    if quota <= 0:
        return torch.zeros_like(eligible)
    elig_cnt = int(eligible[0].sum().item())
    if quota >= elig_cnt:
        return eligible.clone()
    chosen = torch.zeros_like(eligible)
    cur = score.masked_fill(~eligible, -1e9).clone()
    s_idx = torch.arange(S, device=score.device)
    for _ in range(quota):
        idx = cur.argmax(dim=-1)
        chosen[s_idx, idx] = True
        cur[s_idx, idx] = -1e9
        cur.sub_(adj_f[idx] * penalty)
    return chosen & eligible


@torch.inference_mode()
def sample_v3_spatial_gibbs(
    model,
    encoded,
    X_backbone: torch.Tensor,
    mask: torch.Tensor,
    design: torch.Tensor,
    *,
    samples: int = 10,
    inside: float = 0.26,
    outside: float = 0.35,
    rounds: int = 8,
    refine_rounds: int = 2,
    remask_frac: float = 0.20,
    shell_bonus: float = -0.15,
    seed: int = 0,
    use_bf16: bool = True,
    conf_mode: str = "margin",
    schedule: str = "ramp15",
    spatial_r_cut: float = 7.0,
    remask_mode: str = "early_first",
    remask_no_repeat: bool = True,
    remask_spatial: bool = True,
    fixed_tokens: torch.Tensor | None = None,
):
    """Self-loop-free 3D Spatial-NMS Block-Gibbs ReMDM sampler (supports fixed-anchor inpainting)."""
    base = model.base if hasattr(model, "base") else model
    h_V, h_E, E_idx, vcb_emb, shell = encoded
    device = h_V.device
    gen = torch.Generator(device=device).manual_seed(seed)

    enc_exp = (
        h_V.expand(samples, *h_V.shape[1:]),
        h_E.expand(samples, *h_E.shape[1:]),
        E_idx.expand(samples, *E_idx.shape[1:]),
        vcb_emb.expand(samples, *vcb_emb.shape[1:]) if vcb_emb is not None else None,
        shell.expand(samples, *shell.shape[1:]),
    )
    mask_exp = mask.expand(samples, -1)
    design_exp = design.expand(samples, -1)
    L_des = design_exp.sum(-1)
    L_des_int = int(L_des[0].item())
    L_mask = mask_exp.bool().sum(-1).clamp_min(1).float()

    temp = torch.where(shell[0], inside, outside)[None, :, None]
    priority_bonus = shell.float() * shell_bonus

    adj_f = None
    if spatial_r_cut > 0.0 or remask_spatial:
        rc = spatial_r_cut if spatial_r_cut > 0.0 else 7.0
        ca = X_backbone[0, :, 1, :].float()
        dmat = torch.cdist(ca, ca)
        adj_f = ((dmat < rc) & (dmat > 1e-4)).float()

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else nullcontext()
    )

    state = torch.full_like(design_exp, base.mask_token, dtype=torch.long)
    fixed_mask = mask_exp.bool() & ~design_exp
    has_fixed = fixed_tokens is not None and bool(fixed_mask.any())
    if has_fixed:
        ft = fixed_tokens.to(device=device, dtype=torch.long)
        if ft.dim() == 1:
            ft = ft.unsqueeze(0)
        state = torch.where(fixed_mask, ft.expand(samples, -1), state)

    birth_p = torch.ones((samples, mask.shape[1]), device=device, dtype=torch.float32)
    birth_round = torch.zeros((samples, mask.shape[1]), device=device, dtype=torch.long)
    last_probs = None

    for r in range(1, rounds + 1):
        known_des = design_exp & state.ne(base.mask_token)
        if has_fixed:
            clock = (mask_exp.bool() & state.ne(base.mask_token)).sum(-1).float() / L_mask
        else:
            clock = known_des.sum(-1).float() / L_des.clamp_min(1).float()
        with amp_ctx:
            logits = base.decode(enc_exp, mask_exp, state, clock).float()
        probs = logits.softmax(-1)
        if conf_mode == "margin":
            top2 = probs.topk(2, dim=-1).values
            raw_conf = top2[..., 0] - top2[..., 1]
        else:
            raw_conf = probs.amax(-1)
        conf = raw_conf + priority_bonus

        pending = design_exp & ~known_des
        if r == rounds:
            target_known_int = L_des_int
        elif schedule == "ramp15":
            frac = (float(r) / float(rounds)) ** 1.5
            target_known_int = max(r, int(round(frac * L_des_int)))
        else:
            target_known_int = (r * L_des_int + rounds - 1) // rounds
        quota_int = max(0, target_known_int - int(known_des[0].sum().item()))

        if spatial_r_cut > 0.0 and r < rounds:
            fill = _select_spatial_nms(conf, pending, adj_f, quota_int, penalty=10.0)
        else:
            ranks = conf.masked_fill(~pending, -1e9).argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
            fill = pending & (ranks < quota_int)

        if fill.any():
            weights = (logits / temp).softmax(-1)
            state = state.clone()
            state[fill] = torch.multinomial(weights[fill], 1, generator=gen).flatten()
            samp_p = probs.gather(-1, state.clamp_max(19).unsqueeze(-1)).squeeze(-1)
            birth_p = torch.where(fill, samp_p, birth_p)
            birth_round = torch.where(fill, torch.full_like(birth_round, r), birth_round)
        last_probs = probs

    already_refined = torch.zeros_like(design_exp)
    for _ in range(refine_rounds):
        k_remask_int = max(1, int(round(L_des_int * remask_frac)))
        if remask_mode == "stale":
            chosen_p = last_probs.gather(-1, state.clamp_max(19).unsqueeze(-1)).squeeze(-1)
            remask_score = -chosen_p
            eligible = design_exp
        else:
            remask_score = -birth_p
            if remask_mode == "early_first":
                remask_score = remask_score - 0.40 * (birth_round.float() / float(max(rounds, 1)))
            eligible = design_exp & ~already_refined if remask_no_repeat else design_exp
            if int(eligible[0].sum().item()) < k_remask_int:
                already_refined.zero_()
                eligible = design_exp

        if remask_spatial and adj_f is not None:
            to_remask = _select_spatial_nms(remask_score, eligible, adj_f, k_remask_int, penalty=10.0)
        else:
            ranks = remask_score.masked_fill(~eligible, -1e9).argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
            to_remask = eligible & (ranks < k_remask_int)

        already_refined = already_refined | to_remask
        masked_state = state.masked_fill(to_remask, base.mask_token)
        if has_fixed:
            known_frac = (mask_exp.bool() & masked_state.ne(base.mask_token)).sum(-1).float() / L_mask
        else:
            known_frac = (design_exp & ~to_remask).sum(-1).float() / L_des.clamp_min(1).float()
        with amp_ctx:
            logits1 = base.decode(enc_exp, mask_exp, masked_state, known_frac).float()
        probs1 = logits1.softmax(-1)
        weights = (logits1 / temp).softmax(-1)
        state = state.clone()
        state[to_remask] = torch.multinomial(weights[to_remask], 1, generator=gen).flatten()
        new_p = probs1.gather(-1, state.clamp_max(19).unsqueeze(-1)).squeeze(-1)
        birth_p = torch.where(to_remask, new_p, birth_p)
        last_probs = probs1
    return state


def run_cal_evo(device: torch.device):
    from train_v23_evorl_online_modeb import OnlineModeBScorer
    from eval_road_b1_inpainting import build_road_b1_cache, score_inpainting_tokens, summarize_b1_seq_entries

    V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
    VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    seq_a_dir = OUT_ROOT / "road_a_sequences"
    seq_b1_dev_dir = OUT_ROOT / "road_b1_dev30" / "sequences"
    seq_b1_cat_dir = OUT_ROOT / "road_b1_cat40" / "sequences"
    for d in (seq_a_dir, seq_b1_dev_dir, seq_b1_cat_dir):
        d.mkdir(parents=True, exist_ok=True)

    model, kind = load_checkpoint(V3_M5_CKPT, device)
    assert kind == "v3_stage2"

    # === 1. Zero-leakage val_v3 diversity calibration ===
    print("=== [Stage 1A] Zero-Leakage val_v3 (294 crystals) Diversity Calibration ===", flush=True)
    val_rows = [json.loads(ln) for ln in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_pre = []
    for r in val_rows:
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, device, include_ctx48=True)
        with torch.inference_mode():
            enc = model.encode(feat)
        native = feat["S"]
        tcl = r["target_chain_labels"]
        sm = feat["mask"].bool() & torch.isin(feat["chain_labels"], torch.tensor(tcl, device=device, dtype=torch.long)) & (native >= 0) & (native < 20)
        ch_idx = torch.nonzero(sm[0], as_tuple=False).flatten().cpu().numpy()
        nat_sub = native[0, ch_idx].cpu().numpy()
        g2l = {int(g): li for li, g in enumerate(ch_idx.tolist())}
        pkt_local = [g2l[int(p)] for p in r["pocket_positions_global"] if int(p) in g2l]
        val_pre.append({
            "key": r["key"], "subset": r["val_subset"],
            "enc": tuple(t.detach() if torch.is_tensor(t) else t for t in enc),
            "X": feat["X"], "mask": feat["mask"], "design": feat["mask"].bool() & feat["chain_mask"].bool(),
            "ch_idx": ch_idx, "nat_sub": nat_sub, "pkt_local": pkt_local,
        })

    def eval_on_val_v3(cfg: dict) -> dict:
        pr, cr, pd, cd, nov_pr = [], [], [], [], []
        for i, v in enumerate(val_pre):
            tok = sample_v3_spatial_gibbs(model, v["enc"], v["X"], v["mask"], v["design"], samples=10, seed=1000 + i, **cfg)
            sub = tok[:, v["ch_idx"]].detach().cpu().numpy()
            m = sequence_recovery_and_diversity(sub, v["nat_sub"], v["pkt_local"])
            pr.append(m["pocket_recovery"])
            cr.append(m["chain_recovery"])
            pd.append(m["pocket_diversity"])
            cd.append(m["chain_diversity"])
            if v["subset"] == "val_v3_novel_fam":
                nov_pr.append(m["pocket_recovery"])
        return {
            "pkt_rec": round(statistics.mean(pr) * 100, 2),
            "nov_pkt_rec": round(statistics.mean(nov_pr) * 100, 2),
            "chn_rec": round(statistics.mean(cr) * 100, 2),
            "pkt_div": round(statistics.mean(pd) * 100, 2),
            "chn_div": round(statistics.mean(cd) * 100, 2),
        }

    base_cfg = dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
                    conf_mode="max_p", schedule="linear", spatial_r_cut=0.0, remask_mode="stale", remask_no_repeat=False, remask_spatial=False)
    base_v3 = eval_on_val_v3(base_cfg)
    print(f"  [val_v3 TARGET] base_warm_8p2 (0.26/0.32): {base_v3}", flush=True)

    sg_base_kwargs = dict(rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
                          conf_mode="margin", schedule="ramp15", spatial_r_cut=7.0,
                          remask_mode="early_first", remask_no_repeat=True, remask_spatial=True)
    grid_res = []
    chosen_cfg = None
    best_score = 1e9
    for t_in in (0.26, 0.27):
        for t_out in (0.35, 0.36, 0.37, 0.38):
            c = {"inside": t_in, "outside": t_out, **sg_base_kwargs}
            res = eval_on_val_v3(c)
            grid_res.append({"inside": t_in, "outside": t_out, **res})
            print(f"  [val_v3 GRID] sg_8p2 ({t_in:.2f}/{t_out:.2f}): {res}", flush=True)
            # Prefer strictly >= target diversity (with smallest overshoot); fallback to min gap
            dp = res["pkt_div"] - base_v3["pkt_div"]
            dc = res["chn_div"] - base_v3["chn_div"]
            if dp >= -0.25 and dc >= -0.25:
                sc = abs(dp) + abs(dc)
                if sc < best_score:
                    best_score = sc
                    chosen_cfg = c
    if chosen_cfg is None:
        best_r = min(grid_res, key=lambda x: abs(x["pkt_div"] - base_v3["pkt_div"]) + abs(x["chn_div"] - base_v3["chn_div"]))
        chosen_cfg = {"inside": best_r["inside"], "outside": best_r["outside"], **sg_base_kwargs}

    sg_8p4_cfg = dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=4, remask_frac=0.25, shell_bonus=-0.15,
                      conf_mode="margin", schedule="linear", spatial_r_cut=7.0,
                      remask_mode="early_first", remask_no_repeat=True, remask_spatial=True)
    sg84_v3 = eval_on_val_v3(sg_8p4_cfg)
    print(f"  [val_v3 CHECK] sg_8p4 (0.26/0.32): {sg84_v3}", flush=True)
    print(f"  >>> SELECTED sg_8p2_cal on val_v3: T={chosen_cfg['inside']:.2f}/{chosen_cfg['outside']:.2f}", flush=True)

    cal_info = {"base_warm_8p2_val_v3": base_v3, "sg_8p4_val_v3": sg84_v3, "grid": grid_res, "selected_sg_8p2_cal": chosen_cfg}
    (OUT_ROOT / "val_v3_calibration.json").write_text(json.dumps(cal_info, indent=2) + "\n", encoding="utf-8")

    val_pre.clear()
    torch.cuda.empty_cache()

    # === 2. Road A Stage-A (141) + 4-Judge Evo+Stability (25) ===
    print("\n=== [Stage 1B] EnzBench-Dev Stage A (141) & 4-Judge (25) for sg_8p2_cal & sg_8p4 ===", flush=True)
    rows = [json.loads(ln) for ln in DEV_PANEL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {r["key"]: r for r in (json.loads(ln) for ln in DEV_REFS.read_text(encoding="utf-8").splitlines() if ln.strip())}
    mcsa_data = json.loads(DEV_MCSA.read_text(encoding="utf-8"))
    mcsa_nm_map = {e["key"]: [int(p) for p in e["catalytic_positions_0based"]]
                   for e in mcsa_data.get("entries", []) if e.get("modality") != "catalytic_metal" and e.get("catalytic_positions_0based")}

    road_a_models = [("sg_8p2_cal", chosen_cfg), ("sg_8p4", sg_8p4_cfg)]
    stage_a_summary = {}
    seqs_a_map = {}

    for mname, cfg in road_a_models:
        torch.cuda.synchronize()
        t0 = time.monotonic()
        entries_out = []
        enz_pkt, enz_chn, enz_pdiv, enz_cdiv, post_pkt, nonenz_pkt, mcsa_nm = [], [], [], [], [], [], []
        v_seqs = {}
        for idx, r in enumerate(rows):
            rec = load_record(Path(r["e18_input_path"]))
            mp = json.loads(Path(r["alignment_path"]).read_text(encoding="utf-8"))
            cl = mp["input_chain_order"].index(mp["target_chain"])
            ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
            ref = refs[r["key"]]
            nat_tok = np.array([AA_TO_IDX.get(c, 0) for c in ref["native_sequence"]], dtype=np.int64)
            pkt_pos = [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat_tok)]
            feat = structure_to_feature_dict(rec, device, include_ctx48=True)
            mask = feat["mask"]
            design = mask.bool() & feat["chain_mask"].bool()
            with torch.inference_mode():
                enc = model.encode(feat)
            tok_full = sample_v3_spatial_gibbs(model, enc, feat["X"], mask, design, samples=10, seed=20261207 + idx, **cfg)
            tok_sub = tok_full[:, ch_idx].detach().cpu().numpy()
            m = sequence_recovery_and_diversity(tok_sub, nat_tok, pkt_pos)
            seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
            entries_out.append({
                "key": r["key"], "group": r["group"], "modality": r.get("modality", ""),
                "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)), **m, "sequences": seqs,
            })
            if r["group"] == "enzyme_dev":
                enz_pkt.append(m["pocket_recovery"]); enz_chn.append(m["chain_recovery"])
                enz_pdiv.append(m["pocket_diversity"]); enz_cdiv.append(m["chain_diversity"])
                if r.get("is_post_lmpnn"):
                    post_pkt.append(m["pocket_recovery"])
                if r["key"] in mcsa_nm_map:
                    cpos = [p for p in mcsa_nm_map[r["key"]] if 0 <= p < len(nat_tok)]
                    if cpos:
                        mcsa_nm.append(float((tok_sub[:, cpos] == nat_tok[None, cpos]).mean()))
                v_seqs[r["key"]] = seqs
            else:
                nonenz_pkt.append(m["pocket_recovery"])
        torch.cuda.synchronize()
        elapsed = round(time.monotonic() - t0, 1)
        st = {
            "elapsed_s": elapsed, "pkt_div": round(statistics.mean(enz_pdiv) * 100, 2),
            "chn_div": round(statistics.mean(enz_cdiv) * 100, 2), "enz81_pkt": round(statistics.mean(enz_pkt) * 100, 2),
            "enz81_chn": round(statistics.mean(enz_chn) * 100, 2), "post12_pkt": round(statistics.mean(post_pkt) * 100, 2),
            "nonenz60_pkt": round(statistics.mean(nonenz_pkt) * 100, 2), "mcsa_nm21": round(statistics.mean(mcsa_nm) * 100, 2),
        }
        stage_a_summary[mname] = st
        seqs_a_map[mname] = v_seqs
        (seq_a_dir / f"{mname}.json").write_text(json.dumps({"summary": st, "entries": entries_out}, indent=2) + "\n", encoding="utf-8")
        print(f"  [RoadA-Seq] {mname:12s} | t={elapsed:5.1f}s | div={st['pkt_div']:5.2f}/{st['chn_div']:5.2f}% | "
              f"enz81={st['enz81_pkt']:5.2f}/{st['enz81_chn']:5.2f}% | post12={st['post12_pkt']:5.2f}% | mcsaNM={st['mcsa_nm21']:5.2f}%", flush=True)

    # === 3. Road B-1 Locked Sequences (Dev-35 + CatInpaint-48) ===
    print("\n=== [Stage 1C] Road B-1 Locked Sequences (Dev-35 & CatInpaint-48, K=10) ===", flush=True)
    def gen_b1_locked(panel_p: Path, refs_p: Path, man_p: Path, out_seq_dir: Path, tag: str, cfg: dict):
        cache, _ = build_road_b1_cache(panel_p, refs_p, man_p, second_shell_cutoff=6.5)
        t0 = time.monotonic()
        per_entry = []
        for item in cache:
            feat = structure_to_feature_dict(item["rec"], device, include_ctx48=True)
            mask = feat["mask"]
            design = (mask.bool() & feat["chain_mask"].bool()).clone()
            ft = feat["S"].clone()
            for p_full, tok_id in item["fixed_tok_map"].items():
                design[:, int(p_full)] = False
                ft[:, int(p_full)] = int(tok_id)
            with torch.inference_mode():
                enc = model.encode(feat)
            tok_full = sample_v3_spatial_gibbs(
                model, enc, feat["X"], mask, design, samples=10, seed=20261208 + item["idx"], fixed_tokens=ft, **cfg
            )
            tok_sub = tok_full[:, item["ch_idx"]].detach().cpu().numpy()
            anchor = item["anchor"]
            m = score_inpainting_tokens(tok_sub, item["native_tok"], anchor, require_locked=True)
            seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
            per_entry.append({
                "key": anchor["key"], "modality": anchor["modality"], "ec1": anchor["ec1"],
                "family_id": anchor["family_id"], "is_post_lmpnn": anchor["is_post_lmpnn"],
                "length": anchor["length"], "anchor_type": anchor["anchor_type"],
                "fixed_positions_0based": anchor["fixed_positions_0based"], **m, "sequences": seqs,
            })
        summ = summarize_b1_seq_entries(per_entry, tag, round(time.monotonic() - t0, 1))
        (out_seq_dir / f"{tag}.json").write_text(json.dumps({"summary": summ, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
        a = summ["all_anchors"]
        print(f"  [B1-Seq] {tag:24s} (n={a['n']}) | lock={a['anchor_lock_rate']*100:.1f}% | "
              f"2nd={a['second_shell_recovery_mean']*100:.2f}% (pol={a['second_shell_polar_retention_mean']*100:.2f}%) | "
              f"uPkt={a['unfixed_pocket_recovery_mean']*100:.2f}% (div={a['unfixed_pocket_diversity_mean']*100:.2f}%) | "
              f"uChn={a['unfixed_chain_recovery_mean']*100:.2f}% ({summ['elapsed_s']}s)", flush=True)

    gen_b1_locked(DEV_PANEL, DEV_REFS, DEV_B1_MANIFEST, seq_b1_dev_dir, "sg_8p2_cal__locked", chosen_cfg)
    gen_b1_locked(CAT_PANEL, CAT_REFS, CAT_B1_MANIFEST, seq_b1_cat_dir, "sg_8p2_cal__locked", chosen_cfg)
    gen_b1_locked(CAT_PANEL, CAT_REFS, CAT_B1_MANIFEST, seq_b1_cat_dir, "m5_8p2_base__locked", base_cfg)

    del model
    torch.cuda.empty_cache()

    # === 4. 4-Judge Evo+Stability on 25 enzymes ===
    print("\n=== [Stage 1D] 4-Judge Evo+Stability on 25 Enzymes (K=4) ===", flush=True)
    panel_25 = [json.loads(ln) for ln in EVO_PANEL_25.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scorer = OnlineModeBScorer(device)
    evo_summary = {}
    for mname, _ in road_a_models:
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
                vg_tab = z["vespag_v2"].astype(np.float32)
                th_tab = z["thermompnn25"].astype(np.float32)
                prosst_ss = z["prosst_ss"]
                esm3_st = z["esm3_st"]
            seqs = seqs_a_map[mname][k][:4]
            arr = np.array([[AA_TO_IDX[ch] for ch in s] for s in seqs], dtype=np.int64)
            pr_m, e3_m = scorer.score_group_online(torch.from_numpy(arr).long().to(device), prosst_ss, esm3_st, pkt_bool, np.random.default_rng(20261207 + idx_e))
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
        evo_summary[mname] = er
        sa = stage_a_summary[mname]
        print(f"  [Evo4] {mname:12s} | div={sa['pkt_div']:5.2f}/{sa['chn_div']:5.2f}% | "
              f"VG={er['vespag_w']:+.4f} | ProSST={er['prosst_3d']:+.4f} | ESM3={er['esm3_3d']:+.4f} | "
              f"ThTot={er['thermo_total']:+6.2f} (pkt={er['thermo_pocket']:+5.2f}, scf={er['thermo_scaffold']:+6.2f})", flush=True)

    (OUT_ROOT / "stage1_cal_evo_summary.json").write_text(
        json.dumps({"calibration": cal_info, "stage_a_141": stage_a_summary, "evo4_25": evo_summary}, indent=2) + "\n",
        encoding="utf-8",
    )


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


def run_fold_3d():
    from eval_enzbench_dev_3d import eval_protenix_best_sample, kabsch_full, load_panel_and_refs, target_chain_indices, thermal_guard
    from eval_road_a_v31_audit import compute_clashes, match_ligand_entities, parse_cif_full, parse_native_hetatm_entities
    from eval_road_b1_inpainting import build_road_b1_cache, eval_b1_protenix_best_sample, parse_cif_backbone_and_heavy

    # === Part A: Road A 62-Enzyme Protenix-Mini-ISM + Eval v3.1 ===
    print("\n=== [Stage 2A] Road A 62-Enzyme True-Holo Protenix-Mini-ISM (-e 5, K=2) + Eval v3.1 ===", flush=True)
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

    road_a_ptx_dir = OUT_ROOT / "road_a_protenix_62"
    road_a_ptx_dir.mkdir(parents=True, exist_ok=True)
    seq_a_dir = OUT_ROOT / "road_a_sequences"

    def score_road_a_model(mname: str, ptx_root_dir: Path, run_fold: bool):
        m_json = ptx_root_dir / f"{mname}.json"
        pred_out = ptx_root_dir / mname / "preds"
        if run_fold and not m_json.is_file():
            thermal_guard()
            sdata = json.loads((seq_a_dir / f"{mname}.json").read_text(encoding="utf-8"))
            seq_map = {e["key"]: e["sequences"][:2] for e in sdata["entries"] if e["group"] == "enzyme_dev"}
            work_dir = ptx_root_dir / mname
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
            print(f"  [RoadA Protenix:{mname}] Folding {len(todo)}/{len(foldable_62)*2} True-Holo complexes ...", flush=True)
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
                lig_c = srec.get("ligC")
                sm.append({
                    "scTM": sc_tm, "scRMSD": sc_rmsd, "pkt_global": pkt_g, "pkt_local": pkt_l,
                    "ipTM": float(srec.get("ipTM", 0.0)),
                    "pass_phys_strict": float(bool(srec.get("pass_phys_strict"))) * 100.0,
                    "lig_rmsd_pkt": lrmsd,
                    "pass_lig_rmsd3": float(sc_tm >= 0.80 and np.isfinite(lrmsd) and lrmsd <= 3.0) * 100.0,
                    "clash_free": float(noncov_cl == 0) * 100.0,
                    "noncov_clashes": float(noncov_cl),
                    "quad_strict_v31": float(sc_tm >= 0.80 and pkt_g <= 2.0 and np.isfinite(lrmsd) and lrmsd <= 3.0 and noncov_cl == 0) * 100.0,
                    "all_ents_3A": float(sc_tm >= 0.80 and np.isfinite(emax) and emax <= 3.0) * 100.0,
                    "modality": mod,
                })
            if sm:
                per_key[k] = {mk: float(np.nanmean([x[mk] for x in sm])) for mk in sm[0] if mk != "modality"}
                per_key[k]["modality"] = mod
        return per_key

    road_a_maps = {
        "official_ar": score_road_a_model("official_ar", ROAD_A_BASE_PTX, run_fold=False),
        "v3_m5_warm_8p2": score_road_a_model("v3_m5_warm_8p2", ROAD_A_BASE_PTX, run_fold=False),
        "v3_m5_co_8p2": score_road_a_model("v3_m5_co_8p2", ROAD_A_BASE_PTX, run_fold=False),
        "sg_8p2_cal": score_road_a_model("sg_8p2_cal", road_a_ptx_dir, run_fold=True),
        "sg_8p4": score_road_a_model("sg_8p4", road_a_ptx_dir, run_fold=True),
    }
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
            f"  {mname:16s} | scTM={s['scTM']:.4f} scRMSD={s['scRMSD']:.3f} pktG/L={s['pktG']:.3f}/{s['pktL']:.3f} "
            f"ipTM={s['ipTM']:.4f} phys={s['physStrict']:5.2f}% | ligR<=3={s['ligRMSD_le3']:5.2f}% clF={s['clashFree']:5.2f}% "
            f"QuadV31={s['quadStrict_v31']:5.2f}% mLig={s['multiLig_all3A']:5.2f}%",
            flush=True,
        )

    # === Part B: Road B-1 70-Family Locked True-Holo 3D ===
    print("\n=== [Stage 2B] Road B-1 70-Family Locked True-Holo Protenix-Mini-ISM (-e 5, K=4) ===", flush=True)
    def fold_b1_one(panel_p: Path, refs_p: Path, man_p: Path, wt_sum_p: Path, wt_inp_p: Path, wt_cif_p: Path, seq_dir: Path, ptx_dir: Path, cond: str):
        ptx_dir.mkdir(parents=True, exist_ok=True)
        res_json = ptx_dir / f"{cond}.json"
        if res_json.is_file():
            return json.loads(res_json.read_text(encoding="utf-8"))["per_enzyme"]
        thermal_guard()
        cache, _ = build_road_b1_cache(panel_p, refs_p, man_p, second_shell_cutoff=6.5)
        wt_s = json.loads(wt_sum_p.read_text(encoding="utf-8"))
        fold_set = {x["key"] for x in wt_s["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80}
        b_inp = {j["name"]: j for j in json.loads(wt_inp_p.read_text(encoding="utf-8"))}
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
        work = ptx_dir / cond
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
        print(f"  [B1 Protenix:{cond}] Folding {len(todo)}/{len(all_jobs)} True-Holo complexes ...", flush=True)
        _run_protenix_cli(todo, work, pred_out, n_samples=5)

        by_k = defaultdict(list)
        for it, si, jn in all_jobs:
            k = it["anchor"]["key"]
            rec = eval_b1_protenix_best_sample(pred_out, jn, it, nat_ents_m[k], 5, wt_res_heavy=wt_heavy_m.get(k))
            if rec is not None:
                rec["sample_idx"] = si
                by_k[k].append(rec)
        per_enz = [{"key": it["anchor"]["key"], "samples": by_k[it["anchor"]["key"]]} for it in b1_fold if by_k[it["anchor"]["key"]]]
        res_json.write_text(json.dumps({"per_enzyme": per_enz}, indent=2) + "\n", encoding="utf-8")
        return per_enz

    dev_sg_b1 = fold_b1_one(DEV_PANEL, DEV_REFS, DEV_B1_MANIFEST, DEV_WT_SUM, DEV_WT_INP, DEV_WT_CIF, OUT_ROOT / "road_b1_dev30" / "sequences", OUT_ROOT / "road_b1_dev30" / "protenix_k4", "sg_8p2_cal__locked")
    cat_sg_b1 = fold_b1_one(CAT_PANEL, CAT_REFS, CAT_B1_MANIFEST, CAT_WT_SUM, CAT_WT_INP, CAT_WT_CIF, OUT_ROOT / "road_b1_cat40" / "sequences", OUT_ROOT / "road_b1_cat40" / "protenix_k4", "sg_8p2_cal__locked")
    cat_m582_b1 = fold_b1_one(CAT_PANEL, CAT_REFS, CAT_B1_MANIFEST, CAT_WT_SUM, CAT_WT_INP, CAT_WT_CIF, OUT_ROOT / "road_b1_cat40" / "sequences", OUT_ROOT / "road_b1_cat40" / "protenix_k4", "m5_8p2_base__locked")

    def _to_70_map(d1_list, d2_list):
        mp = {f"dev_{e['key']}": e for e in d1_list}
        mp.update({f"cat_{e['key']}": e for e in d2_list})
        return mp

    b1_70 = {
        "official_ar__locked": _to_70_map(json.loads((DEV_B1_BASE_PTX / "official_ar__locked.json").read_text())["per_enzyme"], json.loads((CAT_B1_BASE_PTX / "official_ar__locked.json").read_text())["per_enzyme"]),
        "v3_m5_3p1__locked": _to_70_map(json.loads((DEV_B1_BASE_PTX / "m5_3p1__locked.json").read_text())["per_enzyme"], json.loads((CAT_B1_BASE_PTX / "m5_3p1__locked.json").read_text())["per_enzyme"]),
        "v3_m5_8p2_base__locked": _to_70_map(json.loads((DEV_B1_BASE_PTX / "m5_8p2__locked.json").read_text())["per_enzyme"], cat_m582_b1),
        "v3_m5_8p2_sg_cal__locked": _to_70_map(dev_sg_b1, cat_sg_b1),
    }
    b1_keys = sorted(set.intersection(*(set(v.keys()) for v in b1_70.values())))
    b1_metrics = ["scTM", "pkt_global", "motif_bb_global_rmsd", "motif_cb_global_rmsd", "lig_rmsd_pkt", "clash_free", "pass_phys_strict", "pass_catalytic_strict"]

    def _get_m(e, m):
        vals = [float(s[m]) for s in e["samples"] if s.get(m) is not None]
        if not vals:
            return None
        v = float(np.mean(vals))
        return v * 100.0 if m in ("clash_free", "pass_phys_strict", "pass_catalytic_strict") else v

    print(f"\n================ ROAD B-1 POOLED 70 FAMILIES LOCKED (n={len(b1_keys)}, K=4 -> {len(b1_keys)*4} complexes/cond) ================", flush=True)
    b1_sum = {}
    for c, mp in b1_70.items():
        vals = {m: round(float(np.mean([_get_m(mp[k], m) for k in b1_keys if _get_m(mp[k], m) is not None])), 4) for m in b1_metrics}
        b1_sum[c] = vals
        print(f"  {c:26s} | scTM={vals['scTM']:.4f} pktG={vals['pkt_global']:.3f} mBB={vals['motif_bb_global_rmsd']:.3f} "
              f"mCB={vals['motif_cb_global_rmsd']:.3f} ligR={vals['lig_rmsd_pkt']:.3f} clF={vals['clash_free']:.1f}% "
              f"phys={vals['pass_phys_strict']:.1f}% catS={vals['pass_catalytic_strict']:.1f}%", flush=True)

    b1_diffs = {}
    for title, c1, c2 in [
        ("SG_8p2 vs Base_8p2 [70]", "v3_m5_8p2_sg_cal__locked", "v3_m5_8p2_base__locked"),
        ("SG_8p2 vs V3-M5_3p1 [70]", "v3_m5_8p2_sg_cal__locked", "v3_m5_3p1__locked"),
        ("SG_8p2 vs Official_AR [70]", "v3_m5_8p2_sg_cal__locked", "official_ar__locked"),
        ("Base_8p2 vs Official_AR [70]", "v3_m5_8p2_base__locked", "official_ar__locked"),
    ]:
        print(f"\n--- {title} ---", flush=True)
        b1_diffs[title] = {}
        for m in b1_metrics:
            pairs = [(_get_m(b1_70[c1][k], m), _get_m(b1_70[c2][k], m)) for k in b1_keys]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            res = _boot_ci([a for a, _ in pairs], [b for _, b in pairs])
            b1_diffs[title][m] = res
            star = "*" if res["sig_p05"] else ""
            print(f"  {m:22s}: {res['mean_diff']:+.4f}{star:1s}  CI95=[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]", flush=True)

    final_report = {"road_a_62": road_a_sum, "road_b1_70_means": b1_sum, "road_b1_70_diffs": b1_diffs}
    out_p = OUT_ROOT / "spatial_gibbs_3d_final_report.json"
    out_p.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL SPATIAL-GIBBS 3D VERIFICATION COMPLETE -> {out_p} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cal_evo", "fold_3d"], required=True)
    args = ap.parse_args()
    if args.stage == "cal_evo":
        run_cal_evo(torch.device("cuda:0"))
    else:
        run_fold_3d()


if __name__ == "__main__":
    main()
