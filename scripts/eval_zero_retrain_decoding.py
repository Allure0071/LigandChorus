#!/usr/bin/env python3
"""Zero-Retrain Decoding Sprint on Locked V3-M5 (On-Policy) Weights.

Empirically audits the self-loop remasking trap in `sample_v2` and benchmarks 13 zero-retrain
decoding variants (Confidence-Margin, Negative Entropy, Non-Leaking Birth-p ReMDM, Early-Round
Refresh, 3D Spatial-NMS Conflict-Free Block-Gibbs, Concave-Up Ramp, 8+4 / 3+2) on:
  1. Full EnzBench-Dev Stage A (141 structures, K=10): recovery, diversity, post12, nonenz60,
     M-CSA non-metal catalytic retention (21 enzymes), and exact wall-clock speed.
  2. Exact 25-enzyme 5-modality stratified 4-Judge Evo + Stability audit (K=4, identical folds):
     VespaG v2, ProSST-2048 3D, ESM3-open 1.4B 3D, and ThermoMPNN-2025 (Total / Pocket / Scaffold).

Strictly NEVER touches sealed EnzBench-Blind or any model weights.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"

REPO_ROOT = Path("/data_raid2/yxhuang/LigandChorus_v3")
for _p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "scripts"),
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.models import load_checkpoint
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence
from train_v23_evorl_online_modeb import OnlineModeBScorer

AA20 = "ACDEFGHIKLMNPQRSTVWY"
V3_M5_CKPT = Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206/v3_stage2_m5_onpolicy/v3_stage2_m5_last.pt")
PANEL_PATH = Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_panel.jsonl")
REFS_PATH = Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_references.jsonl")
MCSA_MANIFEST = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/enzbench_dev_catalytic_motifs.json")
EVO_PANEL_25 = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/evoqm_25/panel_25.jsonl")
EVO_CACHE_25 = Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207/evoqm_25/cache_25")
OUT_DIR = Path("/data_raid2/yxhuang/zero_retrain_decoding_20261211")


def _select_spatial_nms(
    score: torch.Tensor,
    eligible: torch.Tensor,
    adj_f: torch.Tensor,
    quota: int,
    penalty: float = 10.0,
) -> torch.Tensor:
    """Vectorized greedy 3D Spatial-NMS selection: repels touching neighbors (< r_cut) within a round."""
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
def sample_v3_advanced(
    model,
    encoded,
    X_backbone: torch.Tensor,
    mask: torch.Tensor,
    design: torch.Tensor,
    *,
    samples: int = 10,
    inside: float = 0.26,
    outside: float = 0.32,
    rounds: int = 8,
    refine_rounds: int = 2,
    remask_frac: float = 0.20,
    shell_bonus: float = -0.15,
    seed: int = 0,
    use_bf16: bool = True,
    conf_mode: str = "max_p",       # max_p | margin | neg_entropy
    schedule: str = "linear",       # linear | ramp15
    spatial_r_cut: float = 0.0,     # 0.0 = off, >0 e.g. 7.0 A CA-CA conflict-free NMS
    remask_mode: str = "stale",     # stale | birth_p | early_first
    remask_no_repeat: bool = False,
    remask_spatial: bool = False,
    remask_shell_boost: float = 0.0,
    return_diag: bool = False,
):
    """Generalized zero-retrain V3 sampler supporting Margin, Ramp, 3D Spatial-NMS, and Non-Leaking ReMDM."""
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

    temp = torch.where(shell[0], inside, outside)[None, :, None]
    priority_bonus = shell.float() * shell_bonus

    adj_f = None
    if spatial_r_cut > 0.0 or remask_spatial:
        rc = spatial_r_cut if spatial_r_cut > 0.0 else 7.0
        ca = X_backbone[0, :, 1, :].float()
        dmat = torch.cdist(ca, ca)
        adj = (dmat < rc) & (dmat > 1e-4)
        adj_f = adj.float()

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else nullcontext()
    )

    state = torch.full_like(design_exp, base.mask_token, dtype=torch.long)
    birth_p = torch.ones((samples, mask.shape[1]), device=device, dtype=torch.float32)
    birth_round = torch.zeros((samples, mask.shape[1]), device=device, dtype=torch.long)
    last_probs = None
    diag = {}

    for r in range(1, rounds + 1):
        known_des = design_exp & state.ne(base.mask_token)
        clock = known_des.sum(-1).float() / L_des.clamp_min(1).float()
        with amp_ctx:
            logits = base.decode(enc_exp, mask_exp, state, clock).float()
        probs = logits.softmax(-1)
        if conf_mode == "margin":
            top2 = probs.topk(2, dim=-1).values
            raw_conf = top2[..., 0] - top2[..., 1]
        elif conf_mode == "neg_entropy":
            ent = -(probs * probs.clamp_min(1e-9).log()).sum(-1)
            raw_conf = -ent / math.log(20.0)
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

    if return_diag:
        stale_chosen_p = last_probs.gather(-1, state.clamp_max(19).unsqueeze(-1)).squeeze(-1)
        r17 = design_exp & (birth_round >= 1) & (birth_round < rounds)
        r14 = design_exp & (birth_round >= 1) & (birth_round <= max(1, rounds // 2))
        r_last = design_exp & (birth_round == rounds)
        diag["stale_p_rounds_1_to_7"] = float(stale_chosen_p[r17].mean().item()) if r17.any() else 0.0
        diag["stale_p_round_last"] = float(stale_chosen_p[r_last].mean().item()) if r_last.any() else 0.0
        diag["birth_p_rounds_1_to_4"] = float(birth_p[r14].mean().item()) if r14.any() else 0.0
        diag["birth_p_round_last"] = float(birth_p[r_last].mean().item()) if r_last.any() else 0.0

    already_refined = torch.zeros_like(design_exp)
    remask_masks = []
    for ref_idx in range(refine_rounds):
        k_remask_int = max(1, int(round(L_des_int * remask_frac)))
        if remask_mode == "stale":
            chosen_p = last_probs.gather(-1, state.clamp_max(19).unsqueeze(-1)).squeeze(-1)
            remask_score = -chosen_p
            eligible = design_exp
        else:
            # Non-leaking score: higher remask_score = higher priority to remask
            remask_score = -birth_p
            if remask_mode == "early_first":
                remask_score = remask_score - 0.40 * (birth_round.float() / float(max(rounds, 1)))
            if remask_shell_boost > 0.0:
                remask_score = remask_score + remask_shell_boost * shell.expand(samples, -1).float()
            eligible = design_exp & ~already_refined if remask_no_repeat else design_exp
            if int(eligible[0].sum().item()) < k_remask_int:
                already_refined.zero_()
                eligible = design_exp

        if remask_spatial and adj_f is not None:
            to_remask = _select_spatial_nms(remask_score, eligible, adj_f, k_remask_int, penalty=10.0)
        else:
            ranks = remask_score.masked_fill(~eligible, -1e9).argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
            to_remask = eligible & (ranks < k_remask_int)

        remask_masks.append(to_remask)
        already_refined = already_refined | to_remask
        masked_state = state.masked_fill(to_remask, base.mask_token)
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

    if return_diag and remask_masks:
        m0 = remask_masks[0]
        r_last = design_exp & (birth_round == rounds)
        r14 = design_exp & (birth_round >= 1) & (birth_round <= max(1, rounds // 2))
        diag["ref1_from_last_round_pct"] = float((m0 & r_last).sum().item() / max(m0.sum().item(), 1) * 100.0)
        diag["ref1_from_early_half_pct"] = float((m0 & r14).sum().item() / max(m0.sum().item(), 1) * 100.0)
        if len(remask_masks) >= 2:
            m1 = remask_masks[1]
            diag["ref1_ref2_overlap_pct"] = float((m0 & m1).sum().item() / max(m0.sum().item(), 1) * 100.0)
        return state, diag
    return state


def run_self_loop_diagnostic(model, items, device):
    print("\n================ [PART 1] SELF-LOOP REMASK TRAP DIAGNOSTIC (10 Enzymes, 8+2) ================", flush=True)
    agg = defaultdict(list)
    for item in items[:10]:
        feat = structure_to_feature_dict(item["rec"], device, include_ctx48=True)
        mask = feat["mask"]
        design = mask.bool() & feat["chain_mask"].bool()
        with torch.inference_mode():
            enc = model.encode(feat)
        _, d = sample_v3_advanced(
            model, enc, feat["X"], mask, design,
            samples=10, inside=0.26, outside=0.32, rounds=8, refine_rounds=2,
            remask_frac=0.20, shell_bonus=-0.15, seed=20261207, use_bf16=True,
            conf_mode="max_p", remask_mode="stale", return_diag=True,
        )
        for k, v in d.items():
            agg[k].append(v)
    summary = {k: round(statistics.mean(v), 4) for k, v in agg.items()}
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seq_out_dir = OUT_DIR / "sequences"
    seq_out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    rows = [json.loads(ln) for ln in PANEL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {r["key"]: r for r in (json.loads(ln) for ln in REFS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())}
    mcsa_data = json.loads(MCSA_MANIFEST.read_text(encoding="utf-8"))
    mcsa_nonmetal_map = {}
    for entry in mcsa_data.get("entries", []):
        if entry.get("modality") != "catalytic_metal" and entry.get("catalytic_positions_0based"):
            mcsa_nonmetal_map[entry["key"]] = [int(p) for p in entry["catalytic_positions_0based"]]

    items = []
    for idx, r in enumerate(rows):
        rec = load_record(Path(r["e18_input_path"]))
        mp = json.loads(Path(r["alignment_path"]).read_text(encoding="utf-8"))
        cl = mp["input_chain_order"].index(mp["target_chain"])
        ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
        ref = refs[r["key"]]
        nat_seq = ref["native_sequence"]
        nat_tok = np.array([AA_TO_IDX.get(c, 0) for c in nat_seq], dtype=np.int64)
        pkt_pos = [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat_tok)]
        items.append({
            "idx": idx,
            "key": r["key"],
            "group": r["group"],
            "modality": r.get("modality", ""),
            "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)),
            "rec": rec,
            "ch_idx": ch_idx,
            "nat_tok": nat_tok,
            "pkt_pos": pkt_pos,
        })

    model, kind = load_checkpoint(V3_M5_CKPT, device)
    assert kind == "v3_stage2"
    print(f"Loaded locked V3-M5 On-Policy ({kind}) on {device} | 141 structures (M-CSA non-metal={len(mcsa_nonmetal_map)})", flush=True)

    diag_summary = run_self_loop_diagnostic(model, [x for x in items if x["group"] == "enzyme_dev"], device)

    # Preload 25-enzyme 4-judge panel & cache
    panel_25 = [json.loads(ln) for ln in EVO_PANEL_25.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cache_25 = {}
    for it in panel_25:
        k = it["key"]
        wt_np = np.array([AA_TO_IDX[c] for c in it["sequence"]], dtype=np.int64)
        L = len(wt_np)
        pkt_bool = np.zeros(L, dtype=bool)
        for p in it["pkt_0"]:
            if 0 <= p < L:
                pkt_bool[p] = True
        with np.load(EVO_CACHE_25 / f"{k}.npz") as z:
            cache_25[k] = {
                "wt_np": wt_np,
                "pkt_bool": pkt_bool,
                "vg_tab": z["vespag_v2"].astype(np.float32),
                "th_tab": z["thermompnn25"].astype(np.float32),
                "prosst_ss": z["prosst_ss"],
                "esm3_st": z["esm3_st"],
            }

    variants = [
        ("01_base_warm_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="max_p", schedule="linear", spatial_r_cut=0.0, remask_mode="stale")),
        ("02_base_co_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=0.00, conf_mode="max_p", schedule="linear", spatial_r_cut=0.0, remask_mode="stale")),
        ("03_margin_warm_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="margin", schedule="linear", spatial_r_cut=0.0, remask_mode="stale")),
        ("04_entropy_warm_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="neg_entropy", schedule="linear", spatial_r_cut=0.0, remask_mode="stale")),
        ("05_birthp_norep_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="max_p", schedule="linear", spatial_r_cut=0.0, remask_mode="birth_p", remask_no_repeat=True)),
        ("06_early_ref_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="max_p", schedule="linear", spatial_r_cut=0.0, remask_mode="early_first", remask_no_repeat=True)),
        ("07_spnms_birthp_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="max_p", schedule="linear", spatial_r_cut=7.0, remask_mode="birth_p", remask_no_repeat=True, remask_spatial=True)),
        ("08_mrg_spnms_gb_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="margin", schedule="linear", spatial_r_cut=7.0, remask_mode="birth_p", remask_no_repeat=True, remask_spatial=True)),
        ("09_ramp_mrg_sp_8p2", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15, conf_mode="margin", schedule="ramp15", spatial_r_cut=7.0, remask_mode="early_first", remask_no_repeat=True, remask_spatial=True)),
        ("10_mrg_sp_gb_8p4", dict(inside=0.26, outside=0.32, rounds=8, refine_rounds=4, remask_frac=0.25, shell_bonus=-0.15, conf_mode="margin", schedule="linear", spatial_r_cut=7.0, remask_mode="early_first", remask_no_repeat=True, remask_spatial=True)),
        ("11_base_strict_3p1", dict(inside=0.30, outside=0.36, rounds=3, refine_rounds=1, remask_frac=0.20, shell_bonus=0.00, conf_mode="max_p", schedule="linear", spatial_r_cut=0.0, remask_mode="stale")),
        ("12_mrg_sp_gb_3p1", dict(inside=0.30, outside=0.36, rounds=3, refine_rounds=1, remask_frac=0.20, shell_bonus=0.00, conf_mode="margin", schedule="linear", spatial_r_cut=7.0, remask_mode="birth_p", remask_no_repeat=True, remask_spatial=True)),
        ("13_ramp_mrg_sp_3p2", dict(inside=0.30, outside=0.36, rounds=3, refine_rounds=2, remask_frac=0.25, shell_bonus=0.00, conf_mode="margin", schedule="ramp15", spatial_r_cut=7.0, remask_mode="early_first", remask_no_repeat=True, remask_spatial=True)),
    ]

    # Step A: Generate Stage A sequences & exact end-to-end timings for all 13 variants
    print("\n================ [PART 2] STAGE A (141 STRUCTURES, K=10) ================", flush=True)
    stage_a_results = {}
    seqs_by_var = {}

    # Warmup GPU
    _wf = structure_to_feature_dict(items[0]["rec"], device, include_ctx48=True)
    with torch.inference_mode():
        _we = model.encode(_wf)
        _ = sample_v3_advanced(model, _we, _wf["X"], _wf["mask"], _wf["mask"].bool() & _wf["chain_mask"].bool(), samples=10, rounds=3, refine_rounds=1, seed=0)
    torch.cuda.synchronize()

    for vname, cfg in variants:
        torch.cuda.synchronize()
        t0 = time.monotonic()
        enz_pkt, enz_chn, enz_pdiv, enz_cdiv, post_pkt, nonenz_pkt, mcsa_nm = [], [], [], [], [], [], []
        v_seqs = {}
        for item in items:
            feat = structure_to_feature_dict(item["rec"], device, include_ctx48=True)
            mask = feat["mask"]
            design = mask.bool() & feat["chain_mask"].bool()
            with torch.inference_mode():
                enc = model.encode(feat)
            tok_full = sample_v3_advanced(
                model, enc, feat["X"], mask, design,
                samples=10, seed=20261207 + item["idx"], use_bf16=True, **cfg
            )
            tok_sub = tok_full[:, item["ch_idx"]].detach().cpu().numpy()
            nat_tok = item["nat_tok"]
            pkt_pos = item["pkt_pos"]
            m = sequence_recovery_and_diversity(tok_sub, nat_tok, pkt_pos)
            if item["group"] == "enzyme_dev":
                enz_pkt.append(m["pocket_recovery"])
                enz_chn.append(m["chain_recovery"])
                enz_pdiv.append(m["pocket_diversity"])
                enz_cdiv.append(m["chain_diversity"])
                if item["is_post_lmpnn"]:
                    post_pkt.append(m["pocket_recovery"])
                if item["key"] in mcsa_nonmetal_map:
                    cpos = [p for p in mcsa_nonmetal_map[item["key"]] if 0 <= p < len(nat_tok)]
                    if cpos:
                        mcsa_nm.append(float((tok_sub[:, cpos] == nat_tok[None, cpos]).mean()))
                v_seqs[item["key"]] = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
            else:
                nonenz_pkt.append(m["pocket_recovery"])
        torch.cuda.synchronize()
        elapsed = round(time.monotonic() - t0, 1)
        st = {
            "elapsed_s": elapsed,
            "pkt_div": round(statistics.mean(enz_pdiv) * 100, 2),
            "chn_div": round(statistics.mean(enz_cdiv) * 100, 2),
            "enz81_pkt": round(statistics.mean(enz_pkt) * 100, 2),
            "enz81_chn": round(statistics.mean(enz_chn) * 100, 2),
            "post12_pkt": round(statistics.mean(post_pkt) * 100, 2),
            "nonenz60_pkt": round(statistics.mean(nonenz_pkt) * 100, 2),
            "mcsa_nm21": round(statistics.mean(mcsa_nm) * 100, 2),
        }
        stage_a_results[vname] = st
        seqs_by_var[vname] = v_seqs
        (seq_out_dir / f"{vname}.json").write_text(json.dumps(v_seqs), encoding="utf-8")
        print(
            f"  {vname:22s} | t={elapsed:5.1f}s | div={st['pkt_div']:5.2f}/{st['chn_div']:5.2f}% | "
            f"enz81={st['enz81_pkt']:5.2f}/{st['enz81_chn']:5.2f}% | post12={st['post12_pkt']:5.2f}% | "
            f"nonenz={st['nonenz60_pkt']:5.2f}% | mcsaNM={st['mcsa_nm21']:5.2f}%",
            flush=True,
        )

    # Free V3 model before loading ProSST + ESM3 scorers
    del model
    torch.cuda.empty_cache()

    # Step B: 4-Judge Evo + Stability on exact 25 stratified enzymes (K=4, identical folds)
    print("\n================ [PART 3] 4-JUDGE EVO + STABILITY (25 ENZYMES, K=4) ================", flush=True)
    scorer = OnlineModeBScorer(device)
    evo_results = {}
    for vname, _ in variants:
        vg_l, pr_l, e3_l, th_tot_l, th_pkt_l, th_scf_l = [], [], [], [], [], []
        for idx_e, it in enumerate(panel_25):
            k = it["key"]
            c = cache_25[k]
            wt_np = c["wt_np"]
            pkt_bool = c["pkt_bool"]
            L = len(wt_np)
            pos_arange = np.arange(L)
            pos_w = np.where(pkt_bool, 2.0, 1.0)
            pos_w = pos_w / pos_w.sum()

            seqs = seqs_by_var[vname][k][:4]
            arr = np.array([[AA_TO_IDX[ch] for ch in s] for s in seqs], dtype=np.int64)
            cands_t = torch.from_numpy(arr).long().to(device)
            pr_m, e3_m = scorer.score_group_online(
                cands_t, c["prosst_ss"], c["esm3_st"], pkt_bool, np.random.default_rng(20261207 + idx_e)
            )
            vg_v, th_t_v, th_p_v, th_s_v = [], [], [], []
            for row in arr:
                vg_v.append(float((c["vg_tab"][pos_arange, row] * pos_w).sum()))
                mut = row != wt_np
                m_all = np.where(mut)[0]
                m_pkt = np.where(mut & pkt_bool)[0]
                m_scf = np.where(mut & ~pkt_bool)[0]
                th_t_v.append(float(c["th_tab"][m_all, row[m_all]].sum()) if len(m_all) else 0.0)
                th_p_v.append(float(c["th_tab"][m_pkt, row[m_pkt]].sum()) if len(m_pkt) else 0.0)
                th_s_v.append(float(c["th_tab"][m_scf, row[m_scf]].sum()) if len(m_scf) else 0.0)
            vg_l.append(statistics.mean(vg_v))
            pr_l.append(float(pr_m.mean()))
            e3_l.append(float(e3_m.mean()))
            th_tot_l.append(statistics.mean(th_t_v))
            th_pkt_l.append(statistics.mean(th_p_v))
            th_scf_l.append(statistics.mean(th_s_v))

        er = {
            "vespag_w": round(statistics.mean(vg_l), 4),
            "prosst_3d": round(statistics.mean(pr_l), 4),
            "esm3_3d": round(statistics.mean(e3_l), 4),
            "thermo_total": round(statistics.mean(th_tot_l), 2),
            "thermo_pocket": round(statistics.mean(th_pkt_l), 2),
            "thermo_scaffold": round(statistics.mean(th_scf_l), 2),
        }
        evo_results[vname] = er
        sa = stage_a_results[vname]
        print(
            f"  {vname:22s} | div={sa['pkt_div']:5.2f}/{sa['chn_div']:5.2f} | "
            f"VG={er['vespag_w']:+.4f} | ProSST={er['prosst_3d']:+.4f} | ESM3={er['esm3_3d']:+.4f} | "
            f"ThTot={er['thermo_total']:+6.2f} (pkt={er['thermo_pocket']:+5.2f}, scf={er['thermo_scaffold']:+6.2f})",
            flush=True,
        )

    report = {
        "checkpoint": str(V3_M5_CKPT),
        "self_loop_diagnostic": diag_summary,
        "stage_a_141": stage_a_results,
        "evo4_25": evo_results,
    }
    out_json = OUT_DIR / "zero_retrain_decoding_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== COMPLETE -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
