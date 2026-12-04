#!/usr/bin/env python3
"""Phase 1 (GPU 1, rlpt): Layer-0 Weight Merging (M1 Rewarded Soup + TIES-Merging) Scan on EnzBench-Dev 8+2.

Merges decoder weights (encoder is 100% bitwise identical across all models!) between:
  - V2.3-OrbQM-DPO (5-modality OrbMol+ALPB)
  - V2.3-EvoRL-step800 (4-judge Online Mode-B, OOD champion)
  - plus TIES magnitude-trimmed sign-consensus merging!
"""

import json
from pathlib import Path
import sys
import time

import torch

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/lyzhao/projects/LigandChorus/reproduction/2026-11-27/scripts",
    "/data_raid2/lyzhao/v23_posttrain_comparison_20261205",
]

from eval_both_posttrain_suite import SCHEDULES, eval_enzbench
from reproduction.v2_enzyme.eval import build_from_protocol

DEVICE = torch.device("cuda:0")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
BASE_CKPT = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
ORBQM_CKPT = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/dpo_model/v23_orbqm_dpo_last.pt")
EVORL800_CKPT = Path("/data_raid2/lyzhao/v23_evorl_nextgen_20261205/grpo_online_modeb_1200/grpo_step800.pt")
OUT_DIR = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205/m1_soup")


def load_sd(p: Path):
    sd = torch.load(p, map_location="cpu", weights_only=True)
    return sd.get("model_state_dict", sd)


def linear_soup(sd_qm, sd_evo, alpha_evo: float):
    out = {}
    for k in sd_qm:
        if k.startswith("ligandmpnn."):
            out[k] = sd_qm[k].clone()
        elif torch.is_floating_point(sd_qm[k]):
            out[k] = ((1.0 - alpha_evo) * sd_qm[k].float() + alpha_evo * sd_evo[k].float()).to(sd_qm[k].dtype)
        else:
            out[k] = sd_qm[k].clone()
    return out


def ties_merge(sd_base, sd_qm, sd_evo, w_qm: float = 0.65, w_evo: float = 0.35, keep_frac: float = 0.50):
    """TIES-Merging (Yadav et al., NeurIPS 2023): trim low-magnitude deltas, elect dominant sign, average aligned deltas."""
    out = {}
    for k in sd_base:
        if k.startswith("ligandmpnn.") or not torch.is_floating_point(sd_base[k]):
            out[k] = sd_base[k].clone()
            continue
        b = sd_base[k].float()
        dq = sd_qm[k].float() - b
        de = sd_evo[k].float() - b
        if dq.numel() <= 4:
            out[k] = (b + w_qm * dq + w_evo * de).to(sd_base[k].dtype)
            continue
        # Trim bottom (1 - keep_frac) magnitude in each task vector
        tq = torch.quantile(dq.abs().flatten(), 1.0 - keep_frac)
        te = torch.quantile(de.abs().flatten(), 1.0 - keep_frac)
        dq_t = torch.where(dq.abs() >= tq, dq, torch.zeros_like(dq))
        de_t = torch.where(de.abs() >= te, de, torch.zeros_like(de))
        # Elect sign by weighted sum magnitude
        sign_e = torch.sign(w_qm * dq_t + w_evo * de_t)
        m_q = (torch.sign(dq_t) == sign_e) & (dq_t != 0)
        m_e = (torch.sign(de_t) == sign_e) & (de_t != 0)
        num = torch.where(m_q, w_qm * dq_t, torch.zeros_like(dq_t)) + torch.where(m_e, w_evo * de_t, torch.zeros_like(de_t))
        den = torch.where(m_q, torch.full_like(dq_t, w_qm), torch.zeros_like(dq_t)) + torch.where(m_e, torch.full_like(de_t, w_evo), torch.zeros_like(de_t))
        delta = torch.where(den > 0, num / den.clamp_min(1e-8), torch.zeros_like(num))
        out[k] = (b + delta).to(sd_base[k].dtype)
    return out


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    model = build_from_protocol(proto).to(DEVICE).eval()

    sd_base = load_sd(BASE_CKPT)
    sd_qm = load_sd(ORBQM_CKPT)
    sd_evo = load_sd(EVORL800_CKPT)

    candidates = [
        ("soup_a020", linear_soup(sd_qm, sd_evo, 0.20)),
        ("soup_a035", linear_soup(sd_qm, sd_evo, 0.35)),
        ("soup_a050", linear_soup(sd_qm, sd_evo, 0.50)),
        ("soup_a065", linear_soup(sd_qm, sd_evo, 0.65)),
        ("ties_65_35", ties_merge(sd_base, sd_qm, sd_evo, 0.65, 0.35, 0.50)),
    ]

    sched82 = SCHEDULES[1][1]
    results = {}
    best_name, best_score, best_sd = None, -1e9, None
    for name, sd in candidates:
        model.load_state_dict(sd, strict=True)
        eb = eval_enzbench(model, sched82)
        # Composite selection score: enz81_mean + 0.5 * late12_mean + 0.3 * nonenz60
        comp = eb["enz81_pkt_mean"] + 0.5 * eb["late12_pkt_mean"] + 0.3 * eb["nonenz60_7fam_macro"]
        eb["composite_sel"] = round(comp, 3)
        results[name] = eb
        print(
            f"  [M1 {name:12s}] enz81={eb['enz81_pkt_med']}/{eb['enz81_pkt_mean']}% "
            f"late12={eb['late12_pkt_mean']}% nonenz={eb['nonenz60_7fam_macro']}% "
            f"metal={eb['by_modality_pkt_mean'].get('catalytic_metal')}% cov={eb['by_modality_pkt_mean'].get('covalent')}% "
            f"div={eb['enz81_pkt_div']}% | comp={comp:.2f}",
            flush=True,
        )
        torch.save(sd, OUT_DIR / f"{name}.pt")
        if comp > best_score:
            best_score, best_name, best_sd = comp, name, sd

    torch.save(best_sd, OUT_DIR / "m1_soup_best.pt")
    (OUT_DIR / "m1_soup_scan_8p2.json").write_text(
        json.dumps({"best": best_name, "candidates": results, "elapsed_s": round(time.monotonic() - t0, 1)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"DONE M1 Layer-0 Soup Scan in {time.monotonic()-t0:.1f}s | best={best_name} (comp={best_score:.2f})", flush=True)


if __name__ == "__main__":
    main()
